//! Native zero-dependency `GGUF` v2/v3 reader and dequantizer (`F32`, `F16`, `BF16`, `Q8_0`,
//! `Q4_0`) into SoftMush [`StateDict`] tensors.
//!
//! Follows the official `llama.cpp` / `ggml` GGUF specification:
//! - Magic `0x46554747` (`"GGUF"` little-endian), versions `2` and `3`.
//! - All 13 GGUF metadata value types (integers, floats, bools, UTF-8 strings, nested arrays).
//! - Alignment honored via `"general.alignment"` (default `32` bytes).
//! - GGUF innermost-first (`ne0, ne1, ...`) tensor dimensions reversed into row-major SoftMush
//!   shapes without data transposition.
//! - Exact `ggml` `Q8_0` (block size 32: `f16` scale + 32 `i8`) and `Q4_0` (block size 32: `f16`
//!   scale + 16 split-half packed nibbles) dequantization.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::bf16::Bf16;
use crate::safetensors::{f16_to_f32, f32_to_f16};
use crate::{StateDict, Tensor};

/// Little-endian GGUF magic header (`b"GGUF"` = `0x46554747`).
const GGUF_MAGIC: u32 = 0x4655_4747;
/// Default GGUF tensor data alignment in bytes.
const DEFAULT_ALIGNMENT: usize = 32;
/// Block size for GGML `Q4_0` and `Q8_0` quantization formats.
const QK_BLOCK: usize = 32;

/// Supported GGUF/GGML tensor storage types.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgufTensorType {
    /// 32-bit IEEE-754 float (GGML type `0`).
    F32,
    /// 16-bit IEEE-754 float (GGML type `1`).
    F16,
    /// 4-bit block quantization, 32 weights per block: `f16` scale + 16 split-half nibble bytes
    /// (GGML type `2`).
    Q4_0,
    /// 8-bit block quantization, 32 weights per block: `f16` scale + 32 `i8` weights
    /// (GGML type `8`).
    Q8_0,
    /// 16-bit brain float (GGML type `30`).
    Bf16,
}

impl GgufTensorType {
    /// Parses a GGML numeric tensor type ID.
    pub fn from_ggml_id(id: u32) -> Result<Self, String> {
        match id {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            30 => Ok(Self::Bf16),
            other => Err(format!("unsupported GGUF/GGML tensor type id {other}")),
        }
    }

    /// Returns the GGML numeric tensor type ID.
    pub const fn ggml_id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q8_0 => 8,
            Self::Bf16 => 30,
        }
    }

    /// Computes the exact encoded byte length for `n_elems` elements of this tensor type.
    pub fn payload_bytes(self, n_elems: usize) -> Result<usize, String> {
        match self {
            Self::F32 => n_elems
                .checked_mul(4)
                .ok_or_else(|| "GGUF F32 byte length overflow".to_string()),
            Self::F16 | Self::Bf16 => n_elems
                .checked_mul(2)
                .ok_or_else(|| "GGUF 16-bit byte length overflow".to_string()),
            Self::Q8_0 => {
                if n_elems % QK_BLOCK != 0 {
                    return Err(format!(
                        "GGUF Q8_0 tensor element count {n_elems} is not a multiple of {QK_BLOCK}"
                    ));
                }
                (n_elems / QK_BLOCK)
                    .checked_mul(34)
                    .ok_or_else(|| "GGUF Q8_0 byte length overflow".to_string())
            }
            Self::Q4_0 => {
                if n_elems % QK_BLOCK != 0 {
                    return Err(format!(
                        "GGUF Q4_0 tensor element count {n_elems} is not a multiple of {QK_BLOCK}"
                    ));
                }
                (n_elems / QK_BLOCK)
                    .checked_mul(18)
                    .ok_or_else(|| "GGUF Q4_0 byte length overflow".to_string())
            }
        }
    }
}

/// Typed GGUF metadata value covering all 13 GGUF KV value tags.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    /// Unsigned 8-bit integer (type tag `0`).
    U8(u8),
    /// Signed 8-bit integer (type tag `1`).
    I8(i8),
    /// Unsigned 16-bit integer (type tag `2`).
    U16(u16),
    /// Signed 16-bit integer (type tag `3`).
    I16(i16),
    /// Unsigned 32-bit integer (type tag `4`).
    U32(u32),
    /// Signed 32-bit integer (type tag `5`).
    I32(i32),
    /// 32-bit IEEE-754 float (type tag `6`).
    F32(f32),
    /// Boolean value (type tag `7`).
    Bool(bool),
    /// UTF-8 string (type tag `8`).
    String(String),
    /// Homogeneous array of GGUF values (type tag `9`).
    Array(Vec<GgufValue>),
    /// Unsigned 64-bit integer (type tag `10`).
    U64(u64),
    /// Signed 64-bit integer (type tag `11`).
    I64(i64),
    /// 64-bit IEEE-754 float (type tag `12`).
    F64(f64),
}

impl GgufValue {
    fn type_tag(&self) -> u32 {
        match self {
            Self::U8(_) => 0,
            Self::I8(_) => 1,
            Self::U16(_) => 2,
            Self::I16(_) => 3,
            Self::U32(_) => 4,
            Self::I32(_) => 5,
            Self::F32(_) => 6,
            Self::Bool(_) => 7,
            Self::String(_) => 8,
            Self::Array(_) => 9,
            Self::U64(_) => 10,
            Self::I64(_) => 11,
            Self::F64(_) => 12,
        }
    }

    fn as_alignment_usize(&self) -> Option<usize> {
        match *self {
            Self::U8(v) => Some(usize::from(v)),
            Self::U16(v) => Some(usize::from(v)),
            Self::U32(v) => usize::try_from(v).ok(),
            Self::U64(v) => usize::try_from(v).ok(),
            Self::I8(v) if v > 0 => Some(v as usize),
            Self::I16(v) if v > 0 => Some(v as usize),
            Self::I32(v) if v > 0 => usize::try_from(v).ok(),
            Self::I64(v) if v > 0 => usize::try_from(v).ok(),
            _ => None,
        }
    }
}

/// Descriptor for a single tensor entry parsed from a GGUF header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    /// Tensor name.
    pub name: String,
    /// Row-major SoftMush tensor shape (reversed from GGUF's innermost-first `ne0, ne1, ...`).
    pub shape: Vec<usize>,
    /// Original GGML storage type.
    pub dtype: GgufTensorType,
    /// Byte offset relative to the start of the aligned tensor data section.
    pub offset: u64,
}

/// Parsed GGUF v2/v3 file containing metadata, tensor descriptors, and dequantized SoftMush
/// tensors in [`StateDict`].
#[derive(Debug, Clone)]
pub struct GgufFile {
    /// GGUF format version (`2` or `3`).
    pub version: u32,
    /// Alignment of the tensor data section in bytes (`general.alignment`, default `32`).
    pub alignment: usize,
    /// Parsed metadata KV table.
    pub metadata: BTreeMap<String, GgufValue>,
    /// Parsed tensor descriptors in file order.
    pub tensor_infos: Vec<GgufTensorInfo>,
    /// Dequantized `f32` tensors ready for SoftMush modules.
    pub state_dict: StateDict,
}

struct GgufCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> GgufCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "GGUF read offset overflow".to_string())?;
        if end > self.bytes.len() {
            return Err(format!(
                "unexpected EOF in GGUF at offset {} (needed {n} bytes, buffer len {})",
                self.pos,
                self.bytes.len()
            ));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8, String> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.read_exact(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16, String> {
        let b = self.read_exact(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        let b = self.read_exact(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64, String> {
        let b = self.read_exact(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let b = self.read_exact(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        let b = self.read_exact(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_string(&mut self) -> Result<String, String> {
        let len_u64 = self.read_u64()?;
        let len = usize::try_from(len_u64)
            .map_err(|_| format!("GGUF string length {len_u64} overflows usize"))?;
        let raw = self.read_exact(len)?;
        String::from_utf8(raw.to_vec()).map_err(|e| format!("invalid UTF-8 in GGUF string: {e}"))
    }

    fn read_value(&mut self, tag: u32, depth: usize) -> Result<GgufValue, String> {
        if depth > 16 {
            return Err("GGUF metadata array nesting depth exceeded".to_string());
        }
        match tag {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_i8()?)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_i16()?)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => {
                let b = self.read_u8()?;
                if b > 1 {
                    return Err(format!("invalid GGUF bool byte {b}"));
                }
                Ok(GgufValue::Bool(b == 1))
            }
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => {
                let elem_tag = self.read_u32()?;
                let len_u64 = self.read_u64()?;
                let len = usize::try_from(len_u64)
                    .map_err(|_| format!("GGUF array length {len_u64} overflows usize"))?;
                if len > self.bytes.len() - self.pos {
                    return Err(format!(
                        "GGUF array length {len} exceeds remaining buffer bytes"
                    ));
                }
                let mut items = Vec::with_capacity(len);
                for _ in 0..len {
                    items.push(self.read_value(elem_tag, depth + 1)?);
                }
                Ok(GgufValue::Array(items))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_i64()?)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            other => Err(format!("unknown GGUF metadata value type tag {other}")),
        }
    }
}

fn align_up(offset: usize, alignment: usize) -> Result<usize, String> {
    if alignment == 0 {
        return Err("GGUF alignment must be non-zero".to_string());
    }
    let rem = offset % alignment;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(alignment - rem)
            .ok_or_else(|| "GGUF aligned offset overflow".to_string())
    }
}

fn dequantize_tensor(raw: &[u8], dtype: GgufTensorType, n_elems: usize) -> Vec<f32> {
    match dtype {
        GgufTensorType::F32 => {
            let mut out = Vec::with_capacity(n_elems);
            for ch in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
            out
        }
        GgufTensorType::F16 => {
            let mut out = Vec::with_capacity(n_elems);
            for ch in raw.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
            }
            out
        }
        GgufTensorType::Bf16 => {
            let mut out = Vec::with_capacity(n_elems);
            for ch in raw.chunks_exact(2) {
                out.push(Bf16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32());
            }
            out
        }
        GgufTensorType::Q8_0 => {
            let mut out = Vec::with_capacity(n_elems);
            for blk in raw.chunks_exact(34) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for &q in &blk[2..34] {
                    out.push(d * f32::from(q as i8));
                }
            }
            out
        }
        GgufTensorType::Q4_0 => {
            let mut out = vec![0.0f32; n_elems];
            for (bi, blk) in raw.chunks_exact(18).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let base = bi * QK_BLOCK;
                for (j, &packed) in blk[2..18].iter().enumerate() {
                    let lo = i32::from(packed & 0x0F) - 8;
                    let hi = i32::from((packed >> 4) & 0x0F) - 8;
                    out[base + j] = (lo as f32) * d;
                    out[base + j + 16] = (hi as f32) * d;
                }
            }
            out
        }
    }
}

/// Parses a `GGUF` v2/v3 byte buffer and dequantizes all tensors (`F32`, `F16`, `BF16`, `Q8_0`,
/// `Q4_0`) into a [`GgufFile`] with a ready-to-use SoftMush [`StateDict`].
pub fn load_gguf_bytes(bytes: &[u8]) -> Result<GgufFile, String> {
    let mut cur = GgufCursor::new(bytes);

    let magic = cur.read_u32()?;
    if magic != GGUF_MAGIC {
        return Err(format!(
            "invalid GGUF magic: expected {GGUF_MAGIC:#010x} ('GGUF'), got {magic:#010x}"
        ));
    }

    let version = cur.read_u32()?;
    if version != 2 && version != 3 {
        return Err(format!(
            "unsupported GGUF version {version} (supported: v2, v3)"
        ));
    }

    let tensor_count_u64 = cur.read_u64()?;
    let kv_count_u64 = cur.read_u64()?;
    let tensor_count = usize::try_from(tensor_count_u64)
        .map_err(|_| format!("GGUF tensor_count {tensor_count_u64} overflows usize"))?;
    let kv_count = usize::try_from(kv_count_u64)
        .map_err(|_| format!("GGUF metadata_kv_count {kv_count_u64} overflows usize"))?;

    let mut metadata = BTreeMap::new();
    for _ in 0..kv_count {
        let key = cur.read_string()?;
        let val_type = cur.read_u32()?;
        let val = cur.read_value(val_type, 0)?;
        metadata.insert(key, val);
    }

    let alignment = match metadata.get("general.alignment") {
        Some(v) => {
            let a = v
                .as_alignment_usize()
                .ok_or_else(|| "GGUF 'general.alignment' must be a positive integer".to_string())?;
            if a == 0 {
                return Err("GGUF 'general.alignment' must be > 0".to_string());
            }
            a
        }
        None => DEFAULT_ALIGNMENT,
    };

    let mut tensor_infos = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = cur.read_string()?;
        let ndim = cur.read_u32()? as usize;
        if ndim > 8 {
            return Err(format!(
                "GGUF tensor '{name}' has unsupported rank {ndim} (> 8)"
            ));
        }
        let mut gguf_dims = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            let d = cur.read_u64()?;
            let d_usize = usize::try_from(d)
                .map_err(|_| format!("GGUF tensor '{name}' dim {d} overflows usize"))?;
            gguf_dims.push(d_usize);
        }
        // Reverse innermost-first GGML dims [ne0, ne1, ...] into row-major SoftMush shape
        gguf_dims.reverse();
        let dtype_id = cur.read_u32()?;
        let dtype = GgufTensorType::from_ggml_id(dtype_id)?;
        let offset = cur.read_u64()?;

        tensor_infos.push(GgufTensorInfo {
            name,
            shape: gguf_dims,
            dtype,
            offset,
        });
    }

    let data_start = align_up(cur.pos, alignment)?;
    if data_start > bytes.len() {
        return Err(format!(
            "GGUF aligned data section start {data_start} exceeds buffer length {}",
            bytes.len()
        ));
    }

    let mut state_dict = StateDict::new();
    for (k, v) in &metadata {
        if let GgufValue::String(s) = v {
            state_dict.set_meta(k.clone(), s.clone());
        }
    }

    for info in &tensor_infos {
        let n_elems = info
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                format!(
                    "GGUF tensor '{}' shape {:?} overflows element count",
                    info.name, info.shape
                )
            })?;
        let n_bytes = info.dtype.payload_bytes(n_elems)?;
        let rel_off = usize::try_from(info.offset).map_err(|_| {
            format!(
                "GGUF tensor '{}' offset {} overflows usize",
                info.name, info.offset
            )
        })?;
        let abs_begin = data_start
            .checked_add(rel_off)
            .ok_or_else(|| format!("GGUF tensor '{}' start offset overflow", info.name))?;
        let abs_end = abs_begin
            .checked_add(n_bytes)
            .ok_or_else(|| format!("GGUF tensor '{}' end offset overflow", info.name))?;
        if abs_end > bytes.len() {
            return Err(format!(
                "GGUF tensor '{}' byte range [{abs_begin}, {abs_end}) exceeds file length {}",
                info.name,
                bytes.len()
            ));
        }
        let values = dequantize_tensor(&bytes[abs_begin..abs_end], info.dtype, n_elems);
        state_dict.insert(info.name.clone(), Tensor::from_vec(values, &info.shape));
    }

    Ok(GgufFile {
        version,
        alignment,
        metadata,
        tensor_infos,
        state_dict,
    })
}

/// Reads and parses a `GGUF` v2/v3 file from disk.
pub fn load_gguf(path: &Path) -> Result<GgufFile, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    load_gguf_bytes(&bytes)
}

// --- Minimal GGUF v3 writer helper for deterministic round-trip testing ---

fn push_gguf_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn push_gguf_value_payload(out: &mut Vec<u8>, val: &GgufValue) -> Result<(), String> {
    match val {
        GgufValue::U8(v) => out.push(*v),
        GgufValue::I8(v) => out.push(*v as u8),
        GgufValue::U16(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufValue::I16(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufValue::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufValue::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufValue::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufValue::Bool(v) => out.push(u8::from(*v)),
        GgufValue::String(s) => push_gguf_string(out, s),
        GgufValue::Array(items) => {
            let elem_tag = items.first().map(|v| v.type_tag()).unwrap_or(0);
            out.extend_from_slice(&elem_tag.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                if item.type_tag() != elem_tag {
                    return Err("GGUF array elements must have homogeneous types".to_string());
                }
                push_gguf_value_payload(out, item)?;
            }
        }
        GgufValue::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufValue::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufValue::F64(v) => out.extend_from_slice(&v.to_le_bytes()),
    }
    Ok(())
}

fn quantize_tensor_gguf(data: &[f32], dtype: GgufTensorType) -> Result<Vec<u8>, String> {
    let expected = dtype.payload_bytes(data.len())?;
    let mut out = Vec::with_capacity(expected);
    match dtype {
        GgufTensorType::F32 => {
            for &v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        GgufTensorType::F16 => {
            for &v in data {
                out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
        }
        GgufTensorType::Bf16 => {
            for &v in data {
                out.extend_from_slice(&Bf16::from_f32(v).to_bits().to_le_bytes());
            }
        }
        GgufTensorType::Q8_0 => {
            for blk in data.chunks_exact(QK_BLOCK) {
                let mut amax = 0.0f32;
                for &v in blk {
                    amax = amax.max(v.abs());
                }
                let d = amax / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                for &v in blk {
                    let q = (v * id).round().clamp(-127.0, 127.0) as i8;
                    out.push(q as u8);
                }
            }
        }
        GgufTensorType::Q4_0 => {
            for blk in data.chunks_exact(QK_BLOCK) {
                let mut amax = 0.0f32;
                let mut max_v = 0.0f32;
                for &v in blk {
                    if v.abs() > amax {
                        amax = v.abs();
                        max_v = v;
                    }
                }
                let d = max_v / -8.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                for j in 0..16 {
                    let x0 = blk[j] * id;
                    let x1 = blk[j + 16] * id;
                    let q0 = ((x0 + 8.5).floor() as i32).clamp(0, 15) as u8;
                    let q1 = ((x1 + 8.5).floor() as i32).clamp(0, 15) as u8;
                    out.push(q0 | (q1 << 4));
                }
            }
        }
    }
    Ok(out)
}

/// Writes a minimal valid `GGUF` v3 byte buffer containing the specified tensors and metadata.
///
/// Useful for deterministic unit and integration round-trip tests across `F32`, `F16`, `BF16`,
/// `Q8_0`, and `Q4_0`.
pub fn write_minimal_gguf_v3(
    tensors: &[(&str, GgufTensorType, &[usize], &[f32])],
    metadata: &BTreeMap<String, GgufValue>,
) -> Result<Vec<u8>, String> {
    let alignment = match metadata.get("general.alignment") {
        Some(v) => v
            .as_alignment_usize()
            .filter(|&a| a > 0)
            .ok_or_else(|| "invalid general.alignment value".to_string())?,
        None => DEFAULT_ALIGNMENT,
    };

    let mut out = Vec::new();
    out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());

    for (k, v) in metadata {
        push_gguf_string(&mut out, k);
        out.extend_from_slice(&v.type_tag().to_le_bytes());
        push_gguf_value_payload(&mut out, v)?;
    }

    let mut encoded_payloads = Vec::with_capacity(tensors.len());
    let mut rel_offset = 0usize;
    for &(name, dtype, shape, data) in tensors {
        let expected_elems: usize = shape.iter().product();
        if expected_elems != data.len() {
            return Err(format!(
                "write_minimal_gguf_v3 tensor '{name}' data len {} != shape {shape:?}",
                data.len()
            ));
        }
        let payload = quantize_tensor_gguf(data, dtype)?;
        push_gguf_string(&mut out, name);
        out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        // GGUF stores innermost dimension first
        for &d in shape.iter().rev() {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        out.extend_from_slice(&dtype.ggml_id().to_le_bytes());
        out.extend_from_slice(&(rel_offset as u64).to_le_bytes());

        let padded_len = align_up(payload.len(), alignment)?;
        encoded_payloads.push((payload, padded_len));
        rel_offset = rel_offset
            .checked_add(padded_len)
            .ok_or_else(|| "GGUF payload size overflow".to_string())?;
    }

    let data_start = align_up(out.len(), alignment)?;
    out.resize(data_start, 0u8);

    for (payload, padded_len) in encoded_payloads {
        let pad = padded_len - payload.len();
        out.extend_from_slice(&payload);
        out.resize(out.len() + pad, 0u8);
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_gguf_v3_all_five_tensor_types_and_metadata_roundtrip() {
        let mut meta = BTreeMap::new();
        meta.insert(
            "general.architecture".to_string(),
            GgufValue::String("softmush".to_string()),
        );
        meta.insert("general.alignment".to_string(), GgufValue::U32(64));
        meta.insert("softmush.layers".to_string(), GgufValue::U32(6));
        meta.insert("softmush.signed".to_string(), GgufValue::I32(-42));
        meta.insert("softmush.lr".to_string(), GgufValue::F32(0.003));
        meta.insert("softmush.ratio".to_string(), GgufValue::F64(1.25));
        meta.insert("softmush.causal".to_string(), GgufValue::Bool(true));
        meta.insert(
            "softmush.tags".to_string(),
            GgufValue::Array(vec![
                GgufValue::String("decoder".to_string()),
                GgufValue::String("causal".to_string()),
            ]),
        );

        let f32_data: Vec<f32> = (0..12).map(|i| (i as f32) * 0.5 - 2.25).collect();
        let f16_data: Vec<f32> = (0..8).map(|i| (i as f32) * 0.25 - 0.75).collect();
        let bf16_data: Vec<f32> = (0..8).map(|i| (i as f32) * 1.5 - 4.0).collect();
        let q8_data: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.125).collect();
        let q4_data: Vec<f32> = (0..64i32).map(|i| (((i % 15) - 7) as f32) * 0.25).collect();

        let bytes = write_minimal_gguf_v3(
            &[
                ("w_f32", GgufTensorType::F32, &[3, 4], &f32_data),
                ("w_f16", GgufTensorType::F16, &[2, 4], &f16_data),
                ("w_bf16", GgufTensorType::Bf16, &[2, 4], &bf16_data),
                ("w_q8", GgufTensorType::Q8_0, &[2, 32], &q8_data),
                ("w_q4", GgufTensorType::Q4_0, &[2, 32], &q4_data),
            ],
            &meta,
        )
        .unwrap();

        let parsed = load_gguf_bytes(&bytes).unwrap();
        assert_eq!(parsed.version, 3);
        assert_eq!(parsed.alignment, 64);
        assert_eq!(parsed.metadata, meta);
        assert_eq!(parsed.tensor_infos.len(), 5);

        // Exact F32
        let t_f32 = parsed.state_dict.get("w_f32").unwrap();
        assert_eq!(t_f32.shape(), &[3, 4]);
        assert_eq!(t_f32.to_vec(), f32_data);

        // Exact F16 (dyadic values)
        let t_f16 = parsed.state_dict.get("w_f16").unwrap();
        assert_eq!(t_f16.shape(), &[2, 4]);
        assert_eq!(t_f16.to_vec(), f16_data);

        // Exact BF16 (dyadic values)
        let t_bf16 = parsed.state_dict.get("w_bf16").unwrap();
        assert_eq!(t_bf16.shape(), &[2, 4]);
        assert_eq!(t_bf16.to_vec(), bf16_data);

        // Q8_0 dequantization accuracy
        let t_q8 = parsed.state_dict.get("w_q8").unwrap();
        assert_eq!(t_q8.shape(), &[2, 32]);
        let max_q8_err = t_q8
            .to_vec()
            .iter()
            .zip(q8_data.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_q8_err < 0.05, "Q8_0 max error too large: {max_q8_err}");

        // Q4_0 dequantization accuracy (verifies exact split-half nibble layout)
        let t_q4 = parsed.state_dict.get("w_q4").unwrap();
        assert_eq!(t_q4.shape(), &[2, 32]);
        let max_q4_err = t_q4
            .to_vec()
            .iter()
            .zip(q4_data.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_q4_err < 0.35, "Q4_0 max error too large: {max_q4_err}");
    }

    #[test]
    fn test_gguf_file_load_and_v2_and_rejections() {
        let meta = BTreeMap::new();
        let data = vec![1.0, -2.0, 3.0, 4.0];
        let mut bytes =
            write_minimal_gguf_v3(&[("v", GgufTensorType::F32, &[4], &data)], &meta).unwrap();

        // Also test v2 acceptance
        bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("softmush_test_{nanos}.gguf"));
        fs::write(&path, &bytes).unwrap();
        let parsed = load_gguf(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(parsed.version, 2);
        assert_eq!(parsed.alignment, 32);
        assert_eq!(parsed.state_dict.get("v").unwrap().to_vec(), data);

        // Bad magic
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(load_gguf_bytes(&bad_magic).is_err());

        // Unsupported version
        let mut bad_ver = bytes.clone();
        bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(load_gguf_bytes(&bad_ver).is_err());

        // Truncated payload (cut into actual 16-byte F32 tensor data, past trailing padding)
        let truncated = &bytes[..bytes.len() - 20];
        assert!(load_gguf_bytes(truncated).is_err());
    }
}
