//! Portable `.smpt` atomic binary checkpoint format (`StateDict`, `save_state_dict_atomic`,
//! `load_state_dict`).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::bf16::{Bf16, Bf16Vec};
use crate::shape::numel;
use crate::Tensor;

const MAGIC: &[u8; 4] = b"SMPT";
const FORMAT_VERSION: u32 = 1;
const DTYPE_F32: u8 = 0;
const DTYPE_BF16: u8 = 1;

/// Portable dictionary of named tensors and string metadata for checkpoint serialization.
#[derive(Debug, Clone, Default)]
pub struct StateDict {
    /// Named model / optimizer tensors in deterministic sorted key order.
    pub tensors: BTreeMap<String, Tensor>,
    /// Arbitrary string key-value metadata (step, config, git hash, etc.).
    pub metadata: BTreeMap<String, String>,
}

impl StateDict {
    /// Creates an empty `StateDict`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a named tensor.
    pub fn insert(&mut self, name: impl Into<String>, tensor: Tensor) {
        self.tensors.insert(name.into(), tensor);
    }

    /// Looks up a named tensor.
    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    /// Inserts a metadata entry.
    pub fn set_meta(&mut self, key: impl Into<String>, val: impl Into<String>) {
        self.metadata.insert(key.into(), val.into());
    }

    /// Looks up a metadata entry.
    pub fn get_meta(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(|s| s.as_str())
    }
}

/// 64-bit FNV-1a checksum for checkpoint integrity verification.
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    push_u32(buf, s.len() as u32);
    buf.extend_from_slice(s.as_bytes());
}

/// Encodes `state` into a `.smpt` byte buffer (optionally quantizing tensors to `bfloat16`) and
/// writes it atomically by flushing + syncing `<path>.tmp` and renaming over `<path>`.
pub fn save_state_dict_atomic(
    path: impl AsRef<Path>,
    state: &StateDict,
    as_bf16: bool,
) -> io::Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let mut payload = Vec::new();
    payload.extend_from_slice(MAGIC);
    push_u32(&mut payload, FORMAT_VERSION);

    push_u32(&mut payload, state.metadata.len() as u32);
    for (k, v) in &state.metadata {
        push_str(&mut payload, k);
        push_str(&mut payload, v);
    }

    push_u32(&mut payload, state.tensors.len() as u32);
    for (name, tensor) in &state.tensors {
        push_str(&mut payload, name);
        let dtype = if as_bf16 { DTYPE_BF16 } else { DTYPE_F32 };
        payload.push(dtype);
        let shape = tensor.shape();
        push_u32(&mut payload, shape.len() as u32);
        for &d in shape {
            push_u64(&mut payload, d as u64);
        }
        let data = tensor.data_read();
        if as_bf16 {
            for &v in data.iter() {
                payload.extend_from_slice(&Bf16::from_f32(v).to_bits().to_le_bytes());
            }
        } else {
            for &v in data.iter() {
                payload.extend_from_slice(&v.to_le_bytes());
            }
        }
    }

    let checksum = fnv1a_64(&payload);
    push_u64(&mut payload, checksum);

    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp_path = PathBuf::from(tmp_os);

    {
        let file = File::create(&tmp_path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(&payload)?;
        writer.flush()?;
        writer
            .into_inner()
            .map_err(|e| e.into_error())?
            .sync_all()?;
    }

    fs::rename(&tmp_path, path)?;
    Ok(())
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_exact(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.pos + n > self.bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated .smpt file",
            ));
        }
        let slice = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u8(&mut self) -> io::Result<u8> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> io::Result<u32> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> io::Result<u64> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_str(&mut self) -> io::Result<String> {
        let len = self.read_u32()? as usize;
        let b = self.read_exact(len)?;
        String::from_utf8(b.to_vec())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("invalid utf8: {e}")))
    }
}

/// Loads and verifies a `.smpt` checkpoint file into a [`StateDict`].
///
/// Any `bfloat16` tensors are decoded losslessly to `f32`.
pub fn load_state_dict(path: impl AsRef<Path>) -> io::Result<StateDict> {
    let bytes = fs::read(path)?;
    if bytes.len() < 16 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "file too short to be a valid .smpt checkpoint",
        ));
    }

    let payload_len = bytes.len() - 8;
    let stored_hash = u64::from_le_bytes([
        bytes[payload_len],
        bytes[payload_len + 1],
        bytes[payload_len + 2],
        bytes[payload_len + 3],
        bytes[payload_len + 4],
        bytes[payload_len + 5],
        bytes[payload_len + 6],
        bytes[payload_len + 7],
    ]);
    let computed_hash = fnv1a_64(&bytes[..payload_len]);
    if stored_hash != computed_hash {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                ".smpt checksum mismatch: stored={stored_hash:#x}, computed={computed_hash:#x}"
            ),
        ));
    }

    let mut cur = Cursor::new(&bytes[..payload_len]);
    let magic = cur.read_exact(4)?;
    if magic != MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid .smpt magic header",
        ));
    }
    let version = cur.read_u32()?;
    if version != FORMAT_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported .smpt version {version}"),
        ));
    }

    let mut state = StateDict::new();
    let meta_count = cur.read_u32()? as usize;
    for _ in 0..meta_count {
        let k = cur.read_str()?;
        let v = cur.read_str()?;
        state.metadata.insert(k, v);
    }

    let tensor_count = cur.read_u32()? as usize;
    for _ in 0..tensor_count {
        let name = cur.read_str()?;
        let dtype = cur.read_u8()?;
        let ndim = cur.read_u32()? as usize;
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(cur.read_u64()? as usize);
        }
        let n = numel(&shape);
        let data = match dtype {
            DTYPE_F32 => {
                let raw = cur.read_exact(n * 4)?;
                let mut vec = Vec::with_capacity(n);
                for chunk in raw.chunks_exact(4) {
                    vec.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                vec
            }
            DTYPE_BF16 => {
                let raw = cur.read_exact(n * 2)?;
                let mut u16s = Vec::with_capacity(n);
                for chunk in raw.chunks_exact(2) {
                    u16s.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
                Bf16Vec::from_raw_u16(u16s).to_f32_vec()
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unknown tensor dtype tag {other}"),
                ));
            }
        };
        state.tensors.insert(name, Tensor::from_vec(data, &shape));
    }

    if cur.pos != payload_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "trailing unread bytes in .smpt checkpoint",
        ));
    }

    Ok(state)
}
