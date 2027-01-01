//! Native zero-dependency HuggingFace `safetensors` binary reader and writer.
//!
//! Binary layout:
//! 1. `u64` little-endian header byte length `N`
//! 2. `N` bytes of UTF-8 JSON metadata describing optional `"__metadata__"` and each tensor's
//!    `{"dtype": ..., "shape": [...], "data_offsets": [begin, end]}`
//! 3. Tightly packed little-endian tensor data payloads
//!
//! Supports `F32`, `BF16`, `F16` (exact IEEE-754 RNE codec), `F8_E4M3`, `I8`, `U8`, `I32`, and
//! `I64` with strict bounds, integer-overflow, and non-overlapping offset validation.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::bf16::Bf16;
use crate::fp8::Fp8E4M3;
use crate::{StateDict, Tensor};

/// Maximum permitted `safetensors` JSON header size (100 MiB, matching HuggingFace `safetensors`).
const MAX_HEADER_SIZE: u64 = 100 * 1024 * 1024;

/// Supported HuggingFace `safetensors` element data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SafeTensorsDType {
    /// 32-bit IEEE-754 floating point (`"F32"`).
    F32,
    /// 16-bit brain floating point (`"BF16"`).
    Bf16,
    /// 16-bit IEEE-754 half-precision floating point (`"F16"`).
    F16,
    /// 8-bit OCP FP8 E4M3FN (`"F8_E4M3"`).
    F8E4M3,
    /// Signed 8-bit integer (`"I8"`).
    I8,
    /// Unsigned 8-bit integer (`"U8"`).
    U8,
    /// Signed 32-bit little-endian integer (`"I32"`).
    I32,
    /// Signed 64-bit little-endian integer (`"I64"`).
    I64,
}

impl SafeTensorsDType {
    /// Returns the canonical HuggingFace `safetensors` dtype string tag.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::Bf16 => "BF16",
            Self::F16 => "F16",
            Self::F8E4M3 => "F8_E4M3",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::I32 => "I32",
            Self::I64 => "I64",
        }
    }

    /// Parses a `safetensors` dtype string tag.
    pub fn from_str_tag(tag: &str) -> Result<Self, String> {
        match tag {
            "F32" => Ok(Self::F32),
            "BF16" => Ok(Self::Bf16),
            "F16" => Ok(Self::F16),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "I8" => Ok(Self::I8),
            "U8" => Ok(Self::U8),
            "I32" => Ok(Self::I32),
            "I64" => Ok(Self::I64),
            other => Err(format!("unsupported safetensors dtype '{other}'")),
        }
    }

    /// Returns the storage size in bytes of a single element of this dtype.
    pub const fn elem_size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::Bf16 | Self::F16 => 2,
            Self::F8E4M3 | Self::I8 | Self::U8 => 1,
            Self::I64 => 8,
        }
    }
}

/// Converts an IEEE-754 binary16 (`f16`) bit pattern to `f32` losslessly.
#[inline]
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits & 0x8000)) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x03FF;

    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            // Subnormal: (-1)^s * mant * 2^-24
            let mut m = u32::from(mant);
            let mut e: u32 = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            let f32_mant = (m & 0x03FF) << 13;
            f32::from_bits(sign | (e << 23) | f32_mant)
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            // Quiet NaN preserving payload bits
            f32::from_bits(sign | 0x7FC0_0000 | (u32::from(mant) << 13))
        }
    } else {
        let f32_exp = (u32::from(exp) + 112) << 23;
        let f32_mant = u32::from(mant) << 13;
        f32::from_bits(sign | f32_exp | f32_mant)
    }
}

/// Converts an `f32` to IEEE-754 binary16 (`f16`) using exact round-to-nearest-even (RNE).
#[inline]
pub(crate) fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs_bits = bits & 0x7FFF_FFFF;

    // NaN -> quiet NaN (never convert NaN into Inf)
    if abs_bits > 0x7F80_0000 {
        let payload = ((abs_bits >> 13) as u16) & 0x03FF;
        return sign | 0x7E00 | payload;
    }
    // Infinity
    if abs_bits == 0x7F80_0000 {
        return sign | 0x7C00;
    }
    // Signed zero
    if abs_bits == 0 {
        return sign;
    }

    let f32_exp = (abs_bits >> 23) & 0xFF;
    if f32_exp > 142 {
        // Magnitude >= 2^16 overflows to signed infinity
        return sign | 0x7C00;
    }
    if f32_exp >= 113 {
        // Normal f16 range [2^-14, 65504] with exact RNE rounding over 13 dropped bits
        let lsb = (abs_bits >> 13) & 1;
        let rounded = abs_bits + 0x0000_0FFF + lsb;
        let r_exp = (rounded >> 23) & 0xFF;
        if r_exp > 142 {
            return sign | 0x7C00;
        }
        let h_exp = ((r_exp - 112) as u16) << 10;
        let h_mant = ((rounded >> 13) as u16) & 0x03FF;
        sign | h_exp | h_mant
    } else if f32_exp >= 102 {
        // Subnormal f16 range [2^-25, 2^-14) with RNE (including carry into min normal 0x0400)
        let sig = (abs_bits & 0x007F_FFFF) | 0x0080_0000;
        let shift = 126 - f32_exp; // in 14..=24
        let q = sig >> shift;
        let mask = (1u32 << shift) - 1;
        let rem = sig & mask;
        let half = 1u32 << (shift - 1);
        let round_up = u32::from(rem > half || (rem == half && (q & 1) == 1));
        sign | ((q + round_up) as u16)
    } else {
        // |val| < 2^-25 underflows strictly to signed zero
        sign
    }
}

fn encode_tensor_bytes(data: &[f32], dtype: SafeTensorsDType, out: &mut Vec<u8>) {
    match dtype {
        SafeTensorsDType::F32 => {
            for &v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        SafeTensorsDType::Bf16 => {
            for &v in data {
                out.extend_from_slice(&Bf16::from_f32(v).to_bits().to_le_bytes());
            }
        }
        SafeTensorsDType::F16 => {
            for &v in data {
                out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
        }
        SafeTensorsDType::F8E4M3 => {
            for &v in data {
                out.push(Fp8E4M3::from_f32(v).to_bits());
            }
        }
        SafeTensorsDType::I8 => {
            for &v in data {
                let q = v.round().clamp(f32::from(i8::MIN), f32::from(i8::MAX)) as i8;
                out.push(q as u8);
            }
        }
        SafeTensorsDType::U8 => {
            for &v in data {
                let q = v.round().clamp(0.0, f32::from(u8::MAX)) as u8;
                out.push(q);
            }
        }
        SafeTensorsDType::I32 => {
            for &v in data {
                let q = f64::from(v)
                    .round()
                    .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
                out.extend_from_slice(&q.to_le_bytes());
            }
        }
        SafeTensorsDType::I64 => {
            for &v in data {
                let q = f64::from(v).round().clamp(i64::MIN as f64, i64::MAX as f64) as i64;
                out.extend_from_slice(&q.to_le_bytes());
            }
        }
    }
}

fn decode_tensor_bytes(raw: &[u8], dtype: SafeTensorsDType, count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    match dtype {
        SafeTensorsDType::F32 => {
            for ch in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
        }
        SafeTensorsDType::Bf16 => {
            for ch in raw.chunks_exact(2) {
                out.push(Bf16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32());
            }
        }
        SafeTensorsDType::F16 => {
            for ch in raw.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
            }
        }
        SafeTensorsDType::F8E4M3 => {
            for &b in raw {
                out.push(Fp8E4M3::from_bits(b).to_f32());
            }
        }
        SafeTensorsDType::I8 => {
            for &b in raw {
                out.push(f32::from(b as i8));
            }
        }
        SafeTensorsDType::U8 => {
            for &b in raw {
                out.push(f32::from(b));
            }
        }
        SafeTensorsDType::I32 => {
            for ch in raw.chunks_exact(4) {
                out.push(i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as f32);
            }
        }
        SafeTensorsDType::I64 => {
            for ch in raw.chunks_exact(8) {
                let v =
                    i64::from_le_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]);
                out.push(v as f32);
            }
        }
    }
    out
}

// --- Zero-dependency RFC 8259 JSON serializer & parser ---

fn write_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[derive(Debug, Clone)]
enum JsonValue {
    Null,
    Bool,
    UInt(u64),
    NegInt,
    Float,
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_root(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        let v = self.parse_value(0)?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(format!(
                "trailing characters in safetensors JSON header at byte {}",
                self.pos
            ));
        }
        Ok(v)
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > 32 {
            return Err("safetensors JSON nesting depth exceeded".to_string());
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(JsonValue::Str),
            Some(b't') => {
                self.expect_literal(b"true")?;
                Ok(JsonValue::Bool)
            }
            Some(b'f') => {
                self.expect_literal(b"false")?;
                Ok(JsonValue::Bool)
            }
            Some(b'n') => {
                self.expect_literal(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(c) => Err(format!(
                "unexpected byte '{}' ({c:#x}) in safetensors JSON at offset {}",
                c as char, self.pos
            )),
            None => Err("unexpected EOF in safetensors JSON header".to_string()),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes.len() - self.pos < lit.len()
            || &self.bytes[self.pos..self.pos + lit.len()] != lit
        {
            return Err(format!(
                "malformed literal in safetensors JSON at offset {}",
                self.pos
            ));
        }
        self.pos += lit.len();
        Ok(())
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!(
                    "expected string key in safetensors JSON object at offset {}",
                    self.pos
                ));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!(
                    "expected ':' after key '{key}' in safetensors JSON at offset {}",
                    self.pos
                ));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => {
                    return Err(format!(
                        "expected ',' or '}}' in safetensors JSON object at offset {}",
                        self.pos
                    ));
                }
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let val = self.parse_value(depth)?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(format!(
                        "expected ',' or ']' in safetensors JSON array at offset {}",
                        self.pos
                    ));
                }
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.bytes.len() - self.pos < 4 {
            return Err("truncated \\uXXXX escape in safetensors JSON".to_string());
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "invalid utf-8 in \\uXXXX escape".to_string())?;
        let val = u16::from_str_radix(s, 16)
            .map_err(|_| format!("invalid hex escape '\\u{s}' in safetensors JSON"))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err("unterminated escape sequence in safetensors JSON".to_string());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0C'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.len() - self.pos < 2
                                || self.bytes[self.pos] != b'\\'
                                || self.bytes[self.pos + 1] != b'u'
                            {
                                return Err("unpaired high surrogate in safetensors JSON string"
                                    .to_string());
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(
                                    "invalid low surrogate in safetensors JSON string".to_string()
                                );
                            }
                            let cp = 0x10000
                                + ((u32::from(code) - 0xD800) << 10)
                                + (u32::from(low) - 0xDC00);
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| "invalid unicode scalar".to_string())?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(
                                "unexpected low surrogate in safetensors JSON string".to_string()
                            );
                        } else {
                            let ch = char::from_u32(u32::from(code))
                                .ok_or_else(|| "invalid unicode scalar".to_string())?;
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(format!(
                            "invalid escape '\\{}' in safetensors JSON string",
                            other as char
                        ));
                    }
                }
            } else if b < 0x20 {
                return Err(format!(
                    "unescaped control byte {b:#x} in safetensors JSON string"
                ));
            } else {
                // Scan a run of unescaped UTF-8 bytes
                let start = self.pos;
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    if c == b'"' || c == b'\\' || c < 0x20 {
                        break;
                    }
                    self.pos += 1;
                }
                let slice = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|e| format!("invalid UTF-8 in safetensors JSON string: {e}"))?;
                out.push_str(slice);
            }
        }
        Err("unterminated string in safetensors JSON header".to_string())
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        let neg = if self.peek() == Some(b'-') {
            self.pos += 1;
            true
        } else {
            false
        };
        if !matches!(self.peek(), Some(b'0'..=b'9')) {
            return Err(format!(
                "invalid number in safetensors JSON at offset {start}"
            ));
        }
        if self.peek() == Some(b'0') {
            self.pos += 1;
            if matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!(
                    "leading zero in number in safetensors JSON at offset {start}"
                ));
            }
        } else {
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!(
                    "missing fractional digits in safetensors JSON at offset {start}"
                ));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!(
                    "missing exponent digits in safetensors JSON at offset {start}"
                ));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid utf-8 in JSON number".to_string())?;
        if is_float {
            let _ = s
                .parse::<f64>()
                .map_err(|e| format!("invalid float '{s}' in safetensors JSON: {e}"))?;
            Ok(JsonValue::Float)
        } else if neg {
            let _ = s
                .parse::<i64>()
                .map_err(|e| format!("invalid signed int '{s}' in safetensors JSON: {e}"))?;
            Ok(JsonValue::NegInt)
        } else {
            let u = s
                .parse::<u64>()
                .map_err(|e| format!("invalid unsigned int '{s}' in safetensors JSON: {e}"))?;
            Ok(JsonValue::UInt(u))
        }
    }
}

fn json_as_usize(v: &JsonValue, ctx: &str) -> Result<usize, String> {
    match *v {
        JsonValue::UInt(n) => {
            usize::try_from(n).map_err(|_| format!("{ctx}: value {n} overflows usize"))
        }
        _ => Err(format!("{ctx}: expected non-negative integer")),
    }
}

/// Serializes `state` into HuggingFace `safetensors` binary bytes using element type `dtype`.
///
/// Any entries in `state.metadata` are preserved and merged with `metadata` (with `metadata`
/// taking precedence on duplicate keys) into the JSON `"__metadata__"` object.
pub fn save_safetensors_bytes(
    state: &StateDict,
    dtype: SafeTensorsDType,
    metadata: Option<&BTreeMap<String, String>>,
) -> Result<Vec<u8>, String> {
    let mut merged_meta: BTreeMap<String, String> = state.metadata.clone();
    if let Some(extra) = metadata {
        for (k, v) in extra {
            merged_meta.insert(k.clone(), v.clone());
        }
    }

    let elem_size = dtype.elem_size();
    let mut total_payload = 0usize;
    let mut descriptors: Vec<(&str, &[usize], usize, usize)> =
        Vec::with_capacity(state.tensors.len());

    for (name, tensor) in &state.tensors {
        if name == "__metadata__" {
            return Err("tensor name '__metadata__' is reserved by safetensors".to_string());
        }
        let n_elems = tensor
            .shape()
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| format!("tensor '{name}' shape {:?} overflows numel", tensor.shape()))?;
        let n_bytes = n_elems
            .checked_mul(elem_size)
            .ok_or_else(|| format!("tensor '{name}' byte length overflows usize"))?;
        let begin = total_payload;
        let end = begin
            .checked_add(n_bytes)
            .ok_or_else(|| format!("tensor '{name}' offset overflows usize"))?;
        descriptors.push((name.as_str(), tensor.shape(), begin, end));
        total_payload = end;
    }

    // Build deterministic JSON header
    let mut header = String::new();
    header.push('{');
    let mut first = true;

    if !merged_meta.is_empty() {
        first = false;
        header.push_str("\"__metadata__\":{");
        for (i, (k, v)) in merged_meta.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            write_json_string(&mut header, k);
            header.push(':');
            write_json_string(&mut header, v);
        }
        header.push('}');
    }

    let dtype_tag = dtype.as_str();
    for &(name, shape, begin, end) in &descriptors {
        if !first {
            header.push(',');
        }
        first = false;
        write_json_string(&mut header, name);
        header.push_str(":{\"dtype\":\"");
        header.push_str(dtype_tag);
        header.push_str("\",\"shape\":[");
        for (i, &d) in shape.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            use std::fmt::Write as _;
            let _ = write!(header, "{d}");
        }
        header.push_str("],\"data_offsets\":[");
        {
            use std::fmt::Write as _;
            let _ = write!(header, "{begin},{end}");
        }
        header.push_str("]}");
    }
    header.push('}');

    let header_bytes = header.as_bytes();
    let header_len = header_bytes.len() as u64;
    if header_len > MAX_HEADER_SIZE {
        return Err(format!(
            "safetensors header length {header_len} exceeds max {MAX_HEADER_SIZE}"
        ));
    }

    let mut out = Vec::with_capacity(8 + header_bytes.len() + total_payload);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(header_bytes);

    for tensor in state.tensors.values() {
        let data = tensor.data_read();
        encode_tensor_bytes(&data, dtype, &mut out);
    }

    debug_assert_eq!(out.len(), 8 + header_bytes.len() + total_payload);
    Ok(out)
}

/// Atomically writes `state` in HuggingFace `safetensors` format by writing + syncing
/// `<path>.tmp` and renaming over `path`.
pub fn save_safetensors_atomic(
    path: &Path,
    state: &StateDict,
    dtype: SafeTensorsDType,
    metadata: Option<&BTreeMap<String, String>>,
) -> Result<(), String> {
    let bytes = save_safetensors_bytes(state, dtype, metadata)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory '{}': {e}", parent.display()))?;
        }
    }

    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp_path = PathBuf::from(tmp_os);

    {
        let file = File::create(&tmp_path)
            .map_err(|e| format!("failed to create temp file '{}': {e}", tmp_path.display()))?;
        let mut writer = BufWriter::new(file);
        writer
            .write_all(&bytes)
            .map_err(|e| format!("failed to write '{}': {e}", tmp_path.display()))?;
        writer
            .flush()
            .map_err(|e| format!("failed to flush '{}': {e}", tmp_path.display()))?;
        writer
            .into_inner()
            .map_err(|e| format!("failed to unwrap writer: {}", e.into_error()))?
            .sync_all()
            .map_err(|e| format!("failed to sync '{}': {e}", tmp_path.display()))?;
    }

    fs::rename(&tmp_path, path).map_err(|e| {
        format!(
            "failed to rename '{}' -> '{}': {e}",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(())
}

/// Parses a HuggingFace `safetensors` binary buffer into a SoftMush [`StateDict`] (decoded to
/// `f32`) and its extracted `"__metadata__"` map.
///
/// Enforces strict header size, UTF-8, JSON schema, checked `numel * elem_size` overflow,
/// in-bounds offset, and non-overlapping payload range validation.
pub fn load_safetensors_bytes(
    bytes: &[u8],
) -> Result<(StateDict, BTreeMap<String, String>), String> {
    if bytes.len() < 8 {
        return Err(format!(
            "safetensors buffer too short ({} bytes, need at least 8)",
            bytes.len()
        ));
    }

    let header_len_u64 = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    if header_len_u64 == 0 {
        return Err("safetensors header length is 0".to_string());
    }
    if header_len_u64 > MAX_HEADER_SIZE {
        return Err(format!(
            "safetensors header length {header_len_u64} exceeds maximum {MAX_HEADER_SIZE}"
        ));
    }
    let header_len = usize::try_from(header_len_u64)
        .map_err(|_| format!("safetensors header length {header_len_u64} overflows usize"))?;
    let data_start = 8usize
        .checked_add(header_len)
        .ok_or_else(|| "safetensors header offset overflows usize".to_string())?;
    if data_start > bytes.len() {
        return Err(format!(
            "safetensors header length {header_len} exceeds buffer size {}",
            bytes.len()
        ));
    }

    let header_str = std::str::from_utf8(&bytes[8..data_start])
        .map_err(|e| format!("safetensors header is not valid UTF-8: {e}"))?;
    let root = JsonParser::new(header_str).parse_root()?;
    let entries = match root {
        JsonValue::Object(entries) => entries,
        _ => return Err("safetensors JSON header must be a top-level object".to_string()),
    };

    let data_region = &bytes[data_start..];
    let data_len = data_region.len();

    let mut metadata = BTreeMap::new();
    struct ParsedTensor {
        name: String,
        dtype: SafeTensorsDType,
        shape: Vec<usize>,
        numel: usize,
        begin: usize,
        end: usize,
    }
    let mut parsed = Vec::new();
    let mut seen_names = std::collections::BTreeSet::new();

    for (key, val) in entries {
        if key == "__metadata__" {
            let meta_entries = match val {
                JsonValue::Object(m) => m,
                _ => return Err("safetensors '__metadata__' must be a JSON object".to_string()),
            };
            for (mk, mv) in meta_entries {
                match mv {
                    JsonValue::Str(s) => {
                        metadata.insert(mk, s);
                    }
                    _ => {
                        return Err(format!(
                            "safetensors '__metadata__' entry '{mk}' must be a string"
                        ));
                    }
                }
            }
            continue;
        }

        if !seen_names.insert(key.clone()) {
            return Err(format!(
                "duplicate tensor entry '{key}' in safetensors header"
            ));
        }

        let fields = match val {
            JsonValue::Object(f) => f,
            _ => {
                return Err(format!(
                    "safetensors tensor entry '{key}' must be a JSON object"
                ));
            }
        };

        let mut dtype_opt: Option<SafeTensorsDType> = None;
        let mut shape_opt: Option<Vec<usize>> = None;
        let mut offsets_opt: Option<(usize, usize)> = None;

        for (fk, fv) in fields {
            match fk.as_str() {
                "dtype" => match fv {
                    JsonValue::Str(s) => {
                        dtype_opt = Some(SafeTensorsDType::from_str_tag(&s)?);
                    }
                    _ => {
                        return Err(format!(
                            "safetensors tensor '{key}' field 'dtype' must be a string"
                        ));
                    }
                },
                "shape" => match fv {
                    JsonValue::Array(arr) => {
                        let mut dims = Vec::with_capacity(arr.len());
                        for item in &arr {
                            dims.push(json_as_usize(
                                item,
                                &format!("safetensors tensor '{key}' shape"),
                            )?);
                        }
                        shape_opt = Some(dims);
                    }
                    _ => {
                        return Err(format!(
                            "safetensors tensor '{key}' field 'shape' must be an array"
                        ));
                    }
                },
                "data_offsets" => match fv {
                    JsonValue::Array(arr) if arr.len() == 2 => {
                        let begin = json_as_usize(
                            &arr[0],
                            &format!("safetensors tensor '{key}' data_offsets[0]"),
                        )?;
                        let end = json_as_usize(
                            &arr[1],
                            &format!("safetensors tensor '{key}' data_offsets[1]"),
                        )?;
                        offsets_opt = Some((begin, end));
                    }
                    _ => {
                        return Err(format!(
                            "safetensors tensor '{key}' field 'data_offsets' must be a 2-element array"
                        ));
                    }
                },
                _ => {
                    // Ignore unknown extension fields if present
                }
            }
        }

        let dtype = dtype_opt
            .ok_or_else(|| format!("safetensors tensor '{key}' missing required field 'dtype'"))?;
        let shape = shape_opt
            .ok_or_else(|| format!("safetensors tensor '{key}' missing required field 'shape'"))?;
        let (begin, end) = offsets_opt.ok_or_else(|| {
            format!("safetensors tensor '{key}' missing required field 'data_offsets'")
        })?;

        if begin > end {
            return Err(format!(
                "safetensors tensor '{key}' has inverted offsets [{begin}, {end}]"
            ));
        }
        if end > data_len {
            return Err(format!(
                "safetensors tensor '{key}' offsets [{begin}, {end}] exceed payload length {data_len}"
            ));
        }

        let n_elems = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| format!("safetensors tensor '{key}' shape {shape:?} overflows numel"))?;
        let expected_bytes = n_elems
            .checked_mul(dtype.elem_size())
            .ok_or_else(|| format!("safetensors tensor '{key}' byte size overflows usize"))?;
        let actual_bytes = end - begin;
        if actual_bytes != expected_bytes {
            return Err(format!(
                "safetensors tensor '{key}' byte length mismatch: offsets span {actual_bytes} bytes, expected {expected_bytes} for shape {shape:?} and dtype {:?}",
                dtype
            ));
        }

        parsed.push(ParsedTensor {
            name: key,
            dtype,
            shape,
            numel: n_elems,
            begin,
            end,
        });
    }

    // Validate non-overlapping tensor byte ranges
    let mut intervals: Vec<(usize, usize, &str)> = parsed
        .iter()
        .map(|p| (p.begin, p.end, p.name.as_str()))
        .collect();
    intervals.sort_by_key(|&(b, e, _)| (b, e));
    for win in intervals.windows(2) {
        let (_, prev_end, prev_name) = win[0];
        let (curr_begin, _, curr_name) = win[1];
        if curr_begin < prev_end {
            return Err(format!(
                "safetensors tensors '{prev_name}' and '{curr_name}' have overlapping data_offsets"
            ));
        }
    }

    let mut state = StateDict::new();
    state.metadata = metadata.clone();
    for p in parsed {
        let vals = decode_tensor_bytes(&data_region[p.begin..p.end], p.dtype, p.numel);
        state.insert(p.name, Tensor::from_vec(vals, &p.shape));
    }

    Ok((state, metadata))
}

/// Reads and parses a HuggingFace `safetensors` file from disk.
pub fn load_safetensors(path: &Path) -> Result<(StateDict, BTreeMap<String, String>), String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    load_safetensors_bytes(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_f16_exhaustive_roundtrip_and_rne() {
        // Special values
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f32_to_f16(-2.0), 0xC000);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
        assert_eq!(f32_to_f16(65520.0), 0x7C00); // RNE midpoint -> +inf
        assert_eq!(f32_to_f16(65519.0), 0x7BFF); // rounds down to 65504
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());

        // Min positive subnormal 2^-24
        let min_sub = f32::from_bits((127 - 24) << 23);
        assert_eq!(f32_to_f16(min_sub), 0x0001);
        assert_eq!(f16_to_f32(0x0001), min_sub);
        // Half of min subnormal -> ties to even (0)
        assert_eq!(f32_to_f16(min_sub * 0.5), 0x0000);
        // 1.5 * min subnormal -> ties to even (2)
        assert_eq!(f32_to_f16(min_sub * 1.5), 0x0002);
        // 2.5 * min subnormal -> ties to even (2)
        assert_eq!(f32_to_f16(min_sub * 2.5), 0x0002);
        // Min normal 2^-14
        let min_norm = f32::from_bits((127 - 14) << 23);
        assert_eq!(f32_to_f16(min_norm), 0x0400);
        assert_eq!(f16_to_f32(0x0400), min_norm);

        // Exhaustive 65,536-value round-trip
        for bits in 0u16..=u16::MAX {
            let f = f16_to_f32(bits);
            let exp = (bits >> 10) & 0x1F;
            let mant = bits & 0x03FF;
            if exp == 31 && mant != 0 {
                assert!(f.is_nan(), "expected NaN for f16 {bits:#06x}");
                let rt = f32_to_f16(f);
                assert!((rt & 0x7C00) == 0x7C00 && (rt & 0x03FF) != 0);
            } else {
                let rt = f32_to_f16(f);
                assert_eq!(
                    rt, bits,
                    "f16 round-trip mismatch at {bits:#06x}: f32={f}, got {rt:#06x}"
                );
            }
        }
    }

    #[test]
    fn test_safetensors_framing_and_dtypes_roundtrip() {
        let mut sd = StateDict::new();
        sd.insert(
            "layer.weight",
            Tensor::from_vec(vec![0.0, 1.0, -1.5, 3.25, 0.125, -42.5], &[2, 3]),
        );
        sd.insert("bias", Tensor::from_vec(vec![0.5, -0.25, 2.0], &[3]));
        sd.insert("scalar", Tensor::scalar(7.5));

        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "pt".to_string());
        meta.insert(
            "note".to_string(),
            "line1\nline2\t\"quoted\"\\slash".to_string(),
        );

        // Exact F32 roundtrip + framing check
        let bytes = save_safetensors_bytes(&sd, SafeTensorsDType::F32, Some(&meta)).unwrap();
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        assert!(header_len > 0);
        let payload_len = bytes.len() - 8 - header_len;
        assert_eq!(payload_len, (6 + 3 + 1) * 4);
        let header_str = std::str::from_utf8(&bytes[8..8 + header_len]).unwrap();
        assert!(header_str.contains("\"__metadata__\""));
        assert!(header_str.contains("\"dtype\":\"F32\""));

        let (loaded, loaded_meta) = load_safetensors_bytes(&bytes).unwrap();
        assert_eq!(loaded_meta, meta);
        assert_eq!(loaded.metadata, meta);
        for (k, orig) in &sd.tensors {
            let got = loaded.get(k).expect("missing tensor");
            assert_eq!(got.shape(), orig.shape());
            assert_eq!(got.to_vec(), orig.to_vec());
        }

        // BF16, F16, F8_E4M3 roundtrips
        for (dtype, tol) in [
            (SafeTensorsDType::Bf16, 0.15f32),
            (SafeTensorsDType::F16, 0.01f32),
            (SafeTensorsDType::F8E4M3, 2.6f32),
        ] {
            let b = save_safetensors_bytes(&sd, dtype, Some(&meta)).unwrap();
            let hlen = u64::from_le_bytes(b[0..8].try_into().unwrap()) as usize;
            assert_eq!(b.len() - 8 - hlen, (6 + 3 + 1) * dtype.elem_size());
            let (ld, lm) = load_safetensors_bytes(&b).unwrap();
            assert_eq!(lm, meta);
            for (k, orig) in &sd.tensors {
                let got = ld.get(k).unwrap();
                assert_eq!(got.shape(), orig.shape());
                for (&a, &c) in orig.to_vec().iter().zip(got.to_vec().iter()) {
                    assert!(
                        (a - c).abs() <= tol,
                        "dtype {dtype:?} tensor '{k}': orig={a}, got={c}, diff={}",
                        (a - c).abs()
                    );
                }
            }
        }

        // Integer dtypes roundtrip
        let mut int_sd = StateDict::new();
        int_sd.insert("ints", Tensor::from_vec(vec![0.0, 1.0, 42.0, 127.0], &[4]));
        for dtype in [
            SafeTensorsDType::I8,
            SafeTensorsDType::U8,
            SafeTensorsDType::I32,
            SafeTensorsDType::I64,
        ] {
            let b = save_safetensors_bytes(&int_sd, dtype, None).unwrap();
            let (ld, lm) = load_safetensors_bytes(&b).unwrap();
            assert!(lm.is_empty());
            assert_eq!(
                ld.get("ints").unwrap().to_vec(),
                vec![0.0, 1.0, 42.0, 127.0]
            );
        }
    }

    #[test]
    fn test_safetensors_atomic_file_roundtrip() {
        let mut sd = StateDict::new();
        sd.insert("w", Tensor::from_vec(vec![1.25, -2.5, 3.75, 0.5], &[2, 2]));
        let mut meta = BTreeMap::new();
        meta.insert("arch".to_string(), "CausalDecayLM".to_string());

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("softmush_test_{nanos}.safetensors"));
        save_safetensors_atomic(&path, &sd, SafeTensorsDType::F16, Some(&meta)).unwrap();
        let (loaded, loaded_meta) = load_safetensors(&path).unwrap();
        let _ = fs::remove_file(&path);

        assert_eq!(
            loaded_meta.get("arch").map(|s| s.as_str()),
            Some("CausalDecayLM")
        );
        assert_eq!(
            loaded.get("w").unwrap().to_vec(),
            vec![1.25, -2.5, 3.75, 0.5]
        );
    }

    #[test]
    fn test_safetensors_malformed_headers_rejected() {
        // 1. Too short
        assert!(load_safetensors_bytes(&[1, 2, 3]).is_err());

        // 2. Header length exceeds buffer
        let mut bad = Vec::new();
        bad.extend_from_slice(&1000u64.to_le_bytes());
        bad.extend_from_slice(b"{}");
        assert!(load_safetensors_bytes(&bad).is_err());

        // 3. Header length exceeds MAX_HEADER_SIZE / u64::MAX overflow
        let mut bad_overflow = Vec::new();
        bad_overflow.extend_from_slice(&u64::MAX.to_le_bytes());
        bad_overflow.extend_from_slice(b"{}");
        assert!(load_safetensors_bytes(&bad_overflow).is_err());

        // Helper to pack arbitrary JSON header + payload
        let pack = |json: &str, payload: &[u8]| {
            let mut v = Vec::new();
            v.extend_from_slice(&(json.len() as u64).to_le_bytes());
            v.extend_from_slice(json.as_bytes());
            v.extend_from_slice(payload);
            v
        };

        // 4. Out-of-bounds offset
        let oob = pack(
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
            &[0u8; 4],
        );
        assert!(load_safetensors_bytes(&oob).is_err());

        // 5. Inverted offsets
        let inv = pack(
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[8,0]}}"#,
            &[0u8; 8],
        );
        assert!(load_safetensors_bytes(&inv).is_err());

        // 6. Shape numel overflow
        let shape_ovf = pack(
            r#"{"a":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,0]}}"#,
            &[],
        );
        assert!(load_safetensors_bytes(&shape_ovf).is_err());

        // 7. Byte length mismatch vs shape * elem_size
        let mismatch = pack(
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
            &[0u8; 8],
        );
        assert!(load_safetensors_bytes(&mismatch).is_err());

        // 8. Overlapping tensor offsets
        let overlap = pack(
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#,
            &[0u8; 12],
        );
        assert!(load_safetensors_bytes(&overlap).is_err());

        // 9. Unknown dtype
        let bad_dtype = pack(
            r#"{"a":{"dtype":"COMPLEX128","shape":[1],"data_offsets":[0,16]}}"#,
            &[0u8; 16],
        );
        assert!(load_safetensors_bytes(&bad_dtype).is_err());
    }
}
