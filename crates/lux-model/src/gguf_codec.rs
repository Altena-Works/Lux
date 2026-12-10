//! Pure-Rust zero-dependency GGUF v2/v3 binary reader, writer, multi-shard resolver, and
//! `.photon-r.gguf` sidecar writer with `force_fresh` overwrite guard.
//!
//! Mirrors `src/photon_r/gguf/codec.py` with zero external crates and zero `unsafe`.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::ModelError;

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
pub const DEFAULT_MAX_ARRAY_ELEMS: u64 = 2048;

// GGUF metadata value type codes (spec v3)
pub const GGUF_TYPE_UINT8: u32 = 0;
pub const GGUF_TYPE_INT8: u32 = 1;
pub const GGUF_TYPE_UINT16: u32 = 2;
pub const GGUF_TYPE_INT16: u32 = 3;
pub const GGUF_TYPE_UINT32: u32 = 4;
pub const GGUF_TYPE_INT32: u32 = 5;
pub const GGUF_TYPE_FLOAT32: u32 = 6;
pub const GGUF_TYPE_BOOL: u32 = 7;
pub const GGUF_TYPE_STRING: u32 = 8;
pub const GGUF_TYPE_ARRAY: u32 = 9;
pub const GGUF_TYPE_UINT64: u32 = 10;
pub const GGUF_TYPE_INT64: u32 = 11;
pub const GGUF_TYPE_FLOAT64: u32 = 12;

// GGML tensor type codes (dense float subset)
pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_BF16: u32 = 30;

/// Typed GGUF metadata KV value.
#[derive(Clone, Debug, PartialEq)]
pub enum GgufValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    SkippedArray { elem_type: u32, count: u64 },
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::Uint8(v) => Some(u64::from(v)),
            Self::Uint16(v) => Some(u64::from(v)),
            Self::Uint32(v) => Some(u64::from(v)),
            Self::Uint64(v) => Some(v),
            Self::Int8(v) if v >= 0 => Some(v as u64),
            Self::Int16(v) if v >= 0 => Some(v as u64),
            Self::Int32(v) if v >= 0 => Some(v as u64),
            Self::Int64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Float32(v) => Some(f64::from(v)),
            Self::Float64(v) => Some(v),
            _ => self.as_u64().map(|v| v as f64),
        }
    }

    fn type_code(&self) -> Result<u32, ModelError> {
        match self {
            Self::Uint8(_) => Ok(GGUF_TYPE_UINT8),
            Self::Int8(_) => Ok(GGUF_TYPE_INT8),
            Self::Uint16(_) => Ok(GGUF_TYPE_UINT16),
            Self::Int16(_) => Ok(GGUF_TYPE_INT16),
            Self::Uint32(_) => Ok(GGUF_TYPE_UINT32),
            Self::Int32(_) => Ok(GGUF_TYPE_INT32),
            Self::Float32(_) => Ok(GGUF_TYPE_FLOAT32),
            Self::Bool(_) => Ok(GGUF_TYPE_BOOL),
            Self::String(_) => Ok(GGUF_TYPE_STRING),
            Self::Array(_) => Ok(GGUF_TYPE_ARRAY),
            Self::Uint64(_) => Ok(GGUF_TYPE_UINT64),
            Self::Int64(_) => Ok(GGUF_TYPE_INT64),
            Self::Float64(_) => Ok(GGUF_TYPE_FLOAT64),
            Self::SkippedArray { .. } => Err(ModelError::GgufFormat(
                "cannot serialize SkippedArray placeholder".into(),
            )),
        }
    }
}

/// Directory entry for one tensor inside a GGUF file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GGUFTensorInfo {
    pub name: String,
    /// GGML dimension order (innermost dimension first).
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// Byte offset relative to start of the tensor data section.
    pub offset: u64,
}

/// Parsed GGUF v2/v3 file header, metadata KV map, and tensor directory.
#[derive(Clone, Debug, PartialEq)]
pub struct GGUFHeader {
    pub path: PathBuf,
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: Vec<GGUFTensorInfo>,
    pub data_offset: u64,
    pub alignment: u64,
}

impl GGUFHeader {
    pub fn architecture(&self) -> &str {
        self.metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .unwrap_or("unknown")
    }

    pub fn has_embedded_photon(&self) -> bool {
        self.metadata
            .get("photon_r.enabled")
            .and_then(GgufValue::as_bool)
            .unwrap_or(false)
    }

    /// Reads `nbytes` of raw tensor payload directly from this GGUF file.
    pub fn read_tensor_raw(&self, name: &str, nbytes: usize) -> Result<Vec<u8>, ModelError> {
        let info = self
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| ModelError::TensorNotFound(name.to_string()))?;
        let abs_off = self
            .data_offset
            .checked_add(info.offset)
            .ok_or_else(|| ModelError::GgufFormat("tensor offset overflow".into()))?;
        let mut f = File::open(&self.path)?;
        f.seek(SeekFrom::Start(abs_off))?;
        let mut buf = vec![0u8; nbytes];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }
}

/// Summary for a single shard in a single-file or multi-shard GGUF set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GGUFShardInfo {
    pub index: usize,
    pub path: PathBuf,
    pub file_size: u64,
    pub tensor_count: u64,
    pub data_offset: u64,
    pub alignment: u64,
}

/// Exact shard and byte location of a tensor inside a sharded GGUF model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GGUFTensorLocation {
    pub shard_index: usize,
    pub shard_path: PathBuf,
    pub info: GGUFTensorInfo,
    pub absolute_offset: u64,
}

/// Unified zero-copy index spanning all shards of a split GGUF (or a single GGUF).
#[derive(Clone, Debug)]
pub struct ShardedGGUFIndex {
    pub primary_path: PathBuf,
    pub primary_header: GGUFHeader,
    pub split_count: usize,
    pub shards: Vec<GGUFShardInfo>,
    pub missing_indices: Vec<usize>,
    pub total_bytes: u64,
    pub total_tensors: u64,
    pub expected_total_tensors: Option<u64>,
    pub tensor_map: BTreeMap<String, GGUFTensorLocation>,
}

impl ShardedGGUFIndex {
    pub fn is_sharded(&self) -> bool {
        self.split_count > 1
    }

    pub fn complete(&self) -> bool {
        if !self.missing_indices.is_empty() || self.shards.len() != self.split_count {
            return false;
        }
        if let Some(exp) = self.expected_total_tensors {
            if self.total_tensors != exp {
                return false;
            }
        }
        true
    }

    /// Reads `nbytes` of raw tensor payload directly from the owning shard.
    pub fn read_tensor_raw(&self, name: &str, nbytes: usize) -> Result<Vec<u8>, ModelError> {
        let loc = self
            .tensor_map
            .get(name)
            .ok_or_else(|| ModelError::TensorNotFound(name.to_string()))?;
        let mut f = File::open(&loc.shard_path)?;
        f.seek(SeekFrom::Start(loc.absolute_offset))?;
        let mut buf = vec![0u8; nbytes];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }
}

/// Result of [`resolve_gguf_shards`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedGgufShards {
    pub primary: PathBuf,
    pub shards: Vec<PathBuf>,
    pub split_count: usize,
    pub missing_indices: Vec<usize>,
}

/// Descriptor for writing a raw tensor into a GGUF v3 file.
pub struct GgufWriteTensor<'a> {
    pub name: &'a str,
    /// GGML dimension order (innermost dimension first).
    pub ggml_dims: &'a [u64],
    pub ggml_type: u32,
    pub raw_bytes: &'a [u8],
}

/// Pure-Rust parser for split GGUF filenames `<prefix>-<0000k>-of-<0000N>.gguf`.
/// Returns `Some((prefix, 1_based_idx, total))`.
pub fn parse_split_gguf_filename(file_name: &str) -> Option<(String, usize, usize)> {
    let lower = file_name.to_ascii_lowercase();
    if !lower.ends_with(".gguf") {
        return None;
    }
    let stem = &file_name[..file_name.len() - 5];
    // Expected suffix: "-DDDDD-of-DDDDD" (15 bytes)
    if stem.len() <= 15 {
        return None;
    }
    let split_pos = stem.len() - 15;
    let suffix = &stem[split_pos..];
    let sb = suffix.as_bytes();
    if sb[0] != b'-' || &sb[6..10] != b"-of-" {
        return None;
    }
    let idx_str = &suffix[1..6];
    let total_str = &suffix[10..15];
    if !idx_str.bytes().all(|b| b.is_ascii_digit())
        || !total_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let idx: usize = idx_str.parse().ok()?;
    let total: usize = total_str.parse().ok()?;
    if idx == 0 || total == 0 {
        return None;
    }
    Some((stem[..split_pos].to_string(), idx, total))
}

fn scalar_byte_size(vtype: u32) -> Option<u64> {
    match vtype {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => Some(1),
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => Some(2),
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => Some(4),
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => Some(8),
        _ => None,
    }
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, ModelError> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16, ModelError> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, ModelError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, ModelError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> Result<String, ModelError> {
    let len = read_u64(r)?;
    let len_usize = usize::try_from(len)
        .map_err(|_| ModelError::GgufFormat("GGUF string length exceeds usize".into()))?;
    let mut buf = vec![0u8; len_usize];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_value<R: Read + Seek>(
    r: &mut R,
    vtype: u32,
    max_array_elems: u64,
) -> Result<GgufValue, ModelError> {
    match vtype {
        GGUF_TYPE_UINT8 => Ok(GgufValue::Uint8(read_u8(r)?)),
        GGUF_TYPE_INT8 => Ok(GgufValue::Int8(read_u8(r)? as i8)),
        GGUF_TYPE_UINT16 => Ok(GgufValue::Uint16(read_u16(r)?)),
        GGUF_TYPE_INT16 => Ok(GgufValue::Int16(read_u16(r)? as i16)),
        GGUF_TYPE_UINT32 => Ok(GgufValue::Uint32(read_u32(r)?)),
        GGUF_TYPE_INT32 => Ok(GgufValue::Int32(read_u32(r)? as i32)),
        GGUF_TYPE_FLOAT32 => Ok(GgufValue::Float32(f32::from_bits(read_u32(r)?))),
        GGUF_TYPE_BOOL => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        GGUF_TYPE_STRING => Ok(GgufValue::String(read_string(r)?)),
        GGUF_TYPE_UINT64 => Ok(GgufValue::Uint64(read_u64(r)?)),
        GGUF_TYPE_INT64 => Ok(GgufValue::Int64(read_u64(r)? as i64)),
        GGUF_TYPE_FLOAT64 => Ok(GgufValue::Float64(f64::from_bits(read_u64(r)?))),
        GGUF_TYPE_ARRAY => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            if count > max_array_elems {
                if let Some(sz) = scalar_byte_size(elem_type) {
                    let skip = count
                        .checked_mul(sz)
                        .ok_or_else(|| ModelError::GgufFormat("array skip overflow".into()))?;
                    r.seek(SeekFrom::Current(i64::try_from(skip).map_err(|_| {
                        ModelError::GgufFormat("array skip exceeds i64".into())
                    })?))?;
                } else if elem_type == GGUF_TYPE_STRING {
                    for _ in 0..count {
                        let slen = read_u64(r)?;
                        r.seek(SeekFrom::Current(i64::try_from(slen).map_err(|_| {
                            ModelError::GgufFormat("string skip exceeds i64".into())
                        })?))?;
                    }
                } else {
                    for _ in 0..count {
                        let _ = read_value(r, elem_type, max_array_elems)?;
                    }
                }
                return Ok(GgufValue::SkippedArray { elem_type, count });
            }
            let count_usize = usize::try_from(count)
                .map_err(|_| ModelError::GgufFormat("array length exceeds usize".into()))?;
            let mut items = Vec::with_capacity(count_usize);
            for _ in 0..count_usize {
                items.push(read_value(r, elem_type, max_array_elems)?);
            }
            Ok(GgufValue::Array(items))
        }
        _ => Err(ModelError::GgufFormat(format!(
            "unsupported GGUF metadata value type: {vtype}"
        ))),
    }
}

/// Parses a GGUF v2/v3 header, KV metadata map, and (optionally) tensor directory.
pub fn read_gguf_header(path: &Path, read_tensors: bool) -> Result<GGUFHeader, ModelError> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(ModelError::GgufFormat(format!(
            "invalid GGUF magic {:?} in {}",
            magic,
            path.display()
        )));
    }
    let version = read_u32(&mut f)?;
    if version != 2 && version != 3 {
        return Err(ModelError::GgufFormat(format!(
            "unsupported GGUF version {version} in {}",
            path.display()
        )));
    }
    let tensor_count = read_u64(&mut f)?;
    let kv_count = read_u64(&mut f)?;

    let mut metadata = BTreeMap::new();
    for _ in 0..kv_count {
        let key = read_string(&mut f)?;
        let vtype = read_u32(&mut f)?;
        let val = read_value(&mut f, vtype, DEFAULT_MAX_ARRAY_ELEMS)?;
        metadata.insert(key, val);
    }

    let mut tensors = Vec::new();
    if read_tensors {
        let tc_usize = usize::try_from(tensor_count)
            .map_err(|_| ModelError::GgufFormat("tensor_count exceeds usize".into()))?;
        tensors.reserve(tc_usize);
        for _ in 0..tc_usize {
            let name = read_string(&mut f)?;
            let n_dims = read_u32(&mut f)? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(read_u64(&mut f)?);
            }
            let ggml_type = read_u32(&mut f)?;
            let offset = read_u64(&mut f)?;
            tensors.push(GGUFTensorInfo {
                name,
                dims,
                ggml_type,
                offset,
            });
        }
    }

    let alignment = metadata
        .get("general.alignment")
        .and_then(GgufValue::as_u64)
        .filter(|&a| a > 0)
        .unwrap_or(GGUF_DEFAULT_ALIGNMENT);
    let pos = f.stream_position()?;
    let rem = pos % alignment;
    let data_offset = if rem == 0 {
        pos
    } else {
        pos.checked_add(alignment - rem)
            .ok_or_else(|| ModelError::GgufFormat("data_offset overflow".into()))?
    };

    Ok(GGUFHeader {
        path: path.to_path_buf(),
        version,
        tensor_count,
        kv_count,
        metadata,
        tensors,
        data_offset,
        alignment,
    })
}

/// Resolves a single GGUF file, any shard (`*-0000k-of-0000N.gguf`), or a shard directory into
/// its canonical primary shard (`00001`), present shard paths, declared `split_count`, and any
/// missing 0-based shard indices.
pub fn resolve_gguf_shards(
    path: &Path,
    require_complete: bool,
) -> Result<ResolvedGgufShards, ModelError> {
    let mut target = path.to_path_buf();
    if target.is_dir() {
        let mut candidates = Vec::new();
        for entry in fs::read_dir(&target)? {
            let p = entry?.path();
            if p.is_file() {
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    let lower = name.to_ascii_lowercase();
                    if lower.ends_with(".gguf") && !lower.ends_with(".photon-r.gguf") {
                        candidates.push(p);
                    }
                }
            }
        }
        candidates.sort();
        if candidates.is_empty() {
            return Err(ModelError::GgufFormat(format!(
                "no .gguf files found in directory: {}",
                target.display()
            )));
        }
        let split_cands: Vec<&PathBuf> = candidates
            .iter()
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .and_then(parse_split_gguf_filename)
                    .is_some()
            })
            .collect();
        if let Some(first_split) = split_cands.first() {
            let fname = first_split.file_name().and_then(|s| s.to_str()).unwrap();
            let (prefix, _, total) = parse_split_gguf_filename(fname).unwrap();
            let shard1 = target.join(format!("{prefix}-00001-of-{total:05}.gguf"));
            target = if shard1.exists() {
                shard1
            } else {
                (*first_split).clone()
            };
        } else {
            target = candidates[0].clone();
        }
    }

    if !target.exists() {
        return Err(ModelError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("GGUF path does not exist: {}", target.display()),
        )));
    }

    let file_name = target
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| ModelError::GgufFormat("invalid GGUF filename".into()))?;

    let Some((prefix, _idx, fn_total)) = parse_split_gguf_filename(file_name) else {
        let hdr = read_gguf_header(&target, false)?;
        let split_cnt = hdr
            .metadata
            .get("split.count")
            .and_then(GgufValue::as_u64)
            .map_or(1, |v| (v as usize).max(1));
        return Ok(ResolvedGgufShards {
            primary: target.clone(),
            shards: vec![target],
            split_count: split_cnt,
            missing_indices: Vec::new(),
        });
    };

    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let mut expected_paths = Vec::with_capacity(fn_total);
    for i in 1..=fn_total {
        expected_paths.push(parent.join(format!("{prefix}-{i:05}-of-{fn_total:05}.gguf")));
    }

    let mut present = Vec::new();
    let mut missing = Vec::new();
    for (i, ep) in expected_paths.iter().enumerate() {
        if ep.exists() {
            present.push(ep.clone());
        } else {
            missing.push(i);
        }
    }

    let primary = if expected_paths[0].exists() {
        expected_paths[0].clone()
    } else if require_complete {
        return Err(ModelError::MissingShard {
            split_count: fn_total,
            missing_indices: missing,
        });
    } else {
        present[0].clone()
    };

    // Cross-check `split.count` inside primary header
    let hdr1 = read_gguf_header(&primary, false)?;
    let hdr_total = hdr1
        .metadata
        .get("split.count")
        .and_then(GgufValue::as_u64)
        .map_or(fn_total, |v| v as usize);
    let split_count = fn_total.max(hdr_total);
    if split_count > fn_total {
        for i in fn_total..split_count {
            missing.push(i);
        }
    }

    if require_complete && !missing.is_empty() {
        return Err(ModelError::MissingShard {
            split_count,
            missing_indices: missing,
        });
    }

    Ok(ResolvedGgufShards {
        primary,
        shards: present,
        split_count,
        missing_indices: missing,
    })
}

/// Builds a unified [`ShardedGGUFIndex`] spanning all shards of a split or single GGUF.
pub fn read_sharded_gguf_index(
    path: &Path,
    read_tensors: bool,
    require_complete: bool,
) -> Result<ShardedGGUFIndex, ModelError> {
    let resolved = resolve_gguf_shards(path, require_complete)?;
    let primary_header = read_gguf_header(&resolved.primary, read_tensors)?;

    let mut shards = Vec::with_capacity(resolved.shards.len());
    let mut tensor_map = BTreeMap::new();
    let mut total_bytes = 0u64;
    let mut total_tensors = 0u64;

    for sp in &resolved.shards {
        let hdr = if sp == &resolved.primary {
            primary_header.clone()
        } else {
            read_gguf_header(sp, read_tensors)?
        };
        let fn_idx = sp
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(parse_split_gguf_filename)
            .map(|(_, idx, _)| idx.saturating_sub(1));
        let s_idx = hdr
            .metadata
            .get("split.no")
            .and_then(GgufValue::as_u64)
            .map(|v| v as usize)
            .or(fn_idx)
            .unwrap_or(shards.len());
        let file_size = fs::metadata(sp)?.len();
        shards.push(GGUFShardInfo {
            index: s_idx,
            path: sp.clone(),
            file_size,
            tensor_count: hdr.tensor_count,
            data_offset: hdr.data_offset,
            alignment: hdr.alignment,
        });
        total_bytes += file_size;
        total_tensors += hdr.tensor_count;
        if read_tensors {
            for t in hdr.tensors {
                let abs_off = hdr
                    .data_offset
                    .checked_add(t.offset)
                    .ok_or_else(|| ModelError::GgufFormat("tensor absolute_offset overflow".into()))?;
                tensor_map.insert(
                    t.name.clone(),
                    GGUFTensorLocation {
                        shard_index: s_idx,
                        shard_path: sp.clone(),
                        info: t,
                        absolute_offset: abs_off,
                    },
                );
            }
        }
    }

    shards.sort_by_key(|s| s.index);
    let expected_total_tensors = primary_header
        .metadata
        .get("split.tensors.count")
        .and_then(GgufValue::as_u64);

    Ok(ShardedGGUFIndex {
        primary_path: resolved.primary,
        primary_header,
        split_count: resolved.split_count,
        shards,
        missing_indices: resolved.missing_indices,
        total_bytes,
        total_tensors,
        expected_total_tensors,
        tensor_map,
    })
}

fn write_string<W: Write>(w: &mut W, s: &str) -> Result<(), ModelError> {
    let bytes = s.as_bytes();
    w.write_all(&(bytes.len() as u64).to_le_bytes())?;
    w.write_all(bytes)?;
    Ok(())
}

fn write_value_payload<W: Write>(w: &mut W, val: &GgufValue) -> Result<(), ModelError> {
    match val {
        GgufValue::Uint8(v) => w.write_all(&[*v])?,
        GgufValue::Int8(v) => w.write_all(&[*v as u8])?,
        GgufValue::Uint16(v) => w.write_all(&v.to_le_bytes())?,
        GgufValue::Int16(v) => w.write_all(&v.to_le_bytes())?,
        GgufValue::Uint32(v) => w.write_all(&v.to_le_bytes())?,
        GgufValue::Int32(v) => w.write_all(&v.to_le_bytes())?,
        GgufValue::Float32(v) => w.write_all(&v.to_bits().to_le_bytes())?,
        GgufValue::Bool(v) => w.write_all(&[u8::from(*v)])?,
        GgufValue::String(s) => write_string(w, s)?,
        GgufValue::Uint64(v) => w.write_all(&v.to_le_bytes())?,
        GgufValue::Int64(v) => w.write_all(&v.to_le_bytes())?,
        GgufValue::Float64(v) => w.write_all(&v.to_bits().to_le_bytes())?,
        GgufValue::Array(items) => {
            if items.is_empty() {
                w.write_all(&GGUF_TYPE_UINT32.to_le_bytes())?;
                w.write_all(&0u64.to_le_bytes())?;
            } else {
                let elem_type = items[0].type_code()?;
                for item in items.iter().skip(1) {
                    if item.type_code()? != elem_type {
                        return Err(ModelError::GgufFormat(
                            "GGUF array elements must have homogeneous types".into(),
                        ));
                    }
                }
                w.write_all(&elem_type.to_le_bytes())?;
                w.write_all(&(items.len() as u64).to_le_bytes())?;
                for item in items {
                    write_value_payload(w, item)?;
                }
            }
        }
        GgufValue::SkippedArray { .. } => {
            return Err(ModelError::GgufFormat(
                "cannot serialize SkippedArray placeholder".into(),
            ));
        }
    }
    Ok(())
}

fn write_kv<W: Write>(w: &mut W, key: &str, val: &GgufValue) -> Result<(), ModelError> {
    write_string(w, key)?;
    let code = val.type_code()?;
    w.write_all(&code.to_le_bytes())?;
    write_value_payload(w, val)
}

fn pad_to_alignment<W: Write + Seek>(w: &mut W, alignment: u64) -> Result<(), ModelError> {
    let pos = w.stream_position()?;
    let rem = pos % alignment;
    if rem != 0 {
        let pad = (alignment - rem) as usize;
        let zeros = vec![0u8; pad];
        w.write_all(&zeros)?;
    }
    Ok(())
}

/// Writes a standard aligned GGUF v3 file with arbitrary metadata KV pairs and raw tensors.
pub fn write_gguf_v3(
    out_path: &Path,
    metadata: &BTreeMap<String, GgufValue>,
    tensors: &[GgufWriteTensor<'_>],
    alignment: u64,
) -> Result<PathBuf, ModelError> {
    if alignment == 0 {
        return Err(ModelError::InvalidConfig("GGUF alignment must be > 0".into()));
    }
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cur = 0u64;
    for t in tensors {
        offsets.push(cur);
        cur = cur
            .checked_add(t.raw_bytes.len() as u64)
            .ok_or_else(|| ModelError::GgufFormat("tensor data section overflow".into()))?;
        let rem = cur % alignment;
        if rem != 0 {
            cur = cur
                .checked_add(alignment - rem)
                .ok_or_else(|| ModelError::GgufFormat("tensor alignment overflow".into()))?;
        }
    }

    let mut f = File::create(out_path)?;
    f.write_all(GGUF_MAGIC)?;
    f.write_all(&3u32.to_le_bytes())?;
    f.write_all(&(tensors.len() as u64).to_le_bytes())?;
    f.write_all(&(metadata.len() as u64).to_le_bytes())?;

    for (k, v) in metadata {
        write_kv(&mut f, k, v)?;
    }
    for (t, &off) in tensors.iter().zip(offsets.iter()) {
        write_string(&mut f, t.name)?;
        f.write_all(&(t.ggml_dims.len() as u32).to_le_bytes())?;
        for &d in t.ggml_dims {
            f.write_all(&d.to_le_bytes())?;
        }
        f.write_all(&t.ggml_type.to_le_bytes())?;
        f.write_all(&off.to_le_bytes())?;
    }
    pad_to_alignment(&mut f, alignment)?;
    for t in tensors {
        f.write_all(t.raw_bytes)?;
        pad_to_alignment(&mut f, alignment)?;
    }
    f.flush()?;
    Ok(out_path.to_path_buf())
}

/// Named FP32 tensor collection mapping tensor name -> `(row_major_shape, data_f32)`.
pub type F32TensorMap = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

/// Writes a `.photon-r.gguf` GGUF v3 sidecar storing FP32 adapter tensors.
///
/// Enforces the `force_fresh` guard: if `out_path` already exists and `force_fresh` is `false`,
/// returns [`ModelError::ExistingSidecar`] instead of silently overwriting a calibrated sidecar.
pub fn write_photon_sidecar_gguf(
    out_path: &Path,
    metadata: &BTreeMap<String, GgufValue>,
    tensors_f32: &F32TensorMap,
    alignment: u64,
    force_fresh: bool,
) -> Result<PathBuf, ModelError> {
    if out_path.exists() && !force_fresh {
        return Err(ModelError::ExistingSidecar(out_path.to_path_buf()));
    }

    let mut full_meta = BTreeMap::new();
    full_meta.insert(
        "general.architecture".to_string(),
        GgufValue::String("photon_r_adapter".to_string()),
    );
    full_meta.insert("general.alignment".to_string(), GgufValue::Uint64(alignment));
    full_meta.insert("photon_r.enabled".to_string(), GgufValue::Bool(true));
    full_meta.insert("photon_r.format_version".to_string(), GgufValue::Uint64(2));
    for (k, v) in metadata {
        full_meta.insert(k.clone(), v.clone());
    }

    // Prepare owned byte buffers and GGML-reversed dimension arrays
    let mut prepared: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::with_capacity(tensors_f32.len());
    for (name, (shape, data)) in tensors_f32 {
        let expected_elems: usize = shape.iter().copied().product();
        if expected_elems != data.len() {
            return Err(ModelError::ShapeMismatch(
                "sidecar tensor shape product != data length",
            ));
        }
        let ggml_dims: Vec<u64> = shape.iter().rev().map(|&d| d as u64).collect();
        let mut raw = Vec::with_capacity(data.len() * 4);
        for &val in data {
            raw.extend_from_slice(&val.to_le_bytes());
        }
        prepared.push((name.clone(), ggml_dims, raw));
    }

    let write_specs: Vec<GgufWriteTensor<'_>> = prepared
        .iter()
        .map(|(name, dims, raw)| GgufWriteTensor {
            name: name.as_str(),
            ggml_dims: dims.as_slice(),
            ggml_type: GGML_TYPE_F32,
            raw_bytes: raw.as_slice(),
        })
        .collect();

    write_gguf_v3(out_path, &full_meta, &write_specs, alignment)
}

/// Reads FP32 `photon.*` tensors back from a `.photon-r.gguf` sidecar or updated GGUF file.
pub fn read_photon_sidecar_tensors(path: &Path) -> Result<(GGUFHeader, F32TensorMap), ModelError> {
    let hdr = read_gguf_header(path, true)?;
    let mut out = BTreeMap::new();
    let mut f = File::open(path)?;

    for t in &hdr.tensors {
        if !t.name.starts_with("photon.") || t.ggml_type != GGML_TYPE_F32 {
            continue;
        }
        let shape: Vec<usize> = t.dims.iter().rev().map(|&d| d as usize).collect();
        let n_elems: usize = shape.iter().copied().product();
        let nbytes = n_elems
            .checked_mul(4)
            .ok_or_else(|| ModelError::GgufFormat("sidecar tensor byte size overflow".into()))?;
        let abs_off = hdr
            .data_offset
            .checked_add(t.offset)
            .ok_or_else(|| ModelError::GgufFormat("sidecar tensor offset overflow".into()))?;
        f.seek(SeekFrom::Start(abs_off))?;
        let mut raw = vec![0u8; nbytes];
        f.read_exact(&mut raw)?;
        let mut vals = Vec::with_capacity(n_elems);
        for chunk in raw.chunks_exact(4) {
            vals.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        out.insert(t.name.clone(), (shape, vals));
    }

    Ok((hdr, out))
}
