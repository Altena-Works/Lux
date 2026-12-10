//! Pure-Rust zero-dependency Safetensors header parser, BF16/F16/F32 tensor reader & writer,
//! and sharded `model.safetensors.index.json` resolver.
//!
//! Uses deterministic IEEE-754 RNE bit conversions from `lux_math::float_bits`.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use lux_math::float_bits::{
    bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits,
};

use crate::profile::{parse_json, JsonValue};
use crate::ModelError;

/// Supported Safetensors scalar data types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SafeDType {
    F32,
    F16,
    BF16,
    F64,
    I32,
    I64,
    U8,
    Bool,
}

impl SafeDType {
    pub fn parse(s: &str) -> Result<Self, ModelError> {
        match s {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "F64" => Ok(Self::F64),
            "I32" => Ok(Self::I32),
            "I64" => Ok(Self::I64),
            "U8" => Ok(Self::U8),
            "BOOL" => Ok(Self::Bool),
            _ => Err(ModelError::SafetensorsFormat(format!(
                "unsupported safetensors dtype '{s}'"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::F64 => "F64",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::U8 => "U8",
            Self::Bool => "BOOL",
        }
    }

    pub fn element_size(self) -> usize {
        match self {
            Self::U8 | Self::Bool => 1,
            Self::F16 | Self::BF16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 => 8,
        }
    }
}

/// Directory entry for one tensor inside a `.safetensors` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafeTensorInfo {
    pub name: String,
    pub dtype: SafeDType,
    pub shape: Vec<usize>,
    /// `(start, end)` byte offsets relative to `data_offset`.
    pub data_offsets: (u64, u64),
}

impl SafeTensorInfo {
    pub fn num_elements(&self) -> Option<usize> {
        self.shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
    }

    pub fn nbytes(&self) -> u64 {
        self.data_offsets.1.saturating_sub(self.data_offsets.0)
    }
}

/// Parsed single `.safetensors` file header with on-demand tensor reads.
#[derive(Clone, Debug)]
pub struct SafeTensorsFile {
    pub path: PathBuf,
    pub data_offset: u64,
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, SafeTensorInfo>,
}

impl SafeTensorsFile {
    /// Opens and validates a `.safetensors` file header without loading tensor payloads.
    pub fn open(path: &Path) -> Result<Self, ModelError> {
        let file_len = fs::metadata(path)?.len();
        if file_len < 8 {
            return Err(ModelError::SafetensorsFormat(
                "safetensors file shorter than 8-byte header length".into(),
            ));
        }
        let mut f = File::open(path)?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf);
        let data_offset = 8u64
            .checked_add(header_len)
            .ok_or_else(|| ModelError::SafetensorsFormat("header length overflow".into()))?;
        if data_offset > file_len {
            return Err(ModelError::SafetensorsFormat(
                "safetensors header length exceeds file size".into(),
            ));
        }

        let header_len_usize = usize::try_from(header_len)
            .map_err(|_| ModelError::SafetensorsFormat("header length exceeds usize".into()))?;
        let mut header_bytes = vec![0u8; header_len_usize];
        f.read_exact(&mut header_bytes)?;
        let header_str = std::str::from_utf8(&header_bytes)
            .map_err(|_| ModelError::SafetensorsFormat("non-UTF8 safetensors header".into()))?;
        let root = parse_json(header_str)?;
        let obj = root
            .as_object()
            .ok_or_else(|| ModelError::SafetensorsFormat("header root must be JSON object".into()))?;

        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();

        for (k, v) in obj {
            if k == "__metadata__" {
                if let Some(meta_obj) = v.as_object() {
                    for (mk, mv) in meta_obj {
                        if let Some(ms) = mv.as_str() {
                            metadata.insert(mk.clone(), ms.to_string());
                        }
                    }
                }
                continue;
            }
            let entry = v.as_object().ok_or_else(|| {
                ModelError::SafetensorsFormat(format!("tensor '{k}' entry is not a JSON object"))
            })?;
            let dtype_str = entry
                .get("dtype")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| {
                    ModelError::SafetensorsFormat(format!("tensor '{k}' missing dtype"))
                })?;
            let dtype = SafeDType::parse(dtype_str)?;
            let shape_arr = entry
                .get("shape")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| {
                    ModelError::SafetensorsFormat(format!("tensor '{k}' missing shape"))
                })?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim_val in shape_arr {
                let d = dim_val.as_usize().ok_or_else(|| {
                    ModelError::SafetensorsFormat(format!("tensor '{k}' has invalid dimension"))
                })?;
                shape.push(d);
            }
            let off_arr = entry
                .get("data_offsets")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| {
                    ModelError::SafetensorsFormat(format!("tensor '{k}' missing data_offsets"))
                })?;
            if off_arr.len() != 2 {
                return Err(ModelError::SafetensorsFormat(format!(
                    "tensor '{k}' data_offsets must have length 2"
                )));
            }
            let start = off_arr[0].as_u64().ok_or_else(|| {
                ModelError::SafetensorsFormat(format!("tensor '{k}' invalid start offset"))
            })?;
            let end = off_arr[1].as_u64().ok_or_else(|| {
                ModelError::SafetensorsFormat(format!("tensor '{k}' invalid end offset"))
            })?;
            if end < start {
                return Err(ModelError::SafetensorsFormat(format!(
                    "tensor '{k}' end offset < start offset"
                )));
            }
            let abs_end = data_offset.checked_add(end).ok_or_else(|| {
                ModelError::SafetensorsFormat(format!("tensor '{k}' offset overflow"))
            })?;
            if abs_end > file_len {
                return Err(ModelError::SafetensorsFormat(format!(
                    "tensor '{k}' extends past end of file"
                )));
            }

            let info = SafeTensorInfo {
                name: k.clone(),
                dtype,
                shape,
                data_offsets: (start, end),
            };
            let n_elems = info.num_elements().ok_or_else(|| {
                ModelError::SafetensorsFormat(format!("tensor '{k}' element count overflow"))
            })?;
            let expected_bytes = (n_elems as u64)
                .checked_mul(dtype.element_size() as u64)
                .ok_or_else(|| {
                    ModelError::SafetensorsFormat(format!("tensor '{k}' byte size overflow"))
                })?;
            if info.nbytes() != expected_bytes {
                return Err(ModelError::SafetensorsFormat(format!(
                    "tensor '{k}' byte length {} != expected {}",
                    info.nbytes(),
                    expected_bytes
                )));
            }
            tensors.insert(k.clone(), info);
        }

        Ok(Self {
            path: path.to_path_buf(),
            data_offset,
            metadata,
            tensors,
        })
    }

    pub fn read_tensor_raw(&self, name: &str) -> Result<Vec<u8>, ModelError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::TensorNotFound(name.to_string()))?;
        let nbytes = usize::try_from(info.nbytes())
            .map_err(|_| ModelError::SafetensorsFormat("tensor size exceeds usize".into()))?;
        let mut f = File::open(&self.path)?;
        f.seek(SeekFrom::Start(self.data_offset + info.data_offsets.0))?;
        let mut buf = vec![0u8; nbytes];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Reads a `F32`, `BF16`, or `F16` tensor and widens it deterministically to `Vec<f32>`.
    pub fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), ModelError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::TensorNotFound(name.to_string()))?;
        let raw = self.read_tensor_raw(name)?;
        let vals = decode_raw_to_f32(info.dtype, &raw)?;
        Ok((info.shape.clone(), vals))
    }
}

fn decode_raw_to_f32(dtype: SafeDType, raw: &[u8]) -> Result<Vec<f32>, ModelError> {
    match dtype {
        SafeDType::F32 => {
            let mut out = Vec::with_capacity(raw.len() / 4);
            for c in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(out)
        }
        SafeDType::BF16 => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                out.push(bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
            Ok(out)
        }
        SafeDType::F16 => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                out.push(f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
            Ok(out)
        }
        SafeDType::F64 => {
            let mut out = Vec::with_capacity(raw.len() / 8);
            for c in raw.chunks_exact(8) {
                out.push(f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32);
            }
            Ok(out)
        }
        _ => Err(ModelError::SafetensorsFormat(format!(
            "cannot decode non-float safetensors dtype {:?} as f32",
            dtype
        ))),
    }
}

/// Unified index across either a sharded `model.safetensors.index.json` directory or a single
/// `model.safetensors` file.
#[derive(Clone, Debug)]
pub struct ShardedSafeTensorsIndex {
    pub root_dir: PathBuf,
    pub weight_map: BTreeMap<String, String>,
    pub shard_files: BTreeMap<String, SafeTensorsFile>,
}

impl ShardedSafeTensorsIndex {
    /// Opens a HuggingFace model directory containing `model.safetensors.index.json` or
    /// `model.safetensors`.
    pub fn open_dir(dir: &Path) -> Result<Self, ModelError> {
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.exists() {
            let text = fs::read_to_string(&index_path)?;
            let root = parse_json(&text)?;
            let wm_obj = root
                .get("weight_map")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| {
                    ModelError::SafetensorsFormat(
                        "model.safetensors.index.json missing 'weight_map' object".into(),
                    )
                })?;
            let mut weight_map = BTreeMap::new();
            let mut shard_files = BTreeMap::new();
            for (tensor_name, shard_val) in wm_obj {
                let shard_name = shard_val.as_str().ok_or_else(|| {
                    ModelError::SafetensorsFormat(format!(
                        "weight_map entry for '{tensor_name}' must be a filename string"
                    ))
                })?;
                weight_map.insert(tensor_name.clone(), shard_name.to_string());
                if !shard_files.contains_key(shard_name) {
                    let shard_path = dir.join(shard_name);
                    let sf = SafeTensorsFile::open(&shard_path)?;
                    shard_files.insert(shard_name.to_string(), sf);
                }
            }
            return Ok(Self {
                root_dir: dir.to_path_buf(),
                weight_map,
                shard_files,
            });
        }

        let single_path = dir.join("model.safetensors");
        if single_path.exists() {
            let sf = SafeTensorsFile::open(&single_path)?;
            let mut weight_map = BTreeMap::new();
            for name in sf.tensors.keys() {
                weight_map.insert(name.clone(), "model.safetensors".to_string());
            }
            let mut shard_files = BTreeMap::new();
            shard_files.insert("model.safetensors".to_string(), sf);
            return Ok(Self {
                root_dir: dir.to_path_buf(),
                weight_map,
                shard_files,
            });
        }

        Err(ModelError::SafetensorsFormat(format!(
            "no model.safetensors.index.json or model.safetensors found in {}",
            dir.display()
        )))
    }

    pub fn contains_tensor(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
    }

    pub fn tensor_names(&self) -> Vec<&str> {
        self.weight_map.keys().map(String::as_str).collect()
    }

    pub fn tensor_info(&self, name: &str) -> Option<&SafeTensorInfo> {
        let shard = self.weight_map.get(name)?;
        self.shard_files.get(shard)?.tensors.get(name)
    }

    pub fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), ModelError> {
        let shard_name = self
            .weight_map
            .get(name)
            .ok_or_else(|| ModelError::TensorNotFound(name.to_string()))?;
        let sf = self
            .shard_files
            .get(shard_name)
            .ok_or_else(|| ModelError::TensorNotFound(name.to_string()))?;
        sf.read_tensor_f32(name)
    }
}

/// Descriptor for writing an `f32` tensor into a `.safetensors` file with target `SafeDType`.
pub struct SafeWriteTensor<'a> {
    pub name: &'a str,
    pub dtype: SafeDType,
    pub shape: &'a [usize],
    pub data_f32: &'a [f32],
}

fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Writes a valid `.safetensors` file encoding `F32`, `BF16`, or `F16` tensors deterministically.
pub fn write_safetensors(
    out_path: &Path,
    tensors: &[SafeWriteTensor<'_>],
    metadata: Option<&BTreeMap<String, String>>,
) -> Result<(), ModelError> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(tensors.len());
    let mut header_entries: Vec<String> = Vec::with_capacity(tensors.len() + 1);

    if let Some(meta) = metadata {
        if !meta.is_empty() {
            let pairs: Vec<String> = meta
                .iter()
                .map(|(k, v)| format!("{}:{}", json_escape_str(k), json_escape_str(v)))
                .collect();
            header_entries.push(format!("\"__metadata__\":{{{}}}", pairs.join(",")));
        }
    }

    let mut cur_off = 0u64;
    for t in tensors {
        let expected: usize = t.shape.iter().copied().product();
        if expected != t.data_f32.len() {
            return Err(ModelError::ShapeMismatch(
                "write_safetensors shape product != data_f32 length",
            ));
        }
        let mut raw = Vec::with_capacity(t.data_f32.len() * t.dtype.element_size());
        match t.dtype {
            SafeDType::F32 => {
                for &v in t.data_f32 {
                    raw.extend_from_slice(&v.to_le_bytes());
                }
            }
            SafeDType::BF16 => {
                for &v in t.data_f32 {
                    raw.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
            }
            SafeDType::F16 => {
                for &v in t.data_f32 {
                    raw.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                }
            }
            _ => {
                return Err(ModelError::SafetensorsFormat(format!(
                    "write_safetensors supports F32/BF16/F16, got {:?}",
                    t.dtype
                )));
            }
        }
        let start = cur_off;
        let end = cur_off + (raw.len() as u64);
        cur_off = end;

        let shape_str = t
            .shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header_entries.push(format!(
            "{}:{{\"dtype\":{},\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            json_escape_str(t.name),
            json_escape_str(t.dtype.as_str()),
            shape_str,
            start,
            end
        ));
        payloads.push(raw);
    }

    let header_json = format!("{{{}}}", header_entries.join(","));
    let header_bytes = header_json.as_bytes();
    let mut f = File::create(out_path)?;
    f.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    f.write_all(header_bytes)?;
    for p in payloads {
        f.write_all(&p)?;
    }
    f.flush()?;
    Ok(())
}
