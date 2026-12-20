// Copyright (c) 2026 Damien Boureille
// Licensed under the MIT License.

//! Arrays stored in NumPy `.npy` files and raw `.bin` files.
//!
//! Loading returns a handle that keeps the file open and reads rows with
//! positioned reads, so only the rows that are indexed get into memory.
//! Rows are taken along axis 0, with `(handle i)` or `(handle start:end)`.

use crate::core::dtype::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits};
use crate::core::error::SheafError;
use crate::interpreter::env::runtime_error;
use crate::interpreter::value::{Dtype, Value};
use ndarray::{ArrayD, Axis, IxDyn};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::Arc;

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";

/// Element type of an array as stored on disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageType {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    I64,
    F16,
    BF16,
    F32,
    F64,
}

impl StorageType {
    pub fn from_keyword(name: &str) -> Option<Self> {
        Some(match name {
            "bool" => Self::Bool,
            "u8" => Self::U8,
            "i8" => Self::I8,
            "u16" => Self::U16,
            "i16" => Self::I16,
            "u32" => Self::U32,
            "i32" => Self::I32,
            "i64" => Self::I64,
            "f16" => Self::F16,
            "bf16" => Self::BF16,
            "f32" => Self::F32,
            "f64" => Self::F64,
            _ => return None,
        })
    }

    fn from_runtime(dtype: Dtype) -> Self {
        match dtype {
            Dtype::Bool => Self::Bool,
            Dtype::I32 => Self::I32,
            Dtype::I64 => Self::I64,
            Dtype::F16 => Self::F16,
            Dtype::BF16 => Self::BF16,
            Dtype::F32 => Self::F32,
            Dtype::F64 => Self::F64,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::U8 => "u8",
            Self::I8 => "i8",
            Self::U16 => "u16",
            Self::I16 => "i16",
            Self::U32 => "u32",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }

    const fn size(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::I64 | Self::F64 => 8,
        }
    }

    /// Dtype of the tensors read from this storage type. Integers are
    /// widened or narrowed to i32, the only integer type of the runtime.
    pub const fn runtime_dtype(self) -> Dtype {
        match self {
            Self::Bool => Dtype::Bool,
            Self::F16 => Dtype::F16,
            Self::BF16 => Dtype::BF16,
            Self::F32 | Self::F64 => Dtype::F32,
            _ => Dtype::I32,
        }
    }

    /// Parses a NumPy type string such as `<f4` or `|u1`. Returns the
    /// storage type and whether the data is big-endian.
    fn from_npy_descr(descr: &str) -> Option<(Self, bool)> {
        let (big_endian, code) = match descr.split_at_checked(1)? {
            ("<" | "|" | "=", code) => (false, code),
            (">", code) => (true, code),
            _ => (false, descr),
        };
        let storage = match code {
            "b1" | "?" => Self::Bool,
            "u1" => Self::U8,
            "i1" => Self::I8,
            "u2" => Self::U16,
            "i2" => Self::I16,
            "u4" => Self::U32,
            "i4" => Self::I32,
            "i8" => Self::I64,
            "f2" => Self::F16,
            "f4" => Self::F32,
            "f8" => Self::F64,
            _ => return None,
        };
        Some((storage, big_endian))
    }

    /// NumPy type string written in `.npy` headers. NumPy has no bf16.
    const fn npy_descr(self) -> Option<&'static str> {
        Some(match self {
            Self::Bool => "|b1",
            Self::U8 => "|u1",
            Self::I8 => "|i1",
            Self::U16 => "<u2",
            Self::I16 => "<i2",
            Self::U32 => "<u4",
            Self::I32 => "<i4",
            Self::I64 => "<i8",
            Self::F16 => "<f2",
            Self::F32 => "<f4",
            Self::F64 => "<f8",
            Self::BF16 => return None,
        })
    }

    /// Integer range that fits both the storage type and the i32 runtime.
    const fn integer_range(self) -> Option<(i64, i64)> {
        match self {
            Self::U8 => Some((0, u8::MAX as i64)),
            Self::I8 => Some((i8::MIN as i64, i8::MAX as i64)),
            Self::U16 => Some((0, u16::MAX as i64)),
            Self::I16 => Some((i16::MIN as i64, i16::MAX as i64)),
            Self::U32 => Some((0, u32::MAX as i64)),
            Self::I32 => Some((i32::MIN as i64, i32::MAX as i64)),
            Self::I64 => Some((i64::MIN, i64::MAX)),
            _ => None,
        }
    }

    fn decode(self, raw: &[u8], big_endian: bool, out: &mut Vec<f32>) -> Result<(), String> {
        let size = self.size();
        let mut buffer = [0u8; 8];
        out.reserve(raw.len() / size);
        for (index, chunk) in raw.chunks_exact(size).enumerate() {
            let bytes = &mut buffer[..size];
            bytes.copy_from_slice(chunk);
            if big_endian {
                bytes.reverse();
            }
            let b = buffer;
            let integer = match self {
                Self::U32 => Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64),
                Self::I64 => Some(i64::from_le_bytes(b)),
                _ => None,
            };
            if let Some(value) = integer
                && i32::try_from(value).is_err()
            {
                return Err(format!("element {index} ({value}) does not fit in i32"));
            }
            out.push(match self {
                Self::Bool => if b[0] != 0 { 1.0 } else { 0.0 },
                Self::U8 => b[0] as f32,
                Self::I8 => b[0] as i8 as f32,
                Self::U16 => u16::from_le_bytes([b[0], b[1]]) as f32,
                Self::I16 => i16::from_le_bytes([b[0], b[1]]) as f32,
                Self::I32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
                Self::U32 | Self::I64 => integer.unwrap_or_default() as f32,
                Self::F16 => f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])),
                Self::BF16 => bf16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])),
                Self::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                Self::F64 => f64::from_le_bytes(b) as f32,
            });
        }
        Ok(())
    }

    /// Encodes values as little-endian. Integer types reject values that are
    /// not whole numbers or that fall outside the type's range.
    fn encode(self, values: impl Iterator<Item = f32>, out: &mut Vec<u8>) -> Result<(), String> {
        for (index, value) in values.enumerate() {
            if let Some((min, max)) = self.integer_range()
                && (value.fract() != 0.0 || !(min as f64..=max as f64).contains(&(value as f64)))
            {
                return Err(format!("element {index} ({value}) is not a valid {}", self.name()));
            }
            match self {
                Self::Bool => out.push((value != 0.0) as u8),
                Self::U8 => out.push(value as u8),
                Self::I8 => out.push(value as i8 as u8),
                Self::U16 => out.extend_from_slice(&(value as u16).to_le_bytes()),
                Self::I16 => out.extend_from_slice(&(value as i16).to_le_bytes()),
                Self::U32 => out.extend_from_slice(&(value as u32).to_le_bytes()),
                Self::I32 => out.extend_from_slice(&(value as i32).to_le_bytes()),
                Self::I64 => out.extend_from_slice(&(value as i64).to_le_bytes()),
                Self::F16 => out.extend_from_slice(&f32_to_f16_bits(value).to_le_bytes()),
                Self::BF16 => out.extend_from_slice(&f32_to_bf16_bits(value).to_le_bytes()),
                Self::F32 => out.extend_from_slice(&value.to_le_bytes()),
                Self::F64 => out.extend_from_slice(&(value as f64).to_le_bytes()),
            }
        }
        Ok(())
    }
}

/// One file of an array, holding a contiguous range of its rows.
struct Shard {
    path: String,
    file: File,
    big_endian: bool,
    rows: usize,
    data_offset: u64,
}

impl Shard {
    /// Opens a `.npy` file and returns it with its dtype and shape.
    fn open_npy(path: &str) -> Result<(Self, StorageType, Vec<usize>), SheafError> {
        let file = open(path)?;
        let error = |message: String| runtime_error(format!("io load '{path}': {message}"));
        let mut preamble = [0u8; 12];
        let read = read_prefix(&file, &mut preamble).map_err(|e| error(e.to_string()))?;
        if read < 10 || &preamble[..6] != NPY_MAGIC {
            return Err(error("not a .npy file".into()));
        }
        let (header_start, header_len) = match preamble[6] {
            1 => (10, u16::from_le_bytes([preamble[8], preamble[9]]) as usize),
            2 | 3 if read == 12 => (
                12,
                u32::from_le_bytes([preamble[8], preamble[9], preamble[10], preamble[11]]) as usize,
            ),
            version => return Err(error(format!("unsupported .npy version {version}"))),
        };
        let mut header = vec![0u8; header_len];
        file.read_exact_at(&mut header, header_start as u64)
            .map_err(|e| error(format!("truncated header: {e}")))?;
        let header = String::from_utf8(header).map_err(|_| error("header is not valid text".into()))?;
        let (storage, big_endian, shape) = parse_npy_header(&header).map_err(error)?;

        let data_offset = (header_start + header_len) as u64;
        let expected = data_offset + (shape.iter().product::<usize>() * storage.size()) as u64;
        let length = file.metadata().map_err(|e| error(e.to_string()))?.len();
        if length < expected {
            return Err(error(format!(
                "file is truncated ({length} bytes, shape {shape:?} of {} needs {expected})", storage.name(),
            )));
        }
        let rows = shape.first().copied().unwrap_or(0);
        Ok((Self { path: path.to_string(), file, big_endian, rows, data_offset }, storage, shape))
    }

    /// Opens a raw little-endian file of `storage` elements.
    fn open_raw(path: &str, storage: StorageType) -> Result<Self, SheafError> {
        let file = open(path)?;
        let length = file.metadata()
            .map_err(|e| runtime_error(format!("io load '{path}': {e}")))?
            .len();
        let size = storage.size() as u64;
        if length % size != 0 {
            return Err(runtime_error(format!(
                "io load '{path}': file size {length} is not a multiple of the {} element size ({size})",
                storage.name(),
            )));
        }
        let rows = (length / size) as usize;
        Ok(Self { path: path.to_string(), file, big_endian: false, rows, data_offset: 0 })
    }
}

/// An array stored in one `.npy` or `.bin` file, or split by rows across
/// several (shards), indexed by rows along axis 0.
pub struct ArrayFile {
    /// File path, or the glob pattern the shards came from.
    path: String,
    storage: StorageType,
    shape: Vec<usize>,
    shards: Vec<Shard>,
    /// First row of each shard.
    starts: Vec<usize>,
    sharded: bool,
}

impl ArrayFile {
    /// Opens a `.npy` file. Its dtype and shape come from the header.
    pub fn open_npy(path: &str) -> Result<Self, SheafError> {
        let (shard, storage, shape) = Shard::open_npy(path)?;
        Ok(Self { path: path.to_string(), storage, shape, shards: vec![shard], starts: vec![0], sharded: false })
    }

    /// Opens a raw little-endian file as a 1-D array of `storage` elements.
    pub fn open_raw(path: &str, storage: StorageType) -> Result<Self, SheafError> {
        let shard = Shard::open_raw(path, storage)?;
        let shape = vec![shard.rows];
        Ok(Self { path: path.to_string(), storage, shape, shards: vec![shard], starts: vec![0], sharded: false })
    }

    /// Opens the files matching `pattern`, in lexicographic order, as one
    /// array. `.npy` shards must share their dtype and their shape past
    /// axis 0. Without `storage`, the shards are read as `.npy` files.
    pub fn open_sharded(pattern: &str, storage: Option<StorageType>) -> Result<Self, SheafError> {
        let paths = expand_glob(pattern)?;
        let mut shards = Vec::with_capacity(paths.len());
        let mut layout: Option<(StorageType, Vec<usize>, String)> = None;
        for path in &paths {
            let shard = match storage {
                Some(storage) => {
                    layout.get_or_insert_with(|| (storage, Vec::new(), path.clone()));
                    Shard::open_raw(path, storage)?
                }
                None => {
                    let (shard, storage, shape) = Shard::open_npy(path)?;
                    if shape.is_empty() {
                        return Err(runtime_error(format!(
                            "io load '{path}': a 0-d array cannot be a shard",
                        )));
                    }
                    let (first_storage, first_rows, first_path) =
                        layout.get_or_insert_with(|| (storage, shape[1..].to_vec(), path.clone()));
                    if storage != *first_storage || shape[1..] != first_rows[..] {
                        return Err(runtime_error(format!(
                            "io load '{pattern}': shard '{path}' holds {}{:?} rows, but '{first_path}' holds {}{:?}",
                            storage.name(), &shape[1..], first_storage.name(), first_rows,
                        )));
                    }
                    shard
                }
            };
            shards.push(shard);
        }
        let (storage, row_shape, _) = layout.expect("expand_glob returns at least one path");
        let mut starts = Vec::with_capacity(shards.len());
        let mut rows = 0;
        for shard in &shards {
            starts.push(rows);
            rows += shard.rows;
        }
        let mut shape = vec![rows];
        shape.extend(row_shape);
        Ok(Self { path: pattern.to_string(), storage, shape, shards, starts, sharded: true })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn storage(&self) -> StorageType {
        self.storage
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    /// Number of rows along axis 0.
    pub fn rows(&self) -> Result<usize, SheafError> {
        self.shape.first().copied()
            .ok_or_else(|| runtime_error(format!("'{}' holds a 0-d array, which has no rows", self.path)))
    }

    /// Reads rows `start..end` as a tensor of shape `[end - start, ...]`,
    /// across as many shards as the range spans.
    fn read_rows(&self, start: usize, end: usize) -> Result<ArrayD<f32>, SheafError> {
        let row_elements: usize = self.shape[1..].iter().product();
        let row_bytes = row_elements * self.storage.size();
        let mut values = Vec::with_capacity((end - start) * row_elements);
        let mut raw = Vec::new();
        // Last shard starting at or before `start`, which skips empty shards.
        let mut index = self.starts.partition_point(|&first| first <= start) - 1;
        let mut row = start;
        while row < end {
            let shard = &self.shards[index];
            let local = row - self.starts[index];
            let count = (shard.rows - local).min(end - row);
            raw.resize(count * row_bytes, 0);
            let offset = shard.data_offset + (local * row_bytes) as u64;
            shard.file.read_exact_at(&mut raw, offset).map_err(|e| runtime_error(format!(
                "'{}': read rows {local}:{}: {e}", shard.path, local + count,
            )))?;
            self.storage.decode(&raw, shard.big_endian, &mut values)
                .map_err(|message| runtime_error(format!("'{}': {message}", shard.path)))?;
            row += count;
            index += 1;
        }
        let mut shape = self.shape.clone();
        shape[0] = end - start;
        ArrayD::from_shape_vec(IxDyn(&shape), values)
            .map_err(|e| runtime_error(format!("'{}': {e}", self.path)))
    }

    /// Applies a handle call: `(handle i)` returns row `i`, and
    /// `(handle start:end)` returns rows `start` to `end - 1`.
    pub fn index(&self, args: &[Value]) -> Result<Value, SheafError> {
        let [index] = args else {
            return Err(runtime_error(format!(
                "{}: expected 1 index, got {}", self.short_desc(), args.len(),
            )));
        };
        let rows = self.rows()?;
        let data = match index {
            Value::Slice { start, end } => {
                if *start < 0 || *start > *end || *end > rows as i64 {
                    return Err(runtime_error(format!(
                        "{}: slice {start}:{end} is out of bounds for {rows} rows", self.short_desc(),
                    )));
                }
                self.read_rows(*start as usize, *end as usize)?
            }
            index => {
                let row = crate::interpreter::builtins::scalar_integer(index, "array index")?;
                if row < 0 || row >= rows as i64 {
                    return Err(runtime_error(format!(
                        "{}: row {row} is out of bounds for {rows} rows", self.short_desc(),
                    )));
                }
                self.read_rows(row as usize, row as usize + 1)?.index_axis_move(Axis(0), 0)
            }
        };
        Ok(Value::Tensor { data: Arc::new(data), dtype: self.storage.runtime_dtype() })
    }

    pub fn short_desc(&self) -> String {
        let dims: Vec<String> = self.shape.iter().map(|d| d.to_string()).collect();
        let dims = dims.join("x");
        let storage = self.storage.name();
        if self.sharded {
            format!("ShardedHandle {storage}[{dims}] ({} shards)", self.shards.len())
        } else {
            format!("NpyHandle {storage}[{dims}]")
        }
    }
}

/// Whether a path is a glob pattern, with `*` or `?` wildcards.
pub fn is_glob(path: &str) -> bool {
    path.contains(['*', '?'])
}

/// Lists the files matching `pattern`, sorted by name. Wildcards are only
/// supported in the file name, and like in a shell, they do not match a
/// leading dot.
pub(crate) fn expand_glob(pattern: &str) -> Result<Vec<String>, SheafError> {
    let error = |message: String| runtime_error(format!("io load '{pattern}': {message}"));
    let path = std::path::Path::new(pattern);
    let name = path.file_name().and_then(|name| name.to_str())
        .ok_or_else(|| error("the pattern has no file name".into()))?;
    let directory = path.parent().filter(|dir| !dir.as_os_str().is_empty());
    if directory.is_some_and(|dir| is_glob(&dir.to_string_lossy())) {
        return Err(error("wildcards are only supported in file names".into()));
    }
    let entries = std::fs::read_dir(directory.unwrap_or(std::path::Path::new(".")))
        .map_err(|e| error(e.to_string()))?;
    let mut names = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| error(e.to_string()))?;
        let Ok(file_name) = entry.file_name().into_string() else { continue };
        let hidden = file_name.starts_with('.') && !name.starts_with('.');
        if !hidden && wildcard_match(name, &file_name) && entry.path().is_file() {
            names.push(file_name);
        }
    }
    if names.is_empty() {
        return Err(error("no file matches".into()));
    }
    names.sort();
    Ok(names.into_iter()
        .map(|file_name| match directory {
            Some(dir) => dir.join(file_name).to_string_lossy().into_owned(),
            None => file_name,
        })
        .collect())
}

/// Matches `text` against a pattern where `*` matches any run of characters
/// and `?` matches one character.
fn wildcard_match(pattern: &str, text: &str) -> bool {
    let pattern: Vec<char> = pattern.chars().collect();
    let text: Vec<char> = text.chars().collect();
    let (mut p, mut t) = (0, 0);
    // Position of the last `*` and of the text it was matched against.
    let mut star: Option<(usize, usize)> = None;
    while t < text.len() {
        if p < pattern.len() && (pattern[p] == '?' || pattern[p] == text[t]) {
            p += 1;
            t += 1;
        } else if p < pattern.len() && pattern[p] == '*' {
            star = Some((p, t));
            p += 1;
        } else if let Some((star_p, star_t)) = star {
            p = star_p + 1;
            t = star_t + 1;
            star = Some((star_p, star_t + 1));
        } else {
            return false;
        }
    }
    pattern[p..].iter().all(|c| *c == '*')
}

fn open(path: &str) -> Result<File, SheafError> {
    File::open(path).map_err(|e| runtime_error(format!("io load '{path}': {e}")))
}

/// Reads as many bytes as available into `buffer`, up to its length.
fn read_prefix(file: &File, buffer: &mut [u8]) -> std::io::Result<usize> {
    let mut filled = 0;
    while filled < buffer.len() {
        match file.read_at(&mut buffer[filled..], filled as u64)? {
            0 => break,
            n => filled += n,
        }
    }
    Ok(filled)
}

/// Parses the Python dict literal of a `.npy` header, for example
/// `{'descr': '<f4', 'fortran_order': False, 'shape': (3, 4), }`.
fn parse_npy_header(header: &str) -> Result<(StorageType, bool, Vec<usize>), String> {
    let field = |key: &str| -> Result<&str, String> {
        ["'", "\""].iter()
            .find_map(|quote| header.split_once(&format!("{quote}{key}{quote}")))
            .and_then(|(_, rest)| rest.trim_start().strip_prefix(':'))
            .map(str::trim_start)
            .ok_or_else(|| format!("header has no '{key}' field"))
    };

    let descr = field("descr")?;
    let quote = descr.chars().next().filter(|c| *c == '\'' || *c == '"')
        .ok_or("structured dtypes are not supported")?;
    let descr = descr[1..].split(quote).next().unwrap_or_default();
    let (storage, big_endian) = StorageType::from_npy_descr(descr)
        .ok_or_else(|| format!("unsupported dtype '{descr}'"))?;

    if field("fortran_order")?.starts_with("True") {
        return Err("Fortran-ordered arrays are not supported".into());
    }

    let shape = field("shape")?;
    let shape = shape.strip_prefix('(')
        .and_then(|rest| rest.split(')').next())
        .ok_or("malformed shape")?;
    let shape = shape.split(',')
        .map(str::trim)
        .filter(|dim| !dim.is_empty())
        .map(|dim| dim.parse::<usize>().map_err(|_| format!("malformed shape dimension '{dim}'")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((storage, big_endian, shape))
}

/// Host data and dtype of a tensor value, for writing to disk.
fn tensor_data(value: &Value, path: &str) -> Result<(ArrayD<f32>, Dtype), SheafError> {
    match value.ensure_host()? {
        Value::Tensor { data, dtype } => Ok((Arc::unwrap_or_clone(data), dtype)),
        other => Err(runtime_error(format!(
            "io save '{path}': expected a tensor, got {}", other.type_name(),
        ))),
    }
}

/// Encodes a tensor as raw little-endian bytes. Without an explicit storage
/// type, the tensor's own dtype is used.
pub fn encode_raw(value: &Value, storage: Option<StorageType>, path: &str) -> Result<Vec<u8>, SheafError> {
    let (data, dtype) = tensor_data(value, path)?;
    let storage = storage.unwrap_or(StorageType::from_runtime(dtype));
    let mut bytes = Vec::with_capacity(data.len() * storage.size());
    storage.encode(data.iter().copied(), &mut bytes)
        .map_err(|message| runtime_error(format!("io save '{path}': {message}")))?;
    Ok(bytes)
}

/// Encodes a tensor as a version 1.0 `.npy` file.
pub fn encode_npy(value: &Value, storage: Option<StorageType>, path: &str) -> Result<Vec<u8>, SheafError> {
    let (data, dtype) = tensor_data(value, path)?;
    let storage = storage.unwrap_or(StorageType::from_runtime(dtype));
    let descr = storage.npy_descr().ok_or_else(|| runtime_error(format!(
        "io save '{path}': .npy has no {} dtype, pass another one such as :f32", storage.name(),
    )))?;
    let shape = match data.shape() {
        [] => "()".to_string(),
        [dim] => format!("({dim},)"),
        dims => format!("({})", dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ")),
    };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    // The data must start on a 64-byte boundary, and the header ends with a newline.
    let padding = (64 - (NPY_MAGIC.len() + 4 + header.len() + 1) % 64) % 64;
    header.extend(std::iter::repeat_n(' ', padding));
    header.push('\n');
    let header_len = u16::try_from(header.len())
        .map_err(|_| runtime_error(format!("io save '{path}': shape is too large for a .npy header")))?;

    let mut bytes = Vec::with_capacity(NPY_MAGIC.len() + 4 + header.len() + data.len() * storage.size());
    bytes.extend_from_slice(NPY_MAGIC);
    bytes.extend_from_slice(&[1, 0]);
    bytes.extend_from_slice(&header_len.to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    storage.encode(data.iter().copied(), &mut bytes)
        .map_err(|message| runtime_error(format!("io save '{path}': {message}")))?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_npy_headers() {
        let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (3, 4), }";
        assert_eq!(parse_npy_header(header), Ok((StorageType::F32, false, vec![3, 4])));
        let header = "{'descr': '>i8', 'fortran_order': False, 'shape': (5,), }";
        assert_eq!(parse_npy_header(header), Ok((StorageType::I64, true, vec![5])));
        let header = "{'descr': '|u1', 'fortran_order': False, 'shape': (), }";
        assert_eq!(parse_npy_header(header), Ok((StorageType::U8, false, vec![])));
        assert!(parse_npy_header("{'descr': '<c8', 'fortran_order': False, 'shape': (2,), }").is_err());
        assert!(parse_npy_header("{'descr': '<f4', 'fortran_order': True, 'shape': (2,), }").is_err());
        assert!(parse_npy_header("{'descr': [('a', '<f4')], 'fortran_order': False, 'shape': (2,), }").is_err());
    }

    #[test]
    fn npy_data_is_aligned() {
        let value = Value::Tensor {
            data: Arc::new(ArrayD::from_shape_vec(IxDyn(&[2, 2]), vec![1.0, 2.0, 3.0, 4.0]).unwrap()),
            dtype: Dtype::F32,
        };
        let bytes = encode_npy(&value, None, "x.npy").unwrap();
        let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        assert_eq!((10 + header_len) % 64, 0);
        assert_eq!(bytes[10 + header_len - 1], b'\n');
        let header = std::str::from_utf8(&bytes[10..10 + header_len]).unwrap();
        assert_eq!(parse_npy_header(header), Ok((StorageType::F32, false, vec![2, 2])));
        assert_eq!(bytes.len(), 10 + header_len + 16);
    }

    #[test]
    fn decodes_both_byte_orders() {
        let mut values = Vec::new();
        StorageType::I16.decode(&[0xff, 0xfe, 0x01, 0x00], false, &mut values).unwrap();
        StorageType::U16.decode(&[0x01, 0x02], true, &mut values).unwrap();
        assert_eq!(values, [-257.0, 1.0, 258.0]);
    }

    #[test]
    fn rejects_integers_outside_i32() {
        let mut values = Vec::new();
        let raw = (1i64 << 40).to_le_bytes();
        assert!(StorageType::I64.decode(&raw, false, &mut values).is_err());
        assert!(StorageType::U32.decode(&u32::MAX.to_le_bytes(), false, &mut values).is_err());
    }

    #[test]
    fn matches_wildcards() {
        assert!(wildcard_match("shard-*.bin", "shard-001.bin"));
        assert!(wildcard_match("shard-*.bin", "shard-.bin"));
        assert!(wildcard_match("shard-00?.bin", "shard-007.bin"));
        assert!(wildcard_match("*a*b*", "xxaxxbxx"));
        assert!(wildcard_match("*", ""));
        assert!(!wildcard_match("shard-*.bin", "shard-001.npy"));
        assert!(!wildcard_match("shard-00?.bin", "shard-0007.bin"));
        assert!(!wildcard_match("*a*b", "xxaxxbxa"));
    }

    #[test]
    fn encodes_checked_integers() {
        let mut bytes = Vec::new();
        StorageType::U8.encode([0.0, 255.0].into_iter(), &mut bytes).unwrap();
        assert_eq!(bytes, [0, 255]);
        assert!(StorageType::U8.encode([256.0].into_iter(), &mut bytes).is_err());
        assert!(StorageType::I16.encode([1.5].into_iter(), &mut bytes).is_err());
        assert!(StorageType::I32.encode([f32::NAN].into_iter(), &mut bytes).is_err());
    }
}
