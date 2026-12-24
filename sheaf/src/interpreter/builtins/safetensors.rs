//! SafeTensors format loader.
//! Format: 8-byte LE header size + JSON header + raw tensor data.
//! f16 and bf16 tensors go straight to the device, as DeviceBuffers.
//! Flat dot-separated keys are auto-nested into hierarchical dicts;
//! contiguous numeric siblings (0, 1, 2, ...) become Value::List.

use crate::core::error::SheafError;
use crate::interpreter::array_file::expand_glob;
use crate::interpreter::env::runtime_error;
use crate::interpreter::value::{Dtype, Value};
use ndarray::{ArrayD, IxDyn};
use crate::runtime::iree_session::IreeSession;
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::Arc;

/// Tensors by flat key, with the file each one came from.
type FlatTensors = BTreeMap<String, (String, Value)>;

/// Device session for 16-bit tensors, opened on the first one of a load.
type HalfSession = OnceCell<Option<Arc<IreeSession>>>;

/// Loads a safetensors file. Tensors are read one at a time, so the file is
/// never held in memory as a whole.
pub fn load_safetensors(path: &str) -> Result<Value, SheafError> {
    let mut tensors = FlatTensors::new();
    read_tensors(path, None, &HalfSession::new(), &mut tensors)?;
    Ok(nest_tensors(tensors))
}

/// Loads the safetensors files matching `pattern` as one set of tensors.
pub fn load_safetensors_glob(pattern: &str) -> Result<Value, SheafError> {
    let mut tensors = FlatTensors::new();
    let session = HalfSession::new();
    for path in expand_glob(pattern)? {
        read_tensors(&path, None, &session, &mut tensors)?;
    }
    Ok(nest_tensors(tensors))
}

/// Loads the tensors listed in a HuggingFace shard index, such as
/// `model.safetensors.index.json`, from the files next to it.
pub fn load_safetensors_index(path: &str) -> Result<Value, SheafError> {
    let error = |message: String| runtime_error(format!("io load '{path}': {message}"));
    let text = std::fs::read_to_string(path).map_err(|e| error(e.to_string()))?;
    let index: serde_json::Value = serde_json::from_str(&text).map_err(|e| error(e.to_string()))?;
    let weight_map = index.get("weight_map").and_then(|map| map.as_object())
        .ok_or_else(|| error("the index has no weight_map".into()))?;
    let mut files: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    for (key, file) in weight_map {
        let file = file.as_str()
            .ok_or_else(|| error(format!("the file of '{key}' is not a string")))?;
        files.entry(file).or_default().insert(key.clone());
    }
    let directory = std::path::Path::new(path).parent().unwrap_or(std::path::Path::new(""));
    let mut tensors = FlatTensors::new();
    let session = HalfSession::new();
    for (file, keys) in &files {
        let shard = directory.join(file).to_string_lossy().into_owned();
        read_tensors(&shard, Some(keys), &session, &mut tensors)?;
        if let Some(missing) = keys.iter().find(|key| !tensors.contains_key(*key)) {
            return Err(error(format!("'{shard}' has no tensor '{missing}'")));
        }
    }
    Ok(nest_tensors(tensors))
}

/// Reads the tensors of one file into `out`, or only those in `only`.
fn read_tensors(
    path: &str,
    only: Option<&BTreeSet<String>>,
    session: &HalfSession,
    out: &mut FlatTensors,
) -> Result<(), SheafError> {
    let error = |message: String| runtime_error(format!("io load '{path}': {message}"));
    let file = File::open(path).map_err(|e| error(e.to_string()))?;
    let length = file.metadata().map_err(|e| error(e.to_string()))?.len();
    let mut size = [0u8; 8];
    file.read_exact_at(&mut size, 0).map_err(|_| error("file too small for a safetensors header".into()))?;
    let header_size = u64::from_le_bytes(size);
    let data_start = 8u64.checked_add(header_size).filter(|start| *start <= length)
        .ok_or_else(|| error(format!("header size {header_size} exceeds file length {length}")))?;
    let mut header = vec![0u8; header_size as usize];
    file.read_exact_at(&mut header, 8).map_err(|e| error(e.to_string()))?;
    let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&header)
        .map_err(|e| error(format!("invalid header: {e}")))?;
    let data_length = length - data_start;

    let mut raw = Vec::new();
    for (key, info) in &header {
        if key == "__metadata__" || only.is_some_and(|keys| !keys.contains(key)) {
            continue;
        }
        let invalid = |message: &str| error(format!("tensor '{key}': {message}"));
        let info = info.as_object().ok_or_else(|| invalid("entry is not an object"))?;
        let dtype = info.get("dtype").and_then(|v| v.as_str())
            .ok_or_else(|| invalid("missing dtype"))?;
        let element_size = dtype_size(dtype)
            .ok_or_else(|| invalid(&format!("unsupported dtype '{dtype}'")))?;
        let shape = info.get("shape").and_then(|v| v.as_array())
            .and_then(|dims| dims.iter().map(|d| d.as_u64().map(|d| d as usize)).collect::<Option<Vec<_>>>())
            .ok_or_else(|| invalid("missing or malformed shape"))?;
        let (start, end) = match info.get("data_offsets").and_then(|v| v.as_array()).map(Vec::as_slice) {
            Some([start, end]) => start.as_u64().zip(end.as_u64())
                .ok_or_else(|| invalid("malformed data_offsets"))?,
            _ => return Err(invalid("missing or malformed data_offsets")),
        };
        if start > end || end > data_length {
            return Err(invalid(&format!("offsets [{start}, {end}] exceed the data length {data_length}")));
        }
        let expected = shape.iter().product::<usize>() as u64 * element_size;
        if end - start != expected {
            return Err(invalid(&format!(
                "shape {shape:?} of {dtype} needs {expected} bytes, the offsets span {}", end - start,
            )));
        }

        raw.resize((end - start) as usize, 0);
        file.read_exact_at(&mut raw, data_start + start).map_err(|e| invalid(&e.to_string()))?;
        let half = match dtype {
            "F16" => Some(Dtype::F16),
            "BF16" => Some(Dtype::BF16),
            _ => None,
        };
        let value = if let Some(half) = half
            && let Some(session) = device_session(session)
        {
            crate::runtime::buffer_convert::upload_half_tensor(session, &raw, &shape, half)
                .map_err(|e| invalid(&e.to_string()))?
        } else {
            let (values, dtype) = decode_raw(&raw, dtype).map_err(|message| invalid(&message))?;
            let data = ArrayD::from_shape_vec(IxDyn(&shape), values).map_err(|e| invalid(&e.to_string()))?;
            Value::Tensor { data: Arc::new(data), dtype }
        };
        if let Some((source, _)) = out.get(key) {
            return Err(error(format!("tensor '{key}' is also in '{source}'")));
        }
        out.insert(key.clone(), (path.to_string(), value));
    }
    Ok(())
}

/// Keeping f16 and bf16 tensors on the device avoids widening them to f32
/// on the host, which would double their size. Without a device session,
/// they stay on the host.
fn device_session(session: &HalfSession) -> Option<&Arc<IreeSession>> {
    session.get_or_init(|| match crate::runtime::iree_session::shared_session() {
        Ok(session) => Some(session),
        Err(error) => {
            if crate::core::config::verbosity() >= 1 {
                crate::sheaf_msg!("io load: no device ({error}), 16-bit tensors stay on the host as f32");
            }
            None
        }
    }).as_ref()
}

fn dtype_size(dtype: &str) -> Option<u64> {
    match dtype {
        "BOOL" | "U8" => Some(1),
        "F16" | "BF16" => Some(2),
        "F32" | "I32" => Some(4),
        "F64" | "I64" => Some(8),
        _ => None,
    }
}

fn nest_tensors(tensors: FlatTensors) -> Value {
    nest_flat_keys(tensors.into_iter().map(|(key, (_, value))| (key, value)).collect())
}

fn decode_raw(raw: &[u8], dtype: &str) -> Result<(Vec<f32>, Dtype), String> {
    match dtype {
        "F32" => Ok((
            raw.as_chunks::<4>().0.iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            Dtype::F32,
        )),
        "F64" => Ok((
            raw.as_chunks::<8>().0.iter()
                .map(|c| f64::from_le_bytes(*c) as f32)
                .collect(),
            Dtype::F32,
        )),
        "F16" => Ok((
            raw.as_chunks::<2>().0.iter()
                .map(|c| crate::core::dtype::f16_bits_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            Dtype::F16,
        )),
        "BF16" => Ok((
            raw.as_chunks::<2>().0.iter()
                .map(|c| crate::core::dtype::bf16_bits_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            Dtype::BF16,
        )),
        "I32" => Ok((
            raw.as_chunks::<4>().0.iter()
                .map(|c| i32::from_le_bytes(*c) as f32)
                .collect(),
            Dtype::I32,
        )),
        "I64" => Ok((
            raw.as_chunks::<8>().0.iter()
                .map(|c| i64::from_le_bytes(*c) as f32)
                .collect(),
            Dtype::I32,
        )),
        "BOOL" => Ok((
            raw.iter().map(|&b| if b != 0 { 1.0 } else { 0.0 }).collect(),
            Dtype::Bool,
        )),
        "U8" => Ok((
            raw.iter().map(|&b| b as f32).collect(),
            Dtype::I32,
        )),
        other => Err(format!("unsupported dtype '{}'", other)),
    }
}

enum TreeNode {
    Leaf(Value),
    Branch(BTreeMap<String, TreeNode>),
}

fn nest_flat_keys(flat: BTreeMap<String, Value>) -> Value {
    let mut root = TreeNode::Branch(BTreeMap::new());
    for (key, value) in flat {
        let segments: Vec<&str> = key.split('.').collect();
        insert_tree(&mut root, &segments, value);
    }
    tree_to_value(root)
}

fn insert_tree(node: &mut TreeNode, segs: &[&str], value: Value) {
    if segs.is_empty() {
        *node = TreeNode::Leaf(value);
        return;
    }
    if let TreeNode::Branch(children) = node {
        let child = children.entry(segs[0].to_string())
            .or_insert_with(|| TreeNode::Branch(BTreeMap::new()));
        insert_tree(child, &segs[1..], value);
    }
}

fn tree_to_value(node: TreeNode) -> Value {
    match node {
        TreeNode::Leaf(v) => v,
        TreeNode::Branch(children) => {
            let n = children.len();
            if n == 0 {
                return Value::Dict(BTreeMap::new());
            }
            // Contiguous numeric keys 0..n -> Value::List
            let all_numeric = children.keys().all(|k| k.parse::<usize>().is_ok());
            if all_numeric {
                let max_idx = children.keys()
                    .filter_map(|k| k.parse::<usize>().ok())
                    .max()
                    .unwrap_or(0);
                if max_idx + 1 == n {
                    let mut items: Vec<(usize, TreeNode)> = children.into_iter()
                        .map(|(k, v)| (k.parse::<usize>().unwrap(), v))
                        .collect();
                    items.sort_by_key(|(idx, _)| *idx);
                    return Value::List(
                        items.into_iter().map(|(_, v)| tree_to_value(v)).collect()
                    );
                }
            }
            Value::Dict(
                children.into_iter()
                    .map(|(k, v)| (k, tree_to_value(v)))
                    .collect()
            )
        }
    }
}

/// Serialize `Value` to the safetensors format.
///
/// Nested values are flattened into dot-separated keys, while tensor leaves
/// store the raw tensor data.
///
/// This is the inverse of `load_safetensors` for tensor-containing values.
pub fn save_safetensors(value: &Value) -> Result<Vec<u8>, SheafError> {
    let mut entries: Vec<(String, TensorEntry)> = Vec::new();
    flatten_into(value, "", &mut entries)?;
    // Deterministic, sorted-by-key output (matches typical HF checkpoints).
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut header = serde_json::Map::new();
    let mut data_buf: Vec<u8> = Vec::new();
    for (key, entry) in &entries {
        let start = data_buf.len();
        data_buf.extend_from_slice(&entry.bytes);
        let end = data_buf.len();
        header.insert(
            key.clone(),
            serde_json::json!({
                "dtype": entry.dtype_str,
                "shape": entry.shape,
                "data_offsets": [start, end],
            }),
        );
    }

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))
        .map_err(|e| runtime_error(format!("safetensors: serialize header: {}", e)))?;

    // Pad header with spaces so the data section is 8-byte aligned (safetensors
    // convention; trailing whitespace is ignored by JSON parsers).
    while (8 + header_bytes.len()) % 8 != 0 {
        header_bytes.push(b' ');
    }

    let mut out = Vec::with_capacity(8 + header_bytes.len() + data_buf.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&data_buf);
    Ok(out)
}

struct TensorEntry {
    dtype_str: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn prefixed(prefix: &str, seg: &str) -> String {
    if prefix.is_empty() {
        seg.to_string()
    } else {
        format!("{}.{}", prefix, seg)
    }
}

fn leaf_key(prefix: &str, fallback: &str) -> String {
    if prefix.is_empty() { fallback.to_string() } else { prefix.to_string() }
}

fn flatten_into(
    value: &Value,
    prefix: &str,
    out: &mut Vec<(String, TensorEntry)>,
) -> Result<(), SheafError> {
    match value {
        Value::Dict(map) => {
            for (k, v) in map {
                flatten_into(v, &prefixed(prefix, k), out)?;
            }
            Ok(())
        }
        Value::List(items) | Value::Tuple(items) => {
            for (i, v) in items.iter().enumerate() {
                flatten_into(v, &prefixed(prefix, &i.to_string()), out)?;
            }
            Ok(())
        }
        Value::Tensor { data, dtype } => {
            out.push((leaf_key(prefix, "tensor"), tensor_to_entry(data, *dtype)?));
            Ok(())
        }
        Value::DeviceBuffer(db) => {
            let host = db
                .to_host()
                .map_err(|e| runtime_error(format!("safetensors: D2H: {}", e)))?;
            out.push((leaf_key(prefix, "tensor"), tensor_to_entry(&host, db.dtype)?));
            Ok(())
        }
        // Scalars are stored as 0-d tensors so they survive a round trip.
        Value::Int(n) => {
            out.push((
                leaf_key(prefix, "value"),
                TensorEntry { dtype_str: "I32", shape: vec![], bytes: (*n as i32).to_le_bytes().to_vec() },
            ));
            Ok(())
        }
        Value::Float(f) => {
            out.push((
                leaf_key(prefix, "value"),
                TensorEntry { dtype_str: "F32", shape: vec![], bytes: f.to_le_bytes().to_vec() },
            ));
            Ok(())
        }
        Value::Bool(b) => {
            out.push((
                leaf_key(prefix, "value"),
                TensorEntry { dtype_str: "BOOL", shape: vec![], bytes: vec![if *b { 1 } else { 0 }] },
            ));
            Ok(())
        }
        Value::String(_) | Value::Keyword(_) | Value::Nil | Value::Function { .. } | Value::BuiltinFn { .. }
        | Value::Slice { .. } | Value::ArrayFile(_) => {
            Err(runtime_error(format!(
                "safetensors: cannot serialize {} (only tensors and nested dicts/lists)",
                value.type_name()
            )))
        }
    }
}

fn tensor_to_entry(data: &ArrayD<f32>, dtype: Dtype) -> Result<TensorEntry, SheafError> {
    let shape: Vec<usize> = data.shape().to_vec();
    let flat: Vec<f32> = data.iter().copied().collect();
    let (dtype_str, bytes) = match dtype {
        Dtype::F16 => {
            let mut b = Vec::with_capacity(flat.len() * 2);
            for f in &flat {
                b.extend_from_slice(&crate::core::dtype::f32_to_f16_bits(*f).to_le_bytes());
            }
            ("F16", b)
        }
        Dtype::BF16 => {
            let mut b = Vec::with_capacity(flat.len() * 2);
            for f in &flat {
                b.extend_from_slice(&crate::core::dtype::f32_to_bf16_bits(*f).to_le_bytes());
            }
            ("BF16", b)
        }
        Dtype::F32 => {
            let mut b = Vec::with_capacity(flat.len() * 4);
            for f in &flat {
                b.extend_from_slice(&f.to_le_bytes());
            }
            ("F32", b)
        }
        Dtype::I32 => {
            let mut b = Vec::with_capacity(flat.len() * 4);
            for f in &flat {
                b.extend_from_slice(&(*f as i32).to_le_bytes());
            }
            ("I32", b)
        }
        Dtype::Bool => (
            "BOOL",
            flat.iter().map(|f| if *f != 0.0 { 1u8 } else { 0u8 }).collect(),
        ),
        Dtype::F64 | Dtype::I64 => {
            return Err(runtime_error(format!(
                "safetensors: unsupported runtime tensor dtype {}",
                dtype,
            )));
        }
    };
    Ok(TensorEntry { dtype_str, shape, bytes })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Loads safetensors bytes through a temporary file.
    fn load_bytes(bytes: &[u8]) -> Result<Value, SheafError> {
        static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("sheaf_safetensors_{}_{id}.safetensors", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let loaded = load_safetensors(&path.to_string_lossy());
        std::fs::remove_file(&path).unwrap();
        loaded
    }

    fn typed_tensor(vals: &[f32], shape: &[usize], dtype: Dtype) -> Value {
        Value::Tensor {
            data: Arc::new(ArrayD::from_shape_vec(IxDyn(shape), vals.to_vec()).unwrap()),
            dtype,
        }
    }

    fn tensor(vals: &[f32], shape: &[usize]) -> Value {
        typed_tensor(vals, shape, Dtype::F32)
    }

    fn get<'a>(v: &'a Value, key: &str) -> &'a Value {
        match v {
            Value::Dict(m) => m.get(key).expect("missing key"),
            _ => panic!("expected dict"),
        }
    }

    fn at(v: &Value, idx: usize) -> &Value {
        match v {
            Value::List(items) => &items[idx],
            _ => panic!("expected list"),
        }
    }

    fn tdata(v: &Value) -> &ArrayD<f32> {
        match v {
            Value::Tensor { data, .. } => data,
            _ => panic!("expected tensor"),
        }
    }

    /// Checks that a nested pytree can be saved and loaded back correctly.
    /// Uses a GPT-like pytree {:head {:w [2 2]} :blocks [{:w} {:w}]}.
    #[test]
    fn save_load_roundtrip_nested() {
        let head = Value::Dict(
            [("w".to_string(), tensor(&[1.0, 2.0, 3.0, 4.0], &[2, 2]))]
                .into_iter()
                .collect(),
        );
        let block = |a: f32| -> Value {
            Value::Dict(
                [("w".to_string(), tensor(&[a, a + 1.0, a + 2.0, a + 3.0], &[2, 2]))]
                    .into_iter()
                    .collect(),
            )
        };
        let blocks = Value::List(vec![block(10.0), block(20.0)]);
        let root = Value::Dict(
            [("head".to_string(), head), ("blocks".to_string(), blocks)]
                .into_iter()
                .collect(),
        );

        let bytes = save_safetensors(&root).unwrap();
        assert!(bytes.len() > 8);
        let loaded = load_bytes(&bytes).unwrap();

        assert_eq!(tdata(get(get(&loaded, "head"), "w")), tdata(get(get(&root, "head"), "w")));
        assert_eq!(
            tdata(get(at(get(&loaded, "blocks"), 0), "w")),
            tdata(get(at(get(&root, "blocks"), 0), "w"))
        );
        assert_eq!(
            tdata(get(at(get(&loaded, "blocks"), 1), "w")),
            tdata(get(at(get(&root, "blocks"), 1), "w"))
        );
    }

    /// Checks the output is well-formed: 8-byte LE header length, valid JSON, and the
    /// data section begins on an 8-byte boundary.
    #[test]
    fn save_emits_valid_layout() {
        let bytes = save_safetensors(&tensor(&[1.5, -2.25, 0.0, 7.0], &[4])).unwrap();
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        assert!(8 + n <= bytes.len());
        let _: serde_json::Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
        assert_eq!((8 + n) % 8, 0, "data section should be 8-byte aligned");
    }

    #[test]
    fn save_load_preserves_sixteen_bit_dtypes() {
        for dtype in [Dtype::F16, Dtype::BF16] {
            let value = typed_tensor(&[1.0, -2.0], &[2], dtype);
            let bytes = save_safetensors(&value).unwrap();
            let loaded = load_bytes(&bytes).unwrap();
            let loaded_dtype = match get(&loaded, "tensor") {
                Value::Tensor { dtype, .. } => *dtype,
                Value::DeviceBuffer(buffer) => buffer.dtype,
                other => panic!("expected a tensor, got {}", other.type_name()),
            };
            assert_eq!(loaded_dtype, dtype);
            let host = get(&loaded, "tensor").ensure_host().unwrap();
            assert_eq!(tdata(&host).as_slice().unwrap(), [1.0, -2.0]);
        }
    }

    #[test]
    fn save_rejects_dtypes_without_runtime_storage() {
        for dtype in [Dtype::F64, Dtype::I64] {
            let value = typed_tensor(&[1.0], &[1], dtype);
            let error = save_safetensors(&value).unwrap_err();
            assert!(error.to_string().contains("unsupported runtime tensor dtype"));
        }
    }
}
