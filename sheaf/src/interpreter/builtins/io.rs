use super::*;
use super::safetensors::{LoadOptions, Selection};
use crate::interpreter::array_file::{self, ArrayFile, StorageType};
use crate::io::HubFile;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(super) fn register(env: &mut Env) {
    register_native_builtin(env, OpId::Print, builtin_print);
    register_native_builtin(env, OpId::Str, builtin_str);
    register_native_builtin(env, OpId::StrCall, builtin_str_call);
    register_native_builtin(env, OpId::Io, builtin_io);
    register_native_builtin(env, OpId::Gensym, builtin_gensym);
    register_native_builtin(env, OpId::SymbolPredicate, builtin_symbol_q);
    register_native_builtin(env, OpId::Time, builtin_time_ns);
    register_native_builtin(env, OpId::SliceRange, builtin_slice_range);
}

fn builtin_print(args: &[Value], kw: &BTreeMap<String, Value>) -> R {
    let end = match kw.get("end") {
        Some(Value::String(s)) => s.as_str(),
        _ => "\n",
    };
    if args.is_empty() {
        print!("{}", end);
        flush_stdout();
        return Ok(Value::Nil);
    }
    let output = if args.len() == 1 {
        format!("{}", args[0])
    } else if let Value::String(s) = &args[0] {
        if s.contains("{}") || s.contains("{:") {
            format_string(s, &args[1..])
        } else {
            args.iter().map(|a| format!("{}", a)).collect::<Vec<_>>().join(" ")
        }
    } else {
        args.iter().map(|a| format!("{}", a)).collect::<Vec<_>>().join(" ")
    };
    print!("{}{}", output, end);
    if !end.ends_with('\n') {
        flush_stdout();
    }
    Ok(Value::Nil)
}

fn flush_stdout() {
    use std::io::Write;
    let _ = std::io::stdout().flush();
}

fn format_string(fmt: &str, vals: &[Value]) -> String {
    let mut result = String::new();
    let mut val_idx = 0;
    let mut chars = fmt.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '{' {
            if chars.peek() == Some(&'{') {
                chars.next();
                result.push('{');
                continue;
            }
            let mut spec = String::new();
            let mut closed = false;
            for ch in chars.by_ref() {
                if ch == '}' { closed = true; break; }
                spec.push(ch);
            }
            if !closed {
                result.push('{');
                result.push_str(&spec);
                continue;
            }
            if let Some(val) = vals.get(val_idx) {
                val_idx += 1;
                result.push_str(&format_value_with_spec(val, &spec));
            } else {
                result.push_str("{}");
            }
        } else if c == '}' && chars.peek() == Some(&'}') {
            chars.next();
            result.push('}');
        } else {
            result.push(c);
        }
    }
    result
}

fn format_value_with_spec(val: &Value, spec: &str) -> String {
    if spec.is_empty() {
        return format!("{}", val);
    }
    let spec = spec.strip_prefix(':').unwrap_or(spec);
    if let Some(rest) = spec.strip_prefix('.')
        && let Some(prec_str) = rest.strip_suffix('f')
        && let Ok(prec) = prec_str.parse::<usize>()
    {
        let f = match val {
                    Value::Float(x) => *x as f64,
                    Value::Int(n) => *n as f64,
                    Value::Tensor { data, .. } => data.first().copied().unwrap_or(0.0) as f64,
                    _ => return format!("{}", val),
                };
        return format!("{:.prec$}", f, prec = prec);
    }
    format!("{}", val)
}

fn builtin_str(args: &[Value], _kw: &BTreeMap<String, Value>) -> R {
    if args.is_empty() { return Ok(Value::String(String::new())); }
    let mut s = String::new();
    for a in args {
        use std::fmt::Write;
        write!(s, "{}", a).unwrap();
    }
    Ok(Value::String(s))
}

fn builtin_str_call(args: &[Value], _kw: &BTreeMap<String, Value>) -> R {
    if args.len() < 2 {
        return Err(runtime_error("str-call: expected (str-call method string ...)"));
    }
    let method = match &args[0] {
        Value::String(s) => s.as_str(),
        _ => return Err(runtime_error("str-call: first arg must be a string method name")),
    };
    match method {
        "upper" | "lower" | "trim" if args.len() != 2 => {
            return Err(arity_error(&format!("str-call {method}"), 2, args.len()));
        }
        "startswith" | "endswith" | "contains" | "split" if args.len() > 3 => {
            return Err(runtime_error(format!(
                "str-call {method}: expected 2 or 3 arguments, got {}", args.len()
            )));
        }
        _ => {}
    }
    let s = match &args[1] {
        Value::String(s) => s.clone(),
        other => format!("{}", other),
    };
    let extra = &args[2..];
    match method {
        "format" => {
            let result = format_string(&s, extra);
            Ok(Value::String(result))
        }
        "upper" => Ok(Value::String(s.to_uppercase())),
        "lower" => Ok(Value::String(s.to_lowercase())),
        "trim" => Ok(Value::String(s.trim().to_string())),
        "replace" => {
            if extra.len() != 2 {
                return Err(runtime_error("str-call replace: expected (str-call \"replace\" s from to)"));
            }
            let from = format!("{}", extra[0]);
            let to = format!("{}", extra[1]);
            Ok(Value::String(s.replace(&from, &to)))
        }
        "startswith" => {
            let prefix = extra.first().map(|v| format!("{}", v)).unwrap_or_default();
            Ok(Value::Bool(s.starts_with(&prefix)))
        }
        "endswith" => {
            let suffix = extra.first().map(|v| format!("{}", v)).unwrap_or_default();
            Ok(Value::Bool(s.ends_with(&suffix)))
        }
        "contains" => {
            let sub = extra.first().map(|v| format!("{}", v)).unwrap_or_default();
            Ok(Value::Bool(s.contains(&sub)))
        }
        "split" => {
            let sep = extra.first().map(|v| format!("{}", v)).unwrap_or_else(|| " ".to_string());
            let parts: Vec<Value> = s.split(&sep).map(|p| Value::String(p.to_string())).collect();
            Ok(Value::List(parts))
        }
        _ => Err(runtime_error(format!("str-call: unknown method '{}'", method))),
    }
}

fn builtin_io(args: &[Value], _kw: &BTreeMap<String, Value>) -> R {
    let verb = match args.first() {
        Some(Value::String(s)) => s.as_str(),
        _ => return Err(runtime_error("io: first argument must be a string verb")),
    };
    match verb {
        "entropy" => {
            if args.len() > 2 {
                return Err(runtime_error(format!(
                    "io entropy: expected at most 2 arguments, got {}", args.len()
                )));
            }
            let count = match args.get(1) {
                Some(count) => scalar_integer(count, "io entropy: byte count")?,
                None => 4,
            };
            if !(1..=8).contains(&count) {
                return Err(runtime_error(format!(
                    "io entropy: byte count must be between 1 and 8, got {}", count
                )));
            }
            let mut bytes = [0u8; 8];
            getrandom::getrandom(&mut bytes[..count as usize]).map_err(|e| {
                runtime_error(format!("io: entropy: {}", e))
            })?;
            // Sign-extend, so that 4 bytes give an int32.
            let shift = 64 - 8 * count as u32;
            Ok(Value::Int(((u64::from_le_bytes(bytes) << shift) as i64) >> shift))
        }
        "read" => {
            if args.len() != 2 {
                return Err(arity_error("io read", 2, args.len()));
            }
            let path = match args.get(1) {
                Some(Value::String(s)) => s,
                _ => return Err(runtime_error("io read: expected path string")),
            };
            let contents = std::fs::read_to_string(path)
                .map_err(|e| runtime_error(format!("io read '{}': {}", path, e)))?;
            Ok(Value::String(contents))
        }
        "exists" => {
            if args.len() != 2 {
                return Err(arity_error("io exists", 2, args.len()));
            }
            let path = match args.get(1) {
                Some(Value::String(s)) => s,
                _ => return Err(runtime_error("io exists: expected path string")),
            };
            Ok(Value::Bool(std::path::Path::new(path).exists()))
        }
        "save" => {
            if !(3..=4).contains(&args.len()) {
                return Err(runtime_error(format!("io save: expected 3 or 4 arguments, got {}", args.len())));
            }
            let path = match args.get(1) {
                Some(Value::String(s)) => s,
                _ => return Err(runtime_error("io save: expected path string")),
            };
            let value = &args[2];
            let (format, storage) = resolve_format(path, hint_argument(args.get(3), "io save")?, "io save")?;
            if let Some(parent) = std::path::Path::new(path).parent()
                && !parent.exists()
            {
                std::fs::create_dir_all(parent)
                    .map_err(|e| runtime_error(format!("io save: mkdir '{}': {}", parent.display(), e)))?;
            }
            let data = match format {
                Some(Format::Npy) => array_file::encode_npy(value, storage, path)?,
                Some(Format::Raw) => array_file::encode_raw(value, storage, path)?,
                Some(Format::Safetensors) => super::safetensors::save_safetensors(value)?,
                Some(Format::Pickle) => super::pickle::save_pickle(value)?,
                Some(Format::Text) => match value {
                    Value::String(s) => s.clone().into_bytes(),
                    other => return Err(runtime_error(format!(
                        "io save '{}': text files hold strings, got {}", path, other.type_name()
                    ))),
                },
                Some(Format::Json | Format::SafetensorsIndex) | None => {
                    let json = value_to_json(value)?;
                    serde_json::to_vec(&json)
                        .map_err(|e| runtime_error(format!("io save: serialize: {}", e)))?
                }
            };
            std::fs::write(path, data)
                .map_err(|e| runtime_error(format!("io save '{}': {}", path, e)))?;
            Ok(Value::Nil)
        }
        "load" => {
            if args.len() < 2 {
                return Err(arity_error("io load", 2, args.len()));
            }
            let path = match args.get(1) {
                Some(Value::String(s)) => s,
                _ => return Err(runtime_error("io load: expected path string")),
            };
            let (hint, options, selection) = load_arguments(&args[2..])?;
            let (format, storage) = resolve_format(path, hint, "io load")?;
            let safetensors = matches!(format, Some(Format::Safetensors | Format::SafetensorsIndex));
            for (given, option) in [(options.dtype.is_some(), "dtype"), (selection.is_some(), "select")] {
                if given && !safetensors {
                    return Err(runtime_error(format!(
                        "io load '{}': the :{} option only applies to safetensors files", path, option
                    )));
                }
            }
            let selection = selection.as_ref();
            // Checked here, before any download
            match (format, storage) {
                (Some(Format::Npy), Some(_)) => return Err(runtime_error(format!(
                    "io load '{}': the dtype of a .npy file comes from its header", path
                ))),
                (Some(Format::Raw), None) => return Err(runtime_error(format!(
                    "io load '{}': raw binary files need a dtype, as in (io \"load\" \"{}\" :f32)", path, path
                ))),
                _ => {}
            }
            let hub_file = HubFile::parse(path)?;
            if hub_file.is_some() && array_file::is_glob(path) {
                return Err(runtime_error(format!("io load '{}': hf:// paths can't have wildcards", path)));
            }
            let fetched = hub_file.as_ref().map(HubFile::fetch).transpose()?;
            let local = fetched.as_ref().map(|(local, _)| local.to_string_lossy().into_owned());
            let path: &str = local.as_deref().unwrap_or(path);
            match format {
                Some(Format::Npy) => {
                    let array = if array_file::is_glob(path) {
                        ArrayFile::open_sharded(path, None)?
                    } else {
                        ArrayFile::open_npy(path)?
                    };
                    return Ok(Value::ArrayFile(Arc::new(array)));
                }
                Some(Format::Raw) => {
                    let storage = storage.expect("checked before the download");
                    let array = if array_file::is_glob(path) {
                        ArrayFile::open_sharded(path, Some(storage))?
                    } else {
                        ArrayFile::open_raw(path, storage)?
                    };
                    return Ok(Value::ArrayFile(Arc::new(array)));
                }
                Some(Format::Safetensors) if array_file::is_glob(path) => {
                    return super::safetensors::load_safetensors_glob(path, options, selection);
                }
                Some(Format::Safetensors) => return super::safetensors::load_safetensors(path, options, selection),
                Some(Format::SafetensorsIndex) => {
                    // Shards are downloaded only when the selection reads them.
                    let shard = |name: &str| -> Result<PathBuf, SheafError> {
                        match (&hub_file, &fetched) {
                            (Some(file), Some((_, commit))) => Ok(file.sibling(name, commit)?.fetch()?.0),
                            _ => Ok(Path::new(path).parent().unwrap_or(Path::new("")).join(name)),
                        }
                    };
                    return super::safetensors::load_safetensors_index(path, options, selection, &shard);
                }
                Some(Format::Text) => {
                    return std::fs::read_to_string(path)
                        .map(Value::String)
                        .map_err(|e| runtime_error(format!("io load '{}': {}", path, e)));
                }
                _ => {}
            }
            if array_file::is_glob(path) && !std::path::Path::new(path).exists() {
                return Err(runtime_error(format!(
                    "io load '{}': glob patterns only apply to .npy, .safetensors and raw binary files", path
                )));
            }
            let data = std::fs::read(path)
                .map_err(|e| runtime_error(format!("io load '{}': {}", path, e)))?;
            match format {
                // Before pickle output existed, save wrote .pkl files as JSON
                // (examples/clevr/params.pkl is one), so those fall through to JSON.
                Some(Format::Pickle) | None if data.first() == Some(&0x80) => {
                    return super::pickle::load_pickle_bytes(&data);
                }
                _ => {}
            }
            let json: serde_json::Value = serde_json::from_slice(&data).map_err(|e| match format {
                Some(Format::Json) => runtime_error(format!("io load: parse '{}': {}", path, e)),
                Some(Format::Pickle) => runtime_error(format!("io load '{}': not a pickle file", path)),
                _ => runtime_error(format!(
                    "io load '{}': unsupported format (expected .safetensors, .npy, .json, .txt, pickle, or a raw binary file with a dtype)",
                    path
                )),
            })?;
            json_to_value(&json)
        }
        _ => Err(runtime_error(format!("io: unknown verb '{}'", verb))),
    }
}

/// File format of a load or save.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Safetensors,
    /// HuggingFace shard index, `model.safetensors.index.json`
    SafetensorsIndex,
    Npy,
    Raw,
    Pickle,
    Json,
    Text,
}

impl Format {
    fn from_keyword(name: &str) -> Option<Self> {
        match name {
            "safetensors" => Some(Self::Safetensors),
            "npy" => Some(Self::Npy),
            "pickle" | "pkl" => Some(Self::Pickle),
            "json" => Some(Self::Json),
            "txt" | "text" => Some(Self::Text),
            _ => None,
        }
    }

    fn from_extension(path: &str) -> Option<Self> {
        if path.ends_with(".safetensors.index.json") {
            return Some(Self::SafetensorsIndex);
        }
        let extension = std::path::Path::new(path).extension()?.to_str()?;
        match extension {
            "safetensors" => Some(Self::Safetensors),
            "npy" => Some(Self::Npy),
            "bin" => Some(Self::Raw),
            "pkl" | "pickle" => Some(Self::Pickle),
            "json" => Some(Self::Json),
            "txt" => Some(Self::Text),
            _ => None,
        }
    }
}

/// Last argument of load and save: a format hint such as `:safetensors`,
/// or the dtype of a .npy or raw binary file such as `:u8`.
enum Hint {
    None,
    Format(Format),
    Dtype(StorageType),
}

fn hint_argument(arg: Option<&Value>, context: &str) -> Result<Hint, SheafError> {
    match arg {
        None => Ok(Hint::None),
        Some(Value::Keyword(name)) => {
            if let Some(format) = Format::from_keyword(name) {
                return Ok(Hint::Format(format));
            }
            StorageType::from_keyword(name)
                .map(Hint::Dtype)
                .ok_or_else(|| runtime_error(format!("{}: unknown format or dtype :{}", context, name)))
        }
        Some(other) => Err(runtime_error(format!(
            "{}: the format argument must be a keyword such as :safetensors or :f32, got {}",
            context, other.short_desc()
        ))),
    }
}

/// Arguments of load after the path: an optional format hint or storage
/// dtype, then options, as in `(io "load" path :dtype :f16 :select tree)`.
fn load_arguments(args: &[Value]) -> Result<(Hint, LoadOptions, Option<Selection>), SheafError> {
    let mut hint = Hint::None;
    let mut options = LoadOptions::default();
    let mut selection = None;
    let mut index = 0;
    while index < args.len() {
        match &args[index] {
            Value::Keyword(name) if name == "dtype" => {
                let dtype = match args.get(index + 1) {
                    Some(Value::Keyword(dtype)) => Dtype::from_keyword(dtype).filter(|dtype| dtype.is_float()),
                    _ => None,
                };
                let dtype = dtype.ok_or_else(|| runtime_error(
                    "io load: the :dtype argument takes :f16, :bf16 or :f32",
                ))?;
                if options.dtype.replace(dtype).is_some() {
                    return Err(runtime_error("io load: the :dtype argument is given twice"));
                }
                index += 2;
            }
            Value::Keyword(name) if name == "select" => {
                let tree = args.get(index + 1).ok_or_else(|| runtime_error(
                    "io load: the :select argument takes a tree of tensor names",
                ))?;
                if selection.replace(Selection::parse(tree)?).is_some() {
                    return Err(runtime_error("io load: the :select argument is given twice"));
                }
                index += 2;
            }
            arg if index == 0 => {
                hint = hint_argument(Some(arg), "io load")?;
                index += 1;
            }
            arg => {
                return Err(runtime_error(format!(
                    "io load: unexpected argument {}, options go after the format, as in :dtype :f16",
                    arg.short_desc()
                )));
            }
        }
    }
    Ok((hint, options, selection))
}

/// Resolves the format of a file from the hint, or else from its extension.
/// A dtype applies to .npy files and raw binary files, the default when a
/// dtype is given.
fn resolve_format(
    path: &str,
    hint: Hint,
    context: &str,
) -> Result<(Option<Format>, Option<StorageType>), SheafError> {
    match hint {
        Hint::None => Ok((Format::from_extension(path), None)),
        Hint::Format(format) => Ok((Some(format), None)),
        Hint::Dtype(storage) => match Format::from_extension(path) {
            Some(Format::Npy) => Ok((Some(Format::Npy), Some(storage))),
            None | Some(Format::Raw) => Ok((Some(Format::Raw), Some(storage))),
            Some(Format::Safetensors | Format::SafetensorsIndex) => Err(runtime_error(format!(
                "{} '{}': safetensors files store their dtypes, convert them with :dtype :f16, :bf16 or :f32",
                context, path
            ))),
            Some(_) => Err(runtime_error(format!(
                "{} '{}': a dtype only applies to .npy and raw binary files", context, path
            ))),
        },
    }
}

fn builtin_slice_range(args: &[Value], _kw: &BTreeMap<String, Value>) -> R {
    let [start, end] = args else {
        return Err(arity_error("__slice__", 2, args.len()));
    };
    Ok(Value::Slice {
        start: scalar_integer(start, "slice start")?,
        end: scalar_integer(end, "slice end")?,
    })
}

fn value_to_json(val: &Value) -> Result<serde_json::Value, crate::core::error::SheafError> {
    match val {
        Value::Int(n) => Ok(serde_json::Value::Number((*n).into())),
        Value::Float(f) => Ok(serde_json::json!(*f)),
        Value::Bool(b) => Ok(serde_json::Value::Bool(*b)),
        Value::Nil => Ok(serde_json::Value::Null),
        Value::String(s) => Ok(serde_json::Value::String(s.clone())),
        Value::Keyword(k) => Ok(serde_json::json!({"__keyword": k})),
        Value::List(items) => {
            let arr: Result<Vec<_>, _> = items.iter().map(value_to_json).collect();
            Ok(serde_json::Value::Array(arr?))
        }
        Value::Tuple(items) => {
            let arr: Result<Vec<_>, _> = items.iter().map(value_to_json).collect();
            Ok(serde_json::json!({"__tuple": arr?}))
        }
        Value::Dict(map) => {
            let mut obj = serde_json::Map::new();
            for (k, v) in map {
                obj.insert(k.clone(), value_to_json(v)?);
            }
            Ok(serde_json::Value::Object(obj))
        }
        Value::Tensor { data, dtype } => {
            let shape: Vec<usize> = data.shape().to_vec();
            let flat: Vec<f32> = data.iter().copied().collect();
            let dtype_str = dtype.name();
            Ok(serde_json::json!({
                "__tensor": true,
                "shape": shape,
                "dtype": dtype_str,
                "data": flat,
            }))
        }
        Value::DeviceBuffer(db) => {
            let data = db.to_host().map_err(|e| runtime_error(format!("io save: {}", e)))?;
            value_to_json(&Value::Tensor { data: std::sync::Arc::new(data), dtype: db.dtype })
        }
        Value::Function { .. } | Value::BuiltinFn { .. } => {
            Err(runtime_error("io save: cannot serialize functions"))
        }
        Value::Slice { .. } | Value::ArrayFile(_) | Value::Tokenizer(_) => {
            Err(runtime_error(format!("io save: cannot serialize {}", val.type_name())))
        }
    }
}

fn json_to_value(json: &serde_json::Value) -> Result<Value, crate::core::error::SheafError> {
    match json {
        serde_json::Value::Null => Ok(Value::Nil),
        serde_json::Value::Bool(b) => Ok(Value::Bool(*b)),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(Value::Int(i))
            } else if let Some(f) = n.as_f64() {
                Ok(Value::Float(f as f32))
            } else {
                Err(runtime_error("io load: invalid number"))
            }
        }
        serde_json::Value::String(s) => Ok(Value::String(s.clone())),
        serde_json::Value::Array(arr) => {
            let items: Result<Vec<_>, _> = arr.iter().map(json_to_value).collect();
            Ok(Value::List(items?))
        }
        serde_json::Value::Object(obj) => {
            if obj.contains_key("__tensor") {
                let shape: Vec<usize> = obj.get("shape")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
                    .unwrap_or_default();
                let flat: Vec<f32> = obj.get("data")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_f64().map(|v| v as f32)).collect())
                    .unwrap_or_default();
                let dtype = match obj.get("dtype").and_then(|v| v.as_str()) {
                    Some("i32") => Dtype::I32,
                    Some("bool") => Dtype::Bool,
                    _ => Dtype::F32,
                };
                let arr = ArrayD::from_shape_vec(IxDyn(&shape), flat)
                    .map_err(|e| runtime_error(format!("io load: tensor reshape: {}", e)))?;
                Ok(Value::Tensor { data: Arc::new(arr), dtype })
            } else if let Some(items) = obj.get("__tuple") {
                let arr = items.as_array()
                    .ok_or_else(|| runtime_error("io load: __tuple must be array"))?;
                let vals: Result<Vec<_>, _> = arr.iter().map(json_to_value).collect();
                Ok(Value::Tuple(vals?))
            } else if let Some(kw) = obj.get("__keyword") {
                let s = kw.as_str()
                    .ok_or_else(|| runtime_error("io load: __keyword must be string"))?;
                Ok(Value::Keyword(s.to_string()))
            } else {
                let mut map = BTreeMap::new();
                for (k, v) in obj {
                    map.insert(k.clone(), json_to_value(v)?);
                }
                Ok(Value::Dict(map))
            }
        }
    }
}

fn builtin_gensym(args: &[Value], _kw: &BTreeMap<String, Value>) -> R {
    let prefix = if args.is_empty() {
        "g".to_string()
    } else {
        match &args[0] {
            Value::String(s) => s.clone(),
            _ => format!("{}", args[0]),
        }
    };
    use std::time::{SystemTime, UNIX_EPOCH};
    let t = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let hash = format!("{:08x}", (t.as_nanos() & 0xFFFFFFFF) as u32);
    Ok(Value::String(format!("{}{}", prefix, hash)))
}

fn builtin_time_ns(args: &[Value], _kw: &BTreeMap<String, Value>) -> R {
    if !args.is_empty() {
        return Err(arity_error("time", 0, args.len()));
    }
    use std::time::Instant;
    // Return monotonic time in seconds (f32 has ~0.01ms precision for durations < 1h)
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let origin = START.get_or_init(Instant::now);
    let elapsed = origin.elapsed().as_secs_f32();
    Ok(Value::Float(elapsed))
}

fn builtin_symbol_q(args: &[Value], _kw: &BTreeMap<String, Value>) -> R {
    if args.is_empty() { return Err(runtime_error("symbol? requires 1 argument")); }
    match &args[0] {
        Value::String(_) => Ok(Value::Bool(true)),
        _ => Ok(Value::Bool(false)),
    }
}

