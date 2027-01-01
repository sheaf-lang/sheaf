// Copyright (c) 2026 Damien Boureille
// Licensed under the MIT License.

//! Tokenizers and command-line arguments.

use super::*;
use crate::runtime::tokenizer::{EncodeOptions, Tokenizer};

/// Token ids are returned as an i32 tensor whose storage is f32, which holds
/// every integer up to 2^24 exactly.
const LARGEST_EXACT_ID: usize = 1 << 24;

pub(super) fn register(env: &mut Env) {
    register_native_builtin(env, OpId::Args, builtin_args);
    register_native_builtin(env, OpId::LoadTokenizer, builtin_load_tokenizer);
    register_native_builtin(env, OpId::Tokenize, builtin_tokenize);
    register_native_builtin(env, OpId::Detokenize, builtin_detokenize);
    register_native_builtin(env, OpId::TokenId, builtin_token_id);
}

fn builtin_args(args: &[Value], kw: &BTreeMap<String, Value>) -> R {
    expect_options("args", kw, &[])?;
    if !args.is_empty() {
        return Err(arity_error("args", 0, args.len()));
    }
    let values = crate::core::config::script_args().iter().cloned().map(Value::String).collect();
    Ok(Value::List(values))
}

fn builtin_load_tokenizer(args: &[Value], kw: &BTreeMap<String, Value>) -> R {
    expect_options("load-tokenizer", kw, &[])?;
    let [path] = args else {
        return Err(arity_error("load-tokenizer", 1, args.len()));
    };
    let Value::String(path) = path else {
        return Err(runtime_error(format!("load-tokenizer: expected a path string, got {}", path.type_name())));
    };
    let path = crate::io::local_path(path)?;
    let tokenizer = Tokenizer::from_file(&path)?;
    Ok(Value::Tokenizer(std::rc::Rc::new(tokenizer)))
}

fn builtin_tokenize(args: &[Value], kw: &BTreeMap<String, Value>) -> R {
    expect_options("tokenize", kw, &["add-special-tokens", "split-special-tokens"])?;
    let [tokenizer, text] = args else {
        return Err(arity_error("tokenize", 2, args.len()));
    };
    let tokenizer = expect_tokenizer("tokenize", tokenizer)?;
    let Value::String(text) = text else {
        return Err(runtime_error(format!("tokenize: expected a string, got {}", text.type_name())));
    };
    if tokenizer.vocab_size() > LARGEST_EXACT_ID + 1 {
        return Err(runtime_error(format!(
            "tokenize: a vocabulary of {} tokens has ids that a tensor cannot hold exactly",
            tokenizer.vocab_size()
        )));
    }
    let defaults = EncodeOptions::default();
    let options = EncodeOptions {
        add_special_tokens: flag("tokenize", kw, "add-special-tokens", defaults.add_special_tokens)?,
        split_special_tokens: flag("tokenize", kw, "split-special-tokens", defaults.split_special_tokens)?,
    };
    let ids = tokenizer.encode(text, options).map_err(|message| runtime_error(format!("tokenize: {message}")))?;
    let data = ArrayD::from_shape_vec(IxDyn(&[ids.len()]), ids.into_iter().map(|id| id as f32).collect())
        .expect("a vector matches its own length");
    Ok(Value::Tensor { data: Arc::new(data), dtype: Dtype::I32 })
}

fn builtin_detokenize(args: &[Value], kw: &BTreeMap<String, Value>) -> R {
    expect_options("detokenize", kw, &["skip-special-tokens"])?;
    let [tokenizer, ids] = args else {
        return Err(arity_error("detokenize", 2, args.len()));
    };
    let tokenizer = expect_tokenizer("detokenize", tokenizer)?;
    let ids = token_ids(ids)?;
    let skip = flag("detokenize", kw, "skip-special-tokens", false)?;
    let text = tokenizer.decode(&ids, skip).map_err(|message| runtime_error(format!("detokenize: {message}")))?;
    Ok(Value::String(text))
}

fn builtin_token_id(args: &[Value], kw: &BTreeMap<String, Value>) -> R {
    expect_options("token-id", kw, &[])?;
    let [tokenizer, token] = args else {
        return Err(arity_error("token-id", 2, args.len()));
    };
    let tokenizer = expect_tokenizer("token-id", tokenizer)?;
    let Value::String(token) = token else {
        return Err(runtime_error(format!("token-id: expected a string, got {}", token.type_name())));
    };
    tokenizer.token_id(token).map(|id| Value::Int(id as i64)).ok_or_else(|| {
        runtime_error(format!("token-id: {token:?} is not in the vocabulary of {}", tokenizer.source().display()))
    })
}

fn expect_tokenizer<'a>(name: &str, value: &'a Value) -> Result<&'a Tokenizer, SheafError> {
    match value {
        Value::Tokenizer(tokenizer) => Ok(tokenizer),
        other => Err(runtime_error(format!(
            "{name}: expected a tokenizer from load-tokenizer, got {}",
            other.type_name()
        ))),
    }
}

/// Accepts an integer, a list of integers, or a tensor of whole numbers with
/// at most one axis.
fn token_ids(value: &Value) -> Result<Vec<i32>, SheafError> {
    let value = value.ensure_host_cow()?;
    let invalid = || runtime_error("detokenize: expected token ids as an integer, a list or a 1-D tensor");
    let id = |value: &Value| -> Result<i32, SheafError> {
        let id = scalar_integer(value, "detokenize")?;
        i32::try_from(id).map_err(|_| runtime_error(format!("detokenize: token id {id} is outside the vocabulary")))
    };
    match &*value {
        Value::Int(_) => Ok(vec![id(&value)?]),
        Value::List(items) => items.iter().map(id).collect(),
        Value::Tensor { data, dtype } if data.ndim() <= 1 && *dtype != Dtype::Bool => data
            .iter()
            .map(|&x| id(&Value::Float(x)))
            .collect(),
        _ => Err(invalid()),
    }
}

fn flag(name: &str, kw: &BTreeMap<String, Value>, key: &str, default: bool) -> Result<bool, SheafError> {
    match kw.get(key) {
        None => Ok(default),
        Some(Value::Bool(value)) => Ok(*value),
        Some(other) => Err(runtime_error(format!(":{key} of {name} must be true or false, got {}", other.type_name()))),
    }
}

fn expect_options(name: &str, kw: &BTreeMap<String, Value>, known: &[&str]) -> Result<(), SheafError> {
    match kw.keys().find(|key| !known.contains(&key.as_str())) {
        None => Ok(()),
        Some(key) if known.is_empty() => Err(runtime_error(format!("{name}: unknown option :{key}"))),
        Some(key) => Err(runtime_error(format!(
            "{name}: unknown option :{key} (expected {})",
            known.iter().map(|k| format!(":{k}")).collect::<Vec<_>>().join(", ")
        ))),
    }
}
