// Copyright (c) 2025 Damien Boureille
// Licensed under the MIT License.

//! Sheaf interpreter, evaluates CompiledExpr directly to runtime Values.

pub mod array_file;
pub mod builtins;
pub mod env;
pub mod eval;
#[cfg(iree_runtime)]
mod iree_dispatch;
mod specialize;
pub(crate) mod hof;
pub mod profiler;
pub mod mem_profile;
mod vag;
pub mod tracer;
pub mod value;
#[cfg(test)]
mod capture_tests;
#[cfg(all(test, iree_runtime))]
mod scan_tests;

use crate::core::ast::SheafValue;
use crate::core::expr::{BindingPattern, CompiledExpr, CompilerContext};
use crate::core::error::SheafError;
use crate::interpreter::env::{runtime_error, Env};
use crate::interpreter::value::{Dtype, Value};
use ndarray::{ArrayD, IxDyn};
use std::borrow::Cow;
use std::collections::BTreeMap;

fn is_stdlib_location(loc: &crate::core::ast::SourceLocation) -> bool {
    let f = loc.filename.as_ref();
    f.ends_with("nn.shf") || f.ends_with("optim.shf") || f.ends_with("macros.shf") || f.ends_with("misc.shf")
        || f.ends_with("attention.shf")
}

pub fn eval(expr: &CompiledExpr, env: &mut Env) -> Result<Value, SheafError> {
    match expr {
        CompiledExpr::Integer(n) => Ok(Value::Int(*n)),
        CompiledExpr::Float(x) => Ok(Value::Float(*x as f32)),
        CompiledExpr::Boolean(b) => Ok(Value::Bool(*b)),
        CompiledExpr::Nil => Ok(Value::Nil),
        CompiledExpr::String(s) => Ok(Value::String(s.clone())),
        CompiledExpr::Keyword(k) => Ok(Value::Keyword(k.clone())),

        CompiledExpr::Symbol(name) => {
            if name == "..." { return Ok(Value::Keyword("...".to_string())); }
            env.get(name)
        }

        CompiledExpr::Vector(elements) => eval_vector(elements, env),

        CompiledExpr::Dict(pairs) => eval_dict(pairs, env),

        CompiledExpr::Quoted(sv) => sheaf_value_to_value(sv),

        CompiledExpr::FunctionRef(name) | CompiledExpr::GlobalRef(name) => env.module_value(name),

        CompiledExpr::FunctionCall { name, args, loc } => {
            eval_call(name, args, env).map_err(|e| match e {
                SheafError::Runtime { message, location: None } => SheafError::Runtime {
                    message,
                    location: loc.clone(),
                },
                SheafError::Runtime { message, location: Some(ref err_loc) }
                    if is_stdlib_location(err_loc)
                        && loc.is_some()
                        && !is_stdlib_location(loc.as_ref().unwrap())
                        && !message.contains("called from") =>
                {
                    // Error in stdlib, called from user code: show function name + call site
                    let call_loc = loc.as_ref().unwrap();
                    SheafError::Runtime {
                        message: format!(
                            "{} -> {}\n  = called from {}:{}",
                            name, message, call_loc.filename, call_loc.line
                        ),
                        location: Some(err_loc.clone()),
                    }
                }
                other => other,
            })
        }

        CompiledExpr::Def { name, value } => {
            let mut val = eval(value, env)?;
            if let Value::Function { name: function_name, .. } = &mut val
                && function_name.is_none() {
                *function_name = Some(name.clone());
            }
            env.set_global(name, val.clone());
            Ok(val)
        }

        CompiledExpr::Let { bindings, body } => {
            env.push_scope();
            let result = (|| {
                for (pattern, expr) in bindings {
                    let val = eval(expr, env)?;
                    bind_pattern(pattern, val, env)?;
                }
                eval(body, env)
            })();
            env.pop_scope();
            result
        }

        CompiledExpr::If { condition, then_branch, else_branch } => {
            let cond = eval(condition, env)?;
            if cond.is_truthy() {
                eval(then_branch, env)
            } else if let Some(else_br) = else_branch {
                eval(else_br, env)
            } else {
                Ok(Value::Nil)
            }
        }

        CompiledExpr::Do(exprs) => {
            let mut result = Value::Nil;
            for expr in exprs {
                result = eval(expr, env)?;
            }
            Ok(result)
        }

        CompiledExpr::Lambda { params, captures, body } => {
            let closure = captures.iter().map(|name| {
                env.get(name).map(|value| (name.clone(), value))
            }).collect::<Result<Vec<_>, _>>()?;
            Ok(Value::Function {
                kind: value::FunctionKind::User,
                name: None, params: params.clone(), body: body.clone(), closure,
            })
        }

        CompiledExpr::LambdaCall { callee, args } => {
            let func = eval(callee, env)?;
            let mut arg_vals = Vec::new();
            let operation = match &func {
                Value::BuiltinFn { name, .. } => crate::core::signature::OpId::resolve(name),
                _ => None,
            };
            for (index, arg) in args.iter().enumerate() {
                arg_vals.push(eval_argument(operation, index, arg, env)?);
            }
            call_function(&func, &arg_vals, env)
        }

        CompiledExpr::GetTupleElement { param, indices } => {
            let val = env.get(param)?;
            get_nested(&val, indices)
        }

        CompiledExpr::ValueAndGrad { fn_name, .. } => {
            Err(runtime_error(format!(
                "value-and-grad '{}': interpreter support not yet implemented", fn_name
            )))
        }


        CompiledExpr::Repeat { index_var, count, acc_var, acc_init, body } => {
            let n = match eval(count, env)? {
                Value::Int(n) => n,
                Value::Float(f) => f as i64,
                other => return Err(runtime_error(format!(
                    "repeat: count must be an integer, got {}", other.type_name()
                ))),
            };
            let mut acc = eval(acc_init, env)?;
            env.push_scope();
            for i in 0..n {
                env.set(index_var, Value::Int(i));
                env.set(acc_var, acc);
                acc = eval(body, env)?;
            }
            env.pop_scope();
            Ok(acc)
        }

        CompiledExpr::While { condition, acc_var, acc_init, body } => {
            let mut acc = eval(acc_init, env)?;
            env.push_scope();
            env.set(acc_var, acc.clone());
            loop {
                let cond = eval(condition, env)?;
                if !cond.is_truthy() {
                    break;
                }
                acc = eval(body, env)?;
                env.set(acc_var, acc.clone());
            }
            env.pop_scope();
            Ok(acc)
        }

        CompiledExpr::Tuple(elements) => {
            let mut evaled = Vec::new();
            for elem in elements {
                evaled.push(eval(elem, env)?);
            }
            Ok(Value::Tuple(evaled))
        }
        CompiledExpr::Guard { check, expr } => {
            let val = eval(expr, env)?;
            if let Err(msg) = apply_guard_check(check, &val) {
                eprintln!("\x1b[91m/!\\ Guard Breached: {:?}\x1b[0m", check);
                eprintln!("{}", msg);
                if let Some(ref tracer) = env.tracer {
                    tracer.dump_ring_buffer();
                }
                std::process::exit(1);
            }
            Ok(val)
        }
    }
}

/// Check a guard condition against a value.
/// Returns Ok(()) if the check passes, Err(message) if it fails.
///
/// Shape checks use metadata only. Element checks copy device data to the
/// host when needed, without replacing the original value.
pub fn apply_guard_check(
    check: &crate::core::expr::GuardCheck,
    val: &Value,
) -> Result<(), String> {
    use crate::core::expr::GuardCheck;
    match check {
        GuardCheck::NoNan => check_guard_finite(val),
        GuardCheck::Range { lo, hi } => check_guard_range(*lo, *hi, val),
        GuardCheck::Shape(expected) => {
            match guard_shape(val) {
                Some(actual) if actual != *expected => Err(format!(
                    "Shape mismatch: expected {:?}, got {:?}",
                    expected, actual
                )),
                _ => Ok(()),
            }
        }
    }
}

/// Shape of a tensor or scalar, without reading its elements. None for the
/// values that shape guards do not check.
fn guard_shape(val: &Value) -> Option<Vec<i64>> {
    match val {
        Value::Int(_) | Value::Float(_) => Some(Vec::new()),
        _ => val.tensor_shape().map(|shape| shape.iter().map(|&d| d as i64).collect()),
    }
}

/// Elements of a tensor as f32, with its dtype.
type GuardElements<'a> = (Cow<'a, ArrayD<f32>>, Dtype);

/// Reads the elements a guard checks. A device tensor is copied to the host,
/// unless it is empty and there is nothing to read.
fn guard_elements(val: &Value) -> Result<Option<GuardElements<'_>>, String> {
    match val {
        Value::Tensor { data, dtype } => Ok(Some((Cow::Borrowed(&**data), *dtype))),
        Value::DeviceBuffer(db) if db.shape.contains(&0) => {
            Ok(Some((Cow::Owned(ArrayD::zeros(IxDyn(&db.shape))), db.dtype)))
        }
        Value::DeviceBuffer(db) => match db.to_host() {
            Ok(data) => Ok(Some((Cow::Owned(data), db.dtype))),
            Err(e) => Err(format!("Cannot read the tensor from the device: {}", e)),
        },
        _ => Ok(None),
    }
}

fn check_guard_finite(val: &Value) -> Result<(), String> {
    match val {
        Value::Float(f) if !f.is_finite() => Err(format!("Value is {}", f)),
        // Integer tensors cannot hold NaN or Inf, no need to read them.
        Value::DeviceBuffer(db) if db.dtype.is_integer() => Ok(()),
        Value::Tensor { .. } | Value::DeviceBuffer(_) => {
            if let Some((data, dtype)) = guard_elements(val)?
                && data.iter().any(|x| !x.is_finite())
            {
                return Err(format!(
                    "Tensor contains NaN or Inf values: {}",
                    format_tensor_brief(&data, dtype)
                ));
            }
            Ok(())
        }
        Value::Dict(map) => {
            for (k, v) in map {
                if let Err(e) = check_guard_finite(v) {
                    return Err(format!(":{} -> {}", k, e));
                }
            }
            Ok(())
        }
        Value::List(items) | Value::Tuple(items) => {
            for (i, v) in items.iter().enumerate() {
                if let Err(e) = check_guard_finite(v) {
                    return Err(format!("[{}] -> {}", i, e));
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// A NaN is outside every range, so it fails the check whatever the bounds.
fn check_guard_range(lo: f64, hi: f64, val: &Value) -> Result<(), String> {
    let (v_min, v_max, has_nan) = match val {
        Value::Int(n) => (*n as f64, *n as f64, false),
        Value::Float(f) => (*f as f64, *f as f64, f.is_nan()),
        _ => match guard_elements(val)? {
            Some((data, _)) => {
                let v_min = data.iter().cloned().fold(f32::INFINITY, f32::min);
                let v_max = data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                (v_min as f64, v_max as f64, data.iter().any(|x| x.is_nan()))
            }
            None => return Ok(()),
        },
    };
    if has_nan {
        return Err(format!("Value contains NaN, outside allowed [{}, {}]", lo, hi));
    }
    if v_min < lo || v_max > hi {
        return Err(format!(
            "Value range [{:.2e}, {:.2e}] outside allowed [{}, {}]",
            v_min, v_max, lo, hi
        ));
    }
    Ok(())
}

fn format_tensor_brief(data: &ArrayD<f32>, dtype: Dtype) -> String {
    let shape_str: String = data.shape().iter().map(|d| d.to_string()).collect::<Vec<_>>().join("x");
    let v_min = data.iter().cloned().fold(f32::INFINITY, f32::min);
    let v_max = data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    format!("{}[{}] [min:{:.2e} max:{:.2e}]", dtype.name(), shape_str, v_min, v_max)
}

/// Bind names in a pattern to values in the current scope.
fn bind_pattern(pattern: &BindingPattern, val: Value, env: &mut Env) -> Result<(), SheafError> {
    match pattern {
        BindingPattern::Simple(name) => {
            env.set(name, val);
        }
        BindingPattern::Destructure(names) => {
            let items = match val {
                Value::List(items) | Value::Tuple(items) => items,
                Value::Tensor { ref data, .. } => {
                    if data.ndim() == 1 {
                        data.iter().map(|&x| Value::Float(x)).collect()
                    } else {
                        return Err(runtime_error(format!(
                            "let destructuring: expected a list or tuple, got tensor with shape {:?}", data.shape()
                        )));
                    }
                }
                other => return Err(runtime_error(format!(
                    "let destructuring: expected a list or tuple, got {}", other.type_name()
                ))),
            };
            let mut items_iter = items.into_iter();
            for name in names {
                match items_iter.next() {
                    Some(v) => bind_pattern(name, v, env)?,
                    None => return Err(runtime_error("let destructuring: arity mismatch".to_string())),
                }
            }
        }
    }
    Ok(())
}

fn eval_vector(elements: &[CompiledExpr], env: &mut Env) -> Result<Value, SheafError> {
    let vals: Result<Vec<Value>, _> = elements.iter().map(|e| eval(e, env)).collect();
    let vals = vals?;

    if vals.is_empty() {
        return Ok(Value::List(vec![]));
    }

    let all_scalar = vals.iter().all(|v| matches!(v, Value::Int(_) | Value::Float(_)));
    if all_scalar {
        let data: Vec<f32> = vals.iter().map(|v| v.to_f64().unwrap() as f32).collect();
        let arr = ArrayD::from_shape_vec(IxDyn(&[data.len()]), data).unwrap();
        return Ok(Value::tensor_f32(arr));
    }

    // Stack nested vector literals, but preserve lists of runtime tensors.
    let all_literal_vectors = elements
        .iter()
        .all(|e| matches!(e, CompiledExpr::Vector(_)));
    let all_tensors = vals.iter().all(|v| matches!(v, Value::Tensor { .. }));
    if all_tensors && all_literal_vectors {
        let shapes: Vec<_> = vals.iter().map(|v| match v {
            Value::Tensor { data, .. } => data.shape().to_vec(),
            _ => unreachable!(),
        }).collect();
        if shapes.windows(2).all(|w| w[0] == w[1]) {
            let inner_shape = &shapes[0];
            let mut full_shape = vec![vals.len()];
            full_shape.extend(inner_shape);
            let mut flat_data = Vec::new();
            for v in &vals {
                if let Value::Tensor { data, .. } = v {
                    flat_data.extend(data.iter());
                }
            }
            let arr = ArrayD::from_shape_vec(IxDyn(&full_shape), flat_data).unwrap();
            return Ok(Value::tensor_f32(arr));
        }
    }

    Ok(Value::List(vals))
}

fn eval_dict(pairs: &[(CompiledExpr, CompiledExpr)], env: &mut Env) -> Result<Value, SheafError> {
    let mut map = BTreeMap::new();
    for (k, v) in pairs {
        let key = match eval(k, env)? {
            Value::Keyword(s) => s,
            Value::String(s) => s,
            other => return Err(runtime_error(format!("Dict key must be a keyword or a string, got {}", other.type_name()))),
        };
        let val = eval(v, env)?;
        map.insert(key, val);
    }
    Ok(Value::Dict(map))
}

fn sheaf_value_to_value(sv: &SheafValue) -> Result<Value, SheafError> {
    match sv {
        SheafValue::Integer(n, _) => Ok(Value::Int(*n)),
        SheafValue::Float(x, _) => Ok(Value::Float(*x as f32)),
        SheafValue::Boolean(b, _) => Ok(Value::Bool(*b)),
        SheafValue::Nil(_) => Ok(Value::Nil),
        SheafValue::String(s, _) => Ok(Value::String(s.clone())),
        SheafValue::Symbol(s, _) => Ok(Value::String(s.clone())),
        SheafValue::Keyword(k, _) => Ok(Value::Keyword(k.clone())),
        SheafValue::List(elems, _) | SheafValue::Vector(elems, _) => {
            let items: Result<Vec<Value>, _> = elems.iter().map(sheaf_value_to_value).collect();
            Ok(Value::List(items?))
        }
        SheafValue::Dict(pairs, _) => {
            let mut map = BTreeMap::new();
            for (k, v) in pairs {
                let key = match sheaf_value_to_value(k)? {
                    Value::Keyword(s) => s,
                    Value::String(s) => s,
                    other => return Err(runtime_error(format!("Dict key must be a keyword or a string, got {:?}", other))),
                };
                map.insert(key, sheaf_value_to_value(v)?);
            }
            Ok(Value::Dict(map))
        }
        SheafValue::Quote(inner, _) => sheaf_value_to_value(inner),
        _ => Err(runtime_error(format!("Cannot convert quoted value: {}", sv))),
    }
}

fn eval_call(name: &str, args: &[CompiledExpr], env: &mut Env) -> Result<Value, SheafError> {
    // Special handling for short-circuit operators
    match name {
        "and" => return eval_and(args, env),
        "or" => return eval_or(args, env),
        _ => {}
    }

    // Only functions that declare keyword params consume :kw val pairs.
    // All others treat keywords as positional values (Clojure semantics).
    let has_kwargs = uses_kwargs(name);

    let operation = match env.get_global(name) {
        Some(Value::BuiltinFn { name, .. }) => crate::core::signature::OpId::resolve(&name),
        _ => None,
    };
    let (pos_args, kwargs) = if has_kwargs {
        split_kwargs(args, operation, env)?
    } else {
        let pos: Result<Vec<Value>, _> = args.iter().enumerate()
            .map(|(index, arg)| eval_argument(operation, index, arg, env)).collect();
        (pos?, BTreeMap::new())
    };

    // Higher-order functions need &mut Env to call lambdas
    match name {
        "map" | "filter" | "reduce" | "scan" | "apply" | "find"
        | "tree-map" | "tree-reduce" | "flatten" | "vmap"
        | "__value-and-grad-hof__" => {
            if let Some(ref mut p) = env.profiler { p.enter(name); }
            let result = match name {
                "map" => hof::eval_map(&pos_args, env),
                "filter" => hof::eval_filter(&pos_args, env),
                "reduce" => hof::eval_reduce(&pos_args, env),
                "scan" => hof::eval_scan(&pos_args, env),
                "apply" => hof::eval_apply(&pos_args, env),
                "find" => hof::eval_find(&pos_args, env),
                "tree-map" => hof::eval_tree_map(&pos_args, env),
                "tree-reduce" => hof::eval_tree_reduce(&pos_args, env),
                "flatten" => hof::eval_flatten(&pos_args),
                "vmap" => hof::eval_vmap(&pos_args, env),
                "__value-and-grad-hof__" => vag::eval_value_and_grad_hof(&pos_args, env),
                _ => unreachable!(),
            };
            if let Some(ref mut p) = env.profiler { p.exit(); }
            return result;
        }
        _ => {}
    }

    if let Some(Value::BuiltinFn { func, .. }) = env.get_global(name) {
        if let Some(ref mut p) = env.profiler { p.enter(name); }
        let result = func(&pos_args, &kwargs);
        if let Some(ref mut p) = env.profiler { p.exit(); }
        return result;
    }

    if let Some(mut func_def) = env.registry.get(name).cloned() {
        if func_def.requires_initialization && env.get_global(name).is_none() {
            return Err(runtime_error(format!("Undefined symbol: {}", name)));
        }
        if let Some(value) = env.get_global(name) {
            match value {
                Value::Function { params, body, closure, .. } if closure.is_empty() => {
                    if !func_def.body_compiled.as_ref().is_some_and(|original| std::rc::Rc::ptr_eq(original, &body)) {
                        func_def.signature = None;
                        func_def.known_param_types.clear();
                    }
                    func_def.params = params;
                    func_def.body_compiled = Some(body);
                }
                value => return call_function(&value, &pos_args, env),
            }
        }
        // Arity check before any JIT or interpreter dispatch
        if pos_args.len() != func_def.params.len() {
            let got = pos_args.iter().map(|a| a.short_desc()).collect::<Vec<_>>().join(", ");
            let params = func_def.params.join(", ");
            return Err(runtime_error(format!(
                "{} expects {} arguments ({}), got {}.\n  Called with: ({})",
                name, func_def.params.len(), params, pos_args.len(), got
            )));
        }

        // Check evaluation deadline (used by auto-trace to avoid running forever)
        if let Some(deadline) = env.eval_deadline
            && std::time::Instant::now() > deadline {
                return Err(SheafError::Runtime {
                    message: "auto-trace timeout".to_string(),
                    location: None,
                });
            }

        // Record the first call to each function.
        if let Some(ref mut records) = env.call_records {
            let is_new = !records.contains_key(name);
            records.entry(name.to_string()).or_insert_with(|| {
                crate::interpreter::env::CallRecord {
                    arg_values: pos_args.clone(),
                }
            });
            if is_new {
                env.trace_stale_calls = 0;
                if let Some(ref targets) = env.trace_targets
                    && targets.iter().all(|t| records.contains_key(t.as_str())) {
                        return Err(SheafError::Runtime {
                            message: "trace complete".to_string(),
                            location: None,
                        });
                    }
            } else {
                env.trace_stale_calls += 1;
                // Stop tracing after repeated calls reveal no new functions.
                if env.trace_stale_calls > 20 {
                    return Err(SheafError::Runtime {
                        message: "trace complete".to_string(),
                        location: None,
                    });
                }
            }
        }

        if let Some(ref mut p) = env.profiler { p.enter(name); }

        // VMFB/JIT dispatch: skip when tracing so the interpreter runs
        // and exposes the full call tree
        #[cfg(iree_runtime)]
        if env.tracer.is_none()
            && let Ok((prepared_def, prepared_args)) =
                specialize::prepare_function(&func_def, &pos_args, env)?.ready() {
            let func_def = &prepared_def;
            let pos_args = &prepared_args;
            if let Some(result) = iree_dispatch::try_iree_dispatch(func_def, pos_args, env) {
                if let Some(ref mut p) = env.profiler { p.exit(); }
                return result;
            }

            let mut recompiled = false;
            if let Some(jit) = &mut env.jit_compiler {
                let shared_session = match crate::runtime::iree_session::shared_session() {
                    Ok(session) => session,
                    Err(error) => {
                        if let Some(ref mut p) = env.profiler { p.exit(); }
                        return Err(error);
                    }
                };
                match jit.try_jit_compile(func_def, pos_args, &env.registry, &shared_session) {
                    crate::runtime::jit::JitCompileOutcome::Compiled(_) => {
                        recompiled = true;
                        if let Some(result) = iree_dispatch::try_iree_dispatch(func_def, pos_args, env) {
                            if let Some(ref mut p) = env.profiler { p.exit(); }
                            return result;
                        }
                    }
                    crate::runtime::jit::JitCompileOutcome::Failed(diagnostic) => {
                        if let Err(error) = iree_dispatch::handle_jit_diagnostic(diagnostic, &func_def.name) {
                            if let Some(ref mut p) = env.profiler { p.exit(); }
                            return Err(error);
                        }
                    }
                    _ => {}
                }
            }

            if recompiled {
                if let Some(ref mut p) = env.profiler { p.exit(); }
                let got = pos_args.iter().map(|a| a.short_desc()).collect::<Vec<_>>().join(", ");
                return Err(runtime_error(format!(
                    "{}: runtime error.\n  Called with: ({})\n  This is a bug in Sheaf. Please report it at https://github.com/sheaf-lang/sheaf/issues",
                    func_def.name, got
                )));
            }
        }

        if let Some(ref body) = func_def.body_compiled {
            let tracing = env.tracer.as_ref().is_some_and(|t| t.is_active(name));
            if tracing {
                let mut tracer = env.tracer.take().unwrap();
                tracer.log_call(name, &pos_args);
                env.tracer = Some(tracer);
            }

            env.push_function_scope();
            for (param, val) in func_def.params.iter().zip(pos_args.iter()) {
                env.set(param, val.clone());
            }
            let result = eval(body, env);
            env.pop_scope();

            if tracing {
                let mut tracer = env.tracer.take().unwrap();
                if let Ok(ref val) = result {
                    tracer.log_return(name, val);
                }
                env.tracer = Some(tracer);
            }

            if let Some(ref mut p) = env.profiler { p.exit(); }
            return result;
        }

        // AST-only function (macro helper): no compiled body available
        if func_def.body_compiled.is_none() {
            if let Some(ref mut p) = env.profiler { p.exit(); }
            return Err(runtime_error(format!(
                "{}: cannot call at runtime (compile-time only function)", name
            )));
        }

        if let Some(ref mut p) = env.profiler { p.exit(); }
    }

    if let Ok(func_val) = env.module_value(name) {
        return call_function(&func_val, &pos_args, env);
    }

    Err(runtime_error(format!("Undefined symbol: {}", name)))
}

fn eval_and(args: &[CompiledExpr], env: &mut Env) -> Result<Value, SheafError> {
    if args.is_empty() {
        return Ok(Value::Bool(true));
    }
    for arg in &args[..args.len() - 1] {
        let val = eval(arg, env)?;
        if !val.is_truthy() {
            return Ok(val);
        }
    }
    eval(&args[args.len() - 1], env)
}

fn eval_or(args: &[CompiledExpr], env: &mut Env) -> Result<Value, SheafError> {
    if args.is_empty() {
        return Ok(Value::Bool(false));
    }
    for arg in &args[..args.len() - 1] {
        let val = eval(arg, env)?;
        if val.is_truthy() {
            return Ok(val);
        }
    }
    eval(&args[args.len() - 1], env)
}

pub(crate) fn uses_kwargs(name: &str) -> bool {
    matches!(name,
        "softmax" | "log-softmax" | "sum" | "mean" | "product"
        | "min" | "max" | "argmax" | "argmin" | "concat"
        | "leaky-relu" | "celu" | "var" | "normalize"
        | "range" | "tensor-split" | "slice" | "sort"
        | "print" | "choice" | "flip" | "tokenize" | "detokenize"
    )
}

fn eval_argument(
    operation: Option<crate::core::signature::OpId>, index: usize,
    expr: &CompiledExpr, env: &mut Env,
) -> Result<Value, SheafError> {
    if operation.is_some_and(|op| op.is_shape_vector_argument(index))
        && let CompiledExpr::Vector(elements) = expr {
        return elements.iter().map(|element| eval(element, env))
            .collect::<Result<Vec<_>, _>>().map(Value::List);
    }
    eval(expr, env)
}

fn split_kwargs(
    args: &[CompiledExpr], operation: Option<crate::core::signature::OpId>, env: &mut Env,
) -> Result<(Vec<Value>, BTreeMap<String, Value>), SheafError> {
    let mut pos = Vec::new();
    let mut kwargs = BTreeMap::new();
    let mut i = 0;
    while i < args.len() {
        if let CompiledExpr::Keyword(k) = &args[i] {
            if i + 1 < args.len() {
                // Check if next arg is also a keyword (then this is a flag)
                if matches!(&args[i + 1], CompiledExpr::Keyword(_)) {
                    kwargs.insert(k.clone(), Value::Bool(true));
                } else {
                    let val = eval(&args[i + 1], env)?;
                    kwargs.insert(k.clone(), val);
                    i += 1;
                }
            } else {
                // Last arg is a keyword flag
                kwargs.insert(k.clone(), Value::Bool(true));
            }
        } else {
            pos.push(eval_argument(operation, pos.len(), &args[i], env)?);
        }
        i += 1;
    }
    Ok((pos, kwargs))
}

pub(crate) fn call_function(func: &Value, args: &[Value], env: &mut Env) -> Result<Value, SheafError> {
    match func {
        Value::Function { kind, closure, .. } => {
            if *kind == value::FunctionKind::Vmap {
                let (_, vmap_fn) = closure.iter().find(|(k, _)| k == "__vmap_fn__")
                    .ok_or_else(|| runtime_error("vmap: missing function"))?;
                let axes = closure.iter().find(|(k, _)| k == "__vmap_axes__").map(|(_, v)| v.clone());
                return hof::eval_vmap_call(vmap_fn, axes.as_ref(), args, env);
            }
            if *kind == value::FunctionKind::ValueAndGrad {
                let (_, vag_fn) = closure.iter().find(|(k, _)| k == "__vag_fn__")
                    .ok_or_else(|| runtime_error("value-and-grad: missing function"))?;
                if args.len() != 1 {
                    return Err(runtime_error("value-and-grad: expected exactly 1 argument (params)"));
                }
                return vag::eval_value_and_grad_call(vag_fn, &args[0], env);
            }
            let Value::Function { name, params, body, closure, .. } = func else { unreachable!() };
            if params.len() != args.len() {
                return Err(runtime_error(format!("{} expects {} arguments, got {}",
                    name.as_deref().unwrap_or("fn"), params.len(), args.len())));
            }
            if let Some(ref mut p) = env.profiler { p.enter("<lambda>"); }
            env.push_function_scope();
            for (name, val) in closure {
                env.set(name, val.clone());
            }
            for (param, val) in params.iter().zip(args.iter()) {
                env.set(param, val.clone());
            }
            let result = eval(body, env);
            env.pop_scope();
            if let Some(ref mut p) = env.profiler { p.exit(); }
            result
        }
        Value::BuiltinFn { name, func } => {
            if let Some(ref mut p) = env.profiler { p.enter(name); }
            let result = func(args, &BTreeMap::new());
            if let Some(ref mut p) = env.profiler { p.exit(); }
            result
        }
        Value::ArrayFile(array) => array.index(args),
        _ => Err(runtime_error(format!("Expected a function, got {}", func.short_desc()))),
    }
}

fn get_nested(val: &Value, indices: &[usize]) -> Result<Value, SheafError> {
    let mut current = val.clone();
    for &idx in indices {
        current = match current {
            Value::List(items) | Value::Tuple(items) => {
                items.get(idx).cloned().ok_or_else(|| {
                    runtime_error(format!("Tuple index {} out of bounds (len {})", idx, items.len()))
                })?
            }
            Value::Dict(map) => {

                map.values().nth(idx).cloned().ok_or_else(|| {
                    runtime_error(format!("Tuple index {} out of bounds (len {})", idx, map.len()))
                })?
            }
            _ => return Err(runtime_error(format!("Cannot index into {}", current.type_name()))),
        };
    }
    Ok(current)
}

/// High-level entry point: parse + compile + eval a Sheaf expression string.
pub fn eval_str(source: &str) -> Result<Value, SheafError> {
    let exprs = crate::core::parse(source, "<eval>")?;
    let mut compiler = CompilerContext::new();
    let mut last = Value::Nil;

    for expr in &exprs {
        let compiled = compiler.compile(expr)?;
        let mut env = Env::with_registry(compiler.registry.clone());
        builtins::register_builtins(&mut env);
        last = eval(&compiled, &mut env)?;
    }

    Ok(last)
}

/// Evaluate multiple expressions, maintaining state across them.
pub fn eval_exprs(source: &str) -> Result<Value, SheafError> {
    let exprs = crate::core::parse(source, "<eval>")?;
    let mut compiler = CompilerContext::new();
    let mut last = Value::Nil;

    // First pass: compile all (registers defn, etc.)
    let mut compiled_exprs = Vec::new();
    for expr in &exprs {
        compiled_exprs.push(compiler.compile(expr)?);
    }

    // Second pass: evaluate all non-Nil expressions
    let mut env = Env::with_registry(compiler.registry.clone());
    builtins::register_builtins(&mut env);

    for compiled in &compiled_exprs {
        if !matches!(compiled, CompiledExpr::Nil) {
            last = eval(compiled, &mut env)?;
        }
    }

    Ok(last)
}
