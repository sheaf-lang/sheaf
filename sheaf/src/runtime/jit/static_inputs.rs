// Copyright (c) 2026 Damien Boureille
// Licensed under the MIT License.

//! Integer, boolean and nil arguments that are known at compile time. They are
//! used both to specialize the function and to look up the cache.
//!
//! A nil argument never becomes a module parameter. Its references are replaced
//! by `CompiledExpr::Nil` and the conditions that test it are folded before
//! codegen. A `get` on a dictionary argument is also resolved here when the
//! result only depends on which keys are present.

use crate::core::bindings::{Replacements, pattern_names, replace_bindings};
use crate::core::expr::{BindingPattern, CompiledExpr};
use crate::interpreter::value::Value;
use crate::core::trace::value_to_param_layout;
use crate::lowering::config::{layout_to_index_map, lower_get_calls};

use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) enum StaticScalar {
    Integer(i64),
    Boolean(bool),
    Nil,
}

impl StaticScalar {
    pub(crate) fn from_value(value: &Value) -> Option<Self> {
        match value {
            Value::Int(value) => Some(Self::Integer(*value)),
            Value::Bool(value) => Some(Self::Boolean(*value)),
            Value::Nil => Some(Self::Nil),
            _ => None,
        }
    }

    pub(crate) fn expression(&self) -> CompiledExpr {
        match self {
            Self::Integer(value) => CompiledExpr::Integer(*value),
            Self::Boolean(value) => CompiledExpr::Boolean(*value),
            Self::Nil => CompiledExpr::Nil,
        }
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) struct StaticInput {
    pub argument: usize,
    pub indices: Vec<usize>,
    pub value: StaticScalar,
}

pub(crate) fn collect(args: &[Value]) -> Vec<StaticInput> {
    fn visit(value: &Value, argument: usize, indices: &mut Vec<usize>, output: &mut Vec<StaticInput>) {
        if let Some(value) = StaticScalar::from_value(value) {
            output.push(StaticInput { argument, indices: indices.clone(), value });
            return;
        }
        match value {
            Value::Dict(values) => {
                for (index, value) in values.values().enumerate() {
                    indices.push(index);
                    visit(value, argument, indices, output);
                    indices.pop();
                }
            }
            // Numeric lists use the tensor ABI, not scalar option slots.
            Value::List(_) if value.numeric_list_elements().is_some() => {}
            Value::List(values) | Value::Tuple(values) => {
                for (index, value) in values.iter().enumerate() {
                    indices.push(index);
                    visit(value, argument, indices, output);
                    indices.pop();
                }
            }
            _ => {}
        }
    }
    let mut output = Vec::new();
    for (argument, value) in args.iter().enumerate() {
        visit(value, argument, &mut Vec::new(), &mut output);
    }
    output
}

pub(crate) fn specialize(body: &CompiledExpr, params: &[String], args: &[Value]) -> CompiledExpr {
    let inputs = collect(args);
    // Resolution may leave plain lookups behind, so every dictionary is lowered.
    let mut body = resolve_lookups(body, params, args);
    for (param, value) in params.iter().zip(args) {
        if let Some(layout) = value_to_param_layout(param, value) {
            body = lower_get_calls(&body, param, &layout_to_index_map(&layout));
        }
    }
    apply(&body, params, &inputs)
}

pub(crate) fn apply(body: &CompiledExpr, params: &[String], inputs: &[StaticInput]) -> CompiledExpr {
    let mut replacements = Replacements::new();
    for input in inputs {
        let Some(param) = params.get(input.argument) else { continue };
        replacements.entry(param.clone()).or_default().insert(input.indices.clone(), input.value.expression());
    }
    // Missing keys resolve to nil too, so folding does not depend on `inputs`.
    fold_nil(&replace_bindings(body, &replacements), &mut HashSet::new())
}

/// Resolves `get` on dictionary arguments when the keys alone decide the
/// result, as the interpreter does: a missing key yields the default or nil,
/// and a present key drops the default. Only the keys and the structure of
/// the arguments are read, never tensor data.
pub(crate) fn resolve_lookups(body: &CompiledExpr, params: &[String], args: &[Value]) -> CompiledExpr {
    let mut scope: HashMap<String, &Value> = params.iter().zip(args)
        .filter(|(_, value)| matches!(value, Value::Dict(_)))
        .map(|(param, value)| (param.clone(), value))
        .collect();
    if scope.is_empty() {
        return body.clone();
    }
    resolve_in_scope(body, &mut scope)
}

fn resolve_in_scope(expr: &CompiledExpr, scope: &mut HashMap<String, &Value>) -> CompiledExpr {
    match expr {
        CompiledExpr::FunctionCall { name, args, loc } if name == "get" && (2..=3).contains(&args.len()) => {
            let args: Vec<_> = args.iter().map(|arg| resolve_in_scope(arg, scope)).collect();
            let key = match &args[1] {
                CompiledExpr::Keyword(key) | CompiledExpr::String(key) => key,
                _ => return CompiledExpr::FunctionCall { name: name.clone(), args, loc: loc.clone() },
            };
            let Some(Value::Dict(entries)) = known_value(&args[0], scope) else {
                return CompiledExpr::FunctionCall { name: name.clone(), args, loc: loc.clone() };
            };
            let Some(value) = entries.get(key) else {
                return args.get(2).cloned().unwrap_or(CompiledExpr::Nil);
            };
            let lookup = CompiledExpr::FunctionCall { name: name.clone(), args: args[..2].to_vec(), loc: loc.clone() };
            match args.get(2) {
                // A third keyword reads one level deeper when the value is a dictionary.
                Some(next @ (CompiledExpr::Keyword(_) | CompiledExpr::String(_))) if matches!(value, Value::Dict(_)) => {
                    resolve_in_scope(&CompiledExpr::FunctionCall {
                        name: name.clone(), args: vec![lookup, next.clone()], loc: loc.clone(),
                    }, scope)
                }
                _ => lookup,
            }
        }
        CompiledExpr::Let { bindings, body } => {
            let saved = scope.clone();
            let bindings = bindings.iter().map(|(pattern, value)| {
                let value = resolve_in_scope(value, scope);
                let known = match pattern {
                    BindingPattern::Simple(_) => known_value(&value, scope),
                    BindingPattern::Destructure(_) => None,
                };
                let mut names = HashSet::new();
                pattern_names(pattern, &mut names);
                for name in names { scope.remove(&name); }
                if let (BindingPattern::Simple(name), Some(known)) = (pattern, known) {
                    scope.insert(name.clone(), known);
                }
                (pattern.clone(), value)
            }).collect();
            let body = resolve_in_scope(body, scope);
            *scope = saved;
            CompiledExpr::Let { bindings, body: Box::new(body) }
        }
        _ => with_shadowed(expr, scope, |scope| expr.map_children(|child| resolve_in_scope(child, scope))),
    }
}

/// Returns the argument value behind an expression, if it is known at compile time.
fn known_value<'a>(expr: &CompiledExpr, scope: &HashMap<String, &'a Value>) -> Option<&'a Value> {
    match expr {
        CompiledExpr::Symbol(name) => scope.get(name).copied(),
        CompiledExpr::GetTupleElement { param, indices } => {
            indices.iter().try_fold(*scope.get(param)?, |value, &index| match value {
                Value::Dict(entries) => entries.values().nth(index),
                Value::List(values) | Value::Tuple(values) => values.get(index),
                _ => None,
            })
        }
        CompiledExpr::FunctionCall { name, args, .. } if name == "get" && args.len() == 2 => {
            let (Value::Dict(entries), CompiledExpr::Keyword(key) | CompiledExpr::String(key)) =
                (known_value(&args[0], scope)?, &args[1]) else { return None };
            entries.get(key)
        }
        _ => None,
    }
}

/// Folds conditions on nil and removes nil bindings. If nil still reaches
/// codegen afterwards, the interpreter would fail on it too.
fn fold_nil(expr: &CompiledExpr, nil: &mut HashSet<String>) -> CompiledExpr {
    match expr {
        CompiledExpr::Symbol(name) if nil.contains(name) => CompiledExpr::Nil,
        CompiledExpr::If { condition, then_branch, else_branch } => {
            let condition = fold_nil(condition, nil);
            if matches!(condition, CompiledExpr::Nil) {
                return else_branch.as_ref().map_or(CompiledExpr::Nil, |branch| fold_nil(branch, nil));
            }
            CompiledExpr::If {
                condition: Box::new(condition),
                then_branch: Box::new(fold_nil(then_branch, nil)),
                else_branch: else_branch.as_ref().map(|branch| Box::new(fold_nil(branch, nil))),
            }
        }
        CompiledExpr::Let { bindings, body } => {
            let saved = nil.clone();
            let mut kept = Vec::new();
            for (pattern, value) in bindings {
                let value = fold_nil(value, nil);
                let mut names = HashSet::new();
                pattern_names(pattern, &mut names);
                for name in &names { nil.remove(name); }
                match pattern {
                    BindingPattern::Simple(name) if matches!(value, CompiledExpr::Nil) => { nil.insert(name.clone()); }
                    _ => kept.push((pattern.clone(), value)),
                }
            }
            let body = fold_nil(body, nil);
            *nil = saved;
            if kept.is_empty() { body } else { CompiledExpr::Let { bindings: kept, body: Box::new(body) } }
        }
        _ => with_shadowed(expr, nil, |nil| expr.map_children(|child| fold_nil(child, nil))),
    }
}

/// Runs `visit` with the names bound by a lambda or loop removed from `scope`.
fn with_shadowed<S: Clone + Shadow>(
    expr: &CompiledExpr, scope: &mut S, visit: impl FnOnce(&mut S) -> CompiledExpr,
) -> CompiledExpr {
    let names: Vec<&String> = match expr {
        CompiledExpr::Lambda { params, .. } => params.iter().collect(),
        CompiledExpr::Repeat { index_var, acc_var, .. } => vec![index_var, acc_var],
        CompiledExpr::While { acc_var, .. } => vec![acc_var],
        _ => return visit(scope),
    };
    let saved = scope.clone();
    for name in names { scope.shadow(name); }
    let result = visit(scope);
    *scope = saved;
    result
}

trait Shadow { fn shadow(&mut self, name: &str); }

impl<V> Shadow for HashMap<String, V> {
    fn shadow(&mut self, name: &str) { self.remove(name); }
}

impl Shadow for HashSet<String> {
    fn shadow(&mut self, name: &str) { self.remove(name); }
}
