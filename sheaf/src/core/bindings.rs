// Copyright (c) 2026 Damien Boureille
// Licensed under the MIT License.

//! Lexical binding analysis.

use crate::core::expr::{BindingPattern, CompiledExpr};
use std::collections::{HashMap, HashSet};

pub fn pattern_names(pattern: &BindingPattern, names: &mut HashSet<String>) {
    match pattern {
        BindingPattern::Simple(name) => { names.insert(name.clone()); }
        BindingPattern::Destructure(patterns) => {
            for pattern in patterns { pattern_names(pattern, names); }
        }
    }
}

/// Collect local references that are not bound within the expression.
pub fn free_locals(expr: &CompiledExpr) -> Vec<String> {
    let mut names = HashSet::new();
    collect_locals(expr, &HashSet::new(), &mut names);
    let mut names: Vec<_> = names.into_iter().collect();
    names.sort();
    names
}

fn collect_locals(expr: &CompiledExpr, bound: &HashSet<String>, names: &mut HashSet<String>) {
    match expr {
        CompiledExpr::Symbol(name) | CompiledExpr::GetTupleElement { param: name, .. } => {
            if !bound.contains(name) { names.insert(name.clone()); }
        }
        CompiledExpr::Let { bindings, body } => {
            let mut scope = bound.clone();
            for (pattern, value) in bindings {
                collect_locals(value, &scope, names);
                pattern_names(pattern, &mut scope);
            }
            collect_locals(body, &scope, names);
        }
        CompiledExpr::Lambda { params, body, .. } => {
            let mut scope = bound.clone();
            scope.extend(params.iter().cloned());
            collect_locals(body, &scope, names);
        }
        CompiledExpr::Repeat { index_var, count, acc_var, acc_init, body } => {
            collect_locals(count, bound, names);
            collect_locals(acc_init, bound, names);
            let mut scope = bound.clone();
            scope.insert(index_var.clone());
            scope.insert(acc_var.clone());
            collect_locals(body, &scope, names);
        }
        CompiledExpr::While { condition, acc_var, acc_init, body } => {
            collect_locals(acc_init, bound, names);
            let mut scope = bound.clone();
            scope.insert(acc_var.clone());
            collect_locals(condition, &scope, names);
            collect_locals(body, &scope, names);
        }
        _ => expr.for_each_child(|child| collect_locals(child, bound, names)),
    }
}

pub fn global_names(expr: &CompiledExpr) -> Vec<String> {
    let mut names = HashSet::new();
    visit_module_references(expr, &mut |name, _| { names.insert(name.to_string()); });
    let mut names: Vec<_> = names.into_iter().collect();
    names.sort();
    names
}

#[derive(Clone, Copy, PartialEq)]
pub enum ModuleReference { Value, Call }

pub fn visit_module_references(expr: &CompiledExpr, visit: &mut impl FnMut(&str, ModuleReference)) {
    match expr {
        CompiledExpr::GlobalRef(name) | CompiledExpr::FunctionRef(name) => visit(name, ModuleReference::Value),
        CompiledExpr::FunctionCall { name, .. } => visit(name, ModuleReference::Call),
        _ => {}
    }
    expr.for_each_child(|child| visit_module_references(child, visit));
}

#[cfg(not(sheaf_frontend))]
pub(crate) fn constant_branch<'a>(
    condition: &CompiledExpr, then_branch: &'a CompiledExpr, else_branch: Option<&'a CompiledExpr>,
) -> Option<std::borrow::Cow<'a, CompiledExpr>> {
    let CompiledExpr::Boolean(taken) = condition else { return None };
    Some(if *taken { std::borrow::Cow::Borrowed(then_branch) } else {
        else_branch.map(std::borrow::Cow::Borrowed).unwrap_or(std::borrow::Cow::Owned(CompiledExpr::Nil))
    })
}

pub fn pattern_binds(pattern: &BindingPattern, name: &str) -> bool {
    match pattern {
        BindingPattern::Simple(binding) => binding == name,
        BindingPattern::Destructure(patterns) => patterns.iter().any(|pattern| pattern_binds(pattern, name)),
    }
}

pub(crate) type Replacements = HashMap<String, HashMap<Vec<usize>, CompiledExpr>>;

pub fn replace_local(expr: &CompiledExpr, name: &str, replacement: &CompiledExpr) -> CompiledExpr {
    replace_bindings(expr, &HashMap::from([
        (name.to_string(), HashMap::from([(Vec::new(), replacement.clone())])),
    ]))
}

pub(crate) fn replace_bindings(expr: &CompiledExpr, replacements: &Replacements) -> CompiledExpr {
    let scope = replacements.iter().map(|(name, values)| (name.as_str(), values)).collect();
    replace_in_scope(expr, &scope)
}

type Scope<'a> = HashMap<&'a str, &'a HashMap<Vec<usize>, CompiledExpr>>;

fn replace_in_scope(expr: &CompiledExpr, replacements: &Scope<'_>) -> CompiledExpr {
    let replace = |child: &CompiledExpr| replace_in_scope(child, replacements);
    let scoped = |names: &[String]| {
        let mut scoped = replacements.clone();
        for name in names { scoped.remove(name.as_str()); }
        scoped
    };
    match expr {
        CompiledExpr::Symbol(name) => replacements.get(name.as_str()).and_then(|values| values.get(&Vec::new()))
            .cloned().unwrap_or_else(|| expr.clone()),
        CompiledExpr::GetTupleElement { param, indices } => {
            let Some(values) = replacements.get(param.as_str()) else { return expr.clone() };
            if let Some(value) = values.get(indices) { return value.clone() }
            let Some(value) = values.get(&Vec::new()) else { return expr.clone() };
            if let CompiledExpr::Symbol(param) = value {
                return CompiledExpr::GetTupleElement { param: param.clone(), indices: indices.clone() };
            }
            indices.iter().fold(value.clone(), |value, &index| {
                if let CompiledExpr::Tuple(values) = &value
                    && let Some(element) = values.get(index) {
                    return element.clone();
                }
                CompiledExpr::FunctionCall {
                    name: "get".to_string(), args: vec![value, CompiledExpr::Integer(index as i64)], loc: None,
                }
            })
        }
        CompiledExpr::Let { bindings, body } => {
            let mut scope = replacements.clone();
            let bindings = bindings.iter().map(|(pattern, value)| {
                let value = replace_in_scope(value, &scope);
                scope.retain(|name, _| !pattern_binds(pattern, name));
                (pattern.clone(), value)
            }).collect();
            CompiledExpr::Let { bindings, body: Box::new(replace_in_scope(body, &scope)) }
        }
        CompiledExpr::Lambda { params, body, .. } => {
            CompiledExpr::lambda(params.clone(), replace_in_scope(body, &scoped(params)))
        }
        CompiledExpr::Repeat { index_var, count, acc_var, acc_init, body } => CompiledExpr::Repeat {
            index_var: index_var.clone(), count: Box::new(replace(count)),
            acc_var: acc_var.clone(), acc_init: Box::new(replace(acc_init)),
            body: Box::new(replace_in_scope(body, &scoped(&[index_var.clone(), acc_var.clone()]))),
        },
        CompiledExpr::While { condition, acc_var, acc_init, body } => {
            let scope = scoped(std::slice::from_ref(acc_var));
            CompiledExpr::While {
                condition: Box::new(replace_in_scope(condition, &scope)),
                acc_var: acc_var.clone(), acc_init: Box::new(replace(acc_init)),
                body: Box::new(replace_in_scope(body, &scope)),
            }
        }
        _ => expr.map_children(replace),
    }
}

/// Assign distinct names to lexical binders before moving bodies across scopes.
#[derive(Default)]
pub struct FreshBindings {
    reserved: HashSet<String>,
    next: usize,
}

impl FreshBindings {
    pub fn reserve(&mut self, expr: &CompiledExpr) {
        match expr {
            CompiledExpr::Symbol(name) | CompiledExpr::GetTupleElement { param: name, .. } => {
                self.reserved.insert(name.clone());
            }
            CompiledExpr::Lambda { params, captures, .. } => {
                self.reserved.extend(params.iter().cloned());
                self.reserved.extend(captures.iter().cloned());
            }
            CompiledExpr::Let { bindings, .. } => {
                for (pattern, _) in bindings { pattern_names(pattern, &mut self.reserved); }
            }
            CompiledExpr::Repeat { index_var, acc_var, .. } => {
                self.reserved.insert(index_var.clone());
                self.reserved.insert(acc_var.clone());
            }
            CompiledExpr::While { acc_var, .. } => { self.reserved.insert(acc_var.clone()); }
            _ => {}
        }
        expr.for_each_child(|child| self.reserve(child));
    }

    pub fn reserve_name(&mut self, name: &str) {
        self.reserved.insert(name.to_string());
    }

    /// Reserve every source symbol before generating names for a source-level transform.
    pub fn reserve_source(&mut self, expr: &crate::core::ast::SheafValue) {
        use crate::core::ast::SheafValue;
        match expr {
            SheafValue::Symbol(name, _) => self.reserve_name(name),
            SheafValue::List(items, _) | SheafValue::Vector(items, _) => {
                for item in items { self.reserve_source(item); }
            }
            SheafValue::Dict(items, _) => {
                for (key, value) in items {
                    self.reserve_source(key);
                    self.reserve_source(value);
                }
            }
            SheafValue::Quote(value, _) | SheafValue::Quasiquote(value, _)
            | SheafValue::Unquote(value, _) | SheafValue::UnquoteSplicing(value, _) => {
                self.reserve_source(value);
            }
            _ => {}
        }
    }

    pub fn fresh_name(&mut self, name: &str) -> String {
        loop {
            let fresh = format!("__lexical_{}_{}", self.next, name);
            self.next += 1;
            if self.reserved.insert(fresh.clone()) { return fresh; }
        }
    }

    fn bind(&mut self, name: &str, scope: &mut HashMap<String, String>) -> String {
        let fresh = self.fresh_name(name);
        scope.insert(name.to_string(), fresh.clone());
        fresh
    }

    fn pattern(&mut self, pattern: &BindingPattern, scope: &mut HashMap<String, String>) -> BindingPattern {
        match pattern {
            BindingPattern::Simple(name) => BindingPattern::Simple(self.bind(name, scope)),
            BindingPattern::Destructure(patterns) => BindingPattern::Destructure(
                patterns.iter().map(|pattern| self.pattern(pattern, scope)).collect(),
            ),
        }
    }

    pub fn rename(&mut self, expr: &CompiledExpr) -> CompiledExpr {
        self.rename_in_scope(expr, &HashMap::new())
    }

    fn rename_in_scope(&mut self, expr: &CompiledExpr, scope: &HashMap<String, String>) -> CompiledExpr {
        match expr {
            CompiledExpr::Symbol(name) => CompiledExpr::Symbol(scope.get(name).unwrap_or(name).clone()),
            CompiledExpr::GetTupleElement { param, indices } => CompiledExpr::GetTupleElement {
                param: scope.get(param).unwrap_or(param).clone(), indices: indices.clone(),
            },
            CompiledExpr::FunctionCall { name, args, .. } if scope.contains_key(name) => {
                CompiledExpr::LambdaCall {
                    callee: Box::new(CompiledExpr::Symbol(scope[name].clone())),
                    args: args.iter().map(|arg| self.rename_in_scope(arg, scope)).collect(),
                }
            }
            CompiledExpr::Let { bindings, body } => {
                let mut scoped = scope.clone();
                let mut renamed = Vec::with_capacity(bindings.len());
                for (pattern, value) in bindings {
                    let value = self.rename_in_scope(value, &scoped);
                    renamed.push((self.pattern(pattern, &mut scoped), value));
                }
                CompiledExpr::Let { bindings: renamed, body: Box::new(self.rename_in_scope(body, &scoped)) }
            }
            CompiledExpr::Lambda { params, body, .. } => {
                let mut scoped = scope.clone();
                let params = params.iter().map(|param| self.bind(param, &mut scoped)).collect();
                CompiledExpr::lambda(params, self.rename_in_scope(body, &scoped))
            }
            CompiledExpr::Repeat { index_var, count, acc_var, acc_init, body } => {
                let mut scoped = scope.clone();
                let index_var = self.bind(index_var, &mut scoped);
                let acc_var = self.bind(acc_var, &mut scoped);
                CompiledExpr::Repeat {
                    index_var, count: Box::new(self.rename_in_scope(count, scope)), acc_var,
                    acc_init: Box::new(self.rename_in_scope(acc_init, scope)),
                    body: Box::new(self.rename_in_scope(body, &scoped)),
                }
            }
            CompiledExpr::While { condition, acc_var, acc_init, body } => {
                let mut scoped = scope.clone();
                let acc_var = self.bind(acc_var, &mut scoped);
                CompiledExpr::While {
                    condition: Box::new(self.rename_in_scope(condition, &scoped)), acc_var,
                    acc_init: Box::new(self.rename_in_scope(acc_init, scope)),
                    body: Box::new(self.rename_in_scope(body, &scoped)),
                }
            }
            _ => expr.map_children(|child| self.rename_in_scope(child, scope)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol(name: &str) -> CompiledExpr { CompiledExpr::Symbol(name.to_string()) }

    #[test]
    fn fresh_names_preserve_loop_scopes_and_free_references() {
        let expr = CompiledExpr::Let {
            bindings: vec![(BindingPattern::Simple("x".into()), symbol("x"))],
            body: Box::new(CompiledExpr::Tuple(vec![
                symbol("__lexical_0_x"),
                CompiledExpr::Repeat {
                    index_var: "x".into(), count: Box::new(symbol("x")), acc_var: "a".into(),
                    acc_init: Box::new(symbol("a")), body: Box::new(symbol("x")),
                },
                CompiledExpr::While {
                    acc_var: "x".into(), acc_init: Box::new(symbol("x")),
                    condition: Box::new(symbol("x")), body: Box::new(symbol("x")),
                },
            ])),
        };
        let mut fresh = FreshBindings::default();
        fresh.reserve(&expr);
        let renamed = fresh.rename(&expr);
        assert_eq!(free_locals(&renamed), free_locals(&expr));
        let CompiledExpr::Let { bindings, .. } = renamed else { panic!() };
        assert_ne!(bindings[0].0.as_simple().unwrap(), "__lexical_0_x");
        assert_ne!(bindings[0].0.as_simple().unwrap(), "x");
    }

    #[test]
    fn fresh_names_distinguish_local_calls_from_module_references() {
        let expr = CompiledExpr::lambda(vec!["f".into()], CompiledExpr::Tuple(vec![
            CompiledExpr::FunctionCall { name: "f".into(), args: vec![symbol("outside")], loc: None },
            CompiledExpr::FunctionRef("f".into()),
        ]));
        let mut fresh = FreshBindings::default();
        fresh.reserve(&expr);
        let renamed = fresh.rename(&expr);
        assert_eq!(free_locals(&renamed), free_locals(&expr));
        let CompiledExpr::Lambda { params, body, .. } = renamed else { panic!() };
        let CompiledExpr::Tuple(values) = body.as_ref() else { panic!() };
        assert!(matches!(&values[0], CompiledExpr::LambdaCall { callee, .. }
            if matches!(callee.as_ref(), CompiledExpr::Symbol(name) if name == &params[0])));
        assert!(matches!(&values[1], CompiledExpr::FunctionRef(name) if name == "f"));
    }

    #[test]
    fn replacements_preserve_scalar_types_and_call_locations() {
        use crate::core::error::SourceLocation;
        let loc = SourceLocation::new(3, 5, "capture.shf".into());
        let call = CompiledExpr::FunctionCall {
            name: "identity".into(), args: vec![symbol("x")], loc: Some(loc),
        };
        for replacement in [CompiledExpr::Float(2.0), CompiledExpr::Integer(9_007_199_254_740_993)] {
            let result = replace_local(&call, "x", &replacement);
            let CompiledExpr::FunctionCall { args, loc: Some(loc), .. } = result else { panic!() };
            assert_eq!((loc.line, loc.column, loc.filename.as_ref()), (3, 5, "capture.shf"));
            match (&args[0], replacement) {
                (CompiledExpr::Float(a), CompiledExpr::Float(b)) => assert_eq!(*a, b),
                (CompiledExpr::Integer(a), CompiledExpr::Integer(b)) => assert_eq!(*a, b),
                _ => panic!("replacement changed scalar type"),
            }
        }
    }

    #[test]
    fn replacements_respect_destructuring_and_loop_scopes() {
        let replacement = CompiledExpr::Integer(7);
        let expr = CompiledExpr::Let {
            bindings: vec![(BindingPattern::Destructure(vec![BindingPattern::Simple("x".into())]),
                            CompiledExpr::Tuple(vec![symbol("x")]))],
            body: Box::new(symbol("x")),
        };
        let CompiledExpr::Let { bindings, body } = replace_local(&expr, "x", &replacement) else { panic!() };
        assert!(matches!(&bindings[0].1, CompiledExpr::Tuple(v) if matches!(v[0], CompiledExpr::Integer(7))));
        assert!(matches!(*body, CompiledExpr::Symbol(_)));
        let expr = CompiledExpr::Repeat {
            index_var: "x".into(), count: Box::new(symbol("x")), acc_var: "a".into(),
            acc_init: Box::new(symbol("x")), body: Box::new(symbol("x")),
        };
        let CompiledExpr::Repeat { count, acc_init, body, .. } = replace_local(&expr, "x", &replacement) else { panic!() };
        assert!(matches!(*count, CompiledExpr::Integer(7)));
        assert!(matches!(*acc_init, CompiledExpr::Integer(7)));
        assert!(matches!(*body, CompiledExpr::Symbol(_)));
        let expr = CompiledExpr::While {
            acc_var: "x".into(), acc_init: Box::new(symbol("x")),
            condition: Box::new(symbol("x")), body: Box::new(symbol("x")),
        };
        let CompiledExpr::While { acc_init, condition, body, .. } = replace_local(&expr, "x", &replacement) else { panic!() };
        assert!(matches!(*acc_init, CompiledExpr::Integer(7)));
        assert!(matches!(*condition, CompiledExpr::Symbol(_)));
        assert!(matches!(*body, CompiledExpr::Symbol(_)));
    }

    #[test]
    fn sequential_bindings_and_nested_patterns_hide_only_bound_references() {
        let body = CompiledExpr::Let {
            bindings: vec![
                (BindingPattern::Simple("x".into()), symbol("x")),
                (BindingPattern::Destructure(vec![BindingPattern::Simple("y".into()),
                    BindingPattern::Destructure(vec![BindingPattern::Simple("z".into())])]),
                 CompiledExpr::Tuple(vec![symbol("x"), symbol("outer")])),
            ],
            body: Box::new(CompiledExpr::Tuple(vec![symbol("x"), symbol("y"),
                CompiledExpr::GetTupleElement { param: "z".into(), indices: vec![0] }, symbol("external")])),
        };
        assert_eq!(free_locals(&body), ["external", "outer", "x"]);
    }

    #[test]
    fn lambda_parameters_do_not_hide_outer_container_inputs() {
        let body = CompiledExpr::lambda(vec!["x".into()], CompiledExpr::Tuple(vec![
            symbol("x"), CompiledExpr::Dict(vec![(symbol("key"), symbol("outer"))]),
            CompiledExpr::GetTupleElement { param: "params".into(), indices: vec![0] },
            CompiledExpr::FunctionRef("module-function".into()),
        ]));
        assert_eq!(free_locals(&body), ["key", "outer", "params"]);
    }

    #[test]
    fn loop_initializers_and_bound_bodies_have_separate_scopes() {
        let repeat = CompiledExpr::Repeat {
            index_var: "i".into(), count: Box::new(symbol("i")), acc_var: "a".into(),
            acc_init: Box::new(symbol("a")),
            body: Box::new(CompiledExpr::Tuple(vec![symbol("i"), symbol("a"), symbol("outside")])),
        };
        assert_eq!(free_locals(&repeat), ["a", "i", "outside"]);
        let while_loop = CompiledExpr::While {
            acc_var: "a".into(), acc_init: Box::new(symbol("initial")),
            condition: Box::new(CompiledExpr::Tuple(vec![symbol("a"), symbol("condition")])),
            body: Box::new(CompiledExpr::Tuple(vec![symbol("a"), symbol("body")])),
        };
        assert_eq!(free_locals(&while_loop), ["body", "condition", "initial"]);
    }
}
