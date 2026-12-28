// Copyright (c) 2026 Damien Boureille
// Licensed under the MIT License.

//! Tests for compiled functions called with nil arguments.

use super::{shared_module_catalog, JitCompileOutcome, JitCompiler};
use crate::interpreter::eval::Interpreter;
use crate::interpreter::value::{Dtype, Value};
use ndarray::{ArrayD, IxDyn};
use std::collections::BTreeMap;
use std::sync::Arc;

fn init() {
    let device = std::env::var("SHEAF_SIGNATURE_DEVICE").unwrap_or_else(|_| "cpu".into());
    crate::core::config::init(0, Some(device), false);
}

fn vector(values: &[f32]) -> Value {
    Value::Tensor {
        data: Arc::new(ArrayD::from_shape_vec(IxDyn(&[values.len()]), values.to_vec()).unwrap()),
        dtype: Dtype::F32,
    }
}

fn dict(entries: Vec<(&str, Value)>) -> Value {
    Value::Dict(entries.into_iter().map(|(key, value)| (key.to_string(), value)).collect::<BTreeMap<_, _>>())
}

fn host_values(value: Value) -> Vec<f32> {
    let Value::Tensor { data, .. } = value.ensure_host().unwrap() else { panic!("expected a tensor") };
    data.iter().copied().collect()
}

const NESTED: &str = "(defn nil-abi [p]
  (let [{:keys [a b c]} p
        m (get b :m)]
    (if m (+ a (* m c)) (- (* a 10.0) (+ (get b :n) c)))))";

#[test]
fn nil_between_tensors_has_no_module_parameter() {
    init();
    let session = crate::runtime::iree_session::shared_session().unwrap();
    let mut context = crate::CompilerContext::new();
    for form in crate::parse(NESTED, "<nil-abi>").unwrap() {
        context.compile(&form).unwrap();
    }
    let function = context.registry.get("nil-abi").unwrap();
    let call = |m: Value, a: f32| vec![dict(vec![
        ("a", vector(&[a, 2.0])),
        ("b", dict(vec![("m", m), ("n", vector(&[100.0, 200.0]))])),
        ("c", vector(&[3.0, 4.0])),
    ])];
    let mut jit = JitCompiler::new();
    let run = |jit: &mut JitCompiler, args: &[Value]| {
        let outcome = jit.try_jit_compile(function, args, &context.registry, &session);
        let JitCompileOutcome::Compiled(signature) = outcome else { panic!("{outcome:?}") };
        let module = jit.module_for_args(function, args).unwrap();
        let result = session.call_typed_device(
            &format!("{}.nil_abi", module.module_name), args, &module.sig.return_type,
        ).unwrap();
        (crate::runtime::signature::count_signature_tensors(&signature.param_types),
            module.module_name, host_values(result))
    };

    let absent = call(Value::Nil, 1.0);
    assert_eq!(crate::runtime::buffer_convert::flatten_values(&absent).unwrap().len(), 3);
    let (leaves, nil_module, result) = run(&mut jit, &absent);
    assert_eq!(leaves, 3, "nil must not add a module parameter");
    assert_eq!(result, vec![-93.0, -184.0], "a, n and c must keep their positions around nil");

    let (leaves, present_module, result) = run(&mut jit, &call(vector(&[5.0, 6.0]), 1.0));
    assert_eq!(leaves, 4);
    assert_ne!(present_module, nil_module);
    assert_eq!(result, vec![16.0, 26.0]);

    let (_, module, result) = run(&mut jit, &call(Value::Nil, 2.0));
    assert_eq!(module, nil_module, "the nil variant must be reused");
    assert_eq!(result, vec![-83.0, -184.0]);
}

const PROGRAM: &str = r#"
(defn nil-eq-direct [x w] (if w (* x w) (+ x 1.0)))
(defn nil-eq-dead [x w] (if w (reshape x [7 3]) (+ x 1.0)))
(defn nil-eq-default [p] (+ (get p :w) (get p :bias 7.0)))
(defn nil-eq-unused [p] (let [{:keys [a missing]} p] (* a 2.0)))
(defn nil-eq-inner [x window] (if window (* x window) x))
(defn nil-eq-outer [x cfg] (nil-eq-inner x (get cfg :window)))
(defn nil-eq-shadow [x w]
  (+ (let [w true] (if w x 7.0)) ((fn [w] (if w x 5.0)) true) (if w 100.0 0.0)))
(defn nil-eq-step [w x cfg]
  ((value-and-grad (fn [p] (let [{:keys [bias]} cfg]
     (sum (* (if bias (+ (* p x) bias) (* p x)) (get cfg :scale 1.0)))))) w))
(def x (tensor [1.0 2.0]))
[(nil-eq-direct x nil) (nil-eq-direct x 3.0) (nil-eq-direct x nil)
 (nil-eq-dead x nil)
 (nil-eq-default {:w x}) (nil-eq-default {:w x :bias 0.0})
 (nil-eq-unused {:a x})
 (nil-eq-outer x {:window nil}) (nil-eq-outer x {}) (nil-eq-outer x {:window 2.0})
 (nil-eq-shadow x nil)
 (nil-eq-step x x {:bias nil}) (nil-eq-step x x {:bias nil :scale 2.0}) (nil-eq-step x x {:bias nil})]
"#;

// Compiled value-and-grad returns a tuple with a rank-0 loss, the interpreter a
// list with a float, so results are compared leaf by leaf.
fn leaves(value: Value, output: &mut Vec<f64>) {
    match value {
        Value::List(values) | Value::Tuple(values) => {
            for value in values { leaves(value, output); }
        }
        Value::Dict(values) => {
            for value in values.into_values() { leaves(value, output); }
        }
        Value::Float(value) => output.push(f64::from(value)),
        value => output.extend(host_values(value).into_iter().map(f64::from)),
    }
}

fn evaluate(jit: bool) -> Vec<f64> {
    let mut interpreter = Interpreter::new();
    if !jit {
        interpreter.env_mut().jit_compiler = None;
    }
    let mut output = Vec::new();
    leaves(interpreter.eval(PROGRAM).unwrap(), &mut output);
    output
}

#[test]
fn nil_programs_match_the_interpreter_and_reuse_variants() {
    init();
    let expected = evaluate(false);
    assert_eq!(expected.len(), 31);
    assert_eq!(evaluate(true), expected);

    let catalog = shared_module_catalog().lock().unwrap();
    let variants = |name: &str| catalog.variants.get(name).map_or(0, Vec::len);
    assert_eq!(variants("nil-eq-direct"), 2, "nil, float, nil must compile twice");
    assert_eq!(variants("nil-eq-outer"), 3, "nil, missing and float are three variants");
    assert_eq!(variants("nil-eq-step"), 2, "a missing :scale and 2.0 are two variants");
    for name in ["nil-eq-dead", "nil-eq-default", "nil-eq-unused", "nil-eq-shadow"] {
        assert!(variants(name) > 0, "{name} must run compiled");
    }
}
