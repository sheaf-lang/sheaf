// Copyright (c) 2026 Damien Boureille
// Licensed under the MIT License.

//! IREE 3.12 used finite values instead of infinities for inactive lanes
//! in masked CPU reductions. Use lengths that leave a partial vector.

use sheaf_compiler::core::config;
use sheaf_compiler::interpreter::eval::Interpreter;

fn check(body: &str, input: &str, shape: &[usize], expected: &[f32]) {
    let device = std::env::var("SHEAF_REDUCTION_DEVICE").unwrap_or_else(|_| "cpu".into());
    config::init_with_jit_strict(0, Some(device), false, true);
    let mut interpreter = Interpreter::new();
    interpreter.eval(&format!("(defn reduce-test [x] {body})")).unwrap();
    let modules = |i: &Interpreter| i.env().jit_compiler.as_ref().unwrap().loaded_module_count();
    // Each case uses a distinct body or input shape so the JIT loads a new module.
    let before = modules(&interpreter);
    let result = interpreter.eval(&format!("(reduce-test {input})")).unwrap();
    assert_eq!(modules(&interpreter), before + 1, "{body} did not compile");
    let data = result.to_tensor().unwrap();
    assert_eq!(data.shape(), shape, "{body}");
    assert_eq!(data.len(), expected.len());
    for (&actual, &want) in data.iter().zip(expected) {
        assert!(actual == want || (actual - want).abs() < 1e-5, "{body}: got {actual}, expected {want}");
    }
}

#[test]
fn max_of_negative_values() {
    check("(max x)", "[-5.0 -7.0 -3.0 -4.0 -6.0]", &[], &[-3.0]);
    check("(max x :axis -1 :keepdims)", "[[-5.0 -7.0] [-8.0 -3.0]]", &[2, 1], &[-5.0, -3.0]);
}

#[test]
fn argmax_of_negative_values() {
    check("(argmax x)", "[-5.0 -7.0 -3.0 -4.0 -6.0]", &[], &[2.0]);
}

#[test]
fn infinite_extrema() {
    check("(min x)", "(/ (ones [5]) 0.0)", &[], &[f32::INFINITY]);
    check("(max x)", "(/ (ones [3]) -0.0)", &[], &[f32::NEG_INFINITY]);
}

#[test]
fn log_softmax_of_large_negative_logits() {
    check("(log-softmax x)", "[-1000.0 -1002.0]", &[2], &[-0.126928, -2.126928]);
}
