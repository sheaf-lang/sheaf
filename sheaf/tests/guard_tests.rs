// Copyright (c) 2026 Damien Boureille
// Licensed under the MIT License.

//! Guards on the results of compiled functions.
//! The device is taken from SHEAF_GUARD_DEVICE, with cpu by default.

use sheaf_compiler::core::config;
use sheaf_compiler::core::expr::GuardCheck;
use sheaf_compiler::interpreter::apply_guard_check;
use sheaf_compiler::interpreter::eval::Interpreter;
use sheaf_compiler::interpreter::value::Value;
use std::process::Command;
use std::sync::Arc;

const FUNCTIONS: &str = "
(defn twice [x] (* x 2.0))
(defn divide-by-zero [x] (/ x 0.0))
(defn halves [x] (* (cast x :f16) 0.5))
(defn integers [x] (cast (* x 2.0) :i32))
(defn split-result [x] {:finite (* x 2.0) :inf (/ x 0.0)})
(defn pair [x] [(* x 2.0) (/ x 0.0)])";

fn device() -> String {
    std::env::var("SHEAF_GUARD_DEVICE").unwrap_or_else(|_| "cpu".to_string())
}

fn interpreter() -> Interpreter {
    config::init_with_jit_strict(0, Some(device()), false, true);
    let mut interpreter = Interpreter::new();
    interpreter.eval(FUNCTIONS).unwrap();
    interpreter
}

/// Evaluates `source` and checks that the result is a device tensor.
fn device_value(interpreter: &mut Interpreter, source: &str) -> Value {
    let value = interpreter.eval(source).unwrap();
    assert!(matches!(value, Value::DeviceBuffer(_)), "{source}: expected a device tensor, got {value:?}");
    value
}

fn same_buffer(a: &Value, b: &Value) -> bool {
    matches!((a, b), (Value::DeviceBuffer(a), Value::DeviceBuffer(b)) if Arc::ptr_eq(a, b))
}

fn shape(dims: &[i64]) -> GuardCheck {
    GuardCheck::Shape(dims.to_vec())
}

fn range(lo: f64, hi: f64) -> GuardCheck {
    GuardCheck::Range { lo, hi }
}

fn assert_breach(check: &GuardCheck, value: &Value, expected: &str) {
    match apply_guard_check(check, value) {
        Ok(()) => panic!("{check:?} accepted {value:?}"),
        Err(message) => assert!(message.contains(expected), "{check:?}: unexpected message {message:?}"),
    }
}

#[test]
fn shape_guard_checks_device_dimensions() {
    let mut interpreter = interpreter();
    let result = device_value(&mut interpreter, "(def result (twice (ones [2 3])))");

    assert_eq!(apply_guard_check(&shape(&[2, 3]), &result), Ok(()));
    assert_breach(&shape(&[99, 99]), &result, "Shape mismatch: expected [99, 99], got [2, 3]");
    assert_breach(&shape(&[3, 2]), &result, "got [2, 3]");
    assert_breach(&shape(&[2, 3, 1]), &result, "got [2, 3]");
    assert_breach(&shape(&[]), &result, "got [2, 3]");

    // Through the guard form, the value comes back untouched.
    let guarded = interpreter.eval("(guard :shape [2 3] result)").unwrap();
    assert!(same_buffer(&guarded, &result));

    let empty = device_value(&mut interpreter, "(twice (zeros [0 3]))");
    assert_eq!(apply_guard_check(&shape(&[0, 3]), &empty), Ok(()));
    assert_breach(&shape(&[3]), &empty, "got [0, 3]");
}

#[test]
fn range_guard_checks_device_values() {
    let mut interpreter = interpreter();
    let result = device_value(&mut interpreter, "(def result (twice (ones [2 3])))");

    // Bounds are inclusive.
    assert_eq!(apply_guard_check(&range(2.0, 2.0), &result), Ok(()));
    assert_eq!(apply_guard_check(&range(-1.0, 3.0), &result), Ok(()));
    assert_breach(&range(0.0, 1.0), &result, "Value range [2.00e0, 2.00e0] outside allowed [0, 1]");
    assert_breach(&range(2.5, 3.0), &result, "outside allowed [2.5, 3]");

    let guarded = interpreter.eval("(guard :range [2 2] result)").unwrap();
    assert!(same_buffer(&guarded, &result), "the guard replaced the device tensor");

    // The guarded buffer is still usable as a compiled function input, and
    // still holds the same values.
    let again = device_value(&mut interpreter, "(twice result)");
    assert_eq!(apply_guard_check(&range(4.0, 4.0), &again), Ok(()));
    assert_eq!(apply_guard_check(&range(2.0, 2.0), &result), Ok(()));
    assert_eq!(apply_guard_check(&shape(&[2, 3]), &result), Ok(()));

    let halves = device_value(&mut interpreter, "(halves (ones [4]))");
    assert_eq!(apply_guard_check(&range(0.5, 0.5), &halves), Ok(()));
    assert_breach(&range(0.0, 0.25), &halves, "Value range [5.00e-1, 5.00e-1]");

    let integers = device_value(&mut interpreter, "(integers (ones [2]))");
    assert_eq!(apply_guard_check(&range(2.0, 2.0), &integers), Ok(()));
    assert_breach(&range(0.0, 1.0), &integers, "Value range [2.00e0, 2.00e0]");

    let empty = device_value(&mut interpreter, "(twice (zeros [0 3]))");
    assert_eq!(apply_guard_check(&range(5.0, 5.0), &empty), Ok(()));
}

#[test]
fn range_guard_rejects_nan() {
    let mut interpreter = interpreter();
    let nan = device_value(&mut interpreter, "(divide-by-zero (zeros [3]))");
    assert_breach(&range(f64::NEG_INFINITY, f64::INFINITY), &nan, "Value contains NaN");
    let inf = device_value(&mut interpreter, "(divide-by-zero (ones [3]))");
    assert_breach(&range(0.0, 1e30), &inf, "outside allowed");
    assert_breach(&range(f64::NAN, f64::NAN), &Value::Float(f32::NAN), "Value contains NaN");
}

#[test]
fn no_nan_guard_checks_device_values() {
    let mut interpreter = interpreter();
    let finite = device_value(&mut interpreter, "(twice (ones [2 3]))");
    assert_eq!(apply_guard_check(&GuardCheck::NoNan, &finite), Ok(()));

    let inf = device_value(&mut interpreter, "(divide-by-zero (ones [2 3]))");
    assert_breach(&GuardCheck::NoNan, &inf, "Tensor contains NaN or Inf values: f32[2x3]");
    let nan = device_value(&mut interpreter, "(divide-by-zero (zeros [2 3]))");
    assert_breach(&GuardCheck::NoNan, &nan, "Tensor contains NaN or Inf values");

    let dict = interpreter.eval("(split-result (ones [2]))").unwrap();
    assert_breach(&GuardCheck::NoNan, &dict, ":inf -> Tensor contains NaN or Inf");
    let pair = interpreter.eval("(pair (ones [2]))").unwrap();
    assert_breach(&GuardCheck::NoNan, &pair, "[1] -> Tensor contains NaN or Inf");

    let integers = device_value(&mut interpreter, "(integers (ones [2]))");
    assert_eq!(apply_guard_check(&GuardCheck::NoNan, &integers), Ok(()));
}

#[test]
fn scalar_guards() {
    let rank_zero = interpreter().eval("(sum (twice (ones [2 3])))").unwrap();
    for value in [Value::Float(12.0), Value::Int(12), rank_zero] {
        assert_eq!(apply_guard_check(&shape(&[]), &value), Ok(()), "{value:?}");
        assert_breach(&shape(&[1]), &value, "expected [1], got []");
        assert_eq!(apply_guard_check(&range(12.0, 12.0), &value), Ok(()), "{value:?}");
        assert_breach(&range(0.0, 1.0), &value, "outside allowed [0, 1]");
        assert_eq!(apply_guard_check(&GuardCheck::NoNan, &value), Ok(()), "{value:?}");
    }
    assert_breach(&GuardCheck::NoNan, &Value::Float(f32::INFINITY), "Value is inf");
}

fn run(source: &str, guards: &[&str]) -> (bool, String, String) {
    let binary = std::env::var_os("SHEAF_TEST_BINARY").expect("declared Bazel binary");
    let mut command = Command::new(binary);
    command.args(["--jit-strict", "--device", &device()]);
    for guard in guards {
        command.args(["--guard", guard]);
    }
    let output = command.args(["-c", &format!("{FUNCTIONS}\n{source}")]).output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    (output.status.success(), stdout, stderr)
}

fn assert_program_breach(source: &str, guards: &[&str], expected: &str) {
    let (success, stdout, stderr) = run(source, guards);
    assert!(!success, "{source}: guard did not stop the program\n{stdout}{stderr}");
    assert!(stderr.contains(expected), "{source}: expected {expected:?}, got\n{stderr}");
    assert!(!stdout.contains("unreachable"), "{source}: ran past the guard");
}

#[test]
fn guards_stop_compiled_programs() {
    let (success, stdout, stderr) = run(
        "(def result (twice (ones [2 3])))
         (guard :shape [2 3] result)
         (guard :range [2 2] result)
         (guard :no-nan result)
         (print (shape result) (sum result))",
        &[],
    );
    assert!(success, "{stderr}");
    assert_eq!(stdout.trim(), "[2 3] 12.0");

    assert_program_breach(
        "(guard :shape [99 99] (twice (ones [2 3]))) (print \"unreachable\")",
        &[],
        "Shape mismatch: expected [99, 99], got [2, 3]",
    );
    assert_program_breach(
        "(guard :range [0 1] (twice (ones [2 3]))) (print \"unreachable\")",
        &[],
        "Value range [2.00e0, 2.00e0] outside allowed [0, 1]",
    );
    assert_program_breach(
        "(guard :no-nan (divide-by-zero (ones [2 3]))) (print \"unreachable\")",
        &[],
        "Tensor contains NaN or Inf values",
    );
    assert_program_breach(
        "(let [[loss grad] ((value-and-grad (fn [p] (sum (* p p)))) (tensor [1.0 2.0]))]
           (guard :range [0 1] grad))
         (print \"unreachable\")",
        &[],
        "Value range [2.00e0, 4.00e0] outside allowed [0, 1]",
    );
    assert_program_breach(
        "(twice (ones [2 3])) (print \"unreachable\")",
        &["twice:range:0:1"],
        "Value range [2.00e0, 2.00e0] outside allowed [0, 1]",
    );
}
