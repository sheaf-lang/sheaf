// Copyright (c) 2025-2026 Damien Boureille
// Licensed under the MIT License.

//! Interpreter regressions.

use sheaf_compiler::interpreter::eval_exprs;
use std::path::Path;

struct TestCase {
    name: String,
    expr: String,
    expected: String,
    line: usize,
}

fn parse_test_yaml(path: &Path) -> Vec<TestCase> {
    let content = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("Failed to read {}: {}", path.display(), e));

    let mut cases = Vec::new();
    let mut name = String::new();
    let mut expr = String::new();
    let mut expected = String::new();
    let mut entry_line = 0;

    for (i, line) in content.lines().enumerate() {
        let l = line.trim();

        if l.is_empty() || l.starts_with('#') {
            continue;
        }

        if l.starts_with("- name:") {
            if !expr.is_empty() {
                cases.push(TestCase {
                    name: name.clone(),
                    expr: expr.trim().to_string(),
                    expected: expected.trim().to_string(),
                    line: entry_line,
                });
            }
            name = l.trim_start_matches("- name:").trim().trim_matches('\'').trim_matches('"').to_string();
            expr.clear();
            expected.clear();
            entry_line = i + 1;
        } else if l.starts_with("test:") {
            let val = l.trim_start_matches("test:").trim();
            if val == ">" || val == "|" || val.is_empty() {
                expr.clear();
            } else {
                expr = val.to_string();
            }
        } else if l.starts_with("expected:") {
            let val = l.trim_start_matches("expected:").trim().trim_matches('\'').trim_matches('"').to_string();
            expected = val;
        } else if !expected.is_empty() {
        } else {
            if !expr.is_empty() {
                expr.push(' ');
            }
            expr.push_str(l);
        }
    }

    if !expr.is_empty() {
        cases.push(TestCase {
            name,
            expr: expr.trim().to_string(),
            expected: expected.trim().to_string(),
            line: entry_line,
        });
    }

    cases
}

fn eval(src: &str) -> String {
    match eval_exprs(src) {
        Ok(val) => format!("{}", val),
        Err(e) => format!("ERROR: {}", e),
    }
}

fn normalize(s: &str) -> String {
    let s = s.replace("\\n", " ");
    let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
    s.replace("[ ", "[").replace(" ]", "]")
}

fn compare(actual: &str, expected: &str, name: &str) -> bool {
    if actual == expected {
        return true;
    }
    if normalize(actual) == normalize(expected) {
        return true;
    }
    if name.contains("gensym") {
        let prefix = expected.split(|c: char| c.is_ascii_hexdigit()).next().unwrap_or(expected);
        return actual.starts_with(prefix);
    }
    if let (Ok(a), Ok(e)) = (actual.parse::<f64>(), expected.parse::<f64>()) {
        return (a - e).abs() < 1e-4;
    }
    false
}

#[test]
fn test_all_yaml() {
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");

    let mut cases = parse_test_yaml(&base.join("interpreter_tests.yaml"));
    let vag_cases = parse_test_yaml(&base.join("vag_tests.yaml"));
    let macro_cases = parse_test_yaml(&base.join("macro_tests.yaml"));
    let vag_count = vag_cases.len();
    let macro_count = macro_cases.len();
    cases.extend(vag_cases);
    cases.extend(macro_cases);

    assert!(!cases.is_empty(), "No test cases loaded");

    let mut failures = Vec::new();

    for case in &cases {
        let actual = eval(&case.expr);
        if !compare(&actual, &case.expected, &case.name) {
            failures.push(format!(
                "  [line {}] {}: expr: {}\n    expected: {}\n    got:      {}",
                case.line, case.name, case.expr, case.expected, actual
            ));
        }
    }

    if !failures.is_empty() {
        panic!(
            "\n{} test(s) failed out of {}:\n\n{}\n",
            failures.len(),
            cases.len(),
            failures.join("\n\n")
        );
    }

    eprintln!("{} tests passed ({} interpreter + {} VAG + {} macro)", cases.len(), cases.len() - vag_count - macro_count, vag_count, macro_count);
}

#[test]
fn vag_layer_norm_matches_analytic_loss_and_gradient() {
    use sheaf_compiler::interpreter::value::Value;

    let result = eval_exprs("((value-and-grad (fn [x]
        (sum (* (layer-norm x {:gamma [2.0 1.0] :beta [0.0 0.0]} -1)
                (layer-norm x {:gamma [2.0 1.0] :beta [0.0 0.0]} -1))))) [3.0 5.0])").unwrap();
    let Value::List(values) = result else { panic!("expected loss and gradient") };
    assert_eq!(values.len(), 2);
    let loss = values[0].to_tensor().unwrap();
    let gradient = values[1].to_tensor().unwrap();
    assert_eq!(loss.shape(), &[] as &[usize]);
    assert_eq!(gradient.shape(), &[2]);

    // For d = (x1 - x0)/2, loss = 5*d^2/(d^2 + eps); here d = 1.
    let eps = 1e-5_f64;
    let expected_loss = 5.0 / (1.0 + eps);
    let slope = 5.0 * eps / (1.0 + eps).powi(2);
    // The small gradient subtracts O(5) intermediates rounded to f32.
    let tolerance = 5.0 * f64::from(f32::EPSILON);
    assert!((f64::from(loss[[]]) - expected_loss).abs() <= tolerance, "loss: {loss:?}");
    for (actual, expected) in gradient.iter().zip([-slope, slope]) {
        assert!((f64::from(*actual) - expected).abs() <= tolerance,
            "gradient: {gradient:?}, expected [{}, {}]", -slope, slope);
    }
}

#[test]
fn test_guard_no_nan() {
    use sheaf_compiler::interpreter::apply_guard_check;
    use sheaf_compiler::interpreter::value::Value;
    use sheaf_compiler::core::expr::GuardCheck;
    use ndarray::{ArrayD, IxDyn};
    use std::sync::Arc;
    use std::collections::BTreeMap;

    let check = GuardCheck::NoNan;

    assert!(apply_guard_check(&check, &Value::Float(1.0)).is_ok());

    assert!(apply_guard_check(&check, &Value::Float(f32::NAN)).is_err());

    assert!(apply_guard_check(&check, &Value::Float(f32::INFINITY)).is_err());

    let clean = Value::Tensor {
        data: Arc::new(ArrayD::from_shape_vec(IxDyn(&[3]), vec![1.0, 2.0, 3.0]).unwrap()),
        dtype: sheaf_compiler::interpreter::value::Dtype::F32,
    };
    assert!(apply_guard_check(&check, &clean).is_ok());

    let nan_tensor = Value::Tensor {
        data: Arc::new(ArrayD::from_shape_vec(IxDyn(&[3]), vec![1.0, f32::NAN, 3.0]).unwrap()),
        dtype: sheaf_compiler::interpreter::value::Dtype::F32,
    };
    assert!(apply_guard_check(&check, &nan_tensor).is_err());

    let mut map = BTreeMap::new();
    map.insert("clean".to_string(), Value::Float(1.0));
    map.insert("bad".to_string(), Value::Float(f32::NAN));
    assert!(apply_guard_check(&check, &Value::Dict(map)).is_err());

    let list = Value::List(vec![Value::Float(1.0), Value::Float(f32::NAN)]);
    assert!(apply_guard_check(&check, &list).is_err());
}

#[test]
fn test_io_safetensors_roundtrip() {
    use sheaf_compiler::interpreter::value::Value;

    let path = std::env::temp_dir().join(format!(
        "sheaf_io_roundtrip_{}.safetensors",
        std::process::id()
    ));

    struct Guard<'a>(&'a std::path::Path);
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(self.0);
        }
    }
    let _cleanup = Guard(&path);

    let src = format!(
        r#"
        (let [w {{:blocks [{{:w (reshape (arange 6) '[2 3])}}
                         {{:w (reshape (arange 4) '[2 2])}}]
                   :head   {{:b (reshape (arange 8) '[2 4])}}}}
              _   (io "save" "{path}" w)
              r   (io "load" "{path}")]
          (float
            (+ (sum (abs (- (get-in r [:blocks 0 :w]) (get-in w [:blocks 0 :w]))))
               (sum (abs (- (get-in r [:blocks 1 :w]) (get-in w [:blocks 1 :w]))))
               (sum (abs (- (get-in r [:head :b])   (get-in w [:head :b])))))))
        "#,
        path = path.display()
    );

    let val = eval_exprs(&src).expect("io roundtrip eval failed");
    let diff = match val {
        Value::Float(f) => f,
        Value::Tensor { data, .. } => *data.first().expect("expected scalar"),
        other => panic!("expected scalar, got {}", other.type_name()),
    };
    assert!(
        diff.abs() < 1e-6,
        "safetensors roundtrip mismatch: total abs diff = {}",
        diff
    );
}

#[test]
fn test_io_array_files() {
    use sheaf_compiler::interpreter::value::Value;

    let dir = std::env::temp_dir().join(format!("sheaf_io_arrays_{}", std::process::id()));
    struct Guard<'a>(&'a std::path::Path);
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(self.0);
        }
    }
    let _cleanup = Guard(&dir);
    let npy = dir.join("x.npy");
    let bin = dir.join("tokens.bin");

    let src = format!(
        r#"
        (let [x      (reshape (arange 12) '[4 3])
              _      (io "save" "{npy}" x)
              _      (io "save" "{bin}" (arange 10) :u16)
              a      (io "load" "{npy}")
              t      (io "load" "{bin}" :u16)
              i      1
              j      3]
          [(len a) (a 2) (a i:j) (len t) (t 7) (t 2:5)])
        "#,
        npy = npy.display(),
        bin = bin.display(),
    );
    let val = eval_exprs(&src).expect("array file eval failed");
    let Value::List(items) = val else { panic!("expected a list, got {}", val.type_name()) };
    let rendered: Vec<String> = items.iter().map(|item| item.to_string()).collect();
    assert_eq!(rendered[0], "4");
    assert_eq!(rendered[1], "[6 7 8]");
    assert_eq!(rendered[2], "[[3 4 5]\n [6 7 8]]");
    assert_eq!(rendered[3], "10");
    assert_eq!(rendered[4], "7");
    assert_eq!(rendered[5], "[2 3 4]");
    assert_eq!(std::fs::metadata(&bin).unwrap().len(), 20);

    for (src, message) in [
        (format!(r#"((io "load" "{}") 4)"#, npy.display()), "out of bounds"),
        (format!(r#"((io "load" "{}") 2:5)"#, npy.display()), "out of bounds"),
        (format!(r#"(io "load" "{}")"#, bin.display()), "need a dtype"),
        (format!(r#"(io "save" "{}" [1 300] :u8)"#, bin.display()), "not a valid u8"),
    ] {
        let error = eval_exprs(&src).expect_err(&src).to_string();
        assert!(error.contains(message), "{src}: unexpected error {error}");
    }
}

#[test]
fn test_io_sharded_arrays() {
    use sheaf_compiler::interpreter::value::Value;

    let dir = std::env::temp_dir().join(format!("sheaf_io_shards_{}", std::process::id()));
    struct Guard<'a>(&'a std::path::Path);
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(self.0);
        }
    }
    let _cleanup = Guard(&dir);
    let file = |name: &str| dir.join(name).display().to_string();

    // Four .npy shards of 4, 0, 5 and 1 rows, and three .bin shards.
    let src = format!(
        r#"
        (let [x (reshape (arange 30) '[10 3])
              _ (io "save" "{n0}" (slice x 0 4))
              _ (io "save" "{n1}" (slice x 4 4))
              _ (io "save" "{n2}" (slice x 4 9))
              _ (io "save" "{n3}" (slice x 9 10))
              _ (io "save" "{b1}" (arange 30) :u16)
              _ (io "save" "{b2}" (+ 30 (arange 70)) :u16)
              d (io "load" "{npy}")
              t (io "load" "{bin}" :u16)]
          [(len d) (d 3:5) (d 9) (len t) (t 28:32)])
        "#,
        n0 = file("x-000.npy"),
        n1 = file("x-001.npy"),
        n2 = file("x-002.npy"),
        n3 = file("x-003.npy"),
        b1 = file("t-1.bin"),
        b2 = file("t-2.bin"),
        npy = file("x-*.npy"),
        bin = file("t-?.bin"),
    );
    let val = eval_exprs(&src).expect("sharded eval failed");
    let Value::List(items) = val else { panic!("expected a list, got {}", val.type_name()) };
    let rendered: Vec<String> = items.iter().map(|item| item.to_string()).collect();
    assert_eq!(rendered, ["10", "[[ 9 10 11]\n [12 13 14]]", "[27 28 29]", "100", "[28 29 30 31]"]);

    let mismatched = format!(r#"(io "save" "{}" (reshape (arange 4) '[1 4]))"#, file("x-004.npy"));
    eval_exprs(&mismatched).expect("save mismatched shard");
    for (src, message) in [
        (format!(r#"(io "load" "{}")"#, file("x-*.npy")), "holds i32[4] rows"),
        (format!(r#"(io "load" "{}")"#, file("y-*.npy")), "no file matches"),
        (format!(r#"(io "load" "{}")"#, file("t-?.bin")), "need a dtype"),
    ] {
        let error = eval_exprs(&src).expect_err(&src).to_string();
        assert!(error.contains(message), "{src}: unexpected error {error}");
    }
}

#[test]
fn test_io_safetensors_shards() {
    use sheaf_compiler::interpreter::value::Value;

    let dir = std::env::temp_dir().join(format!("sheaf_io_safetensors_shards_{}", std::process::id()));
    struct Guard<'a>(&'a std::path::Path);
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(self.0);
        }
    }
    let _cleanup = Guard(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = |name: &str| dir.join(name).display().to_string();

    let save = format!(
        r#"
        (do (io "save" "{one}" {{:h [{{:w (reshape (arange 6) '[2 3])}}]}})
            (io "save" "{two}" {{:wte [1.5 2.5] :extra [0.0]}}))
        "#,
        one = file("model-00001-of-00002.safetensors"),
        two = file("model-00002-of-00002.safetensors"),
    );
    eval_exprs(&save).expect("save shards");
    let index = serde_json::json!({
        "metadata": {"total_size": 0},
        "weight_map": {
            "h.0.w": "model-00001-of-00002.safetensors",
            "wte": "model-00002-of-00002.safetensors",
        },
    });
    std::fs::write(file("model.safetensors.index.json"), index.to_string()).unwrap();

    let src = format!(
        r#"[(io "load" "{glob}") (io "load" "{index}")]"#,
        glob = file("model-*.safetensors"),
        index = file("model.safetensors.index.json"),
    );
    let val = eval_exprs(&src).expect("load shards");
    let Value::List(items) = val else { panic!("expected a list, got {}", val.type_name()) };
    let keys = |value: &Value| match value {
        Value::Dict(map) => map.keys().cloned().collect::<Vec<_>>(),
        other => panic!("expected a dict, got {}", other.type_name()),
    };
    assert_eq!(keys(&items[0]), ["extra", "h", "wte"]);
    assert_eq!(keys(&items[1]), ["h", "wte"]);
    let Value::Dict(indexed) = &items[1] else { unreachable!() };
    assert_eq!(indexed["wte"].to_string(), "[1.5 2.5]");

    eval_exprs(&format!(r#"(io "save" "{}" {{:wte [0.0]}})"#, file("model-00003.safetensors")))
        .expect("save duplicate shard");
    let error = eval_exprs(&format!(r#"(io "load" "{}")"#, file("model-*.safetensors")))
        .expect_err("duplicate tensor").to_string();
    assert!(error.contains("tensor 'wte' is also in"), "{error}");
}

#[test]
fn test_io_safetensors_select() {
    use sheaf_compiler::interpreter::value::Value;

    let dir = std::env::temp_dir().join(format!("sheaf_io_safetensors_select_{}", std::process::id()));
    struct Guard<'a>(&'a std::path::Path);
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(self.0);
        }
    }
    let _cleanup = Guard(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = |name: &str| dir.join(name).display().to_string();

    let save = format!(
        r#"
        (do (io "save" "{one}" {{:h [{{:w [1.0 2.0]}} {{:w [3.0 4.0]}}]}})
            (io "save" "{two}" {{:wte [5.0 6.0] :extra [0.0]}})
            (io "save" "{three}" {{:extra [1.0]}})
            (io "save" "{early}" {{:a [1.0]}})
            (io "save" "{late}" {{:b [2.0]}}))
        "#,
        early = file("late-1.safetensors"),
        late = file("late-2.safetensors"),
        one = file("model-00001.safetensors"),
        two = file("model-00002.safetensors"),
        three = file("model-00003.safetensors"),
    );
    eval_exprs(&save).expect("save shards");
    let index = serde_json::json!({
        "weight_map": {
            "h.0.w": "model-00001.safetensors",
            "h.1.w": "model-00001.safetensors",
            "wte": "model-00002.safetensors",
            "lost": "model-absent.safetensors",
        },
    });
    std::fs::write(file("model.safetensors.index.json"), index.to_string()).unwrap();

    // Names are checked across all files of a glob, and the layer names are
    // built with str, as a real model would do.
    // wte is only in the second file, h only in the first.
    let select = r#"{:embed "wte" :layers (map (fn [i] {:w (str "h." i ".w")}) '(1 0)) :none []}"#;
    let src = format!(
        r#"[(io "load" "{one}" :select {{:w "h.1.w"}})
            (io "load" "{late}" :select {{:b "b"}})
            (io "load" "{glob}" :select {select})
            (io "load" "{index}" :dtype :f32 :select {select})
            (io "load" "{index}" :select {{}})]"#,
        one = file("model-00001.safetensors"),
        glob = file("model-*.safetensors"),
        late = file("late-*.safetensors"),
        index = file("model.safetensors.index.json"),
    );
    let val = eval_exprs(&src).expect("load selections");
    let Value::List(items) = val else { panic!("expected a list, got {}", val.type_name()) };
    let rendered: Vec<String> = items.iter().map(|item| item.to_string()).collect();
    assert_eq!(rendered[0], "{:w [3. 4.]}");
    // A name found only in the last file of a glob.
    assert_eq!(rendered[1], "{:b [2.]}");
    // The index names a shard that does not exist, which is never opened.
    for loaded in &items[2..4] {
        let Value::Dict(map) = loaded else { panic!("expected a dict, got {}", loaded.type_name()) };
        assert_eq!(map["embed"].to_string(), "[5. 6.]");
        assert_eq!(map["layers"].to_string(), "[{:w [3. 4.]}, {:w [1. 2.]}]");
        assert!(matches!(&map["none"], Value::List(items) if items.is_empty()));
    }
    assert_eq!(rendered[4], "{}");

    for (src, message) in [
        (format!(r#"(io "load" "{}" :select {{:x "extra"}})"#, file("model-*.safetensors")), "tensor 'extra' is also in"),
        (format!(r#"(io "load" "{}" :select {{:x "nope"}})"#, file("model-*.safetensors")), "no tensor 'nope' at [:x]"),
        (format!(r#"(io "load" "{}" :select {{:x "nope"}})"#, file("model.safetensors.index.json")), "no tensor 'nope' at [:x]"),
        (format!(r#"(io "load" "{}" :select {{:x "lost"}})"#, file("model.safetensors.index.json")), "model-absent.safetensors"),
        (format!(r#"(io "load" "{}" :select {{:x 1}})"#, file("model-00001.safetensors")), "got 1 at [:x]"),
        (format!(r#"(io "load" "{}" :select {{}} :select {{}})"#, file("model-00001.safetensors")), "given twice"),
        (format!(r#"(io "load" "{}" :select)"#, file("model-00001.safetensors")), "takes a tree of tensor names"),
        (format!(r#"(io "load" "{}" :select {{}})"#, file("x.json")), ":select option only applies to safetensors"),
    ] {
        let error = eval_exprs(&src).expect_err(&src).to_string();
        assert!(error.contains(message), "{src}: unexpected error {error}");
    }
}

#[test]
fn test_io_formats() {
    use sheaf_compiler::interpreter::value::Value;

    let dir = std::env::temp_dir().join(format!("sheaf_io_formats_{}", std::process::id()));
    struct Guard<'a>(&'a std::path::Path);
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(self.0);
        }
    }
    let _cleanup = Guard(&dir);
    let file = |name: &str| dir.join(name).display().to_string();

    let src = format!(
        r#"
        (let [w {{:w (reshape (arange 6) '[2 3]) :m (> [1 2] 1.5) :n 3 :big 10000000000 :s "hi" :t nil}}
              _ (io "save" "{pkl}" w)
              _ (io "save" "{dat}" {{:w (get w :w)}} :safetensors)
              _ (io "save" "{txt}" "a\nb")]
          [(io "load" "{pkl}") (get (io "load" "{dat}" :safetensors) :w) (io "load" "{txt}")])
        "#,
        pkl = file("w.pkl"),
        dat = file("w.dat"),
        txt = file("n.txt"),
    );
    let val = eval_exprs(&src).expect("io formats eval failed");
    let Value::List(items) = val else { panic!("expected a list, got {}", val.type_name()) };
    let Value::Dict(pickled) = &items[0] else { panic!("expected a dict from pickle") };
    let field = |key: &str| pickled[key].to_string();
    assert_eq!(field("w"), "[[0 1 2]\n [3 4 5]]");
    assert_eq!(field("m"), "[false true]");
    assert_eq!(field("n"), "3");
    assert_eq!(field("big"), "10000000000");
    assert_eq!(field("s"), "hi");
    assert_eq!(field("t"), "nil");
    assert_eq!(items[1].to_string(), "[[0 1 2]\n [3 4 5]]");
    let converted = format!(r#"(get (io "load" "{}" :safetensors :dtype :f32) :w)"#, file("w.dat"));
    let converted = eval_exprs(&converted).expect("load with :dtype");
    assert!(matches!(converted, Value::Tensor { dtype: sheaf_compiler::interpreter::value::Dtype::I32, .. }));
    assert_eq!(items[2].to_string(), "a\nb");
    assert_eq!(std::fs::read(file("w.pkl")).unwrap()[..2], [0x80, 3]);

    let entropy = eval_exprs(r#"[(io "entropy") (io "entropy" 1)]"#).expect("entropy").to_string();
    assert!(entropy.starts_with('['), "{entropy}");
    for (src, message) in [
        (r#"(io "entropy" 9)"#.to_string(), "between 1 and 8"),
        (format!(r#"(io "load" "{}" :pickle)"#, file("w.dat")), "not a pickle file"),
        (format!(r#"(io "load" "{}")"#, file("w.dat")), "unsupported format"),
        (format!(r#"(io "load" "{}" :f32)"#, file("w.pkl")), "only applies"),
        (format!(r#"(io "save" "{}" 42)"#, file("x.txt")), "text files hold strings"),
        (format!(r#"(io "load" "{}" :safetensors :dtype :i32)"#, file("w.dat")), "takes :f16, :bf16 or :f32"),
        (format!(r#"(io "load" "{}" :dtype :f16 :dtype :f32)"#, file("w.dat")), "given twice"),
        (format!(r#"(io "load" "{}" :dtype :f16)"#, file("w.pkl")), "only applies to safetensors"),
    ] {
        let error = eval_exprs(&src).expect_err(&src).to_string();
        assert!(error.contains(message), "{src}: unexpected error {error}");
    }
}

#[test]
fn dot_operations_preserve_tensor_dtypes() {
    use sheaf_compiler::core::dtype::ElementType;
    use sheaf_compiler::interpreter::value::Value;

    for dtype in [ElementType::F16, ElementType::BF16] {
        for expression in [
            format!(
                "(@ (cast (tensor [[1.0 2.0]]) :{0}) (cast (tensor [[3.0] [4.0]]) :{0}))",
                dtype.name(),
            ),
            format!(
                "(einsum \"ij,jk->ik\" (cast (tensor [[1.0 2.0]]) :{0}) (cast (tensor [[3.0] [4.0]]) :{0}))",
                dtype.name(),
            ),
        ] {
            let Value::Tensor { data, dtype: result_dtype } =
                eval_exprs(&expression).unwrap()
            else {
                panic!("expected a tensor");
            };
            assert_eq!(data.shape(), &[1, 1]);
            assert_eq!(result_dtype, dtype);
        }

        let expression = format!(
            "(@ (cast (tensor [1.0 2.0]) :{0}) (cast (tensor [3.0 4.0]) :{0}))",
            dtype.name(),
        );
        let Value::Tensor { data, dtype: result_dtype } = eval_exprs(&expression).unwrap()
        else {
            panic!("expected a tensor");
        };
        assert!(data.shape().is_empty());
        assert_eq!(result_dtype, dtype);
    }

    for name in ["@", "einsum"] {
        let expression = if name == "@" {
            "(@ (cast (tensor [[1.0]]) :f16) (cast (tensor [[1.0]]) :bf16))".to_string()
        } else {
            "(einsum \"ij,jk->ik\" (cast (tensor [[1.0]]) :f16) (cast (tensor [[1.0]]) :bf16))".to_string()
        };
        assert!(eval_exprs(&expression)
            .unwrap_err()
            .to_string()
            .contains("dtype mismatch: f16 and bf16"));
    }
}

#[test]
fn numerical_ops_preserve_tensor_dtypes() {
    use sheaf_compiler::core::dtype::ElementType;
    use sheaf_compiler::interpreter::value::Value;

    for dtype in [ElementType::F16, ElementType::BF16] {
        for (expression, shape) in [
            (format!("(sqrt (cast (tensor [1.0 4.0]) :{}))", dtype.name()), vec![2]),
            (format!("(mean (cast (tensor [[1.0 3.0]]) :{}) :axis -1 :keepdims)", dtype.name()), vec![1, 1]),
            (format!("(var (cast (tensor [[1.0 3.0]]) :{}) :axis -1 :keepdims)", dtype.name()), vec![1, 1]),
            (format!("(transpose (cast (tensor [[1.0 2.0]]) :{}))", dtype.name()), vec![2, 1]),
            (format!("(slice (cast (tensor [1.0 2.0]) :{}) 0 1)", dtype.name()), vec![1]),
            (format!("(where (tensor [1.0 0.0]) (cast (tensor [1.0 2.0]) :{}) 0.0)", dtype.name()), vec![2]),
        ] {
            let Value::Tensor { data, dtype: result_dtype } =
                eval_exprs(&expression).unwrap()
            else {
                panic!("expected a tensor");
            };
            assert_eq!(data.shape(), shape);
            assert_eq!(result_dtype, dtype);
        }
    }
}

#[test]
fn arithmetic_uses_weak_scalar_dtypes() {
    use sheaf_compiler::core::dtype::ElementType;
    use sheaf_compiler::interpreter::value::Value;

    for (dtype, literal, expected) in [
        (ElementType::F16, "1.0006", 1.000_976_6),
        (ElementType::BF16, "1.005", 1.0078125),
    ] {
        for scalar_first in [false, true] {
            let expression = if scalar_first {
                format!("(+ {literal} (cast (tensor [0.0]) :{}))", dtype.name())
            } else {
                format!("(+ (cast (tensor [0.0]) :{}) {literal})", dtype.name())
            };
            let Value::Tensor { data, dtype: result_dtype } = eval_exprs(&expression).unwrap()
            else {
                panic!("expected a tensor");
            };
            assert_eq!(result_dtype, dtype);
            assert_eq!(data.as_slice().unwrap(), &[expected]);
        }
    }

    for name in ["-", "*", "/"] {
        for dtype in [ElementType::F16, ElementType::BF16] {
            for scalar_first in [false, true] {
                let expression = if scalar_first {
                    format!("({name} 1.5 (cast (tensor [2.0]) :{}))", dtype.name())
                } else {
                    format!("({name} (cast (tensor [2.0]) :{}) 1.5)", dtype.name())
                };
                let Value::Tensor { dtype: result_dtype, .. } =
                    eval_exprs(&expression).unwrap()
                else {
                    panic!("expected a tensor");
                };
                assert_eq!(result_dtype, dtype);
            }
        }
    }

    for expression in [
        "(+ (reshape (cast (tensor [1.0]) :f16) (quote [])) 1.0)",
        "(- (reshape (cast (tensor [1.0]) :f16) (quote [])))",
    ] {
        let Value::Tensor { data, dtype } = eval_exprs(expression).unwrap() else {
            panic!("expected a tensor");
        };
        assert!(data.shape().is_empty());
        assert_eq!(dtype, ElementType::F16);
    }

    for name in ["+", "-", "*", "/"] {
        let expression = format!(
            "({name} (cast (tensor [1.0]) :f16) (cast (tensor [1.0]) :bf16))",
        );
        let error = eval_exprs(&expression).unwrap_err();
        assert!(error.to_string().contains("dtype mismatch: f16 and bf16"));
    }
}
