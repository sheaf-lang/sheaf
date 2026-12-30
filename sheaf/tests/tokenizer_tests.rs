// Copyright (c) 2026 Damien Boureille
// Licensed under the MIT License.

//! Tokenizers compared with Hugging Face, and the Sheaf functions around them.
//!
//! `tests/tokenizer/generate.py` records what Hugging Face `tokenizers`
//! produces. Set SHEAF_TOKENIZER_CONFORMANCE to a directory written by that
//! script to check other tokenizers the same way.

use serde_json::Value as Json;
use sheaf_compiler::interpreter::eval::Interpreter;
use sheaf_compiler::interpreter::value::{Dtype, Value};
use sheaf_compiler::runtime::tokenizer::{EncodeOptions, Tokenizer};
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("tokenizer")
}

fn fixture(name: &str) -> PathBuf {
    fixtures().join(format!("{name}.tokenizer.json"))
}

fn ids(value: &Json) -> Vec<i32> {
    value.as_array().expect("id list").iter().map(|id| id.as_i64().expect("id") as i32).collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Check {
    VocabularySize,
    Encode,
    Decode,
    SingleTokenDecode,
    TokenId,
}

struct Difference {
    tokenizer: String,
    check: Check,
    /// The fixture text, for encode and decode checks.
    text: String,
    description: String,
    expected: String,
    actual: String,
}

impl std::fmt::Display for Difference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}\n    expected {}\n    actual   {}", self.tokenizer, self.description, self.expected, self.actual)
    }
}

/// Differences between IREE and Hugging Face that are understood. Each one
/// is accepted only where it applies, and must still occur: when IREE fixes
/// one, the test fails so that its entry is removed.
struct KnownDivergence {
    name: &'static str,
    applies: fn(&Difference) -> bool,
}

/// IREE writes one U+FFFD per invalid byte. Hugging Face writes one per
/// maximal invalid sequence, so a literal U+FFFD or a token that ends inside
/// a character decodes differently.
fn same_up_to_replacement_runs(expected: &str, actual: &str) -> bool {
    let collapse = |text: &str| {
        let mut out = String::new();
        for c in text.chars() {
            if !(c == '\u{FFFD}' && out.ends_with('\u{FFFD}')) {
                out.push(c);
            }
        }
        out
    };
    expected.contains('\u{FFFD}') && collapse(expected) == collapse(actual)
}

const KNOWN_DIVERGENCES: &[KnownDivergence] = &[
    KnownDivergence {
        name: "U+FFFD per invalid byte instead of per invalid sequence",
        applies: |d| matches!(d.check, Check::Decode | Check::SingleTokenDecode)
            && same_up_to_replacement_runs(&d.expected, &d.actual),
    },
    KnownDivergence {
        // Hugging Face keeps the `##` of a continuation token at the start.
        name: "WordPiece removes ## from the first token",
        applies: |d| d.tokenizer.starts_with("wordpiece") && d.check == Check::SingleTokenDecode
            && d.expected.strip_prefix("\"##").is_some_and(|rest| d.actual == format!("\"{rest}")),
    },
    KnownDivergence {
        // Hugging Face strips one space from the fused text. IREE strips
        // one from every token, which also shortens runs of spaces.
        name: "Strip after Fuse applies to every token",
        applies: |d| d.tokenizer.starts_with("bpe-dummy-prefix")
            && matches!(d.check, Check::Decode | Check::SingleTokenDecode)
            && d.expected.replace([' ', '\u{FFFD}'], "") == d.actual.replace([' ', '\u{FFFD}'], ""),
    },
    KnownDivergence {
        // Hugging Face normalizes the text after a special token as a new
        // input, with its own U+2581 prefix. IREE does not add it.
        name: "No U+2581 prefix after a special token",
        applies: |d| {
            if d.check != Check::Encode {
                return false;
            }
            // Only the token immediately after </s> may change. The prefix
            // can be a separate token or part of the next word.
            let (before, after) = match (d.tokenizer.as_str(), d.text.as_str()) {
                ("bpe-dummy-prefix.tokenizer.json", "a </s> b") => (", 2, 135, ", ", 2, 104, "),
                ("bpe-dummy-prefix.tokenizer.json", "word</s>word") => (", 2, 104, ", ", 2, "),
                ("unigram-metaspace.tokenizer.json", "word</s>word") => (", 1, 26, ", ", 1, 65, "),
                _ => return false,
            };
            d.expected.replacen(before, after, 1) == d.actual
        },
    },
];

/// Compares one tokenizer with its recorded expectations and returns every
/// difference.
fn compare(tokenizer_path: &Path, expected_path: &Path) -> Vec<Difference> {
    let name = tokenizer_path.file_name().unwrap().to_string_lossy().into_owned();
    let tokenizer = Tokenizer::from_file(tokenizer_path).unwrap_or_else(|error| panic!("{name}: {error}"));
    let expected: Json = serde_json::from_str(&std::fs::read_to_string(expected_path).unwrap()).unwrap();
    let mut differences = Vec::new();
    let mut check = |check: Check, text: &str, description: String, actual: String, wanted: String| {
        if actual != wanted {
            differences.push(Difference {
                tokenizer: name.clone(), check, text: text.to_string(), description, expected: wanted, actual,
            });
        }
    };

    check(Check::VocabularySize, "", "vocabulary size".into(), tokenizer.vocab_size().to_string(),
        expected["vocab_size"].to_string());
    for case in expected["cases"].as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let encode = |add_special_tokens, split_special_tokens| {
            tokenizer.encode(text, EncodeOptions { add_special_tokens, split_special_tokens })
                .map(|ids| format!("{ids:?}"))
                .unwrap_or_else(|error| format!("error: {error}"))
        };
        let wanted = |key: &str| format!("{:?}", ids(&case[key]));
        check(Check::Encode, text, format!("encode {text:?}"), encode(true, false), wanted("ids"));
        check(Check::Encode, text, format!("encode {text:?} without special tokens"), encode(false, false),
            wanted("ids_without_special_tokens"));
        check(Check::Encode, text, format!("encode {text:?} splitting special tokens"), encode(false, true),
            wanted("ids_split_special_tokens"));
        let decode = |skip| {
            tokenizer.decode(&ids(&case["ids"]), skip).map(|text| format!("{text:?}"))
                .unwrap_or_else(|error| format!("error: {error}"))
        };
        let wanted = |key: &str| format!("{:?}", case[key].as_str().unwrap());
        check(Check::Decode, text, format!("decode {text:?}"), decode(false), wanted("decoded"));
        check(Check::Decode, text, format!("decode {text:?} skipping special tokens"), decode(true),
            wanted("decoded_skip_special_tokens"));
    }
    for (id, wanted) in expected["single_token_decode"].as_array().unwrap().iter().enumerate() {
        let actual = tokenizer.decode(&[id as i32], false).map(|text| format!("{text:?}"))
            .unwrap_or_else(|error| format!("error: {error}"));
        check(Check::SingleTokenDecode, "", format!("decode token {id}"), actual,
            format!("{:?}", wanted.as_str().unwrap()));
    }
    for (token, wanted) in expected["token_ids"].as_object().unwrap() {
        check(Check::TokenId, token, format!("token-id {token:?}"), format!("{:?}", tokenizer.token_id(token)),
            format!("{:?}", wanted.as_i64().map(|id| id as i32)));
    }
    differences
}

fn compare_directory(directory: &Path) -> (usize, Vec<Difference>) {
    let mut entries: Vec<_> = std::fs::read_dir(directory)
        .unwrap_or_else(|error| panic!("{}: {error}", directory.display()))
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.to_string_lossy().ends_with(".expected.json"))
        .collect();
    entries.sort();
    let mut differences = Vec::new();
    for expected in &entries {
        let tokenizer = PathBuf::from(expected.to_string_lossy().replace(".expected.json", ".tokenizer.json"));
        differences.extend(compare(&tokenizer, expected));
    }
    (entries.len(), differences)
}

/// Splits differences into known divergences, counted by name, and the rest.
fn classify(differences: Vec<Difference>) -> (Vec<usize>, Vec<Difference>) {
    let mut counts = vec![0; KNOWN_DIVERGENCES.len()];
    let mut unknown = Vec::new();
    for difference in differences {
        match KNOWN_DIVERGENCES.iter().position(|known| (known.applies)(&difference)) {
            Some(index) => counts[index] += 1,
            None => unknown.push(difference),
        }
    }
    (counts, unknown)
}

fn report(counts: &[usize], unknown: &[Difference]) -> String {
    let mut text = String::from("Known divergences:");
    for (known, count) in KNOWN_DIVERGENCES.iter().zip(counts) {
        text += &format!("\n{count:6}  {}", known.name);
    }
    text += &format!("\n{} other differences with Hugging Face:", unknown.len());
    for difference in unknown.iter().take(40) {
        text += &format!("\n{difference}");
    }
    text
}

#[test]
fn tokenizers_match_hugging_face() {
    let (count, differences) = compare_directory(&fixtures());
    assert_eq!(count, 5, "expected the five tokenizer families");
    let (counts, unknown) = classify(differences);
    let report = report(&counts, &unknown);
    println!("{report}");
    assert!(unknown.is_empty(), "{report}");
    for (known, count) in KNOWN_DIVERGENCES.iter().zip(&counts) {
        assert!(*count > 0, "{:?} no longer occurs; remove it from KNOWN_DIVERGENCES", known.name);
    }
}

#[test]
fn extra_tokenizers_match_hugging_face() {
    let Some(directory) = std::env::var_os("SHEAF_TOKENIZER_CONFORMANCE") else {
        return;
    };
    let (count, differences) = compare_directory(Path::new(&directory));
    assert!(count > 0, "no expectations in {}", Path::new(&directory).display());
    let (counts, unknown) = classify(differences);
    let report = report(&counts, &unknown);
    println!("{report}");
    assert!(unknown.is_empty(), "{report}");
}

fn eval(source: &str) -> Result<Value, String> {
    let mut interpreter = Interpreter::new();
    interpreter.env_mut().jit_compiler = None;
    interpreter.eval(source).map_err(|error| error.to_string())
}

fn load(name: &str) -> String {
    format!("(def tok (load-tokenizer {:?}))", fixture(name).to_string_lossy())
}

#[test]
fn encode_returns_an_i32_tensor_and_decode_reverses_it() {
    let source = format!(
        "{} (def ids (tokenize tok \"Hello, World!\")) [ids (detokenize tok ids :skip-special-tokens true)]",
        load("bpe-byte-level")
    );
    let Value::List(items) = eval(&source).unwrap() else { panic!("expected a list") };
    let Value::Tensor { data, dtype } = &items[0] else { panic!("expected a tensor, got {:?}", items[0]) };
    assert_eq!(*dtype, Dtype::I32);
    assert_eq!(data.ndim(), 1);
    assert!(data.len() > 1);
    assert!(matches!(&items[1], Value::String(text) if text == "Hello, World!"));
}

#[test]
fn special_token_options_follow_hugging_face_names() {
    let source = format!(
        "{} {{:with-bos (len (tokenize tok \"a\"))
            :without-bos (len (tokenize tok \"a\" :add-special-tokens false))
            :matched (len (tokenize tok \"<eos>\" :add-special-tokens false))
            :split (len (tokenize tok \"<eos>\" :add-special-tokens false :split-special-tokens true))
            :bos (token-id tok \"<bos>\")}}",
        load("bpe-byte-fallback")
    );
    let Value::Dict(items) = eval(&source).unwrap() else { panic!("expected a dict") };
    let number = |key: &str| items[key].to_f64().unwrap() as i64;
    assert_eq!(number("with-bos"), number("without-bos") + 1, "BOS is added by default");
    assert_eq!(number("matched"), 1, "a special token in the text is one token");
    assert!(number("split") > 1, "split special tokens are encoded as text");
    assert_eq!(number("bos"), 2);
}

#[test]
fn decode_accepts_lists_tensors_and_single_ids() {
    let source = format!(
        "{} [(detokenize tok '[2]) (detokenize tok (tensor [2])) (detokenize tok 2) (detokenize tok '[])]",
        load("bpe-byte-fallback")
    );
    let Value::List(items) = eval(&source).unwrap() else { panic!("expected a list") };
    let texts: Vec<_> = items.iter().map(|item| item.to_string()).collect();
    assert_eq!(texts, ["<bos>", "<bos>", "<bos>", ""]);
}

#[test]
fn invalid_calls_are_reported() {
    let cases = [
        ("(load-tokenizer \"/no/such/tokenizer.json\")", "load-tokenizer '/no/such/tokenizer.json'"),
        ("(load-tokenizer 3)", "expected a path string"),
        ("(tokenize 3 \"a\")", "expected a tokenizer from load-tokenizer"),
        ("(tokenize tok 3)", "tokenize: expected a string"),
        ("(tokenize tok \"a\" :add-special true)", "unknown option :add-special"),
        ("(tokenize tok \"a\" :add-special-tokens 1)", "must be true or false"),
        ("(detokenize tok '[-1])", "outside the vocabulary"),
        ("(detokenize tok '[100000])", "outside the vocabulary"),
        ("(detokenize tok '[1.5])", "expected an integer"),
        ("(detokenize tok (ones [2 2]))", "1-D tensor"),
        ("(token-id tok \"<no-such-token>\")", "is not in the vocabulary"),
        ("(args 1)", "args"),
    ];
    for (call, message) in cases {
        let source = format!("{} {call}", load("bpe-byte-fallback"));
        let error = eval(&source).expect_err(call);
        assert!(error.contains(message), "{call}: {error}");
    }
}

#[test]
fn malformed_tokenizer_files_are_reported() {
    let path = std::env::temp_dir().join(format!("sheaf-malformed-{}.json", std::process::id()));
    std::fs::write(&path, "{\"model\": 3}").unwrap();
    let error = eval(&format!("(load-tokenizer {:?})", path.to_string_lossy())).unwrap_err();
    std::fs::remove_file(&path).unwrap();
    assert!(error.contains("load-tokenizer"), "{error}");
}

#[test]
fn tokenizers_outlive_the_binding_that_loaded_them() {
    let source = format!(
        "{} (defn hold [] (let [t (load-tokenizer {:?})] (fn [s] (tokenize t s :add-special-tokens false))))
            (def f (hold)) (len (f \"hello hello\"))",
        load("wordpiece-bert"),
        fixture("wordpiece-bert").to_string_lossy()
    );
    assert!(eval(&source).unwrap().to_f64().unwrap() >= 1.0);
}

#[test]
fn compiled_functions_receive_encoded_ids() {
    let source = format!(r#"
        {}
        (def ids (tokenize tok "hello" :add-special-tokens false))
        (defn total [ids] (sum (* ids 1)))
        (print (sum ids))
        (print (total ids))
    "#, load("bpe-byte-level"));
    let output = sheaf().args(["--jit-strict", "-c", &source]).output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let stdout = String::from_utf8(output.stdout).unwrap();
    let sums: Vec<_> = stdout.lines().map(|line| line.parse::<f64>().unwrap()).collect();
    assert_eq!(sums.len(), 2);
    assert_eq!(sums[0], sums[1]);
}

fn sheaf() -> std::process::Command {
    let binary = std::env::var_os("SHEAF_TEST_BINARY").expect("declared Bazel binary");
    let mut command = std::process::Command::new(binary);
    command.args(["--device", "cpu"]);
    command
}

#[test]
fn script_arguments_follow_the_file() {
    let script = std::env::temp_dir().join(format!("sheaf-args-{}.shf", std::process::id()));
    std::fs::write(&script, "(print (args))").unwrap();
    let output = sheaf().arg(&script).args(["one", "two words", "--", "-v", "--"]).output().unwrap();
    std::fs::remove_file(&script).unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.starts_with("['one', 'two words', '-v', '--']"), "{stdout}");
}

#[test]
fn expressions_read_arguments_after_the_separator() {
    let output = sheaf().args(["-c", "(print (args))", "--", "--help"]).output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "['--help']");
    let output = sheaf().args(["-c", "(print (args))"]).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "[]");
}

#[test]
fn user_functions_named_encode_and_decode_still_work() {
    // Encoders and decoders are common in models, and examples/nanogpt
    // defines its own `encode`.
    let source = "(defn encode [s n] (+ (len s) n)) (defn decode [x n] (* x n)) (+ (encode \"abc\" 1) (decode 2 3))";
    assert_eq!(eval(source).unwrap().to_f64(), Some(10.0));
}
