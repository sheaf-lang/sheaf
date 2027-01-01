#!/usr/bin/env python3
"""
Sheaf benchmark suite.
  --save [PATH]  Save results under the canonical name, or to PATH
  --device     metal (default), cuda
  --runs N     Runs per benchmark (default: 7)
"""

import argparse
from datetime import datetime, timezone
import json
import os
import platform
import re
import statistics
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
REPO = SCRIPT_DIR.parent
BAZEL_SHEAF = REPO / "bazel-bin/sheaf/sheaf"
RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_DEVICE = "metal"
RUNS = 7
MACRO_RUNS = 3


def resolve_sheaf() -> str:
    sheaf = Path(os.environ.get("SHEAF", BAZEL_SHEAF)).expanduser()
    if sheaf.is_file():
        return str(sheaf)
    raise SystemExit(
        f"Sheaf binary not found: {sheaf}\n"
        "Build it with:\n"
        "  bazel build --config=release //sheaf:bin\n"
        "or set SHEAF explicitly."
    )


SHEAF = resolve_sheaf()


def command_output(command: list[str]) -> str | None:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() or result.stderr.strip() or None


def git_identity() -> str | None:
    return os.environ.get("SHEAF_GIT_COMMIT") or command_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"]
    )


def normalised_os() -> str:
    return {"Darwin": "macos", "Linux": "linux"}.get(
        platform.system(), platform.system().lower()
    )


def normalised_arch() -> str:
    return {"arm64": "aarch64", "amd64": "x86_64"}.get(
        platform.machine().lower(), platform.machine().lower()
    )


def result_document(results: dict, args) -> dict:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "git": git_identity(),
        "target": {
            "os": normalised_os(),
            "arch": normalised_arch(),
            "backend": args.device,
        },
        "sheaf": results,
    }


def record_path(document: dict) -> Path:
    target = document["target"]
    commit = document["git"]
    short_commit = commit[:7] if commit else "unknown"
    date = document["timestamp"][:10].replace("-", "")
    return RESULTS_DIR / (
        f"{date}-{target['os']}-{target['arch']}-{target['backend']}-{short_commit}.json"
    )


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


MICRO = [
    ("matmul [128x128]",
     "(let [a (random-normal (random-key 0) [128 128]) b (random-normal (random-key 1) [128 128])] {repeat})",
     "(@ a b)", "@", 50),
    ("matmul [512x512]",
     "(@ (random-normal (random-key 0) [512 512]) (random-normal (random-key 1) [512 512]))",
     None, "@", 1),
    ("matmul [1024x1024]",
     "(@ (random-normal (random-key 0) [1024 1024]) (random-normal (random-key 1) [1024 1024]))",
     None, "@", 1),
    ("gelu [100000]",
     "(gelu (random-normal (random-key 0) [100000]))",
     None, "gelu", 1),
    ("softmax [32x1000]",
     "(softmax (random-normal (random-key 0) [32 1000]))",
     None, "softmax", 1),
    ("softmax [32x50000]",
     "(softmax (random-normal (random-key 0) [32 50000]))",
     None, "softmax", 1),
    ("layer-norm [4x256x768]",
     "(layer-norm (random-normal (random-key 0) [4 256 768]) {:gamma (ones [768]) :beta (zeros [768])} -1)",
     None, "layer-norm", 1),
    ("sum [1000000]",
     "(let [x (random-normal (random-key 0) [1000000])] {repeat})",
     "(sum x)", "sum", 50),
    ("cross-entropy [1x256x50257]",
     "(cross-entropy-loss (random-normal (random-key 0) [1 256 50257]) (random-randint (random-key 1) [1 256] 0 50257))",
     None, "cross-entropy-loss", 1),
    ("value-and-grad [4x512]->[512x512]",
     "((value-and-grad (fn [p] (mean (gelu (+ (@ (random-normal (random-key 0) [4 512]) (get p :W)) (get p :b)))))) {:W (random-normal (random-key 1) [512 512]) :b (zeros [512])})",
     None, None, 1),
]

MACRO = [
  ("GPT-2 124M forward", "bench_forward.shf"),
]

MACRO_SELF_TIMED = [
  ("GPT-2 124M value-and-grad", "bench_vag_sheaf.shf", "per-step"),
  ("buffer cache across VMFB modules", "bench_buffer_cache_shared.shf", "second-module"),
  ("buffer cache [600 tensors]", "bench_buffer_cache_capacity.shf", "per-step"),
]


def parse_duration(s: str) -> float:
    s = s.strip()
    if s.endswith("μs"):
        return float(s[:-2]) / 1000.0
    elif s.endswith("ms"):
        return float(s[:-2])
    elif s.endswith("ns"):
        return float(s[:-2]) / 1_000_000.0
    elif s.endswith("s"):
        return float(s[:-1]) * 1000.0
    raise ValueError(f"unknown duration: {s}")


def build_expr(setup: str, body: str | None, repeat: int) -> str:
    if body is None:
        return setup
    calls = " ".join([body] * repeat)
    return setup.replace("{repeat}", f"(do {calls})")


def run_blame(cmd: list[str], discard_stdout: bool = False) -> str:
    stdout = subprocess.DEVNULL if discard_stdout else subprocess.PIPE
    r = subprocess.run(cmd, stdout=stdout, stderr=subprocess.PIPE, text=True, timeout=600)
    if r.returncode != 0:
        print(f"FAIL: {r.stderr[:200]}", file=sys.stderr)
        sys.exit(1)
    return r.stderr


def parse_wall(stderr: str) -> float:
    m = re.search(r"Profiler:\s+([\d.]+)(ms|s|μs|ns)\s+wall", stderr)
    if not m:
        print(f"No profiler output:\n{stderr[:200]}", file=sys.stderr)
        sys.exit(1)
    return parse_duration(m.group(1) + m.group(2))


def parse_op_self(stderr: str, op: str) -> float:
    for line in stderr.splitlines():
        cols = line.split()
        if len(cols) >= 4 and cols[0] == op:
            return parse_duration(cols[3])
    print(f"Op '{op}' not found in --blame output:\n{stderr}", file=sys.stderr)
    sys.exit(1)


def run_micro_once(expr: str, device: str, op: str | None) -> float:
    stderr = run_blame([SHEAF, "-c", expr, "--device", device, "--blame"])
    return parse_wall(stderr) if op is None else parse_op_self(stderr, op)


def bench_micro(name, setup, body, op, repeat, device, runs) -> float:
    expr = build_expr(setup, body, repeat)
    for _ in range(3):  # warmup: GPU shader cache + JIT dispatch cache
        run_micro_once(expr, device, op)
    times = [run_micro_once(expr, device, op) for _ in range(runs)]
    med = statistics.median(times)
    if repeat > 1:
        med /= repeat
    return med


def bench_macro_one(name: str, script: str, device: str, runs: int) -> float:
    script_path = SCRIPT_DIR / script
    if not script_path.exists():
        return None
    cmd = [SHEAF, str(script_path), "--device", device, "--blame"]
    run_blame(cmd, discard_stdout=True) # warmup
    times = [parse_wall(run_blame(cmd, discard_stdout=True)) for _ in range(runs)]
    return statistics.median(times)


def parse_self_timed_ms(stdout: str, metric: str) -> float:
    match = re.search(rf"{re.escape(metric)}:\s+([\d.]+)\s+ms", stdout)
    if not match:
        print(f"No '{metric}' timing in output:\n{stdout[:300]}", file=sys.stderr)
        sys.exit(1)
    return float(match.group(1))


def bench_self_timed(
    name: str,
    script: str,
    metric: str,
    device: str,
    runs: int,
) -> float:
    script_path = SCRIPT_DIR / script
    if not script_path.exists():
        return None
    cmd = [SHEAF, str(script_path), "--device", device]
    times = []
    for _ in range(runs):
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=600)
        if r.returncode != 0:
            print(f"FAIL: {r.stderr[:200] if r.stderr else 'no stderr'}", file=sys.stderr)
            sys.exit(1)
        times.append(parse_self_timed_ms(r.stdout, metric))
    return statistics.median(times)


def load_baseline(backend: str) -> tuple[dict | None, Path | None]:
    target = {
        "os": normalised_os(),
        "arch": normalised_arch(),
        "backend": backend,
    }
    pattern = f"????????-{target['os']}-{target['arch']}-{backend}-*.json"
    candidates = []
    for path in RESULTS_DIR.glob(pattern):
        try:
            with path.open() as file:
                document = json.load(file)
        except (OSError, json.JSONDecodeError):
            continue
        if (
            document.get("target") == target
            and isinstance(document.get("timestamp"), str)
            and isinstance(document.get("git"), str)
            and isinstance(document.get("sheaf"), dict)
        ):
            candidates.append((document["timestamp"], path.name, document, path))
    if not candidates:
        return None, None
    _, _, document, path = max(candidates)
    return document, path


def print_table(results: dict, baseline_sheaf: dict | None):
    has_baseline = baseline_sheaf and any(baseline_sheaf.get(n) for n in results)

    header = f"{'Benchmark':<42} {'ms':>8}"
    if has_baseline:
        header += f" {'baseline':>8} {'delta':>7}"
    print(f"\n{header}")
    print("-" * len(header))

    fmt = lambda v: f"{v:.3f}" if v else "-"
    for name, ms in results.items():
        line = f"  {name:<40} {fmt(ms):>8}"
        if has_baseline:
            b = baseline_sheaf.get(name)
            line += f" {fmt(b):>8}"
            if ms and b:
                change = (ms - b) / b * 100
                sign = "+" if change > 0 else ""
                line += f" {sign}{change:>5.0f}%"
            else:
                line += f" {'':>7}"
        print(line)


def main():
    parser = argparse.ArgumentParser(description="Sheaf benchmark suite")
    parser.add_argument(
        "--save",
        nargs="?",
        const="",
        metavar="PATH",
        help="Save in benchmarks/results, or overwrite PATH",
    )
    parser.add_argument("--device", default=DEFAULT_DEVICE, choices=["metal", "cuda", "cpu"])
    parser.add_argument("--runs", type=int, default=RUNS)
    args = parser.parse_args()

    iree_compile = os.environ.get("IREE_COMPILE", "default toolchain")
    print(f"Sheaf benchmarks: device={args.device}, {args.runs} runs (median)")
    print(f"  binary: {SHEAF}")
    print(f"  iree-compile: {iree_compile}\n")

    results = {}

    print("Micro:")
    for name, setup, body, op, repeat in MICRO:
        ms = bench_micro(name, setup, body, op, repeat, args.device, args.runs)
        print(f"  {name:<40} {ms:>10.3f} ms", flush=True)
        results[name] = ms

    print("\nMacro:")
    for name, script in MACRO:
        macro_runs = min(args.runs, MACRO_RUNS)
        ms = bench_macro_one(name, script, args.device, macro_runs)
        if ms is not None:
            print(f"  {name:<40} {ms:>10.3f} ms", flush=True)
            results[name] = ms

    print("\nMacro (self-timed):")
    for name, script, metric in MACRO_SELF_TIMED:
        macro_runs = min(args.runs, MACRO_RUNS)
        ms = bench_self_timed(name, script, metric, args.device, macro_runs)
        if ms is not None:
            print(f"  {name:<40} {ms:>10.3f} ms", flush=True)
            results[name] = ms

    baseline, baseline_path = load_baseline(args.device)
    if baseline:
        print_table(results, baseline["sheaf"])
        commit = baseline["git"]
        timestamp = baseline["timestamp"]
        print(f"\nBaseline: {baseline_path.name} ({commit[:7]}, {timestamp})")
    else:
        target = f"{normalised_os()}-{normalised_arch()}-{args.device}"
        print(f"\nNo baseline found for {target}.")

    if args.save is not None:
        document = result_document(results, args)
        output = Path(args.save) if args.save else record_path(document)
        write_json(output, document)
        print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
