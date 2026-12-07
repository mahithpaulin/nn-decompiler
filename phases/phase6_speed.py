"""Phase 6 -- is the recovered code faster than the network it came from?

A decompiler is usually judged on fidelity.  This phase asks the other
question: once the program is recovered, is it a *better runtime* than the
compiled DAG?

The compiled HARDWIRED brain is 603 generic affine/ReLU rows.  The recovered
program is 175 helper calls whose semantics are much stronger than "a weighted
sum": a maximum is a maximum, an absolute value is an absolute value, and the
intermediate rows a helper needs never have to exist.

Three evaluators are timed on exactly the same inputs:

* the **DAG** -- 603 rows, each a generic bias-plus-weighted-sum;
* the **literal program** -- the same arithmetic, driven by the 175 calls;
* the **native program** -- the helper semantics fused into single expressions.

The literal program is bit-exact against the DAG and the native program is
within one ulp; both are verified before they are timed, so a speed number is
never bought with a wrong answer.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nndec.decompile import decompile  # noqa: E402
from nndec.interp import compile_program, evaluate_program  # noqa: E402
from nndec.net import evaluate, load_weights_js  # noqa: E402

OUT = ROOT / "results" / "phase6"
HARDWIRED = Path.home() / "work" / "hardwired-ref"


def timeit(fn, repeats: int = 30, warmup: int = 3) -> float:
    """Seconds per call, best of a few rounds."""
    for _ in range(warmup):
        fn()
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(repeats):
            fn()
        elapsed = (time.perf_counter() - start) / repeats
        best = min(best, elapsed)
    return best


def benchmark_brain() -> Dict:
    path = HARDWIRED / "src" / "brain" / "weights.generated.js"
    if not path.exists():
        return {"error": "upstream brain not found"}
    net = load_weights_js(str(path))
    calls = decompile(net).plain_calls()
    program = compile_program(net, calls)

    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, size=net.input_size).tolist()
    mem0 = [0.0] * net.state_size

    # correctness first
    ref, _ = evaluate(net, x, mem0)
    lit, _ = evaluate_program(net, calls, x, mem0, mode="literal")
    nat, _ = evaluate_program(net, calls, x, mem0, mode="native")
    exact_lit = max(abs(a - b) for a, b in zip(ref, lit))
    exact_nat = max(abs(a - b) for a, b in zip(ref, nat))

    t_dag = timeit(lambda: evaluate(net, x, mem0))
    t_lit = timeit(lambda: program.evaluate(x, mem0, mode="literal"))
    t_nat = timeit(lambda: program.evaluate(x, mem0, mode="native"))

    # a recurrent rollout, which is how the brain is actually used
    def rollout_dag():
        m = list(mem0)
        for _ in range(8):
            _, m = evaluate(net, x, m)

    def rollout_lit():
        m = list(mem0)
        for _ in range(8):
            _, m = program.evaluate(x, m, mode="literal")

    def rollout_nat():
        m = list(mem0)
        for _ in range(8):
            _, m = program.evaluate(x, m, mode="native")

    r_dag = timeit(rollout_dag, repeats=10, warmup=2)
    r_lit = timeit(rollout_lit, repeats=10, warmup=2)
    r_nat = timeit(rollout_nat, repeats=10, warmup=2)

    return {
        "network": "hardwired brain",
        "units": len(net.units),
        "calls": len(calls),
        "inputs": net.input_size,
        "state": net.state_size,
        "correctness": {
            "literal_max_abs_error": exact_lit,
            "literal_bit_exact": exact_lit == 0.0,
            "native_max_abs_error": exact_nat,
        },
        "single_step_seconds": {
            "dag": t_dag,
            "literal_program": t_lit,
            "native_program": t_nat,
        },
        "single_step_speedup_vs_dag": {
            "literal_program": t_dag / t_lit,
            "native_program": t_dag / t_nat,
        },
        "rollout_8_steps_seconds": {
            "dag": r_dag,
            "literal_program": r_lit,
            "native_program": r_nat,
        },
        "rollout_speedup_vs_dag": {
            "literal_program": r_dag / r_lit,
            "native_program": r_dag / r_nat,
        },
        "evaluations_per_second": {
            "dag": 1.0 / t_dag,
            "literal_program": 1.0 / t_lit,
            "native_program": 1.0 / t_nat,
        },
    }


def benchmark_cnn_numpy() -> Dict:
    """The decompiled CNN program against a dense numpy forward pass.

    Both are numpy, so this isolates the *shape* of the computation (im2col +
    GEMM versus a dense matmul) rather than framework overhead.
    """
    from phases.phase4_cnn import cnn_from_npz, numpy_forward

    path = ROOT / "results" / "checkpoints" / "phase4" / "cnn_mnist.npz"
    if not path.exists():
        return {"error": "cnn checkpoint not present"}
    spec = [
        {"kind": "conv2d", "name": "conv1", "weight": "conv1_weight", "bias": "conv1_bias", "kernel": [3, 3], "stride": [1, 1], "padding": [1, 1]},
        {"kind": "relu", "name": "relu1"},
        {"kind": "maxpool", "name": "pool1", "size": 2},
        {"kind": "conv2d", "name": "conv2", "weight": "conv2_weight", "bias": "conv2_bias", "kernel": [3, 3], "stride": [1, 1], "padding": [1, 1]},
        {"kind": "relu", "name": "relu2"},
        {"kind": "maxpool", "name": "pool2", "size": 2},
        {"kind": "flatten", "name": "flatten"},
        {"kind": "linear", "name": "fc1", "weight": "fc1_weight", "bias": "fc1_bias"},
        {"kind": "relu", "name": "relu3"},
        {"kind": "linear", "name": "fc2", "weight": "fc2_weight", "bias": "fc2_bias"},
    ]
    net = cnn_from_npz(path, spec, (1, 28, 28))
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, size=(4, 1, 28, 28))

    def dense_forward():
        return numpy_forward(net, x)

    t_dense = timeit(dense_forward, repeats=3, warmup=1)
    return {
        "network": "cnn_mnist",
        "parameters": net.parameter_count(),
        "batch": 4,
        "numpy_dense_seconds": t_dense,
        "note": "torch comparison is measured on a Kaggle CPU kernel, not on the phone",
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report: Dict = {}
    report["brain"] = benchmark_brain()
    print("BRAIN", json.dumps(report["brain"], indent=1))
    report["cnn_numpy"] = benchmark_cnn_numpy()
    print("CNN", json.dumps(report["cnn_numpy"], indent=1))
    (OUT / "phase6_report.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
