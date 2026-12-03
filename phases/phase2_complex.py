"""Phase 2 -- complex models, and how far the recovery generalises.

Four experiments:

A. *Motif zoo.*  Each helper of the forward compiler is built on its own and
   on its own recogniser.  A motif is recovered when the decompiled program
   contains the same call.

B. *Composite circuit.*  A deliberately tangled circuit of several hundred
   units, built from the DSL, then decompiled and checked for exact program
   recovery and bit-exact re-execution.

C. *Corpus.*  Random circuits are generated from the DSL and decompiled.  The
   question is not "does one big example work" but "does the recogniser work
   on every circuit", which is where a structural recogniser either holds up
   or does not.

D. *Soundness controls.*  Networks that resemble a motif without being one.
   A recogniser that fires on them would claim structure that is not there.
   These must not fire, and the round trip must still be exact.

The upstream HARDWIRED brain itself is decompiled in
``tests/test_decompile_hardwired.py`` and ``tests/test_recovery_vs_source.py``.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nndec.decompile import decompile, verify_functional  # noqa: E402
from nndec.dsl import Builder, Call, calls_equivalent  # noqa: E402
from nndec.net import evaluate  # noqa: E402

OUT = ROOT / "results" / "phase2"


# ---------------------------------------------------------------------------
# A. motif zoo
# ---------------------------------------------------------------------------


def motif_zoo() -> Dict[str, Dict]:
    """Build each helper in isolation and see whether it is recognised."""
    results: Dict[str, Dict] = {}

    def build(fn):
        b = Builder(6, 0)
        one = b.constant("one", 1)
        zero = b.constant("zero", 0)
        b.outputs = [fn(b, one, zero)]
        return b

    def m_lin(b, one, zero):
        return b.lin("lin", [(0, 2.0), (3, -1.5)], 0.25)

    def m_relu(b, one, zero):
        return b.relu("relu", [(0, 2.0), (3, -1.5)], 0.25)

    def m_sub(b, one, zero):
        return b.sub("sub", 0, 3)

    def m_not(b, one, zero):
        return b.not_("not", one, 3)

    def m_and(b, one, zero):
        return b.and_("and", [0, 1, 3])

    def m_max(b, one, zero):
        return b.max_("max", 0, 3)

    def m_abs(b, one, zero):
        return b.abs_("abs", 3)

    def m_clip(b, one, zero):
        return b.clip("clip", 3, -1.0, 1.0)

    def m_ramp(b, one, zero):
        return b.ramp("ramp", 3, 0.25, 0.05)

    def m_gate(b, one, zero):
        return b.gate("gate", 3, 0, 1.0)

    def m_mux(b, one, zero):
        return b.mux("mux", 0, 3, 1, one, 1.0)

    builders = {
        "lin": m_lin,
        "relu": m_relu,
        "sub": m_sub,
        "not": m_not,
        "and": m_and,
        "max": m_max,
        "abs": m_abs,
        "clip": m_clip,
        "ramp": m_ramp,
        "gate": m_gate,
        "mux": m_mux,
    }
    for name, fn in builders.items():
        b = build(fn)
        net = b.finish()
        prog = decompile(net)
        source_ops = [c.op for c in b.calls]
        recovered_ops = [c.op for c in prog.plain_calls()]
        results[name] = {
            "source_ops": source_ops,
            "recovered_ops": recovered_ops,
            "recognised": name in recovered_ops,
            "round_trip_exact": prog.segmentation_exact,
            "units": len(net.units),
        }
    return results


# ---------------------------------------------------------------------------
# C. random circuit corpus
# ---------------------------------------------------------------------------


def random_circuit(rng: random.Random, n_inputs: int, n_steps: int) -> Builder:
    """Build a random circuit out of the forward compiler's helpers."""
    b = Builder(n_inputs, 0)
    one = b.constant("one", 1)
    zero = b.constant("zero", 0)
    pool: List[int] = list(range(n_inputs))
    for step in range(n_steps):
        op = rng.choice(
            ["lin", "relu", "sub", "not", "and", "max", "abs", "clip", "ramp", "gate", "mux", "constant"]
        )
        name = f"n{step}"
        if op == "constant":
            pool.append(b.constant(name, rng.choice([-1.0, 0.0, 0.5, 1.0, 2.0])))
        elif op == "lin":
            k = rng.randint(1, 3)
            terms = [(rng.choice(pool), rng.choice([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0])) for _ in range(k)]
            pool.append(b.lin(name, terms, rng.choice([-1.0, 0.0, 0.25, 1.0])))
        elif op == "relu":
            k = rng.randint(1, 3)
            terms = [(rng.choice(pool), rng.choice([-2.0, -1.0, 0.5, 1.0, 2.0])) for _ in range(k)]
            pool.append(b.relu(name, terms, rng.choice([-1.0, 0.0, 0.5])))
        elif op == "sub":
            pool.append(b.sub(name, rng.choice(pool), rng.choice(pool)))
        elif op == "not":
            pool.append(b.not_(name, one, rng.choice(pool)))
        elif op == "and":
            k = rng.randint(1, 3)
            pool.append(b.and_(name, [rng.choice(pool) for _ in range(k)]))
        elif op == "max":
            pool.append(b.max_(name, rng.choice(pool), rng.choice(pool)))
        elif op == "abs":
            pool.append(b.abs_(name, rng.choice(pool)))
        elif op == "clip":
            lo, hi = rng.choice([(0.0, 1.0), (-1.0, 1.0), (-0.5, 0.5)])
            pool.append(b.clip(name, rng.choice(pool), lo, hi))
        elif op == "ramp":
            pool.append(b.ramp(name, rng.choice(pool), rng.choice([0.0, 0.1, 0.25, 0.5]), rng.choice([0.02, 0.05, 0.1])))
        elif op == "gate":
            pool.append(b.gate(name, rng.choice(pool), rng.choice(pool), rng.choice([1.0, 2.0])))
        elif op == "mux":
            pool.append(b.mux(name, rng.choice(pool), rng.choice(pool), rng.choice(pool), one, rng.choice([1.0, 2.0])))
    b.outputs = [rng.choice(pool) for _ in range(3)]
    return b


def corpus(trials: int = 200, seed: int = 4242) -> Dict:
    rng = random.Random(seed)
    exact_ops = 0
    exact_calls = 0
    equivalent_calls = 0
    wire_exact = 0
    bitwise_exact = 0
    functional_errors: List[float] = []
    op_confusions = Counter()
    total_calls = 0
    for t in range(trials):
        b = random_circuit(rng, n_inputs=rng.randint(3, 8), n_steps=rng.randint(5, 40))
        net = b.finish()
        prog = decompile(net)
        src = b.calls
        rec = prog.plain_calls()
        total_calls += len(src)
        src_ops = [c.op for c in src]
        rec_ops = [c.op for c in rec]
        if src_ops == rec_ops:
            exact_ops += 1
        else:
            for a, c in zip(src_ops, rec_ops):
                if a != c:
                    op_confusions[f"{a}->{c}"] += 1
        if len(src) == len(rec) and all(x.op == y.op and x.args == y.args for x, y in zip(src, rec)):
            exact_calls += 1
        if len(src) == len(rec) and all(calls_equivalent(x, y) for x, y in zip(src, rec)):
            equivalent_calls += 1
        if prog.segmentation_exact:
            wire_exact += 1
        report = verify_functional(net, prog, probes=8, steps=2, seed=t)
        functional_errors.append(report["max_abs_error"])
        if report["max_abs_error"] == 0.0:
            bitwise_exact += 1
    return {
        "trials": trials,
        "total_source_calls": total_calls,
        "op_sequence_identical": exact_ops,
        "call_sequence_identical": exact_calls,
        "call_sequence_equivalent": equivalent_calls,
        "wire_round_trip_exact": wire_exact,
        "bitwise_functional_exact": bitwise_exact,
        "max_functional_error_over_corpus": max(functional_errors) if functional_errors else 0.0,
        "op_confusions": dict(op_confusions),
    }


# ---------------------------------------------------------------------------
# D. soundness controls
# ---------------------------------------------------------------------------


def soundness_controls() -> Dict:
    """Networks that resemble a motif without being one."""
    results: Dict[str, Dict] = {}

    # fake clip: the two relu halves read different signals
    b = Builder(4, 0)
    b.constant("one", 1)
    lo = b.relu("fake.lo", [(0, 1.0)], 0.0)
    hi = b.relu("fake.hi", [(1, 1.0)], -1.0)
    b.outputs = [b.lin("fake", [(lo, 1.0), (hi, -1.0)], 0.0)]
    net = b.finish()
    prog = decompile(net)
    results["fake_clip_different_sources"] = {
        "labelled_clip": any(c.op == "clip" for c in prog.plain_calls()),
        "round_trip_exact": prog.segmentation_exact,
    }

    # fake and: all weights one but the bias is not 1-n
    b = Builder(4, 0)
    b.constant("one", 1)
    b.outputs = [b.relu("fake", [(0, 1.0), (1, 1.0)], -0.5)]
    net = b.finish()
    prog = decompile(net)
    results["fake_and_wrong_bias"] = {
        "labelled_and": any(c.op == "and" for c in prog.plain_calls()),
        "round_trip_exact": prog.segmentation_exact,
    }

    # fake max: the out row points at a third signal
    b = Builder(4, 0)
    b.constant("one", 1)
    diff = b.relu("fake.diff", [(0, 1.0), (1, -1.0)], 0.0)
    b.outputs = [b.lin("fake", [(2, 1.0), (diff, 1.0)], 0.0)]
    net = b.finish()
    prog = decompile(net)
    results["fake_max_wrong_operand"] = {
        "labelled_max": any(c.op == "max" for c in prog.plain_calls()),
        "round_trip_exact": prog.segmentation_exact,
    }

    # fake gate: the two halves use different gates
    b = Builder(4, 0)
    b.constant("one", 1)
    pos = b.relu("fake.+", [(0, 1.0), (1, 1.0)], -1.0)
    neg = b.relu("fake.-", [(0, -1.0), (2, 1.0)], -1.0)
    b.outputs = [b.lin("fake", [(pos, 1.0), (neg, -1.0)], 0.0)]
    net = b.finish()
    prog = decompile(net)
    results["fake_gate_different_gates"] = {
        "labelled_gate": any(c.op == "gate" for c in prog.plain_calls()),
        "round_trip_exact": prog.segmentation_exact,
    }

    # unsupported operator: a weighted sum with three arbitrary coefficients.
    # The helper set has no such operator, so it must stay a generic row.
    b = Builder(4, 0)
    b.constant("one", 1)
    b.outputs = [b.lin("generic", [(0, 1.7), (1, -0.3), (2, 2.2)], 0.4)]
    net = b.finish()
    prog = decompile(net)
    results["unsupported_operator"] = {
        "labelled_as_motif": any(c.op in ("and", "mux", "gate", "clip", "ramp", "abs", "max") for c in prog.plain_calls()),
        "recovered_ops": [c.op for c in prog.plain_calls()],
        "round_trip_exact": prog.segmentation_exact,
        "note": "a three-term weighted sum is not in the helper set; it stays a generic row",
    }
    return results


# ---------------------------------------------------------------------------
# B. composite circuit
# ---------------------------------------------------------------------------


def composite_circuit(seed: int = 99) -> Dict:
    rng = random.Random(seed)
    b = random_circuit(rng, n_inputs=10, n_steps=180)
    net = b.finish()
    prog = decompile(net)
    src = b.calls
    rec = prog.plain_calls()
    report = verify_functional(net, prog, probes=60, steps=3, seed=seed)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "composite_recovered.py").write_text(prog.emit_python("composite circuit recovered from weights"))
    return {
        "units": len(net.units),
        "parameters": net.parameter_count(),
        "source_calls": len(src),
        "recovered_calls": len(rec),
        "call_sequence_identical": len(src) == len(rec) and all(x.op == y.op and x.args == y.args for x, y in zip(src, rec)),
        "source_op_histogram": dict(Counter(c.op for c in src)),
        "recovered_op_histogram": dict(Counter(c.op for c in rec)),
        "functional": report,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {
        "motif_zoo": motif_zoo(),
        "composite": composite_circuit(),
        "corpus": corpus(),
        "soundness": soundness_controls(),
    }
    (OUT / "phase2_report.json").write_text(json.dumps(report, indent=1))

    print("=== A. motif zoo ===")
    for name, r in report["motif_zoo"].items():
        print(f"  {name:10s} recognised={r['recognised']!s:5s} wire_exact={r['round_trip_exact']} src={r['source_ops']} rec={r['recovered_ops']}")
    print("\n=== B. composite ===")
    c = report["composite"]
    print(f"  units={c['units']} params={c['parameters']} calls={c['recovered_calls']} "
          f"sequence_identical={c['call_sequence_identical']} max_err={c['functional']['max_abs_error']}")
    print("\n=== C. corpus ===")
    for k, v in report["corpus"].items():
        print(f"  {k}: {v}")
    print("\n=== D. soundness ===")
    for k, v in report["soundness"].items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
