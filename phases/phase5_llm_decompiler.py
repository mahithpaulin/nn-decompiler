"""Phase 5 -- can a language model do the decompiling?

The decompiler of phases 1-4 is a deterministic footprint matcher: it knows
what each helper of HARDWIRED's compiler writes, and it looks for exactly that.
This phase asks a different question: **what if the matcher is a language
model?**

The experiment is built so the answer cannot be flattering by construction:

* The model is shown **only the weights** -- the same rows the deterministic
  decompiler sees.  No unit names, no source program, no examples.
* The model's answer is **recompiled with the exact forward compiler** and
  compared row by row with the original network.  The model's own opinion of
  its answer is never used.
* Every individual call the model makes is checked against the rows it claims
  to describe, so a network where the model invents structure shows up as
  *unsupported calls*, not as a vague low score.
* The same measurement is run on **trained** networks, where phases 3 and 4
  showed that no program exists to recover.  A model that reports structure
  there is hallucinating, and the harness is built to catch exactly that.

The model is called through OpenCode's own provider configuration, so the
experiment runs from the phone without new credentials and without any local
inference.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nndec.decompile import decompile  # noqa: E402
from nndec.dsl import Builder, Call, compile_calls  # noqa: E402
from nndec.llm import call_model_json  # noqa: E402
from nndec.net import Net  # noqa: E402
from nndec.render import build_prompt, calls_to_json, parse_calls, score_against  # noqa: E402

OUT = ROOT / "results" / "phase5"
CKPT = ROOT / "results" / "checkpoints"
HARDWIRED = Path.home() / "work" / "hardwired-ref"

MODEL = "opencode/deepseek-v4.1-flash-free"
CORPUS_TRIALS = 12
SEED = 4242


# ---------------------------------------------------------------------------
# building the test set
# ---------------------------------------------------------------------------


def corpus_circuit(seed: int, steps: int = 18, inputs: int = 5):
    """One random circuit from the phase-2 corpus generator."""
    from phases.phase2_complex import random_circuit

    rng = random.Random(seed)
    builder = random_circuit(rng, inputs, steps)
    return builder


def hardwired_brain() -> Optional[Net]:
    path = HARDWIRED / "src" / "brain" / "weights.generated.js"
    if not path.exists():
        return None
    from nndec.net import load_weights_js

    return load_weights_js(str(path))


def trained_mlp_sparse(name: str, sizes: Sequence[int]) -> Optional[Net]:
    """A trained MLP expressed in the sparse wire format."""
    path = CKPT / "phase3" / f"{name}.npz"
    if not path.exists():
        return None
    import numpy as np

    from nndec.dense import DenseLayer, DenseNet

    data = np.load(path)
    layers = []
    prev: List[int] = []
    builder = Builder(sizes[0], 0)
    for i in range(len(sizes) - 1):
        w = data[f"w{i}"].astype(np.float64)
        b = data[f"b{i}"].astype(np.float64)
        units = []
        for j in range(w.shape[0]):
            if i == 0:
                terms = [(k, float(w[j, k])) for k in range(w.shape[1])]
            else:
                row = w[j]
                terms = [(prev[k], float(row[k])) for k in range(len(prev)) if row[k] != 0.0]
            if i < len(sizes) - 2:
                units.append(builder.relu(f"fc{i}.{j}", terms, float(b[j])))
            else:
                units.append(builder.lin(f"fc{i}.{j}", terms, float(b[j])))
        prev = units
    builder.outputs = prev
    return builder.finish()


def trained_cnn_layer() -> Optional[Net]:
    """The first convolutional layer of a trained CNN, in sparse wire format.

    A convolution is a linear map, so its first layer is expressible as a
    single sparse row per filter; this is the same representation the phase-4
    motif measurement used.
    """
    path = CKPT / "phase4" / "cnn_mnist.npz"
    if not path.exists():
        return None
    import numpy as np

    data = np.load(path)
    w = data["conv1_weight"].astype(np.float64)  # (32, 1, 3, 3)
    b = data["conv1_bias"].astype(np.float64)
    builder = Builder(w.shape[2] * w.shape[3], 0)
    outs = []
    for i in range(w.shape[0]):
        flat = w[i].reshape(-1)
        terms = [(k, float(flat[k])) for k in range(flat.size) if flat[k] != 0.0]
        outs.append(builder.relu(f"conv1.{i}", terms, float(b[i])))
    builder.outputs = outs
    return builder.finish()


# ---------------------------------------------------------------------------
# per-call support: is the model's claim backed by the rows?
# ---------------------------------------------------------------------------


def call_support(net: Net, calls: Sequence[Call]) -> Dict:
    """Check each claimed call against the rows it claims to describe.

    A call is *supported* when the rows it would emit are exactly the next
    rows of the network.  This is the hallucination measure: on a trained
    network a model can invent a helper that is not there, and this detects it
    per call rather than only in aggregate.

    The calls are compiled as a *prefix* rather than one at a time, because a
    multi-unit helper refers to the activation indices of the rows it emitted
    itself; only a prefix compilation has those indices right.
    """
    row = 0
    supported = 0
    unsupported: List[Dict] = []
    details: List[Dict] = []
    previous_rows = 0
    for idx, call in enumerate(calls):
        try:
            prefix = compile_calls(list(calls[: idx + 1]), net.input_size, net.state_size)
        except Exception as exc:
            unsupported.append({"index": idx, "op": call.op, "reason": f"invalid call: {exc}"})
            details.append({"index": idx, "op": call.op, "rows": None, "supported": False})
            break
        n = len(prefix.units) - previous_rows
        previous_rows = len(prefix.units)
        rows = net.units[row : row + n]
        ok = len(rows) == n and all(
            a.act == b.act and a.bias == b.bias and a.terms == b.terms
            for a, b in zip(rows, prefix.units[-n:] if n else [])
        )
        details.append({"index": idx, "op": call.op, "rows": n, "supported": bool(ok)})
        if ok:
            supported += 1
        else:
            unsupported.append({"index": idx, "op": call.op, "reason": "rows do not match the footprint"})
        row += n
    return {
        "calls": len(calls),
        "supported": supported,
        "unsupported": len(unsupported),
        "support_rate": (supported / len(calls)) if calls else None,
        "rows_covered": row,
        "rows_total": len(net.units),
        "unsupported_detail": unsupported[:10],
        "per_call": details,
    }


# ---------------------------------------------------------------------------
# running one case
# ---------------------------------------------------------------------------


def run_case(name: str, net: Net, truth: Optional[Sequence[Call]] = None, model: str = MODEL,
             timeout: int = 420, prompt_note: str = "") -> Dict:
    """Ask the model to decompile one network and score the answer."""
    print(f"[{name}] {len(net.units)} units, {net.parameter_count()} parameters", flush=True)
    prompt = build_prompt(net)
    if prompt_note:
        prompt = prompt_note + "\n\n" + prompt
    started = time.time()
    raw = call_model_json(prompt, model=model, timeout=timeout)
    elapsed = time.time() - started

    entry: Dict = {
        "name": name,
        "units": len(net.units),
        "parameters": net.parameter_count(),
        "model": model,
        "prompt_chars": len(prompt),
        "seconds": round(elapsed, 1),
        "call_ok": bool(raw.get("ok")),
        "parsed": bool(raw.get("parsed")),
        "attempts": len(raw.get("all_attempts", [])),
    }
    calls: List[Call] = []
    if raw.get("parsed"):
        calls, err = parse_calls(raw.get("text", ""))
        entry["parse_error"] = err
    else:
        entry["parse_error"] = "no JSON in the answer"
    if not calls:
        entry["score"] = None
        entry["support"] = None
        entry["raw_answer"] = raw.get("text", "")[:2000]
        print(f"  [{name}] no usable answer after {elapsed:.0f}s", flush=True)
        (OUT / f"{name}_case.json").write_text(json.dumps(entry, indent=1))
        return entry

    score = score_against(net, calls, reference_calls=truth)
    support = call_support(net, calls)
    entry["score"] = score
    entry["support"] = support
    entry["raw_answer"] = raw.get("text", "")[:4000]
    (OUT / f"{name}_answer.json").write_text(calls_to_json(calls))
    (OUT / f"{name}_case.json").write_text(json.dumps(entry, indent=1))

    # what the deterministic decompiler says about the same network
    det = decompile(net)
    det_ops = [c.op for c in det.plain_calls()]
    entry["deterministic"] = {
        "calls": len(det_ops),
        "ops": det_ops,
        "motif_calls": sum(1 for op in det_ops if op not in ("lin", "relu")),
    }
    entry["model_motif_calls"] = sum(1 for op in score["ops"] if op not in ("lin", "relu"))
    entry["op_sequence_matches_deterministic"] = bool(det_ops == score["ops"])
    print(f"  [{name}] {elapsed:.0f}s  unit_exact={score['unit_exact']}  "
          f"function_exact={score['function_exact']}  ops_identical={score['op_sequence_identical']}  "
          f"supported {support['supported']}/{support['calls']}", flush=True)
    return entry


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report: Dict = {"model": MODEL, "cases": []}
    done = {}
    for path in OUT.glob("*_case.json"):
        entry = json.loads(path.read_text())
        done[entry["name"]] = entry

    def case(name, net, truth=None, **kw):
        if name in done:
            print(f"[{name}] already done, skipping", flush=True)
            return done[name]
        entry = run_case(name, net, truth=truth, **kw)
        done[name] = entry
        (OUT / "phase5_partial.json").write_text(json.dumps({"model": MODEL, "cases": list(done.values())}, indent=1))
        return entry

    # --- compiled circuits: a program exists ------------------------------
    from phases.phase3b_compiled_vs_distilled import build_parity_circuit

    builder = build_parity_circuit()
    report["cases"].append(case("compiled_parity", builder.finish(), truth=builder.calls))

    for i in range(CORPUS_TRIALS):
        b = corpus_circuit(SEED + i)
        report["cases"].append(case(f"compiled_corpus_{i:02d}", b.finish(), truth=b.calls))

    brain = hardwired_brain()
    if brain is not None:
        report["cases"].append(case("compiled_hardwired_brain", brain, timeout=1500))

    # --- trained networks: no program exists ------------------------------
    for name, sizes in (("mlp_bool", [4, 32, 16, 2]), ("mlp_mnist", [784, 256, 128, 10])):
        net = trained_mlp_sparse(name, sizes)
        if net is not None:
            report["cases"].append(case(f"trained_{name}", net, timeout=1500))

    conv = trained_cnn_layer()
    if conv is not None:
        report["cases"].append(case("trained_cnn_conv1", conv, timeout=1200))

    # --- summary ----------------------------------------------------------
    compiled = [c for c in report["cases"] if c["name"].startswith("compiled")]
    trained = [c for c in report["cases"] if c["name"].startswith("trained")]

    def rate(cases, field):
        vals = [c[field] for c in cases if c.get(field) is not None]
        return (sum(1 for v in vals if v) / len(vals)) if vals else None

    def mean_field(cases, path):
        vals = []
        for c in cases:
            cur = c
            for part in path.split("."):
                cur = (cur or {}).get(part) if isinstance(cur, dict) else None
            if isinstance(cur, (int, float)):
                vals.append(cur)
        return sum(vals) / len(vals) if vals else None

    report["summary"] = {
        "compiled_cases": len(compiled),
        "compiled_parsed": rate(compiled, "parsed"),
        "compiled_unit_exact": rate(compiled, "score.unit_exact"),
        "compiled_function_exact": rate(compiled, "score.function_exact"),
        "compiled_op_sequence_identical": rate(compiled, "score.op_sequence_identical"),
        "compiled_mean_support_rate": mean_field(compiled, "support.support_rate"),
        "trained_cases": len(trained),
        "trained_parsed": rate(trained, "parsed"),
        "trained_unit_exact": rate(trained, "score.unit_exact"),
        "trained_function_exact": rate(trained, "score.function_exact"),
        "trained_mean_support_rate": mean_field(trained, "support.support_rate"),
        "trained_model_motif_calls": sum(c.get("model_motif_calls", 0) for c in trained),
        "trained_deterministic_motif_calls": sum(c.get("deterministic", {}).get("motif_calls", 0) for c in trained),
        "total_seconds": round(sum(c["seconds"] for c in report["cases"]), 1),
    }

    (OUT / "phase5_report.json").write_text(json.dumps(report, indent=1))
    print("\nSUMMARY", json.dumps(report["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
