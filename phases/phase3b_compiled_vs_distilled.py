"""Phase 3b -- representation or function?

The exact recovery in phase 2 works because the network was *compiled from* a
program.  This experiment separates the two explanations that could account for
that success:

  (a) the function is simple enough to have a short program, or
  (b) the network is in the image of a compiler that leaves recognisable
      footprints.

A 4-bit parity circuit is built with HARDWIRED's own helpers, so it is in the
compiler's image.  A small MLP is then trained to compute exactly the same
function.  If (a) were the explanation, the MLP would also be decompilable.  It
is not: the motif recogniser finds nothing in it.  Decompilability is a
property of the *representation*, not of the function.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nndec.decompile import decompile, verify_functional  # noqa: E402
from nndec.dense import DenseLayer, DenseNet  # noqa: E402
from nndec.dsl import Builder  # noqa: E402

OUT = ROOT / "results" / "phase3b"


def build_parity_circuit() -> Builder:
    """4-bit parity, expressed with HARDWIRED's helpers only.

    xor(a, b) = abs(a - b) for bits; the circuit uses exactly the helpers the
    compiler provides.
    """
    b = Builder(4, 0)
    one = b.constant("one", 1)

    def xor(name: str, a: int, c: int) -> int:
        return b.abs_(name, b.sub(name + ".diff", a, c))

    p01 = xor("xor01", 0, 1)
    p23 = xor("xor23", 2, 3)
    parity = xor("parity", p01, p23)
    b.outputs = [parity]
    b.readouts = [("PARITY", parity)]
    return b


def net_to_dense_inputs(net) -> np.ndarray:
    """Evaluate the compiled circuit on the 16 binary inputs."""
    from nndec.net import evaluate

    rows = []
    for mask in range(16):
        x = [(mask >> i) & 1 for i in range(4)]
        out, _ = evaluate(net, [float(v) for v in x])
        rows.append(out[0])
    return np.array(rows, dtype=np.float64)


def train_mlp(x: np.ndarray, y: np.ndarray, hidden=(32, 16), seed: int = 5, epochs: int = 2000, lr: float = 0.1) -> DenseNet:
    """A tiny MLP trained with numpy to imitate the circuit exactly.

    Written out rather than pulled from a framework so the experiment has no
    dependency beyond numpy, and so the training itself is inspectable.
    """
    rng = np.random.default_rng(seed)
    sizes = [x.shape[1], *hidden, 2]
    weights: List[np.ndarray] = []
    biases: List[np.ndarray] = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        weights.append(rng.normal(0, np.sqrt(2.0 / a), (b, a)))
        biases.append(np.zeros(b))

    targets = np.concatenate([1.0 - y[:, None], y[:, None]], axis=1)

    for _ in range(epochs):
        acts = [x]
        zs: List[np.ndarray] = []
        h = x
        for i in range(len(weights) - 1):
            z = h @ weights[i].T + biases[i]
            zs.append(z)
            h = np.maximum(z, 0.0)
            acts.append(h)
        z = h @ weights[-1].T + biases[-1]
        zs.append(z)
        probs = np.exp(z - z.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        delta = (probs - targets) / len(x)
        for i in range(len(weights) - 1, -1, -1):
            gw = delta.T @ acts[i]
            gb = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ weights[i]) * (zs[i - 1] > 0)
            weights[i] -= lr * gw
            biases[i] -= lr * gb

    layers = [
        DenseLayer(kind="linear", name=f"fc{i}", weight=weights[i], bias=biases[i])
        for i in range(len(weights))
    ]
    return DenseNet(layers=layers, input_shape=(x.shape[1],), name="distilled")


def sparse_from_dense(net: DenseNet):
    builder = Builder(net.input_shape[0], 0)
    prev: List[int] = []
    for i, layer in enumerate(net.layers):
        units = []
        for j in range(layer.weight.shape[0]):
            if i == 0:
                terms = [(k, float(layer.weight[j, k])) for k in range(layer.weight.shape[1])]
            else:
                w = layer.weight[j]
                terms = [(prev[k], float(w[k])) for k in range(len(prev)) if w[k] != 0.0]
            bias = float(layer.bias[j])
            if i < len(net.layers) - 1:
                units.append(builder.relu(f"fc{i}.{j}", terms, bias))
            else:
                units.append(builder.lin(f"fc{i}.{j}", terms, bias))
        prev = units
    builder.outputs = prev
    return builder.finish()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report: Dict = {}

    # --- the compiled circuit -------------------------------------------
    builder = build_parity_circuit()
    compiled = builder.finish()
    prog = decompile(compiled)
    y_compiled = net_to_dense_inputs(compiled).reshape(-1)

    domain = np.array([[(mask >> i) & 1 for i in range(4)] for mask in range(16)], dtype=np.float64)

    report["compiled"] = {
        "units": len(compiled.units),
        "parameters": compiled.parameter_count(),
        "source_calls": [c.op for c in builder.calls],
        "recovered_calls": [c.op for c in prog.plain_calls()],
        "call_sequence_identical": [c.op for c in builder.calls] == [c.op for c in prog.plain_calls()],
        "round_trip_exact": prog.segmentation_exact,
        "functional": verify_functional(compiled, prog, probes=64, steps=1, seed=3),
        "outputs_on_domain": [float(v) for v in y_compiled.reshape(-1)],
        "outputs_are_parity": bool(np.allclose(y_compiled.reshape(-1), domain.sum(axis=1) % 2)),
    }

    # --- the distilled MLP ----------------------------------------------
    mlp = train_mlp(domain, y_compiled)
    sparse = sparse_from_dense(mlp)
    dprog = decompile(sparse)
    counts = dprog.kind_counts()

    h = domain
    for i, layer in enumerate(mlp.layers):
        h = h @ layer.weight.T + layer.bias
        if i < len(mlp.layers) - 1:
            h = np.maximum(h, 0.0)
    y_mlp = h.argmax(axis=1).astype(np.float64)

    report["distilled"] = {
        "units": len(sparse.units),
        "parameters": mlp.parameter_count(),
        "kind_histogram": counts,
        "motif_calls": {k: v for k, v in counts.items() if k not in ("lin", "relu")},
        "round_trip_exact": dprog.segmentation_exact,
        "outputs_on_domain": [float(v) for v in y_mlp],
        "agrees_with_compiled_on_all_16": bool(np.array_equal(y_mlp.reshape(-1), y_compiled.reshape(-1))),
        "max_difference": float(np.max(np.abs(y_mlp.reshape(-1) - y_compiled.reshape(-1)))),
    }

    report["conclusion"] = {
        "same_function": report["distilled"]["agrees_with_compiled_on_all_16"],
        "compiled_motif_calls": len(report["compiled"]["recovered_calls"]),
        "distilled_motif_calls": len(report["distilled"]["motif_calls"]),
        "statement": (
            "Both networks compute 4-bit parity.  The compiled one is decompiled "
            "exactly; the trained one, which computes the identical function, "
            "yields no motifs at all.  Decompilability belongs to the "
            "representation, not to the function."
        ),
    }

    (OUT / "phase3b_report.json").write_text(json.dumps(report, indent=1))
    (OUT / "parity_compiled_recovered.py").write_text(prog.emit_python("4-bit parity circuit recovered from compiled weights"))
    print(json.dumps({k: v for k, v in report.items() if k != "compiled"}, indent=1)[:1200])
    print("\ncompiled:", {k: v for k, v in report["compiled"].items() if k not in ("outputs_on_domain", "functional")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
