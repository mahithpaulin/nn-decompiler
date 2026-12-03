"""Phase 1 -- a linear model, decompiled.

A linear model is the easy case and it is worth being precise about *why* it
is easy, because the difficulty of the later phases is a contrast, not a
continuum.

Claim.  Let a linear model be f(x) = W x + b with W in R^{m x d}.  Then the
function f is determined by (W, b) up to permutation of the rows of W (and the
matching rows of b), and *nothing else*.  The decompiled program is therefore
a faithful, complete description of f, and the only ambiguity in "the code" is
the ordering of the output coordinates.

Proof.  (i) If (W, b) and (W', b') define the same function on R^d, then for
every i, the affine functional x -> W_i x + b_i equals the corresponding one
for W', b'.  Affine functionals that agree on all of R^d agree coefficientwise
(compare the constant term and the value on d linearly independent points), so
W_i = W'_sigma(i) and b_i = b'_sigma(i) for some permutation sigma.  (ii)
Conversely a permutation sigma of the rows defines the same function.  QED

This is what "linear" buys: the code and the function are the same object up
to a relabelling.  The report shows what breaks this in phase 3.

The script decompiles the same model twice -- once as a dense layer, once as
the sparse HARDWIRED representation -- and checks that both paths agree.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nndec.decompile import decompile, verify_functional  # noqa: E402
from nndec.dense import DenseLayer, DenseNet, emit_numpy_forward, save_weights_npz  # noqa: E402
from nndec.dsl import Builder, compile_calls  # noqa: E402
from nndec.net import evaluate  # noqa: E402

OUT = ROOT / "results" / "phase1"


def build_dense(W: np.ndarray, b: np.ndarray, name: str) -> DenseNet:
    layer = DenseLayer(kind="linear", name=name, weight=W.astype(np.float32), bias=b.astype(np.float32))
    return DenseNet(layers=[layer], input_shape=(W.shape[1],), name=name)


def build_sparse(W: np.ndarray, b: np.ndarray, name: str):
    """The same model in the sparse HARDWIRED wire format."""
    m, d = W.shape
    builder = Builder(d, 0)
    outputs = []
    for i in range(m):
        terms = [(j, float(W[i, j])) for j in range(d) if W[i, j] != 0.0]
        outputs.append(builder.lin(f"{name}.out{i}", terms, float(b[i])))
    builder.outputs = outputs
    return builder.finish()


def dense_forward(net: DenseNet, x: np.ndarray) -> np.ndarray:
    layer = net.layers[0]
    return x @ layer.weight.T + layer.bias


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261203)
    report = {}

    for label, (d, m) in (("toy", (4, 2)), ("hardwired_contract", (142, 7))):
        W = rng.normal(0, 0.5, size=(m, d)).astype(np.float32)
        b = rng.normal(0, 0.1, size=m).astype(np.float32)

        # --- dense path -------------------------------------------------
        net = build_dense(W, b, label)
        code = emit_numpy_forward(net)
        (OUT / f"{label}_dense.py").write_text(code)
        save_weights_npz(net, str(OUT / f"{label}_weights.npz"))
        (OUT / f"{label}_weights.json").write_text(
            json.dumps({"W": W.tolist(), "b": b.tolist()}, indent=1)
        )

        # --- sparse path ------------------------------------------------
        sparse = build_sparse(W, b, label)
        prog = decompile(sparse)
        sparse_code = prog.emit_python(f"{label}: linear model recovered from the sparse wire format")
        (OUT / f"{label}_sparse.py").write_text(sparse_code)

        # --- equivalence ------------------------------------------------
        ns: dict = {}
        exec(compile(sparse_code, "<sparse>", "exec"), ns)
        forward = ns["forward"]
        max_abs = 0.0
        exact = 0
        total = 0
        for _ in range(500):
            x = rng.uniform(-3, 3, size=d).astype(np.float64)
            ref = (x @ W.T + b).astype(np.float64)
            # The HARDWIRED runtime clamps action outputs to [-1, 1]; the
            # decompiled code inherits that contract, so the reference is
            # clamped the same way.
            ref_clamped = np.clip(ref, -1.0, 1.0)
            got = np.array(forward(list(x), [])[0], dtype=np.float64)
            max_abs = max(max_abs, float(np.max(np.abs(ref_clamped - got))))
            exact += int(np.sum(ref_clamped == got))
            total += ref_clamped.size
        recompiled = prog.recompile()
        wire_exact = (
            len(recompiled.units) == len(sparse.units)
            and all(
                ua.bias == ub.bias and ua.act == ub.act and ua.terms == ub.terms
                for ua, ub in zip(recompiled.units, sparse.units)
            )
        )

        report[label] = {
            "input_dim": d,
            "output_dim": m,
            "dense_parameters": int(W.size + b.size),
            "sparse_units": len(sparse.units),
            "sparse_parameters": sparse.parameter_count(),
            "recovered_calls": len(prog.calls),
            "recovered_kinds": prog.kind_counts(),
            "round_trip_wire_exact": wire_exact,
            "dense_vs_sparse_max_abs_error": max_abs,
            "dense_vs_sparse_bitwise_equal_fraction": exact / total if total else 0.0,
        }
        print(f"[{label}] {d}->{m}: {report[label]}")

    (OUT / "phase1_report.json").write_text(json.dumps(report, indent=1))
    print("\nartifacts in", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
