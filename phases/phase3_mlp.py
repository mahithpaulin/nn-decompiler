"""Phase 3 -- decompiling a trained MLP.

The sparse circuit decompiler of phase 2 is exact on networks that a circuit
compiler produced.  A trained MLP is a different animal, and this phase is
about the difference rather than about the similarity.  Four things are
measured:

1. *Structural decompile.*  The model becomes runnable code (a numpy forward
   pass) plus a machine-readable description of its structure.  The code is
   exact in the sense that it computes the same function.

2. *The ambiguity that no decompiler can remove.*  A hidden layer's units may
   be permuted without changing the function.  So the trained checkpoint and
   a permuted copy are the same model and different code, and the set of
   checkpoints representing one function contains a permutation group.  The
   script exhibits the permutation, verifies that the function is unchanged,
   shows that the code changed, and shows that a canonical form maps both back
   to the same representative.

3. *Motif coverage.*  The circuit recogniser is run on the trained weights in
   the sparse representation.  A designed circuit yields motifs; a trained
   network should yield almost none.  A recogniser that fires often on random
   weights is not measuring structure, it is measuring coincidence.

4. *Finite-domain recovery.*  When the input domain is finite the function
   has an exact finite description: its truth table.  That table is exact
   code, it is verifiable, and for a small domain it is much shorter than the
   network that produced it.  This is the strongest result available for an
   arbitrary trained model, and it comes from the domain, not from the
   weights.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nndec.decompile import decompile  # noqa: E402
from nndec.dense import DenseLayer, DenseNet, canonicalise_linear_layer, emit_numpy_forward, structural_report  # noqa: E402
from nndec.dsl import Builder  # noqa: E402

OUT = ROOT / "results" / "phase3"
CKPT = ROOT / "results" / "checkpoints" / "phase3"


def mlp_from_npz(path: Path, sizes: List[int]) -> DenseNet:
    data = np.load(path)
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(
            DenseLayer(
                kind="linear",
                name=f"fc{i}",
                weight=data[f"w{i}"].astype(np.float64),
                bias=data[f"b{i}"].astype(np.float64),
            )
        )
    return DenseNet(layers=layers, input_shape=(sizes[0],), name=path.stem)


def numpy_forward(net: DenseNet, x: np.ndarray) -> np.ndarray:
    h = x.astype(np.float64)
    for i, layer in enumerate(net.layers):
        h = h @ layer.weight.T + layer.bias
        if i < len(net.layers) - 1:
            h = np.maximum(h, 0.0)
    return h


# ---------------------------------------------------------------------------
# 2. permutation ambiguity
# ---------------------------------------------------------------------------


def permute_hidden(net: DenseNet, rng: np.random.Generator) -> DenseNet:
    """Permute the hidden units of the first hidden layer.

    Unit i of layer 0 feeds unit perm[i] of layer 1, so the function is
    unchanged while both weight matrices change.
    """
    layers = list(net.layers)
    w0, b0 = layers[0].weight, layers[0].bias
    w1, b1 = layers[1].weight, layers[1].bias
    n_hidden = w0.shape[0]
    perm = rng.permutation(n_hidden)
    new_layers = [
        DenseLayer(kind="linear", name=layers[0].name, weight=w0[perm], bias=b0[perm]),
        DenseLayer(kind="linear", name=layers[1].name, weight=w1[:, perm], bias=b1),
    ]
    new_layers.extend(layers[2:])
    return DenseNet(layers=new_layers, input_shape=net.input_shape, name=net.name + "_permuted")


def permutation_experiment(net: DenseNet, rng: np.random.Generator) -> Dict:
    permuted = permute_hidden(net, rng)
    x = rng.normal(0, 1, size=(256, net.input_shape[0]))
    a = numpy_forward(net, x)
    b = numpy_forward(permuted, x)

    changed = [
        abs(float(np.max(np.abs(layers_a.weight - layers_b.weight))))
        for layers_a, layers_b in zip(net.layers, permuted.layers)
    ]

    canon_a, _ = canonicalise_linear_layer(net)
    canon_b, _ = canonicalise_linear_layer(permuted)

    return {
        "function_max_abs_difference": float(np.max(np.abs(a - b))),
        "function_bitwise_identical": bool(np.array_equal(a, b)),
        "function_identical_to_rounding": bool(np.max(np.abs(a - b)) <= 1e-12),
        "note": (
            "The permutation leaves the mathematical function unchanged.  It is not "
            "bitwise identical in floating point because the order of the "
            "accumulation over hidden units changes, so the rounding changes."
        ),
        "max_weight_change_per_layer": changed,
        "weights_changed": bool(max(changed) > 0),
        "canonical_fingerprint_original": canon_a.fingerprint(),
        "canonical_fingerprint_permuted": canon_b.fingerprint(),
        "canonical_forms_identical": canon_a.fingerprint() == canon_b.fingerprint(),
        "raw_fingerprint_original": net.fingerprint(),
        "raw_fingerprint_permuted": permuted.fingerprint(),
        "raw_fingerprints_differ": net.fingerprint() != permuted.fingerprint(),
        "hidden_units": int(net.layers[0].weight.shape[0]),
        "equivalence_class_size_at_least": int(math.factorial(int(net.layers[0].weight.shape[0]))),
    }


# ---------------------------------------------------------------------------
# 3. motif coverage on trained weights
# ---------------------------------------------------------------------------


def sparse_from_dense(net: DenseNet) -> "object":
    """Express the MLP in the sparse wire format: one relu row per neuron."""
    d = net.input_shape[0]
    builder = Builder(d, 0)
    outputs = []
    prev_outputs: List[int] = []
    for i, layer in enumerate(net.layers):
        n_out = layer.weight.shape[0]
        units = []
        for j in range(n_out):
            terms = []
            if i == 0:
                terms = [(k, float(layer.weight[j, k])) for k in range(d)]
            else:
                w = layer.weight[j]
                terms = [(prev_outputs[k], float(w[k])) for k in range(len(prev_outputs)) if w[k] != 0.0]
            bias = float(layer.bias[j])
            if i < len(net.layers) - 1:
                units.append(builder.relu(f"fc{i}.{j}", terms, bias))
            else:
                units.append(builder.lin(f"fc{i}.{j}", terms, bias))
        prev_outputs = units
        outputs = units
    builder.outputs = outputs
    return builder.finish()


def motif_coverage(net: DenseNet) -> Dict:
    sparse = sparse_from_dense(net)
    prog = decompile(sparse)
    counts = prog.kind_counts()
    total = sum(counts.values())
    motifs = {k: v for k, v in counts.items() if k not in ("lin", "relu")}
    return {
        "sparse_units": len(sparse.units),
        "recovered_calls": total,
        "kind_histogram": counts,
        "motif_calls": motifs,
        "motif_fraction": (sum(motifs.values()) / total) if total else 0.0,
        "round_trip_exact": prog.segmentation_exact,
    }


# ---------------------------------------------------------------------------
# 4. finite-domain recovery
# ---------------------------------------------------------------------------


def truth_table_recovery(net: DenseNet, domain: np.ndarray) -> Dict:
    outs = numpy_forward(net, domain)
    labels = outs.argmax(axis=1)
    # Exact code: a lookup table.  Emitted as source and re-executed.
    lines = [
        '"""Recovered function -- exact finite-domain description.',
        "",
        "The input domain is finite, so the function is completely described by",
        "its truth table.  This code was generated from the trained weights and",
        "reproduces the network's output on every point of the domain.",
        '"""',
        "",
        "TABLE = {",
    ]
    for row, lab in zip(domain, labels):
        lines.append(f"    ({', '.join(repr(float(v)) for v in row)}): {int(lab)},")
    lines.append("}")
    lines.append("")
    lines.append("")
    lines.append("def forward(x):")
    lines.append("    key = tuple(float(v) for v in x)")
    lines.append("    return TABLE[key]")
    code = "\n".join(lines) + "\n"

    ns: Dict = {}
    exec(compile(code, "<truth_table>", "exec"), ns)
    table_fn = ns["forward"]
    mismatches = 0
    for row, lab in zip(domain, labels):
        got = table_fn(row)
        if int(got) != int(lab):
            mismatches += 1
    net_params = net.parameter_count()
    return {
        "domain_size": int(len(domain)),
        "table_entries": int(len(labels)),
        "code_bytes": len(code.encode()),
        "network_parameters": net_params,
        "mismatches": mismatches,
        "exact": mismatches == 0,
        "compression_vs_parameters": (net_params / len(labels)) if len(labels) else None,
        "code": code,
    }


def null_control(sizes: List[int], trials: int = 20, seed: int = 3) -> Dict:
    """Motif coverage on *random* weights of the same shape.

    Without this, a motif count of zero on trained weights could just mean the
    recogniser never fires on anything of this size.  The null model says what
    coincidence looks like, so the trained-weight number can be read.
    """
    rng = np.random.default_rng(seed)
    fractions = []
    kinds = {}
    for _ in range(trials):
        layers = []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            layers.append(
                DenseLayer(kind="linear", name=f"fc{i}",
                           weight=rng.normal(0, 0.3, (b, a)), bias=rng.normal(0, 0.1, b))
            )
        net = DenseNet(layers=layers, input_shape=(sizes[0],), name="null")
        cov = motif_coverage(net)
        fractions.append(cov["motif_fraction"])
        for k, v in cov["kind_histogram"].items():
            kinds[k] = kinds.get(k, 0) + v
    return {
        "trials": trials,
        "sizes": sizes,
        "mean_motif_fraction": float(np.mean(fractions)),
        "max_motif_fraction": float(np.max(fractions)),
        "kind_histogram_total": kinds,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report: Dict = {"models": {}, "null_control": {}}

    specs = [
        ("mlp_mnist", [784, 256, 128, 10]),
        ("mlp_mnist_small", [784, 64, 10]),
        ("mlp_bool", [4, 32, 16, 2]),
    ]
    rng = np.random.default_rng(7)

    for name, sizes in specs:
        path = CKPT / f"{name}.npz"
        if not path.exists():
            print(f"[{name}] checkpoint not present yet ({path}); skipping")
            continue
        net = mlp_from_npz(path, sizes)
        entry: Dict = {
            "sizes": sizes,
            "parameters": net.parameter_count(),
            "structural": structural_report(net),
        }

        # 1. structural decompile
        code = emit_numpy_forward(net)
        (OUT / f"{name}_recovered.py").write_text(code)
        x = rng.normal(0, 1, size=(64, sizes[0]))
        ref = numpy_forward(net, x)
        entry["structural_code_bytes"] = len(code.encode())

        # 2. permutation ambiguity
        entry["permutation"] = permutation_experiment(net, rng)

        # 3. motif coverage
        entry["motif_coverage"] = motif_coverage(net)

        # 4. finite-domain recovery (only for the boolean model)
        if name == "mlp_bool":
            domain = np.array(list(itertools.product([0.0, 1.0], repeat=4)), dtype=np.float64)
            table = truth_table_recovery(net, domain)
            (OUT / f"{name}_truth_table.py").write_text(table.pop("code"))
            entry["truth_table"] = table

        report["models"][name] = entry
        print(f"[{name}] params={entry['parameters']} "
              f"perm_same_to_rounding={entry['permutation']['function_identical_to_rounding']} "
              f"canonical_same={entry['permutation']['canonical_forms_identical']} "
              f"motifs={entry['motif_coverage']['motif_calls']}")

    for sizes in ([784, 256, 128, 10], [4, 32, 16, 2]):
        null = null_control(sizes)
        report["null_control"][str(sizes)] = null
        print(f"[null] {sizes}: mean_motif_fraction={null['mean_motif_fraction']} "
              f"kinds={null['kind_histogram_total']}")

    (OUT / "phase3_report.json").write_text(json.dumps(report, indent=1))
    print("\nartifacts in", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
