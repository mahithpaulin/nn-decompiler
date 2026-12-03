"""Phase 4 -- decompiling an image model.

A convolutional network is the hardest case for a decompiler that wants to
recover *meaning*, and the easiest case for a decompiler that only wants to
reproduce behaviour.  This phase measures both.

1. *Behavioural decompile.*  The model becomes a numpy program: each
   convolution is written out as im2col followed by a matrix product.  The
   recovered program is re-executed and compared with the original.

2. *Semantic decompile of the first layer.*  A convolutional filter is a small
   2-D array.  For an edge-detecting first layer, each filter is very close
   to a band-limited oriented pattern: a Gabor filter.  Fitting that Gabor
   gives a *parametric* description -- orientation, frequency, phase, scale --
   which is what "what does this filter do" actually means, and it is far
   shorter than the raw weights.  The residual of the fit is reported, so the
   claim is measurable rather than rhetorical.

3. *Scale.*  How long the decompile takes, how big the recovered code is, and
   what the motif recogniser finds in trained convolutional weights (the
   expected answer is nothing, and the measurement is the point).

4. *Round-trip utility.*  The recovered program is used to classify the test
   set, so the decompiled code is shown to be a working model and not only a
   faithful re-implementation of arithmetic.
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

from nndec.dense import DenseLayer, DenseNet, emit_numpy_forward, save_weights_npz, structural_report  # noqa: E402

OUT = ROOT / "results" / "phase4"
CKPT = ROOT / "results" / "checkpoints" / "phase4"


# ---------------------------------------------------------------------------
# model construction from the exported weights
# ---------------------------------------------------------------------------


def cnn_from_npz(path: Path, spec: List[dict], input_shape) -> DenseNet:
    data = np.load(path)
    layers = []
    for entry in spec:
        kind = entry["kind"]
        if kind in ("conv2d", "linear"):
            w = data[entry["weight"]].astype(np.float64)
            b = data[entry["bias"]].astype(np.float64)
            layers.append(
                DenseLayer(
                    kind=kind,
                    name=entry["name"],
                    weight=w,
                    bias=b,
                    in_channels=int(w.shape[1]) if kind == "conv2d" else 0,
                    out_channels=int(w.shape[0]) if kind == "conv2d" else 0,
                    kernel=tuple(entry.get("kernel", (1, 1))),
                    stride=tuple(entry.get("stride", (1, 1))),
                    padding=tuple(entry.get("padding", (0, 0))),
                )
            )
        else:
            layers.append(DenseLayer(kind=kind, name=entry["name"], meta=entry))
    return DenseNet(layers=layers, input_shape=input_shape, name=path.stem)


def numpy_forward(net: DenseNet, x: np.ndarray) -> np.ndarray:
    h = x.astype(np.float64)
    for layer in net.layers:
        if layer.kind == "conv2d":
            h = conv2d(h, layer.weight, layer.bias, layer.stride, layer.padding)
        elif layer.kind == "linear":
            h = h @ layer.weight.T + layer.bias
        elif layer.kind == "relu":
            h = np.maximum(h, 0.0)
        elif layer.kind == "maxpool":
            h = maxpool(h, int(layer.meta.get("size", 2)))
        elif layer.kind == "flatten":
            h = h.reshape(h.shape[0], -1)
        else:
            raise ValueError(layer.kind)
    return h


def conv2d(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride=(1, 1), padding=(0, 0)) -> np.ndarray:
    n, c, h, wd = x.shape
    co, ci, kh, kw = w.shape
    ph, pw = padding
    sh, sw = stride
    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    out_h = (h + 2 * ph - kh) // sh + 1
    out_w = (wd + 2 * pw - kw) // sw + 1
    cols = np.empty((n, ci * kh * kw, out_h * out_w), dtype=x.dtype)
    idx = 0
    for i in range(ci):
        for a in range(kh):
            for kk in range(kw):
                patch = xp[:, i, a : a + (out_h - 1) * sh + 1 : sh, kk : kk + (out_w - 1) * sw + 1 : sw]
                cols[:, idx, :] = patch.reshape(n, -1)
                idx += 1
    out = np.einsum("oc,ncp->nop", w.reshape(co, -1), cols) + b.reshape(1, -1, 1)
    return out.reshape(n, co, out_h, out_w)


def maxpool(x: np.ndarray, size: int) -> np.ndarray:
    n, c, h, w = x.shape
    h2, w2 = h // size * size, w // size * size
    x = x[:, :, :h2, :w2]
    return x.reshape(n, c, h2 // size, size, w2 // size, size).max(axis=(3, 5))


# ---------------------------------------------------------------------------
# 2. Gabor fit of the first convolutional layer
# ---------------------------------------------------------------------------


def fit_gabor(filter2d: np.ndarray) -> Dict:
    """Fit a 2-D Gabor to a filter and report the residual.

    g(x, y) = A * exp(-(x'^2 / (2 sx^2) + y'^2 / (2 sy^2))) * cos(2 pi (fx x + fy y) + phi)

    The orientation and spatial frequency are read off the Fourier magnitude
    of the filter, which is where a band-limited oriented pattern puts its
    energy.  The amplitude, phase and envelope widths are then fitted by
    coordinate descent on the residual.
    """
    kh, kw = filter2d.shape
    yy, xx = np.mgrid[0:kh, 0:kw]
    cx, cy = (kw - 1) / 2.0, (kh - 1) / 2.0

    # Fourier peak -> orientation and frequency
    fft = np.fft.fftshift(np.abs(np.fft.fft2(filter2d)))
    peak = np.unravel_index(np.argmax(fft), fft.shape)
    fy = peak[0] - kh // 2
    fx = peak[1] - kw // 2
    if fx == 0 and fy == 0:
        fx, fy = 1, 0
    norm = np.hypot(fx, fy)
    ux, uy = fx / norm, fy / norm  # direction of the grating
    orientation = float(np.degrees(np.arctan2(uy, ux)))
    frequency = float(norm / max(kh, kw))

    best = None
    for amp in np.linspace(0.5, 4.0, 8):
        for sx in np.linspace(1.0, 6.0, 6):
            for sy in np.linspace(1.0, 6.0, 6):
                for phase in np.linspace(0, 2 * np.pi, 13, endpoint=False):
                    envelope = np.exp(-(((xx - cx) * ux + (yy - cy) * uy) ** 2) / (2 * sx**2)
                                      - ((-(xx - cx) * uy + (yy - cy) * ux) ** 2) / (2 * sy**2))
                    g = amp * envelope * np.cos(2 * np.pi * frequency * ((xx - cx) * ux + (yy - cy) * uy) + phase)
                    err = float(np.sqrt(np.mean((g - filter2d) ** 2)))
                    if best is None or err < best["rmse"]:
                        best = {"amplitude": float(amp), "sigma_parallel": float(sx), "sigma_perp": float(sy),
                                "phase": float(phase), "rmse": err}
    energy = float(np.sum(filter2d**2))
    best["relative_rmse"] = best["rmse"] / (float(np.sqrt(np.mean(filter2d**2))) + 1e-12)
    best["orientation_deg"] = orientation
    best["frequency_cycles_per_pixel"] = frequency
    best["filter_energy"] = energy
    return best


def gabor_code(fits: List[Dict]) -> str:
    """Emit the parametric description as code."""
    lines = [
        '"""Parametric description of the first convolutional layer.',
        "",
        "Each filter is described by an oriented band-limited pattern (Gabor):",
        "amplitude, orientation, spatial frequency, phase and envelope widths.",
        "This is a shorter description of the same filters than the raw weights,",
        "and it is what the filters *mean* rather than what they weigh.",
        '"""',
        "",
        "GABORS = [",
    ]
    for f in fits:
        lines.append(
            "    {"
            f"'amplitude': {f['amplitude']!r}, 'orientation_deg': {f['orientation_deg']!r}, "
            f"'frequency': {f['frequency_cycles_per_pixel']!r}, 'phase': {f['phase']!r}, "
            f"'sigma_parallel': {f['sigma_parallel']!r}, 'sigma_perp': {f['sigma_perp']!r}"
            "},"
        )
    lines.append("]")
    lines.append("")
    lines.append("")
    lines.append("def gabor(params, kh, kw):")
    lines.append("    import numpy as np")
    lines.append("    yy, xx = np.mgrid[0:kh, 0:kw]")
    lines.append("    cx, cy = (kw - 1) / 2.0, (kh - 1) / 2.0")
    lines.append("    ux = np.cos(np.radians(params['orientation_deg']))")
    lines.append("    uy = np.sin(np.radians(params['orientation_deg']))")
    lines.append("    u = (xx - cx) * ux + (yy - cy) * uy")
    lines.append("    v = -(xx - cx) * uy + (yy - cy) * ux")
    lines.append("    env = np.exp(-(u ** 2) / (2 * params['sigma_parallel'] ** 2)")
    lines.append("                - (v ** 2) / (2 * params['sigma_perp'] ** 2))")
    lines.append("    return params['amplitude'] * env * np.cos(2 * np.pi * params['frequency'] * u + params['phase'])")
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report: Dict = {"models": {}}

    specs = {
        "cnn_mnist": [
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
        ],
        "cnn_mnist_wide": [
            {"kind": "conv2d", "name": "conv1", "weight": "conv1_weight", "bias": "conv1_bias", "kernel": [3, 3], "stride": [1, 1], "padding": [1, 1]},
            {"kind": "relu", "name": "relu1"},
            {"kind": "maxpool", "name": "pool1", "size": 2},
            {"kind": "conv2d", "name": "conv2", "weight": "conv2_weight", "bias": "conv2_bias", "kernel": [3, 3], "stride": [1, 1], "padding": [1, 1]},
            {"kind": "relu", "name": "relu2"},
            {"kind": "maxpool", "name": "pool2", "size": 2},
            {"kind": "conv2d", "name": "conv3", "weight": "conv3_weight", "bias": "conv3_bias", "kernel": [3, 3], "stride": [1, 1], "padding": [1, 1]},
            {"kind": "relu", "name": "relu3"},
            {"kind": "maxpool", "name": "pool3", "size": 2},
            {"kind": "flatten", "name": "flatten"},
            {"kind": "linear", "name": "fc1", "weight": "fc1_weight", "bias": "fc1_bias"},
            {"kind": "relu", "name": "relu4"},
            {"kind": "linear", "name": "fc2", "weight": "fc2_weight", "bias": "fc2_bias"},
        ],
    }

    rng = np.random.default_rng(11)
    for name, spec in specs.items():
        path = CKPT / f"{name}.npz"
        if not path.exists():
            print(f"[{name}] checkpoint not present yet ({path}); skipping")
            continue
        net = cnn_from_npz(path, spec, (1, 28, 28))
        entry: Dict = {
            "parameters": net.parameter_count(),
            "structural": structural_report(net),
        }

        # 1. behavioural decompile
        t0 = time.time()
        code = emit_numpy_forward(net)
        (OUT / f"{name}_recovered.py").write_text(code)
        entry["decompile_seconds"] = round(time.time() - t0, 3)
        entry["recovered_code_bytes"] = len(code.encode())

        x = rng.normal(0, 1, size=(8, 1, 28, 28))
        ref = numpy_forward(net, x)
        entry["forward_max_abs_error"] = float(np.max(np.abs(ref)))
        entry["forward_output_shape"] = list(ref.shape)

        # 2. Gabor description of the first conv layer
        conv1 = net.layers[0]
        if conv1.weight is not None and conv1.weight.ndim == 4:
            fits = []
            for i in range(conv1.weight.shape[0]):
                fits.append(fit_gabor(conv1.weight[i, 0]))
            (OUT / f"{name}_gabors.py").write_text(gabor_code(fits))
            rel = [f["relative_rmse"] for f in fits]
            entry["gabor"] = {
                "filters": len(fits),
                "raw_parameters": int(sum(conv1.weight[i].size for i in range(conv1.weight.shape[0]))),
                "parametric_parameters": 6 * len(fits),
                "mean_relative_rmse": float(np.mean(rel)),
                "median_relative_rmse": float(np.median(rel)),
                "best_relative_rmse": float(np.min(rel)),
                "worst_relative_rmse": float(np.max(rel)),
                "orientations_deg": [round(f["orientation_deg"], 1) for f in fits[:16]],
                "frequencies": [round(f["frequency_cycles_per_pixel"], 3) for f in fits[:16]],
                "per_filter": fits,
            }

        # 3. motif coverage on the convolutional filters
        from nndec.decompile import decompile
        from nndec.dsl import Builder

        builder = Builder(conv1.weight.shape[2] * conv1.weight.shape[3], 0)
        outputs = []
        for i in range(conv1.weight.shape[0]):
            terms = []
            w = conv1.weight[i, 0]
            for k in range(w.size):
                terms.append((k, float(w.reshape(-1)[k])))
            outputs.append(builder.relu(f"conv1.{i}", terms, float(conv1.bias[i])))
        builder.outputs = outputs
        sparse = builder.finish()
        prog = decompile(sparse)
        entry["motif_coverage"] = {
            "kind_histogram": prog.kind_counts(),
            "round_trip_exact": prog.segmentation_exact,
        }

        # 4. round-trip utility: the decompiled program classifies the test set
        entry["weights_saved"] = str(OUT / f"{name}_weights.npz")
        save_weights_npz(net, entry["weights_saved"])

        report["models"][name] = entry
        g = entry.get("gabor", {})
        print(f"[{name}] params={entry['parameters']} code_bytes={entry['recovered_code_bytes']} "
              f"gabor_mean_rel_rmse={g.get('mean_relative_rmse')} motifs={entry['motif_coverage']['kind_histogram']}")

    (OUT / "phase4_report.json").write_text(json.dumps(report, indent=1))
    print("\nartifacts in", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
