"""Dense-network IR: the part of the decompiler that handles ordinary models.

The sparse DAG decompiler in :mod:`nndec.decompile` targets networks produced
by a circuit compiler.  Ordinary models -- an MLP, a CNN -- are dense tensors
with a layer structure.  This module recovers that structure from a trained
checkpoint and emits runnable code plus an exact functional description.

The important difference from the sparse case is stated in the report: for a
trained model the *code* is not unique.  Two checkpoints that differ by a
permutation of hidden units compute the same function but are different code,
so this decompiler produces a canonical representative of the equivalence
class rather than a claim about "the original".
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class DenseLayer:
    kind: str  # 'linear' | 'conv2d' | 'relu' | 'maxpool' | 'flatten' | 'softmax' | 'logsoftmax'
    name: str
    weight: Optional[np.ndarray] = None
    bias: Optional[np.ndarray] = None
    in_channels: int = 0
    out_channels: int = 0
    kernel: Tuple[int, int] = (1, 1)
    stride: Tuple[int, int] = (1, 1)
    padding: Tuple[int, int] = (0, 0)
    meta: Dict = field(default_factory=dict)

    @property
    def parameter_count(self) -> int:
        n = 0
        if self.weight is not None:
            n += int(self.weight.size)
        if self.bias is not None:
            n += int(self.bias.size)
        return n


@dataclass
class DenseNet:
    layers: List[DenseLayer]
    input_shape: Tuple[int, ...]
    name: str = "model"

    def parameter_count(self) -> int:
        return sum(l.parameter_count for l in self.layers)

    def summary(self) -> str:
        lines = [f"{self.name}: input {self.input_shape}, {self.parameter_count()} parameters"]
        for layer in self.layers:
            if layer.kind in ("linear", "conv2d"):
                shape = tuple(layer.weight.shape)
                lines.append(
                    f"  {layer.kind:8s} {layer.name:18s} w{shape} b{tuple(layer.bias.shape) if layer.bias is not None else None}"
                    + (f" k={layer.kernel} s={layer.stride} p={layer.padding}" if layer.kind == "conv2d" else "")
                )
            else:
                lines.append(f"  {layer.kind:8s} {layer.name}")
        return "\n".join(lines)

    def fingerprint(self) -> str:
        """Stable hash of the weights -- identifies the checkpoint, not the function."""
        h = hashlib.sha256()
        for layer in self.layers:
            if layer.weight is not None:
                h.update(np.ascontiguousarray(layer.weight, dtype=np.float32).tobytes())
            if layer.bias is not None:
                h.update(np.ascontiguousarray(layer.bias, dtype=np.float32).tobytes())
        return h.hexdigest()


def load_torch_checkpoint(path: str) -> Tuple[DenseNet, Dict]:
    """Read a torch checkpoint saved by ``torch.save`` and rebuild the layer list.

    Works from the checkpoint's own structure rather than a hard-coded model
    class, so it generalises to any flat sequential MLP or CNN.
    """
    import torch

    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "state_dict" in obj:
        state = obj["state_dict"]
        extra = {k: v for k, v in obj.items() if k != "state_dict"}
    else:
        state = obj
        extra = {}
    if not isinstance(state, dict):
        raise ValueError(f"unsupported checkpoint type {type(state)!r}")

    params = {k: v.detach().cpu().numpy() for k, v in state.items() if hasattr(v, "detach")}
    params = {k: v for k, v in params.items() if v.dtype.kind == "f"}
    return params, extra


def net_from_params(params: Dict[str, np.ndarray], spec: Sequence[dict], input_shape: Tuple[int, ...], name: str = "model") -> DenseNet:
    """Build a :class:`DenseNet` from a parameter dict plus a layer spec.

    ``spec`` entries look like ``{"kind": "conv2d", "prefix": "features.0",
    "kernel": [3, 3], "stride": [1, 1], "padding": [1, 1]}``.
    """
    layers: List[DenseLayer] = []
    for entry in spec:
        kind = entry["kind"]
        prefix = entry.get("prefix", "")
        if kind in ("linear", "conv2d"):
            wkey = f"{prefix}.weight" if prefix else "weight"
            bkey = f"{prefix}.bias" if prefix else "bias"
            if wkey not in params:
                raise KeyError(f"missing {wkey}; have {sorted(params)[:8]}")
            w = params[wkey]
            b = params.get(bkey)
            layer = DenseLayer(
                kind=kind,
                name=prefix or kind,
                weight=w,
                bias=b,
                kernel=tuple(entry.get("kernel", (1, 1))),
                stride=tuple(entry.get("stride", (1, 1))),
                padding=tuple(entry.get("padding", (0, 0))),
            )
            if kind == "conv2d":
                layer.in_channels = int(w.shape[1])
                layer.out_channels = int(w.shape[0])
            layers.append(layer)
        else:
            layers.append(DenseLayer(kind=kind, name=prefix or kind, meta=entry))
    return DenseNet(layers=layers, input_shape=input_shape, name=name)


# ---------------------------------------------------------------------------
# Canonicalisation
# ---------------------------------------------------------------------------


def _row_key(w: np.ndarray, b: Optional[np.ndarray], i: int):
    """A permutation-invariant key for hidden unit i.

    The key depends only on the *content* of the row, never on its position,
    so two checkpoints that differ by a permutation of hidden units produce
    the same sorted order.  The trailing content tuple breaks ties without
    depending on the original index.
    """
    row = w[i]
    norm = float(np.linalg.norm(row))
    bias_val = float(b[i]) if b is not None else 0.0
    j = int(np.argmax(np.abs(row)))
    return (
        round(norm, 9),
        round(bias_val, 9),
        round(float(np.sign(row[j])), 9),
        round(float(row[j]), 9),
        tuple(np.round(row, 9).tolist()),
    )


def canonicalise_linear_layer(net: DenseNet) -> Tuple[DenseNet, Dict]:
    """Put a dense net into a canonical representative of its permutation class.

    Hidden units of a dense layer may be permuted without changing the
    function.  Reordering the units of layer k must be mirrored by
    reordering the columns of layer k+1, otherwise the canonical form is not
    a function invariant.  The last layer is left alone: its row order is the
    order of the outputs, which is part of the function.
    """
    info: Dict = {"permuted_layers": []}
    layers = list(net.layers)
    for idx in range(len(layers) - 1):
        layer = layers[idx]
        nxt = layers[idx + 1]
        if layer.kind != "linear" or nxt.kind != "linear" or layer.weight is None:
            continue
        w = layer.weight
        b = layer.bias
        n_hidden = w.shape[0]
        if n_hidden < 2:
            continue
        order = np.array(sorted(range(n_hidden), key=lambda i: _row_key(w, b, i)), dtype=np.int64)
        if np.array_equal(order, np.arange(n_hidden)):
            continue
        new_w = w[order]
        new_b = b[order] if b is not None else None
        next_w = nxt.weight
        next_b = nxt.bias
        if next_w is not None:
            next_w = next_w[:, order]
        layers[idx] = DenseLayer(
            kind=layer.kind, name=layer.name, weight=new_w, bias=new_b,
            in_channels=layer.in_channels, out_channels=layer.out_channels, meta=dict(layer.meta),
        )
        layers[idx + 1] = DenseLayer(
            kind=nxt.kind, name=nxt.name, weight=next_w, bias=next_b,
            in_channels=nxt.in_channels, out_channels=nxt.out_channels, meta=dict(nxt.meta),
        )
        info["permuted_layers"].append({"layer": layer.name, "order": order.tolist()})
    return DenseNet(layers=layers, input_shape=net.input_shape, name=net.name), info


# ---------------------------------------------------------------------------
# Symbolic probes
# ---------------------------------------------------------------------------


def truth_table(net: DenseNet, forward, domain: Sequence[Sequence[float]], batch: int = 512) -> np.ndarray:
    """Evaluate a model over a finite input domain.

    For a finite domain the table *is* an exact description of the function,
    and it is finite code -- the strongest guarantee available for a trained
    model whose internals carry no designed structure.
    """
    outs = []
    for start in range(0, len(domain), batch):
        chunk = np.asarray(domain[start : start + batch], dtype=np.float32)
        outs.append(forward(chunk))
    return np.concatenate(outs, axis=0)


def emit_numpy_forward(net: DenseNet, variable: str = "x") -> str:
    """Emit a numpy implementation of the model's forward pass.

    The weights are not inlined: the generated module loads them from an .npz
    next to it.  For a CIFAR-sized CNN inlining would produce a 30 MB source
    file, which is a worse artifact than a small program plus its data.
    """
    lines: List[str] = []
    lines.append("import numpy as np")
    lines.append("")
    lines.append("")
    lines.append("def forward(x, W):")
    lines.append("    # x: (N, C, H, W) float32")
    lines.append("    h = x")
    idx = 0
    for layer in net.layers:
        idx += 1
        if layer.kind == "conv2d":
            lines.append(f"    h = _conv2d(h, W['{idx}'], W['{idx}b'], stride={layer.stride}, padding={layer.padding})")
        elif layer.kind == "linear":
            lines.append(f"    h = h @ W['{idx}'].T + W['{idx}b']")
        elif layer.kind == "relu":
            lines.append("    h = np.maximum(h, 0.0)")
        elif layer.kind == "maxpool":
            lines.append(f"    h = _maxpool(h, {layer.meta.get('size', 2)})")
        elif layer.kind == "flatten":
            lines.append("    h = h.reshape(h.shape[0], -1)")
        elif layer.kind == "softmax":
            lines.append("    h = _softmax(h)")
        elif layer.kind == "logsoftmax":
            lines.append("    h = h - np.log(np.exp(h - h.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)) - h.max(axis=1, keepdims=True)")
        else:
            raise ValueError(f"unknown layer kind {layer.kind!r}")
    lines.append("    return h")
    lines.append("")
    lines.append("")
    lines.append("def _conv2d(x, w, b, stride=(1, 1), padding=(0, 0)):")
    lines.append("    # im2col convolution: the decompiled form of the operator")
    lines.append("    n, c, h, wd = x.shape")
    lines.append("    co, ci, kh, kw = w.shape")
    lines.append("    ph, pw = padding")
    lines.append("    sh, sw = stride")
    lines.append("    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))")
    lines.append("    out_h = (h + 2 * ph - kh) // sh + 1")
    lines.append("    out_w = (wd + 2 * pw - kw) // sw + 1")
    lines.append("    cols = np.empty((n, ci * kh * kw, out_h * out_w), dtype=x.dtype)")
    lines.append("    idx = 0")
    lines.append("    for i in range(ci):")
    lines.append("        for a in range(kh):")
    lines.append("            for kk in range(kw):")
    lines.append("                patch = xp[:, i, a:a + (out_h - 1) * sh + 1:sh, kk:kk + (out_w - 1) * sw + 1:sw]")
    lines.append("                cols[:, idx, :] = patch.reshape(n, -1)")
    lines.append("                idx += 1")
    lines.append("    out = np.einsum('oc,ncp->nop', w.reshape(co, -1), cols) + b.reshape(1, -1, 1)")
    lines.append("    return out.reshape(n, co, out_h, out_w)")
    lines.append("")
    lines.append("")
    lines.append("def _maxpool(x, size):")
    lines.append("    n, c, h, w = x.shape")
    lines.append("    x = x[:, :, : h // size * size, : w // size * size]")
    lines.append("    x = x.reshape(n, c, h // size, size, w // size, size).max(axis=(3, 5))")
    lines.append("    return x")
    lines.append("")
    lines.append("")
    lines.append("def _softmax(x):")
    lines.append("    e = np.exp(x - x.max(axis=1, keepdims=True))")
    lines.append("    return e / e.sum(axis=1, keepdims=True)")
    return "\n".join(lines) + "\n"


def save_weights_npz(net: DenseNet, path: str) -> None:
    arrays: Dict[str, np.ndarray] = {}
    idx = 0
    for layer in net.layers:
        idx += 1
        if layer.weight is not None:
            arrays[str(idx)] = layer.weight.astype(np.float32)
            if layer.bias is not None:
                arrays[f"{idx}b"] = layer.bias.astype(np.float32)
    np.savez_compressed(path, **arrays)


def structural_report(net: DenseNet) -> Dict:
    """Machine-readable description of the recovered structure."""
    layers = []
    idx = 0
    for layer in net.layers:
        idx += 1
        entry = {"kind": layer.kind, "name": layer.name, "parameters": layer.parameter_count}
        if layer.weight is not None:
            entry["weight_shape"] = list(layer.weight.shape)
            entry["weight_l2"] = float(np.linalg.norm(layer.weight))
            entry["weight_mean"] = float(layer.weight.mean())
            entry["weight_std"] = float(layer.weight.std())
        if layer.bias is not None:
            entry["bias_mean"] = float(layer.bias.mean())
            entry["bias_std"] = float(layer.bias.std())
        if layer.kind == "conv2d":
            entry["kernel"] = list(layer.kernel)
            entry["stride"] = list(layer.stride)
            entry["padding"] = list(layer.padding)
        layers.append(entry)
    return {
        "name": net.name,
        "input_shape": list(net.input_shape),
        "parameters": net.parameter_count(),
        "fingerprint": net.fingerprint(),
        "layers": layers,
    }
