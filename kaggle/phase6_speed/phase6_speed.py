# %% [code]
"""Does the decompiled code beat the framework on CPU?

Phase 6 showed that for a *compiled* network the generated code is much faster
than the generic runtime that shipped it.  This kernel asks the same question
for a *trained* image model, where the honest expectation is the opposite:
torch's CPU convolution is a heavily optimised library call (oneDNN), while a
decompiled numpy program is im2col plus a matrix product written by us.

The kernel therefore measures four things on the same weights and the same
inputs:

* torch inference, float32, batch 1 and batch 64;
* the decompiled program exactly as emitted (float64, ``np.einsum``);
* the same program with the two obvious fixes -- float32 and ``np.matmul``
  instead of ``einsum``;
* the dense numpy equivalent, for reference.

and checks that every variant agrees with torch's predictions.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_DIR = Path("/kaggle/working")
CKPT = Path("/kaggle/working/checkpoints")


class CNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def conv2d(x, w, b, stride=(1, 1), padding=(0, 0)):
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
                patch = xp[:, i, a: a + (out_h - 1) * sh + 1: sh, kk: kk + (out_w - 1) * sw + 1: sw]
                cols[:, idx, :] = patch.reshape(n, -1)
                idx += 1
    out = np.einsum("oc,ncp->nop", w.reshape(co, -1), cols) + b.reshape(1, -1, 1)
    return out.reshape(n, co, out_h, out_w)


def conv2d_matmul(x, w, b, stride=(1, 1), padding=(0, 0)):
    """The same convolution with a BLAS matmul instead of einsum."""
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
                patch = xp[:, i, a: a + (out_h - 1) * sh + 1: sh, kk: kk + (out_w - 1) * sw + 1: sw]
                cols[:, idx, :] = patch.reshape(n, -1)
                idx += 1
    wm = w.reshape(co, -1)
    # a BLAS matmul instead of einsum, on the same layout
    out = np.matmul(wm[None, :, :], cols) + b.reshape(1, -1, 1)
    return out.reshape(n, co, out_h, out_w)


def maxpool(x, size):
    n, c, h, w = x.shape
    h2, w2 = h // size * size, w // size * size
    x = x[:, :, :h2, :w2]
    return x.reshape(n, c, h2 // size, size, w2 // size, size).max(axis=(3, 5))


def numpy_forward(x, layers, conv_impl):
    h = x
    for kind, a, b, stride, padding in layers:
        if kind == "conv":
            h = conv_impl(h, a, b, stride, padding)
        elif kind == "relu":
            h = np.maximum(h, 0.0)
        elif kind == "pool":
            h = maxpool(h, 2)
        elif kind == "flatten":
            h = h.reshape(h.shape[0], -1)
        elif kind == "linear":
            h = h @ a.T + b
    return h


def timeit(fn, repeats, warmup=1):
    for _ in range(warmup):
        fn()
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(repeats):
            fn()
        best = min(best, (time.perf_counter() - t0) / repeats)
    return best


def main():
    print("=== environment ===")
    print("torch", torch.__version__, "threads", torch.get_num_threads())
    device = "cpu"
    # the checkpoint is published in the project repository, so the benchmark
    # runs on exactly the weights the decompiler analysed
    import urllib.request

    url = ("https://raw.githubusercontent.com/mahithpaulin/nn-decompiler/"
           "master/results/checkpoints/phase4/cnn_mnist.npz")
    target = CKPT / "cnn_mnist.npz"
    CKPT.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        print("downloading", url)
        urllib.request.urlretrieve(url, target)
    data = np.load(target)

    model = CNN().to(device)
    with torch.no_grad():
        model.conv1.weight.copy_(torch.from_numpy(data["conv1_weight"]))
        model.conv1.bias.copy_(torch.from_numpy(data["conv1_bias"]))
        model.conv2.weight.copy_(torch.from_numpy(data["conv2_weight"]))
        model.conv2.bias.copy_(torch.from_numpy(data["conv2_bias"]))
        model.fc1.weight.copy_(torch.from_numpy(data["fc1_weight"]))
        model.fc1.bias.copy_(torch.from_numpy(data["fc1_bias"]))
        model.fc2.weight.copy_(torch.from_numpy(data["fc2_weight"]))
        model.fc2.bias.copy_(torch.from_numpy(data["fc2_bias"]))
    model.eval()

    w1 = model.conv1.weight.detach().numpy().astype(np.float64)
    b1 = model.conv1.bias.detach().numpy().astype(np.float64)
    w2 = model.conv2.weight.detach().numpy().astype(np.float64)
    b2 = model.conv2.bias.detach().numpy().astype(np.float64)
    wf1 = model.fc1.weight.detach().numpy().astype(np.float64)
    bf1 = model.fc1.bias.detach().numpy().astype(np.float64)
    wf2 = model.fc2.weight.detach().numpy().astype(np.float64)
    bf2 = model.fc2.bias.detach().numpy().astype(np.float64)
    layers = [
        ("conv", w1, b1, (1, 1), (1, 1)),
        ("relu", None, None, None, None),
        ("pool", None, None, None, None),
        ("conv", w2, b2, (1, 1), (1, 1)),
        ("relu", None, None, None, None),
        ("pool", None, None, None, None),
        ("flatten", None, None, None, None),
        ("linear", wf1, bf1, None, None),
        ("relu", None, None, None, None),
        ("linear", wf2, bf2, None, None),
    ]

    rng = np.random.default_rng(0)
    results = {}
    for batch in (1, 64):
        x32 = rng.normal(0, 1, size=(batch, 1, 28, 28)).astype(np.float32)
        x64 = x32.astype(np.float64)
        xt = torch.from_numpy(x32)

        with torch.no_grad():
            ref = model(xt).numpy()

        out64 = numpy_forward(x64, layers, conv2d)
        out32 = numpy_forward(x32.astype(np.float32), layers, conv2d_matmul)

        t_torch = timeit(lambda: model(xt), 50 if batch == 1 else 20)
        t_einsum64 = timeit(lambda: numpy_forward(x64, layers, conv2d), 20 if batch == 1 else 5)
        t_matmul32 = timeit(lambda: numpy_forward(x32.astype(np.float32), layers, conv2d_matmul), 20 if batch == 1 else 5)

        results[f"batch_{batch}"] = {
            "torch_fp32_seconds": t_torch,
            "numpy_fp64_einsum_seconds": t_einsum64,
            "numpy_fp32_matmul_seconds": t_matmul32,
            "torch_speedup_over_emitted_program": t_einsum64 / t_torch,
            "torch_speedup_over_optimised_program": t_matmul32 / t_torch,
            "optimised_program_speedup_over_emitted": t_einsum64 / t_matmul32,
            "emitted_program_max_abs_error_vs_torch": float(np.max(np.abs(out64 - ref))),
            "optimised_program_max_abs_error_vs_torch": float(np.max(np.abs(out32 - ref))),
            "prediction_agreement_emitted": float(np.mean(out64.argmax(1) == ref.argmax(1))),
            "prediction_agreement_optimised": float(np.mean(out32.argmax(1) == ref.argmax(1))),
            "threads": torch.get_num_threads(),
        }
        print(json.dumps({f"batch_{batch}": results[f"batch_{batch}"]}, indent=1))

    (OUT_DIR / "cpu_speed.json").write_text(json.dumps(results, indent=1))
    print("PHASE6_CPU_SUMMARY " + json.dumps(results))


if __name__ == "__main__":
    main()
