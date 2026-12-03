import numpy as np


def forward(x, W):
    # x: (N, C, H, W) float32
    h = x
    h = h @ W['1'].T + W['1b']
    h = h @ W['2'].T + W['2b']
    h = h @ W['3'].T + W['3b']
    return h


def _conv2d(x, w, b, stride=(1, 1), padding=(0, 0)):
    # im2col convolution: the decompiled form of the operator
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
                patch = xp[:, i, a:a + (out_h - 1) * sh + 1:sh, kk:kk + (out_w - 1) * sw + 1:sw]
                cols[:, idx, :] = patch.reshape(n, -1)
                idx += 1
    out = np.einsum('oc,ncp->nop', w.reshape(co, -1), cols) + b.reshape(1, -1, 1)
    return out.reshape(n, co, out_h, out_w)


def _maxpool(x, size):
    n, c, h, w = x.shape
    x = x[:, :, : h // size * size, : w // size * size]
    x = x.reshape(n, c, h // size, size, w // size, size).max(axis=(3, 5))
    return x


def _softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)
