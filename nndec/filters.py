"""Semantic descriptions of convolutional filters.

Two parametric descriptions, with measured residuals, so the claims are
falsifiable:

* **Frequency-contrast (DCT) basis.**  Every filter is expanded in an orthonormal
  2-D DCT basis: the DC term, then the horizontal and vertical frequency
  contrasts at successive frequencies.  For a small kernel this is the natural *meaning* of the
  filter -- "horizontal edge detector", "vertical edge detector", "blob
  detector" -- and it is an exact linear description, so the error as a
  function of the number of retained coefficients is a curve, not a guess.

* **Gabor.**  A band-limited oriented pattern, which is what a first layer
  looks like when it has enough taps to express one.  The orientation and
  frequency are read from the Fourier magnitude; the remaining parameters are
  fitted.  The residual is reported, so a filter that is *not* Gabor-like is
  visible as such instead of being quietly described as one.
"""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np


# ---------------------------------------------------------------------------
# orthonormal frequency-contrast (DCT) basis
# ---------------------------------------------------------------------------


def dct_matrix(n: int) -> np.ndarray:
    """Orthonormal DCT-II matrix of size n."""
    k = np.arange(n)
    d = np.cos(np.pi * (k[None, :] + 0.5) * k[:, None] / n)
    d[0] *= np.sqrt(1.0 / n)
    d[1:] *= np.sqrt(2.0 / n)
    return d


def dct2d(f: np.ndarray) -> np.ndarray:
    """2-D orthonormal DCT of a square filter."""
    d = dct_matrix(f.shape[0])
    return d @ f.astype(np.float64) @ d.T


def dct2d_inverse(c: np.ndarray) -> np.ndarray:
    """Exact inverse of :func:`dct2d`."""
    d = dct_matrix(c.shape[0])
    return d.T @ c @ d


# ---------------------------------------------------------------------------
# interpretable templates
# ---------------------------------------------------------------------------


def edge_templates(k: int) -> Dict[str, np.ndarray]:
    """Local-contrast templates for a k x k filter.

    Each template is a normalised directional difference or a block contrast,
    so the largest projection of a filter onto one of them says what the
    filter responds to.
    """
    one = np.ones(k)
    even = np.zeros(k)
    odd = np.zeros(k)
    # a centred difference where possible, else the first difference
    if k >= 3:
        mid = k // 2
        even[mid] = -1.0
        odd[mid] = 1.0
    else:
        even[0] = -1.0
        odd[-1] = 1.0
    h = np.outer(one, even - odd)
    v = np.outer(even - odd, one)
    d1 = np.outer(even, even) + np.outer(odd, odd)
    d2 = np.outer(even, odd) + np.outer(odd, even)
    t = {
        "horizontal edge": h,
        "vertical edge": v,
        "diagonal edge /": d1,
        "diagonal edge \\": d2,
        "uniform (DC)": np.outer(one, one),
    }
    for name, arr in t.items():
        norm = np.linalg.norm(arr)
        if norm > 0:
            t[name] = arr / norm
    return t


def describe_filter(f: np.ndarray) -> Dict:
    """Semantic description of one filter."""
    k = f.shape[0]
    templates = edge_templates(k)
    projections = {name: float(np.sum(f * t)) for name, t in templates.items()}
    dominant = max(projections, key=lambda name: abs(projections[name]))
    energy = float(np.sum(f**2))

    c = dct2d(f)
    check = dct2d_inverse(c)
    inverse_error = float(np.max(np.abs(check - f)))

    flat = c.reshape(-1)
    order = np.argsort(-np.abs(flat))
    curve = []
    rms = float(np.sqrt(np.mean(c**2))) + 1e-12
    for n in range(1, flat.size + 1):
        recon = np.zeros_like(flat)
        recon[order[:n]] = flat[order[:n]]
        err = float(np.sqrt(np.mean((recon.reshape(c.shape) - c) ** 2)))
        curve.append({"k": n, "rmse": err, "relative_rmse": err / rms})
    top3 = float(np.sum(flat[order[:3]] ** 2) / (energy + 1e-12))

    # residual energy after removing the dominant template
    t = templates[dominant]
    coeff = projections[dominant]
    residual = f - coeff * t
    residual_energy = float(np.sum(residual**2))

    return {
        "filter": f.tolist(),
        "projections": projections,
        "dominant": dominant,
        "dominant_coefficient": coeff,
        "residual_energy_fraction": residual_energy / (energy + 1e-12),
        "dct_inverse_max_error": inverse_error,
        "dct_error_curve": curve,
        "energy_in_top3_dct": top3,
        "energy": energy,
    }


def describe_layer_semantics(filters: np.ndarray) -> Dict:
    """Semantic description of a whole convolutional layer."""
    per_filter = [describe_filter(filters[i]) for i in range(filters.shape[0])]
    counts: Dict[str, int] = {}
    for d in per_filter:
        counts[d["dominant"]] = counts.get(d["dominant"], 0) + 1
    return {
        "filters": len(per_filter),
        "kernel_size": list(filters.shape[1:]),
        "dominant_template_histogram": counts,
        "mean_energy_in_top3_dct": float(np.mean([d["energy_in_top3_dct"] for d in per_filter])),
        "median_energy_in_top3_dct": float(np.median([d["energy_in_top3_dct"] for d in per_filter])),
        "mean_residual_energy_after_dominant": float(np.mean([d["residual_energy_fraction"] for d in per_filter])),
        "max_dct_inverse_error": float(max(d["dct_inverse_max_error"] for d in per_filter)),
        "per_filter": per_filter,
    }


# ---------------------------------------------------------------------------
# Gabor
# ---------------------------------------------------------------------------


def fit_gabor(filter2d: np.ndarray, refine: bool = True) -> Dict:
    """Fit a 2-D Gabor to a filter and report the residual."""
    kh, kw = filter2d.shape
    yy, xx = np.mgrid[0:kh, 0:kw]
    cx, cy = (kw - 1) / 2.0, (kh - 1) / 2.0

    fft = np.fft.fftshift(np.abs(np.fft.fft2(filter2d)))
    peak = np.unravel_index(np.argmax(fft), fft.shape)
    fy = peak[0] - kh // 2
    fx = peak[1] - kw // 2
    if fx == 0 and fy == 0:
        fx, fy = 1, 0
    norm = math.hypot(fx, fy)
    ux, uy = fx / norm, fy / norm
    orientation = float(math.degrees(math.atan2(uy, ux)))
    frequency = float(norm / max(kh, kw))

    flat_fft = fft.reshape(-1)
    peak_ratio = float(flat_fft.max() / (np.median(flat_fft) + 1e-12))
    spectral_concentration = float(np.sort(flat_fft)[-3:].sum() / (flat_fft.sum() + 1e-12))

    def error_for(amp, sx, sy, phase, fr, u1, v1):
        u = (xx - cx) * u1 + (yy - cy) * v1
        v = -(xx - cx) * v1 + (yy - cy) * u1
        env = np.exp(-((u**2) / (2 * sx**2) + (v**2) / (2 * sy**2)))
        g = amp * env * np.cos(2 * math.pi * fr * u + phase)
        return float(np.sqrt(np.mean((g - filter2d) ** 2)))

    best = None
    u1, v1 = ux, uy
    for amp in np.linspace(-3.0, 3.0, 13):
        for sx in np.linspace(0.8, max(3.0, kh / 1.5), 7):
            for sy in np.linspace(0.8, max(3.0, kh / 1.5), 7):
                for phase in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                    err = error_for(amp, sx, sy, phase, frequency, u1, v1)
                    if best is None or err < best["rmse"]:
                        best = {"amplitude": float(amp), "sigma_parallel": float(sx), "sigma_perp": float(sy),
                                "phase": float(phase), "rmse": err}
    if refine:
        for scale in (0.4, 0.15, 0.05):
            for _ in range(4):
                improved = False
                for d_amp in (-scale, 0.0, scale):
                    for d_sx in (-scale, 0.0, scale):
                        for d_sy in (-scale, 0.0, scale):
                            for d_phase in (-scale, 0.0, scale):
                                cand = {
                                    "amplitude": best["amplitude"] + d_amp,
                                    "sigma_parallel": max(0.2, best["sigma_parallel"] + d_sx),
                                    "sigma_perp": max(0.2, best["sigma_perp"] + d_sy),
                                    "phase": best["phase"] + d_phase,
                                }
                                err = error_for(cand["amplitude"], cand["sigma_parallel"], cand["sigma_perp"],
                                                cand["phase"], frequency, u1, v1)
                                if err < best["rmse"]:
                                    best = dict(cand, rmse=err)
                                    improved = True
                if not improved:
                    break

    scale_rms = float(np.sqrt(np.mean(filter2d**2)))
    best["relative_rmse"] = best["rmse"] / (scale_rms + 1e-12)
    best["orientation_deg"] = orientation
    best["frequency_cycles_per_pixel"] = frequency
    best["spectral_peak_ratio"] = peak_ratio
    best["spectral_concentration_top3"] = spectral_concentration
    best["is_band_limited"] = bool(peak_ratio > 4.0 and spectral_concentration > 0.5)
    return best
