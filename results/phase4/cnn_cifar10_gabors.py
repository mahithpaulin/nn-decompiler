"""Parametric description of the first convolutional layer.

Each filter is described by an oriented band-limited pattern (Gabor):
amplitude, orientation, spatial frequency, phase and envelope widths.
This is a shorter description of the same filters than the raw weights,
and it is what the filters *mean* rather than what they weigh.
"""

GABORS = [
    {'amplitude': -0.05, 'orientation_deg': -33.690067525979785, 'frequency': 0.5150787536377127, 'phase': 0.10000000000000002, 'sigma_parallel': 1.3500000000000005, 'sigma_perp': 1.950000000000001},
    {'amplitude': 0.05, 'orientation_deg': -90.0, 'frequency': 0.42857142857142855, 'phase': -1.0500000000000003, 'sigma_parallel': 1.0500000000000003, 'sigma_perp': 0.7},
    {'amplitude': 0.05, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': -0.44999999999999996, 'sigma_parallel': 1.800000000000001, 'sigma_perp': 0.6499999999999999},
    {'amplitude': -0.05, 'orientation_deg': -71.56505117707799, 'frequency': 0.45175395145262565, 'phase': -1.0500000000000003, 'sigma_parallel': 1.0000000000000002, 'sigma_perp': 0.5499999999999998},
    {'amplitude': -0.35, 'orientation_deg': 180.0, 'frequency': 0.14285714285714285, 'phase': -1.4, 'sigma_parallel': 0.2, 'sigma_perp': 2.449999999999999},
    {'amplitude': 0.05, 'orientation_deg': 180.0, 'frequency': 0.14285714285714285, 'phase': -0.7000000000000001, 'sigma_parallel': 1.6000000000000008, 'sigma_perp': 1.5000000000000007},
    {'amplitude': -0.15, 'orientation_deg': -90.0, 'frequency': 0.2857142857142857, 'phase': -1.1, 'sigma_parallel': 0.5, 'sigma_perp': 2.3499999999999983},
    {'amplitude': 0.0, 'orientation_deg': 180.0, 'frequency': 0.14285714285714285, 'phase': 0.0, 'sigma_parallel': 0.8, 'sigma_perp': 0.8},
    {'amplitude': -0.05, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': -0.8500000000000002, 'sigma_parallel': 1.7000000000000008, 'sigma_perp': 1.900000000000001},
    {'amplitude': 0.2, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': -1.2499999999999998, 'sigma_parallel': 0.25, 'sigma_perp': 2.849999999999997},
    {'amplitude': -0.1, 'orientation_deg': -153.434948822922, 'frequency': 0.31943828249996997, 'phase': -1.0000000000000002, 'sigma_parallel': 0.39999999999999986, 'sigma_perp': 0.9000000000000001},
    {'amplitude': 0.0, 'orientation_deg': -135.0, 'frequency': 0.20203050891044216, 'phase': 0.0, 'sigma_parallel': 0.8, 'sigma_perp': 0.8},
    {'amplitude': 0.0, 'orientation_deg': -45.0, 'frequency': 0.20203050891044216, 'phase': 0.0, 'sigma_parallel': 0.8, 'sigma_perp': 0.8},
    {'amplitude': 0.1, 'orientation_deg': -45.0, 'frequency': 0.20203050891044216, 'phase': 1.0000000000000002, 'sigma_parallel': 1.5500000000000007, 'sigma_perp': 1.1000000000000003},
    {'amplitude': -0.05, 'orientation_deg': -45.0, 'frequency': 0.4040610178208843, 'phase': -0.8000000000000002, 'sigma_parallel': 0.8, 'sigma_perp': 0.8},
    {'amplitude': -0.1, 'orientation_deg': 180.0, 'frequency': 0.14285714285714285, 'phase': -1.2500000000000004, 'sigma_parallel': 1.850000000000001, 'sigma_perp': 1.3500000000000005},
]


def gabor(params, kh, kw):
    import numpy as np
    yy, xx = np.mgrid[0:kh, 0:kw]
    cx, cy = (kw - 1) / 2.0, (kh - 1) / 2.0
    ux = np.cos(np.radians(params['orientation_deg']))
    uy = np.sin(np.radians(params['orientation_deg']))
    u = (xx - cx) * ux + (yy - cy) * uy
    v = -(xx - cx) * uy + (yy - cy) * ux
    env = np.exp(-(u ** 2) / (2 * params['sigma_parallel'] ** 2)
                - (v ** 2) / (2 * params['sigma_perp'] ** 2))
    return params['amplitude'] * env * np.cos(2 * np.pi * params['frequency'] * u + params['phase'])
