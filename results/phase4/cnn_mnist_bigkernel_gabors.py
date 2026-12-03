"""Parametric description of the first convolutional layer.

Each filter is described by an oriented band-limited pattern (Gabor):
amplitude, orientation, spatial frequency, phase and envelope widths.
This is a shorter description of the same filters than the raw weights,
and it is what the filters *mean* rather than what they weigh.
"""

GABORS = [
    {'amplitude': 0.44999999999999996, 'orientation_deg': -63.43494882292201, 'frequency': 0.31943828249996997, 'phase': -1.4500000000000006, 'sigma_parallel': 0.34999999999999987, 'sigma_perp': 0.8500000000000001},
    {'amplitude': -2.45, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': 4.71238898038469, 'sigma_parallel': 0.4, 'sigma_perp': 6.233333333333333},
    {'amplitude': 0.0, 'orientation_deg': -26.56505117707799, 'frequency': 0.31943828249996997, 'phase': 0.0, 'sigma_parallel': 0.8, 'sigma_perp': 0.8},
    {'amplitude': 0.15, 'orientation_deg': -116.56505117707799, 'frequency': 0.31943828249996997, 'phase': 0.1, 'sigma_parallel': 1.3499999999999999, 'sigma_perp': 3.7999999999999963},
    {'amplitude': 0.09999999999999999, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': -1.05, 'sigma_parallel': 3.1499999999999955, 'sigma_perp': 3.199999999999996},
    {'amplitude': 0.0, 'orientation_deg': -135.0, 'frequency': 0.20203050891044216, 'phase': 0.0, 'sigma_parallel': 0.8, 'sigma_perp': 0.8},
    {'amplitude': 0.15, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': -0.24999999999999994, 'sigma_parallel': 1.45, 'sigma_perp': 0.2},
    {'amplitude': -0.09999999999999998, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': 4.112388980384689, 'sigma_parallel': 6.650000000000001, 'sigma_perp': 3.344444444444445},
    {'amplitude': 0.15, 'orientation_deg': -135.0, 'frequency': 0.20203050891044216, 'phase': -0.9, 'sigma_parallel': 0.2, 'sigma_perp': 4.049999999999996},
    {'amplitude': 0.15, 'orientation_deg': -90.0, 'frequency': 0.2857142857142857, 'phase': -0.5499999999999999, 'sigma_parallel': 0.2, 'sigma_perp': 0.5},
    {'amplitude': 0.09999999999999999, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': -0.8, 'sigma_parallel': 4.099999999999995, 'sigma_perp': 3.6999999999999953},
    {'amplitude': -0.14999999999999997, 'orientation_deg': -135.0, 'frequency': 0.20203050891044216, 'phase': 3.191592653589793, 'sigma_parallel': 5.944444444444449, 'sigma_perp': 1.6000000000000005},
    {'amplitude': -1.8, 'orientation_deg': 180.0, 'frequency': 0.14285714285714285, 'phase': 4.71238898038469, 'sigma_parallel': 0.4, 'sigma_perp': 3.144444444444444},
    {'amplitude': -0.15000000000000002, 'orientation_deg': -56.309932474020215, 'frequency': 0.5150787536377127, 'phase': 0.39999999999999997, 'sigma_parallel': 0.25, 'sigma_perp': 0.39999999999999997},
    {'amplitude': -0.15, 'orientation_deg': 180.0, 'frequency': 0.14285714285714285, 'phase': 0.65, 'sigma_parallel': 0.9500000000000001, 'sigma_perp': 0.75},
    {'amplitude': 0.0, 'orientation_deg': -45.0, 'frequency': 0.20203050891044216, 'phase': 0.0, 'sigma_parallel': 0.8, 'sigma_perp': 0.8},
    {'amplitude': -0.09999999999999998, 'orientation_deg': 180.0, 'frequency': 0.14285714285714285, 'phase': 5.3359877559829885, 'sigma_parallel': 2.8000000000000003, 'sigma_perp': 6.444444444444446},
    {'amplitude': 0.15, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': 0.5499999999999999, 'sigma_parallel': 1.0, 'sigma_perp': 2.1999999999999997},
    {'amplitude': 0.15, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': 0.4, 'sigma_parallel': 3.549999999999997, 'sigma_perp': 2.2},
    {'amplitude': 0.15, 'orientation_deg': -135.0, 'frequency': 0.20203050891044216, 'phase': -0.04999999999999995, 'sigma_parallel': 3.2999999999999985, 'sigma_perp': 1.9499999999999995},
    {'amplitude': -0.09999999999999999, 'orientation_deg': -146.30993247402023, 'frequency': 0.5150787536377127, 'phase': 0.04999999999999999, 'sigma_parallel': 3.649999999999996, 'sigma_perp': 1.9500000000000004},
    {'amplitude': -0.09999999999999998, 'orientation_deg': 180.0, 'frequency': 0.14285714285714285, 'phase': 1.1207963267948966, 'sigma_parallel': 7.8000000000000025, 'sigma_perp': 4.688888888888891},
    {'amplitude': -0.09999999999999999, 'orientation_deg': 180.0, 'frequency': 0.14285714285714285, 'phase': -1.0, 'sigma_parallel': 4.399999999999996, 'sigma_perp': 1.8000000000000003},
    {'amplitude': 0.15, 'orientation_deg': -63.43494882292201, 'frequency': 0.31943828249996997, 'phase': -0.75, 'sigma_parallel': 0.6, 'sigma_perp': 0.3},
    {'amplitude': -0.09999999999999998, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': 3.088790204786391, 'sigma_parallel': 8.200000000000006, 'sigma_perp': 3.3},
    {'amplitude': -0.2, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': 0.6971975511965973, 'sigma_parallel': 1.8500000000000008, 'sigma_perp': 1.8944444444444446},
    {'amplitude': -0.09999999999999998, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': 1.5207963267948965, 'sigma_parallel': 6.15, 'sigma_perp': 2.1500000000000004},
    {'amplitude': -0.19999999999999998, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': 3.8387902047863904, 'sigma_parallel': 1.5999999999999999, 'sigma_perp': 1.25},
    {'amplitude': -0.09999999999999998, 'orientation_deg': -135.0, 'frequency': 0.20203050891044216, 'phase': 5.435987755982988, 'sigma_parallel': 3.1999999999999997, 'sigma_perp': 5.15},
    {'amplitude': 0.09999999999999999, 'orientation_deg': 180.0, 'frequency': 0.14285714285714285, 'phase': 0.24999999999999994, 'sigma_parallel': 3.7499999999999956, 'sigma_perp': 2.699999999999997},
    {'amplitude': 0.15, 'orientation_deg': -18.434948822922014, 'frequency': 0.45175395145262565, 'phase': -1.2, 'sigma_parallel': 0.6, 'sigma_perp': 2.799999999999997},
    {'amplitude': 0.15, 'orientation_deg': -135.0, 'frequency': 0.20203050891044216, 'phase': 0.44999999999999996, 'sigma_parallel': 1.9999999999999996, 'sigma_perp': 1.7999999999999996},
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
