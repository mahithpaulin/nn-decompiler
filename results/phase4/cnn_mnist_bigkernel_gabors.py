"""Parametric description of the first convolutional layer.

Each filter is described by an oriented band-limited pattern (Gabor):
amplitude, orientation, spatial frequency, phase and envelope widths.
This is a shorter description of the same filters than the raw weights,
and it is what the filters *mean* rather than what they weigh.
"""

GABORS = [
    {'amplitude': 0.09999999999999999, 'orientation_deg': -63.43494882292201, 'frequency': 0.31943828249996997, 'phase': -1.4, 'sigma_parallel': 3.7499999999999956, 'sigma_perp': 2.799999999999997},
    {'amplitude': -0.3, 'orientation_deg': -135.0, 'frequency': 0.20203050891044216, 'phase': 5.385987755982988, 'sigma_parallel': 1.2500000000000002, 'sigma_perp': 2.1944444444444438},
    {'amplitude': 0.15, 'orientation_deg': -26.56505117707799, 'frequency': 0.31943828249996997, 'phase': 1.0, 'sigma_parallel': 0.6, 'sigma_perp': 1.9000000000000001},
    {'amplitude': 0.15, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': 0.6000000000000002, 'sigma_parallel': 3.1999999999999957, 'sigma_perp': 3.0499999999999994},
    {'amplitude': -0.09999999999999998, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': 1.4207963267948966, 'sigma_parallel': 7.800000000000002, 'sigma_perp': 2.7944444444444447},
    {'amplitude': 0.09999999999999999, 'orientation_deg': -135.0, 'frequency': 0.20203050891044216, 'phase': 0.3, 'sigma_parallel': 0.6, 'sigma_perp': 0.9000000000000001},
    {'amplitude': -0.2, 'orientation_deg': -116.56505117707799, 'frequency': 0.31943828249996997, 'phase': -0.9500000000000002, 'sigma_parallel': 0.5, 'sigma_perp': 0.8},
    {'amplitude': 0.0, 'orientation_deg': -108.43494882292202, 'frequency': 0.45175395145262565, 'phase': 0.0, 'sigma_parallel': 0.8, 'sigma_perp': 0.8},
    {'amplitude': -0.09999999999999998, 'orientation_deg': -90.0, 'frequency': 0.2857142857142857, 'phase': 1.3707963267948966, 'sigma_parallel': 3.45, 'sigma_perp': 1.7000000000000002},
    {'amplitude': -0.09999999999999998, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': 1.7207963267948965, 'sigma_parallel': 4.449999999999999, 'sigma_perp': 2.1},
    {'amplitude': -1.8, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': 1.5707963267948966, 'sigma_parallel': 0.4, 'sigma_perp': 4.949999999999999},
    {'amplitude': -0.85, 'orientation_deg': -135.0, 'frequency': 0.20203050891044216, 'phase': 1.5207963267948965, 'sigma_parallel': 0.8500000000000001, 'sigma_perp': 0.4},
    {'amplitude': -2.0000000000000013, 'orientation_deg': 180.0, 'frequency': 0.14285714285714285, 'phase': 1.6207963267948966, 'sigma_parallel': 0.4, 'sigma_perp': 1.3500000000000003},
    {'amplitude': -0.15000000000000002, 'orientation_deg': -18.434948822922014, 'frequency': 0.45175395145262565, 'phase': -0.5499999999999999, 'sigma_parallel': 1.6500000000000008, 'sigma_perp': 0.34999999999999987},
    {'amplitude': -0.19999999999999998, 'orientation_deg': -135.0, 'frequency': 0.20203050891044216, 'phase': 4.562388980384689, 'sigma_parallel': 3.5999999999999974, 'sigma_perp': 1.0499999999999998},
    {'amplitude': -0.09999999999999998, 'orientation_deg': -135.0, 'frequency': 0.20203050891044216, 'phase': 4.562388980384689, 'sigma_parallel': 5.15, 'sigma_perp': 2.2944444444444443},
    {'amplitude': 0.15, 'orientation_deg': 180.0, 'frequency': 0.14285714285714285, 'phase': -1.05, 'sigma_parallel': 0.2, 'sigma_perp': 2.5999999999999983},
    {'amplitude': 0.15, 'orientation_deg': 0.0, 'frequency': 0.14285714285714285, 'phase': 0.6, 'sigma_parallel': 0.9500000000000001, 'sigma_perp': 0.8},
    {'amplitude': -1.25, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': 1.6943951023931954, 'sigma_parallel': 0.39999999999999997, 'sigma_perp': 1.5500000000000003},
    {'amplitude': -0.09999999999999999, 'orientation_deg': -45.0, 'frequency': 0.20203050891044216, 'phase': 1.1, 'sigma_parallel': 3.0999999999999965, 'sigma_perp': 3.9499999999999957},
    {'amplitude': 0.0, 'orientation_deg': -146.30993247402023, 'frequency': 0.5150787536377127, 'phase': 0.0, 'sigma_parallel': 0.8, 'sigma_perp': 0.8},
    {'amplitude': -0.3, 'orientation_deg': 180.0, 'frequency': 0.14285714285714285, 'phase': 5.135987755982988, 'sigma_parallel': 0.9500000000000001, 'sigma_perp': 2.838888888888888},
    {'amplitude': 0.09999999999999998, 'orientation_deg': 180.0, 'frequency': 0.14285714285714285, 'phase': 0.29719755119659763, 'sigma_parallel': 5.999999999999999, 'sigma_perp': 2.1444444444444444},
    {'amplitude': 0.1, 'orientation_deg': 180.0, 'frequency': 0.14285714285714285, 'phase': 0.0, 'sigma_parallel': 0.2, 'sigma_perp': 0.2},
    {'amplitude': 0.15, 'orientation_deg': -135.0, 'frequency': 0.20203050891044216, 'phase': -1.05, 'sigma_parallel': 1.8499999999999994, 'sigma_perp': 3.4499999999999975},
    {'amplitude': -0.19999999999999998, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': 0.7471975511965976, 'sigma_parallel': 2.1999999999999997, 'sigma_perp': 2.488888888888888},
    {'amplitude': -0.09999999999999999, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': 1.1, 'sigma_parallel': 3.449999999999996, 'sigma_perp': 2.549999999999998},
    {'amplitude': 0.15000000000000002, 'orientation_deg': -135.0, 'frequency': 0.20203050891044216, 'phase': -1.3000000000000005, 'sigma_parallel': 1.0500000000000003, 'sigma_perp': 1.2000000000000004},
    {'amplitude': -0.19999999999999998, 'orientation_deg': -90.0, 'frequency': 0.14285714285714285, 'phase': 4.562388980384689, 'sigma_parallel': 1.2499999999999998, 'sigma_perp': 3.138888888888887},
    {'amplitude': 0.09999999999999999, 'orientation_deg': 180.0, 'frequency': 0.14285714285714285, 'phase': -1.5999999999999999, 'sigma_parallel': 1.9500000000000004, 'sigma_perp': 3.0499999999999963},
    {'amplitude': -0.09999999999999999, 'orientation_deg': -71.56505117707799, 'frequency': 0.45175395145262565, 'phase': 0.15000000000000005, 'sigma_parallel': 1.6500000000000001, 'sigma_perp': 2.9999999999999973},
    {'amplitude': -0.15, 'orientation_deg': -63.43494882292201, 'frequency': 0.31943828249996997, 'phase': -0.75, 'sigma_parallel': 0.2, 'sigma_perp': 0.2},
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
