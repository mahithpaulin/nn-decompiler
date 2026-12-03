"""Parametric description of the first convolutional layer.

Each filter is described by an oriented band-limited pattern (Gabor):
amplitude, orientation, spatial frequency, phase and envelope widths.
This is a shorter description of the same filters than the raw weights,
and it is what the filters *mean* rather than what they weigh.
"""

GABORS = [
    {'amplitude': -0.39999999999999997, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 5.235987755982988, 'sigma_parallel': 0.65, 'sigma_perp': 1.866666666666667},
    {'amplitude': 0.35, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 2.444395102393195, 'sigma_parallel': 1.3, 'sigma_perp': 1.7333333333333332},
    {'amplitude': 0.19999999999999996, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 2.2207963267948965, 'sigma_parallel': 5.349999999999999, 'sigma_perp': 4.149999999999998},
    {'amplitude': 0.3, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 0.15, 'sigma_parallel': 4.249999999999997, 'sigma_perp': 0.25},
    {'amplitude': 1.55, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 4.785987755982988, 'sigma_parallel': 0.4, 'sigma_perp': 2.5833333333333326},
    {'amplitude': -1.2000000000000004, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 1.6707963267948964, 'sigma_parallel': 0.49999999999999994, 'sigma_perp': 0.9500000000000002},
    {'amplitude': -0.3, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 6.059586531581287, 'sigma_parallel': 1.1, 'sigma_perp': 1.6500000000000004},
    {'amplitude': -1.3500000000000003, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 1.6207963267948966, 'sigma_parallel': 0.75, 'sigma_perp': 0.4},
    {'amplitude': -0.8500000000000003, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 1.6207963267948966, 'sigma_parallel': 0.7166666666666666, 'sigma_perp': 1.1166666666666667},
    {'amplitude': 0.35, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 5.185987755982988, 'sigma_parallel': 1.3499999999999999, 'sigma_perp': 4.9},
    {'amplitude': -0.35, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 0.5471975511965975, 'sigma_parallel': 2.0999999999999996, 'sigma_perp': 0.75},
    {'amplitude': -0.9500000000000002, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 1.3471975511965975, 'sigma_parallel': 0.7333333333333336, 'sigma_perp': 0.9},
    {'amplitude': 0.35, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 4.08879020478639, 'sigma_parallel': 2.2166666666666663, 'sigma_perp': 0.65},
    {'amplitude': 0.45, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 5.085987755982988, 'sigma_parallel': 1.5166666666666673, 'sigma_perp': 0.6},
    {'amplitude': 0.6000000000000001, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 1.6707963267948964, 'sigma_parallel': 0.75, 'sigma_perp': 1.4833333333333332},
    {'amplitude': 0.24999999999999997, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 5.735987755982987, 'sigma_parallel': 0.2, 'sigma_perp': 3.6499999999999995},
    {'amplitude': -1.6499999999999997, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 1.4471975511965978, 'sigma_parallel': 0.45, 'sigma_perp': 4.383333333333334},
    {'amplitude': -0.8500000000000002, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 1.5207963267948967, 'sigma_parallel': 0.7166666666666667, 'sigma_perp': 1.116666666666667},
    {'amplitude': -0.9500000000000002, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 4.885987755982988, 'sigma_parallel': 0.6, 'sigma_perp': 3.8166666666666655},
    {'amplitude': -0.35, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 3.5651914291880917, 'sigma_parallel': 1.666666666666666, 'sigma_perp': 2.2666666666666657},
    {'amplitude': 0.3, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 5.235987755982988, 'sigma_parallel': 1.0000000000000002, 'sigma_perp': 2.7833333333333323},
    {'amplitude': 0.5, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 4.46238898038469, 'sigma_parallel': 1.1166666666666667, 'sigma_perp': 1.516666666666667},
    {'amplitude': 0.55, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 2.1943951023931954, 'sigma_parallel': 0.8999999999999999, 'sigma_perp': 1.416666666666667},
    {'amplitude': -0.3, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 1.5707963267948966, 'sigma_parallel': 0.8500000000000001, 'sigma_perp': 2.366666666666666},
    {'amplitude': 1.3, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 1.4471975511965978, 'sigma_parallel': 0.4, 'sigma_perp': 3.4666666666666655},
    {'amplitude': 0.35, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 1.7207963267948965, 'sigma_parallel': 1.25, 'sigma_perp': 3.400000000000001},
    {'amplitude': -1.05, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 4.81238898038469, 'sigma_parallel': 0.75, 'sigma_perp': 0.5},
    {'amplitude': 0.8, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 4.28879020478639, 'sigma_parallel': 0.5, 'sigma_perp': 1.5500000000000003},
    {'amplitude': -1.8000000000000005, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 4.9095865315812866, 'sigma_parallel': 0.7666666666666667, 'sigma_perp': 0.2},
    {'amplitude': 0.15, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': -0.3999999999999999, 'sigma_parallel': 0.2, 'sigma_perp': 4.399999999999995},
    {'amplitude': -1.4500000000000002, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 4.81238898038469, 'sigma_parallel': 0.5, 'sigma_perp': 5.050000000000001},
    {'amplitude': -0.55, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 2.0943951023931953, 'sigma_parallel': 1.8333333333333335, 'sigma_perp': 0.45},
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
