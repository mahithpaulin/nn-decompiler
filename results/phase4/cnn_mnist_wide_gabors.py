"""Parametric description of the first convolutional layer.

Each filter is described by an oriented band-limited pattern (Gabor):
amplitude, orientation, spatial frequency, phase and envelope widths.
This is a shorter description of the same filters than the raw weights,
and it is what the filters *mean* rather than what they weigh.
"""

GABORS = [
    {'amplitude': 0.15, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 0.2, 'sigma_parallel': 5.649999999999993, 'sigma_perp': 0.3},
    {'amplitude': -0.14999999999999997, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 5.3359877559829885, 'sigma_parallel': 6.600000000000003, 'sigma_perp': 3.400000000000002},
    {'amplitude': 0.3, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 6.059586531581287, 'sigma_parallel': 3.6000000000000005, 'sigma_perp': 0.7000000000000002},
    {'amplitude': -1.7000000000000006, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 1.6443951023931953, 'sigma_parallel': 0.7666666666666667, 'sigma_perp': 0.3},
    {'amplitude': 0.3, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 2.8679938779914935, 'sigma_parallel': 1.9499999999999995, 'sigma_perp': 0.9500000000000002},
    {'amplitude': -0.2, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 0.30000000000000016, 'sigma_parallel': 3.1999999999999975, 'sigma_perp': 1.9500000000000002},
    {'amplitude': -0.8000000000000002, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 1.6707963267948964, 'sigma_parallel': 0.6, 'sigma_perp': 1.0},
    {'amplitude': -0.5, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 0.8735987755982987, 'sigma_parallel': 0.35, 'sigma_perp': 1.0500000000000003},
    {'amplitude': 0.45, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 2.3443951023931953, 'sigma_parallel': 0.75, 'sigma_perp': 1.3166666666666669},
    {'amplitude': 0.35, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 4.562388980384689, 'sigma_parallel': 1.3999999999999997, 'sigma_perp': 0.9166666666666669},
    {'amplitude': -0.8, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 4.862388980384689, 'sigma_parallel': 0.65, 'sigma_perp': 1.7333333333333332},
    {'amplitude': 0.15, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 0.09999999999999999, 'sigma_parallel': 3.8999999999999972, 'sigma_perp': 3.699999999999997},
    {'amplitude': -0.95, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 4.959586531581286, 'sigma_parallel': 0.3, 'sigma_perp': 5.783333333333336},
    {'amplitude': -1.2000000000000002, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 1.4471975511965978, 'sigma_parallel': 0.45, 'sigma_perp': 3.366666666666666},
    {'amplitude': -0.25000000000000006, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': -0.39999999999999986, 'sigma_parallel': 0.6000000000000001, 'sigma_perp': 0.2},
    {'amplitude': -0.15000000000000002, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 5.485987755982985, 'sigma_parallel': 1.700000000000001, 'sigma_perp': 2.5000000000000004},
    {'amplitude': -1.1500000000000001, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 4.81238898038469, 'sigma_parallel': 0.5, 'sigma_perp': 2.4666666666666655},
    {'amplitude': -0.8000000000000003, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 4.81238898038469, 'sigma_parallel': 0.7, 'sigma_perp': 0.5499999999999999},
    {'amplitude': -0.65, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 1.2971975511965979, 'sigma_parallel': 0.4, 'sigma_perp': 3.983333333333332},
    {'amplitude': 0.65, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 4.338790204786391, 'sigma_parallel': 0.65, 'sigma_perp': 1.0},
    {'amplitude': -0.65, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 4.612388980384689, 'sigma_parallel': 0.65, 'sigma_perp': 5.200000000000001},
    {'amplitude': -0.75, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 5.085987755982988, 'sigma_parallel': 0.55, 'sigma_perp': 3.033333333333333},
    {'amplitude': 0.3, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 0.9471975511965975, 'sigma_parallel': 1.9000000000000006, 'sigma_perp': 1.2166666666666668},
    {'amplitude': -0.25, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 1.9207963267948966, 'sigma_parallel': 1.0500000000000003, 'sigma_perp': 2.1833333333333327},
    {'amplitude': -1.9000000000000001, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 1.4471975511965978, 'sigma_parallel': 0.39999999999999997, 'sigma_perp': 0.9000000000000001},
    {'amplitude': -0.5, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 1.6707963267948964, 'sigma_parallel': 1.1166666666666667, 'sigma_perp': 5.050000000000001},
    {'amplitude': -0.45, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 2.0943951023931953, 'sigma_parallel': 0.9000000000000001, 'sigma_perp': 1.6833333333333336},
    {'amplitude': -1.2000000000000002, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 1.4471975511965978, 'sigma_parallel': 0.4, 'sigma_perp': 3.7666666666666653},
    {'amplitude': -0.15, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 0.05, 'sigma_parallel': 2.249999999999999, 'sigma_perp': 4.649999999999997},
    {'amplitude': -0.8000000000000002, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 1.6707963267948964, 'sigma_parallel': 0.7666666666666667, 'sigma_perp': 4.950000000000001},
    {'amplitude': -0.15000000000000002, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': -0.30000000000000004, 'sigma_parallel': 1.7500000000000009, 'sigma_perp': 4.05},
    {'amplitude': -0.9000000000000001, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 1.2735987755982987, 'sigma_parallel': 0.4000000000000001, 'sigma_perp': 4.333333333333333},
    {'amplitude': -1.2999999999999998, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 4.835987755982988, 'sigma_parallel': 0.39999999999999997, 'sigma_perp': 0.7500000000000002},
    {'amplitude': -0.15, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': -0.39999999999999997, 'sigma_parallel': 3.999999999999996, 'sigma_perp': 1.05},
    {'amplitude': -0.44999999999999996, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 1.6707963267948966, 'sigma_parallel': 1.1500000000000004, 'sigma_perp': 0.9500000000000004},
    {'amplitude': -0.35, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 5.709586531581287, 'sigma_parallel': 2.5333333333333314, 'sigma_perp': 0.6000000000000001},
    {'amplitude': 0.35, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 4.5123889803846895, 'sigma_parallel': 1.4166666666666663, 'sigma_perp': 1.4500000000000002},
    {'amplitude': -0.8500000000000001, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 1.3471975511965975, 'sigma_parallel': 0.5, 'sigma_perp': 2.066666666666666},
    {'amplitude': -0.9000000000000002, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 4.935987755982988, 'sigma_parallel': 0.5, 'sigma_perp': 3.2833333333333328},
    {'amplitude': 0.35, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 5.185987755982988, 'sigma_parallel': 1.4166666666666665, 'sigma_perp': 0.8500000000000001},
    {'amplitude': -0.55, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 0.9471975511965977, 'sigma_parallel': 0.9500000000000002, 'sigma_perp': 0.35},
    {'amplitude': -0.6000000000000001, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 1.6207963267948964, 'sigma_parallel': 0.75, 'sigma_perp': 0.9666666666666668},
    {'amplitude': -1.3, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 4.465191429188092, 'sigma_parallel': 0.35, 'sigma_perp': 1.55},
    {'amplitude': -1.2000000000000004, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 1.2971975511965976, 'sigma_parallel': 0.4, 'sigma_perp': 1.3666666666666667},
    {'amplitude': -0.25, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 2.794395102393194, 'sigma_parallel': 0.8500000000000002, 'sigma_perp': 1.0000000000000002},
    {'amplitude': -0.19999999999999998, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 4.1887902047863905, 'sigma_parallel': 2.5999999999999983, 'sigma_perp': 3.6666666666666634},
    {'amplitude': 0.35, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 4.462388980384689, 'sigma_parallel': 2.266666666666667, 'sigma_perp': 3.9499999999999975},
    {'amplitude': -1.7500000000000002, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 4.835987755982988, 'sigma_parallel': 0.39999999999999997, 'sigma_perp': 1.3999999999999997},
    {'amplitude': -0.39999999999999997, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': -0.09999999999999999, 'sigma_parallel': 4.55, 'sigma_perp': 0.75},
    {'amplitude': 0.0, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 0.0, 'sigma_parallel': 0.8, 'sigma_perp': 0.8},
    {'amplitude': -0.3, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 4.088790204786391, 'sigma_parallel': 0.9500000000000002, 'sigma_perp': 1.6666666666666665},
    {'amplitude': -0.35, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 4.312388980384689, 'sigma_parallel': 1.45, 'sigma_perp': 0.7666666666666667},
    {'amplitude': -0.34999999999999987, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 2.194395102393195, 'sigma_parallel': 0.6000000000000001, 'sigma_perp': 1.2499999999999998},
    {'amplitude': -0.8000000000000002, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 1.5207963267948965, 'sigma_parallel': 0.6, 'sigma_perp': 5.150000000000001},
    {'amplitude': -0.7500000000000001, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 1.4707963267948967, 'sigma_parallel': 0.6, 'sigma_perp': 3.9499999999999993},
    {'amplitude': -0.9000000000000002, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 4.985987755982988, 'sigma_parallel': 0.45, 'sigma_perp': 1.6166666666666665},
    {'amplitude': -0.45, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 1.7207963267948965, 'sigma_parallel': 0.7000000000000001, 'sigma_perp': 1.3499999999999999},
    {'amplitude': -0.45, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 4.46238898038469, 'sigma_parallel': 1.2500000000000002, 'sigma_perp': 0.45},
    {'amplitude': -0.35, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 1.7207963267948965, 'sigma_parallel': 1.0, 'sigma_perp': 0.95},
    {'amplitude': -0.7500000000000001, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 1.6707963267948964, 'sigma_parallel': 0.6, 'sigma_perp': 2.666666666666666},
    {'amplitude': -1.0, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 1.4971975511965978, 'sigma_parallel': 0.5, 'sigma_perp': 1.4000000000000004},
    {'amplitude': 0.3, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 1.1471975511965975, 'sigma_parallel': 0.9000000000000001, 'sigma_perp': 1.2},
    {'amplitude': 0.35, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 5.285987755982988, 'sigma_parallel': 0.8, 'sigma_perp': 2.866666666666665},
    {'amplitude': -0.2, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 0.6, 'sigma_parallel': 3.5499999999999976, 'sigma_perp': 4.299999999999996},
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
