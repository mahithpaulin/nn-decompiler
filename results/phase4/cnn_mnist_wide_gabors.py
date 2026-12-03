"""Parametric description of the first convolutional layer.

Each filter is described by an oriented band-limited pattern (Gabor):
amplitude, orientation, spatial frequency, phase and envelope widths.
This is a shorter description of the same filters than the raw weights,
and it is what the filters *mean* rather than what they weigh.
"""

GABORS = [
    {'amplitude': -2.3499999999999996, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 1.4471975511965978, 'sigma_parallel': 0.39999999999999997, 'sigma_perp': 1.05},
    {'amplitude': 0.8500000000000003, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 1.397197551196598, 'sigma_parallel': 0.5499999999999999, 'sigma_perp': 1.9666666666666666},
    {'amplitude': 0.65, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 1.7207963267948962, 'sigma_parallel': 0.6499999999999998, 'sigma_perp': 6.050000000000002},
    {'amplitude': -0.9500000000000001, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 4.465191429188092, 'sigma_parallel': 0.4, 'sigma_perp': 1.9666666666666675},
    {'amplitude': 0.3, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 2.6943951023931945, 'sigma_parallel': 1.8999999999999997, 'sigma_perp': 1.0000000000000002},
    {'amplitude': 0.24999999999999997, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 6.285987755982989, 'sigma_parallel': 0.2, 'sigma_perp': 0.6},
    {'amplitude': -1.0000000000000002, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 1.4471975511965978, 'sigma_parallel': 0.45, 'sigma_perp': 3.8833333333333315},
    {'amplitude': -0.14999999999999997, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 2.0207963267948963, 'sigma_parallel': 5.100000000000001, 'sigma_perp': 5.750000000000001},
    {'amplitude': -0.7500000000000001, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 4.66238898038469, 'sigma_parallel': 0.7666666666666667, 'sigma_perp': 0.9500000000000001},
    {'amplitude': 0.2, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': -0.10000000000000019, 'sigma_parallel': 3.7499999999999956, 'sigma_perp': 3.1499999999999972},
    {'amplitude': -0.35, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 0.47359877559829877, 'sigma_parallel': 2.2666666666666657, 'sigma_perp': 1.5666666666666669},
    {'amplitude': -0.9000000000000004, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 1.3471975511965977, 'sigma_parallel': 0.5499999999999999, 'sigma_perp': 1.6666666666666663},
    {'amplitude': -0.15, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': -0.44999999999999996, 'sigma_parallel': 3.2999999999999967, 'sigma_perp': 4.349999999999995},
    {'amplitude': 0.35, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 5.01238898038469, 'sigma_parallel': 0.8500000000000001, 'sigma_perp': 2.3499999999999983},
    {'amplitude': -0.4, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 0.7235987755982985, 'sigma_parallel': 0.39999999999999997, 'sigma_perp': 2.4666666666666672},
    {'amplitude': -0.3, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 4.41238898038469, 'sigma_parallel': 1.0000000000000002, 'sigma_perp': 1.9500000000000002},
    {'amplitude': -0.4, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': -0.6000000000000001, 'sigma_parallel': 0.2, 'sigma_perp': 0.2},
    {'amplitude': -1.0000000000000002, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 1.397197551196598, 'sigma_parallel': 0.8166666666666668, 'sigma_perp': 0.5},
    {'amplitude': 0.2, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 0.75, 'sigma_parallel': 3.249999999999996, 'sigma_perp': 1.8499999999999992},
    {'amplitude': 0.2, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': -0.15000000000000002, 'sigma_parallel': 3.899999999999999, 'sigma_perp': 3.5999999999999974},
    {'amplitude': -1.0000000000000002, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 1.5207963267948967, 'sigma_parallel': 0.6, 'sigma_perp': 4.950000000000001},
    {'amplitude': -0.55, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 1.5707963267948966, 'sigma_parallel': 0.85, 'sigma_perp': 5.15},
    {'amplitude': -0.15000000000000002, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': -0.9500000000000002, 'sigma_parallel': 1.5500000000000007, 'sigma_perp': 2.000000000000001},
    {'amplitude': -0.5, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 4.71238898038469, 'sigma_parallel': 0.8, 'sigma_perp': 1.3833333333333335},
    {'amplitude': -0.7000000000000001, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 5.085987755982988, 'sigma_parallel': 0.8666666666666668, 'sigma_perp': 0.6000000000000001},
    {'amplitude': -0.25, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 0.6971975511965974, 'sigma_parallel': 1.6000000000000005, 'sigma_perp': 1.866666666666667},
    {'amplitude': -0.3, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 2.717993877991494, 'sigma_parallel': 1.4000000000000004, 'sigma_perp': 2.2666666666666657},
    {'amplitude': 0.25, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 0.5, 'sigma_parallel': 3.5499999999999967, 'sigma_perp': 0.25},
    {'amplitude': 0.0, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 0.0, 'sigma_parallel': 0.8, 'sigma_perp': 0.8},
    {'amplitude': -0.35, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 3.9887902047863903, 'sigma_parallel': 2.2666666666666657, 'sigma_perp': 0.95},
    {'amplitude': -1.45, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 1.6943951023931954, 'sigma_parallel': 0.45, 'sigma_perp': 4.249999999999999},
    {'amplitude': -0.15, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': -0.25, 'sigma_parallel': 0.25, 'sigma_perp': 5.7999999999999945},
    {'amplitude': 0.15, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': -0.7, 'sigma_parallel': 0.2, 'sigma_perp': 3.249999999999998},
    {'amplitude': -1.35, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 4.588790204786391, 'sigma_parallel': 0.39999999999999997, 'sigma_perp': 3.4999999999999996},
    {'amplitude': -0.25, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 4.08879020478639, 'sigma_parallel': 4.166666666666662, 'sigma_perp': 2.999999999999996},
    {'amplitude': 0.15, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': -0.25, 'sigma_parallel': 0.2, 'sigma_perp': 4.449999999999995},
    {'amplitude': -0.8000000000000002, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 4.6887902047863905, 'sigma_parallel': 0.9166666666666667, 'sigma_perp': 0.4},
    {'amplitude': 0.45, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 5.235987755982988, 'sigma_parallel': 1.8166666666666669, 'sigma_perp': 0.65},
    {'amplitude': 0.35, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 0.7471975511965976, 'sigma_parallel': 2.5166666666666657, 'sigma_perp': 0.45},
    {'amplitude': -0.9500000000000001, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 1.8179938779914941, 'sigma_parallel': 0.25, 'sigma_perp': 5.2500000000000036},
    {'amplitude': -1.4500000000000002, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 1.6943951023931954, 'sigma_parallel': 0.4, 'sigma_perp': 4.416666666666665},
    {'amplitude': -0.14999999999999997, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 4.212388980384689, 'sigma_parallel': 5.600000000000001, 'sigma_perp': 6.983333333333335},
    {'amplitude': 0.8000000000000003, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 4.7623889803846895, 'sigma_parallel': 0.5499999999999999, 'sigma_perp': 3.0499999999999994},
    {'amplitude': 0.7500000000000001, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 1.7707963267948965, 'sigma_parallel': 0.6499999999999997, 'sigma_perp': 4.250000000000002},
    {'amplitude': 0.3, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 4.612388980384689, 'sigma_parallel': 1.05, 'sigma_perp': 4.850000000000001},
    {'amplitude': -0.2, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 0.35000000000000003, 'sigma_parallel': 3.1999999999999975, 'sigma_perp': 0.25},
    {'amplitude': -0.9000000000000001, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 1.9207963267948964, 'sigma_parallel': 0.7666666666666666, 'sigma_perp': 0.3},
    {'amplitude': 0.2, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 0.04999999999999999, 'sigma_parallel': 3.4999999999999996, 'sigma_perp': 0.8500000000000002},
    {'amplitude': 1.0, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 4.935987755982987, 'sigma_parallel': 0.65, 'sigma_perp': 1.0666666666666667},
    {'amplitude': 0.15, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': -0.24999999999999994, 'sigma_parallel': 0.2, 'sigma_perp': 0.9},
    {'amplitude': -0.65, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 1.223598775598299, 'sigma_parallel': 0.3, 'sigma_perp': 5.116666666666667},
    {'amplitude': -0.45, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 4.985987755982988, 'sigma_parallel': 0.9666666666666668, 'sigma_perp': 0.9500000000000003},
    {'amplitude': -0.7000000000000001, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 4.388790204786391, 'sigma_parallel': 0.5, 'sigma_perp': 1.0},
    {'amplitude': -1.2, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 1.4471975511965978, 'sigma_parallel': 0.45, 'sigma_perp': 3.716666666666666},
    {'amplitude': -1.0, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 1.9179938779914942, 'sigma_parallel': 0.39999999999999997, 'sigma_perp': 0.6000000000000001},
    {'amplitude': -0.35, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 5.959586531581288, 'sigma_parallel': 0.8, 'sigma_perp': 1.0500000000000003},
    {'amplitude': -0.15, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': -1.05, 'sigma_parallel': 1.6999999999999997, 'sigma_perp': 1.6999999999999997},
    {'amplitude': 0.5499999999999999, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 4.985987755982988, 'sigma_parallel': 0.6499999999999999, 'sigma_perp': 2.7166666666666663},
    {'amplitude': -0.75, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 4.562388980384689, 'sigma_parallel': 0.4, 'sigma_perp': 2.249999999999999},
    {'amplitude': -2.1500000000000004, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 4.588790204786391, 'sigma_parallel': 0.4, 'sigma_perp': 0.7000000000000002},
    {'amplitude': 0.35, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 5.035987755982988, 'sigma_parallel': 2.249999999999999, 'sigma_perp': 0.6000000000000001},
    {'amplitude': 0.0, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 0.0, 'sigma_parallel': 0.8, 'sigma_perp': 0.8},
    {'amplitude': -0.8000000000000002, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 1.5207963267948967, 'sigma_parallel': 1.0666666666666669, 'sigma_perp': 0.4},
    {'amplitude': -0.35, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': -0.09999999999999999, 'sigma_parallel': 2.383333333333332, 'sigma_perp': 1.05},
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
