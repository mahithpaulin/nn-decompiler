"""Parametric description of the first convolutional layer.

Each filter is described by an oriented band-limited pattern (Gabor):
amplitude, orientation, spatial frequency, phase and envelope widths.
This is a shorter description of the same filters than the raw weights,
and it is what the filters *mean* rather than what they weigh.
"""

GABORS = [
    {'amplitude': 0.5, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 2.899931680236732, 'sigma_parallel': 2.0, 'sigma_perp': 1.0},
    {'amplitude': 0.5, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 4.83321946706122, 'sigma_parallel': 1.0, 'sigma_perp': 1.0},
    {'amplitude': 0.5, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 3.383253626942854, 'sigma_parallel': 2.0, 'sigma_perp': 1.0},
    {'amplitude': 0.5, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 1.933287786824488, 'sigma_parallel': 1.0, 'sigma_perp': 1.0},
    {'amplitude': 0.5, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 2.899931680236732, 'sigma_parallel': 6.0, 'sigma_perp': 1.0},
    {'amplitude': 0.5, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 5.316541413767342, 'sigma_parallel': 1.0, 'sigma_perp': 4.0},
    {'amplitude': 0.5, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 4.349897520355098, 'sigma_parallel': 6.0, 'sigma_perp': 1.0},
    {'amplitude': 0.5, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 5.799863360473464, 'sigma_parallel': 1.0, 'sigma_perp': 2.0},
    {'amplitude': 0.5, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 1.449965840118366, 'sigma_parallel': 1.0, 'sigma_perp': 6.0},
    {'amplitude': 0.5, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 5.316541413767342, 'sigma_parallel': 2.0, 'sigma_perp': 1.0},
    {'amplitude': 0.5, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 4.349897520355098, 'sigma_parallel': 1.0, 'sigma_perp': 6.0},
    {'amplitude': 0.5, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 1.933287786824488, 'sigma_parallel': 1.0, 'sigma_perp': 5.0},
    {'amplitude': 0.5, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 4.83321946706122, 'sigma_parallel': 6.0, 'sigma_perp': 1.0},
    {'amplitude': 0.5, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 4.83321946706122, 'sigma_parallel': 1.0, 'sigma_perp': 6.0},
    {'amplitude': 0.5, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 1.933287786824488, 'sigma_parallel': 1.0, 'sigma_perp': 1.0},
    {'amplitude': 0.5, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 5.316541413767342, 'sigma_parallel': 1.0, 'sigma_perp': 1.0},
    {'amplitude': 0.5, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 2.41660973353061, 'sigma_parallel': 1.0, 'sigma_perp': 2.0},
    {'amplitude': 0.5, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 0.966643893412244, 'sigma_parallel': 1.0, 'sigma_perp': 1.0},
    {'amplitude': 0.5, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 2.41660973353061, 'sigma_parallel': 1.0, 'sigma_perp': 2.0},
    {'amplitude': 0.5, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 4.83321946706122, 'sigma_parallel': 1.0, 'sigma_perp': 6.0},
    {'amplitude': 0.5, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 1.933287786824488, 'sigma_parallel': 1.0, 'sigma_perp': 1.0},
    {'amplitude': 0.5, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 4.349897520355098, 'sigma_parallel': 1.0, 'sigma_perp': 6.0},
    {'amplitude': 0.5, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 3.866575573648976, 'sigma_parallel': 1.0, 'sigma_perp': 1.0},
    {'amplitude': 0.5, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 5.799863360473464, 'sigma_parallel': 2.0, 'sigma_perp': 1.0},
    {'amplitude': 0.5, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 1.449965840118366, 'sigma_parallel': 1.0, 'sigma_perp': 6.0},
    {'amplitude': 0.5, 'orientation_deg': -135.0, 'frequency': 0.47140452079103173, 'phase': 3.383253626942854, 'sigma_parallel': 6.0, 'sigma_perp': 1.0},
    {'amplitude': 0.5, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 2.899931680236732, 'sigma_parallel': 1.0, 'sigma_perp': 1.0},
    {'amplitude': 0.5, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 0.483321946706122, 'sigma_parallel': 1.0, 'sigma_perp': 2.0},
    {'amplitude': 0.5, 'orientation_deg': -45.0, 'frequency': 0.47140452079103173, 'phase': 1.933287786824488, 'sigma_parallel': 2.0, 'sigma_perp': 1.0},
    {'amplitude': 0.5, 'orientation_deg': 0.0, 'frequency': 0.3333333333333333, 'phase': 1.449965840118366, 'sigma_parallel': 1.0, 'sigma_perp': 1.0},
    {'amplitude': 0.5, 'orientation_deg': -90.0, 'frequency': 0.3333333333333333, 'phase': 4.349897520355098, 'sigma_parallel': 1.0, 'sigma_perp': 6.0},
    {'amplitude': 0.5, 'orientation_deg': 180.0, 'frequency': 0.3333333333333333, 'phase': 4.83321946706122, 'sigma_parallel': 3.0, 'sigma_perp': 1.0},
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
