"""Recovered function -- exact finite-domain description.

The input domain is finite, so the function is completely described by
its truth table.  This code was generated from the trained weights and
reproduces the network's output on every point of the domain.
"""

TABLE = {
    (0.0, 0.0, 0.0, 0.0): 1,
    (0.0, 0.0, 0.0, 1.0): 1,
    (0.0, 0.0, 1.0, 0.0): 1,
    (0.0, 0.0, 1.0, 1.0): 1,
    (0.0, 1.0, 0.0, 0.0): 1,
    (0.0, 1.0, 0.0, 1.0): 1,
    (0.0, 1.0, 1.0, 0.0): 1,
    (0.0, 1.0, 1.0, 1.0): 1,
    (1.0, 0.0, 0.0, 0.0): 1,
    (1.0, 0.0, 0.0, 1.0): 1,
    (1.0, 0.0, 1.0, 0.0): 1,
    (1.0, 0.0, 1.0, 1.0): 1,
    (1.0, 1.0, 0.0, 0.0): 1,
    (1.0, 1.0, 0.0, 1.0): 1,
    (1.0, 1.0, 1.0, 0.0): 1,
    (1.0, 1.0, 1.0, 1.0): 1,
}


def forward(x):
    key = tuple(float(v) for v in x)
    return TABLE[key]
