"""Motif recognisers: the inverse of the HARDWIRED circuit compiler.

The forward compiler turns a handful of helpers into small groups of units.
Each helper leaves a *footprint* -- a fixed shape of rows, biases and weights.
If a footprint is found in the weights, the helper call can be recovered.

Only coefficients are used.  Unit names never enter a matcher, so a match is
evidence that the circuit itself carries the structure, not that a name leaked
it.

Footprints (all indices are activation indices):

    constant(v)        1 unit   no terms, bias v
    lin(terms, bias)   1 unit   identity activation
    relu(terms, bias)  1 unit   ReLU activation
    not(one, a)        1 unit   [(one,+1), (a,-1)], bias 0
    sub(a, b)          1 unit   [(a,+1), (b,-1)], bias 0
    and(xs)            1 unit   n terms of +1, bias 1-n
    max(a, b)          2 units  relu(a-b) then lin(b, relu(a-b))
    abs(x)             3 units  relu(x), relu(-x), lin(+,+)
    clip(x, lo, hi)    3 units  relu(x-lo), relu(x-hi), lin(lo, -hi)
    gate(x, g, M)      3 units  relu(x+Mg-M), relu(-x+Mg-M), lin(+,-)
    ramp(x, t, w)      4 units  lin(x/w, -t/w) then clip(., 0, 1)
    mux(x, y, g, M)    8 units  gate(x,g) + not(g) + gate(y,1-g) + sum
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .dsl import Call
from .net import IDENTITY, RELU, Net, Unit


@dataclass
class Candidate:
    """A recognised call: how many units it consumes and what it means."""

    length: int
    call: Call
    kind: str
    detail: str = ""


def _relu(u: Unit) -> bool:
    return u.act == RELU


def _lin(u: Unit) -> bool:
    return u.act == IDENTITY


def _one_term(u: Unit) -> Optional[Tuple[int, float]]:
    if len(u.terms) != 1:
        return None
    return u.terms[0]


def _exact(a: float, b: float, tol: float = 1e-12) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _src(u: Unit) -> Optional[int]:
    t = _one_term(u)
    return None if t is None else t[0]


def match_constant(units: Sequence[Unit], i: int) -> Optional[Candidate]:
    u = units[i]
    if len(u.terms) != 0:
        return None
    return Candidate(1, Call("constant", (u.bias,)), "constant", f"value={u.bias!r}")


def match_lin(units: Sequence[Unit], i: int) -> Optional[Candidate]:
    u = units[i]
    if not _lin(u):
        return None
    return Candidate(1, Call("lin", (tuple(u.terms), u.bias)), "lin")


def match_relu(units: Sequence[Unit], i: int) -> Optional[Candidate]:
    u = units[i]
    if not _relu(u):
        return None
    return Candidate(1, Call("relu", (tuple(u.terms), u.bias)), "relu")


def match_not(units: Sequence[Unit], i: int, one: Optional[int]) -> Optional[Candidate]:
    if one is None:
        return None
    u = units[i]
    if not _lin(u) or len(u.terms) != 2 or not _exact(u.bias, 0.0):
        return None
    (s0, w0), (s1, w1) = u.terms
    if s0 == one and _exact(w0, 1.0) and _exact(w1, -1.0):
        return Candidate(1, Call("not", (one, s1)), "not")
    return None


def match_sub(units: Sequence[Unit], i: int) -> Optional[Candidate]:
    u = units[i]
    if not _lin(u) or len(u.terms) != 2 or not _exact(u.bias, 0.0):
        return None
    (s0, w0), (s1, w1) = u.terms
    if _exact(w0, 1.0) and _exact(w1, -1.0):
        return Candidate(1, Call("sub", (s0, s1)), "sub")
    return None


def match_and(units: Sequence[Unit], i: int) -> Optional[Candidate]:
    u = units[i]
    if not _relu(u) or not u.terms:
        return None
    if not all(_exact(w, 1.0) for _, w in u.terms):
        return None
    if not _exact(u.bias, 1 - len(u.terms)):
        return None
    xs = tuple(s for s, _ in u.terms)
    return Candidate(1, Call("and", (xs,)), "and", f"n={len(xs)}")


def match_max(units: Sequence[Unit], i: int) -> Optional[Candidate]:
    if i + 1 >= len(units):
        return None
    d, out = units[i], units[i + 1]
    ai, aj = units[i].index, units[i + 1].index
    if not _relu(d) or len(d.terms) != 2 or not _exact(d.bias, 0.0):
        return None
    (sa, wa), (sb, wb) = d.terms
    if not (_exact(wa, 1.0) and _exact(wb, -1.0)):
        return None
    if not _lin(out) or len(out.terms) != 2 or not _exact(out.bias, 0.0):
        return None
    if not any(s == ai and _exact(w, 1.0) for s, w in out.terms):
        return None
    if not any(s == sb and _exact(w, 1.0) for s, w in out.terms):
        return None
    return Candidate(2, Call("max", (sa, sb)), "max")


def match_abs(units: Sequence[Unit], i: int) -> Optional[Candidate]:
    if i + 2 >= len(units):
        return None
    pos, neg, out = units[i], units[i + 1], units[i + 2]
    ai, aj = units[i].index, units[i + 1].index
    if not _relu(pos) or not _relu(neg) or not _lin(out):
        return None
    if not _exact(pos.bias, 0.0) or not _exact(neg.bias, 0.0) or not _exact(out.bias, 0.0):
        return None
    xp, wp = _one_term(pos) or (None, None)
    xn, wn = _one_term(neg) or (None, None)
    if xp is None or xn is None or xp != xn:
        return None
    if not (_exact(wp, 1.0) and _exact(wn, -1.0)):
        return None
    if len(out.terms) != 2:
        return None
    if not any(s == ai and _exact(w, 1.0) for s, w in out.terms):
        return None
    if not any(s == aj and _exact(w, 1.0) for s, w in out.terms):
        return None
    return Candidate(3, Call("abs", (xp,)), "abs")


def match_clip(units: Sequence[Unit], i: int) -> Optional[Candidate]:
    if i + 2 >= len(units):
        return None
    lo_u, hi_u, out = units[i], units[i + 1], units[i + 2]
    ai, aj = units[i].index, units[i + 1].index
    if not _relu(lo_u) or not _relu(hi_u) or not _lin(out):
        return None
    xl, wl = _one_term(lo_u) or (None, None)
    xh, wh = _one_term(hi_u) or (None, None)
    if xl is None or xh is None or xl != xh or not (_exact(wl, 1.0) and _exact(wh, 1.0)):
        return None
    lo = out.bias
    hi = -hi_u.bias
    if not _exact(-lo_u.bias, lo):
        return None
    if len(out.terms) != 2:
        return None
    if not any(s == ai and _exact(w, 1.0) for s, w in out.terms):
        return None
    if not any(s == aj and _exact(w, -1.0) for s, w in out.terms):
        return None
    return Candidate(3, Call("clip", (xl, lo, hi)), "clip", f"lo={lo!r} hi={hi!r}")


def match_ramp(units: Sequence[Unit], i: int) -> Optional[Candidate]:
    if i + 3 >= len(units):
        return None
    scale, lo_u, hi_u, out = units[i], units[i + 1], units[i + 2], units[i + 3]
    ai, aj = units[i].index, units[i + 1].index
    if not _lin(scale):
        return None
    t = _one_term(scale)
    if t is None:
        return None
    x, inv_w = t
    if _exact(inv_w, 0.0):
        return None
    if not _relu(lo_u) or not _relu(hi_u) or not _lin(out):
        return None
    if not (_exact(lo_u.bias, 0.0) and _exact(hi_u.bias, -1.0) and _exact(out.bias, 0.0)):
        return None
    if _src(lo_u) != ai or _src(hi_u) != ai:
        return None
    if not (_exact((_one_term(lo_u) or (0, 0))[1], 1.0) and _exact((_one_term(hi_u) or (0, 0))[1], 1.0)):
        return None
    if len(out.terms) != 2:
        return None
    if not any(s == aj and _exact(w, 1.0) for s, w in out.terms):
        return None
    if not any(s == units[i + 2].index and _exact(w, -1.0) for s, w in out.terms):
        return None
    # The stored scale coefficients are the canonical form; threshold and width
    # are derived readings of them for humans.
    width = 1.0 / inv_w
    threshold = -scale.bias / inv_w
    return Candidate(
        4,
        Call("ramp", (x, inv_w, scale.bias)),
        "ramp",
        f"t~{threshold!r} width~{width!r}",
    )


def match_gate(units: Sequence[Unit], i: int) -> Optional[Candidate]:
    if i + 2 >= len(units):
        return None
    pos, neg, out = units[i], units[i + 1], units[i + 2]
    ai, aj = units[i].index, units[i + 1].index
    if not _relu(pos) or not _relu(neg) or not _lin(out):
        return None
    if len(pos.terms) != 2 or len(neg.terms) != 2:
        return None
    (xp, wp), (gp, mp) = pos.terms
    (xn, wn), (gn, mn) = neg.terms
    if not (_exact(wp, 1.0) and _exact(wn, -1.0)):
        return None
    if xp != xn or gp != gn or not _exact(mp, mn):
        return None
    m = mp
    if not _exact(pos.bias, -m) or not _exact(neg.bias, -m):
        return None
    if not _exact(out.bias, 0.0) or len(out.terms) != 2:
        return None
    if not any(s == ai and _exact(w, 1.0) for s, w in out.terms):
        return None
    if not any(s == aj and _exact(w, -1.0) for s, w in out.terms):
        return None
    return Candidate(3, Call("gate", (xp, gp, m)), "gate", f"M={m!r}")


def match_mux(units: Sequence[Unit], i: int, one: Optional[int]) -> Optional[Candidate]:
    if one is None or i + 7 >= len(units):
        return None
    yp, yn, yg, nb, np_, nn, ng, out = units[i : i + 8]
    gate_yes = match_gate(units, i)
    gate_no = match_gate(units, i + 4)
    if gate_yes is None or gate_no is None:
        return None
    x, g, m = gate_yes.call.args
    y, g2, m2 = gate_no.call.args
    if not _exact(m, m2):
        return None
    if g2 != units[i + 3].index:
        return None
    if not _lin(nb) or len(nb.terms) != 2 or not _exact(nb.bias, 0.0):
        return None
    (s0, w0), (s1, w1) = nb.terms
    if not (s0 == one and _exact(w0, 1.0) and s1 == g and _exact(w1, -1.0)):
        return None
    if not _lin(out) or len(out.terms) != 2 or not _exact(out.bias, 0.0):
        return None
    if not any(s == units[i + 2].index and _exact(w, 1.0) for s, w in out.terms):
        return None
    if not any(s == units[i + 6].index and _exact(w, 1.0) for s, w in out.terms):
        return None
    return Candidate(8, Call("mux", (x, y, g, one, m)), "mux")


# Order matters: more specific footprints are tried first.  Every matcher here
# is *exact* -- it either reproduces the footprint bit-for-bit or it does not
# fire -- so a misfire cannot corrupt the round trip, only the labelling.
SPECIFIC_FIRST = (
    "mux",
    "ramp",
    "clip",
    "abs",
    "gate",
    "max",
    "and",
    "not",
    "sub",
    "constant",
    "relu",
    "lin",
)


def find_constant_one(net: Net) -> Optional[int]:
    """Locate a unit that always evaluates to 1.0 (the compiler's ``one``)."""
    hits = [u.index for u in net.units if len(u.terms) == 0 and _exact(u.bias, 1.0)]
    return hits[0] if hits else None


def candidates_at(net: Net, row: int, one: Optional[int]) -> List[Candidate]:
    """All recognised calls that could start at ``row``."""
    units = net.units
    out: List[Candidate] = []
    m = match_mux(units, row, one)
    if m:
        out.append(m)
    m = match_ramp(units, row)
    if m:
        out.append(m)
    m = match_clip(units, row)
    if m:
        out.append(m)
    m = match_abs(units, row)
    if m:
        out.append(m)
    m = match_gate(units, row)
    if m:
        out.append(m)
    m = match_max(units, row)
    if m:
        out.append(m)
    m = match_and(units, row)
    if m:
        out.append(m)
    m = match_not(units, row, one)
    if m:
        out.append(m)
    m = match_sub(units, row)
    if m:
        out.append(m)
    m = match_constant(units, row)
    if m:
        out.append(m)
    m = match_relu(units, row)
    if m:
        out.append(m)
    m = match_lin(units, row)
    if m:
        out.append(m)
    return out
