"""A faithful Python port of the HARDWIRED forward circuit compiler.

``tools/brain/build-weights.mjs`` compiles a gameplay policy written with small
arithmetic helpers into a sparse affine/ReLU DAG.  This module reproduces that
compiler call-for-call so that:

* a recovered program can be re-compiled and compared with the original network
  unit-for-unit (the round-trip proof that the decompiler is an inverse), and
* the port itself can be validated against the JavaScript original.

Every helper here mirrors the JavaScript one exactly: same unit creation order,
same biases, same coefficient placement, same zero-weight filtering.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .net import Net, net_from_arrays

DEFAULT_WIDTH = 0.02


@dataclass
class Call:
    """One DSL call. ``args`` are activation indices unless noted."""

    op: str
    args: tuple

    def key(self):
        return (self.op, self.args)


@dataclass
class Node:
    name: str
    terms: List[Tuple[int, float]]
    bias: float
    relu: bool


class Builder:
    """Builds units exactly like ``build-weights.mjs`` and records the calls."""

    def __init__(self, input_size: int, state_size: int):
        self.input_size = input_size
        self.state_size = state_size
        self.base = input_size + state_size
        self.nodes: List[Node] = []
        self.calls: List[Call] = []
        self.blocks: List[dict] = []
        self.outputs: List[int] = []
        self.recurrence: List[int] = []
        self.readouts: List[Tuple[str, int]] = []
        self._auto = 0

    # -- low level -------------------------------------------------------
    def _row(self, name: str, terms: Sequence[Tuple[int, float]], bias: float, relu: bool) -> int:
        idx = self.base + len(self.nodes)
        self.nodes.append(Node(name=name, terms=[(int(s), float(w)) for s, w in terms if w != 0], bias=float(bias), relu=bool(relu)))
        return idx

    def _auto_name(self, prefix: str) -> str:
        self._auto += 1
        return f"{prefix}{self._auto}"

    # -- helpers mirroring the JavaScript DSL ----------------------------
    def lin(self, name: str, terms: Sequence[Tuple[int, float]], bias: float = 0.0, record: bool = True) -> int:
        if record:
            self.calls.append(Call("lin", (tuple((int(s), float(w)) for s, w in terms), float(bias))))
        return self._row(name, terms, bias, False)

    def relu(self, name: str, terms: Sequence[Tuple[int, float]], bias: float = 0.0, record: bool = True) -> int:
        if record:
            self.calls.append(Call("relu", (tuple((int(s), float(w)) for s, w in terms), float(bias))))
        return self._row(name, terms, bias, True)

    def constant(self, name: str, value: float, record: bool = True) -> int:
        if record:
            self.calls.append(Call("constant", (float(value),)))
        return self._row(name, [], value, False)

    def sub(self, name: str, a: int, b: int, record: bool = True) -> int:
        if record:
            self.calls.append(Call("sub", (int(a), int(b))))
        return self._row(name, [(a, 1), (b, -1)], 0.0, False)

    def clip(self, name: str, x: int, lo: float = 0.0, hi: float = 1.0, record: bool = True) -> int:
        if record:
            self.calls.append(Call("clip", (int(x), float(lo), float(hi))))
        return expand_clip(self, name, x, lo, hi)

    def ramp(self, name: str, x: int, t: float, width: float = DEFAULT_WIDTH, record: bool = True) -> int:
        # The forward compiler stores 1/width and -t/width.  Those stored
        # doubles are the canonical form: recovering (t, width) from them and
        # re-deriving them would lose the last ulp, so a ramp call carries the
        # stored coefficients directly.
        inv_w = 1.0 / width
        scale_bias = -t / width
        if record:
            self.calls.append(Call("ramp", (int(x), inv_w, scale_bias)))
        return expand_ramp(self, name, x, inv_w, scale_bias)

    def not_(self, name: str, one: int, a: int, record: bool = True) -> int:
        if record:
            self.calls.append(Call("not", (int(one), int(a))))
        return self._row(name, [(one, 1), (a, -1)], 0.0, False)

    def and_(self, name: str, xs: Sequence[int], record: bool = True) -> int:
        if record:
            self.calls.append(Call("and", (tuple(int(x) for x in xs),)))
        return self._row(name, [(x, 1) for x in xs], 1 - len(xs), True)

    def max_(self, name: str, a: int, b: int, record: bool = True) -> int:
        if record:
            self.calls.append(Call("max", (int(a), int(b))))
        return expand_max(self, name, a, b)

    def abs_(self, name: str, x: int, record: bool = True) -> int:
        if record:
            self.calls.append(Call("abs", (int(x),)))
        return expand_abs(self, name, x)

    def gate(self, name: str, x: int, g: int, m: float = 1.0, record: bool = True) -> int:
        if record:
            self.calls.append(Call("gate", (int(x), int(g), float(m))))
        return expand_gate(self, name, x, g, m)

    def mux(self, name: str, x: int, y: int, g: int, one: int, m: float = 1.0, record: bool = True) -> int:
        if record:
            self.calls.append(Call("mux", (int(x), int(y), int(g), int(one), float(m))))
        return expand_mux(self, name, x, y, g, one, m)

    def block(self, name: str) -> None:
        self.blocks.append({"name": name, "start": self.base + len(self.nodes)})

    # -- output ----------------------------------------------------------
    def finish(self) -> Net:
        offsets = [0]
        sources: List[int] = []
        weights: List[float] = []
        biases: List[float] = []
        activations: List[int] = []
        for node in self.nodes:
            for src, w in node.terms:
                sources.append(src)
                weights.append(w)
            offsets.append(len(sources))
            biases.append(node.bias)
            activations.append(1 if node.relu else 0)
        for blk in self.blocks:
            blk["end"] = blk.get("end", self.base + len(self.nodes))
        for i, blk in enumerate(self.blocks):
            blk["end"] = self.blocks[i + 1]["start"] if i + 1 < len(self.blocks) else self.base + len(self.nodes)
        return net_from_arrays(
            input_size=self.input_size,
            state_size=self.state_size,
            offsets=offsets,
            sources=sources,
            weights=weights,
            biases=biases,
            activations=activations,
            outputs=self.outputs,
            recurrence=self.recurrence,
            names=[n.name for n in self.nodes],
            readouts=self.readouts,
            blocks=self.blocks,
        )


# ---------------------------------------------------------------------------
# Expansions. These are the unit-level patterns the decompiler must recognise.
# ---------------------------------------------------------------------------


def expand_clip(b: Builder, name: str, x: int, lo: float, hi: float) -> int:
    lo_unit = b._row(f"{name}.lo", [(x, 1)], -lo, True)
    hi_unit = b._row(f"{name}.hi", [(x, 1)], -hi, True)
    return b._row(name, [(lo_unit, 1), (hi_unit, -1)], lo, False)


def expand_ramp(b: Builder, name: str, x: int, inv_w: float, scale_bias: float) -> int:
    scale = b._row(f"{name}.scale", [(x, inv_w)], scale_bias, False)
    return expand_clip(b, name, scale, 0.0, 1.0)


def expand_max(b: Builder, name: str, a: int, b_: int) -> int:
    diff = b._row(f"{name}.diff", [(a, 1), (b_, -1)], 0.0, True)
    return b._row(name, [(b_, 1), (diff, 1)], 0.0, False)


def expand_abs(b: Builder, name: str, x: int) -> int:
    pos = b._row(f"{name}+", [(x, 1)], 0.0, True)
    neg = b._row(f"{name}-", [(x, -1)], 0.0, True)
    return b._row(name, [(pos, 1), (neg, 1)], 0.0, False)


def expand_gate(b: Builder, name: str, x: int, g: int, m: float) -> int:
    pos = b._row(f"{name}+", [(x, 1), (g, m)], -m, True)
    neg = b._row(f"{name}-", [(x, -1), (g, m)], -m, True)
    return b._row(name, [(pos, 1), (neg, -1)], 0.0, False)


def expand_mux(b: Builder, name: str, x: int, y: int, g: int, one: int, m: float) -> int:
    yes = expand_gate(b, f"{name}.yes", x, g, m)
    no_bit = b._row(f"{name}.not", [(one, 1), (g, -1)], 0.0, False)
    no = expand_gate(b, f"{name}.no", y, no_bit, m)
    return b._row(name, [(yes, 1), (no, 1)], 0.0, False)


# ---------------------------------------------------------------------------
# Replay: compile a recovered call list back into a network.
# ---------------------------------------------------------------------------


def compile_calls(calls: Sequence[Call], input_size: int, state_size: int, outputs: Optional[Sequence[int]] = None,
                  recurrence: Optional[Sequence[int]] = None, readouts: Optional[Sequence[Tuple[str, int]]] = None) -> Net:
    """Re-compile a recovered call list into a network.

    This is the inverse direction: the decompiler produces calls, this turns
    them back into the same unit arrays the original compiler emitted.
    """
    b = Builder(input_size, state_size)
    for call in calls:
        apply_call(b, call)
    if outputs is not None:
        b.outputs = list(outputs)
    if recurrence is not None:
        b.recurrence = list(recurrence)
    if readouts is not None:
        b.readouts = list(readouts)
    return b.finish()


def apply_call(b: Builder, call: Call) -> int:
    op = call.op
    args = call.args
    if op == "lin":
        terms, bias = args
        return b.lin("lin", terms, bias, record=False)
    if op == "relu":
        terms, bias = args
        return b.relu("relu", terms, bias, record=False)
    if op == "constant":
        return b.constant("constant", args[0], record=False)
    if op == "sub":
        a, c = args
        return b.sub("sub", a, c, record=False)
    if op == "clip":
        x, lo, hi = args
        return b.clip("clip", x, lo, hi, record=False)
    if op == "ramp":
        x, inv_w, scale_bias = args
        return expand_ramp(b, "ramp", x, inv_w, scale_bias)
    if op == "not":
        one, a = args
        return b.not_("not", one, a, record=False)
    if op == "and":
        (xs,) = args
        return b.and_("and", xs, record=False)
    if op == "max":
        a, c = args
        return b.max_("max", a, c, record=False)
    if op == "abs":
        (x,) = args
        return b.abs_("abs", x, record=False)
    if op == "gate":
        x, g, m = args
        return b.gate("gate", x, g, m, record=False)
    if op == "mux":
        x, y, g, one, m = args
        return b.mux("mux", x, y, g, one, m, record=False)
    raise ValueError(f"unknown op {op!r}")


def calls_equivalent(a: Call, b: Call, input_size: int = 8, state_size: int = 0) -> bool:
    """Do two calls produce the same units?

    Some labels denote the same computation.  ``relu([(x,1)], 0)`` and
    ``and([x])`` are the same row; ``lin([(a,1),(b,-1)], 0)`` and ``sub(a,b)``
    are the same row.  The test compiles both calls in isolation and compares
    the rows they emit, so it does not rely on a hand-written list of
    equivalent label names.
    """
    if a.op == b.op and a.args == b.args:
        return True
    try:
        net_a = compile_calls([a], input_size, state_size)
        net_b = compile_calls([b], input_size, state_size)
    except Exception:
        return False
    if len(net_a.units) != len(net_b.units):
        return False
    for ua, ub in zip(net_a.units, net_b.units):
        if ua.act != ub.act or ua.bias != ub.bias or ua.terms != ub.terms:
            return False
    return True
