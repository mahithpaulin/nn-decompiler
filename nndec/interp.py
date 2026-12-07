"""Evaluate a *recovered program* directly, instead of the compiled DAG.

The compiler turns a program into a DAG of affine/ReLU rows.  Evaluating that
DAG means every row is a generic "bias plus a weighted sum, maybe rectified".
Evaluating the *program* instead means the helper semantics are available:
``max(a, b)`` is a maximum, ``abs(x)`` is an absolute value, ``clip`` is a
clamp, and the intermediate rows those helpers need never have to exist.

Two interpreters are provided:

* **literal** -- computes exactly the arithmetic the rows contain, in the same
  order, so it is bit-identical to the compiled network.
* **native** -- fuses the helper semantics into single expressions and uses
  Python's builtins, so fewer values are materialised and fewer Python-level
  operations are executed.

The interesting question is whether the recovered program is a *faster* runtime
for the same network than the network it was compiled from.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .dsl import Call, compile_calls
from .net import Net


def program_layout(net: Net, calls: Sequence[Call]) -> List[int]:
    """For each call, the activation index of its output row.

    A helper that writes several rows is referenced by the *last* of them, so
    the layout is what maps a program's values back onto the activation
    indices the program talks in.
    """
    layout: List[int] = []
    previous = 0
    for i in range(len(calls)):
        prefix = compile_calls(list(calls[: i + 1]), net.input_size, net.state_size)
        if len(prefix.units) == previous:
            raise ValueError(f"call {i} produced no rows")
        layout.append(prefix.units[-1].index)
        previous = len(prefix.units)
    return layout


def _accumulate(bias: float, terms: Sequence[Tuple[int, float]], values: Sequence[float]) -> float:
    """The runtime's accumulation order: bias first, then the terms in order."""
    total = bias
    for src, w in terms:
        total += w * values[src]
    return total


class Program:
    """A recovered program with its layout resolved once.

    Resolving the layout means compiling the call prefixes to learn which
    activation index each call's output lives at.  Doing that per evaluation
    would make the program quadratic in the number of calls, so it is done
    once, here -- the equivalent of a compiler's symbol-resolution pass.
    """

    def __init__(self, net: Net, calls: Sequence[Call]):
        self.net = net
        self.calls = list(calls)
        self.layout = program_layout(net, self.calls)
        self.values_size = net.base + len(net.units)

    def evaluate(self, inputs: Sequence[float], memory: Optional[Sequence[float]] = None,
                 mode: str = "literal") -> Tuple[List[float], List[float]]:
        return evaluate_program(self.net, self.calls, inputs, memory, mode=mode, layout=self.layout)


def compile_program(net: Net, calls: Sequence[Call]) -> Program:
    """Prepare a recovered program for evaluation."""
    return Program(net, calls)


def evaluate_program(net: Net, calls: Sequence[Call], inputs: Sequence[float],
                     memory: Optional[Sequence[float]] = None,
                     mode: str = "literal",
                     layout: Optional[Sequence[int]] = None) -> Tuple[List[float], List[float]]:
    """Run a recovered program.

    Returns ``(outputs, new_memory)`` with the same clamping as the runtime.
    """
    if mode not in ("literal", "native"):
        raise ValueError(f"unknown mode {mode!r}")
    base = net.base
    if layout is None:
        layout = program_layout(net, calls)
    values: List[float] = [0.0] * (base + len(net.units))
    for i, v in enumerate(inputs):
        values[i] = v
    mem = list(memory) if memory is not None else [0.0] * net.state_size
    for i, v in enumerate(mem):
        values[net.input_size + i] = v

    for call, out_index in zip(calls, layout):
        op = call.op
        args = call.args
        if op == "constant":
            value = float(args[0])
        elif op == "lin":
            value = _accumulate(float(args[1]), args[0], values)
        elif op == "relu":
            total = _accumulate(float(args[1]), args[0], values)
            value = total if total > 0.0 else 0.0
        elif op == "not":
            one, a = args
            value = 0.0 + 1.0 * values[one] + (-1.0) * values[a]
        elif op == "sub":
            a, b = args
            value = 0.0 + 1.0 * values[a] + (-1.0) * values[b]
        elif op == "and":
            xs = args[0]
            # the helper writes a *rectified* row: max(0, 1-n + sum(xs))
            total = _accumulate(1 - len(xs), [(x, 1.0) for x in xs], values)
            value = total if total > 0.0 else 0.0
        elif op == "max":
            a, b = args
            if mode == "literal":
                diff = 0.0 + 1.0 * values[a] + (-1.0) * values[b]
                diff = diff if diff > 0.0 else 0.0
                value = 0.0 + 1.0 * values[b] + 1.0 * diff
            else:
                va, vb = values[a], values[b]
                value = va if va > vb else vb
        elif op == "abs":
            x = args[0]
            if mode == "literal":
                pos = 0.0 + 1.0 * values[x]
                pos = pos if pos > 0.0 else 0.0
                neg = 0.0 + (-1.0) * values[x]
                neg = neg if neg > 0.0 else 0.0
                value = 0.0 + 1.0 * pos + 1.0 * neg
            else:
                value = abs(values[x])
        elif op == "clip":
            x, lo, hi = args
            if mode == "literal":
                lo_unit = (-float(lo)) + 1.0 * values[x]
                lo_unit = lo_unit if lo_unit > 0.0 else 0.0
                hi_unit = (-float(hi)) + 1.0 * values[x]
                hi_unit = hi_unit if hi_unit > 0.0 else 0.0
                value = float(lo) + 1.0 * lo_unit + (-1.0) * hi_unit
            else:
                vx = values[x]
                value = vx if vx > float(lo) else float(lo)
                value = value if value < float(hi) else float(hi)
        elif op == "gate":
            x, g, m = args
            if mode == "literal":
                pos = (-float(m)) + 1.0 * values[x] + float(m) * values[g]
                pos = pos if pos > 0.0 else 0.0
                neg = (-float(m)) + (-1.0) * values[x] + float(m) * values[g]
                neg = neg if neg > 0.0 else 0.0
                value = 0.0 + 1.0 * pos + (-1.0) * neg
            else:
                vx, vg, vm = values[x], values[g], float(m)
                pos = vx + vm * vg - vm
                pos = pos if pos > 0.0 else 0.0
                neg = -vx + vm * vg - vm
                neg = neg if neg > 0.0 else 0.0
                value = pos - neg
        elif op == "ramp":
            x, inv_w, scale_bias = args
            scale = float(scale_bias) + float(inv_w) * values[x]
            if mode == "literal":
                lo_unit = 0.0 + 1.0 * scale
                lo_unit = lo_unit if lo_unit > 0.0 else 0.0
                hi_unit = 0.0 + 1.0 * scale + (-1.0)
                hi_unit = hi_unit if hi_unit > 0.0 else 0.0
                value = 0.0 + 1.0 * lo_unit + (-1.0) * hi_unit
            else:
                value = scale
                value = value if value > 0.0 else 0.0
                value = value if value < 1.0 else 1.0
        elif op == "mux":
            x, y, g, one, m = args
            if mode == "literal":
                vm = float(m)
                pos = (-vm) + 1.0 * values[x] + vm * values[g]
                pos = pos if pos > 0.0 else 0.0
                neg = (-vm) + (-1.0) * values[x] + vm * values[g]
                neg = neg if neg > 0.0 else 0.0
                yes = 0.0 + 1.0 * pos + (-1.0) * neg
                no_bit = 0.0 + 1.0 * values[one] + (-1.0) * values[g]
                pos2 = (-vm) + 1.0 * values[y] + vm * no_bit
                pos2 = pos2 if pos2 > 0.0 else 0.0
                neg2 = (-vm) + (-1.0) * values[y] + vm * no_bit
                neg2 = neg2 if neg2 > 0.0 else 0.0
                no = 0.0 + 1.0 * pos2 + (-1.0) * neg2
                value = 0.0 + 1.0 * yes + 1.0 * no
            else:
                vm = float(m)
                vg = values[g]
                pos = values[x] + vm * vg - vm
                pos = pos if pos > 0.0 else 0.0
                neg = -values[x] + vm * vg - vm
                neg = neg if neg > 0.0 else 0.0
                yes = pos - neg
                no_bit = values[one] - vg
                pos2 = values[y] + vm * no_bit - vm
                pos2 = pos2 if pos2 > 0.0 else 0.0
                neg2 = -values[y] + vm * no_bit - vm
                neg2 = neg2 if neg2 > 0.0 else 0.0
                value = yes + (pos2 - neg2)
        else:
            raise ValueError(f"unknown op {op!r}")
        values[out_index] = value

    new_mem = [values[net.recurrence[i]] for i in range(net.state_size)] if net.recurrence else [0.0] * net.state_size
    outs = [max(-1.0, min(1.0, values[o])) for o in net.outputs]
    return outs, new_mem
