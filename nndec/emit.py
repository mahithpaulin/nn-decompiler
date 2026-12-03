"""Emit standalone source for a recovered program.

Two forms are produced:

``emit_python``
    A self-contained Python file with no dependency on this project.  Every
    recognised unit becomes one statement, written as the arithmetic the
    original circuit performs, so the file reads like the policy it encodes.

``emit_javascript``
    The same thing for Node, used to cross-check the Python output against the
    upstream JavaScript runtime.
"""

from __future__ import annotations

from typing import List, Sequence

from .dsl import Call
from .names import input_names, state_names


def _fmt(value: float) -> str:
    return repr(float(value))


class CodeWriter:
    """Turns calls into source text, tracking variable names per activation id."""

    def __init__(self, input_size: int, state_size: int):
        self.input_size = input_size
        self.state_size = state_size
        self.in_names = input_names(input_size)
        self.st_names = state_names(state_size)
        self.var: dict = {}
        self.lines: List[str] = []
        self.counter = 0

    def ref(self, src: int) -> str:
        """How to refer to activation index ``src``."""
        if src in self.var:
            return self.var[src]
        if src < self.input_size:
            return f"x[{src}]"
        if src < self.input_size + self.state_size:
            return f"state[{src - self.input_size}]"
        return f"v{src}"

    def define(self, idx: int, expr: str) -> None:
        self.var[idx] = f"v{idx}"
        self.lines.append(f"    v{idx} = {expr}")

    def define_many(self, idxs: Sequence[int], exprs: Sequence[str]) -> None:
        for idx, expr in zip(idxs, exprs):
            self.define(idx, expr)

    # -- expression builders -------------------------------------------
    def weighted(self, terms, bias: float) -> str:
        """bias + sum(w * src) in the runtime's accumulation order."""
        parts = [_fmt(bias)]
        for src, w in terms:
            parts.append(f"{_fmt(w)} * {self.ref(src)}")
        return " + ".join(parts)

    def relu_expr(self, terms, bias: float) -> str:
        return f"max(0.0, {self.weighted(terms, bias)})"

    def call_expr(self, call: Call) -> tuple:
        """Return (list_of_new_activation_indices, expression_for_each).

        The arithmetic order mirrors ``src/brain/runtime.js`` exactly: the bias
        is added first, then the connections in stored order.  That is what
        makes the emitted code reproduce the network bit for bit rather than
        merely to within a rounding error.
        """
        op = call.op
        args = call.args
        if op == "constant":
            return [None], [f"{_fmt(args[0])}"]
        if op == "lin":
            terms, bias = args
            return [None], [self.weighted(terms, bias)]
        if op == "relu":
            terms, bias = args
            return [None], [self.relu_expr(terms, bias)]
        if op == "not":
            one, a = args
            return [None], [f"({_fmt(0.0)} + {self.ref(one)}) + -{self.ref(a)}"]
        if op == "sub":
            a, c = args
            return [None], [f"({_fmt(0.0)} + {self.ref(a)}) + -{self.ref(c)}"]
        if op == "and":
            (xs,) = args
            n = len(xs)
            body = " + ".join(f"{_fmt(1.0)} * {self.ref(x)}" for x in xs)
            return [None], [f"max(0.0, ({_fmt(1 - n)}) + {body})"]
        if op == "max":
            a, c = args
            diff = f"({_fmt(0.0)} + {self.ref(a)}) + -{self.ref(c)}"
            return [None], [f"({_fmt(0.0)} + {self.ref(c)}) + max(0.0, {diff})"]
        if op == "abs":
            (x,) = args
            pos = f"({_fmt(0.0)} + {self.ref(x)})"
            neg = f"({_fmt(0.0)} + -{self.ref(x)})"
            return [None], [f"({_fmt(0.0)} + max(0.0, {pos})) + max(0.0, {neg})"]
        if op == "clip":
            x, lo, hi = args
            lo_expr = f"({_fmt(-lo)} + {self.ref(x)})"
            hi_expr = f"({_fmt(-hi)} + {self.ref(x)})"
            return [None], [
                f"({_fmt(lo)} + max(0.0, {lo_expr})) - max(0.0, {hi_expr})"
            ]
        if op == "ramp":
            x, inv_w, scale_bias = args
            scale = f"({_fmt(scale_bias)} + {_fmt(inv_w)} * {self.ref(x)})"
            lo_expr = f"({_fmt(0.0)} + {scale})"
            hi_expr = f"({_fmt(-1.0)} + {scale})"
            return [None], [f"({_fmt(0.0)} + max(0.0, {lo_expr})) - max(0.0, {hi_expr})"]
        if op == "gate":
            x, g, m = args
            return [None], [self._gate_expr(self.ref(x), self.ref(g), m)]
        if op == "mux":
            x, y, g, one, m = args
            not_bit = f"({_fmt(0.0)} + {self.ref(one)}) + -{self.ref(g)}"
            gy = self._gate_expr(self.ref(x), self.ref(g), m)
            gn = self._gate_expr(self.ref(y), not_bit, m)
            return [None], [f"({_fmt(0.0)} + ({gy})) + ({gn})"]
        raise ValueError(f"unknown op {op!r}")

    def _gate_expr(self, x_expr: str, g_expr: str, m: float) -> str:
        pos = f"({_fmt(-m)} + {x_expr}) + {_fmt(m)} * ({g_expr})"
        neg = f"({_fmt(-m)} + -{x_expr}) + {_fmt(m)} * ({g_expr})"
        return f"({_fmt(0.0)} + max(0.0, {pos})) - max(0.0, {neg})"


def emit_python(program, header: str = "") -> str:
    """Render a :class:`nndec.decompile.Decompiled` as standalone Python."""
    net = program.net
    w = CodeWriter(net.input_size, net.state_size)
    for rec in program.calls:
        new_idx, exprs = w.call_expr(rec.call)
        # the call's own output activation index
        out_idx = rec.output_index
        if new_idx == [None]:
            w.define(out_idx, exprs[0])
        else:
            w.define(out_idx, exprs[0])
    body = "\n".join(w.lines)
    out_expr = ", ".join(w.ref(o) for o in net.outputs)
    rec_expr = ", ".join(w.ref(r) for r in net.recurrence)
    clamp = ", ".join(f"max(-1.0, min(1.0, {w.ref(o)}))" for o in net.outputs)
    src = f'''"""Recovered program -- generated by nndec.

{header}
"""


def forward(x, state):
    """Run the recovered network.

    x     : list of {net.input_size} observation values
    state : list of {net.state_size} recurrent values (previous step)
    returns (actions, new_state)
    """
{body}
    outputs = [{out_expr}]
    new_state = [{rec_expr}]
    return [{clamp}], new_state
'''
    return src


def emit_javascript(program, header: str = "") -> str:
    """Render the same program for Node."""
    net = program.net
    w = CodeWriter(net.input_size, net.state_size)
    for rec in program.calls:
        _, exprs = w.call_expr(rec.call)
        w.define(rec.output_index, exprs[0])
    body = "\n".join(w.lines)
    out_expr = ", ".join(w.ref(o) for o in net.outputs)
    rec_expr = ", ".join(w.ref(r) for r in net.recurrence)
    clamp = ", ".join(f"Math.max(-1, Math.min(1, {w.ref(o)}))" for o in net.outputs)
    return f'''// Recovered program -- generated by nndec.
//
// {header}

export function forward(x, state) {{
{body}
  const outputs = [{out_expr}];
  const newState = [{rec_expr}];
  return [{clamp}], newState;
}}
'''
