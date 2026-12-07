"""Emit a recovered program as straight-line code.

The compiled network is *data* plus a generic interpreter: 603 rows, each
"bias plus a weighted sum, maybe rectified".  The recovered program can be
turned into *code* instead: 175 statements whose arithmetic is written out.

That is the whole point of decompiling.  A generic interpreter pays for
genericity on every row; generated code does not.  The emitted module keeps the
runtime's semantics (accumulation order, the clamp on the outputs, the
recurrent state) so that the generated code can be checked against the network
it came from, bit for bit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .dsl import Call
from .interp import program_layout
from .net import Net


def _var(index: int) -> str:
    return f"v{index}"


def _terms_expr(terms: Sequence, values: Dict[int, str]) -> str:
    """The runtime's accumulation order: bias first, then the terms in order."""
    parts = []
    for src, w in terms:
        parts.append(f"({w!r} * {values[src]})")
    return " + ".join(parts) if parts else "0"


def emit_program_js(net: Net, calls: Sequence[Call], mode: str = "native",
                    module_name: str = "program") -> str:
    """Emit a JavaScript module that evaluates the recovered program.

    ``mode="native"`` fuses the helper semantics (a maximum is a maximum);
    ``mode="literal"`` reproduces the rows' arithmetic exactly.
    """
    layout = program_layout(net, calls)
    values: Dict[int, str] = {}
    for i in range(net.input_size):
        values[i] = f"input[{i}]"
    for i in range(net.state_size):
        values[net.input_size + i] = f"memory[{i}]"

    lines: List[str] = []
    lines.append("// Generated from a decompiled program.  Do not edit by hand.")
    lines.append(f"// network: {len(net.units)} units, program: {len(calls)} calls, mode: {mode}")
    lines.append("")
    lines.append("export function createProgram() {")
    lines.append("  const input = new Float64Array(%d);" % net.input_size)
    lines.append("  const memory = new Float64Array(%d);" % net.state_size)
    lines.append("  const output = new Float64Array(%d);" % len(net.outputs))
    lines.append("  return {")
    lines.append("    input, memory, output,")
    lines.append("    reset() { memory.fill(0); },")
    lines.append("    forward() {")

    for call, out_index in zip(calls, layout):
        op = call.op
        args = call.args
        target = _var(out_index)
        if op == "constant":
            lines.append(f"      const {target} = {float(args[0])!r};")
        elif op in ("lin", "relu"):
            terms, bias = args
            expr = f"{float(bias)!r}" + ("" if not terms else " + " + _terms_expr(terms, values))
            if op == "relu":
                expr = f"Math.max(0, {expr})"
            lines.append(f"      const {target} = {expr};")
        elif op == "not":
            one, a = args
            lines.append(f"      const {target} = (1 * {values[one]}) + (-1 * {values[a]});")
        elif op == "sub":
            a, b = args
            lines.append(f"      const {target} = (1 * {values[a]}) + (-1 * {values[b]});")
        elif op == "and":
            xs = args[0]
            expr = f"{1 - len(xs)!r}" + "".join(f" + (1 * {values[x]})" for x in xs)
            lines.append(f"      const {target} = Math.max(0, {expr});")
        elif op == "max":
            a, b = args
            if mode == "native":
                lines.append(f"      const {target} = Math.max({values[a]}, {values[b]});")
            else:
                diff = f"Math.max(0, (1 * {values[a]}) + (-1 * {values[b]}))"
                lines.append(f"      const {target} = (1 * {values[b]}) + (1 * {diff});")
        elif op == "abs":
            x = args[0]
            if mode == "native":
                lines.append(f"      const {target} = Math.abs({values[x]});")
            else:
                pos = f"Math.max(0, (1 * {values[x]}))"
                neg = f"Math.max(0, (-1 * {values[x]}))"
                lines.append(f"      const {target} = (1 * {pos}) + (1 * {neg});")
        elif op == "clip":
            x, lo, hi = args
            if mode == "native":
                lines.append(f"      const {target} = Math.min(Math.max({values[x]}, {float(lo)!r}), {float(hi)!r});")
            else:
                lo_u = f"Math.max(0, ({-float(lo)!r}) + (1 * {values[x]}))"
                hi_u = f"Math.max(0, ({-float(hi)!r}) + (1 * {values[x]}))"
                lines.append(f"      const {target} = ({float(lo)!r}) + (1 * {lo_u}) + (-1 * {hi_u});")
        elif op == "gate":
            x, g, m = args
            vm = float(m)
            if mode == "native":
                pos = f"Math.max(0, {values[x]} + {vm!r} * {values[g]} - {vm!r})"
                neg = f"Math.max(0, -{values[x]} + {vm!r} * {values[g]} - {vm!r})"
            else:
                pos = f"Math.max(0, ({-vm!r}) + (1 * {values[x]}) + ({vm!r} * {values[g]}))"
                neg = f"Math.max(0, ({-vm!r}) + (-1 * {values[x]}) + ({vm!r} * {values[g]}))"
            lines.append(f"      const {target} = (1 * {pos}) + (-1 * {neg});")
        elif op == "ramp":
            x, inv_w, scale_bias = args
            scale = f"({float(scale_bias)!r} + {float(inv_w)!r} * {values[x]})"
            if mode == "native":
                lines.append(f"      const {target} = Math.min(Math.max({scale}, 0), 1);")
            else:
                lo_u = f"Math.max(0, (1 * {scale}))"
                hi_u = f"Math.max(0, (1 * {scale}) + (-1))"
                lines.append(f"      const {target} = (1 * {lo_u}) + (-1 * {hi_u});")
        elif op == "mux":
            x, y, g, one, m = args
            vm = float(m)
            if mode == "native":
                pos = f"Math.max(0, {values[x]} + {vm!r} * {values[g]} - {vm!r})"
                neg = f"Math.max(0, -{values[x]} + {vm!r} * {values[g]} - {vm!r})"
                yes = f"({pos} - {neg})"
                no_bit = f"({values[one]} - {values[g]})"
                pos2 = f"Math.max(0, {values[y]} + {vm!r} * {no_bit} - {vm!r})"
                neg2 = f"Math.max(0, -{values[y]} + {vm!r} * {no_bit} - {vm!r})"
            else:
                pos = f"Math.max(0, ({-vm!r}) + (1 * {values[x]}) + ({vm!r} * {values[g]}))"
                neg = f"Math.max(0, ({-vm!r}) + (-1 * {values[x]}) + ({vm!r} * {values[g]}))"
                yes = f"((1 * {pos}) + (-1 * {neg}))"
                no_bit = f"((1 * {values[one]}) + (-1 * {values[g]}))"
                pos2 = f"Math.max(0, ({-vm!r}) + (1 * {values[y]}) + ({vm!r} * {no_bit}))"
                neg2 = f"Math.max(0, ({-vm!r}) + (-1 * {values[y]}) + ({vm!r} * {no_bit}))"
            lines.append(f"      const {target} = (1 * {yes}) + (1 * ({pos2} - {neg2}));")
        else:
            raise ValueError(f"unknown op {op!r}")
        values[out_index] = target

    for i in range(net.state_size):
        src = net.recurrence[i]
        lines.append(f"      memory[{i}] = {values[src]};")
    for i, out in enumerate(net.outputs):
        lines.append(f"      output[{i}] = Math.max(-1, Math.min(1, {values[out]}));")
    lines.append("      return output;")
    lines.append("    },")
    lines.append("  };")
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def emit_program_js_file(net: Net, calls: Sequence[Call], path: Path, mode: str = "native") -> Path:
    path.write_text(emit_program_js(net, calls, mode=mode))
    return path
