"""Render a sparse network as text for a language model, and parse the answer.

The language model is given *only* the weights -- no unit names, no source
program -- and is asked to write the DSL call list back.  Whatever it writes
is recompiled with the exact forward compiler of :mod:`nndec.dsl` and compared
with the original network, so the model's answer is scored by arithmetic rather
than by its own opinion.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Sequence, Tuple

from .dsl import Call
from .net import Net

HELPERS = """constant(v)        1 unit   no terms, bias v
lin(terms, bias)   1 unit   identity activation
relu(terms, bias)  1 unit   ReLU activation
not(one, a)        1 unit   [(one,+1), (a,-1)], bias 0
sub(a, b)          1 unit   [(a,+1), (b,-1)], bias 0
and(xs)            1 unit   n terms of +1, bias 1-n
max(a, b)          2 units  relu(a-b) then lin(b, relu(a-b))
abs(x)             3 units  relu(x), relu(-x), lin(+,+)
clip(x, lo, hi)    3 units  relu(x-lo), relu(x-hi), lin(lo, -hi)
gate(x, g, M)      3 units  relu(x+Mg-M), relu(-x+Mg-M), lin(+,-)
ramp(x, w, b)      4 units  lin(x/w, b) then clip(., 0, 1)
mux(x, y, g, one, M) 8 units  gate(x,g) + not(g) + gate(y,1-g) + sum"""


def _fmt(value: float) -> str:
    return repr(float(value))


def render_net(net: Net) -> str:
    """Render the network as a compact list of rows.

    Activation indices are used throughout: inputs are ``0..input_size-1``,
    state units follow, and the hidden units are ``base + row``.  Those are the
    same indices the DSL takes as arguments, so the model's answer can be
    recompiled without any renumbering.
    """
    base = net.base
    lines = [
        f"inputs={net.input_size} state={net.state_size} units={len(net.units)}",
        f"activation indices: inputs 0..{net.input_size - 1}"
        + (f", state {net.input_size}..{base - 1}" if net.state_size else "")
        + f", units {base}..{base + len(net.units) - 1} (listed in order below)",
    ]
    for unit in net.units:
        idx = unit.index
        kind = "relu" if unit.is_relu else "lin"
        terms = ",".join(f"{src}:{_fmt(w)}" for src, w in unit.terms)
        if not terms:
            terms = "-"
        lines.append(f"{idx}: {kind} b={_fmt(unit.bias)} terms=[{terms}]")
    if net.outputs:
        lines.append(f"outputs={net.outputs}")
    return "\n".join(lines)


PROMPT_TEMPLATE = """You are decompiling a compiled neural network back into the source program that produced it.

The network below is a sparse DAG of affine/ReLU rows.  Each row was emitted by
one of these source helpers, in the order the helpers were called:

{helpers}

The helper footprints (which rows each helper writes) are:

{footprints}

Read the rows and reconstruct the sequence of helper calls, in order.

Rules:
- Each helper writes a fixed, contiguous block of rows.  The blocks tile the row list exactly.
- Use the activation indices shown on the left of each row.
- Argument conventions, exactly:
  constant(v)                 args: [v]                       (v is the bias value)
  lin(terms, bias)            args: [[[src, w], ...], bias]
  relu(terms, bias)           args: [[[src, w], ...], bias]
  not(one, a)                 args: [one, a]
  sub(a, b)                   args: [a, b]
  and(xs)                     args: [[src, ...]]
  max(a, b)                   args: [a, b]
  abs(x)                      args: [x]
  clip(x, lo, hi)             args: [x, lo, hi]
  gate(x, g, M)               args: [x, g, M]
  ramp(x, w, b)               args: [x, w, b]   (w is the stored 1/width, b the stored -t/width)
  mux(x, y, g, one, M)        args: [x, y, g, one, M]
- For ramp, the first row of its block is lin(x*w, b); recover w and b from that row directly.
- For and, the row has n terms of coefficient +1 and bias 1-n; the argument list is the source indices.
- For not, the first term is the network's constant-1 unit (a row with no terms and bias 1).
- For mux, the "one" argument is that same constant-1 unit.

Answer with JSON only, no prose, no markdown fence:

{{"calls": [{{"op": "<helper>", "args": [...]}}, ...]}}

Network:

{network}
"""


FOOTPRINTS = """constant : one row, no terms, bias v
lin      : one row, identity activation, bias b, terms as listed
relu     : one row, ReLU activation, bias b, terms as listed
not      : one row, terms [(one,+1),(a,-1)], bias 0
sub      : one row, terms [(a,+1),(b,-1)], bias 0
and      : one row, terms [(x1,+1),...], bias 1-n
max      : two rows -- relu(a-b) with bias 0, then lin(b, relu(a-b)) with bias 0
abs      : three rows -- relu(x), relu(-x), then lin(relu(x), relu(-x))
clip     : three rows -- relu(x-lo), relu(x-hi), then lin(lo, -hi)
gate     : three rows -- relu(x+Mg-M), relu(-x+Mg-M), then lin(first, -second)
ramp     : four rows -- lin(x*w, b), then clip(that, 0, 1)
mux      : eight rows -- gate(x,g), not(g), gate(y,1-g), and the sum"""


def build_prompt(net: Net) -> str:
    return PROMPT_TEMPLATE.format(
        helpers=HELPERS,
        footprints=FOOTPRINTS,
        network=render_net(net),
    )


# ---------------------------------------------------------------------------
# parsing the model's answer
# ---------------------------------------------------------------------------


def _extract_json(text: str) -> Optional[dict]:
    """Pull the first JSON object out of a model answer."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.+?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def parse_calls(text: str) -> Tuple[List[Call], Optional[str]]:
    """Parse the model's answer into DSL calls.

    Returns the calls and an error string if the answer could not be used.
    """
    obj = _extract_json(text)
    if obj is None:
        return [], "no JSON object found in the answer"
    raw = obj.get("calls")
    if raw is None and isinstance(obj, list):
        raw = obj
    if not isinstance(raw, list):
        return [], "answer has no 'calls' list"
    calls: List[Call] = []
    for item in raw:
        if not isinstance(item, dict):
            return calls, f"call entry is not an object: {item!r}"
        op = item.get("op")
        args = item.get("args")
        if not isinstance(op, str) or args is None:
            return calls, f"call entry missing op/args: {item!r}"
        try:
            args = _coerce_args(op, args)
        except Exception as exc:  # pragma: no cover - defensive
            return calls, f"bad args for {op}: {exc}"
        calls.append(Call(op=op, args=args))
    return calls, None


def _coerce_args(op: str, args):
    if op in ("lin", "relu"):
        terms = [(int(src), float(w)) for src, w in args[0]]
        return (tuple(terms), float(args[1]))
    if op == "constant":
        return (float(args[0]),)
    if op == "and":
        return (tuple(int(a) for a in args[0]),)
    if op in ("sub", "max"):
        return (int(args[0]), int(args[1]))
    if op == "abs":
        return (int(args[0]),)
    if op == "not":
        return (int(args[0]), int(args[1]))
    if op == "clip":
        return (int(args[0]), float(args[1]), float(args[2]))
    if op == "gate":
        return (int(args[0]), int(args[1]), float(args[2]))
    if op == "ramp":
        return (int(args[0]), float(args[1]), float(args[2]))
    if op == "mux":
        return (int(args[0]), int(args[1]), int(args[2]), int(args[3]), float(args[4]))
    raise ValueError(f"unknown op {op!r}")


def calls_to_json(calls: Sequence[Call]) -> str:
    out = []
    for c in calls:
        args = c.args
        if c.op in ("lin", "relu"):
            payload = {"op": c.op, "args": [[[int(s), float(w)] for s, w in args[0]], float(args[1])]}
        elif c.op == "and":
            payload = {"op": c.op, "args": [[int(a) for a in args[0]]]}
        elif c.op == "constant":
            payload = {"op": c.op, "args": [float(args[0])]}
        elif c.op in ("sub", "max", "abs", "not"):
            payload = {"op": c.op, "args": [int(a) for a in args]}
        elif c.op in ("clip", "gate", "ramp"):
            payload = {"op": c.op, "args": [int(args[0]), float(args[1]), float(args[2])]}
        elif c.op == "mux":
            payload = {"op": c.op, "args": [int(args[0]), int(args[1]), int(args[2]), int(args[3]), float(args[4])]}
        else:
            raise ValueError(c.op)
        out.append(payload)
    return json.dumps({"calls": out}, indent=1)


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------


def score_against(net: Net, calls: Sequence[Call], reference_calls: Optional[Sequence[Call]] = None) -> Dict:
    """Recompile the model's calls and compare with the original network.

    Three levels of agreement are reported, because they are very different
    claims:

    * ``unit_exact`` -- every row identical (act, bias, terms, order).
    * ``function_exact`` -- the recompiled network computes the same function.
    * ``op_sequence_identical`` -- the same helper names in the same order.
    """
    from .dsl import compile_calls

    result: Dict = {
        "calls": len(calls),
        "ops": [c.op for c in calls],
        "unit_exact": False,
        "function_exact": False,
        "op_sequence_identical": False,
        "error": None,
    }
    if reference_calls is not None:
        result["reference_ops"] = [c.op for c in reference_calls]
        result["op_sequence_identical"] = bool(
            len(calls) == len(reference_calls) and all(a.op == b.op for a, b in zip(calls, reference_calls))
        )
    try:
        rebuilt = compile_calls(
            list(calls),
            net.input_size,
            net.state_size,
            outputs=net.outputs or None,
            recurrence=net.recurrence or None,
            readouts=net.readouts or None,
        )
    except Exception as exc:
        result["error"] = f"recompile failed: {exc}"
        return result

    result["rebuilt_units"] = len(rebuilt.units)
    result["original_units"] = len(net.units)
    if len(rebuilt.units) == len(net.units):
        same = all(
            a.act == b.act and a.bias == b.bias and a.terms == b.terms
            for a, b in zip(rebuilt.units, net.units)
        )
        result["unit_exact"] = bool(same)
        if not same:
            diffs = []
            for a, b in zip(rebuilt.units, net.units):
                if a.act != b.act or a.bias != b.bias or a.terms != b.terms:
                    diffs.append(
                        {
                            "row": a.index,
                            "original": {"act": a.act, "bias": a.bias, "terms": a.terms},
                            "rebuilt": {"act": b.act, "bias": b.bias, "terms": b.terms},
                        }
                    )
            result["first_differences"] = diffs[:3]
            result["differing_rows"] = len(diffs)

    # functional comparison on random probes, using the exact float64 runtime
    try:
        import numpy as np

        from .net import evaluate

        rng = np.random.default_rng(7)
        worst = 0.0
        for _ in range(6):
            probes = rng.normal(0, 1, size=net.input_size + net.state_size).tolist()
            a_out, a_mem = evaluate(net, probes[: net.input_size], probes[net.input_size :] or None)
            b_out, b_mem = evaluate(rebuilt, probes[: net.input_size], probes[net.input_size :] or None)
            if a_out and b_out:
                worst = max(worst, max(abs(a - b) for a, b in zip(a_out, b_out)))
            worst = max(worst, max((abs(a - b) for a, b in zip(a_mem, b_mem)), default=0.0))
        result["max_abs_error"] = float(worst)
        result["function_exact"] = bool(worst == 0.0)
        result["function_close"] = bool(worst < 1e-9)
    except Exception as exc:  # pragma: no cover - defensive
        result["functional_error"] = str(exc)
    return result
