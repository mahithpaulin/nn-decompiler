"""Locate the first unit whose recovered expression disagrees with the network."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nndec.decompile import decompile  # noqa: E402
from nndec.net import evaluate, load_weights_js  # noqa: E402
from nndec.recognizers import match_clip, match_max, match_abs, match_gate, match_ramp, match_mux  # noqa: E402

JS_ARTIFACT = Path.home() / "work" / "hardwired-ref" / "src" / "brain" / "weights.generated.js"


def main():
    net = load_weights_js(str(JS_ARTIFACT))
    prog = decompile(net)

    # --- why do multi-unit motifs not fire? find the first clip footprint.
    base = net.base
    for row in range(len(net.units) - 3):
        u = net.units[row]
        # a clip output is a lin with terms (+1,-1)
        if u.act == 0 and len(u.terms) == 2:
            (s0, w0), (s1, w1) = u.terms
            if w0 == 1.0 and w1 == -1.0:
                lo_u = net.units[s0 - base] if s0 >= base else None
                hi_u = net.units[s1 - base] if s1 >= base else None
                if lo_u is None or hi_u is None:
                    continue
                if lo_u.act == 1 and hi_u.act == 1 and len(lo_u.terms) == 1 and len(hi_u.terms) == 1:
                    if lo_u.terms[0][0] != hi_u.terms[0][0]:
                        continue
                    print(f"row {row} looks like a clip output {u.name}")
                    print(f"  clip footprint starts at row {s0 - base}; match_clip -> {match_clip(net.units, s0 - base)}")
                    print(f"  lo_u terms {lo_u.terms} bias {lo_u.bias}")
                    print(f"  hi_u terms {hi_u.terms} bias {hi_u.bias}")
                    print(f"  out terms {u.terms} bias {u.bias}")
                    break

    # --- compare unit values
    code = prog.emit_python()
    code = code.replace("    return [", "    return [", 1)
    code = code.replace("], new_state\n", "], new_state, locals()\n")
    ns = {}
    exec(compile(code, "<recovered>", "exec"), ns)
    forward = ns["forward"]

    import random

    rng = random.Random(7)
    x = [rng.uniform(0, 1) for _ in range(net.input_size)]
    ref_out, ref_state = evaluate(net, x)
    got_out, got_state, loc = forward(list(x), [0.0] * net.state_size)
    print(f"outputs ref={ref_out}")
    print(f"outputs got={got_out}")
    bad = 0
    for row, unit in enumerate(net.units):
        idx = base + row
        name = f"v{idx}"
        if name not in loc:
            continue
        # recompute the reference unit value
        values = [0.0] * (base + len(net.units))
        for i, v in enumerate(x):
            values[i] = v
        for r, u in enumerate(net.units):
            total = u.bias
            for src, w in u.terms:
                total += w * values[src]
            values[base + r] = max(0.0, total) if u.act == 1 else total
        if abs(values[idx] - loc[name]) > 1e-9:
            bad += 1
            if bad <= 5:
                print(f"row {row} ({unit.name}) ref={values[idx]!r} got={loc[name]!r}")
    print(f"mismatching units: {bad}")


if __name__ == "__main__":
    main()
