"""Compare the recovered program against the original source program.

Ground truth is the call list that ``build-weights.mjs`` executes.  If the
decompiler recovers the same sequence of helper calls, it has recovered the
*program*, not merely a network that computes the same function.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nndec.decompile import decompile  # noqa: E402
from nndec.net import load_weights_js  # noqa: E402
from nndec.reference_policy import construct_reference  # noqa: E402

JS_ARTIFACT = Path.home() / "work" / "hardwired-ref" / "src" / "brain" / "weights.generated.js"


def main():
    source_builder = construct_reference()
    source_net = source_builder.finish()
    js_net = load_weights_js(str(JS_ARTIFACT))

    prog = decompile(js_net)

    src_calls = source_builder.calls
    rec_calls = prog.plain_calls()

    print(f"source calls   : {len(src_calls)}")
    print(f"recovered calls: {len(rec_calls)}")

    src_hist = Counter(c.op for c in src_calls)
    rec_hist = Counter(c.op for c in prog.calls and [r.call for r in prog.calls])
    print("\nper-op inventory (source vs recovered):")
    print(f"{'op':10s} {'source':>7s} {'recovered':>10s}  match")
    for op in sorted(set(src_hist) | set(rec_hist)):
        s, r = src_hist.get(op, 0), rec_hist.get(op, 0)
        print(f"{op:10s} {s:7d} {r:10d}  {'YES' if s == r else 'NO'}")

    # exact sequence comparison
    mismatches = []
    for i, (a, b) in enumerate(zip(src_calls, rec_calls)):
        if a.op != b.op or a.args != b.args:
            mismatches.append((i, a, b))
    print(f"\nsequence mismatches: {len(mismatches)}")
    for i, a, b in mismatches[:5]:
        print(f"  [{i}] source={a.op}{a.args}")
        print(f"       recovered={b.op}{b.args}")

    exact = not mismatches and len(src_calls) == len(rec_calls)
    print(f"\nPROGRAM RECOVERY: {'EXACT' if exact else 'INCOMPLETE'}")
    return 0 if exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
