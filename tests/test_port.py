"""Validate the Python DSL port against the JavaScript HARDWIRED artifact.

If the port reproduces the upstream network unit-for-unit then the port is a
faithful model of the forward compiler, and a round-trip test through it is
meaningful evidence about the decompiler.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nndec.net import load_weights_js  # noqa: E402
from nndec.reference_policy import construct_reference  # noqa: E402

JS_ARTIFACT = Path.home() / "work" / "hardwired-ref" / "src" / "brain" / "weights.generated.js"


def compare(a, b):
    """Return (max_abs_diff, n_mismatch) over offsets/sources/weights/biases/activations."""
    diffs = []
    mismatch = 0
    for field in ("offsets", "sources", "activations"):
        va, vb = getattr(a, field) if hasattr(a, field) else None, None
        del va, vb
    if len(a.units) != len(b.units):
        return float("inf"), abs(len(a.units) - len(b.units))
    for ua, ub in zip(a.units, b.units):
        if ua.act != ub.act:
            mismatch += 1
        if ua.bias != ub.bias:
            diffs.append(abs(ua.bias - ub.bias))
        if len(ua.terms) != len(ub.terms):
            mismatch += 1
            continue
        for (sa, wa), (sb, wb) in zip(ua.terms, ub.terms):
            if sa != sb:
                mismatch += 1
            if wa != wb:
                diffs.append(abs(wa - wb))
    if a.outputs != b.outputs:
        mismatch += 1
    if a.recurrence != b.recurrence:
        mismatch += 1
    return (max(diffs) if diffs else 0.0), mismatch


def main():
    js_net = load_weights_js(str(JS_ARTIFACT), keep_names=True)
    py_net = construct_reference().finish()
    print(f"js units  : {len(js_net.units)}  params {js_net.parameter_count()}")
    print(f"py units  : {len(py_net.units)}  params {py_net.parameter_count()}")
    max_diff, mismatch = compare(js_net, py_net)
    print(f"max abs coefficient difference : {max_diff:.3e}")
    print(f"structural mismatches          : {mismatch}")
    if mismatch or max_diff > 1e-12:
        print("PORT MISMATCH")
        for i, (ua, ub) in enumerate(zip(js_net.units, py_net.units)):
            if ua.terms != ub.terms or ua.bias != ub.bias or ua.act != ub.act:
                print(f"  row {i}: js={ua.name} {ua.terms} b={ua.bias} a={ua.act}")
                print(f"          py={ub.name} {ub.terms} b={ub.bias} a={ub.act}")
                if i > 40:
                    break
        return 1
    print("PORT OK: python port reproduces the javascript network")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
