"""Decompile the upstream HARDWIRED brain and check the round trip."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nndec.decompile import decompile, verify_functional  # noqa: E402
from nndec.net import load_weights_js  # noqa: E402

JS_ARTIFACT = Path.home() / "work" / "hardwired-ref" / "src" / "brain" / "weights.generated.js"


def main():
    net = load_weights_js(str(JS_ARTIFACT))
    print(f"units={len(net.units)} params={net.parameter_count()} inputs={net.input_size} state={net.state_size}")
    prog = decompile(net)
    print(f"round trip exact: {prog.segmentation_exact}")
    print(f"recovered calls  : {len(prog.calls)}")
    counts = prog.kind_counts()
    for kind, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {kind:10s} {n:5d} calls")
    print("units by kind:")
    for kind, n in sorted(prog.unit_kind_counts().items(), key=lambda kv: -kv[1]):
        print(f"  {kind:10s} {n:5d} units")
    report = verify_functional(net, prog, probes=100, steps=4)
    for k, v in report.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
