"""The decompiler: sparse ReLU DAG -> recovered program.

Pipeline:

1. segment the unit sequence into contiguous footprints of known helpers
   (dynamic programming, so a partial match can never strand the rest);
2. label each footprint with the helper it represents;
3. re-compile the recovered calls and compare with the original arrays.

Step 3 is the round trip.  It is exact by construction for single-unit calls
and verified numerically for multi-unit ones, because every multi-unit helper
expansion is the same code the forward compiler used.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .dsl import Call, compile_calls
from .emit import emit_javascript, emit_python
from .net import Net, evaluate
from .recognizers import Candidate, candidates_at


@dataclass
class RecoveredCall:
    """One recovered helper call and the units it owns."""

    call: Call
    kind: str
    row_start: int
    length: int
    detail: str = ""
    output_index: int = 0

    @property
    def unit_rows(self) -> List[int]:
        return list(range(self.row_start, self.row_start + self.length))


@dataclass
class Decompiled:
    net: Net
    calls: List[RecoveredCall]
    one: Optional[int]
    segmentation_exact: bool = True

    def plain_calls(self) -> List[Call]:
        return [r.call for r in self.calls]

    def recompile(self) -> Net:
        return compile_calls(
            self.plain_calls(),
            self.net.input_size,
            self.net.state_size,
            outputs=self.net.outputs,
            recurrence=self.net.recurrence,
            readouts=self.net.readouts,
        )

    def kind_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for r in self.calls:
            counts[r.kind] = counts.get(r.kind, 0) + 1
        return counts

    def unit_kind_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for r in self.calls:
            counts[r.kind] = counts.get(r.kind, 0) + r.length
        return counts

    def emit_python(self, header: str = "") -> str:
        return emit_python(self, header)

    def emit_javascript(self, header: str = "") -> str:
        return emit_javascript(self, header)


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------


def _segment_with_one(net: Net, one: Optional[int]) -> Optional[List[Candidate]]:
    n = len(net.units)
    memo: Dict[int, Optional[List[Candidate]]] = {}

    def solve(row: int) -> Optional[List[Candidate]]:
        if row == n:
            return []
        if row in memo:
            return memo[row]
        memo[row] = None
        for cand in candidates_at(net, row, one):
            if row + cand.length > n:
                continue
            tail = solve(row + cand.length)
            if tail is not None:
                memo[row] = [cand] + tail
                break
        return memo[row]

    return solve(0)


def _constant_one_candidates(net: Net) -> List[int]:
    return [u.index for u in net.units if len(u.terms) == 0 and abs(u.bias - 1.0) <= 1e-12]


def _arrays_equal(a: Net, b: Net) -> Tuple[bool, str]:
    if len(a.units) != len(b.units):
        return False, f"unit count {len(a.units)} != {len(b.units)}"
    for i, (ua, ub) in enumerate(zip(a.units, b.units)):
        if ua.act != ub.act:
            return False, f"row {i}: activation {ua.act} != {ub.act}"
        if ua.bias != ub.bias:
            return False, f"row {i}: bias {ua.bias!r} != {ub.bias!r}"
        if len(ua.terms) != len(ub.terms):
            return False, f"row {i}: degree {len(ua.terms)} != {len(ub.terms)}"
        for (sa, wa), (sb, wb) in zip(ua.terms, ub.terms):
            if sa != sb or wa != wb:
                return False, f"row {i}: connection ({sa},{wa!r}) != ({sb},{wb!r})"
    if a.outputs != b.outputs:
        return False, "outputs differ"
    if a.recurrence != b.recurrence:
        return False, "recurrence differs"
    return True, "identical"


def decompile(net: Net, strict: bool = True) -> Decompiled:
    """Recover a program from ``net``.

    ``strict`` requires the re-compiled network to match the original arrays
    exactly; otherwise the best-effort segmentation is returned anyway.
    """
    best: Optional[Decompiled] = None
    for one in _constant_one_candidates(net) or [None]:
        cands = _segment_with_one(net, one)
        if cands is None:
            continue
        calls: List[RecoveredCall] = []
        for cand in cands:
            row = None
            for r in calls:
                pass
            calls.append(
                RecoveredCall(
                    call=cand.call,
                    kind=cand.kind,
                    row_start=-1,
                    length=cand.length,
                    detail=cand.detail,
                )
            )
        # fill row_start in order
        cursor = 0
        for rec in calls:
            rec.row_start = cursor
            rec.output_index = net.base + cursor + rec.length - 1
            cursor += rec.length
        prog = Decompiled(net=net, calls=calls, one=one)
        recompiled = prog.recompile()
        ok, why = _arrays_equal(recompiled, net)
        prog.segmentation_exact = ok
        if ok:
            return prog
        if best is None:
            best = prog
    if best is None:
        raise ValueError("no segmentation found")
    if strict:
        raise ValueError(f"round trip not exact: {_arrays_equal(best.recompile(), net)[1]}")
    return best


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def _random_inputs(net: Net, n: int, seed: int) -> List[List[float]]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        row = []
        for _ in range(net.input_size):
            mode = rng.random()
            if mode < 0.5:
                row.append(rng.uniform(0.0, 1.0))
            elif mode < 0.8:
                row.append(rng.uniform(-1.0, 1.0))
            else:
                row.append(rng.uniform(-3.0, 3.0))
        out.append(row)
    return out


def verify_functional(net: Net, prog: Decompiled, probes: int = 200, seed: int = 12345, steps: int = 3) -> dict:
    """Run the original network and the emitted code side by side.

    The emitted Python is executed as written, so this checks the *code*, not
    an internal representation of it.
    """
    code = prog.emit_python()
    namespace: Dict[str, object] = {}
    exec(compile(code, "<recovered>", "exec"), namespace)
    forward = namespace["forward"]

    max_abs = 0.0
    max_rel = 0.0
    exact = 0
    total = 0
    state = [0.0] * net.state_size
    for x in _random_inputs(net, probes, seed):
        for _ in range(steps):
            ref_out, ref_state = evaluate(net, x, state)
            got_out, got_state = forward(list(x), list(state))
            for a, b in zip(ref_out, got_out):
                total += 1
                if a == b:
                    exact += 1
                d = abs(a - b)
                max_abs = max(max_abs, d)
                denom = max(1e-12, abs(a))
                max_rel = max(max_rel, d / denom)
            for a, b in zip(ref_state, got_state):
                total += 1
                if a == b:
                    exact += 1
                d = abs(a - b)
                max_abs = max(max_abs, d)
                denom = max(1e-12, abs(a))
                max_rel = max(max_rel, d / denom)
            state = ref_state
    return {
        "probes": probes,
        "steps": steps,
        "values_compared": total,
        "bitwise_equal": exact,
        "bitwise_equal_fraction": exact / total if total else 0.0,
        "max_abs_error": max_abs,
        "max_rel_error": max_rel,
        "round_trip_exact": prog.segmentation_exact,
    }
