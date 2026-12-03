"""Network IR for sparse affine/ReLU DAGs in the HARDWIRED wire format.

The wire format is what ``tools/brain/build-weights.mjs`` emits:

    offsets      CSR offsets into sources/weights, one entry per unit + 1
    sources      source index of every stored connection
    weights      coefficient of every stored connection
    biases       one bias per unit
    activations  0 = identity, 1 = ReLU

Unit ``n`` lives at activation index ``base + n``. Indices below ``base`` are
external: ``0 .. inputSize-1`` are observation inputs and
``inputSize .. inputSize+stateSize-1`` are recurrent state read from the
previous step.

The decompiler never reads unit names. Names exist only as ground truth for
scoring, so that "recovered the circuit" means recovered from the coefficients.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

IDENTITY = 0
RELU = 1

_NETWORK_RE = re.compile(r"export const NETWORK\s*=\s*(\{.*?\});", re.DOTALL)


@dataclass
class Unit:
    """One sparse affine row, optionally followed by ReLU."""

    index: int
    terms: List[Tuple[int, float]]
    bias: float
    act: int
    name: Optional[str] = None

    @property
    def is_relu(self) -> bool:
        return self.act == RELU

    @property
    def weight_map(self) -> Dict[int, float]:
        return {src: w for src, w in self.terms}

    def sources(self) -> List[int]:
        return [src for src, _ in self.terms]

    def weights(self) -> List[float]:
        return [w for _, w in self.terms]

    def term_for(self, src: int) -> Optional[float]:
        for s, w in self.terms:
            if s == src:
                return w
        return None

    def degree(self) -> int:
        return len(self.terms)


@dataclass
class Net:
    """A sparse affine/ReLU DAG with optional recurrent state."""

    input_size: int
    state_size: int
    units: List[Unit]
    outputs: List[int] = field(default_factory=list)
    recurrence: List[int] = field(default_factory=list)
    readouts: List[Tuple[str, int]] = field(default_factory=list)
    blocks: List[dict] = field(default_factory=list)
    names: Optional[List[str]] = None

    @property
    def base(self) -> int:
        return self.input_size + self.state_size

    def __len__(self) -> int:
        return len(self.units)

    def unit(self, index: int) -> Unit:
        """Unit by activation index (base + row)."""
        if index < self.base:
            raise IndexError(f"activation index {index} is external, not a unit")
        return self.units[index - self.base]

    def is_external(self, index: int) -> bool:
        return index < self.base

    def input_index(self, i: int) -> int:
        return i

    def state_index(self, i: int) -> int:
        return self.input_size + i

    def input_units(self) -> List[Unit]:
        return self.units

    def external(self) -> List[int]:
        return list(range(self.base))

    def consumers(self) -> Dict[int, List[int]]:
        """Map source activation index -> list of unit rows that read it."""
        out: Dict[int, List[int]] = {}
        for row, unit in enumerate(self.units):
            for src, _ in unit.terms:
                out.setdefault(src, []).append(row)
        return out

    def depth(self) -> int:
        """Longest dependency chain over unit rows."""
        depth = [0] * len(self.units)
        for row, unit in enumerate(self.units):
            best = 0
            for src, _ in unit.terms:
                if src >= self.base:
                    best = max(best, depth[src - self.base] + 1)
            depth[row] = best
        return max(depth) if depth else 0

    def parameter_count(self) -> int:
        return sum(len(u.terms) for u in self.units) + len(self.units)


def net_from_arrays(
    input_size: int,
    state_size: int,
    offsets: Sequence[int],
    sources: Sequence[int],
    weights: Sequence[float],
    biases: Sequence[float],
    activations: Sequence[int],
    outputs: Optional[Sequence[int]] = None,
    recurrence: Optional[Sequence[int]] = None,
    names: Optional[Sequence[str]] = None,
    readouts: Optional[Sequence[Tuple[str, int]]] = None,
    blocks: Optional[Sequence[dict]] = None,
) -> Net:
    """Build a :class:`Net` from the raw CSR arrays."""
    units: List[Unit] = []
    for row in range(len(biases)):
        lo, hi = offsets[row], offsets[row + 1]
        terms = [(int(sources[j]), float(weights[j])) for j in range(lo, hi)]
        unit_name = names[row] if names is not None and row < len(names) else None
        units.append(
            Unit(index=input_size + state_size + row, terms=terms, bias=float(biases[row]), act=int(activations[row]), name=unit_name)
        )
    return Net(
        input_size=input_size,
        state_size=state_size,
        units=units,
        outputs=list(outputs or []),
        recurrence=list(recurrence or []),
        readouts=list(readouts or []),
        blocks=list(blocks or []),
        names=list(names) if names is not None else None,
    )


def net_from_dict(data: dict, keep_names: bool = False) -> Net:
    """Build a :class:`Net` from the decoded ``NETWORK`` object."""
    return net_from_arrays(
        input_size=int(data["inputSize"]),
        state_size=int(data["stateSize"]),
        offsets=data["offsets"],
        sources=data["sources"],
        weights=data["weights"],
        biases=data["biases"],
        activations=data["activations"],
        outputs=data.get("outputs", []),
        recurrence=data.get("recurrence", []),
        names=data.get("nodes") if keep_names else None,
        readouts=[tuple(r) for r in data.get("readouts", [])],
        blocks=data.get("blocks", []),
    )


def load_weights_js(path: str, keep_names: bool = False) -> Net:
    """Parse a ``weights.generated.js`` module into a :class:`Net`."""
    raw = open(path, "r", encoding="utf-8").read()
    match = _NETWORK_RE.search(raw)
    if not match:
        raise ValueError(f"no 'export const NETWORK = {...};' found in {path}")
    data = json.loads(match.group(1))
    return net_from_dict(data, keep_names=keep_names)


def to_wire(net: Net, names: Optional[Sequence[str]] = None) -> dict:
    """Serialise a :class:`Net` back to the wire format."""
    offsets = [0]
    sources: List[int] = []
    weights: List[float] = []
    biases: List[float] = []
    activations: List[int] = []
    for unit in net.units:
        for src, w in unit.terms:
            sources.append(src)
            weights.append(w)
        offsets.append(len(sources))
        biases.append(unit.bias)
        activations.append(unit.act)
    node_names = list(names) if names is not None else (net.names or [f"u{i}" for i in range(len(net.units))])
    return {
        "inputSize": net.input_size,
        "stateSize": net.state_size,
        "base": net.base,
        "nodes": node_names,
        "blocks": net.blocks,
        "offsets": offsets,
        "sources": sources,
        "weights": weights,
        "biases": biases,
        "activations": activations,
        "outputs": list(net.outputs),
        "recurrence": list(net.recurrence),
        "readouts": [list(r) for r in net.readouts],
        "parameters": len(weights) + len(biases),
    }


def evaluate(net: Net, inputs: Sequence[float], memory: Optional[Sequence[float]] = None) -> Tuple[List[float], List[float]]:
    """Exact float64 reference evaluation, mirroring ``src/brain/runtime.js``.

    Returns ``(outputs, new_memory)`` where outputs are clamped to [-1, 1]
    exactly like the HARDWIRED runtime.
    """
    mem = list(memory) if memory is not None else [0.0] * net.state_size
    values = [0.0] * (net.base + len(net.units))
    for i, v in enumerate(inputs):
        values[i] = v
    for i, v in enumerate(mem):
        values[net.input_size + i] = v
    for row, unit in enumerate(net.units):
        total = unit.bias
        for src, w in unit.terms:
            total += w * values[src]
        values[net.base + row] = max(0.0, total) if unit.act == RELU else total
    new_mem = [values[net.recurrence[i]] for i in range(net.state_size)] if net.recurrence else [0.0] * net.state_size
    outs = [max(-1.0, min(1.0, values[o])) for o in net.outputs]
    return outs, new_mem
