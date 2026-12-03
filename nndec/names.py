"""Readable names for external inputs.

Only used to make recovered code legible.  Nothing in the recognisers depends
on it.
"""

from __future__ import annotations

from typing import Dict, List

from . import observation as obs


def _build_observation_names() -> List[str]:
    names: List[str] = []
    for field in obs.SELF_FIELDS:
        names.append(f"self.{field}")
    for i, deg in enumerate(obs.RAY_ANGLES_DEG):
        names.append(f"rayDist[{deg}]")
    for i, deg in enumerate(obs.RAY_ANGLES_DEG):
        names.append(f"rayFloor[{deg}]")
    for goal in obs.GOAL_NAMES:
        for field in obs.GOAL_FIELDS:
            names.append(f"goal.{goal}.{field}")
    for slot in range(obs.ENEMY_SLOTS):
        for field in obs.ENEMY_FIELDS:
            names.append(f"enemy[{slot}].{field}")
    for slot in range(obs.ALLY_SLOTS):
        for field in obs.ALLY_FIELDS:
            names.append(f"ally[{slot}].{field}")
    for field in ("level", "sin", "cos"):
        names.append(f"hurt.{field}")
    for field in ("level", "sin", "cos"):
        names.append(f"sound.{field}")
    return names


OBS_NAMES = _build_observation_names()
STATE_NAMES = ["clockCos", "clockSin", "started", "patrol", "threat"]


def input_names(input_size: int) -> List[str]:
    if input_size == len(OBS_NAMES):
        return list(OBS_NAMES)
    return [f"x[{i}]" for i in range(input_size)]


def state_names(state_size: int) -> List[str]:
    if state_size == len(STATE_NAMES):
        return list(STATE_NAMES)
    return [f"state[{i}]" for i in range(state_size)]
