"""Port of ``src/sim/observation.js`` -- the observation index contract."""

from __future__ import annotations

SELF_FIELDS = [
    "health", "ammo", "reloading", "overcharge", "grounded",
    "velForward", "velStrafe", "pitch", "sinYaw", "cosYaw",
    "posX", "posY", "posZ", "spawnProtect", "spread",
    "onTarget", "timeLeft", "scoreDiff", "overchargeWait", "stuck",
    "aggression", "caution", "discipline", "aliveRatio", "bias",
]
RAY_ANGLES_DEG = [0, 5, -5, 15, -15, 30, -30, 50, -50, 75, -75, 105, -105, 140, 180]
GOAL_NAMES = ["health", "overcharge", "contact", "ally", "north", "mid", "south", "enemyBase", "cover"]
GOAL_FIELDS = ["active", "sin", "cos", "dist"]
ENEMY_SLOTS = 3
ENEMY_FIELDS = ["present", "bearing", "sin", "cos", "pitch", "dist", "near", "angVel", "health", "facing", "overcharge"]
ALLY_SLOTS = 2
ALLY_FIELDS = ["present", "sin", "cos", "near", "health", "engaged"]


def _block(start: int, names):
    return {n: start + i for i, n in enumerate(names)}


_cursor = 0


def _reserve(n: int) -> int:
    global _cursor
    at = _cursor
    _cursor += n
    return at


SELF = _block(_reserve(len(SELF_FIELDS)), SELF_FIELDS)
RAY_DIST = _reserve(len(RAY_ANGLES_DEG))
RAY_FLOOR = _reserve(len(RAY_ANGLES_DEG))
GOALS = _reserve(len(GOAL_NAMES) * len(GOAL_FIELDS))
ENEMIES = _reserve(ENEMY_SLOTS * len(ENEMY_FIELDS))
ALLIES = _reserve(ALLY_SLOTS * len(ALLY_FIELDS))
HURT = _block(_reserve(3), ["level", "sin", "cos"])
SOUND = _block(_reserve(3), ["level", "sin", "cos"])
OBS_SIZE = _cursor

ACTION = {"forward": 0, "strafe": 1, "yaw": 2, "pitch": 3, "fire": 4, "jump": 5, "reload": 6}
ACTION_SIZE = 7


def goalIndex(name: str, field: str) -> int:
    return GOALS + GOAL_NAMES.index(name) * len(GOAL_FIELDS) + GOAL_FIELDS.index(field)


def enemyIndex(slot: int, field: str) -> int:
    return ENEMIES + slot * len(ENEMY_FIELDS) + ENEMY_FIELDS.index(field)


def allyIndex(slot: int, field: str) -> int:
    return ALLIES + slot * len(ALLY_FIELDS) + ALLY_FIELDS.index(field)


def E(slot: int, field: str) -> int:
    return enemyIndex(slot, field)


def G(name: str, field: str) -> int:
    return goalIndex(name, field)


def A(slot: int, field: str) -> int:
    return allyIndex(slot, field)
