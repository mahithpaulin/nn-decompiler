"""Python transcription of ``tools/brain/build-weights.mjs::construct()``.

This is the ground truth for the whole project: it is the *forward* direction of
HARDWIRED (gameplay code -> sparse ReLU network).  The decompiler has to
recover an equivalent program from the emitted network alone.

The transcription is validated in ``tests/test_port.py`` by compiling it with
:mod:`nndec.dsl` and comparing unit-for-unit with the JavaScript artifact that
ships in the upstream repository.
"""

from __future__ import annotations

import math
from typing import Dict, List

from . import observation as obs
from .dsl import Builder

STATE_NAMES = ["clockCos", "clockSin", "started", "patrol", "threat"]


def construct_reference() -> Builder:
    """Build the reference HARDWIRED brain with the Python DSL port."""
    S = obs.SELF
    HURT = obs.HURT
    SOUND = obs.SOUND
    E = obs.E
    G = obs.G
    A = obs.A
    RAY_FLOOR = obs.RAY_FLOOR

    b = Builder(obs.OBS_SIZE, len(STATE_NAMES))
    state = {n: obs.OBS_SIZE + i for i, n in enumerate(STATE_NAMES)}

    one = b.constant("one", 1)
    zero = b.constant("zero", 0)

    def sub(name, a, c):
        return b.sub(name, a, c)

    def clip(name, x, lo=0, hi=1):
        return b.clip(name, x, lo, hi)

    def ramp(name, x, t, width=0.02):
        return b.ramp(name, x, t, width)

    def not_(name, a):
        return b.not_(name, one, a)

    def and_(name, *xs):
        return b.and_(name, list(xs))

    def max_(name, a, c):
        return b.max_(name, a, c)

    def abs_(name, x):
        return b.abs_(name, x)

    def gate(name, x, g, m=1):
        return b.gate(name, x, g, m)

    def mux(name, x, y, g, m=1):
        return b.mux(name, x, y, g, one, m)

    def start(name):
        b.block(name)

    start("RECURRENT CLOCK")
    theta = 2 * math.pi / (3.2 * 20)
    init = not_("initialize", state["started"])
    clock_cos = b.lin("clock.cos", [(state["clockCos"], math.cos(theta)), (state["clockSin"], -math.sin(theta)), (init, 1)])
    clock_sin = b.lin("clock.sin", [(state["clockCos"], math.sin(theta)), (state["clockSin"], math.cos(theta))])

    start("TARGET TOURNAMENT")
    scores: List[int] = []
    for i in (0, 1, 2):
        scores.append(
            b.lin(
                f"target.{i}.score",
                [
                    (E(i, "present"), 4),
                    (E(i, "near"), 0.45),
                    (E(i, "health"), -0.25),
                    (abs_(f"target.{i}.offAxis", E(i, "bearing")), -0.4),
                    (E(i, "overcharge"), 0.1),
                ],
                0.22 if i == 0 else 0,
            )
        )
    g1 = ramp("target.challenger1", sub("target.diff1", scores[1], scores[0]), 0.01)
    best01 = max_("target.best01", scores[0], scores[1])
    g2 = ramp("target.challenger2", sub("target.diff2", scores[2], best01), 0.01)
    target: Dict[str, int] = {}
    for f in ["present", "bearing", "pitch", "dist", "near", "angVel", "sin", "cos"]:
        first = mux(f"target.{f}.01", E(1, f), E(0, f), g1)
        target[f] = mux(f"target.{f}", E(2, f), first, g2)
    fight = target["present"]
    no_fight = not_("noFight", fight)
    threat = max_("recentThreat", fight, b.lin("threat.decay", [(state["threat"], 1)], -0.05))

    start("SURVIVAL AND INTENT")
    risk = b.lin(
        "risk",
        [(S["health"], -1), (S["caution"], 0.25), (S["aggression"], -0.12), (E(1, "present"), 0.08), (E(2, "present"), 0.08)],
        0.22,
    )
    losing = ramp("losing", risk, 0)
    reload_danger = and_("reloadDanger", fight, S["reloading"])
    retreat = max_("RETREAT", and_("lowHealthFight", losing, fight), reload_danger)
    need_health = ramp("needHealth", b.lin("healthDeficit", [(S["health"], -1), (S["caution"], 0.12)], 0.55), 0)
    heal = and_("HEAL", G("health", "active"), need_health, max_("healPermission", no_fight, retreat))
    cover = and_("COVER", retreat, G("cover", "active"), not_("noHeal", heal))
    power = and_("POWER", not_("powerNoHeal", heal), not_("powerNoRetreat", retreat), G("overcharge", "active"))

    start("PATROL AND ROUTES")
    north = and_(
        "northPersona",
        ramp("escortAggression", S["aggression"], 0.7, 0.05),
        not_("rusher", ramp("rushAggression", S["aggression"], 0.85, 0.05)),
    )
    south = ramp("southPersona", S["caution"], 0.6, 0.05)
    lane: Dict[str, int] = {}
    for f in ["sin", "cos", "dist"]:
        lane[f] = mux(f"lane.{f}", G("south", f), mux(f"northOrMid.{f}", G("north", f), G("mid", f), north), south)
    reached_lane = not_("reachedLane", ramp("laneFar", lane["dist"], 0.035, 0.015))
    reached_base = not_("reachedBase", ramp("baseFar", G("enemyBase", "dist"), 0.04, 0.02))
    patrol = and_("patrol.next", max_("patrol.latch", state["patrol"], reached_lane), not_("patrol.return", reached_base))
    contact = and_(
        "CONTACT",
        G("contact", "active"),
        ramp("contactNotReached", G("contact", "dist"), 0.025),
        not_("flankFirst", and_("laneInitial", not_("notPatrol", patrol), max_("sideLane", north, south))),
    )
    soon = and_(
        "powerSoon",
        not_("waitLong", ramp("waitLongRamp", S["overchargeWait"], 0.12, 0.03)),
        not_("alreadyPowered", ramp("hasPower", S["overcharge"], 0)),
    )
    route: Dict[str, int] = {}
    for f in ["sin", "cos"]:
        x = mux(f"patrol.{f}", G("enemyBase", f), lane[f], patrol)
        x = mux(f"contact.{f}", G("contact", f), x, contact)
        x = mux(f"soon.{f}", G("mid", f), x, soon)
        x = mux(f"power.{f}", G("overcharge", f), x, power)
        x = mux(f"cover.{f}", G("cover", f), x, cover)
        route[f] = mux(f"health.{f}", G("health", f), x, heal)

    start("TRACKING AND ORIENTING")
    aim_yaw = clip("aim.yaw", b.lin("aim.yaw.raw", [(target["bearing"], math.pi / (0.12 * 6)), (target["angVel"], 0.5)]), -1, 1)
    aim_pitch = clip("aim.pitch", b.lin("aim.pitch.raw", [(target["pitch"], 0.5 / (0.12 * 3))]), -1, 1)

    def turn(name, sin, cos):
        back = not_(name + ".front", ramp(name + ".cos", cos, -0.2, 0.2))
        sign = b.lin(name + ".sign", [(ramp(name + ".left", sin, -0.02, 0.01), 2)], -1)
        return clip(name, b.lin(name + ".raw", [(sin, 1.3), (gate(name + ".behind", sign, back), 0.8)]), -1, 1)

    nav_yaw = turn("route.yaw", route["sin"], route["cos"])
    nav_yaw = mux("sound.yaw", turn("sound.turn", SOUND["sin"], SOUND["cos"]), nav_yaw, ramp("heard", SOUND["level"], 0.25, 0.05))
    nav_yaw = mux("hurt.yaw", turn("hurt.turn", HURT["sin"], HURT["cos"]), nav_yaw, ramp("hurt", HURT["level"], 0.1, 0.05))
    yaw = mux("action.yaw", aim_yaw, nav_yaw, fight)
    pitch = mux("action.pitch", aim_pitch, clip("levelPitch", b.lin("levelPitch.raw", [(S["pitch"], -2)]), -1, 1), fight)

    start("MOVEMENT")
    close = clip(
        "rangeControl",
        b.lin("rangeError", [(target["dist"], 4), (S["aggression"], 0.5), (S["caution"], -0.25)], -0.9),
        -0.4,
        0.85,
    )
    plant = and_(
        "plant",
        fight,
        ramp("plantClock", clock_cos, -0.15, 0.1),
        ramp("longRange", target["dist"], 0.25, 0.05),
    )
    moving_close = mux("burstForward", b.lin("steadyForward", [(close, 0.12)]), close, plant)
    duel_strafe = mux("burstStrafe", zero, b.lin("duelStrafe", [(clock_sin, 0.8), (S["aggression"], 0.15)], -0.075), plant)
    move_route = max_("routeMovement", no_fight, max_("escapeRoute", retreat, heal))
    forward = mux("move.forward", route["cos"], moving_close, move_route)
    strafe = mux("move.strafe", route["sin"], duel_strafe, move_route)
    crowd = ramp("crowded", A(0, "near"), 0.65, 0.15)
    forward = b.lin("action.forward", [(forward, 1), (gate("separate.forward", A(0, "cos"), crowd), -0.25)])
    strafe = b.lin("action.strafe", [(strafe, 1), (gate("separate.strafe", A(0, "sin"), crowd), -0.25)])
    vault = and_(
        "vault",
        ramp("crateHigh", RAY_FLOOR, 0.18, 0.03),
        not_("pillar", ramp("tooHigh", RAY_FLOOR, 0.4, 0.05)),
        no_fight,
    )
    jump = b.lin("action.jump", [(max_("JUMP", vault, ramp("stuckJump", S["stuck"], 0.45, 0.1)), 2)], -1)

    start("FIRE AND RELOAD")
    aim_error = b.lin(
        "aim.error",
        [(abs_("absBearing", target["bearing"]), math.pi), (abs_("absPitch", target["pitch"]), 0.5)],
    )
    aim_budget = b.lin("aim.budget", [(target["near"], 0.1), (S["discipline"], -0.015)], 0.055)
    aligned = not_("aligned", ramp("misaligned", sub("aim.excess", aim_error, aim_budget), 0, 0.01))
    spread_budget = b.lin("spread.budget", [(S["discipline"], -0.15), (target["near"], 0.3)], 0.95)
    settled = not_("spreadPause", ramp("spread.excess", sub("spread.diff", S["spread"], spread_budget), 0, 0.05))
    fire_gate = and_("FIGHT", fight, aligned, settled, not_("notReloading", S["reloading"]))
    fire = b.lin("action.fire", [(fire_gate, 2)], -1)
    safe = and_("safeReload", no_fight, not_("recentContact", ramp("threatPresent", threat, 0.5, 0.1)))
    reload = and_(
        "RELOAD",
        max_("reloadPermission", safe, retreat),
        not_("enoughAmmo", ramp("ammoReady", S["ammo"], 0.55, 0.05)),
        not_("busyReloading", S["reloading"]),
    )
    reload_action = b.lin("action.reload", [(reload, 2)], -1)
    flank = and_("FLANK", no_fight, not_("notContact", contact), not_("notHeal", heal), not_("notPower", power))

    b.outputs = [forward, strafe, yaw, pitch, fire, jump, reload_action]
    b.recurrence = [clock_cos, clock_sin, one, patrol, threat]
    b.readouts = [
        ("FIGHT", fire_gate),
        ("RETREAT", retreat),
        ("HEAL", heal),
        ("COVER", cover),
        ("POWER", power),
        ("CONTACT", contact),
        ("FLANK", flank),
        ("RELOAD", reload),
    ]
    return b
