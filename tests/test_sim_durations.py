"""Measured job durations in the simulator (slices M and M2 of wave 2, docs/SIM.md section 14, docs/SCRIPTED_EXECUTOR.md sections 6 and 8).

No game needed.  What this file pins:

* the default simulator is what it was before slice M but for the pole stock cap of 200 (issue 18, the one agreed change of the
  default game; ``record_all``): seeded games in tests/data/sim_durations_reference.json, recorded from the origin code (6026e5f, and
  12e48ca for the settings of slice N) and again when the cap changed, compared exactly for the integer state and to the float
  tolerance of ``SUM_RTOL`` (6e-7) for the sums of every float field, plain and weighted by position, and for the stock of every env,
  so that they hold on any platform (docs/SIM.md 14.6); the games of every job setting are pinned the same way;
* a duration table is data (file, hash, prior vs measured) and ``fit_durations`` recovers the distribution that generated a log;
* under ``MacroSpec(builder_jobs=True)`` with a table a BUILD is a job: drawn duration, builder busy, the machine at the due boundary of
  a sub-step (inside the step, so it works for the rest of it), the bill back on a failed draw, housekeeping occupying the builder;
* under ``bill`` the codec's plan is the bill, REMOVE pays its share of it, CONNECT is played through the mask with a run of pieces
  drawn from data, ``pending_job`` names the job on the builder, ``caps_off`` is the codec's.
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv
from factorio_rl.sim import PRE_SURVEY_MAPS, FactorySim, SimConfig, durations as D
from factorio_rl.sim.durations import (JOB_CLASSES, NQ, DurationError, DurationTable, Row, build_prior, content_hash, fit_table,
                                       quantile_at)
from factorio_rl.spec import CAPS_OFF, PENDING_HOUSEKEEPING, PENDING_NONE, TICKS_PER_SECOND, MacroCodec, MacroSpec
from factorio_rl.trace import JOBS_FORMAT, load_jobs

ROOT = Path(__file__).resolve().parent.parent
SJOB = 0x6A6F62  # FactorySim's job stream: Generator(cpu).manual_seed(seed ^ SJOB); reset draws [n, 2], then every step [n, 6]


@pytest.fixture(scope="module")
def spec():
    return MacroSpec()


@pytest.fixture(scope="module")
def fspec(spec):
    """The wave 1 variant: its BUILD is the flat 120 ticks (no job model, no table)."""
    return MacroSpec(spec.gd, logistics="inserters")


@pytest.fixture(scope="module")
def lspec(spec):
    """The job model alone: BUILD returns after the 30 ticks of issue and the job runs beside the strategist (builder_jobs)."""
    return MacroSpec(spec.gd, logistics="inserters", builder_jobs=True)


@pytest.fixture(scope="module")
def rspec(spec):
    """REMOVE and the job model, without the bill (a remove returns the machine's item)."""
    return MacroSpec(spec.gd, logistics="inserters", remove=True, builder_jobs=True)


@pytest.fixture(scope="module")
def fullspec(spec):
    """Every setting that touches the job path, on the inserters variant."""
    return MacroSpec(spec.gd, logistics="inserters", remove=True, bill=True, builder_jobs=True)


@pytest.fixture(scope="module")
def bspec(spec):
    """The same with belts: CONNECT(target) actions."""
    return MacroSpec(spec.gd, logistics="belts", remove=True, bill=True, builder_jobs=True)


# ============================================================================= the default simulator is unchanged
# What these tests protect: the default simulator (and the variants that existed before the job settings) plays a seeded game exactly
# as the code before slice M did, whatever the opt-in settings add.  The reference is a game recorded from the ORIGIN checkouts
# (6026e5f for the default, the defence and the inserters variants, 12e48ca for the settings of slice N) and kept in
# tests/data/sim_durations_reference.json.  One change of the default game has been agreed since (the pole stock cap of 200, issue 18):
# every game was recorded again from the checkout that made it (``record_all``; the file's meta lists such changes), and what ties the
# new recording to the origin is that the cap is the only difference (tests/test_spec.py: with ``CAP_POLE`` back at 50 the spec's JSON
# is the origin's byte for byte; tests/test_sim.py: the peaceful game is the old one).  Two layers:
#
# 1. Platform-independent (always runs).
#    * the actions are chosen from the mask by numpy's PCG64 (``torch.multinomial`` is not the same stream on every platform or version);
#    * everything that is an integer or a flag (the mask of every step, the done flags, the actions, the integer fields of RawObs) is
#      hashed byte for byte: these agree exactly across Windows / Linux and torch 2.11 / 2.15 (the game is played by float32 adds and
#      compares, and an action is picked from the mask, so one different flag would send the game elsewhere);
#    * every float (observations, rewards, the float fields of RawObs) is kept as the sum over the batch AT EVERY STEP and compared
#      to rtol 6e-7 (and 6e-8 of the series' scale): CPU against CUDA on one PC differ by at most 0.6 of the former tolerance of 3e-7 (the
#      share used is printed by ``tolerance_share``), so the margin is more than three, and a rate off by 1e-5 moves the sums by more
#      than twice the tolerance (``test_the_trace_sees_a_change``).
# There is no byte-for-byte layer: a digest of every float byte also depends on the thread count and on the CPU's vector width
# (``ATEN_CPU_CAPABILITY``), which no test can pin (CLAUDE.md, "Platform facts"; issue 14).  What stands in its place for "the default
# path is unchanged" is the integer layer above, the float sums, and the comparisons WITHIN one run (a table-less simulator against
# ``duration_table=None``, an opt-in set to False against the default spec), which need no recorded number at all.
ORIGIN_RAW_SKIPPED = ("pending_job", "connect_ok", "connect_need")
REF_FILE = Path(__file__).with_name("data") / "sim_durations_reference.json"
SUM_RTOL, SUM_ATOL = 6e-7, 6e-8  # atol is a share of the scale (1 + the largest |sum|) of the series; twice the noise measured on CUDA (see below)
# The reward is a difference of potentials (the research value, the time), so its noise scales with the POTENTIAL, not with the reward:
# a float32 value of 6000 research units is off by 1e-7 of 6000 whatever the reward of the step is.  Its scale is the total progress
# the series pays (the sum of its positive terms: what the potential has gained) plus the time potential, and its tolerance a share
# (REWARD_ATOL) of that.  (On CUDA the old rule, a share of the largest reward, was exceeded 13 times at step 38 of
# defence+research_switch.)
REWARD_ATOL = 1e-7
# ``raw.stock`` is the stock rounded down to whole items (the codec's ``whole_stock``): a stock of 4e4 items has a float32 spacing of 0.004, so
# the same game on another implementation can put a stock on the other side of a whole number, and that is a unit of the sum, not a part
# in 1e-7 of it (one unit in 657 381 at step 74 of ``late-start`` on CUDA).  Its tolerance is two whole items.
STOCK_FLIPS = 2.0
# ``raw.evolution`` is 1 - 1 / u with u near 1 (0.01 after two game hours): whatever its value, an env's evolution is a multiple of the float32
# spacing below 1 (2 ** -24) and another implementation can land one or two of them away (CPU against CUDA: two spacings in one env at step 29
# of ``defence+waves``, 0.72 of the general tolerance of that series).  Its tolerance is eight spacings, 4.8e-7; a pollution factor off by 1 %
# moves the sum of that game by 2e-5.
EVOLUTION_FLIPS = 8.0 * 2.0 ** -24
# A DEFENDED game (a case whose name starts with ``defence``) sums far more float32 terms per step than a peaceful one (the attack model
# and its turrets, ammunition and losses act on every machine), so a CPU with another vector width adds them in another order and its
# sums move further.  On GitHub's runners from 2026-12-20, ``raw.power_demand`` of ``defence+waves`` came out 1.12e-6 (relative) away from
# the recording at 2 of 220 steps (17813588.28 against 17813568.28 at step 103), with the masks, flags and actions still byte-equal;
# every run up to 2026-12-18 had passed.  The owners' rule of 2026-12-03 (docs/LEDGER.md, CLAUDE.md "Platform facts") is that defended
# games are not reproducible game by game across platforms.  Their float sums are compared to DEFENDED_RTOL, of which the largest gap
# seen uses a quarter (it used 1.22 of SUM_RTOL); the integer layer stays exact, and the peaceful games keep SUM_RTOL.
DEFENDED_RTOL = 4e-6


def case_rtol(name):
    """The relative tolerance of the float sums of the recorded case ``name``: DEFENDED_RTOL for a defended game, SUM_RTOL otherwise."""
    return DEFENDED_RTOL if name.startswith("defence") else SUM_RTOL


# The reference games are played on the maps they were recorded on.  A default range of SimConfig that has changed since the recording is
# written out here, so that the games go on pinning the simulator's RULES against the recording while the default MAPS are free to
# follow the real game.  ``oil_wells``: (5, 18) until issue 31, then (8, 24) (the wells the executor knows with ``min_wells`` 8);
# ``PRE_SURVEY_MAPS``: the slots, ore per slot, oil yield and wood before the survey at the executor's radius (2026-12-10).
REFERENCE_MAPS = dict(oil_wells=(5, 18), oil_depletion=False, **PRE_SURVEY_MAPS)  # (wells that keep their yield: the default until issue 60)


_WEIGHTS: dict = {}


def position_weights(n):
    """[n] float64 weights in [1, 2), one per position of a flattened field and different for any two positions near each other (the
    fractional parts of the multiples of the golden ratio).  A sum weighted by them changes when a value lands in another env or another
    column, which the plain sum of a field cannot see (issue 25)."""
    if n not in _WEIGHTS:
        _WEIGHTS[n] = 1.0 + np.modf(np.arange(n, dtype=np.float64) * 0.6180339887498949)[0]
    return _WEIGHTS[n]


def trace(sp, seed=31, steps=90, n=16, all_fields=False, rw=None, device="cpu", init=None, prefer=(), per_step=None, max_steps=40,
          end=None, **sim_kw):
    """A seeded game of ``n`` envs (float32; the CPU unless ``device`` says otherwise) played through MacroVecEnv with random masked
    actions: {"exact": hash of the integer state, "sums": {field: [sum over the batch at every step]}, "wsums": {field: [the same sum
    weighted by position (``position_weights``)]}, "stock_env": [[the simulator's stock of every env, fractions included, summed over the
    items] at every step]}.  ``all_fields`` also covers the
    three RawObs fields slice N added.  The reference games added after the origin ones start from ``init(sim, sp, e, g)`` (per env, with
    a numpy generator of its own) instead of the random start, choose with probability 1/2 among the valid actions of ``prefer`` (a
    strategist that does what the game is about: research, launch) and call ``per_step(sim, i)`` before step ``i`` (an injected attack);
    their episodes last ``max_steps`` decisions; ``end(sim)`` gives whole-number counts of the finished game that join its ``events`` (compared
    exactly).  With none of these the game is exactly the one the origin checkouts recorded."""
    sim = FactorySim(sp, n, device, SimConfig(**REFERENCE_MAPS), seed=seed, **sim_kw)
    g = np.random.default_rng(seed)
    for e in range(n):
        if init is not None:
            init(sim, sp, e, np.random.default_rng((seed, 2, e)))
            continue
        techs = [t for t in sp.techs if g.random() < 0.9]
        sim.set_state(e, stock={k: float(g.integers(0, 80)) for k in sp.items}, techs=techs,
                      machines={k.name: int(g.integers(0, 3)) for k in sp.kinds if k.role != "silo"})
    sim.set_state(stock={"coal": 300.0})
    codec = MacroCodec(sp, device, reward=rw)
    env = MacroVecEnv(sim, codec, EnvConfig(max_steps=max_steps, max_game_seconds=1e12))
    env._raw = sim.raw()
    env._state = codec.init_state(env._raw)
    obs, mask = env._observe()
    h = hashlib.sha256()
    pick = np.random.default_rng(seed + 1)
    sums, wsums, stock_env = {}, {}, []
    preferred = list(prefer)

    def put(name, x):
        x = x.detach().cpu().contiguous().numpy()
        if x.dtype.kind in "biu":
            h.update(name.encode()), h.update(str(x.shape).encode()), h.update(x.astype(np.int64).tobytes())
        else:
            x = x.astype(np.float64)
            sums.setdefault(name, []).append(float(x.sum()))
            wsums.setdefault(name, []).append(float((x.ravel() * position_weights(x.size)).sum()))

    def put_stock():
        stock_env.append([float(v) for v in sim.stock.detach().double().sum(1).cpu()])

    put("mask", mask)
    put("obs", obs)
    put_stock()
    events = {"episodes": 0, "launches": 0, "completions": 0}
    for i in range(steps):
        m = mask.cpu().numpy()
        if preferred:
            a = np.array([pick.choice(v) if len(v := [x for x in preferred if r[x]]) and pick.random() < 0.5 else pick.choice(np.flatnonzero(r))
                          for r in m])
        else:
            a = np.array([pick.choice(np.flatnonzero(r)) for r in m])
        h.update(a.astype(np.int64).tobytes())
        if per_step is not None:
            per_step(sim, i)
        techs_before = sim.tech_done.sum(1)
        obs, mask, reward, done, info = env.step(torch.as_tensor(a))
        ended = torch.zeros_like(techs_before, dtype=torch.bool)  # (an env that began a new episode has no completions to count)
        for ep in info["episodes"]:
            ended[ep["env"]] = True
            events["episodes"] += 1
            events["launches"] += int(ep["launched"])
        events["completions"] += int((sim.tech_done.sum(1) - techs_before).clamp(min=0)[~ended].sum())
        put("mask", mask), put("obs", obs), put("reward", reward), put("done", done)
        for f in sorted(vars(env.raw)):
            if all_fields or f not in ORIGIN_RAW_SKIPPED:
                v = getattr(env.raw, f)
                if f == "landfill_need" and v.numel() == 0:  # MacroSpec(landfill=True)'s field, not reported by any game recorded here
                    continue
                if torch.is_tensor(v):
                    put("raw." + f, v)
        put_stock()
    if end is not None:
        events.update(end(sim))
    return {"exact": h.hexdigest()[:16], "sums": sums, "wsums": wsums, "stock_env": stock_env, **({"events": events} if init is not None else {})}


def series_atol(name, ref):
    """The absolute tolerance of a series of float sums: a share of the scale of what its noise scales with, taken from the REFERENCE
    (a game that has gone wrong does not widen its own tolerance).  A field or an observation: the largest |sum|.  The reward: the potential
    it is a difference of (the progress paid, the sum of its positive terms, and the time term of ``raw.t``).  ``raw.stock``: two whole
    items (STOCK_FLIPS).  ``raw.evolution``: eight float32 spacings below 1 (EVOLUTION_FLIPS)."""
    r = np.asarray(ref["sums"][name], np.float64)
    if name == "raw.stock":
        return max(SUM_ATOL * (1.0 + float(np.abs(r).max())), STOCK_FLIPS)
    if name == "raw.evolution":
        return max(SUM_ATOL * (1.0 + float(np.abs(r).max())), EVOLUTION_FLIPS)
    if name != "reward":
        return SUM_ATOL * (1.0 + float(np.abs(r).max()))
    from factorio_rl.spec import RewardConfig
    t = np.asarray(ref["sums"].get("raw.t", [0.0]), np.float64)
    return REWARD_ATOL * (1.0 + float(np.clip(r, 0.0, None).sum()) + RewardConfig().time_per_second * float(np.abs(t).max()))


def tolerance_share(got, ref):
    """(the worst share of its tolerance any float sum of ``got`` uses, the series it is in, the step): 1.0 is the edge of a pass."""
    worst = (0.0, None, None)
    for name, r in sorted(ref["sums"].items()):
        r, s = np.asarray(r, np.float64), np.asarray(got["sums"][name], np.float64)
        use = np.abs(s - r) / (SUM_RTOL * np.abs(r) + series_atol(name, ref))
        if use.size and float(use.max()) > worst[0]:
            worst = (float(use.max()), name, int(use.argmax()))
    return worst


def assert_trace_matches(got, ref, what):
    """``got`` (a full ``trace``) against a recorded reference: the integer state exactly, the float sums at every step to SUM_RTOL
    (DEFENDED_RTOL when ``what`` names a defended case, see ``case_rtol``)."""
    rtol = case_rtol(what)
    assert got["exact"] == ref["exact"], f"{what}: the masks, flags and actions of the game differ from the recorded one"
    assert got.get("events") == ref.get("events"), f"{what}: another count of episodes, launches or research completions"
    assert set(got["sums"]) == set(ref["sums"]), f"{what}: another set of fields"
    for name, r in sorted(ref["sums"].items()):
        s = np.asarray(got["sums"][name], np.float64)
        assert s.shape == np.shape(r), f"{what}: {name} has another number of steps"
        np.testing.assert_allclose(s, r, rtol=rtol, atol=series_atol(name, ref), err_msg=f"{what}: {name}")
    if "wsums" not in got:  # (a test that builds the plain layer by hand)
        return
    assert "wsums" in ref and "stock_env" in ref, f"{what}: the reference has no position-weighted layer (record it: --record-weighted)"
    assert set(got["wsums"]) == set(ref["wsums"]), f"{what}: another set of weighted fields"
    for name, r in sorted(ref["wsums"].items()):  # the weights are below 2: twice the plain sum's tolerance
        np.testing.assert_allclose(np.asarray(got["wsums"][name], np.float64), r, rtol=rtol, atol=2.0 * series_atol(name, ref),
                                   err_msg=f"{what}: {name}, weighted by position (a value in another env or column?)")
    r, s = np.asarray(ref["stock_env"], np.float64), np.asarray(got["stock_env"], np.float64)
    assert s.shape == r.shape, f"{what}: the stock per env has another shape"
    for e in range(r.shape[1]):
        np.testing.assert_allclose(s[:, e], r[:, e], rtol=rtol, atol=stock_env_atol(r[:, e]),
                                   err_msg=f"{what}: the stock of env {e} (fractions included; one item is far outside the tolerance)")


def stock_env_atol(r):
    """The absolute tolerance of one env's series of stock sums (the simulator's stock with its fractions, so no whole number to fall on
    the other side of): the share of its scale that every float sum gets."""
    return SUM_ATOL * (1.0 + float(np.abs(r).max()))


def assert_same_run(a, b, what):
    """Two games of one process: byte for byte (they are the same code on the same machine, no tolerance)."""
    assert a["exact"] == b["exact"] and a["sums"] == b["sums"] and a.get("wsums") == b.get("wsums") and a.get("stock_env") == b.get("stock_env"), what


@pytest.fixture(scope="module")
def reference_file():
    return json.loads(REF_FILE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def reference(reference_file):
    return reference_file["cases"]


def origin_case(spec, name):
    """name -> (MacroSpec, RewardConfig or None): the cases of the reference that the origin checkouts could play."""
    from factorio_rl.spec import RewardConfig
    gd = spec.gd
    return {"default": (spec, None), "defence": (MacroSpec(gd, defence=True), None),
            "inserters": (MacroSpec(gd, logistics="inserters"), None),
            "research_switch": (MacroSpec(gd, research_switch=True), None),
            "defence+research_switch": (MacroSpec(gd, defence=True, research_switch=True), None),
            "force": (MacroSpec(gd, force_research=True, force_launch=True), RewardConfig(action_cost=0.002)),
            "belts": (MacroSpec(gd, logistics="belts"), None)}[name]


FINGERPRINTS = {"default": "55897a13be6c", "defence": "b6eec2a0d3cf", "inserters": "cf2b31eaa26b"}  # of the origin (spec.py)

# ---- the reference games of issue 14: what the nine above never do.  They play from a start that is built with ``set_state`` only (no
# edit of the simulator) and are recorded by this file's own ``record_reference``, not by an origin checkout: they pin THIS simulator.
LATE_UNDONE = ("electric-mining-drill", "research-speed-2")  # the two technologies left to research in the late start
ATTACKS = (0.0, 20.0, 80.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0)  # pollution worth of the attackers sent at an env


def late_init(sim, sp, e, g):
    """A late start: every technology but two done, labs, a silo and parts in stock, the packs of the two technologies, power.  A quarter
    of the envs have their drills' ore within reach nearly spent, another quarter their stock at its caps (so that both bind), another
    quarter a patch of 30 ore a slot (a new drill adds little, and the drills the game builds run dry)."""
    silo = sp.kinds[sp.silo_kinds[0]].name
    mach = {k.name: int(g.integers(0, 3)) for k in sp.kinds if k.role != "silo"}
    mach.update({"lab": int(g.integers(6, 16)), "steam-engine": 6, "boiler": 3, "offshore-pump": 2, silo: 1})
    stock = {k: float(g.integers(0, 80)) for k in sp.items}
    stock.update({"automation-science-pack": 400.0, "logistic-science-pack": 400.0, "coal": 300.0,
                  **{k: float(g.integers(100, 900)) for k in ("low-density-structure", "processing-unit", "rocket-fuel")}})
    patch = {"slot_ore": {r: 30.0 for r in ("iron-ore", "copper-ore", "coal", "stone")}} if e % 4 == 2 else {}  # a poor patch: new drills add little
    sim.set_state(e, stock=stock, techs=[t for t in sp.techs if t not in LATE_UNDONE], machines=mach, rocket_parts=float(g.integers(30, 96)),
                  **patch)
    if e % 4 == 0:  # the ore within reach of the standing drills is nearly spent
        sim.set_state(e, reach={k: 3.0 for k in sim.kind_pool_col if mach.get(k, 0) > 0})
    if e % 4 == 1:  # the stock is at 97 % of every cap that is a number
        caps = sim.codec.caps(sim.machines[e:e + 1])[0].cpu()
        sim.set_state(e, stock={sp.items[i]: 0.97 * float(c) for i, c in enumerate(caps) if c < 1e9})


def attack_init(sim, sp, e, g):
    """A defended start: gun turrets and flamethrowers in numbers that grow with the env, ammunition and fluid for them, and an attack
    of the env's size on the way (from none to one no wall of turrets holds).  A quarter of the envs hold a silo with 50 rocket parts."""
    mach = {k.name: int(g.integers(0, 3)) for k in sp.kinds if k.role != "silo"}
    mach.update({"gun-turret": (0, 2, 4, 8)[e % 4], "flamethrower-turret": (0, 0, 2, 2)[e % 4], "lab": 2, "stone-furnace:iron-plate": 6,
                 "electric-mining-drill:iron-ore": 4})
    if e % 4 == 3:  # a silo with half a rocket in it, which an attacker can destroy
        mach[sp.kinds[sp.silo_kinds[0]].name] = 1
    sim.set_state(e, stock={k: float(g.integers(0, 80)) for k in sp.items}, machines=mach, rocket_parts=50.0 if e % 4 == 3 else None)
    sim.set_state(e, stock={"firearm-magazine": 300.0, "coal": 300.0, "iron-plate": 400.0, "crude-oil": 400.0, "light-oil": 400.0,
                            "heavy-oil": 400.0}, attack=ATTACKS[(e // 2) % 8])


def attack_step(sim, i):
    """Two more attacks in the course of the game, of other sizes for every env."""
    if i in (15, 30):
        for e in range(sim.num_envs):
            sim.set_state(e, attack=ATTACKS[(e // 2 + i) % 8])


WAVE_STEPS = 220  # decisions of the game of natural attack groups
WAVE_EPISODE = 170  # ... of which the first episode takes these (about 1.5 game hours: the nests' approach after the first expansion, at 1 h, is played); then every env starts anew, with what the nests had absorbed cleared


def waves_init(sim, sp, e, g):
    """A polluting start that no attack is injected into (issue 25, D6): the attack groups of this game are the threat model's own, from
    the pollution of the factory through the cloud, the map's absorption and the nests' bank to a group every ``wave_seconds``.  The
    parameters of that chain differ from env to env (and are not the midpoints of their ranges), so that each of them decides when a group
    sets off or how large it is somewhere: envs that absorb nothing, envs whose map absorbs most of the cloud until the nests come
    closer, small and large thresholds, short and long periods.  Turrets from none to enough to hold the groups."""
    mach = {k.name: int(g.integers(0, 3)) for k in sp.kinds if k.role != "silo"}
    mach.update({"gun-turret": (0, 4, 12, 30)[e % 4], "flamethrower-turret": (0, 0, 2, 4)[e % 4], "lab": 2, "stone-furnace:iron-plate": 12,
                 "stone-furnace:copper-plate": 8, "electric-mining-drill:iron-ore": 8, "burner-mining-drill:coal": 6, "boiler": 4,
                 "steam-engine": 8, "offshore-pump": 1})
    sim.set_state(e, stock={k: float(g.integers(0, 80)) for k in sp.items}, machines=mach)
    sim.set_state(e, stock={"firearm-magazine": 400.0, "coal": 4000.0, "iron-plate": 400.0, "crude-oil": 400.0, "light-oil": 400.0,
                            "heavy-oil": 400.0, "repair-pack": 60.0 * (e % 2)},
                  threat=dict(map_absorb=(0.0, 1.0, 4.0, 12.0)[(e // 4) % 4], nest_approach=(0.1, 3.0)[(e // 2) % 2],
                              nest_share=(1.0, 0.6)[(e // 2) % 2], wave_seconds=(60.0, 90.0, 150.0, 240.0)[(e // 4) % 4],
                              wave_min=(1.0, 25.0)[e % 2], cloud_seconds=(60.0, 300.0)[(e // 8) % 2], pollution_scale=(1.0, 1.6)[(e // 8) % 2]))


def waves_step(sim, i):
    """Before the last decision of the first episode: keep the count of groups that the reset is about to clear."""
    if i == WAVE_EPISODE - 1:
        sim.first_episode_waves = sim.threat.waves.clone()


def waves_end(sim):
    """The groups the threat model sent by itself, as whole numbers (state the RawObs does not carry): in the first episode, and after the reset."""
    first = sim.first_episode_waves
    return {"waves": int(first.sum()), "envs_with_waves": int((first > 0).sum()), "waves_after_reset": int(sim.threat.waves.sum())}


NEW_CASES = ("late-start", "defence+attack", "defence+waves")


def new_case(spec, name):
    """name -> (MacroSpec, the keyword arguments of ``trace`` that make the game)."""
    if name == "late-start":
        sp = spec
        res = list(range(sp.research_slice.start, sp.research_slice.stop))
        drills = [sp.encode_action("build", k.name) for k in sp.kinds if k.role == "miner"]  # new drills over spent ore
        return sp, dict(init=late_init, prefer=res + drills + [sp.A_LAUNCH, sp.A_WAIT_LONG], max_steps=200)
    sp = MacroSpec(spec.gd, defence=True)
    if name == "defence+waves":  # nothing injected: half of the decisions are waits, so that game time passes and the groups come by themselves
        return sp, dict(init=waves_init, prefer=[sp.A_WAIT_LONG], steps=WAVE_STEPS, max_steps=WAVE_EPISODE, per_step=waves_step, end=waves_end)
    return sp, dict(init=attack_init, per_step=attack_step, max_steps=200)


def play_new_case(spec, name, **kw):
    sp, args = new_case(spec, name)
    return trace(sp, **{**args, **kw})


@pytest.mark.parametrize("name", ["default", "defence", "inserters"])
def test_without_a_table_the_simulator_is_bit_identical_to_origin(spec, reference, name):
    """The same seed, the same actions: the same masks, flags and integer state, and the same observations, rewards and floats (to the
    rounding of another machine), as the code before slice M (the reference of 6026e5f).  A table-less simulator of this checkout is
    also exactly the one built with ``duration_table=None``: the job path is not reachable from it (same process, same bits)."""
    sp, rw = origin_case(spec, name)
    assert sp.fingerprint == FINGERPRINTS[name]  # and the spec fingerprints are those of the origin
    got = trace(sp, rw=rw)
    assert_trace_matches(got, reference[name], name)
    assert_same_run(got, trace(sp, rw=rw, duration_table=None), f"{name}: duration_table=None is not the default path")
    sim = FactorySim(sp, 2, "cpu", SimConfig(), seed=1)
    assert not sim._jobs and not any(hasattr(sim, f) for f in ("pend_due", "pend_active", "skill_rec", "occ_ticks"))
    assert sim.dur is None and not sim.raw().builder_busy.any() and not sim.raw().skill_record.any()


@pytest.mark.parametrize("name", ["research_switch", "defence+research_switch", "force", "belts"])
def test_the_settings_of_slice_n_off_are_bit_identical_to_the_origin_of_this_slice(spec, reference, name):
    """Slice M2 changed the job path and the code around it (the step's constants are filled by a helper, the sub-step reads its
    constants through a Python-bool branch, the layout comes from the spec).  With every setting off and no table, the games of the
    research-switch variant, of both variants together, of the owner's recipe flags (force_research + force_launch with action_cost
    0.002) and of the belts variant without a table are what they were: the reference of 12e48ca (the commit this slice started from)."""
    sp, rw = origin_case(spec, name)
    assert_trace_matches(trace(sp, rw=rw), reference[name], name)


def test_a_setting_that_is_off_is_not_a_variant_the_same_process_plays_the_same_game(spec):
    """A same-run reference with no recorded number at all: the default spec written out with every opt-in of the job family set to
    False is the default spec (one fingerprint, one object of behaviour), and its simulator plays the very same bits."""
    off = MacroSpec(spec.gd, builder_jobs=False, remove=False, bill=False, caps_off=False)
    assert off.fingerprint == spec.fingerprint
    assert_same_run(trace(off), trace(spec), "an opt-in set to False changed the default game")


def test_the_eight_spec_fingerprints_are_those_of_the_origin(spec):
    """spec.py is not touched by slice M and a table is no part of a fingerprint (docs/SIM.md section 14.5)."""
    got = {(lg, d, r): MacroSpec(spec.gd, defence=d, research_switch=r, logistics=lg).fingerprint
           for lg in (None, "inserters") for d, r in ((False, False), (True, False), (False, True), (True, True))}
    assert list(got.values()) == ["55897a13be6c", "b6eec2a0d3cf", "bd71220efd8c", "e87ffc8938e4",
                                  "cf2b31eaa26b", "5603e85e514b", "9b1b2196068d", "41ddec34a675"]


@pytest.mark.parametrize("name", NEW_CASES)
def test_the_late_start_and_the_defended_game_do_what_the_origin_games_never_do_and_match_their_recording(spec, reference, name):
    """The nine origin games never complete a research, launch a rocket, or meet an attacker (issue 14): these two do, and the recorded
    sums and counts say so (a game that stopped doing it would have to be recorded again on purpose)."""
    got = play_new_case(spec, name)
    ref = reference[name]
    assert_trace_matches(got, ref, name)
    ev, sums = got["events"], got["sums"]
    if name == "late-start":
        assert ev["launches"] >= 3 and ev["completions"] >= 3 and sums["raw.working"][-1] > 10
    elif name == "defence+waves":  # every env was attacked by groups nobody injected, turrets killed and machines were lost; then every env began anew
        assert ev["envs_with_waves"] == 16 and ev["waves"] > 300 and ev["episodes"] == 16
        assert max(sums["raw.kills"]) > 1000 and max(sums["raw.losses"]) > 1000 and sums["raw.kills"][-1] == sums["raw.losses"][-1] == 0
    else:
        assert max(sums["raw.kills"]) > 100 and max(sums["raw.losses"]) > 100  # turrets kill and attackers destroy machines
    assert_same_run(got, play_new_case(spec, name), f"{name}: two games of one process differ")


def test_a_leak_in_the_nests_is_seen_by_the_game_of_natural_groups_and_by_no_other_defence_game(spec, reference, monkeypatch):
    """Issue 25, D6.  The nests lose 1 % of what they have absorbed at every step.  In the two origin defence games and in the game of
    injected attacks no group ever sets off by itself (``threat.waves`` stays 0), so what the nests hold decides nothing there and all
    three match their recordings; ``defence+waves`` does not."""
    from factorio_rl.sim.threat import ThreatModel

    orig = ThreatModel.advance

    def leaky(self, emit, ticks, ks=None):
        orig(self, emit, ticks, ks)
        self.bank *= 0.99

    monkeypatch.setattr(ThreatModel, "advance", leaky)
    for name in ("defence", "defence+research_switch", "defence+attack"):
        assert_trace_matches(play_case(spec, name), reference[name], name)
    got = play_case(spec, "defence+waves")
    with pytest.raises(AssertionError):
        assert_trace_matches(got, reference["defence+waves"], "defence+waves")
    assert got["events"]["waves"] != reference["defence+waves"]["events"]["waves"]  # other groups set off, not only other sums


def test_the_reward_is_compared_by_the_scale_of_its_potential_the_others_by_their_own(spec, reference):
    """A reward off by a share of the progress it pays is noise (the same float32 error on another implementation); a reward off by a
    thousandth of it is a different model.  The old rule, a share of the largest reward of a step, failed the first on CUDA."""
    ref = reference["defence+research_switch"]
    scale = series_atol("reward", ref) / REWARD_ATOL
    assert scale > 20.0  # the potential's scale is the whole game's progress, far above the biggest reward of one step
    got = {"exact": ref["exact"], "sums": {k: list(v) for k, v in ref["sums"].items()}}
    got["sums"]["reward"][38] += 0.5 * REWARD_ATOL * scale
    assert_trace_matches(got, ref, "noise")
    assert tolerance_share(got, ref)[1:] == ("reward", 38) and 0.4 < tolerance_share(got, ref)[0] < 0.6
    got["sums"]["reward"][38] += 1e-3 * scale
    with pytest.raises(AssertionError, match="reward"):
        assert_trace_matches(got, ref, "a different model")


def test_the_trace_sees_a_change(spec, reference):
    """The guard above is not blind: another seed gives another game, and a perturbed float breaks the sums but not the flags."""
    assert trace(spec, seed=32)["exact"] != reference["default"]["exact"]
    got = trace(spec)
    assert_trace_matches(got, reference["default"], "unperturbed")
    for eps in (1e-3, 1e-5, 2e-6):  # a model that is off by a thousandth, a hundred-thousandth, two millionths
        bad = {"exact": got["exact"], "sums": {**got["sums"], "obs": [x * (1.0 + eps) for x in got["sums"]["obs"]]}}
        with pytest.raises(AssertionError, match="obs"):
            assert_trace_matches(bad, reference["default"], "perturbed")
    one = list(got["sums"]["raw.working"])
    one[10] *= 1.0 + 2e-6  # ... and one step of one field (the sums are compared at every step, not every 15th; at step 10 some labs and furnaces work)
    assert one[10] > 100
    with pytest.raises(AssertionError, match="working"):
        assert_trace_matches({"exact": got["exact"], "sums": {**got["sums"], "raw.working": one}}, reference["default"], "one step")


def plain(got):
    """The layers the file had before issue 25: the integer hash and the plain sums."""
    return {k: v for k, v in got.items() if k not in ("wsums", "stock_env")}


@pytest.mark.parametrize("field,roll", [("ore", 1), ("power_demand", 0), ("power_sat", 0)])
def test_a_value_in_the_wrong_env_or_column_is_seen_by_the_weighted_sums_only(spec, reference, monkeypatch, field, roll):
    """Issue 25.  The simulator reports a field with its values moved by one position: the ore of every resource under its neighbour's
    name, the power of env e as that of env e + 1.  The sum of the field over the batch is the same, so the plain layer passes; the sum
    weighted by position does not."""
    orig = FactorySim.raw

    def moved(self):
        r = orig(self)
        setattr(r, field, torch.roll(getattr(r, field), 1, roll))
        return r

    monkeypatch.setattr(FactorySim, "raw", moved)
    got = trace(spec)
    ref = reference["default"]
    if got["exact"] == ref["exact"]:  # (a field the masks do not read: the integer state is the recorded one)
        assert set(got["sums"]) == set(ref["sums"])
        np.testing.assert_allclose(got["sums"]["raw." + field], ref["sums"]["raw." + field], rtol=SUM_RTOL, atol=series_atol("raw." + field, ref))
    with pytest.raises(AssertionError, match="weighted by position|differ from the recorded one"):
        assert_trace_matches(got, ref, field)
    w, r = np.asarray(got["wsums"]["raw." + field]), np.asarray(ref["wsums"]["raw." + field])
    assert float((np.abs(w - r) / (SUM_RTOL * np.abs(r) + 2.0 * series_atol("raw." + field, ref))).max()) > 100.0  # far outside, not at the edge


@pytest.mark.parametrize("item,env,step,d", [("wood", 0, 5, 1.0), ("battery", 12, 6, -1.0), ("inserter", 3, 20, 1.0)])
def test_one_item_too_many_or_too_few_once_is_seen_by_the_stock_per_env(spec, reference, item, env, step, d):
    """Issue 25.  One item appears in or vanishes from one env's stock, once (what a refund that is off by one does).  ``raw.stock`` is
    compared within two whole items over the batch, so the plain layer can pass; the stock of that env, fractions included, cannot."""
    def once(sim, i):
        if i == step:
            assert float(sim.stock[env, spec.item_index[item]]) >= 2.0  # (not a no-op at the floor of an empty stock)
            sim.stock[env, spec.item_index[item]] += d

    got = trace(spec, per_step=once)
    ref = reference["default"]
    with pytest.raises(AssertionError):
        assert_trace_matches(got, ref, item)
    if item == "battery":  # the case of the review that every reference game let through: the layers of before pass it here too
        assert_trace_matches(plain(got), ref, item)
        with pytest.raises(AssertionError, match=f"the stock of env {env}"):
            assert_trace_matches(got, ref, item)
    if got["exact"] == ref["exact"]:  # whatever else sees it, the env's stock is far outside its tolerance at the step it happens
        s, r = np.asarray(got["stock_env"])[:, env], np.asarray(ref["stock_env"])[:, env]
        assert float((np.abs(s - r) / (SUM_RTOL * np.abs(r) + stock_env_atol(r)))[step + 1]) > 5.0


def test_the_added_layers_of_a_game_played_again_match_and_a_reference_without_them_is_refused(spec, reference):
    got = trace(spec)
    assert_trace_matches(got, reference["default"], "default")
    assert len(got["stock_env"]) == 91 and len(got["stock_env"][0]) == 16 and set(got["wsums"]) == set(got["sums"])
    with pytest.raises(AssertionError, match="no position-weighted layer"):
        assert_trace_matches(got, plain(reference["default"]), "an old reference")
    w = position_weights(1000)
    assert float(w.min()) >= 1.0 and float(w.max()) < 2.0 and float(np.abs(np.diff(w)).min()) > 0.3  # neighbours never weigh alike


# ============================================================================= the table is data
def hand_table(ticks=(1000.0, 5000.0), p=1.0, edges=(), n_jobs=None, min_jobs=1, items=None, rates=None, ret=None, extra=None):
    """A table of straight-line quantile functions (knot i = lo + (hi - lo) i / 32) in every row, one value of ``p``."""
    nb = len(edges) + 1
    q = np.tile(np.linspace(ticks[0], ticks[1], NQ), (nb, 1))

    def row(**kw):
        return Row(q.copy(), np.full(nb, p), np.full(nb, 3.0), {k: np.full(nb, v) for k, v in (items or {}).items()},
                   None if n_jobs is None else np.asarray(n_jobs), **kw)

    rows = {D.POOLED: row()}
    for cls in JOB_CLASSES:
        rows[cls] = row(rate_per_machine_hour=(rates or {}).get(cls), return_share=ret if cls == "remove" else None)
    rows.update(extra or {})
    t = DurationTable("measured", {"kind": "test"}, np.asarray(edges, float), rows, min_jobs)
    t.hash = t.to_dict()["hash"]
    return t


def test_a_table_file_has_a_hash_and_a_tampered_one_is_refused(tmp_path):
    t = hand_table(edges=(10.0,), n_jobs=[5, 80], min_jobs=30)
    h = t.save(tmp_path / "t.json")
    again = DurationTable.load(tmp_path / "t.json")
    assert again.hash == h == content_hash(json.loads((tmp_path / "t.json").read_text())) and again.label == "measured"
    assert np.array_equal(again.rows["*"].ticks_q, t.rows["*"].ticks_q) and again.min_jobs == 30
    doc = json.loads((tmp_path / "t.json").read_text())
    doc["rows"]["*"]["ticks_q"][0][3] += 1.0  # one number edited by hand
    (tmp_path / "bad.json").write_text(json.dumps(doc))
    with pytest.raises(DurationError, match="hash"):
        DurationTable.load(tmp_path / "bad.json")
    doc["hash"] = content_hash(doc)  # re-hashed: now the quantile function itself is invalid if it decreases
    doc["rows"]["*"]["ticks_q"][0][4] = 0.0
    doc["hash"] = content_hash(doc)
    (tmp_path / "bad2.json").write_text(json.dumps(doc))
    with pytest.raises(DurationError, match="non-decreasing"):
        DurationTable.load(tmp_path / "bad2.json")


def test_the_shipped_prior_is_the_labelled_stub_and_regenerates_from_its_parameters(spec):
    """Every number of the prior is a designed guess with its source in the file; the file is what ``--prior`` writes."""
    shipped = DurationTable.load()  # verifies the hash
    assert shipped.label == "prior" and "none is measured" in shipped.header["notes"]
    assert all(r.n_jobs is None for r in shipped.rows.values())  # a prior counts no jobs
    assert all(r.source.startswith("prior:") and "[designed]" in r.source for r in shipped.rows.values())
    regen = build_prior(spec.gd.character["running_speed"])
    assert regen.to_dict() == json.loads(D.PRIOR_FILE.read_text(encoding="utf-8"))
    from factorio_rl.spec import DUR_BUILD
    assert D.PRIOR_PARAMS["place_ticks"][0] == float(DUR_BUILD) == shipped.header["params"]["place_ticks"]  # read from the spec, not typed
    assert shipped.header["running_speed_tiles_per_tick"] == spec.gd.character["running_speed"] == 0.15  # the dump's number
    for name, (val, source) in D.PRIOR_PARAMS.items():  # every parameter carries a stated source
        assert isinstance(source, str) and ("[designed]" in source or "[unverified]" in source or "spec.DUR_BUILD" in source), name
    hk = [shipped.rows[c] for c in D.HOUSEKEEPING]
    assert all(r.rate_per_machine_hour and (r.p_success == 1.0).all() for r in hk)
    # a bigger base is a longer walk: the median grows with the bucket
    med = shipped.rows["*"].ticks_q[:, NQ // 2]
    assert (np.diff(med) > 0).all() and med[0] > 5 * D.PRIOR_PARAMS["place_ticks"][0]


def test_quantile_interpolation_is_exact_at_the_knots_and_linear_between():
    q = torch.tensor(np.tile(np.arange(NQ, dtype=np.float32) ** 2, (5, 1)))
    u = torch.tensor([0.0, 1.0 / 32, 0.5, 0.75, 0.999999])
    got = quantile_at(q, u)
    assert got[0] == 0.0 and got[1] == 1.0 and got[2] == 256.0 and got[3] == 576.0
    assert abs(float(got[4]) - 32.0 ** 2) < 0.1
    mid = quantile_at(q[:1], torch.tensor([0.5 / 32]))  # halfway between knot 0 and 1
    assert float(mid) == pytest.approx(0.5)


def test_borrowing_is_nearest_populated_bucket_then_pooled_row(lspec):
    t = hand_table(edges=(10.0, 50.0), n_jobs=[5, 100, 3], min_jobs=30)
    t.rows["*"].ticks_q[:] = np.stack([np.full(NQ, 111.0), np.full(NQ, 222.0), np.full(NQ, 333.0)])
    thin = Row(np.full((3, NQ), 999.0), np.ones(3), np.ones(3), {}, np.array([1, 2, 3]))  # nothing populated: the pooled row stands in
    t.rows["connect"] = thin
    t.hash = t.to_dict()["hash"]
    b = D.BoundDurations(t, lspec, "cpu")
    pooled = lspec.n_kinds  # the build rows
    assert b.tq[0, :, 0].tolist() == [222.0, 222.0, 222.0]  # buckets 0 and 2 borrow from the populated bucket 1
    assert b.borrowed[0].tolist() == [True, False, True] and b.report["borrowed_buckets"] >= 3
    assert b.tq[b.row_connect, :, 0].tolist() == [222.0] * 3 and "connect" in b.report["row_fallbacks"]
    assert pooled == b.K
    with pytest.raises(DurationError, match="no bucket"):
        D.BoundDurations(hand_table(edges=(10.0,), n_jobs=[1, 2], min_jobs=30), lspec, "cpu")

# ============================================================================= a BUILD is a job
FURNACE = "stone-furnace:iron-plate"
DRILL = "electric-mining-drill:iron-ore"


def lsim(sp, table, n=1, seed=0, cfg=None, codec=None, **over):
    return FactorySim(sp, n, "cpu", cfg or SimConfig.deterministic(**over), seed=seed, codec=codec, duration_table=table)


def step(sim, verb_or_id, arg=None, n=1, check=True):
    a = verb_or_id if isinstance(verb_or_id, int) else sim.spec.encode_action(verb_or_id, arg)
    for _ in range(n):
        sim.step(torch.full((sim.num_envs,), a, dtype=torch.long))
        if check:
            assert bool(sim.last_valid.all())


def stream(seed, n, steps, reset_draw=False):
    """The job stream of a simulator of ``seed``, replayed: what ``u`` every step saw (independent of the simulator's code)."""
    g = torch.Generator().manual_seed(seed ^ SJOB)
    if reset_draw:
        torch.rand(n, 2, generator=g)
    return [torch.rand(n, 6, generator=g) for _ in range(steps)]


def test_the_job_path_is_the_setting_and_the_table_one_the_others_condition(spec, fspec, lspec, rspec, fullspec):
    with pytest.raises(ValueError, match="builder_jobs"):  # a table without the setting: the mask would not know the builder is busy
        lsim(fspec, hand_table())
    with pytest.raises(ValueError, match="builder_jobs"):
        lsim(spec, hand_table())
    with pytest.raises(ValueError, match="duration table"):  # the setting without a table
        FactorySim(lspec, 1, "cpu", SimConfig.deterministic())
    for sp in (fullspec, rspec):
        with pytest.raises(ValueError, match="builder_jobs"):  # the setting needs its table
            FactorySim(sp, 1, "cpu", SimConfig.deterministic())
    for kw in (dict(bill=True), dict(logistics="inserters", remove=True)):
        with pytest.raises(ValueError, match="builder_jobs"):  # REMOVE and the bill are jobs of the builder, never without: the spec itself refuses them
            MacroSpec(spec.gd, **kw)
    sim = FactorySim(fspec, 2, "cpu", SimConfig.deterministic())  # the wave 1 variant plays the flat guess and says so
    assert sim.job_meta() == {"duration_table": None, "flat_build_time": True, "ranges": None}
    assert FactorySim(spec, 1, "cpu", SimConfig.deterministic()).job_meta()["flat_build_time"] is False
    sim.set_state(stock={"stone-furnace": 1})
    step(sim, "build", FURNACE)
    assert float(sim.machines[0, fspec.kind_index[FURNACE]]) == 1.0 and float(sim.raw().t[0]) == 2.0  # the machine at once, 120 ticks
    # the default spec with the setting plays jobs too (a logistics variant is not required)
    plain = lsim(MacroSpec(spec.gd, builder_jobs=True), hand_table())
    assert plain._jobs and plain.job_meta()["flat_build_time"] is False
    # without a spec that has the actions the layout is empty; with it the slices are read from the spec
    assert not FactorySim(spec, 1, "cpu", SimConfig.deterministic())._rc and rspec.remove_slice.stop > rspec.remove_slice.start


@pytest.mark.parametrize("seed", [0, 5])
def test_sampled_durations_follow_the_quantile_function_at_fixed_seeds(lspec, seed):
    n = 64
    sim = lsim(lspec, hand_table(ticks=(1000.0, 5000.0), p=0.7), n, seed=seed)
    sim.set_state(stock={"stone-furnace": 1})
    step(sim, "build", FURNACE)
    u = stream(seed, n, 1)[0]
    want = torch.round(1000.0 + 4000.0 * u[:, 0])
    assert (sim.pend_due.float() - want).abs().max() <= 1.0 and bool(sim.pend_active.all())  # float32 interpolation: one tick
    assert torch.equal(sim.pend_ok, u[:, 1] < 0.7) and 10 < int(sim.pend_ok.sum()) < n - 5
    assert torch.equal(sim.raw().builder_busy, sim._seconds((sim.pend_due - sim.tick).clamp(min=0)))
    # a flat quantile function gives exactly its value, whatever the draw
    flat = lsim(lspec, hand_table(ticks=(777.0, 777.0)), n, seed=seed)
    flat.set_state(stock={"stone-furnace": 1})
    step(flat, "build", FURNACE)
    assert bool((flat.pend_due == 777).all())


def test_the_machine_appears_when_the_job_is_due_and_the_builder_is_busy_until_then(lspec):
    sim = lsim(lspec, hand_table(ticks=(3000.0, 3000.0)))
    k = lspec.kind_index[FURNACE]
    sim.set_state(stock={"stone-furnace": 2})
    step(sim, "build", FURNACE)  # issue time 30 ticks (DUR_ISSUE of builder_jobs)
    raw = sim.raw()
    assert float(raw.machines[0, k]) == 0.0 and float(sim.stock[0, lspec.item_index["stone-furnace"]]) == 1.0  # bill taken, no machine yet
    assert float(raw.builder_busy[0]) == (3000 - 30) / TICKS_PER_SECOND and int(sim.pend_due[0]) == 3000
    step(sim, "build", FURNACE, check=False)  # one builder: refused (the codec's mask clause hides it from a policy)
    assert not bool(sim.last_valid[0]) and int(sim.invalid_count[0]) == 1 and float(sim.stock[0, lspec.item_index["stone-furnace"]]) == 1.0
    seen = []
    while float(sim.raw().builder_busy[0]) > 0:
        step(sim, "wait")
        seen.append((int(sim.tick[0]), float(sim.machines[0, k]), float(sim.raw().builder_busy[0])))
    ticks = [t for t, _, _ in seen]
    assert ticks == [660, 1260, 1860, 2460, 3060]  # 60 (the build and the refused one) + 600 per WAIT
    assert [m for _, m, _ in seen] == [0, 0, 0, 0, 1]  # present at the first step end at or after the due tick 3000, not at the start
    assert [b for *_, b in seen] == [(3000 - t) / TICKS_PER_SECOND for t in ticks[:4]] + [0.0]
    step(sim, "build", FURNACE)  # idle again
    assert int(sim.pend_due[0]) == 3060 + 3000


def test_a_failed_draw_returns_the_whole_bill_and_a_success_adds_the_drill_with_its_ore(lspec):
    k = lspec.kind_index[DRILL]
    full = {"electric-mining-drill": 1, "wooden-chest": 1, "small-electric-pole": 50}
    for p in (0.0, 1.0):
        sim = lsim(lspec, hand_table(ticks=(2000.0, 2000.0), p=p))
        sim.set_state(stock=full)
        before = sim.stock.clone()
        step(sim, "build", DRILL)
        spent = before - sim.stock
        assert float(spent[0, lspec.item_index["electric-mining-drill"]]) == 1.0 and float(spent[0, lspec.item_index["wooden-chest"]]) == 1.0
        assert float(spent.sum()) > 2.0  # and the poles of the line
        assert bool((sim.pend_items[0] == spent[0]).all())  # the job holds exactly what the step took
        step(sim, "wait", n=4)
        assert not bool(sim.pend_active[0])
        if p == 0.0:
            assert torch.equal(sim.stock, before) and float(sim.machines.sum()) == 0 and float(sim.reach().sum()) == 0
            assert not bool(sim.electrified.any())
            assert sim.raw().skill_record[0, k].tolist() == [0.0, 3.0, float(spent.sum()), 2000.0, 1.0]  # success 0, one job
        else:
            assert float(sim.machines[0, k]) == 1.0 and float(sim.reach()[0, k]) == float(sim.slot_ore[0, 0])  # its slot's ore
            assert bool(sim.electrified[0, 0]) and torch.equal(spent, before - sim.stock)
            assert sim.raw().skill_record[0, k].tolist() == [1.0, 3.0, float(spent.sum()), 2000.0, 1.0]


def test_the_skill_record_is_an_exponential_average_per_kind_and_env(lspec):
    sim = lsim(lspec, hand_table(ticks=(3000.0, 3000.0)), n=2, skill_alpha=0.25)
    k = lspec.kind_index[FURNACE]
    sim.set_state(stock={"stone-furnace": 5})
    sim.job_time_scale[:] = torch.tensor([1.0, 2.0])
    step(sim, "build", FURNACE)
    step(sim, "wait", n=12)  # (120 + 7200 ticks: both jobs, of 3000 and 6000 ticks, are done)
    sim.job_time_scale[:] = torch.tensor([2.0, 1.0])
    step(sim, "build", FURNACE)
    step(sim, "wait", n=12)
    rec = sim.raw().skill_record[:, k]
    assert rec[:, 4].tolist() == [2.0, 2.0] and rec[:, 0].tolist() == [1.0, 1.0]  # jobs, success
    assert rec[0, 3].item() == pytest.approx(3000 + 0.25 * (6000 - 3000)) and rec[1, 3].item() == pytest.approx(6000 + 0.25 * (3000 - 6000))
    assert not bool(sim.raw().skill_record[:, [i for i in range(lspec.n_kinds) if i != k]].any())  # other kinds untouched


def test_simconfig_ranges_scale_durations_and_success(lspec):
    n = 4096
    base = lsim(lspec, hand_table(ticks=(1000.0, 1000.0), p=1.0), n)
    scaled = lsim(lspec, hand_table(ticks=(1000.0, 1000.0), p=1.0), n, seed=3, cfg=SimConfig(job_time_scale=(1.0, 3.0), job_success_scale=(0.5, 0.5)))
    for s in (base, scaled):
        s.set_state(stock={"stone-furnace": 1})
        step(s, "build", FURNACE)
    assert bool((base.pend_due == 1000).all())
    t = scaled.job_time_scale
    assert 1.0 <= float(t.min()) < 1.1 and 2.9 < float(t.max()) <= 3.0 and float(t.mean()) == pytest.approx(2.0, abs=0.05)  # sampled per env
    assert float((scaled.pend_due - 1000.0 * t).abs().max()) <= 0.5 + 1e-3  # rounded to a tick
    assert float(scaled.pend_ok.float().mean()) == pytest.approx(0.5, abs=0.03)  # 1.0 x 0.5
    assert scaled.job_meta()["ranges"] == {"job_time_scale": [1.0, 3.0], "job_success_scale": [0.5, 0.5], "skill_alpha": 0.25}
    for bad in ({"job_time_scale": 0.0}, {"job_success_scale": (2.0, 1.0)}, {"skill_alpha": 0.0}):
        with pytest.raises(ValueError):
            lsim(lspec, hand_table(), cfg=SimConfig(**bad))

# ============================================================================= REMOVE, the bill, CONNECT, pending_job
def play(sim, steps, seed=5, keep=None, per_step=None):
    """Random valid actions of the codec's mask (optionally ANDed with ``keep``, a [A] bool) through MacroVecEnv.  Every action the mask
    allows must be accepted by the simulator; returns the count of actions per type (index = FactorySim.act_type) and the env."""
    sp, codec = sim.spec, sim.codec
    env = MacroVecEnv(sim, codec, EnvConfig(max_steps=10**9, max_game_seconds=1e12))
    env._raw = sim.raw()
    env._state = codec.init_state(env._raw)
    obs, mask = env._observe()
    g = torch.Generator().manual_seed(seed)
    types = torch.zeros(8, dtype=torch.long)
    for i in range(steps):
        if keep is not None:
            mask = mask & keep
        a = torch.multinomial(mask.float(), 1, generator=g)[:, 0]
        types += torch.bincount(sim.act_type[a], minlength=8)
        obs, mask, reward, done, info = env.step(a)
        assert bool(sim.last_valid.all()), [sp.describe_action(int(x)) for x in a[~sim.last_valid]]  # the mask is the simulator's precondition
        assert bool(torch.isfinite(obs).all()) and bool(torch.isfinite(sim.S).all()) and float(sim.S.min()) >= 0.0 and float(sim.machines.min()) >= 0
        assert bool((env.raw.stock == torch.where(sim.is_fluid, env.raw.stock, env.raw.stock.floor())).all())
        if per_step is not None:
            per_step(i, a, env)
    return types, env


def rich(sim, seed=2):
    """Every action type reachable: most technologies, a stock of everything, a few machines (the helper of test_sim.py)."""
    from test_sim import rich_state
    rich_state(sim, sim.spec, seed=seed)


def test_remove_and_connect_actions_are_read_from_the_spec(spec, lspec, rspec, bspec):
    for sp in (spec, lspec):  # the default and the job model alone have none: empty slices
        assert sp.remove_slice.stop == sp.remove_slice.start and sp.connect_slice.stop == sp.connect_slice.start
    sim = lsim(bspec, hand_table())
    K, C = bspec.n_kinds, len(bspec.connect_items)
    assert sim.act_type[bspec.remove_slice].tolist() == [6] * K and sim.act_type[bspec.connect_slice].tolist() == [7] * C
    assert sim.act_kind[bspec.remove_slice].tolist() == list(range(K)) and sim.act_cn[bspec.connect_slice].tolist() == list(range(C))
    assert bool((sim.act_type[:bspec.A_LAUNCH + 1] < 6).all()) and bspec.n_actions == C + K + bspec.A_LAUNCH + 1
    a = bspec.encode_action("connect", "iron-plate")
    assert bspec.decode_action(a) == ("connect", "iron-plate") and int(sim.act_cn[a]) == bspec.connect_items.index("iron-plate")
    a = bspec.encode_action("remove", FURNACE)
    assert int(sim.act_kind[a]) == bspec.kind_index[FURNACE]
    assert FactorySim(rspec, 1, "cpu", SimConfig.deterministic(), duration_table=hand_table()).spec.connect is False


def test_remove_takes_the_machine_out_when_done_and_pays_its_share_of_the_item(rspec):
    sp = rspec
    k, item = sp.kind_index[FURNACE], sp.item_index["stone-furnace"]
    rm = sp.remove_slice.start + k
    sim = lsim(sp, hand_table(ticks=(1000.0, 1000.0), ret=1.0), n=2)
    sim.set_state(stock={"stone-furnace": 0.0})
    sim.set_state(0, machines={FURNACE: 3})  # env 1 has none
    step(sim, rm, check=False)
    assert sim.last_valid.tolist() == [True, False]  # nothing to remove in env 1: refused, no job
    assert sim.pend_active.tolist() == [True, False] and int(sim.pend_cls[0]) == 2
    assert float(sim.machines[0, k]) == 3.0 and float(sim.stock[0, item]) == 0.0  # still standing, nothing paid, until done
    step(sim, rm, check=False)  # the builder is busy
    assert sim.last_valid.tolist() == [False, False]
    step(sim, "wait", n=2)
    assert float(sim.machines[0, k]) == 2.0 and float(sim.stock[0, item]) == 1.0 and not bool(sim.pend_active.any())  # the item back
    # a share below one gives back whole items only (floor): half an item is none, and the machine is gone all the same
    sim = lsim(sp, hand_table(ticks=(500.0, 500.0), ret=0.5), n=1)
    sim.set_state(machines={FURNACE: 2}, stock={"stone-furnace": 0.0})
    step(sim, rm)
    step(sim, "wait", n=2)
    assert float(sim.machines[0, k]) == 1.0 and float(sim.stock[0, item]) == 0.0
    # a machine destroyed while the job runs (the enemy model does that): no refund, no machine out of nothing
    sim = lsim(sp, hand_table(ticks=(500.0, 500.0), ret=1.0), n=1)
    sim.set_state(machines={FURNACE: 1}, stock={"stone-furnace": 0.0})
    step(sim, rm)
    sim.machines[0, k] = 0.0
    step(sim, "wait", n=2)
    assert float(sim.machines[0, k]) == 0.0 and float(sim.stock[0, item]) == 0.0 and not bool(sim.pend_active.any())
    # a failed remove changes nothing; a drill's ore leaves its reach with it
    sim = lsim(sp, hand_table(ticks=(500.0, 500.0), p=0.0, ret=1.0), n=1)
    sim.set_state(machines={FURNACE: 2}, stock={"stone-furnace": 0.0})
    step(sim, sp.remove_slice.start + k)
    step(sim, "wait", n=2)
    assert float(sim.machines[0, k]) == 2.0 and float(sim.stock[0, item]) == 0.0
    kd = sp.kind_index[DRILL]
    sim = lsim(sp, hand_table(ticks=(500.0, 500.0), ret=1.0), n=1)
    sim.set_state(machines={DRILL: 2}, stock={"electric-mining-drill": 0.0})
    slot = float(sim.slot_ore[0, 0])
    assert float(sim.reach()[0, kd]) == 2 * slot
    step(sim, sp.remove_slice.start + kd)
    step(sim, "wait", n=2)
    assert float(sim.machines[0, kd]) == 1.0 and float(sim.reach()[0, kd]) == slot and float(sim.stock[0, sp.item_index["electric-mining-drill"]]) == 1.0


def test_a_drill_built_after_a_remove_reaches_no_more_ore_than_the_ground_holds_outside_the_other_drills_reach(rspec):
    """REMOVE then BUILD used to turn a mined-out slot into a fresh one (issue 15): the removed drill left with its share of the reach,
    and the new one brought a whole slot's ore, more than was in the ground.  A new drill now brings a slot's ore or, if that is less,
    the ore that no standing drill reaches."""
    sp = rspec
    kd, r = sp.kind_index[DRILL], 0  # iron ore
    for ground_slots, brought in ((1.0, 0.5), (2.5, 1.0)):
        sim = lsim(sp, hand_table(ticks=(500.0, 500.0), ret=1.0), n=1)
        slot = float(sim.slot_ore[0, r])
        # two drills that have mined one of their two slots out: one slot's ore within their reach, ``ground_slots`` slots' in the ground
        sim.set_state(machines={DRILL: 2}, stock={"electric-mining-drill": 0.0, "wooden-chest": 1.0, "small-electric-pole": 50.0},
                      ore={"iron-ore": ground_slots * slot}, reach={DRILL: slot})
        step(sim, sp.remove_slice.start + kd)
        step(sim, "wait", n=2)
        assert float(sim.machines[0, kd]) == 1.0 and float(sim.reach()[0, kd]) == 0.5 * slot  # it left with its half of the reach
        step(sim, "build", DRILL)
        step(sim, "wait", n=2)
        assert float(sim.machines[0, kd]) == 2.0
        assert float(sim.reach()[0, kd]) == (0.5 + brought) * slot  # (it was 1.5 slots in both cases)
        assert float(sim.reach()[0, kd]) <= float(sim.raw().ore[0, r])


def test_under_bill_remove_pays_its_share_of_the_bill_whole_and_the_silo_is_never_removed(fullspec, rspec):
    sp = fullspec
    k, ix = sp.kind_index[FURNACE], sp.item_index
    bill = sp.kind_bill[k]
    assert bill[ix["stone-furnace"]] == 1 and bill[ix["inserter"]] == 2 and bill[ix["wooden-chest"]] == 2  # hand-worked in docs/MACRO_SPEC.md 10.3 (bill v2)
    for unlocked in (True, False):  # a cell that set_state placed counts as charged in full, whatever the technologies are
        for ret in (1.0, 0.5, 0.7):
            sim = lsim(sp, hand_table(ticks=(500.0, 500.0), ret=ret), n=1)
            sim.set_state(machines={FURNACE: 2}, stock={n: 0.0 for n in sp.items}, **({"techs": list(sp.techs)} if unlocked else {}))
            step(sim, "remove", FURNACE)
            step(sim, "wait", n=2)
            want = np.floor(ret * bill + 1e-4)  # whole items: floor of each item's share
            assert sim.stock[0].tolist() == want.tolist() and float(sim.machines[0, k]) == 1.0, (unlocked, ret)
    # without ``bill`` the machine's item alone comes back (a BUILD without it takes nothing else of the cell): nothing is minted
    sim = lsim(rspec, hand_table(ticks=(500.0, 500.0), ret=1.0), n=1)
    sim.set_state(machines={FURNACE: 2}, stock={n: 0.0 for n in rspec.items})
    step(sim, "remove", FURNACE)
    step(sim, "wait", n=2)
    assert float(sim.stock.sum()) == 1.0 and float(sim.stock[0, rspec.item_index["stone-furnace"]]) == 1.0
    # the silo: the mask never offers it and the simulator refuses it
    silo = sp.kinds[int(sp.silo_kinds[0])].name
    sim = lsim(sp, hand_table(ticks=(500.0, 500.0)), n=1)
    sim.set_state(machines={silo: 1})
    assert not bool(sim.codec.action_mask(sim.raw())[0, sp.encode_action("remove", silo)])
    step(sim, "remove", silo, check=False)
    assert not bool(sim.last_valid[0]) and not bool(sim.pend_active[0]) and float(sim.machines[0, sp.kind_index[silo]]) == 1.0


def test_under_bill_a_build_takes_what_the_codec_plans_and_the_hand_crafts_lengthen_the_job(fullspec):
    sp = fullspec
    codec = MacroCodec(sp)
    k, ix = sp.kind_index[FURNACE], sp.item_index
    stock = {"stone-furnace": 1, "iron-plate": 60, "copper-plate": 30, "wood": 40}  # no inserter, no chest: both are crafted on the way
    for p in (1.0, 0.0):
        sim = lsim(sp, hand_table(ticks=(2000.0, 2000.0), p=p), codec=codec)
        sim.set_state(stock=stock, techs=list(sp.techs))
        assert bool(codec.action_mask(sim.raw())[0, sp.encode_action("build", FURNACE)])
        ok, consume, gain, seconds = codec.build_execute(sim.whole_stock(), sim.tech_done, torch.tensor([k]), pole_need=sim._pole_need(), machines=sim.machines, power_sat=sim.p_sat)
        assert bool(ok[0]) and float(seconds[0]) > 0 and float(consume[0, ix["iron-plate"]]) > 0 and float(consume[0, ix["wood"]]) > 0
        before = sim.stock.clone()
        step(sim, "build", FURNACE)
        assert torch.equal(before - sim.stock, consume)  # exactly the plan, nothing else (not the old machine + chest + poles)
        assert int(sim.pend_due[0]) == 2000 + round(float(seconds[0]) * TICKS_PER_SECOND)  # the crafts are part of the job
        assert torch.equal(sim.pend_items, consume) and torch.equal(sim.pend_gain, gain)
        step(sim, "wait", n=6)
        assert not bool(sim.pend_active[0])
        if p == 0.0:
            assert torch.equal(sim.stock, before) and float(sim.machines.sum()) == 0  # a failed job returns exactly what it took
        else:
            assert torch.equal(sim.stock, before - consume + gain) and float(sim.machines[0, k]) == 1.0  # the surplus of the crafts is the gain
    # the mask and the simulator agree on a bill that is not complete: nothing to craft the lab's inserter from (a plate furnace is a bootstrap cell
    # under bill v3: with the same stock it is legal and takes its chests only)
    sim = lsim(sp, hand_table(), codec=codec)
    sim.set_state(stock={"stone-furnace": 1, "lab": 1, "iron-plate": 1, "wood": 40}, techs=list(sp.techs))
    assert not bool(codec.action_mask(sim.raw())[0, sp.encode_action("build", "lab")])
    before = sim.stock.clone()
    step(sim, "build", "lab", check=False)
    assert not bool(sim.last_valid[0]) and torch.equal(sim.stock, before) and not bool(sim.pend_active[0])
    assert bool(codec.action_mask(sim.raw())[0, sp.encode_action("build", FURNACE)])
    step(sim, "build", FURNACE)
    assert bool(sim.pend_active[0]) and float(before[0, ix["wood"]] - sim.stock[0, ix["wood"]]) == 4.0 and float(sim.stock[0, ix["inserter"]]) == 0.0
    # the old clauses (machine + chest + poles) are gone under bill: a furnace and a chest in stock are not a bill
    sim.set_state(stock={"stone-furnace": 1, "wooden-chest": 2, "iron-plate": 0, "wood": 0})
    step(sim, "build", FURNACE, check=False)
    assert not bool(sim.last_valid[0])


def _furnace_game(sp, table, **stock):
    """One env with nothing but the given stock and no technology: a furnace cell's inserters cannot be obtained (bill v2)."""
    sim = lsim(sp, table, n=1)
    sim.set_state(stock={**{n: 0.0 for n in sp.items}, **{n.replace("_", "-"): float(v) for n, v in stock.items()}})
    assert bool(sim.codec.bill_unobtainable(sim.tech_done)[0, sp.item_index["inserter"]])
    return sim


def test_under_bill_a_remove_returns_what_the_build_was_charged_whatever_the_technologies_are_by_then(fullspec):
    """Bill v2 charges a BUILD no inserter while none can be had.  The refund used to be decided by the technologies at the time of the
    REMOVE: cells built before ``electronics`` and removed after it returned two inserters each that nobody had paid (30 cells: 60,
    with no iron or copper spent), and a cell charged one inserter returned none before the technology.  The simulator now keeps what
    each kind's standing cells were not charged (``FactorySim.unpaid``) and leaves exactly that out of the refund."""
    sp = fullspec
    k, ix = sp.kind_index[FURNACE], sp.item_index
    have = lambda sim, n: float(sim.stock[0, ix[n]])
    table = hand_table(ticks=(100.0, 100.0), ret=1.0)
    # three cells built with no inserter to be had: none charged, and none returned after the technology either
    sim = _furnace_game(sp, table, stone_furnace=3, wood=40)
    for _ in range(3):
        step(sim, "build", FURNACE), step(sim, "wait")
    assert float(sim.machines[0, k]) == 3 and have(sim, "inserter") == 0 and have(sim, "wood") == 40 - 3 * 4
    assert sim.unpaid[0, k].tolist() == [6.0 if int(c) == ix["inserter"] else 0.0 for c in sim.waiv_cols]
    sim.set_state(techs=["electronics"])
    assert not bool(sim.codec.bill_unobtainable(sim.tech_done)[0, ix["inserter"]])
    for _ in range(3):
        step(sim, "remove", FURNACE), step(sim, "wait")
    assert float(sim.machines[0, k]) == 0 and have(sim, "inserter") == 0  # (it was 6)
    assert have(sim, "stone-furnace") == 3 and have(sim, "wooden-chest") == 6 and float(sim.unpaid.sum()) == 0
    assert float(sim.produced[0, ix["inserter"]]) == 0  # nothing in the stock that was neither there at the start nor produced
    # one inserter in stock: the BUILD takes it, and the REMOVE returns it before the technology as after it (it returned 0 and 2)
    for tech_first in (False, True):
        sim = _furnace_game(sp, table, stone_furnace=1, wood=40, inserter=1)
        step(sim, "build", FURNACE), step(sim, "wait")
        assert have(sim, "inserter") == 0
        if tech_first:
            sim.set_state(techs=["electronics"])
        step(sim, "remove", FURNACE), step(sim, "wait")
        assert have(sim, "inserter") == 1 and float(sim.unpaid.sum()) == 0, tech_first
    # an uncharged cell and a charged one of the same kind: the uncharged parts go first, the two REMOVEs return two inserters in all
    sim = _furnace_game(sp, table, stone_furnace=2, wood=40)
    step(sim, "build", FURNACE), step(sim, "wait")
    sim.set_state(techs=["electronics"], stock={"inserter": 2})
    step(sim, "build", FURNACE), step(sim, "wait")
    assert float(sim.machines[0, k]) == 2 and have(sim, "inserter") == 0
    step(sim, "remove", FURNACE), step(sim, "wait")
    assert have(sim, "inserter") == 0
    step(sim, "remove", FURNACE), step(sim, "wait")
    assert have(sim, "inserter") == 2 and float(sim.machines[0, k]) == 0
    # the share: floor(share x what was charged), per item
    sim = _furnace_game(sp, hand_table(ticks=(100.0, 100.0), ret=0.5), stone_furnace=1, wood=40, inserter=1)
    step(sim, "build", FURNACE), step(sim, "wait")
    step(sim, "remove", FURNACE), step(sim, "wait")
    assert have(sim, "inserter") == 0 and have(sim, "wooden-chest") == 1  # floor(0.5 x 1) and floor(0.5 x 2)


def test_what_a_cell_was_not_charged_is_kept_with_the_cell(fullspec):
    """A BUILD that fails leaves nothing behind, a reset clears the record, and cells the enemy destroys take theirs with them."""
    sp = fullspec
    k, ix = sp.kind_index[FURNACE], sp.item_index
    ins = int((sim_cols := lsim(sp, hand_table()).waiv_cols).tolist().index(ix["inserter"]))
    assert sorted(sp.items[int(c)] for c in sim_cols) == ["inserter", "wooden-chest"]
    sim = _furnace_game(sp, hand_table(ticks=(100.0, 100.0), p=0.0), stone_furnace=1, wood=40)
    step(sim, "build", FURNACE), step(sim, "wait")
    assert float(sim.machines[0, k]) == 0 and float(sim.unpaid.sum()) == 0 and float(sim.stock[0, ix["stone-furnace"]]) == 1  # the bill is back
    sim = _furnace_game(sp, hand_table(ticks=(100.0, 100.0)), stone_furnace=3, wood=40)
    for _ in range(3):
        step(sim, "build", FURNACE), step(sim, "wait")
    assert float(sim.unpaid[0, k, ins]) == 6
    sim.machines[0, k] = 1.0  # two cells are destroyed
    step(sim, "wait")
    assert float(sim.unpaid[0, k, ins]) == 2
    sim.reset()
    assert float(sim.unpaid.sum()) == 0 and float(sim.pend_waived.sum()) == 0


def test_a_cell_built_while_a_same_plate_cell_stands_is_charged_in_full_and_its_remove_returns_the_full_share(fullspec):
    """Bill v4 in the simulator (issue 43): with an iron-plate cell standing a second one is charged its parts in full, so ``unpaid`` stays 0 and a REMOVE
    returns the whole share; the same stock with no cell standing waives the inserters (``unpaid`` 2).  The poor stock is not enough for the full bill with a
    cell standing, so the BUILD is invalid there (nothing taken): a ``build_execute`` that did not see the standing machines would build it."""
    sp = fullspec
    k, ix = sp.kind_index[FURNACE], sp.item_index
    table = hand_table(ticks=(100.0, 100.0), ret=1.0)
    have = lambda sim, n: float(sim.stock[0, ix[n]])
    # the parts are in stock: charged in full, nothing unpaid, and the REMOVE returns all of it
    sim = _furnace_game(sp, table, stone_furnace=1, wood=40, inserter=2, wooden_chest=2)
    sim.set_state(techs=["electronics"], machines={FURNACE: 1})
    ins = sim.waiv_cols.tolist().index(ix["inserter"])
    step(sim, "build", FURNACE), step(sim, "wait")
    assert float(sim.machines[0, k]) == 2 and have(sim, "inserter") == 0 and have(sim, "wooden-chest") == 0
    assert float(sim.unpaid[0, k].sum()) == 0
    step(sim, "remove", FURNACE), step(sim, "wait")
    assert float(sim.machines[0, k]) == 1 and have(sim, "inserter") == 2 and have(sim, "wooden-chest") == 2 and have(sim, "stone-furnace") == 1
    assert float(sim.unpaid.sum()) == 0
    # a poor stock (3 iron plates pay no inserter): a cell stands, so the BUILD is refused and nothing is taken ...
    poor = dict(stone_furnace=1, wood=40, iron_plate=3, copper_plate=20)
    sim = _furnace_game(sp, table, **poor)
    sim.set_state(techs=["electronics"], machines={FURNACE: 1})
    before = sim.stock.clone()
    step(sim, "build", FURNACE, check=False)
    assert not bool(sim.last_valid.all()) and int(sim.invalid_count[0]) == 1 and torch.equal(sim.stock, before)
    assert float(sim.machines[0, k]) == 1 and float(sim.unpaid.sum()) == 0
    # ... and with no cell standing the same stock builds it, waived two inserters
    sim = _furnace_game(sp, table, **poor)
    sim.set_state(techs=["electronics"])
    step(sim, "build", FURNACE), step(sim, "wait")
    assert float(sim.machines[0, k]) == 1 and float(sim.unpaid[0, k, ins]) == 2


def test_random_builds_and_removes_never_mint_or_lose_an_inserter(fullspec):
    """24 random games of BUILD, REMOVE and WAIT on the three stone-furnace cells, with a few inserters in stock, no way to make one, and
    the technology that unlocks the recipe arriving in the middle: the stock never holds more inserters than at the start, and once
    every cell is removed again (share 1) it holds exactly as many."""
    sp = fullspec
    codec = MacroCodec(sp)
    ix, n = sp.item_index, 24
    kinds = [sp.kind_index[f"stone-furnace:{r}"] for r in ("iron-plate", "copper-plate", "stone-brick")]
    sim = lsim(sp, hand_table(ticks=(100.0, 900.0), p=0.7, ret=1.0), n=n, seed=5, codec=codec, cfg=SimConfig())
    g = torch.Generator().manual_seed(11)
    start = torch.randint(0, 6, (n,), generator=g).float()
    sim.set_state(stock={name: 0.0 for name in sp.items})
    sim.set_state(stock={"stone-furnace": 30.0, "wood": 600.0})
    sim.S[:, sim.sXI][:, ix["inserter"]] = start
    sim.S[:, sim.POOL0:sim.PAD] = 0.0  # no ore: no furnace ever runs, so no copper plate and no technology by itself
    env = MacroVecEnv(sim, codec, EnvConfig(max_steps=10**9, max_game_seconds=1e12))
    env._raw = sim.raw()
    env._state = codec.init_state(env._raw)
    obs, mask = env._observe()
    keep = torch.zeros(sp.n_actions, dtype=torch.bool)
    keep[sp.A_WAIT] = True
    for kk in kinds:
        keep[sp.build_slice.start + kk] = keep[sp.remove_slice.start + kk] = True
    removes = 0
    for t in range(240):
        if t == 100:
            sim.set_state(techs=["electronics"])
            env._raw = sim.raw()
            obs, mask = env._observe()
        if t >= 200:  # only REMOVE and WAIT from here on, until nothing stands
            keep[sp.build_slice] = False
        m = mask & keep
        a = torch.multinomial(m.float(), 1, generator=g)[:, 0]
        removes += int(((a >= sp.remove_slice.start) & (a < sp.remove_slice.stop)).sum())
        obs, mask, reward, done, info = env.step(a)
        assert bool(sim.last_valid.all())
        assert bool((sim.stock[:, ix["inserter"]] <= start + 1e-6).all()), t
    for _ in range(80):  # every env removes what is left (a remove can fail its draw: it is tried again)
        m = mask & keep
        a = torch.where(m[:, sp.remove_slice].any(1), sp.remove_slice.start + m[:, sp.remove_slice].float().argmax(1), torch.full((n,), sp.A_WAIT))
        obs, mask, reward, done, info = env.step(a)
    assert removes > 100 and float(sim.machines[:, kinds].sum()) == 0 and not bool(sim.pend_active.any())
    assert sim.stock[:, ix["inserter"]].tolist() == start.tolist()
    assert float(sim.unpaid.sum()) == 0


def test_randomized_games_conserve_items_exactly(fullspec):
    """No machine can run (no ore, no fuel, no power), so the stockpile changes only through jobs; every env keeps a shadow ledger that
    is computed from the codec's own plan (independently of the simulator) and from the success draws it reads: -consume at the start
    of a BUILD, +consume on a failure, +gain on a success, +floor(share x bill) on a REMOVE.  The simulator's stock must equal it,
    exactly, in every step of 24 random games of 200 steps (random success draws, durations, WAIT_LONG).  Bill v3 waives parts of a bill
    (``codec.bill_waived``, on the stock a BUILD saw), the cells keep them per kind, and a REMOVE returns the share of what was charged: the
    ledger keeps ``unpaid`` [B, K, I] the same way (a build adds what it waived, a remove takes what it skipped, never more than the standing
    cells can hold) and the refund is floor(share x (bill - skipped)).
    This ledger MIRRORS the simulator's unpaid rule (what a BUILD waives joins its kind's cells, what a REMOVE skips leaves them, never more than the
    standing cells hold) instead of checking it independently: it catches the simulator and the codec drifting apart, not a wrong rule; the rule itself is
    pinned by test_bill_v2.py (joint choice, invariant) and the invariant test there (what a BUILD takes + what it waives = the bill)."""
    sp = fullspec
    codec = MacroCodec(sp)
    ret = 0.6
    sim = lsim(sp, hand_table(ticks=(200.0, 3500.0), p=0.5, ret=ret), n=24, seed=9, codec=codec, cfg=SimConfig())
    rich(sim)
    sim.set_state(stock={n: 0.0 for n in ("iron-ore", "copper-ore", "coal", "stone", "wood", "crude-oil", "solid-fuel")}, techs=list(sp.techs))
    sim.machines.zero_()
    sim.machines[:, sp.kind_index["lab"]] = 1  # a lab without research or power does nothing
    sim.S[:, sim.POOL0:sim.PAD] = 0.0
    env = MacroVecEnv(sim, codec, EnvConfig(max_steps=10**9, max_game_seconds=1e12))
    env._raw = sim.raw()
    env._state = codec.init_state(env._raw)
    obs, mask = env._observe()
    keep = torch.zeros(sp.n_actions, dtype=torch.bool)
    for sl in (slice(sp.A_WAIT, sp.A_WAIT_LONG + 1), sp.build_slice, sp.remove_slice):
        keep[sl] = True
    keep[sp.build_slice.start + sp.kind_index["offshore-pump"]] = False  # the one machine that runs without fuel or power: it makes water
    shadow = sim.stock.clone()
    kind_bill = torch.as_tensor(sp.kind_bill)
    unpaid = torch.zeros(24, sp.n_kinds, sp.n_items)  # the parts the standing cells of each kind were not charged
    held = torch.zeros(24, sp.n_items)  # what the pending job adds to (a build) or takes from (a remove) ``unpaid`` when it succeeds
    rows = torch.arange(24)
    g = torch.Generator().manual_seed(3)
    kinds_started = set()
    for _ in range(200):
        mask = mask & keep
        a = torch.multinomial(mask.float(), 1, generator=g)[:, 0]
        before = dict(active=sim.pend_active.clone(), start=sim.pend_start.clone(), items=sim.pend_items.clone(), ok=sim.pend_ok.clone(),
                      cls=sim.pend_cls.clone(), k=sim.pend_k.clone(), gain=sim.pend_gain.clone(), machines=sim.machines.clone())
        kind = sim.act_kind[a]
        whole = sim.whole_stock()
        ok, consume, gain, _ = codec.build_execute(whole, sim.tech_done, kind, pole_need=sim._pole_need(), machines=sim.machines, power_sat=sim.p_sat)  # the plan, before the step
        waived = codec.bill_waived(whole, sim.tech_done, kind, pole_need=sim._pole_need(), machines=sim.machines, power_sat=sim.p_sat)
        full = kind_bill[kind]
        skip = torch.minimum(full, torch.minimum(unpaid[rows, kind], sim.machines.gather(1, kind.unsqueeze(1)) * full))  # (what a remove would skip)
        held_old = held.clone()
        is_build = sim.act_type[a] == 3
        obs, mask, reward, done, info = env.step(a)
        assert bool(sim.last_valid.all())
        shadow -= consume * is_build.float().unsqueeze(1)  # the bill leaves now
        kinds_started |= set(kind[is_build].tolist())
        fin = before["active"] & (~sim.pend_active | (sim.pend_start != before["start"]))  # the job of before finished in this step
        succ = fin & before["ok"]
        back = fin & ~before["ok"] & (before["cls"] == 0)
        stands = before["machines"].gather(1, before["k"].unsqueeze(1))[:, 0] >= 1
        refund = torch.floor(ret * (kind_bill[before["k"]] - held_old * (before["cls"] == 2).float().unsqueeze(1)) + 1e-4)
        shadow += (before["items"] * back.float().unsqueeze(1) + before["gain"] * (succ & (before["cls"] == 0)).float().unsqueeze(1)
                   + refund * (succ & (before["cls"] == 2) & stands).float().unsqueeze(1))
        assert torch.equal(sim.stock, shadow)
        sign = (succ & (before["cls"] == 0)).float() - (succ & (before["cls"] == 2) & stands).float()  # the finished job's parts join or leave its cells
        unpaid += torch.nn.functional.one_hot(before["k"], sp.n_kinds).float().unsqueeze(2) * (sign.view(-1, 1) * held_old).unsqueeze(1)
        unpaid = torch.minimum(unpaid, sim.machines.unsqueeze(2) * kind_bill.unsqueeze(0)).clamp(min=0.0)
        began = sim.pend_active & (~before["active"] | (sim.pend_start != before["start"]))  # a job started in this step
        held = torch.where(began.unsqueeze(1), waived * (sim.pend_cls == 0).float().unsqueeze(1) + skip * (sim.pend_cls == 2).float().unsqueeze(1), held)
    assert len(kinds_started) >= 5 and float(sim.machines.sum()) > 24 and int(sim.invalid_count.sum()) == 0


def test_connect_is_played_through_the_mask_and_pending_job_names_every_job(bspec):
    sp = bspec
    iron = sp.connect_items.index("iron-plate")
    codec = MacroCodec(sp)
    sim = lsim(sp, hand_table(ticks=(900.0, 900.0), p=1.0), codec=codec, n=2)
    sim.set_state(machines={FURNACE: 1}, techs=list(sp.techs))
    gear = next(k.name for k in sp.kinds if k.role == "crafter" and sp.kind_in[k.index, sp.item_index["iron-plate"]] > 0 and k.name != FURNACE)
    sim.set_state(0, machines={gear: 1})  # env 0: a maker and a user of iron plates stand; env 1: only the maker
    cn = sp.encode_action("connect", "iron-plate")
    raw = sim.raw()
    assert raw.connect_ok.shape == (2, len(sp.connect_items)) and raw.connect_ok.dtype == torch.bool and raw.connect_need.dtype == torch.float32
    assert raw.connect_ok[:, iron].tolist() == [True, False]  # a route needs a source and a starved target
    assert float(raw.connect_need.min()) >= 1.0 and bool((raw.connect_need == raw.connect_need.round()).all())
    assert raw.pending_job.tolist() == [PENDING_NONE] * 2
    need = int(raw.connect_need[0, iron])
    belt = sp.item_index["transport-belt"]
    assert need == math.ceil(math.exp((math.log(8.0) + math.log(89.0)) / 2)) == 27  # the prior has no figure: the tiles of the run, at the midpoint
    sim.set_state(stock={n: 0.0 for n in sp.items})
    sim.set_state(stock={"transport-belt": float(need + 3)})
    assert codec.action_mask(sim.raw())[:, cn].tolist() == [True, False]
    before = sim.stock.clone()
    step(sim, cn, check=False)
    assert sim.last_valid.tolist() == [True, False] and sim.pend_cls.tolist()[0] == 1
    assert float((before - sim.stock)[0, belt]) == need and float((before - sim.stock)[0].sum()) == need  # the pieces of the run, no more
    assert torch.equal(sim.stock[1], before[1])
    assert sim.raw().pending_job.tolist() == [cn, PENDING_NONE]  # the action id, CONNECT target included
    assert sim.raw().connect_need[0, iron] == need  # the same number the next step: the run is part of the env's state
    step(sim, "wait", n=2)
    assert sim.connected.tolist() == [1, 0] and sim.raw().pending_job.tolist() == [PENDING_NONE] * 2  # only the counter changes (docs/SIM.md 14.12)
    # a run is charged in pieces of the mover: short of one piece, the mask refuses and the simulator agrees
    sim.set_state(0, stock={"transport-belt": float(need - 1), "iron-plate": 0.0, "iron-gear-wheel": 0.0})
    assert not bool(codec.action_mask(sim.raw())[0, cn])
    step(sim, cn, check=False)
    assert not bool(sim.last_valid[0])
    # a failed job returns the pieces
    sim = lsim(sp, hand_table(ticks=(900.0, 900.0), p=0.0), codec=codec, n=1)
    sim.set_state(stock={n: 0.0 for n in sp.items})
    sim.set_state(machines={FURNACE: 1, gear: 1}, stock={"transport-belt": float(need)}, techs=list(sp.techs))
    step(sim, cn)
    assert float(sim.stock[0, belt]) == 0.0
    step(sim, "wait", n=2)
    assert float(sim.stock[0, belt]) == need and int(sim.connected[0]) == 0
    # the other jobs: BUILD and REMOVE with the bill, housekeeping, and the builder idle again
    sim = lsim(sp, hand_table(ticks=(900.0, 900.0)), codec=codec, n=1)
    sim.set_state(machines={FURNACE: 20}, stock={"stone-furnace": 1, "inserter": 5, "wooden-chest": 5}, techs=list(sp.techs))
    step(sim, "build", FURNACE)
    assert int(sim.raw().pending_job[0]) == sp.encode_action("build", FURNACE)
    step(sim, "wait", n=2)
    step(sim, "remove", FURNACE)
    assert int(sim.raw().pending_job[0]) == sp.encode_action("remove", FURNACE)
    sim = lsim(sp, hand_table(ticks=(900.0, 900.0), rates={"haul": 1.0}), codec=codec, n=1)  # housekeeping: 0.33 arrivals a minute
    sim.set_state(machines={FURNACE: 20})
    seen = set()
    for _ in range(40):
        step(sim, "wait_long")
        seen.add(int(sim.raw().pending_job[0]))
    assert PENDING_HOUSEKEEPING in seen and PENDING_NONE in seen  # the executor's own work, and a free builder


def test_the_run_of_connect_comes_from_the_table_or_a_seeded_draw_and_the_mask_and_the_charge_agree(bspec):
    sp = bspec
    iron, power, water = (sp.connect_items.index(x) for x in ("iron-plate", "power", "water"))
    # no figure in the table: tiles of a route in the SimConfig range per env and target, poles for power; fixed by the env's seed
    sim = lsim(bspec, hand_table(), n=64, seed=4, cfg=SimConfig())
    need0 = sim.raw().connect_need.clone()
    assert float(need0[:, iron].min()) >= 8 and float(need0[:, iron].max()) <= 89 and float(need0[:, iron].std()) > 5  # tiles, one draw per env
    assert float(need0[:, power].min()) >= 3 and float(need0[:, power].max()) <= 13  # SimConfig.pole_line["default"], the survey's poles
    assert float((need0[:, iron] - need0[:, water]).abs().max()) > 0  # another target, another run
    step(sim, "wait_long", n=3)
    assert torch.equal(sim.raw().connect_need, need0)  # the mask of every step reads what the charge will take
    again = lsim(bspec, hand_table(), n=64, seed=4, cfg=SimConfig())
    assert torch.equal(again.raw().connect_need, need0) and not torch.equal(lsim(bspec, hand_table(), n=64, seed=5, cfg=SimConfig()).raw().connect_need, need0)
    sim.reset(torch.tensor([0, 1]))
    assert not torch.equal(sim.raw().connect_need[:2], need0[:2]) and torch.equal(sim.raw().connect_need[2:], need0[2:])  # a new episode, a new run
    # a table with a figure: its mean of the mover in the machine count's bucket, times the spread; midpoint 1.0 with randomize off
    t = hand_table(edges=(10.0,), items={"transport-belt": 20.0, "pipe": 7.0})
    t.rows["connect"].items_mean["transport-belt"] = np.array([20.0, 40.0])
    t.hash = t.to_dict()["hash"]
    sim = lsim(bspec, t, n=2)
    sim.set_state(1, machines={FURNACE: 20})
    need = sim.raw().connect_need
    assert need[:, iron].tolist() == [20.0, 40.0] and float(need[0, water]) == 7.0  # (the pipe: fluid targets take pipes)
    sim = lsim(bspec, t, n=1, cfg=SimConfig(connect_spread=(2.0, 2.0)))
    assert float(sim.raw().connect_need[0, iron]) == 40.0
    for bad in ({"connect_tiles": (5.0, 2.0)}, {"connect_spread": 0.0}):
        with pytest.raises(ValueError):
            lsim(bspec, hand_table(), cfg=SimConfig(**bad))
    assert lsim(bspec, hand_table()).job_meta()["ranges"]["connect_tiles"] == [8.0, 89.0]  # the run model is part of what a header records


def test_every_job_is_played_and_completes_under_all_the_settings_on_both_variants(fullspec, bspec):
    for sp, table_seed in ((fullspec, 11), (bspec, 12)):
        sim = FactorySim(sp, 48, "cpu", SimConfig(), seed=table_seed, duration_table=DurationTable.load())
        rich(sim)
        sim.set_state(stock={"transport-belt": 120.0, "pipe": 40.0})
        types, env = play(sim, 300, seed=7)
        assert bool((types[[1, 2, 3, 4, 6]] > 0).all()) and (types[7] > 0 if sp.connect else types[7] == 0), types  # mine, craft, build, research, remove
        assert int(sim.invalid_count.sum()) == 0 and int(sim.hk_ticks.sum()) > 0
        assert float(sim.machines.sum()) > 0 and float(env.raw.skill_record[:, :, 4].sum()) > 10
        if sp.connect:
            assert int(sim.connected.sum()) > 0  # CONNECT started and completed
        assert bool((sim.pend_due[sim.pend_active] > sim.tick[sim.pend_active]).all())


# ============================================================================= a job completes inside the step
def furnace_game(lspec, scale, n=None, **cfg):
    """A burner furnace on iron ore, fuelled; the job that places it lasts 300 x scale ticks (scale per env); returns the simulator after
    the BUILD (30 ticks) and one WAIT_LONG (3600 ticks)."""
    n = n or len(scale)
    sim = lsim(lspec, hand_table(ticks=(300.0, 300.0)), n=n, **cfg)
    sim.set_state(stock={"stone-furnace": 1, "iron-ore": 5000, "coal": 500})
    sim.job_time_scale[:] = torch.tensor(scale, dtype=torch.float32)
    step(sim, "build", FURNACE)
    step(sim, "wait_long")
    return sim


def test_a_job_due_early_in_a_long_wait_gives_its_machine_the_output_of_the_rest_of_the_step(lspec):
    """The job is due at tick 300 (270 into the 3600-tick WAIT_LONG, which starts at tick 30): the machine is placed at the next
    sub-step boundary (a sub-step is 300 ticks) and works for 11 of the 12 sub-steps, 55 s; at 900 ticks (870 in) 9 sub-steps, 45 s; a job that
    comes due after the step gives nothing.  Before slice M2 the machine appeared at the end of the step: 0, 0, 0."""
    sim = furnace_game(lspec, [1.0, 3.0, 17.0])
    k, plate = lspec.kind_index[FURNACE], lspec.item_index["iron-plate"]
    rate = float(sim.A_out[k, plate])  # plates per machine-second, from the game data
    assert rate == pytest.approx(1 / 3.2)
    assert sim.produced[:, plate].tolist() == pytest.approx([55 * rate, 45 * rate, 0.0], rel=1e-4)
    assert sim.machines[:, k].tolist() == [1.0, 1.0, 0.0] and sim.pend_active.tolist() == [False, False, True]  # (5100 ticks: in the next step)
    assert float(sim.stock[0, lspec.item_index["iron-ore"]]) == pytest.approx(5000 - 55 * rate, rel=1e-5)
    assert float(sim.stock[0, lspec.item_index["stone-furnace"]]) == 0.0
    step(sim, "wait_long")  # the third job (due at 5100) comes due 1470 ticks into this step: boundary 5, so 7 sub-steps, 35 s
    assert float(sim.machines[2, k]) == 1.0 and float(sim.produced[2, plate]) == pytest.approx(35 * rate, rel=1e-4)
    assert float(sim.produced[0, plate]) == pytest.approx(115 * rate, rel=1e-4)


def test_mid_step_completion_is_the_same_in_the_compact_and_the_masked_scheme_and_in_a_mixed_batch(lspec):
    """Long actions among short ones are integrated alone (``compact_fraction``); a job that completes at sub-step 5 of a 12-sub-step
    WAIT_LONG must give the same state whether the batch is gathered (1.0) or integrated whole (0.0)."""
    outs = []
    for frac in (0.0, 1.0):
        sim = lsim(lspec, hand_table(ticks=(300.0, 300.0)), n=6, cfg=SimConfig.deterministic(compact_fraction=frac))
        sim.set_state(stock={"stone-furnace": 1, "iron-ore": 5000, "coal": 500})
        sim.job_time_scale[:] = torch.tensor([1.0, 5.0, 9.0, 1.0, 5.0, 40.0])
        step(sim, "build", FURNACE)
        a = torch.tensor([lspec.A_WAIT_LONG, lspec.A_WAIT_LONG, lspec.A_WAIT_LONG, lspec.A_WAIT, lspec.A_WAIT, lspec.A_WAIT_LONG])
        sim.step(a)
        sim.step(a)
        outs.append(sim)
    a, b = outs
    for name in ("machines", "pend_active", "pend_due", "tick", "electrified"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    for name in ("S", "produced", "consumed"):  # (a batched matmul of another size may sum in another order)
        assert torch.allclose(getattr(a, name), getattr(b, name), rtol=1e-5, atol=1e-3), name
    k, plate = lspec.kind_index[FURNACE], lspec.item_index["iron-plate"]
    assert float(a.produced[1, plate]) > float(a.produced[2, plate]) > 0  # an earlier job, more output
    assert float(a.machines[0, k]) == 1.0 and float(a.produced[3, plate]) > 0  # (WAIT: 600 ticks: the 300-tick job inside it too)


def test_a_drill_placed_inside_the_step_mines_for_the_rest_of_it_and_a_removed_one_stops(lspec, rspec):
    burner = "burner-mining-drill:iron-ore"
    drill, ore = lspec.kind_index[burner], lspec.item_index["iron-ore"]
    sim = lsim(lspec, hand_table(ticks=(300.0, 300.0)), n=1)
    sim.set_state(stock={"burner-mining-drill": 1, "wooden-chest": 1, "coal": 100, "iron-ore": 0}, techs=list(lspec.techs))
    step(sim, "build", burner)
    assert float(sim.reach()[0, drill]) == 0.0
    step(sim, "wait_long")
    rate = float(sim.A_out[drill, ore])
    # the slot's ore is in reach from the boundary (not a step later) and the drill mined from there: 55 s
    assert float(sim.machines[0, drill]) == 1.0 and float(sim.produced[0, ore]) == pytest.approx(55 * rate, rel=1e-4) and rate > 0
    assert float(sim.reach()[0, drill]) == pytest.approx(float(sim.slot_ore[0, 0]) * float(sim.burner_share[0]) - 55 * rate, rel=1e-4)
    sim = lsim(rspec, hand_table(ticks=(300.0, 300.0)), n=1)
    sim.set_state(machines={FURNACE: 1}, stock={"iron-ore": 5000, "coal": 500, "stone-furnace": 0})
    plate, k = rspec.item_index["iron-plate"], rspec.kind_index[FURNACE]
    rate = float(sim.A_out[k, plate])
    step(sim, "remove", FURNACE)
    step(sim, "wait_long")
    assert float(sim.machines[0, k]) == 0.0 and float(sim.stock[0, rspec.item_index["stone-furnace"]]) == 1.0
    assert float(sim.produced[0, plate]) == pytest.approx(5.5 * rate, rel=1e-4)  # it worked through the issue step (0.5 s) and the first sub-step of the WAIT (5 s)


def test_caps_off_is_the_codecs_none_the_simulator_overflows_nothing_and_the_default_still_caps(spec):
    from factorio_rl.sim import factory_sim
    sp = MacroSpec(spec.gd, caps_off=True)
    assert CAPS_OFF == factory_sim._BIG == 1e20 and bool((MacroCodec(sp).caps(torch.zeros(1, sp.n_kinds)) == CAPS_OFF).all())
    k, plate = sp.kind_index[FURNACE], sp.item_index["iron-plate"]
    res = {}
    for name, s_ in (("off", sp), ("capped", spec)):
        sim = FactorySim(s_, 2, "cpu", SimConfig.deterministic())
        sim.set_state(machines={FURNACE: 40}, stock={"iron-ore": 1e6, "coal": 1e5})
        cap = float(sim.codec.caps(sim.machines)[0, plate])
        for _ in range(12):
            sim.step(torch.full((2,), s_.A_WAIT_LONG))
            assert bool(torch.isfinite(sim.S).all()) and bool(torch.isfinite(sim.C).all()) and bool(torch.isfinite(sim.raw().stock).all())
        res[name] = (float(sim.stock[0, plate]), cap, float(sim.C[0, sim.cCAP][plate]))
    assert res["capped"][0] <= res["capped"][1] + 1e-3 and res["capped"][2] == res["capped"][1]  # the default stops at the cap
    assert res["off"][0] > 3 * res["capped"][1] and res["off"][2] == float(torch.tensor(CAPS_OFF))  # (1e20 in float32) caps_off: no cap, so the furnaces ran on
    # and under the job settings, with the production of the factory in the loop, nothing becomes inf or NaN
    full = MacroSpec(spec.gd, logistics="belts", remove=True, bill=True, builder_jobs=True, caps_off=True)
    sim = FactorySim(full, 24, "cpu", SimConfig(), seed=3, duration_table=DurationTable.load())
    rich(sim)
    sim.set_state(machines={FURNACE: 30}, stock={"iron-ore": 1e6, "coal": 1e5})
    play(sim, 120, seed=1)
    assert bool(torch.isfinite(sim.S).all()) and bool(torch.isfinite(sim.C).all()) and float(sim.S.max()) < 1e19


def test_the_game_of_every_job_setting_is_pinned(bspec, fullspec, reference):
    """The games of the settings (all RawObs fields, pending_job, connect_ok and connect_need too): there is no origin to record them
    from (the origin does not play these settings), so they pin THIS implementation: a later change to the job path (the bill, the run
    of CONNECT, mid-step completion, the refund) must change them on purpose, and then the reference is recorded again (see
    ``record_reference`` below).  Which part is platform-independent: the integer state (masks, flags, actions, the pending job, the
    counters) is compared byte for byte, the floats by their sums at every step to ``series_atol`` and ``SUM_RTOL``, as for the origin games; the same-process checks next
    to it (``test_the_job_path_is_the_setting_and_the_table_one_the_others_condition`` and the compact / masked equality) need no pin."""
    table = DurationTable.load()
    assert table.hash == "812b17de7b3c"  # the stub prior the reference was recorded with
    for name, sp in (("inserters+remove+bill+jobs", fullspec), ("belts+remove+bill+jobs", bspec)):
        assert_trace_matches(trace(sp, duration_table=table, all_fields=True), reference[name], name)
    assert trace(bspec, duration_table=table, all_fields=True, seed=32)["exact"] != reference["belts+remove+bill+jobs"]["exact"]


def record_reference(path=REF_FILE):
    """Regenerate the job-setting half of the reference of this file (``python tests/test_sim_durations.py --record-jobs``) on THIS
    platform and say so in the file; the origin half was recorded from the origin checkouts with this very ``trace`` and is carried over."""
    spec_ = MacroSpec()
    ref = json.loads(Path(path).read_text(encoding="utf-8"))
    table = DurationTable.load()
    for name, sp in (("inserters+remove+bill+jobs", MacroSpec(spec_.gd, logistics="inserters", remove=True, bill=True, builder_jobs=True)),
                     ("belts+remove+bill+jobs", MacroSpec(spec_.gd, logistics="belts", remove=True, bill=True, builder_jobs=True))):
        got = trace(sp, duration_table=table, all_fields=True)
        ref["cases"][name] = {"exact": got["exact"], "sums": {k: [float(f"{x:.10g}") for x in v] for k, v in got["sums"].items()}, **added_layers(got)}
    ref["meta"]["job_cases_recorded_on"] = {"platform": sys.platform, "torch": torch.__version__}
    Path(path).write_text(json.dumps(ref, sort_keys=True), encoding="utf-8", newline="\n")


def added_layers(got):
    """The two layers of issue 25 of a trace, as the reference file stores them."""
    return {"wsums": {k: [float(f"{x:.10g}") for x in v] for k, v in got["wsums"].items()},
            "stock_env": [[float(f"{x:.10g}") for x in row] for row in got["stock_env"]]}


def play_case(spec, name):
    """Any case of the reference file by name, as its test plays it."""
    if name in NEW_CASES:
        return play_new_case(spec, name)
    if "+jobs" in name:
        sp = MacroSpec(spec.gd, logistics=name.split("+")[0], remove=True, bill=True, builder_jobs=True)
        return trace(sp, duration_table=DurationTable.load(), all_fields=True)
    sp, rw = origin_case(spec, name)
    return trace(sp, rw=rw)


def record_weighted(path=REF_FILE):
    """``python tests/test_sim_durations.py --record-weighted``: add the position-weighted sums and the stock per env (issue 25) to every
    case of the reference on THIS platform.  A case gets them only from a game that matches its recorded layers (the integer state exactly,
    the plain sums to their tolerance), so for the origin cases they are the origin game's too, to that tolerance; the recorded plain layers
    are not touched."""
    spec_ = MacroSpec()
    ref = json.loads(Path(path).read_text(encoding="utf-8"))
    for name in sorted(ref["cases"]):
        got = play_case(spec_, name)
        assert_trace_matches({k: v for k, v in got.items() if k not in ("wsums", "stock_env")}, ref["cases"][name], name)
        ref["cases"][name].update(added_layers(got))
    ref["meta"]["weighted_layers_recorded_on"] = {"platform": sys.platform, "torch": torch.__version__, "cpu_threads": torch.get_num_threads(),
                                                 "note": "wsums and stock_env of every case (issue 25), from games that match the recorded layers"}
    Path(path).write_text(json.dumps(ref, sort_keys=True), encoding="utf-8", newline="\n")


def record_all(path=REF_FILE, why=""):
    """``python tests/test_sim_durations.py --record-all "why"``: record EVERY case of the reference again from this checkout, the
    origin games too.  This is for a change of the default game that both owners agreed on (the first: the pole cap of 200, issue 18):
    from then on the "origin" games pin the default simulator as it was at that change, not as it was at the origin checkouts, and the
    file's meta says which change and why."""
    assert why, "say which agreed change of the default game this recording belongs to"
    spec_ = MacroSpec()
    ref = json.loads(Path(path).read_text(encoding="utf-8"))
    for name in sorted(ref["cases"]):
        got = play_case(spec_, name)
        ref["cases"][name] = {"exact": got["exact"], **({"events": got["events"]} if "events" in got else {}),
                              "sums": {k: [float(f"{x:.10g}") for x in v] for k, v in got["sums"].items()}, **added_layers(got)}
    ref["meta"].setdefault("default_game_changes", []).append(
        {"why": why, "platform": sys.platform, "torch": torch.__version__, "cpu_threads": torch.get_num_threads(),
         "note": "every case recorded again from the checkout that makes this change; the entries *_recorded_on above describe the earlier recordings"})
    Path(path).write_text(json.dumps(ref, sort_keys=True), encoding="utf-8", newline="\n")


def record_waves_case(path=REF_FILE):
    """``python tests/test_sim_durations.py --record-waves``: record the game of natural attack groups (``defence+waves``, issue 25 D6) on
    THIS platform and say which in the file.  No other case is touched."""
    ref = json.loads(Path(path).read_text(encoding="utf-8"))
    got = play_new_case(MacroSpec(), "defence+waves")
    ref["cases"]["defence+waves"] = {"exact": got["exact"], "events": got["events"],
                                     "sums": {k: [float(f"{x:.10g}") for x in v] for k, v in got["sums"].items()}, **added_layers(got)}
    ref["meta"]["waves_case_recorded_on"] = {"platform": sys.platform, "torch": torch.__version__, "cpu_threads": torch.get_num_threads(),
                                             "note": "defence+waves (issue 25, D6): CPU, float32; no attack is injected, the groups are the threat model's own"}
    Path(path).write_text(json.dumps(ref, sort_keys=True), encoding="utf-8", newline="\n")


def record_new_cases(path=REF_FILE):
    """``python tests/test_sim_durations.py --record-new``: record the reference games of issue 14 (``NEW_CASES``) on THIS platform, say
    which in the file, and drop the byte digests of the earlier layout."""
    ref = json.loads(Path(path).read_text(encoding="utf-8"))
    for name in NEW_CASES[:2]:  # (the third, defence+waves, has its own recorder: record_waves_case)
        got = play_new_case(MacroSpec(), name)
        ref["cases"][name] = {"exact": got["exact"], "events": got["events"],
                              "sums": {k: [float(f"{x:.10g}") for x in v] for k, v in got["sums"].items()}, **added_layers(got)}
    ref.pop("bytes", None)
    ref["meta"]["new_cases_recorded_on"] = {"platform": sys.platform, "torch": torch.__version__, "cpu_threads": torch.get_num_threads(),
                                            "note": "late-start and defence+attack (issue 14): CPU, float32; the integer layer and the events are exact, "
                                                    "the sums to the tolerance of series_atol"}
    Path(path).write_text(json.dumps(ref, sort_keys=True), encoding="utf-8", newline="\n")


# ============================================================================= housekeeping occupies the builder
def test_housekeeping_arrivals_are_poisson_whatever_the_builder_does_and_wait_for_an_idle_one(lspec):
    """lambda = 2 arrivals of 300 ticks per one-minute step (haul, 100 machines, 1.2 per machine and hour): none is lost to a
    one-per-step cap, and the share of the builder they take is lambda x 300 / 3600 ticks = 1/6 exactly in expectation."""
    n, steps, rate, M, d = 4096, 20, 1.2, 100, 300.0
    lam = rate * M * 60 / 3600
    assert lam == pytest.approx(2.0)
    sim = lsim(lspec, hand_table(ticks=(d, d), rates={"haul": rate}), n, seed=1)
    sim.set_state(machines={FURNACE: M})
    step(sim, "wait_long", n=steps)
    assert float(sim.builder_busy_share().mean()) == pytest.approx(lam * d / 3600, abs=0.004)  # 0.1667; a one-per-step draw gives 0.1441
    assert bool((sim.hk_ticks == sim.occ_ticks).all()) and bool((sim.hk_ticks % 300 == 0).all())  # whole arrivals
    total = (sim.hk_ticks + sim.hk_backlog_ticks).float() / d  # arrivals so far (the last step's still wait in the pending job or the backlog)
    assert float(total.mean()) == pytest.approx(lam * steps, rel=0.01) and float(total.var()) == pytest.approx(lam * steps, rel=0.1)  # Poisson
    assert bool((sim.pend_cls[sim.pend_active] == 3).all())
    # arrivals are sorted into classes by the rates' shares, each with its own row
    t = hand_table(ticks=(100.0, 100.0), rates={"haul": 1.0, "refuel": 1.0})
    t.rows["refuel"].ticks_q[:] = 500.0
    t.hash = t.to_dict()["hash"]
    mix = lsim(lspec, t, n, seed=2)
    mix.set_state(machines={FURNACE: 60})
    step(mix, "wait_long")
    want = 2 * 60 * 60 / 3600 * (100 + 500) / 2  # ticks per env: arrivals (2 per machine-hour x 1 minute x 60) x the mean of the two rows
    assert float((mix.hk_ticks + mix.hk_backlog_ticks).float().mean()) == pytest.approx(want, rel=0.03)
    # more arrivals in a step than the slots drawn one by one: the rest enter at the row's mean, so the total stays right
    big = lsim(lspec, hand_table(ticks=(1000.0, 5000.0), rates={"haul": 600.0}), 512, seed=3)  # 100 machines: 1000 arrivals a minute
    big.set_state(machines={FURNACE: M})
    step(big, "wait_long")
    assert float((big.hk_ticks + big.hk_backlog_ticks).float().mean()) == pytest.approx(1000 * 3000, rel=0.02)


def test_a_strategist_that_builds_back_to_back_leaves_the_backlog_standing_not_dropped(lspec):
    """The design's rule: housekeeping runs when the builder is idle and the strategist started no job in its step.  A policy that
    builds every step therefore never gets it, but the work is not forgotten: it accumulates, and is done when the builder is let go."""
    n, steps = 2048, 10
    rate, M = 400.0, 100  # 5.6 arrivals of 2000 ticks per 30-tick step (the issue time of builder_jobs)
    t = hand_table(ticks=(30.0, 30.0), rates={"haul": rate})  # builds are over inside the step; a haul takes 2000 ticks
    t.rows["haul"].ticks_q[:] = 2000.0
    t.hash = t.to_dict()["hash"]
    busy = lsim(lspec, t, n, seed=4)
    busy.set_state(machines={FURNACE: M}, stock={"stone-furnace": 1000.0})
    lam_step = rate * M * 30 / 216000
    step(busy, "build", FURNACE, n=steps)
    assert int(busy.hk_ticks.sum()) == 0 and int(busy.occ_ticks.sum()) == n * steps * 30  # not one tick of housekeeping ran
    assert float(busy.hk_backlog_ticks.float().mean()) == pytest.approx(
        sum(rate * (M + k) * 30 / 216000 * 2000 for k in range(steps)), rel=0.03) and lam_step > 5  # (each build adds a machine, so a higher rate)
    t.rows["*"].ticks_q[:] = 3000.0  # a long job holds the builder: arrivals during it are kept, not dropped
    t.hash = t.to_dict()["hash"]
    slow = lsim(lspec, t, 1024, seed=5)
    slow.set_state(machines={FURNACE: M}, stock={"stone-furnace": 5.0})
    step(slow, "build", FURNACE)
    step(slow, "wait", n=4)  # 2430 ticks in all, the job runs to 3000
    assert bool(slow.pend_active.all()) and int(slow.hk_ticks.sum()) == 0
    assert float(slow.hk_backlog_ticks.float().mean()) == pytest.approx(rate * M * 2430 / 216000 * 2000, rel=0.02)
    step(busy, "wait")  # the strategist stops: the whole backlog becomes one job of the builder
    assert bool((busy.pend_cls == 3).all()) and bool((busy.hk_backlog_ticks == 0).all())
    assert float(busy.raw().builder_busy.mean()) > 100.0
    step(busy, "build", FURNACE, check=False)  # and a busy builder refuses the next build
    assert not bool(busy.last_valid.any())


def test_the_builders_busy_share_comes_out_of_the_arrival_rate_and_the_job_length(lspec):
    n, steps = 4096, 20
    t = hand_table(ticks=(600.0, 600.0), rates={"haul": 0.03})  # 3 arrivals per hour of 100 machines, 10 s each
    sim = lsim(lspec, t, n, seed=4)
    sim.set_state(machines={FURNACE: 100})
    step(sim, "wait_long", n=steps)
    lam = 3 / 60  # arrivals per one-minute step: Poisson, so the share is exactly lam x 600 / 3600 (the old one-per-step draw lost 2.4 %)
    assert float(sim.builder_busy_share().mean()) == pytest.approx(lam * 600 / 3600, abs=0.0004)
    assert bool((sim.hk_ticks == sim.occ_ticks).all())
    t = hand_table(ticks=(600.0, 600.0))  # no rates in the table: no housekeeping at all
    quiet = lsim(lspec, t, 64)
    quiet.set_state(machines={FURNACE: 100})
    step(quiet, "wait_long", n=5)
    assert int(quiet.occ_ticks.sum()) == 0 and not bool(quiet.pend_active.any()) and int(quiet.hk_backlog_ticks.sum()) == 0


def test_a_thin_bucket_borrows_and_every_draw_that_did_is_counted(lspec):
    t = hand_table(ticks=(500.0, 500.0), edges=(10.0,), n_jobs=[5, 100], min_jobs=30)
    t.rows["*"].ticks_q[1] = 2000.0  # the populated bucket
    t.hash = t.to_dict()["hash"]
    sim = lsim(lspec, t, n=3)
    sim.set_state(stock={"stone-furnace": 1})
    sim.set_state(1, machines={FURNACE: 20})  # env 0: no machines (bucket 0); env 1: 20 (bucket 1)
    sim.set_state(2, machines={FURNACE: 10})  # env 2: exactly on the edge: a bucket holds machines >= its lower edge
    step(sim, "build", FURNACE)
    assert sim.borrowed_draws.tolist() == [1, 0, 0] and sim.pend_due.tolist() == [2000] * 3  # bucket 0 drew from bucket 1
    assert sim.dur.report["borrowed_buckets"] > 0

# ============================================================================= fitting from job logs
def synth_records(n, seed=0, haul=0):
    """logi-job/2 records whose ticks follow a known law: a log-normal (sigma 0.3) around 800 / 1500 / 2600 ticks for fewer than 100,
    100 to 299 and 300 or more machines; 90 % connected below 300 machines, 70 % above."""
    g = np.random.default_rng(seed)
    recs = []
    for i in range(n + haul):
        m = int(g.integers(0, 400))
        med = 800.0 if m < 100 else 1500.0 if m < 300 else 2600.0
        ticks = int(round(med * math.exp(0.3 * g.standard_normal())))
        ok = g.random() < (0.9 if m < 300 else 0.7)
        recs.append({"format": JOBS_FORMAT, "job": i, "kind": (FURNACE, "lab")[i % 2], "t_start": 0.0, "t_end": ticks / 60.0, "ticks": ticks,
                     "anchor": [1, 2], "anchor_dist": 10.0, "store_dist": 20.0, "machines_at_start": m, "walk_ticks": 100, "walk_tiles": 15.0,
                     "trips": 1, "placements": 4 + (i % 3), "removed": 0, "invalid": 0, "items_spent": {"inserter": 2 + i % 2},
                     "clearing": {"trees": 0, "rocks": 0}, "skill_hash": "oracle", "window": 14, "level": 4,
                     "status": "connected" if ok else "failed", "fail_reason": None if ok else "no space",
                     "job_eta": float(g.uniform(0.2, 1.0)), "flow": 0.5, "ideal": 0.6, **({"job_type": "haul"} if i >= n else {})})
    return recs


def write_jobs(path, recs):
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")


def test_fit_durations_recovers_the_distribution_that_generated_the_log(lspec, tmp_path):
    write_jobs(tmp_path / "a.jobs.jsonl", synth_records(12000, seed=1, haul=300))
    recs = load_jobs(tmp_path / "a.jobs.jsonl", items=lspec.item_index, kinds=lspec.kind_index)  # the log passes the real parser
    t = fit_table(recs, n_buckets=4, min_jobs=30, machine_hours=1500.0)
    assert t.label == "measured" and t.n_buckets == 4
    assert np.allclose(t.bucket_edges, [100, 200, 300], atol=8)  # quantiles of the pooled machines_at_start (uniform 0..399)
    z = np.array([D.NormalDist().inv_cdf(float(x)) for x in np.clip(np.arange(NQ) / (NQ - 1), 0.02, 0.98)])
    row = t.rows["*"]
    for b, med in ((0, 800.0), (2, 1500.0), (3, 2600.0)):  # (bucket 1 straddles the cut at 100 as far as its edge drifts)
        want = med * np.exp(0.3 * z)
        assert np.allclose(row.ticks_q[b, 2:-2], want[2:-2], rtol=0.07), (b, row.ticks_q[b, 2:-2] / want[2:-2])
    assert row.p_success[0] == pytest.approx(0.9, abs=0.04) and row.p_success[3] == pytest.approx(0.7, abs=0.05)
    assert row.n_jobs.sum() == 12000 and row.placements_mean[0] == pytest.approx(5.0, abs=0.1)
    assert row.items_mean["inserter"][0] == pytest.approx(2.5, abs=0.1) and row.eta_q.shape == (4, NQ)
    assert FURNACE in t.rows and "lab" in t.rows and t.rows[FURNACE].n_jobs.sum() == 6000  # one row per kind of the log, and the pool
    assert t.rows["haul"].rate_per_machine_hour == pytest.approx(300 / 1500.0) and "refuel" not in t.rows
    assert fit_table(recs, machine_hours=None).rows["haul"].rate_per_machine_hour is None  # no exposure, no rate
    b = D.BoundDurations(t, lspec, "cpu")  # and the simulator can use it: the log's kinds have their own rows
    assert b.report["kind_rows"] == 2 and b.report["pooled_rows"] == lspec.n_kinds - 2 and "refuel" in b.report["housekeeping_rate_missing"]
    with pytest.raises(DurationError):
        fit_table([r for r in recs if r.get("job_type") == "haul"])  # no build job: no pooled row


def test_the_fit_leaves_timeouts_out_keeps_failed_jobs_apart_and_the_simulator_draws_them_so(lspec):
    recs = synth_records(6000, seed=3)
    for r in recs:
        if r["status"] == "failed":
            r["ticks"] *= 3  # a failed job is a slow one in this log
    for r in recs[::50]:
        if r["status"] == "connected":
            r.update(status="partial", fail_reason="half done")
    recs += [{**recs[0], "status": "timeout", "fail_reason": "cap", "ticks": 10 ** 6, "job": 9000 + i} for i in range(300)]
    t = fit_table(recs, n_buckets=3)
    row = t.rows["*"]
    assert int(row.n_timeout.sum()) == 300 and int(row.n_jobs.sum()) == 6000  # counted, and in no other number
    # a timeout has no success duration; it is a failure that lasts the ticks its record says (format 2, issue 41), here the cap 10 ** 6
    # (the fit keeps the timeouts as an exact point mass: their share and their cap, apart from the failed jobs' own ticks)
    assert float(row.ticks_q.max()) < 1e5 and float(row.ticks_q_fail.max()) < 1e5 and t.version == 2
    assert float(row.timeout_ticks.max()) == 10 ** 6 and bool((row.timeout_ticks[:2] == 0).all()) and bool((row.timeout_ticks[2:] == 10 ** 6).all())
    assert bool((row.ticks_q_fail[:, 16] > 1.8 * row.ticks_q[:, 16]).all())  # the failed ones are slower than the connected ones
    assert 0.005 < float(row.p_partial[0]) < 0.03 and float(row.p_success.max()) < 0.95
    assert all(not r.p_partial is None for r in t.rows.values())
    again = DurationTable.from_dict(json.loads(json.dumps(t.to_dict())))  # survives the file
    assert np.array_equal(again.rows["*"].ticks_q_fail, row.ticks_q_fail) and np.array_equal(again.rows["*"].n_timeout, row.n_timeout)
    # the simulator: a job that does not connect draws from the failed-job quantiles
    tab = hand_table(ticks=(100.0, 100.0), p=0.5)
    tab.rows["*"].ticks_q_fail = np.full((1, NQ), 5000.0)
    tab.hash = tab.to_dict()["hash"]
    sim = lsim(lspec, tab, n=512, seed=6)
    sim.set_state(stock={"stone-furnace": 1})
    step(sim, "build", FURNACE)
    assert bool((sim.pend_due[sim.pend_ok] == 100).all()) and bool((sim.pend_due[~sim.pend_ok] == 5000).all())
    assert 100 < int(sim.pend_ok.sum()) < 412


# ============================================================================= the review of slice D2: the table and the jobs
def thin_table(n_thin=21, rate=5.0, share=0.5):
    """A measured table whose pooled row is well measured (100 jobs, min_jobs 30) and whose housekeeping and remove rows are thin."""
    t = hand_table(edges=(), n_jobs=[100], min_jobs=30, rates={"haul": 0.1, "refuel": 0.1, "rebuild": rate}, ret=share)
    for cls in JOB_CLASSES:
        t.rows[cls].n_jobs = np.array([n_thin])
    t.hash = t.to_dict()["hash"]
    return t


def test_a_thin_row_borrows_its_durations_from_the_pooled_row_but_keeps_its_own_rate_and_return_share(lspec):
    """21 jobs under min_jobs 30: the quantiles come from the pooled row, but what the row measured about ITSELF stands: a class with
    a measured rate of 5.0 an hour per machine is drawn (it was 0.0: never), a remove that gave back half its item pays half (it was 1.0)."""
    t = thin_table()
    t.rows["rebuild"].ticks_q = t.rows["rebuild"].ticks_q * 0 + 7.0  # (what the thin row says about durations is not used)
    b = D.BoundDurations(t, lspec, "cpu")
    K = lspec.n_kinds
    assert {"rebuild", "remove", "haul"} <= set(b.report["row_fallbacks"])
    assert float(b.rate[K + JOB_CLASSES.index("rebuild")]) == 5.0 and float(b.rate[K + JOB_CLASSES.index("haul")]) == pytest.approx(0.1)
    assert float(b.ret[b.row_remove]) == 0.5 and not b.report["return_share_assumed"]
    assert float(b.tq[K + JOB_CLASSES.index("rebuild"), 0, 0]) == 1000.0  # the pooled row's, not the thin row's 7
    assert b.report["housekeeping_rate_missing"] == []
    # a row that measured no rate still says so
    t2 = thin_table()
    t2.rows["rebuild"].rate_per_machine_hour = None
    assert "rebuild" in D.BoundDurations(t2, lspec, "cpu").report["housekeeping_rate_missing"]


def test_the_pieces_of_a_connect_run_are_never_those_of_the_pooled_build_row(bspec):
    """Without a connect row (or with a thin one) the row of the CONNECT is the pooled one for its durations, but the bills of the
    pooled builds are no run of belts: its items_mean is left out, and the run is the seeded draw of the route."""
    t = hand_table(items={"transport-belt": 20.0, "pipe": 7.0, "small-electric-pole": 9.0})
    del t.rows["connect"]
    t.hash = t.to_dict()["hash"]
    sim = lsim(bspec, t, n=1)
    need = sim.raw().connect_need[0]
    iron, power = (bspec.connect_items.index(x) for x in ("iron-plate", "power"))
    assert float(need[iron]) != 20.0 and 8.0 <= float(need[iron]) <= 89.0 and float(need[power]) != 9.0  # tiles and poles of the draw
    t3 = hand_table(edges=(), n_jobs=[100], min_jobs=30, items={"transport-belt": 20.0})
    t3.rows["connect"].n_jobs = np.array([5])  # a thin connect row: the same
    t3.hash = t3.to_dict()["hash"]
    assert float(lsim(bspec, t3, n=1).raw().connect_need[0, iron]) != 20.0
    assert float(lsim(bspec, hand_table(items={"transport-belt": 20.0}), n=1).raw().connect_need[0, iron]) == 20.0  # its own row: read


def test_a_table_with_a_number_the_simulator_cannot_run_on_is_refused(lspec):
    """A return share of 2.0 mints furnaces, a negative arrival rate crashes the first step, a NaN passes every comparison: refused
    when the file is read and when a table built in memory is bound to a simulator."""
    for field, bad in (("return_share", 2.0), ("return_share", -0.1), ("return_share", float("nan")), ("rate_per_machine_hour", -1.0),
                       ("rate_per_machine_hour", float("inf"))):
        t = hand_table(rates={"haul": 0.5}, ret=0.5)
        row = t.rows["remove" if field == "return_share" else "haul"]
        setattr(row, field, bad)
        with pytest.raises(DurationError, match=field):
            D.BoundDurations(t, lspec, "cpu")
        with pytest.raises(DurationError, match=field):  # (the file: the hash is made over what is in it)
            doc = t.to_dict()
            doc["hash"] = content_hash(doc)
            DurationTable.from_dict(json.loads(json.dumps(doc, allow_nan=True)))
    t = hand_table()
    t.rows["*"].p_success[0] = float("nan")
    with pytest.raises(DurationError, match="NaN"):
        D.BoundDurations(t, lspec, "cpu")
    t = hand_table()
    t.rows["*"].ticks_q_fail = np.full((1, NQ), float("nan"))
    with pytest.raises(DurationError, match="NaN"):
        D.BoundDurations(t, lspec, "cpu")
    t = hand_table(n_jobs=[-3])
    with pytest.raises(DurationError, match="n_jobs"):
        DurationTable.from_dict(t.to_dict())
    D.BoundDurations(hand_table(rates={"haul": 0.0}, ret=1.0), lspec, "cpu")  # the edges of the ranges are fine


def test_the_fit_counts_a_timeout_against_p_success_and_min_jobs_protects_the_quantiles():
    recs = synth_records(600, seed=4)
    for r in recs:
        r.update(machines_at_start=5, status="connected")
    base = fit_table(recs, n_buckets=1, min_jobs=30)
    assert float(base.rows["*"].p_success[0]) == 1.0 and int(base.rows["*"].n_ticks[0]) == 600
    recs += [{**recs[0], "status": "timeout", "fail_reason": "cap", "ticks": 10 ** 6, "job": 9000 + i} for i in range(200)]
    row = fit_table(recs, n_buckets=1, min_jobs=30).rows["*"]
    assert float(row.p_success[0]) == pytest.approx(600 / 800) and int(row.n_jobs[0]) == 600 and int(row.n_timeout[0]) == 200
    assert float(row.ticks_q.max()) < 1e5  # the cap is no duration
    h = synth_records(100, seed=5, haul=40)  # housekeeping arrivals: the timed-out ones are arrivals too
    h = [r for r in h if r.get("job_type") == "haul"] + [r for r in h if r.get("job_type") != "haul"][:30]
    h += [{**h[0], "status": "timeout", "ticks": 10 ** 6, "job": 7000 + i} for i in range(10)]
    assert fit_table(h, n_buckets=1, machine_hours=50.0).rows["haul"].rate_per_machine_hour == pytest.approx(50 / 50.0)
    # 100 jobs of which 3 connected: n_jobs 100 would call the bucket populated, but its quantile function is 3 samples
    few = synth_records(100, seed=6)
    for i, r in enumerate(few):
        r.update(machines_at_start=5 if i < 70 else 500, status="connected" if i in (1, 2, 3) or i >= 70 else "failed")
    t = fit_table(few, n_buckets=10, min_jobs=30)
    row = t.rows["*"]
    assert row.n_jobs.tolist() == [70, 0, 30] and row.n_ticks.tolist() == [3, 0, 30]  # (a bucket between the two machine counts is empty)
    assert DurationTable.from_dict(json.loads(json.dumps(t.to_dict()))).rows["*"].n_ticks.tolist() == [3, 0, 30]
    assert D.BoundDurations._populated(row, 30).tolist() == [False, False, True]  # the first bucket borrows: 70 jobs, 3 quantile samples


def jobs(kind, machines, n_ok, n_bad=0, n_cut=0, job_type=None, spent=None):
    """logi-job records of one kind at one machine count: ``n_ok`` that connected, ``n_bad`` that failed, ``n_cut`` that timed out."""
    base = synth_records(1)[0]
    out = []
    for i, st in enumerate(["connected"] * n_ok + ["failed"] * n_bad + ["timeout"] * n_cut):
        r = {**base, "job": i, "kind": kind, "machines_at_start": machines, "status": st, "ticks": 10 ** 6 if st == "timeout" else 600,
             "fail_reason": None if st == "connected" else "x"}
        if job_type:
            r["job_type"] = job_type
        if spent is not None:
            r["items_spent"] = spent
        out.append(r)
    return out


def built_success_share(sp, table, kind, n=2000):
    """The share of ``n`` simulated BUILDs of ``kind`` (at no machines: the first bucket) whose success draw came out connected."""
    sim = lsim(sp, table, n=n, seed=4)
    sim.set_state(stock={"electric-mining-drill": 1, "wooden-chest": 1, "small-electric-pole": 50, "stone-furnace": 1})
    step(sim, "build", kind)
    return float(sim.pend_ok.float().mean())


def test_a_bucket_that_mostly_fails_keeps_its_own_success_rate_and_borrows_only_its_durations(lspec):
    """Issue 9: a drill row of 100 jobs per bucket of which 5 connected has 5 samples of a duration (they come from the pooled row) but
    100 samples of whether a job connects: it binds p_success 0.05, not the pooled row's 0.7625 (74.8 % of 2000 builds used to succeed)."""
    recs = []
    for m in (5, 500):
        recs += jobs(DRILL, m, 5, 95) + jobs(FURNACE, m, 300)
    t = fit_table(recs, n_buckets=2, min_jobs=30)
    assert t.rows[DRILL].p_success.tolist() == [0.05, 0.05] and t.rows["*"].p_success.tolist() == [0.7625, 0.7625]
    assert t.rows[DRILL].n_ticks.tolist() == [5, 5] and t.rows[DRILL].n_jobs.tolist() == [100, 100]
    b = D.BoundDurations(t, lspec, "cpu")
    k = lspec.kind_index[DRILL]
    assert DRILL in b.report["row_fallbacks"]  # its durations are the pooled row's ...
    assert torch.equal(b.tq[k], torch.as_tensor(t.rows["*"].ticks_q, dtype=torch.float32))
    assert b.pok[k].tolist() == pytest.approx([0.05, 0.05])  # ... its success rate its own
    assert abs(built_success_share(lspec, t, DRILL) - 0.05) < 0.02
    assert abs(built_success_share(lspec, t, FURNACE) - 1.0) < 1e-9  # (the well measured furnace row)


def test_a_connect_row_of_timeouts_binds_its_own_success_rate(lspec):
    """Issue 9: 25 connected runs and 200 timeouts fit 0.111, and the simulator binds it (it bound 1.0, the pooled row's)."""
    recs = jobs(FURNACE, 5, 100) + jobs("-", 5, 25, 0, 200, job_type="connect")
    t = fit_table(recs, n_buckets=1, min_jobs=30)
    assert float(t.rows["connect"].p_success[0]) == pytest.approx(25 / 225) and int(t.rows["connect"].n_ticks[0]) == 25
    b = D.BoundDurations(t, lspec, "cpu")
    assert "connect" in b.report["row_fallbacks"] and float(b.pok[b.row_connect, 0]) == pytest.approx(25 / 225)
    assert torch.equal(b.tq[b.row_connect], b.tq[lspec.kind_index[FURNACE]])  # the durations are the pooled row's


def test_a_bucket_of_70_jobs_of_which_3_connected_binds_its_share_not_the_neighbours(lspec):
    """Issue 9, the case of ``test_the_fit_counts_a_timeout_against_p_success...``: the first bucket borrows its quantiles from the third
    (30 connected), but its own 3 of 70 stand."""
    few = synth_records(100, seed=6)
    for i, r in enumerate(few):
        r.update(machines_at_start=5 if i < 70 else 500, status="connected" if i in (1, 2, 3) or i >= 70 else "failed")
    t = fit_table(few, n_buckets=10, min_jobs=30)
    row = t.rows["*"]
    b = D.BoundDurations(t, lspec, "cpu")
    k = lspec.kind_index[DRILL]  # a kind without a row: the pooled one
    assert float(b.pok[k, 0]) == pytest.approx(3 / 70) and float(b.pok[k, 2]) == 1.0
    assert D.BoundDurations._populated(row, 30).tolist() == [False, False, True]
    assert D.BoundDurations._p_populated(row, 30).tolist() == [True, False, True]
    assert float(b.pok[k, 1]) == pytest.approx(3 / 70)  # the empty bucket between them reads the lower one
    assert torch.equal(b.tq[k, 0], b.tq[k, 2])  # the durations of the first are the third's
    assert bool(b.borrowed[k, 0]) and bool(b.borrowed[k, 1]) and not bool(b.borrowed[k, 2])


def test_the_failures_of_a_bucket_below_min_jobs_are_still_borrowed():
    """The own rate needs min_jobs jobs of ANY outcome: a bucket of 20 jobs (timeouts included) reads its neighbour's share."""
    recs = jobs(FURNACE, 5, 2, 8, 10) + jobs(FURNACE, 500, 60, 0, 40)
    row = fit_table(recs, n_buckets=2, min_jobs=30).rows["*"]
    assert D.BoundDurations._p_populated(row, 30).tolist() == [False, True]
    assert D.BoundDurations._populated(row, 30).tolist() == [False, True]


def test_the_connect_row_fits_the_pieces_per_target_class():
    """Issue 9, the smaller part: 180 belt runs that put up 2 poles and 20 power runs of 12 are 12 poles for a power run (the mean over the
    200 runs that spend poles was 3), 30 belts for a belt run, 20 pipes for a pipe run.  Without a power run in the bucket: no figure (0:
    the simulator then draws the pole count of the run)."""
    recs = jobs(FURNACE, 5, 40)
    runs = (jobs("-", 5, 180, job_type="connect", spent={"transport-belt": 30, "small-electric-pole": 2})
            + jobs("-", 5, 20, job_type="connect", spent={"small-electric-pole": 12})
            + jobs("-", 5, 20, job_type="connect", spent={"pipe": 20}))
    row = fit_table(recs + runs, n_buckets=1, min_jobs=10).rows["connect"]
    assert float(row.items_mean["small-electric-pole"][0]) == 12.0 and float(row.items_mean["transport-belt"][0]) == 30.0
    assert float(row.items_mean["pipe"][0]) == 20.0
    stopped = jobs("-", 5, 0, 100, job_type="connect", spent={"small-electric-pole": 2})  # failed belt runs that only got their poles up
    assert float(fit_table(recs + runs + stopped, n_buckets=1, min_jobs=10).rows["connect"].items_mean["small-electric-pole"][0]) == 12.0
    belts_only = jobs("-", 5, 180, job_type="connect", spent={"transport-belt": 30, "small-electric-pole": 2})
    assert float(fit_table(recs + belts_only, n_buckets=1, min_jobs=10).rows["connect"].items_mean["small-electric-pole"][0]) == 0.0


def test_the_bucket_edges_min_jobs_and_every_row_array_of_a_table_are_checked(lspec):
    """Issue 15, the table items: NaN or infinite edges, ``min_jobs`` of 0 or a fraction, a wrong-length ``n_ticks``, a ``p_success`` above
    1 or a quantile function that decreases are refused for a table built in memory (binding) and for a file."""
    def refused(mutate, match):
        t = hand_table(edges=(10.0,), n_jobs=[100, 100], min_jobs=30)
        mutate(t)
        with pytest.raises(DurationError, match=match):
            D.BoundDurations(t, lspec, "cpu")
        return t

    refused(lambda t: setattr(t, "bucket_edges", np.array([float("nan")])), "finite")
    refused(lambda t: setattr(t, "bucket_edges", np.array([float("inf")])), "finite")
    refused(lambda t: t.rows.pop("*"), "pooled")  # (a DurationError, not the KeyError of the lookup)
    refused(lambda t: setattr(t, "min_jobs", 0), "min_jobs")
    refused(lambda t: setattr(t, "min_jobs", -3), "min_jobs")
    refused(lambda t: setattr(t, "min_jobs", 2.5), "min_jobs")
    refused(lambda t: setattr(t.rows["*"], "n_ticks", np.array([100])), "n_ticks")
    refused(lambda t: setattr(t.rows["*"], "n_ticks", np.array([100, -1])), "n_ticks")
    refused(lambda t: setattr(t.rows["*"], "n_timeout", np.array([1, 2, 3])), "n_timeout")
    refused(lambda t: setattr(t.rows["*"], "n_jobs", np.array([100])), "n_jobs")
    refused(lambda t: t.rows["*"].p_success.__setitem__(0, 1.5), "p_success")
    refused(lambda t: t.rows["*"].p_success.__setitem__(1, -0.1), "p_success")
    refused(lambda t: setattr(t.rows["*"], "p_success", np.array([0.5])), "p_success")
    refused(lambda t: t.rows["*"].ticks_q.__setitem__((0, 5), 1e9), "non-decreasing")
    refused(lambda t: t.rows["*"].ticks_q.__setitem__((1, 0), -1.0), "non-decreasing")
    refused(lambda t: setattr(t.rows["*"], "ticks_q", np.zeros((2, 5))), "ticks_q")
    refused(lambda t: setattr(t.rows["*"], "p_partial", np.array([0.1, 2.0])), "p_partial")
    for key, bad in (("bucket_edges", [float("nan")]), ("bucket_edges", [3.0, 3.0]), ("min_jobs", 0), ("min_jobs", 1.5)):
        doc = hand_table(edges=(10.0,), n_jobs=[100, 100], min_jobs=30).to_dict()
        doc[key] = bad
        doc["hash"] = content_hash(doc)
        with pytest.raises(DurationError, match="bucket_edges|min_jobs"):
            DurationTable.from_dict(json.loads(json.dumps(doc, allow_nan=True)))
    D.BoundDurations(hand_table(edges=(10.0,), n_jobs=[100, 100], min_jobs=30), lspec, "cpu")  # and a good one binds
    D.BoundDurations(build_prior(0.15), lspec, "cpu")  # (so does the prior)


def test_the_connect_row_of_a_fit_is_the_mean_of_the_runs_that_use_the_item():
    """180 belt runs and 20 pipe runs of 20 pipes: the pipes of a run are 20, not the mean over all 200 jobs (2.0)."""
    recs = synth_records(40, seed=7)
    runs = []
    for i in range(200):
        pipe = i >= 180
        runs.append({**recs[0], "job": i, "job_type": "connect", "kind": "-", "machines_at_start": 5, "status": "connected", "ticks": 600,
                     "items_spent": {"pipe": 20} if pipe else {"transport-belt": 30}})
    row = fit_table(recs + runs, n_buckets=1, min_jobs=10).rows["connect"]
    assert float(row.items_mean["pipe"][0]) == 20.0 and float(row.items_mean["transport-belt"][0]) == 30.0
    build = fit_table(recs + runs, n_buckets=1, min_jobs=10).rows["*"]
    assert float(build.items_mean["inserter"][0]) == pytest.approx(2.5, abs=0.2)  # a build's bill is still the mean over its jobs


def test_mine_is_refused_while_the_builder_is_busy_as_the_codec_masks_it(lspec):
    sim = lsim(lspec, hand_table(ticks=(3000.0, 3000.0)))
    sim.set_state(stock={"stone-furnace": 1, "iron-ore": 0, "coal": 0})
    step(sim, "build", FURNACE)
    assert bool(sim.pend_active[0])
    ore, mine = float(sim.stock[0, lspec.item_index["iron-ore"]]), lspec.encode_action("mine", "iron-ore")
    before = int(sim.invalid_count[0])
    step(sim, mine, check=False)
    assert not bool(sim.last_valid[0]) and int(sim.invalid_count[0]) == before + 1  # refused, counted, time passes
    assert float(sim.stock[0, lspec.item_index["iron-ore"]]) == ore
    assert not bool(sim.codec.action_mask(sim.raw())[0, mine])  # (the codec says the same)
    step(sim, "wait_long", n=2)
    assert not bool(sim.pend_active[0])
    step(sim, mine)  # idle again: mined
    assert float(sim.stock[0, lspec.item_index["iron-ore"]]) > ore


def test_removing_a_drill_takes_its_share_of_the_reach_that_is_left_not_a_slot(rspec):
    kd = rspec.kind_index[DRILL]
    rm = rspec.remove_slice.start + kd
    for ticks, waits in ((500.0, 2), (300.0, 1)):  # a job that completes at the end of the step, and one inside a long step
        sim = lsim(rspec, hand_table(ticks=(ticks, ticks), ret=1.0))
        sim.set_state(machines={DRILL: 2}, stock={"electric-mining-drill": 0.0}, reach={DRILL: 100.0})  # the pair has mined its patch down
        step(sim, rm)
        step(sim, "wait_long" if ticks == 300.0 else "wait", n=waits)
        assert float(sim.machines[0, kd]) == 1.0
        assert float(sim.reach()[0, kd]) == pytest.approx(50.0, rel=1e-3), ticks  # half of 100, not 0 (a whole slot, capped by what is left)
    sim = lsim(rspec, hand_table(ticks=(500.0, 500.0), ret=1.0))
    sim.set_state(machines={DRILL: 3}, reach={DRILL: 90.0})
    step(sim, rm)
    step(sim, "wait", n=2)
    assert float(sim.reach()[0, kd]) == pytest.approx(60.0, rel=1e-3)
    sim = lsim(rspec, hand_table(ticks=(500.0, 500.0), ret=1.0))
    sim.set_state(machines={DRILL: 1}, reach={DRILL: 40.0})  # the last drill takes all that is left
    step(sim, rm)
    step(sim, "wait", n=2)
    assert float(sim.reach()[0, kd]) == 0.0 and float(sim.machines[0, kd]) == 0.0


def test_working_counts_the_lab_that_completed_inside_the_step(lspec):
    """The first lab of the base appears at a sub-step boundary of a long step and researches for the rest of it: ``working`` said 0
    labs (it read the constants of the start of the step) while the technology progressed."""
    sim = lsim(lspec, hand_table(ticks=(300.0, 300.0)), n=2)
    tgt = "logistics" if "logistics" in lspec.techs else lspec.techs[3]
    sim.set_state(stock={**{i: 50.0 for i in lspec.items}, "lab": 1, "automation-science-pack": 500, "coal": 500},
                  machines={"offshore-pump": 1, "boiler": 2, "steam-engine": 4}, techs=[t for t in lspec.techs if t != tgt])
    sim.set_state(research=tgt)
    sim.job_time_scale[:] = torch.tensor([1.0, 40.0])  # env 1: the job is still running at the end of the step
    step(sim, "build", "lab")
    step(sim, "wait_long")
    lab = lspec.kind_index["lab"]
    assert sim.machines[:, lab].tolist() == [1.0, 0.0] and float(sim.S[0, sim.RES]) > 0  # env 0 researched
    assert sim.working[:, lab].tolist() == [1.0, 0.0]


def test_the_job_stream_repeats_for_a_seed_and_is_shared_by_the_batch(lspec):
    """docs/SIM.md 14.1: the same seed and actions repeat exactly; a draw is NOT a function of (step, env) alone, because
    ``torch.poisson`` takes as many values from the shared generator as the machine counts of the whole batch ask for."""
    def run(other):
        sim = lsim(lspec, DurationTable.load(), n=2, seed=3, cfg=SimConfig())
        sim.set_state(0, machines={FURNACE: 5})
        sim.set_state(1, machines={FURNACE: other})
        us = []
        for _ in range(4):
            sim.step(torch.full((2,), lspec.A_WAIT_LONG))
            us.append(sim._u[0].clone())
        return us
    a, b = run(5), run(400)
    assert all(torch.equal(x, y) for x, y in zip(a, run(5)))
    assert not all(torch.equal(x, y) for x, y in zip(a, b))


def test_the_fit_script_writes_a_table_the_loader_and_the_checker_accept(tmp_path, lspec):
    spec_ = importlib.util.spec_from_file_location("fit_durations", ROOT / "scripts" / "fit_durations.py")
    mod = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mod)
    write_jobs(tmp_path / "x.jobs.jsonl", synth_records(900, seed=2))
    out = tmp_path / "t.json"
    assert mod.main([str(tmp_path / "x.jobs.jsonl"), "--out", str(out), "--buckets", "3", "--min-jobs", "20", "--executor-commit", "abc1234",
                     "--param", "place_ticks=120"]) == 0
    t = DurationTable.load(out)
    assert t.header["executor_commit"] == "abc1234" and t.header["executor_params"] == {"place_ticks": 120.0} and t.header["n_jobs"] == 900
    assert t.header["jobs_hash"] == hashlib.sha256((tmp_path / "x.jobs.jsonl").read_bytes()).hexdigest()[:12] and t.min_jobs == 20
    assert mod.main(["--check", str(out)]) == 0
    sim = lsim(lspec, t, n=8)  # drawn from the measured table without error
    sim.set_state(stock={"stone-furnace": 1})
    step(sim, "build", FURNACE)
    assert bool((sim.pend_due >= 1).all())
    out.write_text(out.read_text().replace('"label": "measured"', '"label": "prior"'))
    assert mod.main(["--check", str(out)]) == 2  # a refusal (the hash), with its reason on stderr, not a traceback


# ============================================================================= what checkpoints and headers record
def test_the_tables_hash_and_the_ranges_are_recorded_and_a_mismatch_warns(lspec, fspec):
    a, b = lsim(lspec, hand_table(ticks=(1.0, 2.0))), lsim(lspec, hand_table(ticks=(1.0, 3.0)), job_time_scale=(1.0, 2.0))
    ma, mb = a.job_meta(), b.job_meta()
    assert ma["duration_table"] == {"hash": a.duration_table.hash, "label": "measured", "format": D.FORMAT, "min_jobs": 1, "n_buckets": 1, "binding_rules": D.BIND_RULES}
    assert ma["ranges"]["job_time_scale"] == [1.0, 1.0] and mb["ranges"]["job_time_scale"] == [1.0, 2.0]
    assert D.mismatch_warnings(ma, ma) == [] and D.mismatch_warnings(None, None) == []
    msgs = D.mismatch_warnings(ma, mb)
    assert len(msgs) == 2 and "duration table" in msgs[0] and "duration ranges" in msgs[1]
    with pytest.warns(UserWarning, match="checkpoint: duration table"):
        D.warn_on_mismatch(ma, mb)
    flat = FactorySim(fspec, 1, "cpu", SimConfig.deterministic()).job_meta()
    assert "no table (flat build time)" in D.mismatch_warnings(flat, ma)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        D.warn_on_mismatch(ma, ma)
    assert a.spec.fingerprint == lspec.fingerprint != fspec.fingerprint == "cf2b31eaa26b"  # the table is not part of the spec fingerprint; the setting is

# ============================================================================= robustness and cost
def test_fuzz_with_the_prior_table_housekeeping_and_a_builder_busy_mask(lspec):
    """Random valid actions, the builder-busy clause of slice N emulated on the mask (BUILD off while busy): every action is accepted,
    the pending slot stays consistent, stocks stay whole and non-negative, jobs and housekeeping do happen."""
    from test_sim import rich_state
    lcodec = MacroCodec(lspec)
    sim = FactorySim(lspec, 48, "cpu", SimConfig(), seed=11, duration_table=DurationTable.load())
    rich_state(sim, lspec, seed=2)
    env = MacroVecEnv(sim, lcodec, EnvConfig(max_steps=10**9, max_game_seconds=1e12))
    env._raw = sim.raw()
    env._state = lcodec.init_state(env._raw)
    obs, mask = env._observe()
    bs = lspec.build_slice
    g = torch.Generator().manual_seed(7)
    for i in range(300):
        mask = mask.clone()
        mask[:, bs] &= (env.raw.builder_busy == 0).unsqueeze(1)  # stands in for slice N's mask clause
        a = torch.multinomial(mask.float(), 1, generator=g)[:, 0]
        obs, mask, reward, done, info = env.step(a)
        assert bool(sim.last_valid.all()), [lspec.describe_action(int(x)) for x in a[~sim.last_valid]]
        assert bool(torch.isfinite(obs).all()) and float(sim.S.min()) >= 0.0 and float(sim.machines.min()) >= 0.0
        assert bool((sim.pend_due[sim.pend_active] > sim.tick[sim.pend_active]).all())  # a pending job is not yet due
        assert bool((sim.pend_cls <= 3).all()) and float(env.raw.builder_busy.min()) >= 0.0
        assert bool((env.raw.stock == torch.where(sim.is_fluid, env.raw.stock, env.raw.stock.floor())).all())
    rec = env.raw.skill_record
    assert float(rec[:, :, 4].sum()) > 10 and float(rec[:, :, 0].min()) >= 0 and float(rec[:, :, 0].max()) <= 1.0  # builds were drawn
    assert int(sim.hk_ticks.sum()) > 0 and int(sim.invalid_count.sum()) == 0 and float(sim.builder_busy_share().max()) <= 1.0


def test_no_job_code_loops_over_environments_or_syncs_with_the_host():
    """The job functions, and every ``if self._jobs`` branch and ``... if self._jobs else ...`` expression added to step, _apply_actions,
    _finish, raw and reset, contain no Python loop over the batch and no host synchronisation (``.item()``, ``nonzero``, ``tolist``,
    ``float(`` / ``int(`` of a tensor).  The one exception is ``_housekeeping_draw``: ``torch.poisson`` needs the CPU generator, so it
    copies the [B] rates to the host and the counts back, as every step's ``torch.rand`` draw already does."""
    import ast
    import re
    import textwrap
    bad = r"\brange\(|\.tolist\(\)|\.item\(\)|nonzero|\.any\(\)|float\(|\bint\("

    def clean(src, name, cpu_ok=False):
        pat = bad if cpu_ok else bad + r"|\.cpu\(\)"
        assert not re.search(pat, src), (name, re.search(pat, src).group())
        for node in ast.walk(ast.parse(textwrap.dedent(src))):
            if isinstance(node, ast.For):  # only over a literal tuple (the names of five tensors), never over the batch
                assert isinstance(node.iter, ast.Tuple), (name, ast.dump(node.iter)[:80])
            assert not isinstance(node, (ast.While, ast.comprehension)), name

    for fn in (FactorySim._start_jobs, FactorySim._complete_jobs, FactorySim._housekeeping_draw, FactorySim._housekeeping_take,
               FactorySim._job_resolve, FactorySim._plan_completion, FactorySim._job_edge, FactorySim._pending_job, FactorySim._connect_view,
               D.BoundDurations.bucket, D.BoundDurations.ticks, quantile_at):
        clean(inspect.getsource(fn), fn.__name__, cpu_ok=fn is FactorySim._housekeeping_draw)
    seen = 0
    for fn in (FactorySim.step, FactorySim._apply_actions, FactorySim._prepare, FactorySim._substep, FactorySim._finish, FactorySim.raw, FactorySim.reset):
        src = textwrap.dedent(inspect.getsource(fn))
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, (ast.If, ast.IfExp)) and ast.unparse(node.test) == "self._jobs":
                parts = node.body if isinstance(node, ast.If) else [node.body]
                for p in parts:
                    clean(ast.unparse(p), fn.__name__ + ": the self._jobs branch")
                    seen += 1
    assert seen >= 10  # step, _apply_actions (two), _prepare, _substep, _finish (two), raw (three), reset: the branches were really found


def best_step_time(sim, a, reps=4, steps=12):
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(steps):
            sim.step(a)
        out.append((time.perf_counter() - t0) / steps)
    return min(out)


def test_a_step_with_the_table_costs_a_small_factor_of_a_step_without(fspec, lspec):
    """Smoke bound on cpu at 512 envs (the 4096-env figures of docs/SIM.md section 14.8 come from scripts/sim_bench.py)."""
    from test_sim import rich_state
    n = 512
    plain = FactorySim(fspec, n, "cpu", SimConfig(), seed=3)
    tab = FactorySim(lspec, n, "cpu", SimConfig(), seed=3, duration_table=DurationTable.load())
    for s in (plain, tab):
        rich_state(s, lspec, seed=2)
    a = torch.full((n,), lspec.A_WAIT_LONG, dtype=torch.long)
    for s in (plain, tab):
        s.step(a)  # warm up
    ratio = best_step_time(tab, a) / best_step_time(plain, a)
    assert ratio < 4.0, ratio


# ============================================================================= the codec's mask and the simulator (slice N's clauses)
def test_the_codec_masks_build_and_remove_while_the_builder_is_busy(rspec):
    codec = MacroCodec(rspec)
    sim = lsim(rspec, hand_table(ticks=(3000.0, 3000.0)))
    sim.set_state(machines={FURNACE: 2}, stock={"stone-furnace": 3})
    free = codec.action_mask(sim.raw())[0]
    build, remove = rspec.encode_action("build", FURNACE), rspec.encode_action("remove", FURNACE)
    assert bool(free[build]) and bool(free[remove])
    step(sim, "build", FURNACE)
    busy = codec.action_mask(sim.raw())[0]
    assert float(sim.raw().builder_busy[0]) > 0 and not bool(busy[rspec.build_slice].any()) and not bool(busy[rspec.remove_slice].any())
    assert bool(busy[rspec.A_WAIT]) and float(sim.raw().t[0]) == rspec.action_durations[build] / TICKS_PER_SECOND  # (the issue time of N)


def test_the_simulator_plays_the_real_remove_action_of_the_spec(rspec):
    sim = lsim(rspec, hand_table(ticks=(500.0, 500.0)))
    assert rspec.remove_slice == slice(rspec.A_LAUNCH + 1, rspec.A_LAUNCH + 1 + rspec.n_kinds)
    k = rspec.kind_index[FURNACE]
    sim.set_state(machines={FURNACE: 2})
    step(sim, "remove", FURNACE)
    step(sim, "wait", n=3)
    assert float(sim.machines[0, k]) == 1.0
    assert rspec.decode_action(rspec.encode_action("remove", FURNACE)) == ("remove", FURNACE)
# ============================================================================= throughput (python tests/test_sim_durations.py --envs 4096 --device cuda)
def bench(n: int, device: str, steps: int = 60, warmup: int = 15) -> dict:
    """Env-steps per second of ``FactorySim.step`` + ``raw`` alone (the mask and the sampling are not timed), uniformly random valid
    actions from a rich state, as scripts/sim_bench.py's number (a): the default spec, the logistics variant with the flat BUILD time
    (no table), and the variant with the shipped prior table (BUILD off while the builder is busy, as slice N's mask will have it)."""
    base = MacroSpec()
    out = {}
    for name, sp, tab in (("default", base, None), ("variant, flat", MacroSpec(base.gd, logistics="inserters"), None),
                          ("variant, table", MacroSpec(base.gd, logistics="inserters", builder_jobs=True), DurationTable.load()),
                          ("belts, remove, bill, table", MacroSpec(base.gd, logistics="belts", remove=True, bill=True, builder_jobs=True), DurationTable.load())):
        codec = MacroCodec(sp, device)
        sim = FactorySim(sp, n, device, SimConfig(), seed=0, codec=codec, duration_table=tab)
        _rich_fast(sim, sp)
        gen = torch.Generator(device=device).manual_seed(0)
        total = 0.0
        for i in range(warmup + steps):
            raw = sim.raw()
            mask = codec.action_mask(raw)
            if tab is not None:
                mask[:, sp.build_slice] &= (raw.builder_busy == 0).unsqueeze(1)
            a = torch.multinomial(mask.float(), 1, generator=gen)[:, 0]
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            sim.step(a)
            sim.raw()
            if device == "cuda":
                torch.cuda.synchronize()
            if i >= warmup:
                total += time.perf_counter() - t0
        out[name] = {"env_steps_per_s": round(n * steps / total), "ms_per_step": round(1e3 * total / steps, 2)}
    return out


def _rich_fast(sim, sp):  # the vectorised rich state of scripts/sim_bench.py (rich_state of test_sim loops over envs)
    B, dev = sim.num_envs, sim.device
    g = torch.Generator().manual_seed(1)
    sim.tech_done[:] = (torch.rand(B, sp.n_techs, generator=g) < 0.9).to(dev)
    m = torch.floor(torch.rand(B, sp.n_kinds, generator=g) * 3.0)
    m[:, torch.as_tensor(sp.silo_kinds)] = 0.0
    sim.machines[:] = m.to(dev)
    sim.refill_reach()
    sim.stock[:] = torch.floor(torch.rand(B, sp.n_items, generator=g) * 80.0).to(dev)
    sim.stock[:, sp.item_index["coal"]] = 300.0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--record-jobs", action="store_true", help="record the reference games of the job settings again, then stop")
    ap.add_argument("--record-new", action="store_true", help="record the reference games of issue 14 (late start, defended game), then stop")
    ap.add_argument("--record-weighted", action="store_true", help="add the position-weighted sums and the stock per env (issue 25) to every case, then stop")
    ap.add_argument("--record-all", metavar="WHY", help="record every reference game again, the origin games too: only for an agreed change of the default game, named here")
    ap.add_argument("--record-waves", action="store_true", help="record the reference game of natural attack groups (issue 25, D6), then stop")
    args = ap.parse_args()
    if args.record_waves:
        record_waves_case()
        raise SystemExit(0)
    if args.record_all:
        record_all(why=args.record_all)
        raise SystemExit(0)
    if args.record_new:
        record_new_cases()
        raise SystemExit(0)
    if args.record_weighted:
        record_weighted()
        raise SystemExit(0)
    if args.record_jobs:
        record_reference()
        raise SystemExit(0)
    print(json.dumps({"envs": args.envs, "device": args.device, **bench(args.envs, args.device, args.steps)}, indent=1))