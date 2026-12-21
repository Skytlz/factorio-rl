"""Slice O: the scripted strategist plays the job settings (docs/SCRIPTED_EXECUTOR.md section 8, "O").

Pure tests (CPU): the strategist crafts the bill of a cell before its BUILD, issues no job while the builder is busy, never issues a pending job
again, reads the stock caps from the codec, and under none of the settings decides exactly what it decided on origin e6eb835 (stored sequences,
tests/seq_baseline.py).  The simulator is the surrogate (virtual logistics) with the stub duration table of ``DurationTable.load()``.
"""
import gzip
import json
import sys

import numpy as np
import pytest
import torch

import seq_baseline  # tests/ is on the path (rootdir conftest); the generator of the stored sequences
from factorio_rl.baselines import ScriptedConfig, ScriptedStrategist
from factorio_rl.baselines.scripted import _Cand, _Memory
from factorio_rl.sim import FactorySim, SimConfig
from factorio_rl.sim.durations import DurationTable
from factorio_rl.spec import PENDING_HOUSEKEEPING, PENDING_NONE, RESOURCES, MacroCodec, MacroSpec

FURNACE = "stone-furnace:iron-plate"


@pytest.fixture(scope="module")
def jspec():
    return MacroSpec(logistics="inserters", remove=True, bill=True, builder_jobs=True)


@pytest.fixture(scope="module")
def table():
    return DurationTable.load()


def state(spec, agent, table=None, **kw):
    sim = FactorySim(spec, 1, "cpu", SimConfig.deterministic(), seed=0, duration_table=table)
    sim.set_state(**kw)
    raw = sim.raw()
    return sim, raw


def view(agent, raw):
    v = agent._views(raw)[0]
    return v, agent._tech_state(v.tech_done)


def decide_build(spec, agent, sim, raw, kind):
    v, ts = view(agent, raw)
    mask = sim.codec.action_mask(raw)[0].numpy()
    mem = agent._memory(0, v)
    cand = _Cand(spec.kind_index[kind], 0.0, 0, 1)
    a, why, short = agent._build(v, ts, mask, [cand], {}, True, mem)
    return (spec.decode_action(a) if a is not None else None), why


ALL_TECHS = None


def rich(spec, **stock):
    s = {"iron-plate": 400.0, "copper-plate": 200.0, "stone": 100.0, "wood": 50.0, "coal": 100.0, "stone-furnace": 3.0, "small-electric-pole": 10.0}
    s.update(stock)
    return dict(techs=list(spec.techs), stock=s, machines={"offshore-pump": 1, "boiler": 1, "steam-engine": 2})


# ----------------------------------------------------------------------------- the bill before the BUILD
def test_the_bill_of_the_cell_is_crafted_before_its_build(jspec, table):
    agent = ScriptedStrategist(jspec)
    sim, raw = state(jspec, agent, table, **rich(jspec))
    # the machine is in stock, its inserters and chests are not: the strategist crafts them (the planner would craft them inside the job: seconds on the builder)
    got, why = decide_build(jspec, agent, sim, raw, FURNACE)
    bill = {jspec.items[i]: n for i, n in agent._bill_list(jspec.kind_index[FURNACE])}
    assert bill == {"inserter": 2.0, "wooden-chest": 2.0}  # the spec's bill (codec), read not repeated
    assert got is not None and got[0] == "craft" and got[1] in bill, (got, why)
    # with the whole bill in stock the BUILD follows
    sim, raw = state(jspec, agent, table, **rich(jspec, inserter=3.0, **{"wooden-chest": 2.0}))
    got, why = decide_build(jspec, agent, sim, raw, FURNACE)
    assert got == ("build", FURNACE)


def test_the_build_waits_for_the_crafts_in_flight_instead_of_crafting_again(jspec, table):
    agent = ScriptedStrategist(jspec)
    sim, raw = state(jspec, agent, table, **rich(jspec, inserter=1.0, **{"wooden-chest": 2.0}))
    v, ts = view(agent, raw)
    mask = sim.codec.action_mask(raw)[0].numpy()
    cand = _Cand(jspec.kind_index[FURNACE], 0.0, 0, 1)
    ins = jspec.item_index["inserter"]
    a, _, _ = agent._build(v, ts, mask, [cand], {ins: 2.0}, True, agent._memory(0, v))  # two inserters are in the queue already
    assert a is None  # nothing to issue: wait (the BUILD would be a job that crafts them on the builder)


# ----------------------------------------------------------------------------- the builder
def test_no_job_is_issued_while_the_builder_is_busy(jspec, table):
    agent = ScriptedStrategist(jspec)
    full = rich(jspec, inserter=3.0, **{"wooden-chest": 2.0})
    sim, raw = state(jspec, agent, table, **full)
    assert decide_build(jspec, agent, sim, raw, FURNACE)[0] == ("build", FURNACE)
    for pending in (jspec.build_slice.start + 3, PENDING_HOUSEKEEPING):  # a job of the strategist, then the executor's own work
        raw.builder_busy[:] = 40.0
        raw.pending_job[:] = pending
        got, why = decide_build(jspec, agent, sim, raw, FURNACE)
        assert got is None or got[0] not in ("build", "remove", "connect", "mine"), (got, why)
    # the whole decision: with the builder busy the strategist never answers with a builder action (the mask would refuse it anyway)
    mask = sim.codec.action_mask(raw)
    a = int(agent.act(raw, mask)[0])
    assert jspec.decode_action(a)[0] not in ("build", "remove", "connect", "mine")
    assert not mask[0, jspec.build_slice].any() and mask[0, jspec.A_WAIT]


def test_a_pending_job_is_not_issued_again_even_when_the_mask_would_allow_it(jspec, table):
    """pending_job is read by the strategist itself (a backend whose mask does not know the builder, the real game today)."""
    agent = ScriptedStrategist(jspec)
    sim, raw = state(jspec, agent, table, **rich(jspec, inserter=3.0, **{"wooden-chest": 2.0}))
    raw.pending_job[:] = jspec.build_slice.start + jspec.kind_index[FURNACE]
    raw.builder_busy[:] = 0.0  # (no seconds reported, the job is named)
    v, ts = view(agent, raw)
    assert agent._busy(v) > 0
    mask = np.ones(jspec.n_actions, bool)  # a mask that offers everything
    a, why, _ = agent._build(v, ts, mask, [_Cand(jspec.kind_index[FURNACE], 0.0, 0, 1)], {}, True, agent._memory(0, v))
    assert a is None or jspec.decode_action(a)[0] not in ("build", "remove", "connect")
    assert agent._remove(v, ts, mask, agent._memory(0, v)) is None


def test_a_kind_that_keeps_failing_is_tried_once_per_cooldown(jspec, table):
    agent = ScriptedStrategist(jspec)
    sim, raw = state(jspec, agent, table, **rich(jspec, inserter=3.0, **{"wooden-chest": 2.0}))
    k = jspec.kind_index[FURNACE]
    raw.skill_record[0, k] = torch.tensor([0.1, 20.0, 9.0, 3000.0, 6.0])  # success 10 % over 6 jobs
    got = [decide_build(jspec, agent, sim, raw, FURNACE)[0] for _ in range(1)]
    assert got[0] == ("build", FURNACE)  # the first try is allowed ...
    again, _ = decide_build(jspec, agent, sim, raw, FURNACE)
    assert again is None or again[0] != "build"  # ... and the same memory refuses the next until the cooldown has passed
    raw.t[:] = raw.t + agent.cfg.fail_cooldown + 1
    assert decide_build(jspec, agent, sim, raw, FURNACE)[0] == ("build", FURNACE)
    raw.skill_record[0, k] = torch.tensor([0.9, 20.0, 9.0, 3000.0, 6.0])  # a healthy record is never held back
    mem = agent._memory(0, view(agent, raw)[0])
    mem.next_try.clear()
    assert decide_build(jspec, agent, sim, raw, FURNACE)[0] == ("build", FURNACE) and decide_build(jspec, agent, sim, raw, FURNACE)[0] == ("build", FURNACE)


def test_remove_is_for_a_taken_up_resource_with_a_weak_drill_and_only_removable_kinds(jspec, table):
    agent = ScriptedStrategist(jspec)
    sp = jspec
    r_iron = 0
    drills = [k for k in agent.tb.miners[r_iron]]
    burner = min(drills, key=lambda k: agent.tb.rate[k])
    name = sp.kinds[burner].name
    kw = rich(sp)
    kw["machines"] = {name: 3, "offshore-pump": 1, "boiler": 1, "steam-engine": 2}
    sim, raw = state(sp, agent, table, slots={"iron-ore": 3}, **kw)
    sim.S[0, sim.G0 + r_iron] = 5000.0  # ore is left in the ground, the three slots are taken
    raw = sim.raw()
    v, ts = view(agent, raw)
    mem = agent._memory(0, v)
    mem.ore0[r_iron], mem.slots0[r_iron] = 90000.0, 3.0  # the drills were given nearly nothing to reach
    mask = sim.codec.action_mask(raw)[0].numpy()
    a = agent._remove(v, ts, mask, mem)
    assert a is not None and sp.decode_action(a) == ("remove", name) and sp.kind_removable[burner]
    assert not agent._remove(v, ts, np.zeros_like(mask), mem)  # nothing offered: nothing removed
    # a spec without the setting never removes
    plain = ScriptedStrategist(MacroSpec(logistics="inserters", builder_jobs=True))
    v2, ts2 = view(plain, raw)
    assert plain._remove(v2, ts2, mask, plain._memory(0, v2)) is None


# ----------------------------------------------------------------------------- the caps are the codec's
def test_the_stock_caps_are_the_codecs_and_caps_off_is_honoured():
    plain, off = MacroSpec(), MacroSpec(caps_off=True)
    for sp in (plain, off):
        agent = ScriptedStrategist(sp)
        sim = FactorySim(sp, 1, "cpu", SimConfig.deterministic(), seed=0)
        sim.set_state(machines={"stone-furnace:iron-plate": 4, "lab": 2}, stock={"iron-ore": 600.0})
        raw = sim.raw()
        v = agent._views(raw)[0]
        want = MacroCodec(sp).caps(raw.machines)[0].numpy()
        assert np.allclose(agent._cap(v), want, rtol=1e-6) and agent._cap(v) is v.caps  # cached per view
        assert not hasattr(agent.tb, "cap_seconds")  # no second copy of CAP_SECONDS
    assert float(ScriptedStrategist(off)._cap(ScriptedStrategist(off)._views(raw)[0]).min()) > 1e19
    # ... and the ore estimate reads it: 600 ore stand in the stock, far above half the default cap of the raw item, so the ore is not "wanted" and the
    # standing drills are taken at their estimate; without caps the stock never reaches a cap, the ore is wanted, the idle drills (nothing has run) count as empty
    rates = {}
    for sp in (plain, off):
        agent = ScriptedStrategist(sp)
        sim = FactorySim(sp, 1, "cpu", SimConfig.deterministic(), seed=0)
        drill = sp.kinds[agent.tb.miners[0][0]].name
        sim.set_state(machines={drill: 2}, stock={"iron-ore": 600.0})
        v = agent._views(sim.raw())[0]
        rates[sp.caps_off] = agent._ore_state(v, agent._memory(0, v), 0)[1]
    assert rates[False] > 0 and rates[True] == 0.0


# ----------------------------------------------------------------------------- the default is untouched
# The stored sequences were checked on the machine of the owner (Windows, torch 2.11).  Three of the four hold on Linux with torch 2.15 too.
# The fourth, the defence variant, is not pinned (slice D3, issue 14): its enemy model destroys machines by ``floor(wound + 1e-4)`` of a
# float32 sum, and a float that differs by ~1e-7 between two machines flips a destroyed machine; the strategist rebuilds and the two games
# are different games (7381 decisions against 7458 on one Linux machine, from decision 4337).  It was pinned only where ``sys.platform`` and
# the torch version were those of the recording, a gate that is not honest: what decides is not the platform (the same stored sequences
# were reproduced exactly, 7458 and 8208 decisions, on a Linux machine, and on the Windows PC of the recording with 1, 4, 8 and 16 threads;
# on that PC the thread count changes nothing, ``ATEN_CPU_CAPABILITY=default`` (the generic kernels instead of AVX512) gives 7292 and 8208
# decisions, the first difference at decision 5354 of env 0, and ``=avx2`` the recorded game again: the vector kernels in use are the
# variable, which no test can pin).
# So the defence variant is guarded where nothing is recorded, in one run:
# ``test_job_play_off_leaves_the_default_decisions_alone_in_the_same_run`` plays it with and without the job settings spelled out.
@pytest.mark.parametrize("name", ["default", "research_switch", "inserters"])
def test_the_default_decisions_are_those_of_origin(name):
    """Stored action sequences from origin e6eb835 (the strategist before slice O), simulator, randomised maps with the origin's default ranges
    (``seq_baseline.ORIGIN_MAPS``), two seeded envs."""
    stored = json.loads(gzip.open(seq_baseline.DATA, "rt").read())[name]
    now = seq_baseline.record(name)
    assert [len(x) for x in now] == [len(x) for x in stored]
    for e, (a, b) in enumerate(zip(now, stored)):
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        assert first is None, (name, e, first)


@pytest.mark.parametrize("name", ["default", "defence", "research_switch", "inserters"])
def test_job_play_off_leaves_the_default_decisions_alone_in_the_same_run(name):
    """The platform-independent guard of the test above: in ONE process the default strategist and the strategist with the job settings
    spelled out as off decide exactly the same games, action for action (same simulator, same seeds, so no float can differ).  Where the
    setting has nothing to act on (the variants without ``logistics``: ``job_materials`` is the real game's) even ``True`` changes nothing."""
    base = seq_baseline.record(name, cap=1500)  # (the first 1500 decisions of each env: the setting acts on the first build, not on the last)
    assert len(base[0]) == 1500 and seq_baseline.record(name, ScriptedConfig(job_materials=False), cap=1500) == base
    if not seq_baseline.CASES[name][0].get("logistics"):
        assert seq_baseline.record(name, ScriptedConfig(job_materials=True), cap=1500) == base


def test_the_job_materials_are_off_by_default_and_change_the_plain_inserters_game_when_on():
    stored = json.loads(gzip.open(seq_baseline.DATA, "rt").read())["inserters"]
    kw, seed, cap = seq_baseline.CASES["inserters"]

    def run(cfg):
        spec = MacroSpec(**kw)
        from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv

        sim = FactorySim(spec, seq_baseline.B, "cpu", SimConfig(**seq_baseline.ORIGIN_MAPS), seed=seed)  # the stored games' maps
        env = MacroVecEnv(sim, MacroCodec(spec), EnvConfig(max_steps=600))
        agent = ScriptedStrategist(spec, cfg)
        _, mask = env.reset()
        seqs = [[] for _ in range(seq_baseline.B)]
        for _ in range(600):
            a = agent.act(env.raw, mask)
            for e in range(seq_baseline.B):
                seqs[e].append(int(a[e]))
            _, mask, _, _, _ = env.step(a)
        return seqs

    assert ScriptedConfig().job_materials is False  # opt-in (scripts/play.py --job-materials): the plain game is origin's
    off, on = run(ScriptedConfig()), run(ScriptedConfig(job_materials=True))
    assert off == [x[:600] for x in stored]  # the first 600 decisions of the stored games
    assert on != off  # the real game's job materials change what the simulator's plain inserters game does


# ----------------------------------------------------------------------------- the real game (step R1): MacroSpec(logistics=...) without the job settings
@pytest.fixture(scope="module")
def rspec_real():
    return MacroSpec(logistics="inserters")


def decide_many(spec, agent, sim, raw, kinds):
    v, ts = view(agent, raw)
    mask = sim.codec.action_mask(raw)[0].numpy()
    cands = [_Cand(spec.kind_index[k], 0.0, 0, 1) for k in kinds]
    a, why, short = agent._build(v, ts, mask, cands, {}, True, agent._memory(0, v))
    return (spec.decode_action(a) if a is not None else None), why


def test_real_game_the_furnace_bill_is_crafted_and_the_job_waits_for_the_builder(rspec_real):
    sp = rspec_real
    assert not ScriptedStrategist(sp).real_jobs  # off unless asked for
    agent = ScriptedStrategist(sp, ScriptedConfig(job_materials=True))
    assert agent.real_jobs and not agent.jobs and agent.tb.job_kind[sp.kind_index[FURNACE]] and not agent.tb.job_kind[sp.kind_index["electric-mining-drill:iron-ore"]]
    names = {sp.kinds[k].name for k in range(sp.n_kinds) if agent.tb.job_kind[k]}  # the entry-tier furnace only: a steel furnace is a flat build
    assert names == {f"stone-furnace:{r}" for r in ("iron-plate", "copper-plate", "steel-plate", "stone-brick")}
    sim, raw = state(sp, agent, None, **rich(sp))
    got, _ = decide_many(sp, agent, sim, raw, [FURNACE])
    assert got is not None and got[0] == "craft" and got[1] in ("inserter", "wooden-chest"), got  # the real job takes them from the stock
    sim, raw = state(sp, agent, None, **rich(sp, inserter=3.0, **{"wooden-chest": 2.0}))
    assert decide_many(sp, agent, sim, raw, [FURNACE])[0] == ("build", FURNACE)
    raw.builder_busy[:] = 25.0  # the real backend fills builder_busy under the variant
    got, _ = decide_many(sp, agent, sim, raw, [FURNACE])
    assert got is None  # a furnace BUILD would be refused (builder_busy): not issued
    drill = "electric-mining-drill:iron-ore"
    sim, raw = state(sp, agent, None, **rich(sp, inserter=3.0, **{"wooden-chest": 3.0, "electric-mining-drill": 1.0}))  # (the deferred furnace keeps its bill)
    raw.builder_busy[:] = 25.0
    assert decide_many(sp, agent, sim, raw, [FURNACE, drill])[0] == ("build", drill)  # a flat build of another kind goes on beside the job


def test_real_game_what_hand_crafting_cannot_make_yet_is_not_waited_for_and_patience_ends(rspec_real):
    sp = rspec_real
    agent = ScriptedStrategist(sp, ScriptedConfig(job_materials=True))
    kw = rich(sp)
    kw["techs"] = []  # no electronics: no inserter, no wooden chest recipe worth waiting for ... the first furnaces are flat builds
    sim, raw = state(sp, agent, None, **kw)
    assert decide_many(sp, agent, sim, raw, [FURNACE])[0] == ("build", FURNACE)
    # inserters are craftable but the iron for them is not there: wait, craft what can be crafted, then (after the patience) build flat
    kw = rich(sp, **{"iron-plate": 0.0})
    sim, raw = state(sp, agent, None, **kw)
    agent = ScriptedStrategist(sp, ScriptedConfig(job_materials=True))
    first, _ = decide_many(sp, agent, sim, raw, [FURNACE])
    assert first is None or first[0] != "build"
    raw.t[:] = raw.t + agent.cfg.bill_patience + 1
    got, _ = decide_many(sp, agent, sim, raw, [FURNACE])
    assert got == ("build", FURNACE)


def test_real_game_decisions_without_builder_fields_are_unchanged(rspec_real):
    """Not reported (zeros, PENDING_NONE): nothing is busy and the strategist never waits for a builder that does not exist."""
    agent = ScriptedStrategist(rspec_real)
    sim, raw = state(rspec_real, agent, None, **rich(rspec_real))
    v, _ = view(agent, raw)
    assert agent._busy(v) == 0.0
    plain = ScriptedStrategist(MacroSpec())
    sim, raw = state(MacroSpec(), plain)
    assert plain._busy(view(plain, raw)[0]) == 0.0 and not plain.job_aware


# ----------------------------------------------------------------------------- under bill: the start deadlock does not freeze the strategist
def test_the_start_deadlock_is_gone_the_first_furnace_needs_the_chests_only(jspec, table):
    """Under bill v2 a furnace asks for the inserters only once something can make them (no electronics: none).  From the start stock
    (the furnace, a drill, 8 plates, wood) the strategist crafts the two chests and builds; the inserters it cannot make are not waited for."""
    agent = ScriptedStrategist(jspec)
    kw = rich(jspec)
    kw["techs"] = []
    kw["stock"] = {"stone-furnace": 1.0, "wood": 10.0, "iron-plate": 8.0, "burner-mining-drill": 1.0, "wooden-chest": 1.0}
    sim, raw = state(jspec, agent, table, **kw)
    first, _ = decide_many(jspec, agent, sim, raw, [FURNACE])
    assert first == ("craft", "wooden-chest")  # the one chest it lacks
    kw["stock"]["wooden-chest"] = 2.0
    sim, raw = state(jspec, agent, table, **kw)
    assert decide_many(jspec, agent, sim, raw, [FURNACE])[0] == ("build", FURNACE)  # no inserter in the bill: it waits for nothing


def test_an_unobtainable_bill_part_is_still_claimed_from_the_stock(jspec, table):
    """A stock that holds an inserter before electronics (a seeded game) has it taken by the job: the strategist reserves it, as the plan consumes it."""
    agent = ScriptedStrategist(jspec)
    kw = rich(jspec)
    kw["techs"] = []
    kw["stock"] = {"stone-furnace": 2.0, "wood": 10.0, "iron-plate": 8.0, "wooden-chest": 4.0, "inserter": 1.0}
    sim, raw = state(jspec, agent, table, **kw)
    cands = [_Cand(jspec.kind_index[FURNACE], 0.0, 0, 1), _Cand(jspec.kind_index[FURNACE], 0.0, 0, 1)]
    v, ts = view(agent, raw)
    mask = sim.codec.action_mask(raw)[0].numpy()
    a, _, _ = agent._build(v, ts, mask, cands, {}, True, agent._memory(0, v))
    assert jspec.decode_action(a) == ("build", FURNACE)


# ----------------------------------------------------------------------------- issue 61: the chests' wood is mined at once
def test_real_game_a_wood_shortfall_for_the_chests_is_mined_at_once(rspec_real):
    """Issue 61 (b): inserters in stock, no chest and no wood: the claim mines the wood itself (as bill v3 does), where master blocked on the
    shortfall and left the mining to the first blocked candidate of the decision.  Job play only: the plain game decides as before."""
    sp = rspec_real
    kw = rich(sp, inserter=3.0, wood=0.0, **{"wooden-chest": 0.0})
    agent = ScriptedStrategist(sp, ScriptedConfig(job_materials=True))
    sim, raw = state(sp, agent, None, **kw)
    got, _ = decide_many(sp, agent, sim, raw, [FURNACE])
    assert got is not None and got[0] == "mine" and "wood" in str(got), got
    plain = ScriptedStrategist(sp)
    assert decide_many(sp, plain, sim, raw, [FURNACE])[0] != got  # (the default game never looks at the bill)


def test_real_game_a_wood_shortfall_for_a_pole_is_mined_at_once(rspec_real):
    """The deadlock of PR #70's checks (real game, inserters, job materials, real builder, hand window and fair shares, seeds 700 and 800: 13 h of
    waits): the first candidate, a pumpjack, is short of steel; the steel furnace that would make it needs a pole; the pole needs wood and there is
    none.  ``_hand_mine`` sees the first shortfall of the decision only (steel, whose ore the stock covers), so the wood was never mined.  Job play now
    mines a pole's wood at once, as fix (b) does for the chests' wood; the plain game keeps master's path (the cycle, rebuilt here)."""
    sp = rspec_real
    steel, pumpjack = sp.kind_index["stone-furnace:steel-plate"], sp.kind_index["pumpjack:crude-oil"]
    kw = rich(sp, inserter=3.0, wood=0.0, **{"wooden-chest": 2.0, "small-electric-pole": 0.0, "steel-plate": 0.0, "iron-ore": 100.0})
    for agent, want in ((ScriptedStrategist(sp, ScriptedConfig(job_materials=True)), ("mine", "wood")), (ScriptedStrategist(sp), None)):
        sim, raw = state(sp, agent, None, **kw)
        raw.pole_need[:, steel] = 1.0  # the steel furnace's inserters need power: one pole (the real backend reports it per kind)
        raw.site_ok[:, pumpjack] = True  # a well is known
        v, ts = view(agent, raw)
        mask = sim.codec.action_mask(raw)[0].numpy()
        assert mask[agent.tb.mine_action[sp.item_index["wood"]]]  # wood can be mined
        mem = agent._memory(0, v)
        a, why, short = agent._build(v, ts, mask, [_Cand(pumpjack, 0.0, 0, 1), _Cand(steel, 0.0, 0, 1)], {}, True, mem)
        assert {sp.items[i]: float(short[i]) for i in np.nonzero(short > 0)[0]} == {"steel-plate": 5.0}  # the pumpjack's, the first of the decision
        assert (sp.decode_action(a) if a is not None else None) == want, why
        if want is None:  # master's cycle: nothing to build and nothing to mine for the steel, so the decision waits
            assert agent._hand_mine(v, ts, mask, short, mem) is None


def test_real_game_a_chest_that_hand_crafting_cannot_make_is_not_waited_for(rspec_real):
    """Issue 61 (b), the flat line: with the inserters in stock and no hand recipe for the container (a tech state in which the chest cannot be hand-made),
    the claim builds flat at once as the generic path did; without the line it waited for the patience for a chest nothing could make."""
    sp = rspec_real
    agent = ScriptedStrategist(sp, ScriptedConfig(job_materials=True))
    sim, raw = state(sp, agent, None, **rich(sp, inserter=3.0, **{"wooden-chest": 0.0}))
    chest_h = int(sp.item_hand[sp.item_index["wooden-chest"]])
    assert chest_h >= 0
    tech_state = agent._tech_state

    def no_chest(done):
        ts = tech_state(done)
        ts.hand_ok = ts.hand_ok.copy()
        ts.hand_ok[chest_h] = False
        return ts

    agent._tech_state = no_chest
    assert decide_many(sp, agent, sim, raw, [FURNACE])[0] == ("build", FURNACE)
