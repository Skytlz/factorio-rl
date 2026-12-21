"""The scripted strategist: mask-valid decisions derived from the spec tables that launch the rocket
in the simulator (factorio_rl/baselines/scripted.py).  CPU; the full episodes take about a minute."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from factorio_rl.baselines import ScriptedConfig, ScriptedStrategist
from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv
from factorio_rl.sim import FactorySim, SimConfig
from factorio_rl.spec import CRAFT_QUEUE_MAX, RESOURCES, MacroCodec, MacroSpec
from factorio_rl.trace import Trace


@pytest.fixture(scope="module")
def spec():
    return MacroSpec()


@pytest.fixture(scope="module")
def codec(spec):
    return MacroCodec(spec)


@pytest.fixture(scope="module")
def agent(spec):
    return ScriptedStrategist(spec)


def play(spec, codec, sim, agent=None, extra_steps=0, max_decisions=None, env_cfg=None):
    """One episode per env through MacroVecEnv with the default limits (12 game hours, 5000 decisions).
    Every action is checked against the mask and against the simulator's own preconditions."""
    agent = agent or ScriptedStrategist(spec)
    env = MacroVecEnv(sim, codec, env_cfg or EnvConfig())
    obs, mask = env.reset()
    env.start = env.raw  # the maps of the first episodes
    B = sim.num_envs
    episodes = [None] * B
    trace = [[] for _ in range(B)]  # per decision: t, action, technologies, power satisfaction, power demand
    steps = 0
    while (any(ep is None for ep in episodes) or extra_steps > 0) and (max_decisions is None or steps < max_decisions):
        if all(ep is not None for ep in episodes):
            extra_steps -= 1
        raw = env.raw
        a = agent.act(raw, mask)
        assert a.shape == (B,) and a.dtype == torch.long and a.device == mask.device
        assert bool(mask.gather(1, a.unsqueeze(1)).all()), [spec.describe_action(int(x)) for x in a]
        for e in range(B):
            trace[e].append((float(raw.t[e]), int(a[e]), int(raw.tech_done[e].sum()), float(raw.power_sat[e]), float(raw.power_demand[e])))
        obs, mask, reward, done, info = env.step(a)
        assert bool(sim.last_valid.all())
        steps += 1
        for ep in info["episodes"]:
            if episodes[ep["env"]] is None:
                episodes[ep["env"]] = ep
    return episodes, trace, env, agent


@pytest.fixture(scope="module")
def median(spec, codec):
    """The whole game on the median map (SimConfig.deterministic)."""
    sim = FactorySim(spec, 1, "cpu", SimConfig.deterministic(), seed=0)
    episodes, trace, env, agent = play(spec, codec, sim)
    return episodes[0], trace[0]


def verbs(spec, trace):
    return [spec.decode_action(a)[0] for _, a, *_ in trace]


# ----------------------------------------------------------------------------- whole games
def test_launches_the_rocket_on_the_median_map(spec, codec, median):
    ep, trace = median
    assert ep["launched"] and ep["rocket_parts"] == pytest.approx(spec.rocket_parts_required)
    assert ep["techs"] == spec.n_techs
    assert ep["game_hours"] < 7.0  # 4.6 h when this was written; the limit of the env is 12 h
    assert ep["length"] == len(trace) < 5000  # the default decision limit of the env
    assert ep["invalid"] == 0
    rw = codec.rw
    assert ep["return"] > rw.launch + rw.silo_built + rw.rocket_part * spec.rocket_parts_required


def test_bootstraps_by_hand(spec, median):
    _, trace = median
    early = [(t, spec.decode_action(a)) for t, a, *_ in trace if t < 600.0]
    kinds = [v for _, (v, _) in early]
    assert kinds.count("mine") >= 10 and kinds.count("craft") >= 10 and kinds.count("build") >= 8
    assert "wait_long" not in kinds  # there is always something to do by hand in the first ten minutes
    assert ("mine", "wood") in [x for _, x in early]  # a chest for the first drill, fuel for the first burners
    techs_at = lambda seconds: max(n for t, _, n, *_ in trace if t <= seconds)
    assert techs_at(600.0) >= 4  # the three trigger technologies and the first research
    first_research = min(t for t, a, *_ in trace if spec.decode_action(a)[0] == "research")
    assert first_research < 600.0


def test_every_technology_is_researched_exactly_once_and_in_a_valid_order(spec, median):
    _, trace = median
    order = [spec.decode_action(a)[1] for _, a, *_ in trace if spec.decode_action(a)[0] == "research"]
    assert sorted(order) == sorted(spec.techs[t] for t in spec.research_techs)
    done = {spec.techs[t] for t in range(spec.n_techs) if spec.tech_trigger_item[t] >= 0}  # trigger techs complete by themselves
    for name in order:
        t = spec.techs.index(name)
        missing = [spec.techs[p] for p in np.nonzero(spec.tech_prereq[t])[0] if spec.techs[p] not in done]
        assert not missing, (name, missing)
        done.add(name)
    # the optional technologies that pay off are picked early, not as an afterthought
    assert order.index("electric-mining-drill") < 4 and order.index("research-speed-1") < 15


def test_power_is_built_before_its_consumers(spec, median):
    _, trace = median
    powered = [sat for _, _, _, sat, demand in trace if demand > 0]
    assert len(powered) > 1000
    assert np.mean(np.array(powered) < 0.9) < 0.02  # brown-outs are the exception
    assert min(powered[-200:]) > 0.99


def test_action_mix(spec, median):
    _, trace = median
    v = verbs(spec, trace)
    assert v.count("launch") == 1 and v[-1] == "launch"
    assert 300 <= v.count("build") <= 1200
    assert v.count("mine") < 0.1 * len(v)  # hand mining is a bootstrap, not a way of life


def test_batch_of_randomised_maps_and_auto_reset(spec, codec):
    """Three random maps in one batch: all launch, and an env that starts over is played from scratch again."""
    sim = FactorySim(spec, 3, "cpu", SimConfig(), seed=3)
    episodes, trace, env, agent = play(spec, codec, sim, extra_steps=40)
    yields = env.start.ore[:, RESOURCES.index("crude-oil")].tolist()
    assert max(yields) - min(yields) > 2.0, yields  # premise: three different maps
    for e, ep in enumerate(episodes):
        assert ep["launched"] and ep["game_hours"] < 12.0 and ep["length"] < 5000 and ep["invalid"] == 0, (e, ep)
    # the envs finished at different times; each restarted env was bootstrapped again
    ends = sorted(ep["length"] for ep in episodes)
    assert ends[0] < ends[-1]
    first = int(np.argmin([ep["length"] for ep in episodes]))
    restart = trace[first][episodes[first]["length"]:]
    assert len(restart) >= 40 and restart[0][0] == 0.0  # its clock started again
    kinds = verbs(spec, restart[:40])
    assert kinds.count("mine") >= 5 and "wait_long" not in kinds and kinds.count("build") >= 3
    for e in range(3):
        assert len(agent._mem[e].queue) <= CRAFT_QUEUE_MAX


def test_decisions_are_deterministic_and_explained(spec, codec):
    runs = []
    for _ in range(2):
        sim = FactorySim(spec, 2, "cpu", SimConfig(), seed=5)
        episodes, trace, env, agent = play(spec, codec, sim, max_decisions=250)
        runs.append([[a for _, a, *_ in tr] for tr in trace])
        assert all(agent.reason(e) for e in range(2))
    assert runs[0] == runs[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_drives_a_cuda_environment(spec):
    codec = MacroCodec(spec, "cuda")
    sim = FactorySim(spec, 2, "cuda", SimConfig.deterministic(), seed=0, codec=codec)
    episodes, trace, env, agent = play(spec, codec, sim, max_decisions=150)
    assert float(env.raw.machines.sum()) > 10


# ----------------------------------------------------------------------------- the planner
def state(spec, agent, **kw):
    """A simulator state as the strategist sees it."""
    sim = FactorySim(spec, 1, "cpu", SimConfig.deterministic(), seed=0)
    sim.set_state(**kw)
    raw = sim.raw()
    v = agent._views(raw)[0]
    return sim, raw, v, agent._tech_state(v.tech_done)


def recipe_of(spec, agent, ts, item):
    r = ts.primary[spec.item_index[item]]
    return agent.tb.names[r] if r >= 0 else None


def test_recipes_are_chosen_from_the_tables(spec, agent):
    ix = spec.item_index
    everything = agent._tech_state(np.ones(spec.n_techs, bool))
    for item in ("petroleum-gas", "light-oil", "heavy-oil"):
        assert recipe_of(spec, agent, everything, item) == "advanced-oil-processing"
    # joint products: heavy oil -> light oil -> petroleum gas, which is the end of the chain ...
    joint, chain, conv = everything.group_of[ix["heavy-oil"]]
    assert agent.tb.names[joint] == "advanced-oil-processing"
    assert [spec.items[i] for i in chain] == ["heavy-oil", "light-oil", "petroleum-gas"]
    assert {spec.items[i]: agent.tb.names[c] for i, (c, _) in conv.items()} == {"heavy-oil": "heavy-oil-cracking", "light-oil": "light-oil-cracking"}
    # ... so solid fuel is made from the gas, which has no other outlet
    assert recipe_of(spec, agent, everything, "solid-fuel") == "solid-fuel-from-petroleum-gas"
    assert "basic-oil-processing" in [agent.tb.names[r] for r in everything.legacy]
    # before advanced oil processing there is only the basic recipe
    done = np.zeros(spec.n_techs, bool)
    done[: spec.techs.index("oil-processing") + 1] = True
    early = agent._tech_state(done)
    assert recipe_of(spec, agent, early, "petroleum-gas") == "basic-oil-processing" and not early.group_of
    assert recipe_of(spec, agent, early, "heavy-oil") is None and not early.producible[ix["lubricant"]]
    # nothing but the trigger technologies' recipes at the very start (planned one step ahead)
    start = agent._tech_state(np.zeros(spec.n_techs, bool))
    assert start.producible[ix["automation-science-pack"]] and not start.producible[ix["logistic-science-pack"]]


def test_oil_plan_leaves_no_by_product_behind(spec, agent):
    ix, tb = spec.item_index, agent.tb
    ts = agent._tech_state(np.ones(spec.n_techs, bool))
    rec = lambda name: tb.names.index(name)
    out = lambda r, item: tb.rout[rec(r), ix[item]]
    inn = lambda r, item: tb.rin[rec(r), ix[item]]
    fluids = [ix[n] for n in ("heavy-oil", "light-oil", "petroleum-gas")]
    # petroleum gas only: everything is cracked down to gas
    d = np.zeros(spec.n_items)
    d[ix["petroleum-gas"]] = 39.0
    y, left = agent._expand(ts, d)
    per_cycle = out("advanced-oil-processing", "petroleum-gas") + (
        out("advanced-oil-processing", "light-oil") + out("advanced-oil-processing", "heavy-oil") * out("heavy-oil-cracking", "light-oil")
        / inn("heavy-oil-cracking", "heavy-oil")) * out("light-oil-cracking", "petroleum-gas") / inn("light-oil-cracking", "light-oil")
    assert per_cycle == pytest.approx(97.5)
    x = y[rec("advanced-oil-processing")]
    assert x == pytest.approx(39.0 / per_cycle)
    assert np.abs(left[fluids]).max() < 1e-9
    assert left[ix["crude-oil"]] == pytest.approx(x * inn("advanced-oil-processing", "crude-oil"))
    assert y[rec("heavy-oil-cracking")] == pytest.approx(x * out("advanced-oil-processing", "heavy-oil") / inn("heavy-oil-cracking", "heavy-oil"))
    # lubricant takes heavy oil away from the crackers
    d[ix["lubricant"]] = 5.0
    y2, left2 = agent._expand(ts, d)
    assert y2[rec("lubricant")] == pytest.approx(0.5) and y2[rec("heavy-oil-cracking")] < y[rec("heavy-oil-cracking")] * 1.01
    assert np.abs(left2[fluids]).max() < 1e-9
    # rocket fuel: light oil directly, solid fuel from gas; still nothing is left over
    d = np.zeros(spec.n_items)
    d[ix["rocket-fuel"]] = 0.4
    y3, left3 = agent._expand(ts, d)
    assert y3[rec("solid-fuel-from-petroleum-gas")] == pytest.approx(4.0) and y3[rec("light-oil-cracking")] > 0
    assert np.abs(left3[fluids]).max() < 1e-9 and (left3 > -1e-9).all()
    # a whole science pack is traced down to raw materials only
    d = np.zeros(spec.n_items)
    d[ix["utility-science-pack"]] = 1.0
    _, left4 = agent._expand(ts, d)
    assert set(np.nonzero(left4 > 1e-9)[0]) <= set(np.nonzero(tb.raw)[0]) and left4[ix["crude-oil"]] > 0 and left4[ix["copper-ore"]] > 0


def test_the_first_steel_comes_from_a_stone_furnace(spec, agent):
    """Tier choice: the cheapest machine to own - unless it cannot be made yet."""
    steel = agent.tb.names.index("steel-plate")
    techs = ["steel-processing", "advanced-material-processing"]
    name = lambda k: spec.kinds[k].machine
    sim, raw, v, ts = state(spec, agent, techs=techs, stock={"stone": 50, "stone-brick": 50})
    assert [name(k) for k in ts.tiers[steel]] == ["steel-furnace", "stone-furnace"]  # by cost of ownership
    assert name(agent._tier(v, ts, ts.tiers[steel], {}, {})) == "stone-furnace"  # no steel anywhere: bootstrap
    sim, raw, v, ts = state(spec, agent, techs=techs, stock={"stone": 50, "stone-brick": 50}, machines={"stone-furnace:steel-plate": 1})
    assert name(agent._tier(v, ts, ts.tiers[steel], {}, {})) == "steel-furnace"  # steel is being made now
    sim, raw, v, ts = state(spec, agent, techs=techs, stock={"steel-furnace": 1})
    assert name(agent._tier(v, ts, ts.tiers[steel], {}, {})) == "steel-furnace"  # one is in stock
    # when it comes to building: what is at hand or can be crafted right now beats the better tier that cannot
    # (a factory that is short of steel must not wait for six steel plates to make more steel)
    making_steel = {"stone-furnace:steel-plate": 1}
    sim, raw, v, ts = state(spec, agent, techs=techs, stock={"stone": 50, "stone-brick": 50, "steel-plate": 2}, machines=making_steel)
    mask = sim.codec.action_mask(raw)[0].numpy()
    assert not mask[spec.encode_action("craft", "steel-furnace")] and mask[spec.encode_action("craft", "stone-furnace")]
    assert name(agent._tier(v, ts, ts.tiers[steel], {}, {}, mask)) == "stone-furnace"
    sim, raw, v, ts = state(spec, agent, techs=techs, stock={"stone": 50, "stone-brick": 50, "steel-plate": 6}, machines=making_steel)
    assert name(agent._tier(v, ts, ts.tiers[steel], {}, {}, sim.codec.action_mask(raw)[0].numpy())) == "steel-furnace"
    # drills: burner until the electric one can be crafted
    iron = RESOURCES.index("iron-ore")
    sim, raw, v, ts = state(spec, agent)
    assert [name(k) for k in ts.miner_tiers[iron]] == ["burner-mining-drill"]
    sim, raw, v, ts = state(spec, agent, techs=["electronics", "electric-mining-drill"], machines={"stone-furnace:iron-plate": 1, "stone-furnace:copper-plate": 1})
    assert name(agent._tier(v, ts, ts.miner_tiers[iron], {}, {})) == "electric-mining-drill"
    # assemblers: tier 1 wherever it can run the recipe, tier 2 only where it must (fluid recipes)
    done = np.ones(spec.n_techs, bool)
    ts = agent._tech_state(done)
    assert name(ts.tiers[agent.tb.names.index("iron-gear-wheel")][0]) == "assembling-machine-1"
    assert [name(k) for k in ts.tiers[agent.tb.names.index("processing-unit")]] == ["assembling-machine-2"]


def test_drills_are_judged_by_the_ore_they_can_still_reach(spec, codec):
    """A drill count says nothing once the slots are empty: the plan asks for new drills (new slots)."""
    agent = ScriptedStrategist(spec)
    iron = RESOURCES.index("iron-ore")
    electric, burner = "electric-mining-drill:iron-ore", "burner-mining-drill:iron-ore"
    ke, kb = spec.kind_index[electric], spec.kind_index[burner]
    sim = FactorySim(spec, 1, "cpu", SimConfig.deterministic(), seed=0)
    agent.act(sim.raw(), codec.action_mask(sim.raw()))  # the strategist sees the untouched map: ore and slots per resource
    mem = agent._mem[0]
    per_slot = float(sim.slot_ore[0, iron])
    assert mem.ore0[iron] / mem.slots0[iron] == pytest.approx(per_slot)
    techs = ["electronics", "steam-power", "automation-science-pack", "automation", "electric-mining-drill"]
    plant = {"offshore-pump": 1, "boiler": 2, "steam-engine": 4, "stone-furnace:iron-plate": 8, "stone-furnace:copper-plate": 2}
    sim.set_state(techs=techs, machines={electric: 10, burner: 2, **plant}, stock={"coal": 500, "iron-ore": 0})
    sim.step(torch.tensor([spec.A_WAIT]))  # (so that `working` describes these machines)
    v = agent._views(sim.raw())[0]
    nominal = 10 * spec.kind_rate[ke] + 2 * spec.kind_rate[kb]
    assert agent._sustained(v, mem, iron) == pytest.approx(nominal)  # fresh slots: the drills deliver their full rate
    # ... after they have mined nearly everything under them, almost nothing, although the ground is still full of ore
    given = (10 + 2 * agent.cfg.burner_share) * per_slot
    sim.set_state(produced={"iron-ore": given - 900.0})
    v = agent._views(sim.raw())[0]
    assert float(v.working[ke]) == pytest.approx(10.0)  # (they are still running: only the bookkeeping says they will not for long)
    assert float(v.ore[iron]) > 0.8 * mem.ore0[iron]
    assert agent._sustained(v, mem, iron) == pytest.approx(900.0 / agent.cfg.ore_horizon, rel=1e-3)
    ts = agent._tech_state(v.tech_done)
    cands, _ = agent._plan(v, ts, mem, {})
    kinds = [spec.kinds[c.kind].name for c in cands]
    assert electric in kinds and burner not in kinds  # new drills, and electric ones
    # ore mined by hand does not come out of the drills' slots
    mem.hand[iron] = 400.0
    assert agent._sustained(v, mem, iron) == pytest.approx(1300.0 / agent.cfg.ore_horizon, rel=1e-3)
    mem.hand[iron] = 0.0
    # drills that stand idle while their ore is wanted are empty, whatever the estimate says
    sim.set_state(produced={"iron-ore": 0.0}, reach={electric: 0.0, burner: 0.0})
    sim.step(torch.tensor([spec.A_WAIT]))
    v = agent._views(sim.raw())[0]
    assert float(v.working[ke]) == 0 and float(v.stock[spec.item_index["iron-ore"]]) < 100  # idle, and the ore is wanted
    assert agent._sustained(v, mem, iron) == 0.0


def test_wins_when_every_drill_runs_dry_within_the_hour(spec, codec):
    """Many small slots: an electric drill empties its slot after 67 minutes of work, so the factory only keeps
    running if drills are replaced all the time.  (The same ore in total as on a normal map.)"""
    cfg = SimConfig.deterministic(slots={"default": (400, 400)}, slot_ore={"default": (2000.0, 2000.0)})
    sim = FactorySim(spec, 1, "cpu", cfg, seed=0)
    episodes, trace, env, agent = play(spec, codec, sim)
    ep = episodes[0]
    assert ep["launched"] and ep["game_hours"] < 9.0 and ep["length"] < 5000, ep


def test_research_is_only_started_when_the_packs_can_be_supplied(spec, agent):
    red_green = ["electronics", "steam-power", "automation-science-pack", "automation", "logistic-science-pack", "steel-processing"]
    cost = lambda a, pack: float(spec.tech_cost[spec.research_techs[a - spec.research_slice.start]]
                                 * spec.tech_packs[spec.research_techs[a - spec.research_slice.start], spec.item_index[pack]])
    furnaces = {"stone-furnace:iron-plate": 1, "stone-furnace:copper-plate": 1}
    # green packs are neither in stock nor in production: only what a pair of hands can supply is started
    sim, raw, v, ts = state(spec, agent, techs=red_green, machines={"lab": 2, **furnaces}, stock={"automation-science-pack": 500})
    mask = sim.codec.action_mask(raw)[0].numpy()
    assert mask[spec.research_slice].sum() >= 8
    a = agent._research(v, ts, mask)
    assert mask[a] and cost(a, "logistic-science-pack") <= agent.cfg.hand_science_max
    # ... and when every technology on offer needs more green packs than that, the labs wait
    cheap = ["electric-mining-drill", "logistics", "radar", "automation-2", "advanced-material-processing"]
    sim, raw, v, ts = state(spec, agent, techs=red_green + cheap, machines={"lab": 2, **furnaces}, stock={"automation-science-pack": 500})
    mask = sim.codec.action_mask(raw)[0].numpy()
    offered = [a for a in range(spec.research_slice.start, spec.research_slice.stop) if mask[a]]
    assert len(offered) >= 5 and min(cost(a, "logistic-science-pack") for a in offered) > agent.cfg.hand_science_max
    assert agent._research(v, ts, mask) is None
    # ... until a machine makes green packs
    sim, raw, v, ts = state(spec, agent, techs=red_green + cheap, stock={"automation-science-pack": 500},
                            machines={"lab": 2, **furnaces, "assembling-machine-1:logistic-science-pack": 1})
    mask = sim.codec.action_mask(raw)[0].numpy()
    assert spec.decode_action(agent._research(v, ts, mask)) == ("research", "research-speed-1")  # laboratory speed first
    # with green packs in stock the choice is free: a technology that unlocks something, cheap per lab-second
    sim, raw, v, ts = state(spec, agent, techs=red_green, machines={"lab": 2}, stock={"automation-science-pack": 500, "logistic-science-pack": 500})
    a2 = agent._research(v, ts, sim.codec.action_mask(raw)[0].numpy())
    assert spec.decode_action(a2)[1] in ("electric-mining-drill", "automation-2", "advanced-material-processing")
    # no packs at all and nothing to make them from: nothing is started (research could not be switched later)
    sim, raw, v, ts = state(spec, agent, techs=red_green, machines={"lab": 2})
    assert agent._research(v, ts, sim.codec.action_mask(raw)[0].numpy()) is None
    # the very first research is the cheapest unlock, automation
    sim, raw, v, ts = state(spec, agent, techs=red_green[:3], machines={"lab": 1, "stone-furnace:iron-plate": 1, "stone-furnace:copper-plate": 1})
    a3 = agent._research(v, ts, sim.codec.action_mask(raw)[0].numpy())
    assert spec.decode_action(a3) == ("research", "automation")


def test_memory_follows_the_episode(spec, codec):
    agent = ScriptedStrategist(spec)
    sim = FactorySim(spec, 1, "cpu", SimConfig.deterministic(), seed=0)
    sim.set_state(stock={"iron-plate": 50})
    raw = sim.raw()
    mask = codec.action_mask(raw)
    for _ in range(30):  # play a little: some hand crafts get queued
        a = agent.act(raw, mask)
        sim.step(a)
        raw, mask = sim.raw(), codec.action_mask(sim.raw())
    assert agent._mem[0].t > 0
    pending = int(raw.queue_len[0])
    a = agent.act(raw, mask)  # (the memory is brought up to date when the strategist looks at the state)
    crafting = spec.decode_action(int(a[0]))[0] == "craft"
    assert len(agent._mem[0].queue) == pending + crafting  # the strategist knows what is in the crafting queue
    sim.reset(None)  # a new episode without telling the strategist
    raw = sim.raw()
    agent.act(raw, codec.action_mask(raw))
    assert agent._mem[0].t == 0.0 and len(agent._mem[0].queue) <= 1
    agent.reset()
    assert not agent._mem


def test_config_changes_the_plan(spec, codec):
    """A smaller design rate gives a smaller factory (the knobs are real)."""
    sims = [FactorySim(spec, 1, "cpu", SimConfig.deterministic(), seed=0) for _ in range(2)]
    agents = [ScriptedStrategist(spec), ScriptedStrategist(spec, ScriptedConfig(science_rate=0.15, labs=6))]
    sizes = []
    for sim, agent in zip(sims, agents):
        env = MacroVecEnv(sim, codec, EnvConfig())
        obs, mask = env.reset()
        while float(env.raw.t[0]) < 3600.0:
            a = agent.act(env.raw, mask)
            assert bool(mask.gather(1, a.unsqueeze(1)).all())
            obs, mask, *_ = env.step(a)
        sizes.append(float(env.raw.machines.sum()))
    assert sizes[1] < 0.8 * sizes[0]


# ----------------------------------------------------------------------------- defence (MacroSpec(defence=True))
@pytest.fixture(scope="module")
def dspec():
    return MacroSpec(defence=True)


@pytest.fixture(scope="module")
def defended(dspec):
    """The whole game on the median map with enemies (attack model at its midpoint parameters)."""
    sim = FactorySim(dspec, 1, "cpu", SimConfig.deterministic(), seed=0)
    episodes, trace, env, agent = play(dspec, MacroCodec(dspec), sim, env_cfg=EnvConfig(max_steps=12000))
    return episodes[0], trace[0]


def test_defence_tables(dspec, spec):
    agent = ScriptedStrategist(dspec)
    tb = agent.tb
    assert agent.defend and dspec.kinds[tb.gun_kind].name == "gun-turret" and tb.ammo == [int(i) for i in dspec.ammo_idx]
    order = [dspec.techs[t] for t, _ in tb.defence_order]
    assert order[0] == "gun-turret" and order.index("military") < order.index("military-2") < order.index("physical-projectile-damage-2")
    military = dspec.item_index["military-science-pack"]
    skipped = {dspec.techs[t] for t in np.nonzero(tb.defence_skip)[0]}
    assert "military-science-pack" in skipped and all(dspec.tech_packs[dspec.techs.index(t), military] > 0 or t in ("military-science-pack", "stone-wall") for t in skipped)
    assert not (set(order) & skipped) and not any(tb.defence_skip[dspec.techs.index(t)] for t in spec.techs)  # nothing the rocket needs
    assert not ScriptedStrategist(dspec, ScriptedConfig(defend=False)).defend and not ScriptedStrategist(spec).defend


def test_turrets_are_wanted_in_proportion_and_placed_at_once(dspec):
    agent = ScriptedStrategist(dspec)
    cfg, codec = agent.cfg, MacroCodec(dspec)
    sim = FactorySim(dspec, 1, "cpu", SimConfig.deterministic(enemies=False), seed=0)
    gun = dspec.kind_index["gun-turret"]

    def wanted(machines, rate=0.0):
        sim.set_state(machines={"stone-furnace:iron-plate": machines})
        raw = sim.raw()
        v = agent._views(raw)[0]
        mem = agent._memory(0, v)
        mem.attack_rate = rate
        return agent._turrets_wanted(v, mem)
    assert wanted(cfg.turrets_after - 1) == 0 and wanted(100) == pytest.approx(cfg.turrets_min + cfg.turrets_per_machine * 100)
    assert wanted(100, rate=5.0) == pytest.approx(wanted(100) + cfg.turrets_per_attack * 5.0) and wanted(10**5) == cfg.turrets_max
    # a turret in stock is placed before anything else; the technology comes first in the laboratory
    sim.set_state(machines={"stone-furnace:iron-plate": 50, "lab": 2}, stock={"gun-turret": 1, "automation-science-pack": 50, "coal": 500}, techs=["automation-science-pack"])
    raw = sim.raw()
    a = int(agent.act(raw, codec.action_mask(raw))[0])
    assert dspec.decode_action(a) == ("research", "gun-turret")
    sim.set_state(techs=["gun-turret"], research="military")
    raw = sim.raw()
    assert int(agent.act(raw, codec.action_mask(raw))[0]) == dspec.build_slice.start + gun


def test_defends_and_launches_the_rocket_with_enemies(dspec, defended):
    ep, trace = defended
    # 5.0 h when this was written (4.1 h without enemies); 6.2 h on the old maps before issues 63 and 60, 7.9 h on the surveyed maps (their ore
    # per slot: 5.9 h with the old one; the game without enemies is 4.5 h on both), 8.1 h with oil depletion
    assert ep["launched"] and ep["game_hours"] < 9.0 and ep["invalid"] == 0
    gun = dspec.build_slice.start + dspec.kind_index["gun-turret"]
    built = [t for t, a, *_ in trace if a == gun]
    assert len(built) >= 30 and built[0] < 3600.0  # the first turret stands before the first attacks (about an hour in)
    research = [dspec.decode_action(a)[1] for _, a, *_ in trace if dspec.decode_action(a)[0] == "research"]
    assert research.index("gun-turret") <= 3 and "military-science-pack" not in research and "military-2" in research


def test_without_its_defence_the_strategist_loses_the_factory(dspec):
    sim = FactorySim(dspec, 1, "cpu", SimConfig.deterministic(), seed=0)
    agent = ScriptedStrategist(dspec, ScriptedConfig(defend=False))
    episodes, trace, env, _ = play(dspec, MacroCodec(dspec), sim, agent=agent, max_decisions=1500, env_cfg=EnvConfig(max_steps=12000))
    assert episodes[0] is None and float(env.raw.t[0]) > 3600
    assert float(env.raw.losses[0]) > 100 and float(env.raw.machines[0, dspec.kind_index["gun-turret"]]) == 0 and float(env.raw.kills[0]) == 0


# ----------------------------------------------------------------------------- research switching (MacroSpec(research_switch=True))
def _script(name):
    """A script of scripts/ as a module (they are no package)."""
    path = Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py"
    module_spec = importlib.util.spec_from_file_location(f"script_{name}", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def test_the_strategist_does_not_know_research_switching(spec):
    """Why scripts/play.py and scripts/eval_real.py refuse the strategist on the MDP with research switching.  It starts
    the best research the mask offers and counts on a mask that offers none while a research runs; that mask always
    offers one, so the strategist replaces a research that has only just begun, at every decision.  (When it learns to
    leave a running research alone, this test and the two refusals go.)"""
    sspec = MacroSpec(spec.gd, research_switch=True)
    lab = dict(techs=["electronics", "steam-power", "automation-science-pack"], machines={"lab": 2, "offshore-pump": 1, "boiler": 1, "steam-engine": 2},
               stock={"automation-science-pack": 500, "coal": 500})
    picks = {}
    for sp in (spec, sspec):
        agent = ScriptedStrategist(sp)
        sim, raw, v, ts = state(sp, agent, research="logistics", **lab)
        assert v.research_cur == sp.techs.index("logistics")
        picks[sp.research_switch] = agent._research(v, ts, sim.codec.action_mask(raw)[0].numpy())
    assert picks[False] is None
    assert picks[True] is not None, "the strategist leaves a running research alone: scripts/play.py and scripts/eval_real.py need not refuse it any more"
    assert sspec.decode_action(picks[True])[0] == "research"
    # ... and so it goes on: every decision is a RESEARCH, and nothing gets finished
    agent, codec = ScriptedStrategist(sspec), MacroCodec(sspec)
    sim = FactorySim(sspec, 1, "cpu", SimConfig.deterministic(), seed=0)
    sim.set_state(**lab)
    chosen = []
    for _ in range(40):
        raw = sim.raw()
        a = agent.act(raw, codec.action_mask(raw))
        chosen.append(sspec.decode_action(int(a[0])))
        sim.step(a)
    assert [verb for verb, _ in chosen] == ["research"] * 40 and len({tech for _, tech in chosen}) == 2
    assert int(sim.invalid_count[0]) == 0 and int(sim.raw().tech_done.sum()) == len(lab["techs"])


def test_play_refuses_the_strategist_with_research_switching(spec, monkeypatch, tmp_path, capsys):
    """... instead of recording a game of it.  The other policies play the variant, the strategist plays the default."""
    monkeypatch.chdir(tmp_path)  # play.py writes runs/play/<name>.jsonl under the working directory
    play_script = _script("play")
    short = ["--backend", "sim", "--max-steps", "8", "--quiet"]
    monkeypatch.setattr(sys, "argv", ["play.py", "--policy", "scripted", "--research-switch", *short])
    with pytest.raises(SystemExit) as stop:
        play_script.main()
    assert stop.value.code == 2 and "cannot be played with --research-switch" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())  # nothing was started or written
    monkeypatch.setattr(sys, "argv", ["play.py", "--policy", "random", "--research-switch", "--name", "variant", *short])
    assert play_script.main() == 0
    monkeypatch.setattr(sys, "argv", ["play.py", "--policy", "scripted", "--name", "default", *short])
    assert play_script.main() == 0
    variant, default = (Trace.load(tmp_path / "runs" / "play" / f"{name}.jsonl") for name in ("variant", "default"))
    assert variant.spec_fingerprint == MacroSpec(spec.gd, research_switch=True).fingerprint and "tech_progress" in variant.start
    assert default.spec_fingerprint == spec.fingerprint and "tech_progress" not in default.start
    assert len(variant.steps) == len(default.steps) == 8


def test_eval_real_refuses_it_before_a_game_is_started(monkeypatch, tmp_path, capsys):
    eval_script = _script("eval_real")
    monkeypatch.setattr(eval_script, "ROOT", tmp_path)  # (were the refusal missing: no log under runs/, no server)
    monkeypatch.setattr(eval_script.subprocess, "Popen", lambda *a, **kw: pytest.fail("a game was started"))
    monkeypatch.setattr(sys, "argv", ["eval_real.py", "--policy", "scripted", "--research-switch", "--seeds", "1"])
    with pytest.raises(SystemExit) as stop:
        eval_script.main()
    assert stop.value.code == 2 and "cannot be evaluated with --research-switch" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_the_strategist_makes_the_landfill_of_a_line_across_water_and_launches():
    """``MacroSpec(landfill=True)`` (issue 36): every map has one well by land and the rest of its oil across water, six tiles away.  The
    strategist researches the landfill technology, makes the six tiles by hand when the second pumpjack needs them, builds it, and
    launches; no action of the game is refused."""
    from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv
    from factorio_rl.sim import FactorySim, SimConfig

    sp = MacroSpec(landfill=True)
    codec = MacroCodec(sp, "cpu")
    n = 2
    sim = FactorySim(sp, n, "cpu", SimConfig(oil_fields=(0.0, 1.0), oil_fill_share=1.0, oil_fill_tiles=(6, 6)), seed=7)
    env = MacroVecEnv(sim, codec, EnvConfig(max_steps=20000, max_game_seconds=20 * 3600.0))
    st = ScriptedStrategist(sp)
    obs, mask = env.reset()
    sim.oil_cum[:, 0] = 1.0  # one well in the first field
    kp, fi = sp.kind_index["pumpjack:crude-oil"], sp.item_index["landfill"]
    needed, crossed, episodes = [False] * n, [None] * n, []
    for _ in range(12000):
        raw = env.raw
        for e in range(n):
            needed[e] = needed[e] or float(raw.landfill_need[e, kp]) == 6.0
            if crossed[e] is None and needed[e] and float(raw.machines[e, kp]) >= 2:
                crossed[e] = (float(sim.produced[e, fi]), float(sim.S[e, fi]))
        obs, mask, _, _, info = env.step(st.act(raw, mask))
        episodes += info["episodes"]
        if len(episodes) >= n:
            break
    assert all(needed) and crossed == [(6.0, 0.0)] * n  # six tiles made, six laid with the first pumpjack across the water
    assert len(episodes) >= n and all(ep["launched"] for ep in episodes[:n]) and int(sim.invalid_count.sum()) == 0
