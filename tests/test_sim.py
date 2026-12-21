"""FactorySim: the surrogate dynamics of the macro MDP (docs/MACRO_SPEC.md sections 2-6, docs/SIM.md).

All expected numbers are derived from the spec tables (never hard-coded game data).  CPU only,
except for the cpu-vs-cuda agreement test, which is skipped without a GPU.
"""
import math

import numpy as np
import pytest
import torch

from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv
from factorio_rl.sim import PRE_SURVEY_MAPS, FactorySim, SimConfig
from factorio_rl.spec import (CHEST_PRIORITY, CRAFT_QUEUE_MAX, FUEL_PRIORITY, MINE_TARGETS, POLE_PRIORITY, RESOURCES,
                              START_ITEMS, TICKS_PER_SECOND, MacroCodec, MacroSpec)

POWER = {"boiler": 4, "steam-engine": 8, "offshore-pump": 1}  # 7.2 MW, plenty for the small test factories


@pytest.fixture(scope="module")
def spec():
    return MacroSpec()


@pytest.fixture(scope="module")
def codec(spec):
    return MacroCodec(spec)


def make(spec, n=1, device="cpu", seed=0, cfg=None, **overrides):
    return FactorySim(spec, n, device, cfg or SimConfig.deterministic(**overrides), seed=seed)


def act(sim, verb, arg=None, n=1, check=True):
    """Apply the same named action in every env ``n`` times."""
    a = torch.full((sim.num_envs,), sim.spec.encode_action(verb, arg), dtype=torch.long, device=sim.device)
    for _ in range(n):
        sim.step(a)
        if check:
            assert bool(sim.last_valid.all()), f"the simulator rejected {verb}({arg})"


def stock(sim, name, env=0):
    return float(sim.stock[env, sim.spec.item_index[name]])


def counter(t, spec, name, env=0):
    return float(t[env, spec.item_index[name]])


def all_techs(spec):
    return list(spec.techs)


def kw(spec, kind):
    """(cycles/s per machine, electric W while working, idle W, burner W) of a kind."""
    k = spec.kind_index[kind]
    return float(spec.kind_rate[k]), float(spec.kind_elec_w[k]), float(spec.kind_drain_w[k]), float(spec.kind_fuel_w[k])


# ----------------------------------------------------------------------------- protocol / start
def test_backend_protocol_and_start_state(spec, codec):
    sim = make(spec, 3)
    assert sim.num_envs == 3 and sim.device == torch.device("cpu")
    raw, blank = sim.raw(), codec.blank_raw(3)
    for name in vars(blank):
        a, b = getattr(raw, name), getattr(blank, name)
        assert a.shape == b.shape and a.dtype == b.dtype, name
    assert torch.equal(raw.stock, blank.stock) and float(raw.stock.sum()) == 3 * sum(START_ITEMS.values())
    assert float(raw.t.abs().sum()) == 0 and not raw.tech_done.any() and float(raw.machines.sum()) == 0
    assert torch.equal(raw.research_cur, torch.full((3,), -1)) and not raw.launched.any() and not raw.rocket_ready.any()
    assert (raw.power_sat == 1).all() and float(raw.power_cap.sum()) == 0
    # the start state offers exactly the actions of the contract's blank state
    assert torch.equal(codec.action_mask(raw), codec.action_mask(blank))
    # section 6: pole_need is 0 for non-electric kinds, 1 in the factory district, the line length on a patch
    need = raw.pole_need[0]
    for k in spec.kinds:
        if not spec.kind_is_electric[k.index]:
            assert need[k.index] == 0, k.name
        elif spec.kind_res[k.index] < 0:
            assert need[k.index] == 1, k.name
        else:
            assert need[k.index] == sim.pole_len[0, spec.kind_res[k.index]] >= 1, k.name
    assert raw.site_ok.all() and raw.mine_ok.all()
    sim.close()


def test_time_advances_by_each_envs_own_action_duration(spec):
    sim = make(spec, 6)
    sim.set_state(stock={"stone-furnace": 1}, techs=all_techs(spec), rocket_parts=spec.rocket_parts_required,
                  machines={"lab": 1, "rocket-silo:rocket-part": 1})
    sim.tech_done[:, spec.techs.index("rocket-silo")] = False  # leave one technology to research
    names = [("wait", None), ("wait_long", None), ("mine", "coal"), ("craft", "iron-gear-wheel"),
             ("build", "stone-furnace:iron-plate"), ("research", "rocket-silo")]
    a = torch.tensor([spec.encode_action(v, x) for v, x in names])
    sim.step(a)
    assert bool(sim.last_valid.all())
    expect = spec.action_durations[a.numpy()] / TICKS_PER_SECOND
    assert sim.raw().t.tolist() == pytest.approx(expect.tolist())
    assert expect.tolist() == [10.0, 60.0, 10.0, 0.5, 2.0, 0.5]
    sim.step(torch.full((6,), spec.A_LAUNCH))
    assert sim.raw().t.tolist() == pytest.approx((expect + 1.0).tolist())


def test_craft_ticks_lengthens_the_craft_decision_and_the_queue_runs_meanwhile(spec):
    """MacroSpec(craft_ticks=120): a CRAFT decision lasts two seconds; the craft it queued runs during them."""
    tspec = MacroSpec(spec.gd, craft_ticks=120)
    out = {}
    for name, sp in (("default", spec), ("long", tspec)):
        sim = make(sp, 1)
        sim.set_state(stock={"iron-plate": 100})
        act(sim, "craft", "iron-gear-wheel")
        raw = sim.raw()
        out[name] = (raw.t.item(), raw.queue_len.item(), raw.stock[0, sp.item_index["iron-gear-wheel"]].item())
        sim.close()
    assert out["default"] == (0.5, 0, 1.0)  # a gear takes half a second by hand: done when the decision ends
    assert out["long"] == (2.0, 0, 1.0)  # one craft per decision as before, and no more time for the craft than it needs


# ----------------------------------------------------------------------------- recipes and flows
def test_item_conservation_through_a_recipe(spec):
    """2 gear assemblers for 10 s: exactly rate x time cycles, ingredients out == products in, fuel == energy."""
    kind = "assembling-machine-1:iron-gear-wheel"
    rate, elec, drain, _ = kw(spec, kind)
    k = spec.kind_index[kind]
    plates_per, gears_per = spec.kind_in[k, spec.item_index["iron-plate"]], spec.kind_out[k, spec.item_index["iron-gear-wheel"]]
    sim = make(spec)
    sim.set_state(stock={"iron-plate": 100, "coal": 50}, machines={kind: 2, **POWER})
    act(sim, "wait")
    cycles = 2 * rate * 10.0
    raw = sim.raw()
    assert stock(sim, "iron-gear-wheel") == pytest.approx(cycles * gears_per)
    assert stock(sim, "iron-plate") == pytest.approx(100 - cycles * plates_per)
    assert counter(raw.produced, spec, "iron-gear-wheel") == pytest.approx(cycles * gears_per)
    assert counter(raw.consumed, spec, "iron-plate") == pytest.approx(cycles * plates_per)
    # electricity: both machines work the whole time; the boilers burn exactly that energy as coal
    watts = 2 * (elec + drain)
    assert float(raw.power_demand) == pytest.approx(watts) and float(raw.power_sat) == 1.0
    coal = watts * 10.0 / spec.fuel_value[spec.item_index["coal"]]
    assert stock(sim, "coal") == pytest.approx(50 - coal, abs=1e-4)
    assert counter(raw.consumed, spec, "coal") == pytest.approx(coal, rel=1e-4)
    assert float(raw.working[0, k]) == pytest.approx(2.0)
    assert float(raw.power_cap) == pytest.approx(min(4 * spec.boiler_w[0], 8 * spec.generator_w[0]))


def test_stock_equals_start_plus_produced_minus_consumed(spec):
    """Whatever a (BUILD-free) factory does, every item obeys stock = start + produced - consumed,
    and all ore that left the ground was counted as produced."""
    # randomised maps, with small patches: the accounting is checked to 0.5 ore (at the default 10^6 ore per
    # resource float32 resolves 0.06-0.12 ore per update), and some drills run dry during the test
    sim = make(spec, 16, seed=3, cfg=SimConfig(slot_ore={"default": (300.0, 800.0)}))
    rng = np.random.default_rng(0)
    for e in range(16):  # a random factory per env: every kind with probability 1/2, 1..3 machines
        m = {k.name: int(rng.integers(1, 4)) for k in spec.kinds if rng.random() < 0.5 and k.role != "silo"}
        m.update(POWER, lab=2)
        sim.set_state(e, machines=m, techs=[t for t in spec.techs if rng.random() < 0.7],
                      stock={n: float(rng.integers(0, 300)) for n in spec.items})
    sim.set_state(research="rocket-silo")
    start, ground0 = sim.stock.clone(), sim.ground.clone()
    mask_out = torch.zeros(spec.n_actions, dtype=torch.bool)
    mask_out[spec.build_slice] = True  # BUILD moves items out of the stockpile without "consuming" them
    g = torch.Generator().manual_seed(1)
    for _ in range(150):
        mask = sim.codec.action_mask(sim.raw()) & ~mask_out
        sim.step(torch.multinomial(mask.float(), 1, generator=g)[:, 0])
        assert bool(sim.last_valid.all())
    while int(sim.raw().queue_len.max()) > 0:  # hand crafts in flight hold their ingredients
        act(sim, "wait")
    raw = sim.raw()
    balance = start + sim.produced - sim.consumed
    assert torch.allclose(sim.stock, balance, rtol=2e-4, atol=0.05), float((sim.stock - balance).abs().max())
    assert float(sim.produced.sum()) > 1e4 and float(sim.consumed.sum()) > 1e4  # the factories really ran
    mined = ground0 - sim.ground
    for r, name in enumerate(RESOURCES):
        if name == "crude-oil":  # the summed yield of the wells: it only falls, and only with oil_depletion (the default since issue 60)
            assert float(mined[:, r].min()) >= -1e-4 and (sim.deplete or float(mined[:, r].abs().max()) == 0)  # (the sum of the wells is re-added: float32)
        else:
            assert torch.allclose(mined[:, r], sim.produced[:, spec.item_index[name]], rtol=1e-4, atol=0.5), name
    assert float(sim.stock.min()) >= 0 and bool(torch.isfinite(sim.S).all()) and float(raw.stock.min()) >= 0
    reach = sim.reach()[:, sim.miner_kinds]
    assert float(reach.min()) >= 0 and bool((reach < 1e-3).any()) and bool((reach > 1.0).any())  # some kinds ran dry, some did not


def test_fair_rationing_of_a_scarce_ingredient(spec):
    """Two kinds competing for iron plates get shares proportional to what they ask for."""
    a, b = "assembling-machine-1:iron-gear-wheel", "assembling-machine-1:pipe"
    ip = spec.item_index["iron-plate"]
    want_a = 3 * spec.kind_rate[spec.kind_index[a]] * spec.kind_in[spec.kind_index[a], ip] * 5.0  # plates per 5 s sub-step
    want_b = 1 * spec.kind_rate[spec.kind_index[b]] * spec.kind_in[spec.kind_index[b], ip] * 5.0
    sim = make(spec)
    sim.set_state(stock={"iron-plate": 14, "coal": 50}, machines={a: 3, b: 1, **POWER}, techs=all_techs(spec))
    assert want_a + want_b > 14
    act(sim, "wait")  # two sub-steps; everything is gone after the first
    share = 14.0 / (want_a + want_b)
    gears = stock(sim, "iron-gear-wheel")
    pipes = stock(sim, "pipe")
    assert gears == pytest.approx(share * want_a / 2) and pipes == pytest.approx(share * want_b)
    assert stock(sim, "iron-plate") == pytest.approx(0.0, abs=1e-4)
    raw = sim.raw()
    assert float(raw.working[0, spec.kind_index[a]]) == 0.0  # starved now
    assert raw.stock[0, spec.item_index["iron-gear-wheel"]] == math.floor(gears + 1e-4)  # the agent sees whole items


def test_cap_backpressure_stalls_a_machine(spec, codec):
    kind = "assembling-machine-1:iron-gear-wheel"
    k, gear = spec.kind_index[kind], spec.item_index["iron-gear-wheel"]
    sim = make(spec)
    sim.set_state(stock={"iron-plate": 5000, "coal": 500}, machines={kind: 2, **POWER})
    cap = float(codec.caps(sim.machines)[0, gear])
    assert cap == spec.cap_base[gear]  # nothing consumes gears here
    act(sim, "wait_long", n=3)
    raw = sim.raw()
    assert stock(sim, "iron-gear-wheel") == pytest.approx(cap)
    assert stock(sim, "iron-plate") == pytest.approx(5000 - cap * spec.kind_in[k, spec.item_index["iron-plate"]])
    assert float(raw.working[0, k]) == 0.0
    assert float(raw.power_demand) == pytest.approx(2 * spec.kind_drain_w[k])  # stalled machines only draw the idle drain
    # a consumer raises the cap to 120 s of its full-speed consumption and frees the producer again
    sim.set_state(machines={"assembling-machine-2:automation-science-pack": 200}, techs=all_techs(spec))
    assert float(codec.caps(sim.machines)[0, gear]) > cap
    act(sim, "wait")
    assert float(sim.raw().working[0, k]) == pytest.approx(2.0)


def test_multi_product_recipe_stalls_when_any_product_is_blocked(spec, codec):
    kind = "oil-refinery:advanced-oil-processing"
    k = spec.kind_index[kind]
    rate = float(spec.kind_rate[k])
    sim = make(spec, 2)
    base = {"crude-oil": 9000, "water": 9000, "coal": 500}
    sim.set_state(stock=base, machines={kind: 1, **POWER}, techs=all_techs(spec))
    heavy_cap = float(codec.caps(sim.machines)[0, spec.item_index["heavy-oil"]])
    sim.set_state(0, stock={"heavy-oil": heavy_cap})  # env 0: one of the three products is full
    act(sim, "wait_long")
    raw = sim.raw()
    assert stock(sim, "crude-oil", 0) == 9000 and stock(sim, "petroleum-gas", 0) == 0 and stock(sim, "light-oil", 0) == 0
    assert float(raw.working[0, k]) == 0.0
    cycles = rate * 60.0
    for item in ("heavy-oil", "light-oil", "petroleum-gas"):
        assert stock(sim, item, 1) == pytest.approx(cycles * spec.kind_out[k, spec.item_index[item]]), item
    assert stock(sim, "crude-oil", 1) == pytest.approx(9000 - cycles * spec.kind_in[k, spec.item_index["crude-oil"]])
    assert float(raw.working[1, k]) == pytest.approx(1.0)
    # cracking the heavy oil away un-blocks the refinery in env 0
    sim.set_state(0, machines={"chemical-plant:heavy-oil-cracking": 2})
    act(sim, "wait_long")
    assert stock(sim, "petroleum-gas", 0) > 0 and float(sim.raw().working[0, k]) > 0


def test_the_oil_chain_can_lock_itself(spec, codec):
    """A property of the MDP (docs/SIM.md, "findings"): with petroleum gas at its cap and no light oil left,
    the refinery cannot run (gas is one of its products) and the rocket-fuel assembler cannot either (it
    needs light oil, which only the refinery makes).  Waiting never ends it; a consumer of the gas does."""
    refinery, fuel = "oil-refinery:advanced-oil-processing", "assembling-machine-2:rocket-fuel"
    ix = spec.item_index
    sim = make(spec, 2)
    sim.set_state(stock={"crude-oil": 9000, "water": 9000, "coal": 900, "solid-fuel": 150, "light-oil": 0, "heavy-oil": 0},
                  machines={refinery: 2, fuel: 2, **POWER}, techs=all_techs(spec))
    sim.set_state(stock={"petroleum-gas": float(codec.caps(sim.machines)[0, ix["petroleum-gas"]])})
    act(sim, "wait_long", n=30)  # half an hour
    for e in range(2):
        assert stock(sim, "rocket-fuel", e) == 0 and stock(sim, "light-oil", e) == 0 and stock(sim, "crude-oil", e) == 9000
    assert float(sim.raw().working[:, [spec.kind_index[refinery], spec.kind_index[fuel]]].sum()) == 0
    # env 1 gets a plant that turns the gas into solid fuel (which the rocket fuel consumes): the chain starts moving
    sim.set_state(1, machines={"chemical-plant:solid-fuel-from-petroleum-gas": 2})
    act(sim, "wait_long", n=30)
    assert stock(sim, "rocket-fuel", 0) == 0 and stock(sim, "crude-oil", 0) == 9000  # still locked
    assert stock(sim, "rocket-fuel", 1) > 50 and stock(sim, "crude-oil", 1) < 9000 and stock(sim, "light-oil", 1) > 0


def test_output_room_is_shared_and_never_exceeded(spec, codec):
    """Two furnace tiers fill the same item: together they stop exactly at the cap."""
    sim = make(spec)
    sim.set_state(stock={"iron-ore": 1000, "coal": 500}, machines={"stone-furnace:iron-plate": 6, "electric-furnace:iron-plate": 6, **POWER})
    cap = float(codec.caps(sim.machines)[0, spec.item_index["iron-plate"]])
    act(sim, "wait_long", n=2)
    assert stock(sim, "iron-plate") == pytest.approx(cap, abs=1e-3)
    assert stock(sim, "iron-ore") == pytest.approx(1000 - (cap - START_ITEMS["iron-plate"]), abs=1e-3)


# ----------------------------------------------------------------------------- electricity and fuel
@pytest.mark.parametrize("furnaces", [4, 8, 16])
def test_brownout_scales_every_electric_machine(spec, furnaces):
    kind = "electric-furnace:iron-plate"
    rate, elec, drain, _ = kw(spec, kind)
    cap_w = min(spec.boiler_w[0], spec.generator_w[0])  # one boiler + one steam engine
    demand = furnaces * (elec + drain)
    sat = min(1.0, cap_w / demand)
    sim = make(spec)
    sim.set_state(stock={"iron-ore": 5000, "coal": 500, "iron-plate": 0}, machines={kind: furnaces, "boiler": 1, "steam-engine": 1, "offshore-pump": 1})
    sim.C[:, sim.cCAP][:, spec.item_index["iron-plate"]] = 1e9  # (the cap is recomputed every step; keep it out of the way)
    act(sim, "wait")
    raw = sim.raw()
    assert float(raw.power_cap) == pytest.approx(cap_w) and float(raw.power_demand) == pytest.approx(demand)
    assert float(raw.power_sat) == pytest.approx(sat)
    made = furnaces * rate * 10.0 * sat
    assert stock(sim, "iron-plate") == pytest.approx(made, rel=1e-5)
    assert float(raw.working[0, spec.kind_index[kind]]) == pytest.approx(furnaces * sat)
    # boilers burn fuel worth exactly the electric energy generated
    joules = min(demand, cap_w) * 10.0
    assert 500 - stock(sim, "coal") == pytest.approx(joules / spec.fuel_value[spec.item_index["coal"]], rel=1e-4)
    assert float(raw.working[0, spec.kind_index["steam-engine"]]) == pytest.approx(min(demand, cap_w) / spec.generator_w[0])


def test_power_needs_generators_a_pump_and_fuel(spec):
    kind = "assembling-machine-1:iron-gear-wheel"
    k = spec.kind_index[kind]
    cases = [({"boiler": 1, "steam-engine": 2, "offshore-pump": 1}, 50, True), ({"boiler": 1, "steam-engine": 2}, 50, False),
             ({"boiler": 1, "offshore-pump": 1}, 50, False), ({"steam-engine": 2, "offshore-pump": 1}, 50, False),
             ({"boiler": 1, "steam-engine": 2, "offshore-pump": 1}, 0, False)]
    sim = make(spec, len(cases))
    for e, (plant, coal, _) in enumerate(cases):
        sim.set_state(e, stock={"iron-plate": 100, "coal": coal, "wood": 0}, machines={kind: 1, **plant})
    act(sim, "wait")
    raw = sim.raw()
    for e, (_, _, runs) in enumerate(cases):
        assert (stock(sim, "iron-gear-wheel", e) > 0) == runs, cases[e]
        assert float(raw.power_sat[e]) == (1.0 if runs else 0.0)
        assert float(raw.power_demand[e]) > 0  # an unpowered machine still asks for power
        assert (float(raw.power_cap[e]) > 0) == runs
        assert float(raw.working[e, k]) == (1.0 if runs else 0.0)


def test_fuel_priority_and_energy_accounting(spec):
    """Burner furnaces take coal, then solid fuel, then wood, for exactly the heat they use."""
    assert FUEL_PRIORITY == ("coal", "solid-fuel", "wood")
    kind = "stone-furnace:iron-plate"
    rate, _, _, burn = kw(spec, kind)
    val = {f: float(spec.fuel_value[spec.item_index[f]]) for f in FUEL_PRIORITY}
    have = {"coal": 5.0, "solid-fuel": 2.0, "wood": 10.0}
    sim = make(spec)
    sim.set_state(stock={"iron-ore": 5000, "iron-plate": 0, **have}, machines={kind: 10})
    cap = float(sim.codec.caps(sim.machines)[0, spec.item_index["iron-plate"]])
    steps = int(cap // (10 * rate * 10.0))  # stay below the plate cap, where the furnaces would stall
    assert steps >= 6
    left = dict(have)
    for step in range(1, steps + 1):
        act(sim, "wait")
        joules = 10 * burn * 10.0  # this step, if the fuel lasts
        total = sum(left[f] * val[f] for f in FUEL_PRIORITY)
        used = min(joules, total)
        for f in FUEL_PRIORITY:  # the reference: drain in priority order
            take = min(left[f] * val[f], used)
            left[f] -= take / val[f]
            used -= take
        for f in FUEL_PRIORITY:
            assert stock(sim, f) == pytest.approx(left[f], abs=2e-4), (step, f)
    assert left["coal"] == 0 and left["solid-fuel"] == 0 and 0 < left["wood"] < 10  # all three were used, in order
    raw = sim.raw()
    burnt = sum(counter(raw.consumed, spec, f) * val[f] for f in FUEL_PRIORITY)
    plates = counter(raw.produced, spec, "iron-plate")
    assert burnt == pytest.approx(plates / rate * burn, rel=1e-4)  # heat = machine-seconds worked x burner power


def test_burners_stop_without_fuel_and_scale_with_a_partial_supply(spec):
    kind = "stone-furnace:iron-plate"
    rate, _, _, burn = kw(spec, kind)
    coal_j = float(spec.fuel_value[spec.item_index["coal"]])
    sim = make(spec, 2)
    sim.set_state(stock={"iron-ore": 5000, "iron-plate": 0, "wood": 0, "coal": 0}, machines={kind: 4})
    half = 4 * burn * 5.0 / 2 / coal_j  # fuel for half of one 5 s sub-step
    sim.set_state(1, stock={"coal": half})
    act(sim, "wait")
    assert stock(sim, "iron-plate", 0) == 0 and float(sim.raw().working[0, spec.kind_index[kind]]) == 0
    assert stock(sim, "iron-plate", 1) == pytest.approx(4 * rate * 5.0 / 2, rel=1e-4) and stock(sim, "coal", 1) == pytest.approx(0, abs=1e-5)


def test_burners_are_served_before_crafters_that_eat_fuel(spec):
    """Coal is both boiler fuel and a plastic ingredient: the power plant must not be starved by its own customers."""
    kind = "chemical-plant:plastic-bar"
    k = spec.kind_index[kind]
    sim = make(spec)
    sim.set_state(stock={"coal": 3, "wood": 0, "petroleum-gas": 9000}, machines={kind: 4, "boiler": 1, "steam-engine": 2, "offshore-pump": 1},
                  techs=all_techs(spec))
    rate, elec, drain, _ = kw(spec, kind)
    coal_j = float(spec.fuel_value[spec.item_index["coal"]])
    per_coal = spec.kind_out[k, spec.item_index["plastic-bar"]] / spec.kind_in[k, spec.item_index["coal"]]
    # sub-step 1: the fuel for 5 s of full power is set aside, the plants share the rest of the coal
    held = 4 * (elec + drain) * 5.0 / coal_j
    wanted = 4 * rate * spec.kind_in[k, spec.item_index["coal"]] * 5.0
    assert 0 < held < 3 < held + wanted
    activity = (3 - held) / wanted
    burnt1 = 4 * (drain + activity * elec) * 5.0 / coal_j
    # sub-step 2: less than the reserve is left, so the plants get nothing and only the idle drain is burnt
    burnt2 = 4 * drain * 5.0 / coal_j
    act(sim, "wait")
    raw = sim.raw()
    assert stock(sim, "plastic-bar") == pytest.approx((3 - held) * per_coal, rel=1e-4)
    assert stock(sim, "coal") == pytest.approx(held - burnt1 - burnt2, abs=1e-4)
    assert counter(raw.consumed, spec, "coal") == pytest.approx(3 - stock(sim, "coal"), abs=1e-4)
    assert float(raw.power_sat) == 1.0  # the power plant was never starved by its own customers


def test_the_fuel_set_aside_for_the_power_plant_covers_the_labs_too(spec):
    """As the test above, with labs at work: what they draw is part of the power the boilers may have to make, so the coal set aside
    before the plastic plants are served covers it (a reservation without the labs would hand the plants more coal)."""
    kind, labs, tech = "chemical-plant:plastic-bar", 5, "automation"
    k = spec.kind_index[kind]
    sim = make(spec)
    sim.set_state(stock={"coal": 3, "wood": 0, "petroleum-gas": 9000, "automation-science-pack": 50},
                  machines={kind: 4, "lab": labs, "boiler": 1, "steam-engine": 2, "offshore-pump": 1}, techs=[t for t in all_techs(spec) if t != tech])
    rate, elec, drain, _ = kw(spec, kind)
    _, lab_elec, lab_drain, _ = kw(spec, "lab")
    coal_j = float(spec.fuel_value[spec.item_index["coal"]])
    per_coal = spec.kind_out[k, spec.item_index["plastic-bar"]] / spec.kind_in[k, spec.item_index["coal"]]
    lab_w = labs * (lab_elec + lab_drain)
    held = (4 * (elec + drain) + lab_w) * 5.0 / coal_j  # the fuel for 5 s of full power, labs included
    without_labs = 4 * (elec + drain) * 5.0 / coal_j
    wanted = 4 * rate * spec.kind_in[k, spec.item_index["coal"]] * 5.0
    assert 0 < held < 3 < held + wanted and held > 1.2 * without_labs
    activity = (3 - held) / wanted
    burnt1 = (4 * (drain + activity * elec) + lab_w) * 5.0 / coal_j
    assert held - burnt1 < held  # sub-step 2: less than the reserve is left, the plants get nothing
    act(sim, "research", tech)
    sim.set_state(stock={"coal": 3, "plastic-bar": 0})  # (the RESEARCH decision took game time too: start the measured step afresh)
    before = stock(sim, "coal")
    act(sim, "wait")
    raw = sim.raw()
    assert float(raw.working[0, spec.kind_index["lab"]]) == pytest.approx(labs)  # the labs ran for the whole step
    assert stock(sim, "plastic-bar") == pytest.approx((before - held) * per_coal, rel=2e-3)
    assert float(raw.power_sat) == 1.0


def test_offshore_pump_and_pumpjack_yield(spec, codec):
    sim = make(spec, oil_depletion=False)  # a fresh well's output, exactly (the depletion has its own tests)
    wells = float(sim.slots[0, RESOURCES.index("crude-oil")])
    assert float(sim.raw().ore[0, RESOURCES.index("crude-oil")]) == pytest.approx(wells * float(sim.oil_yield[0]))
    sim.set_state(oil_yield=1.7)
    sim.set_state(stock={"coal": 500}, machines={"pumpjack:crude-oil": 3, "offshore-pump": 1, "boiler": 1, "steam-engine": 2}, techs=all_techs(spec))
    raw0 = sim.raw()
    assert float(raw0.ore[0, RESOURCES.index("crude-oil")]) == pytest.approx(wells * 1.7)
    assert float(raw0.spots_free[0, RESOURCES.index("crude-oil")]) == wells - 3
    act(sim, "build", "stone-furnace:iron-plate")  # 2 s
    k, pump = spec.kind_index["pumpjack:crude-oil"], spec.kind_index["offshore-pump"]
    per_s = spec.kind_rate[k] * spec.kind_out[k, spec.item_index["crude-oil"]] * 1.7  # 10 x yield crude oil per cycle
    assert stock(sim, "crude-oil") == pytest.approx(3 * per_s * 2.0, rel=1e-5)
    water_s = spec.kind_rate[pump] * spec.kind_out[pump, spec.item_index["water"]]
    assert stock(sim, "water") == pytest.approx(water_s * 2.0)
    act(sim, "wait_long")
    assert stock(sim, "water") == pytest.approx(float(codec.caps(sim.machines)[0, spec.item_index["water"]]))  # up to the cap
    assert float(sim.raw().ore[0, RESOURCES.index("crude-oil")]) == pytest.approx(wells * 1.7)  # constant yield


# ----------------------------------------------------------------------------- oil well depletion (SimConfig.oil_depletion)
def well_law(spec, y0, hours):
    """Closed form of the law measured in the game (docs/SIM.md section 6), from the game data alone: an hour of pumping takes
    k x min(yield, 1), k = infinite_depletion_amount x cycles per second x 3600 / normal (0.12), down to max(minimum / normal,
    y0 x minimum / normal).  Linear above 100 %, exponential below."""
    r = spec.gd.resources["crude-oil"]
    k = r.infinite_depletion_amount * float(spec.kind_rate[spec.kind_index["pumpjack:crude-oil"]]) * 3600.0 / r.normal
    t1 = max(0.0, (y0 - 1.0) / k)  # hours until the well is down to 100 %
    y = y0 - k * hours if hours <= t1 else min(y0, 1.0) * math.exp(-k * (hours - t1))
    return max(r.minimum / r.normal * max(1.0, y0), y)


def drain_and_wait(sim, hours):
    """Let the pumpjacks work at full speed for ``hours``: the crude oil is taken out before every step, as a consumer would."""
    end = float(sim.raw().t[0]) + hours * 3600.0
    while float(sim.raw().t[0]) < end - 1e-6:
        sim.set_state(stock={"crude-oil": 0.0, "coal": 1e4})
        act(sim, "wait_long")


def test_oil_depletion_follows_the_law_measured_in_the_game(spec):
    oil = RESOURCES.index("crude-oil")
    sim = make(spec, oil_depletion=True)
    y0 = [2.0, 1.2, 0.7, 0.3, 0.22]
    sim.set_state(techs=all_techs(spec), wells=y0, machines={"pumpjack:crude-oil": len(y0), **POWER})
    for _ in range(3):
        drain_and_wait(sim, 2.0)
        h = float(sim.raw().t[0]) / 3600.0
        assert sim.well_y[0, :len(y0)].tolist() == pytest.approx([well_law(spec, y, h) for y in y0], abs=2e-3)
    assert sim.well_y[0, 3:5].tolist() == pytest.approx([0.2, 0.2])  # the two small wells are at the floor
    assert float(sim.raw().ore[0, oil]) == pytest.approx(float(sim.well_y[0].sum()))  # what the agent sees: the summed yield


def test_oil_depletion_takes_from_the_wells_under_pumpjacks_and_a_new_pumpjack_gets_a_fresh_well(spec):
    oil, k = RESOURCES.index("crude-oil"), spec.kind_index["pumpjack:crude-oil"]
    sim = make(spec, oil_depletion=True)
    sim.set_state(techs=all_techs(spec), wells=[1.5] * 4, machines={"pumpjack:crude-oil": 2, **POWER})
    drain_and_wait(sim, 1.0)
    y = sim.well_y[0, :4].tolist()
    assert y[:2] == pytest.approx([well_law(spec, 1.5, float(sim.raw().t[0]) / 3600.0)] * 2, abs=1e-3) and y[2:] == [1.5, 1.5]
    assert float(sim.raw().ore[0, oil]) == pytest.approx(sum(y))
    # a third pumpjack stands on the third well: the oil of the next step comes from two pumped wells and a fresh one
    sim.set_state(machines={"pumpjack:crude-oil": 3}, stock={"crude-oil": 0.0, "coal": 1e4})
    t0 = float(sim.raw().t[0])
    act(sim, "wait")
    per_s = float(spec.kind_rate[k] * spec.kind_out[k, spec.item_index["crude-oil"]])  # crude oil per second at 100 %
    assert stock(sim, "crude-oil") == pytest.approx(per_s * (y[0] + y[1] + 1.5) * (float(sim.raw().t[0]) - t0), rel=1e-3)


def test_oil_depletion_follows_the_oil_pumped_and_stops_with_the_pumpjacks(spec, codec):
    """No power, no depletion; with power and nowhere for the oil to go, the pumpjacks stop at the cap and so does the depletion: what
    the wells lost is what was pumped, at infinite_depletion_amount per cycle of products x yield."""
    r = spec.gd.resources["crude-oil"]
    k = spec.kind_index["pumpjack:crude-oil"]
    sim = make(spec, oil_depletion=True)
    sim.set_state(wells=[1.5, 1.5], machines={"pumpjack:crude-oil": 2})
    act(sim, "wait_long", n=10)
    assert sim.well_y[0, :2].tolist() == [1.5, 1.5]
    sim.set_state(techs=all_techs(spec), machines={"pumpjack:crude-oil": 2, **POWER}, stock={"coal": 1e4})
    act(sim, "wait_long", n=60)
    pumped = counter(sim.produced, spec, "crude-oil")
    assert pumped == pytest.approx(float(codec.caps(sim.machines)[0, spec.item_index["crude-oil"]]), rel=1e-3)  # stalled at the cap
    lost = 3.0 - float(sim.well_y[0, :2].sum())
    y_mean = 1.5 - lost / 4.0  # both wells fell linearly (above 100 %) from 1.5 to 1.5 - lost / 2
    per_unit = r.infinite_depletion_amount / r.normal / (float(spec.kind_out[k, spec.item_index["crude-oil"]]) * y_mean)
    assert lost == pytest.approx(pumped * per_unit, rel=1e-3)


def test_oil_depletion_is_on_by_default_and_a_reset_makes_the_wells_fresh(spec):
    oil = RESOURCES.index("crude-oil")
    assert SimConfig().oil_depletion is True  # issue 60
    assert not make(spec, oil_depletion=False).deplete and not hasattr(make(spec, oil_depletion=False), "well_y")
    sim = FactorySim(spec, 4, "cpu", SimConfig(oil_depletion=True), seed=3)  # randomised episodes
    sim.reset()
    fmin = spec.gd.resources["crude-oil"].minimum / spec.gd.resources["crude-oil"].normal

    def fresh(e):
        n, y = int(sim.slots[e, oil]), float(sim.oil_yield[e])
        assert sim.well_y[e, :n].tolist() == pytest.approx([y] * n) and not sim.well_y[e, n:].any()
        assert float(sim.well_floor[e, 0]) == pytest.approx(fmin * max(1.0, y))
        assert float(sim.raw().ore[e, oil]) == pytest.approx(n * y)

    for e in range(4):
        fresh(e)
    sim.set_state(techs=all_techs(spec), machines={"pumpjack:crude-oil": 2, **POWER})
    drain_and_wait(sim, 1.0)
    assert bool((sim.well_y[:, 0] < sim.oil_yield - 0.1).all())
    sim.reset(torch.tensor([0]))
    fresh(0)
    assert float(sim.well_y[1, 0]) < float(sim.oil_yield[1]) - 0.1  # the other episodes go on
    with pytest.raises(ValueError, match="at most"):
        sim.set_state(0, wells=[1.0] * (sim.W + 1))


def test_train_macro_passes_oil_depletion_to_the_simulator():
    from factorio_rl.train_macro import build_env

    env = build_env({"backend": "sim", "num_envs": 2, "sim_cfg": {"oil_depletion": True}}, 2, torch.device("cpu"), 0)
    assert env.backend.deplete
    env.close()


# ----------------------------------------------------------------------------- research
def lab_seconds(spec, tech):
    ti = spec.techs.index(tech)
    return float(spec.tech_cost[ti] * spec.tech_time[ti])


@pytest.mark.parametrize("labs,bonus_techs", [(1, []), (2, []), (1, ["research-speed-1"]), (3, ["research-speed-1", "research-speed-2"])])
def test_research_takes_the_analytic_time(spec, labs, bonus_techs):
    tech = "automation"
    ti = spec.techs.index(tech)
    pack = spec.item_index["automation-science-pack"]
    assert spec.tech_packs[ti, pack] == 1 and spec.tech_packs[ti].sum() == 1
    speed = labs * float(spec.lab_speed[0]) * (1.0 + sum(float(spec.tech_lab_speed[spec.techs.index(b)]) for b in bonus_techs))
    seconds = lab_seconds(spec, tech) / speed
    sim = make(spec)
    sim.set_state(stock={"automation-science-pack": 50, "coal": 50}, machines={"lab": labs, **POWER},
                  techs=["electronics", "steam-power", "automation-science-pack", *bonus_techs])
    act(sim, "research", tech)
    assert int(sim.raw().research_cur) == ti
    done_at = None
    for _ in range(40):
        raw = sim.raw()
        t = float(raw.t)
        if bool(raw.tech_done[0, ti]):
            done_at = t
            break
        assert float(raw.research_frac) == pytest.approx(min(1.0, t / seconds), abs=1e-4)
        assert float(raw.working[0, spec.kind_index["lab"]]) == pytest.approx(labs)
        assert float(raw.power_demand) == pytest.approx(labs * spec.kind_elec_w[spec.kind_index["lab"]])
        act(sim, "craft", "iron-gear-wheel", check=False) if t + 0.5 >= seconds - 1e-6 > t else act(sim, "wait" if seconds - t > 10 else "build", None if seconds - t > 10 else "stone-furnace:iron-plate", check=False)
    # finished at the first decision point at or after the analytic time (decisions here are 0.5-10 s apart)
    assert done_at is not None and seconds - 1e-3 <= done_at <= seconds + 2.0, (done_at, seconds)
    raw = sim.raw()
    assert int(raw.research_cur) == -1 and float(raw.research_frac) == 0.0
    assert counter(raw.consumed, spec, "automation-science-pack") == pytest.approx(spec.tech_cost[ti])
    assert stock(sim, "automation-science-pack") == pytest.approx(50 - spec.tech_cost[ti], abs=1e-3)
    # labs idle afterwards: no more packs, no more power
    act(sim, "wait")
    assert stock(sim, "automation-science-pack") == pytest.approx(50 - spec.tech_cost[ti], abs=1e-3)
    assert float(sim.raw().power_demand) == 0.0


def test_research_is_limited_by_packs_and_power(spec):
    tech = "logistic-science-pack"
    ti = spec.techs.index(tech)
    sim = make(spec, 3)
    sim.set_state(stock={"automation-science-pack": 0, "coal": 50}, machines={"lab": 2, **POWER}, techs=["electronics", "steam-power", "automation-science-pack"])
    sim.set_state(0, stock={"automation-science-pack": 30})  # 30 of the 75 packs
    sim.set_state(1, stock={"automation-science-pack": 500}, machines={"boiler": 0})  # no electricity
    sim.set_state(2, stock={"automation-science-pack": 500})
    act(sim, "research", tech)
    act(sim, "wait_long", n=4)
    raw = sim.raw()
    cost = float(spec.tech_cost[ti])
    assert float(raw.research_frac[0]) == pytest.approx(30 / cost, abs=1e-4) and stock(sim, "automation-science-pack", 0) == pytest.approx(0, abs=1e-4)
    assert float(raw.working[0, spec.kind_index["lab"]]) == 0.0  # starved of packs
    assert float(raw.research_frac[1]) == 0.0 and stock(sim, "automation-science-pack", 1) == 500
    assert bool(raw.tech_done[2, ti]) and not raw.tech_done[:2, ti].any()
    assert stock(sim, "automation-science-pack", 2) == pytest.approx(500 - cost, abs=1e-3)
    # one research at a time: the mask offers no RESEARCH while one is running
    mask = sim.codec.action_mask(raw)
    assert not mask[0, spec.research_slice].any() and mask[2, spec.research_slice].any()


def test_trigger_technologies_complete_by_themselves(spec):
    trig = {spec.techs[t]: (spec.items[spec.tech_trigger_item[t]], float(spec.tech_trigger_count[t]))
            for t in range(spec.n_techs) if spec.tech_trigger_item[t] >= 0}
    assert set(trig) == {"electronics", "steam-power", "automation-science-pack", "oil-processing"}
    done = lambda sim, e=0: {spec.techs[i] for i in torch.nonzero(sim.raw().tech_done[e]).flatten().tolist()}
    # plates out of burner furnaces
    sim = make(spec)
    sim.set_state(stock={"iron-ore": 500, "copper-ore": 500, "coal": 50, "iron-plate": 0},
                  machines={"stone-furnace:iron-plate": 4, "stone-furnace:copper-plate": 1})
    rate = spec.kind_rate[spec.kind_index["stone-furnace:iron-plate"]]
    t_iron = trig["steam-power"][1] / (4 * rate)
    t_copper = trig["electronics"][1] / rate
    for _ in range(12):
        act(sim, "wait")
        t = float(sim.raw().t)
        assert ("steam-power" in done(sim)) == (t >= t_iron - 1e-6), t
        assert ("electronics" in done(sim)) == (t >= t_copper - 1e-6), t
    assert "automation-science-pack" not in done(sim)  # needs a lab to be crafted
    # the hand-crafted lab completes the chain (prerequisites: both of the above)
    sim.set_state(stock={"iron-plate": 100, "copper-plate": 100})
    act(sim, "craft", "lab")
    assert "automation-science-pack" not in done(sim)
    while int(sim.raw().queue_len) > 0:
        act(sim, "wait")
    assert "automation-science-pack" in done(sim)
    # a trigger never fires before its prerequisites, and oil-processing fires on the first crude oil
    sim = make(spec, 2)
    sim.set_state(stock={"coal": 50}, machines={"pumpjack:crude-oil": 1, **POWER})
    sim.set_state(1, techs=[t for t in spec.techs[:spec.techs.index("oil-processing")]])
    act(sim, "wait")
    assert stock(sim, "crude-oil", 0) > 0 and "oil-processing" not in done(sim, 0)
    assert "oil-processing" in done(sim, 1)
    sim = make(spec)  # a chain of two triggers resolves within one step
    sim.set_state(produced={"iron-plate": 60, "copper-plate": 20, "lab": 1})
    act(sim, "wait")
    assert {"electronics", "steam-power", "automation-science-pack"} <= done(sim)


# ----------------------------------------------------------------------------- hand crafting
def test_hand_craft_queue_follows_the_codec_plan(spec, codec):
    sim = make(spec)
    sim.set_state(stock={"iron-plate": 100, "copper-plate": 50}, techs=["electronics"])
    plans = []
    order = ["lab", "iron-gear-wheel", "electronic-circuit"]
    t_free = 0.0
    for name in order:  # queue three crafts back to back
        before = sim.whole_stock().clone()
        now = float(sim.raw().t)
        ok, consume, gain, seconds = codec.craft_execute(before, sim.tech_done, torch.tensor([spec.hand_index[name]]))
        assert bool(ok)
        act(sim, "craft", name)
        # the ingredients leave the stockpile at once, exactly as planned
        assert torch.allclose(sim.stock, before - consume)
        t_free = max(t_free, now) + float(seconds)  # FIFO, one craft at a time
        plans.append((name, gain[0].clone(), t_free))
    raw = sim.raw()
    assert int(raw.queue_len) == 3 and float(raw.queue_time) == pytest.approx(t_free - float(raw.t))
    assert plans[0][2] == pytest.approx(21.5) and plans[1][2] == pytest.approx(22.0)  # lab from plates: see test_spec
    delivered = set()
    for _ in range(80):
        act(sim, "craft", "iron-chest", check=False) if stock(sim, "iron-plate") >= 8 and int(sim.raw().queue_len) < CRAFT_QUEUE_MAX else act(sim, "build", "stone-furnace:iron-plate", check=False)
        raw = sim.raw()
        t = float(raw.t)
        for name, gain, finish in plans:
            got = counter(raw.produced, spec, name) >= float(gain[spec.item_index[name]]) - 1e-6
            assert got == (t >= finish - 1e-6), (name, t, finish)  # arrives exactly when the queue reaches it
            if got:
                delivered.add(name)
        if len(delivered) == len(plans):
            break
    assert delivered == set(order)
    assert counter(sim.raw().produced, spec, "lab") == 1


def test_hand_craft_returns_surplus_intermediates_and_respects_the_queue_limit(spec, codec):
    ix = spec.item_index
    sim = make(spec)
    sim.set_state(stock={"iron-plate": 2, "copper-plate": 2, "copper-cable": 0}, techs=["electronics"])
    act(sim, "craft", "electronic-circuit")  # 2 cable crafts -> 4 cables, 3 used, 1 comes back
    assert stock(sim, "copper-plate") == 0 and stock(sim, "iron-plate") == 1
    act(sim, "wait")
    assert stock(sim, "electronic-circuit") == 1 and stock(sim, "copper-cable") == 1
    raw = sim.raw()
    assert counter(raw.consumed, spec, "copper-plate") == 2 and counter(raw.produced, spec, "copper-cable") == 1
    # queue limit
    sim.set_state(stock={"iron-plate": 100})
    for i in range(CRAFT_QUEUE_MAX):
        assert bool(codec.action_mask(sim.raw())[0, spec.encode_action("craft", "iron-gear-wheel")])
        act(sim, "craft", "iron-chest")  # 0.5 s each, queued faster than crafted? no: one finishes per 0.5 s step
    sim.set_state(stock={"iron-plate": 400, "copper-plate": 400})
    for i in range(CRAFT_QUEUE_MAX):
        act(sim, "craft", "lab", check=False)
    raw = sim.raw()
    assert int(raw.queue_len) == CRAFT_QUEUE_MAX
    assert not codec.action_mask(raw)[0, spec.craft_slice].any()
    plates = stock(sim, "iron-plate")
    act(sim, "craft", "iron-gear-wheel", check=False)  # the simulator ignores it (and says so)
    assert not bool(sim.last_valid[0]) and int(sim.invalid_count[0]) == 1 and stock(sim, "iron-plate") == plates
    # a craft plans on whole items only: 1.9 plates are one plate
    sim = make(spec)
    sim.set_state(stock={"iron-plate": 1.9})
    assert float(sim.raw().stock[0, ix["iron-plate"]]) == 1.0
    assert not bool(codec.action_mask(sim.raw())[0, spec.encode_action("craft", "iron-gear-wheel")])


# ----------------------------------------------------------------------------- mining
def small_patch(spec, n=1, slots=4, slot_ore=60.0, share=0.5):
    """A tiny iron patch and everything needed to build drills on it."""
    sim = make(spec, n, slots={"default": (slots, slots)}, slot_ore={"default": (slot_ore, slot_ore)}, burner_share=(share, share))
    sim.set_state(stock={"coal": 500, "iron-ore": 0, "wooden-chest": 9, "small-electric-pole": 60, "burner-mining-drill": 4,
                         "electric-mining-drill": 4}, machines=POWER, techs=all_techs(spec))
    return sim


def test_a_drill_mines_only_the_ore_of_its_own_slot(spec, codec):
    """A burner drill stops after burner_share x slot_ore, an electric drill gets the whole slot; in both
    cases the rest of the patch stays in the ground and only a new drill (a new slot) can get at it."""
    r = RESOURCES.index("iron-ore")
    burner, electric = "burner-mining-drill:iron-ore", "electric-mining-drill:iron-ore"
    kb, ke = spec.kind_index[burner], spec.kind_index[electric]
    rb, re_ = float(spec.kind_rate[kb]), float(spec.kind_rate[ke])
    sim = small_patch(spec, 2)  # 4 slots x 60 ore, a burner drill reaches half of its slot
    assert sim.raw().ore[:, r].tolist() == [240.0, 240.0] and sim.raw().spots_free[:, r].tolist() == [4.0, 4.0]
    assert float(sim.reach().sum()) == 0  # no drill, nothing within reach
    a = torch.tensor([spec.encode_action("build", burner), spec.encode_action("build", electric)])
    sim.step(a)  # env 0: one burner drill, env 1: one electric drill; 2 s pass
    assert bool(sim.last_valid.all())
    assert float(sim.reach()[0, kb]) == pytest.approx(30.0 - 2 * rb) and float(sim.reach()[1, ke]) == pytest.approx(60.0 - 2 * re_)
    assert stock(sim, "iron-ore", 0) == pytest.approx(2 * rb) and stock(sim, "iron-ore", 1) == pytest.approx(2 * re_)
    t_burner, t_electric = 30.0 / rb, 60.0 / re_
    for _ in range(4):
        act(sim, "wait_long")
        raw = sim.raw()
        t = float(raw.t[0])
        assert stock(sim, "iron-ore", 0) == pytest.approx(min(t, t_burner) * rb, abs=1e-3)
        assert stock(sim, "iron-ore", 1) == pytest.approx(min(t, t_electric) * re_, abs=1e-3)
    assert t > max(t_burner, t_electric)
    # both kinds are idle although most of the ore is still in the ground
    assert raw.working[0, kb] == 0 and raw.working[1, ke] == 0
    assert raw.ore[:, r].tolist() == pytest.approx([240.0 - 30.0, 240.0 - 60.0], abs=1e-3)
    assert counter(raw.produced, spec, "iron-ore", 0) == pytest.approx(30.0, abs=1e-3)
    assert counter(raw.produced, spec, "iron-ore", 1) == pytest.approx(60.0, abs=1e-3)
    assert raw.spots_free[:, r].tolist() == [3.0, 3.0] and bool(raw.site_ok[:, [kb, ke]].all())
    assert bool(raw.mine_ok[:, MINE_TARGETS.index("iron-ore")].all())  # by hand the ground is always within reach
    # a second drill of the same kind brings the ore of another slot: the kind works again, for that much
    sim.step(a)
    act(sim, "wait")
    raw = sim.raw()
    assert float(raw.working[0, kb]) == pytest.approx(2.0) and float(raw.working[1, ke]) == pytest.approx(2.0)
    act(sim, "wait_long", n=3)
    raw = sim.raw()
    assert counter(raw.produced, spec, "iron-ore", 0) == pytest.approx(60.0, abs=1e-3)
    assert counter(raw.produced, spec, "iron-ore", 1) == pytest.approx(120.0, abs=1e-3)
    assert raw.working[0, kb] == 0 and raw.working[1, ke] == 0
    # the kinds do not share their reach: electric drills cannot mine what the burner drills left behind
    sim.step(torch.tensor([spec.encode_action("build", electric), spec.encode_action("build", burner)]))
    act(sim, "wait_long", n=4)
    raw = sim.raw()
    assert counter(raw.produced, spec, "iron-ore", 0) == pytest.approx(60.0 + 60.0, abs=1e-3)  # + one electric slot
    assert counter(raw.produced, spec, "iron-ore", 1) == pytest.approx(120.0 + 30.0, abs=1e-3)  # + half a slot
    assert raw.spots_free[:, r].tolist() == [1.0, 1.0]
    assert raw.ore[:, r].tolist() == pytest.approx([240.0 - 120.0, 240.0 - 150.0], abs=1e-3)  # stranded under the burner drills


def test_burner_and_electric_drills_share_the_slots(spec, codec):
    r = RESOURCES.index("stone")
    burner, electric = "burner-mining-drill:stone", "electric-mining-drill:stone"
    sim = small_patch(spec, slots=3)
    builds = [burner, electric, burner]
    for n, kind in enumerate(builds):
        assert float(sim.raw().spots_free[0, r]) == 3 - n
        act(sim, "build", kind)
    raw = sim.raw()
    assert float(raw.spots_free[0, r]) == 0
    for kind in (burner, electric):  # the patch is full for every drill type
        assert not bool(raw.site_ok[0, spec.kind_index[kind]])
        assert not bool(codec.action_mask(raw)[0, spec.encode_action("build", kind)])
    assert bool(raw.site_ok[0, spec.kind_index["electric-mining-drill:coal"]])  # other patches are not affected
    before = stock(sim, "burner-mining-drill")
    act(sim, "build", burner, check=False)
    assert not bool(sim.last_valid[0]) and float(sim.machines[0, spec.kind_index[burner]]) == 2 and stock(sim, "burner-mining-drill") == before
    # what the three drills can reach in total: two half slots and one whole slot of the three
    act(sim, "wait_long", n=6)
    raw = sim.raw()
    assert counter(raw.produced, spec, "stone") == pytest.approx(60.0 * (0.5 + 1.0 + 0.5), abs=1e-3)
    assert float(raw.ore[0, r]) == pytest.approx(3 * 60.0 - 120.0, abs=1e-3) and float(raw.working[0].sum()) < 1e-6


def test_ore_totals_are_conserved(spec):
    """Ore in the ground = slots x slot_ore - everything mined (by drills and by hand); the ore within reach
    of a kind = what its drills brought - what they mined; neither ever goes negative."""
    r = RESOURCES.index("iron-ore")
    burner, electric = "burner-mining-drill:iron-ore", "electric-mining-drill:iron-ore"
    kb, ke = spec.kind_index[burner], spec.kind_index[electric]
    sim = small_patch(spec, slots=3, slot_ore=40.0, share=0.25)
    seq = [("build", electric), ("mine", "iron-ore"), ("build", burner), ("wait", None), ("mine", "iron-ore"), ("build", electric),
           ("wait_long", None), ("mine", "iron-ore"), ("wait_long", None), ("wait_long", None)]
    brought = {kb: 0.0, ke: 0.0}
    hand = 0.0
    for verb, arg in seq:
        act(sim, verb, arg)
        if verb == "build":
            brought[spec.kind_index[arg]] += 40.0 * (0.25 if arg == burner else 1.0)
        hand += float(spec.mine_yield[MINE_TARGETS.index("iron-ore")]) if verb == "mine" else 0.0
        raw = sim.raw()
        mined = counter(raw.produced, spec, "iron-ore")
        assert float(raw.ore[0, r]) == pytest.approx(3 * 40.0 - mined, abs=1e-3)
        by_kind = {k: float(sim.S[0, sim.sCYC][k]) for k in (kb, ke)}  # (machine-seconds of the last step only)
        assert float(sim.reach()[0, kb]) >= 0 and float(sim.reach()[0, ke]) >= 0 and float(raw.ore[0, r]) >= 0
        assert stock(sim, "iron-ore") == pytest.approx(mined, abs=1e-3)
    # in the end: every drill emptied its slot, the hand took what it took, the rest is stranded
    assert float(sim.reach()[0, kb]) == pytest.approx(0, abs=1e-3) and float(sim.reach()[0, ke]) == pytest.approx(0, abs=1e-3)
    assert mined == pytest.approx(brought[kb] + brought[ke] + hand, abs=1e-3)
    assert float(raw.ore[0, r]) == pytest.approx(120.0 - 90.0 - hand, abs=1e-3)
    # hand mining can take ore that a drill was going to reach: the ground total is the hard limit
    sim = small_patch(spec, slots=1, slot_ore=12.0)
    act(sim, "build", electric)
    act(sim, "mine", "iron-ore")
    act(sim, "wait_long")
    raw = sim.raw()
    assert counter(raw.produced, spec, "iron-ore") == pytest.approx(12.0, abs=1e-3) and float(raw.ore[0, r]) == pytest.approx(0.0, abs=1e-3)
    assert not bool(raw.mine_ok[0, MINE_TARGETS.index("iron-ore")]) and not bool(raw.site_ok[0, ke])
    assert bool(raw.mine_ok[0, MINE_TARGETS.index("coal")]) and bool(raw.site_ok[0, spec.kind_index["electric-mining-drill:coal"]])


def test_drills_of_one_kind_share_their_reach_in_proportion(spec):
    """Two kinds on one resource: each mines from its own reach; the ground total limits both."""
    burner, electric = "burner-mining-drill:iron-ore", "electric-mining-drill:iron-ore"
    kb, ke = spec.kind_index[burner], spec.kind_index[electric]
    rb, re_ = float(spec.kind_rate[kb]), float(spec.kind_rate[ke])
    sim = make(spec)
    sim.set_state(stock={"coal": 500, "iron-ore": 0}, machines={burner: 2, electric: 2, **POWER}, techs=all_techs(spec))
    assert float(sim.reach()[0, ke]) == 2 * float(sim.slot_ore[0, 0]) and float(sim.reach()[0, kb]) == pytest.approx(2 * float(sim.slot_ore[0, 0] * sim.burner_share[0]))
    act(sim, "wait")
    assert stock(sim, "iron-ore") == pytest.approx((2 * rb + 2 * re_) * 10)
    # only 6 ore left in the ground although the drills could reach more: they share it in proportion to their speed
    sim.set_state(stock={"iron-ore": 0}, ore={"iron-ore": 6.0})
    act(sim, "wait")
    assert stock(sim, "iron-ore") == pytest.approx(6.0, abs=1e-4) and float(sim.raw().ore[0, 0]) == pytest.approx(0.0, abs=1e-4)
    assert sim.S[0, sim.sCYC][kb] * rb == pytest.approx(6.0 * 2 * rb / (2 * rb + 2 * re_), rel=1e-4)
    # set_state: the reach of a kind by name (calibration against a real map)
    sim.set_state(ore={"iron-ore": 500.0}, reach={electric: 7.0, burner: 0.0}, stock={"iron-ore": 0})
    act(sim, "wait_long")
    assert stock(sim, "iron-ore") == pytest.approx(7.0, abs=1e-4) and float(sim.raw().working[0, kb]) == 0


# ----------------------------------------------------------------------------- action costs
def test_mine_costs_equal_the_spec(spec):
    # small maps: the ground total is float32, exact to one ore only below 2^24 (16.8 M); the surveyed default maps hold up to 31 M
    sim = make(spec, len(MINE_TARGETS), **PRE_SURVEY_MAPS)
    ground0, wood0 = sim.ground.clone(), sim.S[:, sim.POOL0].clone()
    before = sim.stock.clone()
    a = torch.arange(spec.mine_slice.start, spec.mine_slice.stop)
    sim.step(a)
    raw = sim.raw()
    for e, target in enumerate(MINE_TARGETS):
        y = float(spec.mine_yield[e])
        item = spec.item_index[target]
        delta = sim.stock[e] - before[e]
        assert float(delta[item]) == y and float(delta.abs().sum()) == y, target
        assert float(raw.produced[e, item]) == y and float(raw.produced[e].sum()) == y
        if target in RESOURCES:
            r = RESOURCES.index(target)
            assert float(ground0[e, r] - sim.ground[e, r]) == y and float((ground0[e] - sim.ground[e]).sum()) == y
        else:
            assert float(wood0[e] - sim.S[e, sim.POOL0]) == y
    assert [float(spec.mine_yield[MINE_TARGETS.index(t)]) for t in ("iron-ore", "wood")] == [5.0, 36.0]
    # hand mining stops when less than one action's worth is left
    sim.set_state(ore={"coal": 4.0, "wood": 35.0})
    raw = sim.raw()
    assert not raw.mine_ok[:, MINE_TARGETS.index("coal")].any() and not raw.mine_ok[:, MINE_TARGETS.index("wood")].any()
    assert bool(raw.mine_ok[:, MINE_TARGETS.index("stone")].all())
    # and goes on while exactly one action's worth is left: that action takes the last of it
    sim.set_state(ore={"coal": 5.0, "wood": 36.0})
    raw = sim.raw()
    assert bool(raw.mine_ok[:, MINE_TARGETS.index("coal")].all()) and bool(raw.mine_ok[:, MINE_TARGETS.index("wood")].all())
    for target in ("coal", "wood"):
        had = stock(sim, target)
        act(sim, "mine", target)
        assert stock(sim, target) == had + float(spec.mine_yield[MINE_TARGETS.index(target)])
    assert float(sim.ground[0, RESOURCES.index("coal")]) == 0.0 and float(sim.S[0, sim.POOL0]) == 0.0
    assert not sim.raw().mine_ok[:, MINE_TARGETS.index("coal")].any() and not sim.raw().mine_ok[:, MINE_TARGETS.index("wood")].any()


def test_build_costs_equal_the_spec_for_every_kind(spec, codec):
    """One env per kind: BUILD takes 1 machine item (+ chest for drills, + pole_need poles), nothing else."""
    K = spec.n_kinds
    small, medium = (spec.item_index[p] for p in POLE_PRIORITY)
    wooden, iron = (spec.item_index[c] for c in CHEST_PRIORITY)
    for variant in ("first-choice", "fallback"):
        sim = make(spec, K)
        sim.set_state(techs=all_techs(spec), stock={n: 0.0 for n in spec.items})
        need = sim.raw().pole_need
        for k in range(K):
            sim.stock[k, spec.kind_item[k]] = 1
            if variant == "first-choice":  # enough of everything: the first type of each priority list is used
                sim.stock[k, [small, medium, wooden, iron]] = 100.0
            else:  # one small pole short / no wooden chest: the second type must be taken
                sim.stock[k, small], sim.stock[k, medium] = max(0.0, float(need[k, k]) - 1), 100.0
                sim.stock[k, iron] = 1.0
        raw0 = sim.raw()
        a = torch.arange(spec.build_slice.start, spec.build_slice.stop)
        assert bool(codec.action_mask(raw0).gather(1, a.unsqueeze(1)).all())
        before = sim.stock.clone()
        sim.step(a)
        assert bool(sim.last_valid.all())
        raw = sim.raw()
        assert torch.equal(raw.machines, torch.eye(K))
        spent = before - sim.stock
        water = spec.item_index["water"]
        for k, kind in enumerate(spec.kinds):
            exp = torch.zeros(spec.n_items)
            exp[spec.kind_item[k]] += 1
            poles = float(raw0.pole_need[k, k])
            if poles > 0:
                exp[small if variant == "first-choice" else medium] += poles
            if spec.kind_needs_chest[k]:
                exp[wooden if variant == "first-choice" else iron] += 1
            got = spent[k].clone()
            got[water] = 0  # the freshly built offshore pump already delivers
            assert torch.allclose(got, exp), (variant, kind.name)
            assert float(raw.consumed[k].sum()) == 0  # placing entities is not consumption
        # after the first electric machine on a patch the line exists: one pole from then on
        for k, kind in enumerate(spec.kinds):
            if spec.kind_is_electric[k] and spec.kind_res[k] >= 0:
                assert float(raw0.pole_need[k, k]) == float(sim.pole_len[k, spec.kind_res[k]]) > 1
                assert float(raw.pole_need[k, k]) == 1.0, kind.name
            elif spec.kind_is_electric[k]:
                assert float(raw0.pole_need[k, k]) == float(raw.pole_need[k, k]) == 1.0
            else:
                assert float(raw0.pole_need[k, k]) == float(raw.pole_need[k, k]) == 0.0
    # only one silo
    silo = spec.kinds[int(spec.silo_kinds[0])].name
    sim = make(spec)
    sim.set_state(techs=all_techs(spec), stock={"rocket-silo": 2, "small-electric-pole": 5})
    act(sim, "build", silo)
    assert not bool(codec.action_mask(sim.raw())[0, spec.encode_action("build", silo)])
    act(sim, "build", silo, check=False)
    assert not bool(sim.last_valid[0]) and stock(sim, "rocket-silo") == 1


def test_the_simulator_agrees_with_the_mask_on_what_is_missing(spec, codec):
    """Remove one prerequisite at a time: the mask forbids the BUILD and the simulator ignores it."""
    kind = "electric-mining-drill:iron-ore"
    k = spec.kind_index[kind]
    a = spec.encode_action("build", kind)
    full = {"electric-mining-drill": 1, "wooden-chest": 1, "small-electric-pole": 50}
    for missing in ("electric-mining-drill", "wooden-chest", "small-electric-pole", None):
        sim = make(spec)
        sim.set_state(stock={n: (0 if n == missing else v) for n, v in full.items()})
        if missing == "small-electric-pole":
            sim.set_state(stock={"small-electric-pole": float(sim.pole_len[0, 0]) - 1})
        ok = missing is None
        assert bool(codec.action_mask(sim.raw())[0, a]) == ok, missing
        act(sim, "build", kind, check=False)
        assert bool(sim.last_valid[0]) == ok and float(sim.machines[0, k]) == (1.0 if ok else 0.0), missing
        assert float(sim.raw().t) == spec.action_durations[a] / TICKS_PER_SECOND  # time passes either way
    # a recipe kind needs its technology: the start furnace cannot smelt steel before steel-processing
    kind = "stone-furnace:steel-plate"
    for techs, ok in (([], False), (["steel-processing"], True)):
        sim = make(spec)
        sim.set_state(techs=techs)
        assert bool(codec.action_mask(sim.raw())[0, spec.encode_action("build", kind)]) == ok
        act(sim, "build", kind, check=False)
        assert bool(sim.last_valid[0]) == ok and float(sim.machines[0, spec.kind_index[kind]]) == (1.0 if ok else 0.0)
    # RESEARCH needs a lab, a free slot and the prerequisites
    sim = make(spec, 4)
    sim.set_state(techs=["electronics", "steam-power", "automation-science-pack"])
    sim.set_state(slice(1, 4), machines={"lab": 1})
    sim.set_state(2, research="logistics")
    a = torch.tensor([spec.encode_action("research", t) for t in ("automation", "automation", "automation", "automation-2")])
    assert codec.action_mask(sim.raw()).gather(1, a.unsqueeze(1))[:, 0].tolist() == [False, True, False, False]
    sim.step(a)
    assert sim.last_valid.tolist() == [False, True, False, False]
    assert sim.raw().research_cur.tolist() == [-1, spec.techs.index("automation"), spec.techs.index("logistics"), -1]


# ----------------------------------------------------------------------------- rocket
def test_silo_builds_the_rocket_and_launch_wins(spec, codec):
    silo = spec.kinds[int(spec.silo_kinds[0])].name
    k = spec.kind_index[silo]
    need = spec.rocket_parts_required
    ing = {spec.items[i]: float(spec.kind_in[k, i]) for i in np.nonzero(spec.kind_in[k])[0]}
    sim = make(spec)
    sim.set_state(stock={"coal": 500, **{n: v * need + 30 for n, v in ing.items()}}, machines={silo: 1, **POWER}, techs=all_techs(spec))
    sim.C[:, sim.cCAP]  # (caps do not limit ingredients, only products)
    rate = float(spec.kind_rate[k])
    act(sim, "wait")
    raw = sim.raw()
    assert float(raw.rocket_parts) == pytest.approx(rate * 10) and not bool(raw.rocket_ready)
    assert not bool(codec.action_mask(raw)[0, spec.A_LAUNCH])
    for n, v in ing.items():
        assert stock(sim, n) == pytest.approx(v * need + 30 - v * rate * 10), n
    t_done = need / rate
    while not bool(sim.raw().rocket_ready):
        assert float(sim.raw().t) < t_done + 1e-6
        act(sim, "wait")
    raw = sim.raw()
    assert float(raw.t) == pytest.approx(math.ceil(t_done / 10) * 10) and float(raw.rocket_parts) == pytest.approx(need)
    act(sim, "wait_long")  # the silo stops at the full rocket
    for n in ing:
        assert stock(sim, n) == pytest.approx(30, abs=1e-2), n
    assert float(sim.raw().working[0, k]) == 0
    # through the wrapper: LAUNCH is offered, takes its duration, terminates the episode
    env = MacroVecEnv(sim, codec, EnvConfig())
    env._raw, env._state = sim.raw(), codec.init_state(sim.raw())
    env._observe()
    assert bool(env.mask[0, spec.A_LAUNCH])
    t0 = float(sim.raw().t)
    obs, mask, reward, done, info = env.step(torch.tensor([spec.A_LAUNCH]))
    assert bool(done[0]) and bool(info["terminated"][0]) and info["episodes"][0]["launched"]
    assert info["episodes"][0]["game_hours"] * 3600 == pytest.approx(t0 + spec.action_durations[spec.A_LAUNCH] / TICKS_PER_SECOND)
    assert float(reward[0]) == pytest.approx(codec.rw.launch, abs=1.0)
    assert float(env.raw.t[0]) == 0.0 and not bool(env.raw.launched[0])  # auto-reset
    # LAUNCH without a rocket is rejected
    sim2 = make(spec)
    act(sim2, "launch", check=False)
    assert not bool(sim2.last_valid[0]) and not bool(sim2.raw().launched[0])


# ----------------------------------------------------------------------------- batch semantics
def rich_state(sim, spec, seed=0):
    """A mid-game state in which every action type is reachable: all technologies but a few, stock of everything."""
    g = np.random.default_rng(seed)
    for e in range(sim.num_envs):
        techs = [t for t in spec.techs if g.random() < 0.9]
        sim.set_state(e, stock={n: float(g.integers(0, 80)) for n in spec.items}, techs=techs,
                      machines={k.name: int(g.integers(0, 3)) for k in spec.kinds if k.role != "silo"})
    sim.set_state(stock={"coal": 300.0})


def fuzz(env, sim, spec, steps, seed, per_step=None):
    g = torch.Generator().manual_seed(seed)
    obs, mask = env._observe() if env._raw is not None else env.reset()
    types = torch.zeros(6, dtype=torch.long)
    for i in range(steps):
        assert bool(mask[:, spec.A_WAIT].all()) and bool(mask[:, spec.A_WAIT_LONG].all())
        a = torch.multinomial(mask.float().cpu(), 1, generator=g)[:, 0].to(sim.device)
        types += torch.bincount(sim.act_type[a].cpu(), minlength=6)
        t0, prod0, cons0 = env.raw.t.clone(), env.raw.produced.clone(), env.raw.consumed.clone()
        obs, mask, reward, done, info = env.step(a)
        assert bool(sim.last_valid.all()), [spec.describe_action(int(x)) for x in a[~sim.last_valid]]  # mask => sim precondition
        assert bool(torch.isfinite(obs).all()) and bool(torch.isfinite(reward).all()) and bool(torch.isfinite(sim.S).all())
        assert float(sim.S.min()) >= 0.0
        raw = env.raw
        assert float(raw.stock.min()) >= 0 and float(raw.ore.min()) >= 0 and float(raw.spots_free.min()) >= 0
        assert float(raw.power_sat.min()) >= 0 and float(raw.power_sat.max()) <= 1
        assert bool((raw.working >= 0).all()) and bool((raw.working <= raw.machines + 1e-4).all())
        assert bool((raw.research_frac >= 0).all()) and bool((raw.research_frac <= 1).all())
        assert bool((raw.queue_len >= 0).all()) and bool((raw.queue_len <= CRAFT_QUEUE_MAX).all()) and float(raw.queue_time.min()) >= 0
        assert bool((raw.stock == torch.where(sim.is_fluid, raw.stock, raw.stock.floor())).all())  # whole items
        live = ~done
        dt = sim.codec.action_ticks[a].float() / TICKS_PER_SECOND
        assert torch.allclose((raw.t - t0)[live], dt[live])  # each env advanced by its own action's duration
        assert bool((raw.produced >= prod0 - 1e-3)[live].all()) and bool((raw.consumed >= cons0 - 1e-3)[live].all())
        if per_step is not None:
            per_step(i, a, done)
    return types


def test_fuzz_random_valid_actions_from_the_start(spec, codec):
    sim = make(spec, 48, seed=11, cfg=SimConfig())
    env = MacroVecEnv(sim, codec, EnvConfig(max_steps=150))  # short episodes: auto-resets are part of the fuzz
    resets = []
    fuzz(env, sim, spec, 400, seed=5, per_step=lambda i, a, done: resets.append(int(done.sum())))
    assert sum(resets) >= 48 and int(sim.invalid_count.sum()) == 0


def test_fuzz_random_valid_actions_in_a_rich_state(spec, codec):
    sim = make(spec, 48, seed=12, cfg=SimConfig())
    rich_state(sim, spec, seed=1)
    sim.set_state(slice(0, 8), rocket_parts=99.5, machines={spec.kinds[int(spec.silo_kinds[0])].name: 1})
    env = MacroVecEnv(sim, codec, EnvConfig(max_steps=10**9, max_game_seconds=1e12))
    env._raw = sim.raw()
    env._state = codec.init_state(env._raw)
    launches = []
    types = fuzz(env, sim, spec, 500, seed=6, per_step=lambda i, a, done: launches.append(int((a == spec.A_LAUNCH).sum())))
    assert bool((types > 0).all()), types  # wait, mine, craft, build, research and launch all happened
    assert sum(launches) >= 1 and int(sim.invalid_count.sum()) == 0


def test_reset_only_touches_the_given_envs(spec):
    sim = make(spec, 6, seed=4, cfg=SimConfig())
    rich_state(sim, spec, seed=2)
    g = torch.Generator().manual_seed(0)
    for _ in range(30):
        sim.step(torch.multinomial(sim.codec.action_mask(sim.raw()).float(), 1, generator=g)[:, 0])
    names = ["S", "QF", "QG", "machines", "produced", "consumed", "tech_done", "research_cur", "tick", "launched", "electrified",
             "slots", "slot_ore", "burner_share", "pole_len", "oil_yield", "ratemod", "working", "p_demand", "p_sat"]
    names += ["well_y", "well_floor"] if sim.deplete else []  # the wells' yields (oil_depletion, the default since issue 60)
    before = {n: getattr(sim, n).clone() for n in names}
    raw_before = sim.raw()
    ids = torch.tensor([1, 4])
    keep = torch.tensor([0, 2, 3, 5])
    sim.reset(ids)
    for n in names:
        assert torch.equal(getattr(sim, n)[keep], before[n][keep]), n
    raw = sim.raw()
    for f in vars(raw):
        assert torch.equal(getattr(raw, f)[keep], getattr(raw_before, f)[keep]), f
    fresh = make(spec, 1).raw()
    for f in ("t", "stock", "produced", "consumed", "machines", "working", "tech_done", "research_cur", "research_frac",
              "queue_len", "queue_time", "power_cap", "power_demand", "power_sat", "rocket_parts", "rocket_ready", "launched"):
        assert torch.equal(getattr(raw, f)[ids], getattr(fresh, f).expand(2, *getattr(fresh, f).shape[1:])), f
    assert not torch.equal(sim.ground[ids], before["S"][ids][:, sim.G0:sim.G0 + 5])  # a new map was drawn
    sim.reset(torch.tensor([], dtype=torch.long))  # no-op
    assert torch.equal(sim.S[keep], before["S"][keep])
    # stepping after a partial reset keeps the old envs on their trajectory: compare with an untouched twin
    twin = make(spec, 6, seed=4, cfg=SimConfig())
    for n in names:
        getattr(twin, n).copy_(before[n])
    a = torch.full((6,), spec.A_WAIT_LONG)
    sim.step(a)
    twin.step(a)
    assert torch.equal(sim.S[keep], twin.S[keep]) and torch.equal(sim.working[keep], twin.working[keep])


def test_oil_fields_give_the_first_pumpjack_of_every_field_a_pole_line_of_its_own(spec, codec):
    """SimConfig.oil_fields (scripts/pole_survey.py): on real maps the wells lie in several fields.  The default is one field (every
    pumpjack after the first costs one pole, as before); with the surveyed mix the wells are split among 1 to 4 fields and the first
    pumpjack of each takes that field's line.  A policy that never met a second line stops at one or two pumpjacks in the real game."""
    from factorio_rl.sim.factory_sim import SURVEYED_OIL_FIELDS

    k, oil = spec.kind_index["pumpjack:crude-oil"], RESOURCES.index("crude-oil")
    pole = spec.item_index["small-electric-pole"]

    def needs(sim, env):
        out = []
        for _ in range(int(sim.slots[env, oil])):
            out.append(int(sim._pole_need()[env, k]))
            sim.machines[env, k] += 1
            sim.electrified[env, oil] = True  # (as a BUILD does)
        return out

    # the default: one field, and nothing else is drawn (the same map as before for the same seed)
    one, explicit = make(spec, 64, seed=3, cfg=SimConfig()), make(spec, 64, seed=3, cfg=SimConfig(oil_fields=(1.0,)))
    assert torch.equal(one.S, explicit.S) and torch.equal(one.pole_len, explicit.pole_len)
    assert needs(one, 0) == [int(one.pole_len[0, oil])] + [1] * (int(one.slots[0, oil]) - 1)
    # the surveyed mix
    cfg = SimConfig(oil_fields=SURVEYED_OIL_FIELDS)
    sim = make(spec, 4096, seed=1, cfg=cfg)
    wells = sim.slots[:, oil]
    fields = (sim.oil_cum < wells.unsqueeze(1)).sum(1) + 1
    for n, p in enumerate(SURVEYED_OIL_FIELDS, 1):
        assert float((fields == n).float().mean()) == pytest.approx(p, abs=0.03)
    # the mix until issue 37 (measured with min_wells 3) is still a config: the runs trained with it carry it in their run.json
    before = (0.35, 0.46, 0.17, 0.02)
    old = make(spec, 4096, seed=1, cfg=SimConfig(oil_fields=before))
    old_fields = (old.oil_cum < old.slots[:, oil].unsqueeze(1)).sum(1) + 1
    for n, p in enumerate(before, 1):
        assert float((old_fields == n).float().mean()) == pytest.approx(p, abs=0.03)
    assert SURVEYED_OIL_FIELDS != before and float((fields >= 3).float().mean()) > 2 * float((old_fields >= 3).float().mean())  # more maps with a third field
    assert bool((sim.oil_cum[:, 0] >= 1).all()) and bool((sim.oil_cum[:, 1:] >= sim.oil_cum[:, :-1]).all()) and bool((sim.oil_cum[:, -1] == wells).all())
    assert torch.equal(sim.oil_line[:, 0], sim.pole_len[:, oil])
    lo, hi = cfg.oil_field_line
    assert float(sim.oil_line[:, 1:].min()) == lo and float(sim.oil_line[:, 1:].max()) == hi
    # the other ranges are sampled as without the fields (the fields take their own draws)
    assert torch.equal(sim.slots, make(spec, 4096, seed=1, cfg=SimConfig()).slots)
    for want in (2, 3):
        e = int(torch.nonzero(fields == want)[0])
        cum, line = [int(c) for c in sim.oil_cum[e, :want]], [int(x) for x in sim.oil_line[e, :want]]
        expect = [line[sum(c <= i for c in cum)] if i == 0 or i in cum else 1 for i in range(int(wells[e]))]
        assert needs(sim, e) == expect and expect.count(1) == int(wells[e]) - want
    # a field whose line is paid stays paid when the enemy destroys its pumpjacks
    e = int(torch.nonzero(fields == 2)[0])
    sim.machines[e, k] = float(sim.oil_cum[e, 0]) + 1  # one pumpjack in the second field
    assert int(sim._pole_need()[e, k]) == 1
    sim.machines[e, k] = 0
    assert int(sim._pole_need()[e, k]) == 1 and float(sim.oil_paid[e]) == 2
    sim.reset(torch.tensor([e]))
    assert float(sim.oil_paid[e]) == 0 and int(sim._pole_need()[e, k]) == int(sim.pole_len[e, oil])
    # played: the first pumpjack of the second field takes its line from the stock, and is masked while the stock is short of it
    det = make(spec, 1, cfg=SimConfig.deterministic(oil_fields=SURVEYED_OIL_FIELDS))  # the likeliest count (2), an even split, the middle line
    w, line2 = int(det.slots[0, oil]), int(det.oil_line[0, 1])
    assert det.oil_cum[0].tolist() == [round(w / 2), w, w, w] and line2 == round(sum(cfg.oil_field_line) / 2)
    det.set_state(techs=all_techs(spec), stock={"pumpjack": 20, "small-electric-pole": int(det.pole_len[0, oil]) + round(w / 2) - 1 + line2 - 1, "coal": 500},
                  machines=POWER)
    for i in range(round(w / 2)):
        act(det, "build", "pumpjack:crude-oil")
    a = spec.encode_action("build", "pumpjack:crude-oil")
    left = float(det.stock[0, pole])
    assert int(det._pole_need()[0, k]) == line2 and left < line2 and not bool(codec.action_mask(det.raw())[0, a])
    act(det, "build", "pumpjack:crude-oil", check=False)
    assert not bool(det.last_valid[0]) and float(det.machines[0, k]) == round(w / 2) and float(det.stock[0, pole]) == left
    det.set_state(stock={"small-electric-pole": line2 + 3})
    assert bool(codec.action_mask(det.raw())[0, a])
    act(det, "build", "pumpjack:crude-oil")
    assert float(det.stock[0, pole]) == 3 and int(det._pole_need()[0, k]) == 1
    for bad in ((0.5, 0.4), (), (1.2, -0.2)):
        with pytest.raises(ValueError):
            make(spec, 1, cfg=SimConfig(oil_fields=bad))


def test_domain_randomisation_ranges_and_deterministic_preset(spec):
    cfg = SimConfig()
    assert cfg.oil_wells == (8, 24)  # what the executor knows with min_wells 8 on 48 real maps (issue 31; docs/SIM.md section 5)
    sim = make(spec, 512, seed=1, cfg=cfg)
    raw = sim.raw()
    for r, name in enumerate(RESOURCES):
        if name == "crude-oil":
            wells, yld = sim.slots[:, r], sim.oil_yield
            assert float(wells.min()) >= cfg.oil_wells[0] and float(wells.max()) <= cfg.oil_wells[1]
            assert float(yld.min()) >= cfg.oil_yield[0] and float(yld.max()) <= cfg.oil_yield[1]
            assert torch.allclose(raw.ore[:, r], wells * yld) and torch.equal(raw.spots_free[:, r], wells)
            assert len(torch.unique(wells)) == cfg.oil_wells[1] - cfg.oil_wells[0] + 1  # every well count occurs
            assert float(sim.slot_ore[:, r].abs().max()) == 0
            lo, hi = cfg.pole_line["crude-oil"]
        else:
            slots, per = sim.slots[:, r], sim.slot_ore[:, r]
            lo_s, hi_s = cfg.slots[name]  # every count is drawn: the edges are reached up to 2 % of the range (512 envs, ranges of 200-400)
            assert lo_s <= float(slots.min()) <= lo_s + 0.02 * (hi_s - lo_s) and hi_s - 0.02 * (hi_s - lo_s) <= float(slots.max()) <= hi_s
            assert cfg.slot_ore[name][0] <= float(per.min()) < float(per.max()) <= cfg.slot_ore[name][1]
            assert float(per.std()) > 0.2 * (cfg.slot_ore[name][1] - cfg.slot_ore[name][0])
            assert torch.allclose(raw.ore[:, r], slots * per) and torch.equal(raw.spots_free[:, r], slots)  # total = slots x ore per slot
            lo, hi = cfg.pole_line["default"]
        assert float(sim.pole_len[:, r].min()) == lo and float(sim.pole_len[:, r].max()) == hi
    assert cfg.burner_share[0] <= float(sim.burner_share.min()) < float(sim.burner_share.max()) <= cfg.burner_share[1]
    wood = sim.S[:, sim.POOL0]
    assert cfg.wood[0] <= float(wood.min()) < float(wood.max()) <= cfg.wood[1]
    assert bool((sim.slots == sim.slots.round()).all()) and bool((sim.pole_len == sim.pole_len.round()).all())
    assert float(sim.reach().sum()) == 0  # nothing is within reach before the first drill is built
    # overriding one table entry by name; unknown resources fall back to "default"
    sim = make(spec, 64, cfg=SimConfig(slots={"default": (10, 10), "coal": (5, 6)}, slot_ore={"default": (100.0, 100.0)},
                                       oil_wells=(3, 3), oil_yield=(1.5, 1.5)))
    ore = sim.raw().ore
    assert bool((ore[:, RESOURCES.index("iron-ore")] == 1000).all()) and float(ore[:, RESOURCES.index("coal")].max()) <= 600
    assert bool((ore[:, RESOURCES.index("crude-oil")] == 4.5).all())
    # the deterministic preset: every env and every episode gets the median map
    det = make(spec, 8)
    first = det.S.clone()
    det.reset(torch.tensor([2, 3]))
    det.reset(None)
    assert torch.equal(det.S, first) and bool((det.S == det.S[:1]).all())
    c = SimConfig()
    assert float(det.slots[0, 0]) == sum(c.slots["iron-ore"]) // 2 and float(det.slot_ore[0, 0]) == sum(c.slot_ore["iron-ore"]) / 2
    assert float(det.raw().ore[0, 0]) == float(det.slots[0, 0] * det.slot_ore[0, 0])
    assert float(det.burner_share[0]) == pytest.approx(sum(c.burner_share) / 2)
    with pytest.raises(ValueError):
        make(spec, 1, cfg=SimConfig(oil_yield=(2.0, 1.0)))
    with pytest.raises(ValueError):
        make(spec, 1, cfg=SimConfig(burner_share=(0.5, 1.5)))


def run_fixed(spec, device, seed, steps=120, n=24, compact=None, actions=None, **maps):
    """Play a recorded (or freshly sampled) action sequence from a rich state.  ``maps``: ranges of SimConfig other than the defaults."""
    sim = make(spec, n, device=device, seed=seed, cfg=SimConfig(compact_fraction=compact, **maps))
    rich_state(sim, spec, seed=3)
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(steps):
        if actions is None:
            mask = sim.codec.action_mask(sim.raw())
            a = torch.multinomial(mask.float().cpu(), 1, generator=g)[:, 0]
        else:
            a = actions[i]
        out.append(a)
        sim.step(a.to(device))
    return sim, out


def test_determinism_for_equal_seeds(spec):
    a, acts = run_fixed(spec, "cpu", seed=7)
    b, acts_b = run_fixed(spec, "cpu", seed=7)
    assert all(torch.equal(x, y) for x, y in zip(acts, acts_b))
    ra, rb = a.raw(), b.raw()
    for f in vars(ra):
        assert torch.equal(getattr(ra, f), getattr(rb, f)), f
    assert torch.equal(a.S, b.S)
    c = make(spec, 24, seed=8, cfg=SimConfig())
    assert not torch.equal(c.raw().ore, make(spec, 24, seed=7, cfg=SimConfig()).raw().ore)  # the seed selects the maps


def test_compacted_and_masked_time_advance_agree(spec):
    """Envs with long actions are integrated alone (gathered) or in place (dt = 0 for the others): same result."""
    masked, acts = run_fixed(spec, "cpu", seed=9, compact=0.0)
    gathered, _ = run_fixed(spec, "cpu", seed=9, compact=1.0, actions=acts)
    assert bool(gathered.last_valid.all()) and int(gathered.invalid_count.sum()) == 0
    ra, rb = masked.raw(), gathered.raw()
    for f in vars(ra):
        x, y = getattr(ra, f), getattr(rb, f)
        assert torch.allclose(x.double(), y.double(), rtol=1e-4, atol=1e-3), f


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_cpu_and_cuda_agree(spec):
    cpu, acts = run_fixed(spec, "cpu", seed=13, steps=150)
    gpu, _ = run_fixed(spec, "cuda", seed=13, steps=150, actions=acts)
    assert int(gpu.invalid_count.sum()) == 0  # every action sampled on the cpu was valid on the gpu too
    for n in ("slots", "slot_ore", "oil_yield"):  # same maps from the same seed (the wells' summed yield no longer stays put: oil_depletion, issue 60)
        assert torch.equal(getattr(cpu, n), getattr(gpu, n).cpu()), n
    ra, rb = cpu.raw(), gpu.raw().to("cpu")
    for f in vars(ra):
        x, y = getattr(ra, f), getattr(rb, f)
        assert x.dtype == y.dtype and torch.allclose(x.double(), y.double(), rtol=2e-4, atol=2e-3), f
    assert float(ra.t.min()) > 100 and float(ra.produced.sum()) > 1e4


def test_sim_config_is_usable_from_the_training_cli(spec):
    """train_macro builds the config from --sim-cfg key=value pairs and finds it through the cfg annotation."""
    import dataclasses
    import inspect

    from factorio_rl.sim import factory_sim
    ann = inspect.signature(factory_sim.FactorySim.__init__).parameters["cfg"].annotation
    classes = [c for c in vars(factory_sim).values() if dataclasses.is_dataclass(c) and isinstance(c, type) and c.__name__ in str(ann)]
    assert classes == [SimConfig]
    cfg = SimConfig(substep_seconds=2.5, randomize=False, oil_wells=(4, 4))
    sim = FactorySim(spec, 2, "cpu", cfg, 3)
    assert sim.h_ticks == 150 and float(sim.slots[0, RESOURCES.index("crude-oil")]) == 4


@pytest.mark.parametrize("h", [1.0, 2.5, 5.0])
def test_substep_length_does_not_change_steady_flows(spec, h):
    """A chain in steady state gives the same totals for any sub-step length."""
    sim = make(spec, cfg=SimConfig.deterministic(substep_seconds=h))
    sim.set_state(stock={"iron-ore": 5000, "coal": 500, "iron-plate": 0},
                  machines={"stone-furnace:iron-plate": 8, "assembling-machine-1:iron-gear-wheel": 1, **POWER})
    act(sim, "wait_long", n=2)
    furnace = 8 * spec.kind_rate[spec.kind_index["stone-furnace:iron-plate"]] * 120
    assert counter(sim.raw().produced, spec, "iron-plate") == pytest.approx(furnace, rel=1e-4)
    # the assembler lags its supplier by one sub-step
    gears = counter(sim.raw().produced, spec, "iron-gear-wheel")
    assert 1.0 * (120 - h) - 1e-3 <= gears <= 120.0 + 1e-3


# ============================================================================= enemies (MacroSpec(defence=True))
@pytest.fixture(scope="module")
def dspec():
    return MacroSpec(defence=True)


@pytest.fixture(scope="module")
def dcodec(dspec):
    return MacroCodec(dspec)


DISTRICT = {"stone-furnace:iron-plate": 20, "assembling-machine-1:iron-gear-wheel": 10, "lab": 5, **POWER}
# a fixed game (run_fixed, seed 21).  Until issue 18 these were the values of the simulator as it was before the attack model (27 Nov,
# sha1 995935a5); the pole stock cap of 200 (CAP_POLE, agreed by both owners on 2026-12-04) changes the default game, so they were
# recorded again with it.  With CAP_POLE back at 50 the game is the old one (PEACEFUL_FINGERPRINT_CAP_50, same test).
PEACEFUL_FINGERPRINT = {"actions": 245338.0, "t": 10383.0, "stock": 926449.5873960238, "produced": 1094027.5444869795,
                        "consumed": 224291.02103551524, "machines": 5086.0, "working": 683.0471593123202,
                        "ore": 66760143.81539774, "techs": 1013.0}
PEACEFUL_FINGERPRINT_CAP_50 = {"actions": 243301.0, "t": 10390.5, "stock": 913846.6515110452, "produced": 1076175.440577649,
                               "consumed": 219244.68581993273, "machines": 5072.0, "working": 713.8646855028508,
                               "ore": 66759934.54196024, "techs": 1013.0}
SURE = dict(turret_cover=1e-3, turret_duty=1.0, ammo_overkill=1.0)  # every attacker comes under the fire of every turret


def threat_item(sim, name):
    return sim.spec.item_index[name]


def small_biters(dspec, n):
    """Pollution worth of ``n`` small biters (what the nests pay for them)."""
    return n * float(dspec.gd.threat["units"]["small-biter"]["pollution_cost"])


def bullets(dspec, ammo, unit, mult=1.0):
    """Bullets of a magazine type that kill a unit, from the game data (independent of the simulator's code)."""
    th = dspec.gd.threat
    dealt = 0.0
    for amount, typ in th["ammo"][ammo]["damage"]:
        flat, pct = th["units"][unit]["resist"].get(typ, (0.0, 0.0))
        x = amount * mult - flat
        dealt += (x if (flat <= 0 or x >= 1) else 1.0 / (flat - amount * mult + 2.0)) * (1.0 - pct / 100.0)
    return math.ceil(th["units"][unit]["hp"] / dealt - 1e-4)


def peaceful_game(sp):
    sim, acts = run_fixed(sp, "cpu", seed=21, steps=150, oil_wells=(5, 18), oil_depletion=False, **PRE_SURVEY_MAPS)  # the maps of the recording (issue 31 and
    # the survey of 2026-12-10 changed the defaults)
    raw = sim.raw()
    return sim, {"actions": float(torch.stack(acts).double().sum()), "t": float(raw.t.double().sum()), "stock": float(raw.stock.double().sum()),
                 "produced": float(raw.produced.double().sum()), "consumed": float(raw.consumed.double().sum()),
                 "machines": float(raw.machines.double().sum()), "working": float(raw.working.double().sum()),
                 "ore": float(raw.ore.double().sum()), "techs": float(raw.tech_done.double().sum())}


def test_peaceful_dynamics_are_unchanged_by_the_attack_model(spec, monkeypatch):
    """The peaceful spec has no enemy side whatever the config says, and its dynamics are those of the simulator
    before the attack model existed, but for the pole stock cap (issue 18): with the cap of 200 the fixed game is the one recorded
    with it, and with the cap put back to 50 it is the one recorded before the attack model."""
    sim, got = peaceful_game(spec)
    assert sim.threat is None and FactorySim(spec, 1, "cpu", SimConfig(enemies=False)).threat is None
    raw = sim.raw()
    assert float(raw.evolution.abs().sum() + raw.kills.abs().sum() + raw.losses.abs().sum()) == 0.0
    assert got == pytest.approx(PEACEFUL_FINGERPRINT, rel=1e-6), got
    with pytest.raises(ValueError):
        sim.set_state(evolution=0.5)  # no enemies here
    from factorio_rl import spec as S
    monkeypatch.setattr(S, "CAP_POLE", S.CAP_PLACEABLE)
    old = peaceful_game(MacroSpec(spec.gd))[1]
    assert old == pytest.approx(PEACEFUL_FINGERPRINT_CAP_50, rel=1e-6), old


def test_without_enemies_the_defence_spec_plays_the_same_game(dspec):
    """enemies=False: no enemy side at all.  enemies=True with nests out of reach: the same factory, plus evolution."""
    def play(**kw):
        sim = FactorySim(dspec, 16, "cpu", SimConfig(**kw), seed=5)
        rich_state(sim, dspec, seed=2)
        sim.set_state(machines={dspec.kinds[int(k)].name: 0 for k in dspec.turret_kinds})
        g = torch.Generator().manual_seed(3)
        turret_builds = torch.as_tensor(dspec.turret_kinds) + dspec.build_slice.start
        for _ in range(150):
            mask = sim.codec.action_mask(sim.raw()).cpu()
            mask[:, turret_builds] = False  # (a turret takes magazines out of the stockpile)
            sim.step(torch.multinomial(mask.float(), 1, generator=g)[:, 0])
        return sim
    off, far = play(enemies=False), play(map_absorb=1e9)
    assert off.threat is None and far.threat is not None
    ra, rb = off.raw(), far.raw()
    for f in vars(ra):
        if f != "evolution":
            assert torch.equal(getattr(ra, f), getattr(rb, f)), f
    assert torch.equal(off.S, far.S) and torch.equal(off.slots, far.slots) and torch.equal(off.slot_ore, far.slot_ore)
    assert float(ra.evolution.sum()) == 0.0 and float(rb.evolution.min()) > 0.0 and float(rb.losses.sum()) == 0.0
    peaceful = FactorySim(MacroSpec(), 16, "cpu", SimConfig(), seed=5)  # the seed selects the same maps on every spec
    assert torch.equal(peaceful.slots, off.slots) and torch.equal(peaceful.raw().ore, FactorySim(dspec, 16, "cpu", SimConfig(), seed=5).raw().ore)


def test_pollution_follows_the_work_really_done(dspec):
    th = dspec.gd.threat["evolution"]
    k = dspec.kind_index["assembling-machine-1:iron-gear-wheel"]
    kb = dspec.kind_index["boiler"]
    per_mj = dspec.kind_pollution[kb] / 60.0 / (dspec.boiler_w[0] * 1e-6)  # boiler pollution per MJ of heat
    # ten assemblers at full work for ten seconds + the boilers that feed them
    sim = make(dspec)
    sim.set_state(stock={"iron-plate": 5000, "coal": 500}, machines={"assembling-machine-1:iron-gear-wheel": 10, **POWER})
    act(sim, "wait")
    mw = 10 * (dspec.kind_elec_w[k] + dspec.kind_drain_w[k]) * 1e-6
    expected = 10 * dspec.kind_pollution[k] / 60.0 * 10 + mw * 10 * per_mj
    assert float(sim.threat.emitted[0]) == pytest.approx(expected, rel=1e-4)
    assert float(sim.threat.stats()["pollution_per_min"][0]) == pytest.approx(expected * 6, rel=1e-4)
    raw = sim.raw()
    assert float(raw.evolution[0]) == pytest.approx(1 - 1 / (1 + th["time_factor"] * 10 + th["pollution_factor"] * expected), rel=1e-4)
    # idle assemblers: only the boilers that cover the idle drain pollute
    idle = make(dspec)
    idle.set_state(stock={"coal": 500, "iron-plate": 0}, machines={"assembling-machine-1:iron-gear-wheel": 10, **POWER})
    act(idle, "wait")
    assert float(idle.threat.emitted[0]) == pytest.approx(10 * dspec.kind_drain_w[k] * 1e-6 * 10 * per_mj, rel=1e-3)
    # burner machines: furnaces and drills pollute while they burn; a pumpjack's pollution does not grow with its yield
    for machines, stock_ in (({"stone-furnace:iron-plate": 8}, {"iron-ore": 5000, "coal": 500}),
                             ({"burner-mining-drill:iron-ore": 5}, {"coal": 500}),
                             ({"pumpjack:crude-oil": 3, **POWER}, {"coal": 500})):
        s2 = make(dspec)
        s2.set_state(stock=stock_, machines=machines, oil_yield=1.5)
        act(s2, "wait")
        name = next(iter(machines))
        ki = dspec.kind_index[name]
        want = machines[name] * dspec.kind_pollution[ki] / 60.0 * 10
        if "boiler" in machines:
            want += machines[name] * dspec.kind_elec_w[ki] * 1e-6 * 10 * per_mj
        assert float(s2.threat.emitted[0]) == pytest.approx(want, rel=1e-3), name
    # a brown-out scales the pollution with the work
    weak = make(dspec)
    weak.set_state(stock={"iron-plate": 5000, "coal": 500}, machines={"assembling-machine-1:iron-gear-wheel": 40, "boiler": 1, "steam-engine": 1, "offshore-pump": 1})
    act(weak, "wait")
    sat = float(weak.raw().power_sat[0])
    assert 0.1 < sat < 0.5
    raw = weak.raw()
    worked = counter(raw.produced, dspec, "iron-gear-wheel") / float(dspec.kind_rate[k])  # machine-seconds really worked
    heat = counter(raw.consumed, dspec, "coal") * float(dspec.fuel_value[dspec.item_index["coal"]]) * 1e-6  # MJ burnt in the boiler
    assert worked < 0.5 * 400 and float(weak.threat.emitted[0]) == pytest.approx(worked * dspec.kind_pollution[k] / 60.0 + heat * per_mj, rel=1e-3)


def test_evolution_is_the_games_formula_and_matches_the_measured_games(dspec):
    """1 - 1 / (1 + time_factor t + pollution_factor emitted); the numbers are from docs/EXECUTOR.md section 11.3
    (seed 200: evolution 0.0110 after 1800 s and 4389 emitted, 0.0269 after 3606 s and 14692, 0.0814 after 18001 s
    and 18492) and from a game without pollution (0.0654 after 17503 s)."""
    ev = dspec.gd.threat["evolution"]
    sim = make(dspec, n=4)
    for e, (seconds, emitted, measured) in enumerate(((1800.0, 4389.0, 0.0110), (3606.0, 14692.0, 0.0269), (18001.5, 18492.0, 0.0814), (17503.0, 0.0, 0.0654))):
        sim.tick[e] = int(seconds * TICKS_PER_SECOND)
        sim.threat.emitted[e] = emitted
        got = float(sim.raw().evolution[e])
        assert got == pytest.approx(1 - 1 / (1 + ev["time_factor"] * seconds + ev["pollution_factor"] * emitted), rel=1e-5)
        assert got == pytest.approx(measured, abs=1.5e-4)
    sim.set_state(0, evolution=0.4)
    assert float(sim.raw().evolution[0]) == pytest.approx(0.4, abs=1e-6)
    act(sim, "wait_long")
    assert 0.4 < float(sim.raw().evolution[0]) < 0.4002 and 0 <= float(sim.raw().evolution.max()) < 1


def test_cloud_nests_and_waves_follow_the_reservoir_equations(dspec):
    """Constant emission E: cloud = E tau (1 - exp(-t / tau)); the nests get nest_share of what leaves the cloud
    beyond map_absorb; a factory that pollutes less than the map absorbs is never attacked."""
    tau, absorb, share, rate = 600.0, 300.0, 0.2, 480.0  # s, per minute, -, per minute
    sim = make(dspec, n=2, cloud_seconds=tau, map_absorb=absorb, nest_share=share, nest_approach=0.0, wave_seconds=600.0, wave_min=8.0)
    th = sim.threat
    sim.set_state(next_wave=1e9)
    ticks = torch.full((2,), 600, dtype=torch.long)
    emit = torch.tensor([rate / 6.0, absorb / 6.0 * 0.9])  # per 10 s; the second factory stays below the map's absorption
    for _ in range(360):
        sim.tick += ticks
        th.advance(emit, ticks)
    T, e = 3600.0, rate / 60.0
    assert float(th.cloud[0]) == pytest.approx(e * tau * (1 - math.exp(-T / tau)), rel=1e-4)
    t0 = -tau * math.log(1 - absorb / rate)  # when the outflow reaches what the map absorbs
    bank = share * ((e - absorb / 60.0) * (T - t0) + e * tau * (math.exp(-T / tau) - math.exp(-t0 / tau)))
    assert float(th.bank[0]) == pytest.approx(bank, rel=5e-3) and float(th.absorbed[0]) == pytest.approx(bank, rel=5e-3)
    assert float(th.bank[1]) == 0.0 and float(th.emitted[1]) > 15000
    # the next group takes everything the nests have absorbed; it needs wave_min to set off
    sim.set_state(next_wave=5.0)
    sim.set_state(1, nest_bank=7.0)
    sim.tick += ticks
    th.advance(torch.zeros(2), ticks)
    assert float(th.waves[0]) == 1 and float(th.last_wave[0]) == pytest.approx(bank, rel=1e-2) and float(th.bank[0]) < 2.0
    assert float(th.waves[1]) == 0 and float(th.bank[1]) == 7.0
    assert float(th.stats()["next_wave"][0]) == pytest.approx(float(sim.tick[0]) / 60 - 10 + 5 + 600, abs=0.1)  # then every wave_seconds
    # enemy expansion brings the nests closer: after the first expansion the map absorbs less
    late = make(dspec, cloud_seconds=tau, map_absorb=absorb, nest_share=share, nest_approach=1.0)
    late.set_state(next_wave=1e9)
    late.tick[:] = int((late.threat.expansion_hours + 2.0) * 3600 * TICKS_PER_SECOND)
    late.threat.cloud[:] = 0.9 * absorb / 60.0 * tau  # below the threshold of the first hour
    late.tick += ticks[:1]
    late.threat.advance(torch.tensor([0.0]), ticks[:1])
    assert late.threat.expansion and float(late.threat.bank[0]) > 0


def test_a_pumpjack_on_a_depleting_well_pollutes_as_much_as_on_a_fresh_one(dspec):
    """A working pumpjack emits its prototype's pollution per second whatever the yield of its well: with oil_depletion the threat
    model charges the same pollution every hour as the wells fall, and the same as without depletion."""
    per_hour = {}
    for dep in (False, True):
        sim = make(dspec, oil_depletion=dep)
        sim.set_state(techs=all_techs(dspec), wells=[1.5] * 4, machines={"pumpjack:crude-oil": 4, **POWER}, next_wave=1e9)
        hours = []
        for _ in range(8):
            e0 = float(sim.threat.emitted[0])
            drain_and_wait(sim, 1.0)
            hours.append(float(sim.threat.emitted[0]) - e0)
        per_hour[dep] = hours
    assert float(sim.well_y[0, 0]) < 0.7  # the wells did fall
    assert per_hour[True] == pytest.approx(per_hour[False], rel=1e-3)
    assert per_hour[True][-1] == pytest.approx(per_hour[True][0], rel=1e-3) and per_hour[True][0] > 0


def test_unit_mix_and_bullets_per_kill_follow_the_game_data(dspec):
    sim = make(dspec)
    th, data = sim.threat, dspec.gd.threat
    mix = lambda e, s: dict(zip(th.unit_names, th.unit_mix(torch.tensor([e]), torch.tensor([s]))[0].tolist()))
    assert mix(0.0, 0.3)["small-biter"] == pytest.approx(1.0) and mix(0.1, 0.0)["small-biter"] == pytest.approx(1.0)
    def weight(points, e):  # the spawner's piecewise-linear weight, constant outside its points
        pts = sorted(points)
        if e <= pts[0][0]:
            return pts[0][1]
        for (a, wa), (b, wb) in zip(pts, pts[1:]):
            if e <= b:
                return wa + (wb - wa) * (e - a) / (b - a)
        return pts[-1][1]
    for e in (0.3, 0.55, 0.95):
        want = {m["unit"]: weight(m["points"], e) for m in data["spawners"]["biter-spawner"]["mix"]}
        total = sum(want.values())
        got = mix(e, 0.0)
        for u, w in want.items():
            assert got[u] == pytest.approx(w / total, abs=1e-5), (e, u)
        assert sum(mix(e, 0.35).values()) == pytest.approx(1.0, abs=1e-5) and mix(e, 1.0)["medium-biter"] == pytest.approx(0.0, abs=1e-6)
    # piercing rounds and the damage technologies against the flat resistance of a medium biter
    none = torch.zeros(1, dspec.n_techs, dtype=torch.bool)
    both = none.clone()
    for t in ("physical-projectile-damage-1", "physical-projectile-damage-2"):
        both[0, dspec.techs.index(t)] = True
    bonus = sum(float(dspec.tech_bullet_damage[dspec.techs.index(t)]) for t in ("physical-projectile-damage-1", "physical-projectile-damage-2"))
    turret = sum(float(dspec.tech_gun_turret_damage[dspec.techs.index(t)]) for t in ("physical-projectile-damage-1", "physical-projectile-damage-2"))
    assert float(th.gun_multiplier(none)[0]) == 1.0 and float(th.gun_multiplier(both)[0]) == pytest.approx((1 + bonus) * (1 + turret))
    table = {}
    for techs in (none, both):
        mult = th.gun_multiplier(techs)
        for j, ammo in enumerate(th.ammo_names):
            got = dict(zip(th.unit_names, th.bullets_per_kill(j, mult)[0].tolist()))
            for u in th.unit_names:
                assert got[u] == bullets(dspec, ammo, u, float(mult[0])), (ammo, u)
            table[(ammo, float(mult[0]) > 1)] = got["medium-biter"]
    fm, pm = "firearm-magazine", "piercing-rounds-magazine"
    assert table[(fm, False)] > 3 * table[(pm, False)] and table[(fm, False)] > 3 * table[(fm, True)] > 3 * table[(pm, True)]
    assert bullets(dspec, fm, "small-biter") == math.ceil(data["units"]["small-biter"]["hp"] / data["ammo"][fm]["damage"][0][0])


def test_an_undefended_factory_is_destroyed_and_what_dies_stops_producing(dspec):
    sim = make(dspec, raid_seconds=300.0)
    drills = "electric-mining-drill:iron-ore"
    sim.set_state(stock={"iron-ore": 5000, "coal": 2000}, machines={**DISTRICT, drills: 10}, next_wave=1e9)
    p = {k: float(v[0]) for k, v in sim.threat.params().items()}
    free0 = float(sim.raw().spots_free[0, RESOURCES.index("iron-ore")])
    n0 = float(sim.machines.sum())
    sim.set_state(attack=small_biters(dspec, 5))
    act(sim, "wait_long")
    raw = sim.raw()
    worth = small_biters(dspec, 5)
    dealt = min(p["raid_dps"] * worth * 300.0 * (1 - math.exp(-60 / 300.0)), p["raid_cap"] * 60)  # five loose small biters for a minute
    assert float(sim.threat.damage[0]) == pytest.approx(dealt, rel=1e-3)
    lost = float(raw.losses[0])
    assert dealt / p["machine_hp"] - len(DISTRICT) - 1 <= lost <= dealt / p["machine_hp"] and lost >= 3
    assert float(raw.machines.sum()) == n0 - lost and float(raw.kills[0]) == 0.0
    assert bool((raw.machines == raw.machines.floor()).all()) and bool((raw.working <= raw.machines).all())
    act(sim, "wait_long", n=40)  # the attackers leave after a while; the factory has been eaten
    raw = sim.raw()
    assert float(sim.threat.attackers()[0]) == 0.0 and float(raw.losses[0]) >= 25
    gone = 10 - float(raw.machines[0, dspec.kind_index[drills]])
    assert float(raw.spots_free[0, RESOURCES.index("iron-ore")]) == free0 + gone  # the slots of dead drills are free again
    assert gone / 10 < (float(raw.losses[0]) - gone) / (n0 - 10)  # the district suffers more than the ore fields
    furnaces = float(raw.machines[0, dspec.kind_index["stone-furnace:iron-plate"]])
    before = counter(raw.produced, dspec, "iron-plate")
    sim.set_state(stock={"iron-plate": 0.0, "iron-ore": 5000, "coal": 2000})
    act(sim, "wait_long")
    rate = float(dspec.kind_rate[dspec.kind_index["stone-furnace:iron-plate"]])
    assert counter(sim.raw().produced, dspec, "iron-plate") - before == pytest.approx(furnaces * rate * 60, rel=1e-3)
    assert furnaces < 20


def test_armed_turrets_hold_and_use_ammunition_in_proportion_to_their_kills(dspec):
    fm = threat_item(make(dspec), "firearm-magazine")
    per_kill = bullets(dspec, "firearm-magazine", "small-biter") / float(dspec.gd.threat["ammo"]["firearm-magazine"]["magazine_size"])
    used = []
    for n in (10, 20):
        sim = make(dspec, **SURE)
        sim.set_state(stock={"iron-ore": 5000, "coal": 500, "firearm-magazine": 300}, machines={**DISTRICT, "gun-turret": 10}, next_wave=1e9)
        n0 = float(sim.machines.sum())
        sim.set_state(attack=small_biters(dspec, n))
        act(sim, "wait")
        raw = sim.raw()
        assert float(raw.kills[0]) == pytest.approx(n, rel=1e-4) and float(raw.losses[0]) == 0.0 and float(raw.machines.sum()) == n0
        assert float(sim.threat.attackers()[0]) == 0.0
        used.append(counter(raw.consumed, dspec, "firearm-magazine"))
        assert used[-1] == pytest.approx(n * per_kill, rel=1e-4)
        held = float(sim.threat.held[0].sum())
        assert held + float(sim.stock[0, fm]) == pytest.approx(300 - used[-1], rel=1e-5)  # nothing else left the stockpile
    assert used[1] == pytest.approx(2 * used[0], rel=1e-4)
    # ammo_overkill: bullets fired per bullet needed
    waste = make(dspec, **{**SURE, "ammo_overkill": 1.5})
    waste.set_state(stock={"firearm-magazine": 300}, machines={**DISTRICT, "gun-turret": 10}, next_wave=1e9, attack=small_biters(dspec, 10))
    act(waste, "wait")
    assert counter(waste.raw().consumed, dspec, "firearm-magazine") == pytest.approx(1.5 * used[0], rel=1e-4)


def test_turrets_without_ammunition_do_not_help(dspec):
    results = []
    for turrets, magazines in ((0, 0), (10, 0), (10, 300)):
        sim = make(dspec)
        sim.set_state(stock={"iron-ore": 5000, "coal": 500, "firearm-magazine": magazines}, machines={**DISTRICT, "gun-turret": turrets},
                      next_wave=1e9, attack=small_biters(dspec, 8))
        act(sim, "wait_long", n=5)
        raw = sim.raw()
        results.append((float(raw.losses[0]), float(raw.kills[0]), float(raw.machines[0, dspec.kind_index["gun-turret"]])))
    assert results[0][0] == results[1][0] > 10 and results[1][1] == 0.0 and results[1][2] == 10  # unarmed turrets: as if they were not there
    assert results[2][0] < 0.5 * results[0][0] and results[2][1] > 6


def test_oil_in_stock_does_not_lengthen_a_fight_without_flamethrower_turrets(dspec):
    """Turret fluids in the stockpile matter only to flamethrower turrets.  Without one, a fight with crude and light oil in stock is the
    fight without them.  (Until 2026-12-13 the flame pass counted the whole step as time under fire whenever a turret fluid was in
    stock: no turret burnt, so neither the fluid nor the attackers bounded it, and the attackers under fire dealt damage for half the
    step whatever the guns did.)"""
    def fight(oil):
        sim = make(dspec)
        sim.set_state(stock={"iron-ore": 5000, "coal": 500, "firearm-magazine": 300, "crude-oil": oil, "light-oil": oil},
                      machines={**DISTRICT, "gun-turret": 10}, next_wave=1e9, attack=small_biters(dspec, 30))
        act(sim, "wait_long")
        raw = sim.raw()
        return float(sim.threat.damage[0]), float(raw.kills[0]), float(raw.losses[0])
    without, with_oil = fight(0.0), fight(5000.0)
    assert with_oil == without and without[1] > 25


def test_a_steep_cover_law_saturates_with_the_same_half_point(dspec):
    """SimConfig.cover_hill (opt-in): cover = a^n / (a^n + h^n).  n = 1 is the share law a / (a + h); above 1 the same half point,
    more of the attack under fire where turrets are many and less where they are few."""
    share, steep = make(dspec).threat, make(dspec, cover_hill=3.0).threat
    p = share.P[:1].expand(5, -1)
    h = float(p[0, share.ix["turret_cover"]]) * 2.0  # 200 machines, cover_exponent 1
    a = torch.tensor([0.0, 0.5 * h, h, 4.0 * h, 40.0 * h])
    m = torch.full((5,), 200.0)
    assert share.cover(a, m, p).tolist() == (a / (a + h)).tolist()  # the default is the law of 27 Nov, to the bit
    got = steep.cover(a, m, p)
    assert got.tolist() == pytest.approx((a ** 3 / (a ** 3 + h ** 3)).tolist(), rel=1e-5, abs=1e-7)
    assert float(got[0]) == 0.0 and float(got[2]) == pytest.approx(0.5, rel=1e-6) and float(got[3]) > 0.98 > 0.81 > float(share.cover(a, m, p)[3])
    assert float(got[1]) < float(share.cover(a, m, p)[1])
    with pytest.raises(ValueError):
        make(dspec, cover_hill=0.0)

    def fight(turrets, **kw):
        sim = make(dspec, **kw)
        sim.set_state(stock={"iron-ore": 5000, "coal": 500, "firearm-magazine": 300}, machines={**DISTRICT, "gun-turret": turrets},
                      next_wave=1e9, attack=small_biters(dspec, 30))
        act(sim, "wait_long", n=3)
        return float(sim.threat.damage[0]), float(sim.raw().kills[0])
    many, few = fight(10), fight(1)
    many3, few3 = fight(10, cover_hill=3.0), fight(1, cover_hill=3.0)
    # armed enough: nearly all of the group is killed and the damage drops; too few turrets: less of it comes under fire and fewer
    # are killed (the damage of the loose ones is capped per group, raid_cap, so it need not grow)
    assert many3[0] < 0.25 * many[0] and many3[1] >= many[1]
    assert few3[1] < 0.8 * few[1]


def intake_game(dspec, **cfg):
    """8 randomised envs of a district with 4 armed turrets and a low map absorption, 40 long waits: the nests take pollution in,
    groups set off, turrets kill and attackers destroy machines."""
    sim = FactorySim(dspec, 8, "cpu", SimConfig(map_absorb=(1.0, 5.0), **cfg), seed=4)
    sim.set_state(stock={"iron-ore": 5000, "coal": 2000, "firearm-magazine": 300}, machines={**DISTRICT, "gun-turret": 4})
    act(sim, "wait_long", n=40, check=False)
    return sim


def test_intake_scale_is_off_by_default_and_a_factor_of_one_is_the_default_game(dspec):
    """SimConfig.intake_scale (opt-in; docs/SIM.md 12.5).  None, the default, draws nothing.  A factor of exactly 1,
    drawn from its own stream, plays the default game to the bit: the threat draws and every other stream keep their layout.  A factor
    of 2 plays another game."""
    assert SimConfig().intake_scale is None and SimConfig.deterministic().intake_scale is None
    base, one, two = intake_game(dspec), intake_game(dspec, intake_scale=(1.0, 1.0)), intake_game(dspec, intake_scale=2.0)
    th = base.threat
    assert th.intake_scale is None and torch.equal(th.intake, torch.ones(8))
    assert bool((th.absorbed > 0).all()) and bool((th.waves > 0).all()) and float(th.kills.sum()) > 0 and float(th.losses.sum()) > 0
    ra, rb = base.raw(), one.raw()
    for f in vars(ra):
        assert torch.equal(getattr(ra, f), getattr(rb, f)), f
    assert torch.equal(base.S, one.S) and torch.equal(th.P, one.threat.P)
    for x in ("emitted", "cloud", "bank", "absorbed", "sent", "waves", "kills", "losses", "damage", "held", "wound"):
        assert torch.equal(getattr(th, x), getattr(one.threat, x)), x
    ns = th.ix["nest_share"]
    others = [i for n, i in th.ix.items() if n != "nest_share"]
    assert torch.equal(two.threat.P[:, others], th.P[:, others]) and torch.equal(two.threat.P[:, ns], 2.0 * th.P[:, ns])
    assert not torch.equal(two.threat.absorbed, th.absorbed)


def test_intake_scale_is_refused_with_the_nest_model_and_outside_its_domain(dspec):
    """The nest model (SimConfig.nests, local/scopes) owns the intake when it is on: intake_scale is refused with it.  This branch has
    no such field, so the guard reads it where it exists; a config that carries it stands in for the merged one."""
    import dataclasses

    @dataclasses.dataclass
    class WithNests(SimConfig):
        nests: bool = False

    FactorySim(dspec, 2, "cpu", WithNests(nests=False, intake_scale=(0.5, 2.0)), seed=1)
    with pytest.raises(ValueError, match="nests"):
        FactorySim(dspec, 2, "cpu", WithNests(nests=True, intake_scale=(0.5, 2.0)), seed=1)
    for bad in ((0.0, 1.0), (2.0, 1.0), -1.0, (1.0, float("nan"))):
        with pytest.raises(ValueError, match="intake_scale"):
            make(dspec, intake_scale=bad)


def test_intake_scale_is_drawn_log_uniform_in_its_range_at_every_episode(dspec):
    """Each env draws its factor at every reset, log-uniform in [lo, hi], and nest_share is multiplied by it; no other threat parameter
    moves.  Without randomisation every env gets the geometric midpoint."""
    lo, hi, n = 0.4, 3.2, 2048
    base = FactorySim(dspec, n, "cpu", SimConfig(), seed=3)
    sim = FactorySim(dspec, n, "cpu", SimConfig(intake_scale=(lo, hi)), seed=3)
    ns = sim.threat.ix["nest_share"]
    others = [i for name, i in sim.threat.ix.items() if name != "nest_share"]

    def check():
        f = sim.threat.intake
        assert float(f.min()) >= lo and float(f.max()) <= hi
        assert torch.equal(sim.threat.P[:, ns], base.threat.P[:, ns] * f) and torch.equal(sim.threat.P[:, others], base.threat.P[:, others])
        return f.clone()

    before = check()
    u = (torch.log(before) - math.log(lo)) / (math.log(hi) - math.log(lo))  # uniform in [0, 1] if the factor is log-uniform
    assert abs(float(u.mean()) - 0.5) < 0.02 and abs(float((u < 0.25).float().mean()) - 0.25) < 0.03
    assert abs(float((u > 0.9).float().mean()) - 0.1) < 0.02
    half = torch.arange(0, n, 2)
    sim.reset(half)
    base.reset(half)
    after = check()
    assert torch.equal(after[1::2], before[1::2]) and not bool((after[0::2] == before[0::2]).any())
    det = make(dspec, 3, intake_scale=(lo, hi))
    assert torch.allclose(det.threat.intake, torch.full((3,), math.sqrt(lo * hi)), rtol=1e-6)


def test_turrets_are_loaded_from_the_stockpile_with_the_best_magazines(dspec, dcodec):
    sim = make(dspec)
    fm, pm = threat_item(sim, "firearm-magazine"), threat_item(sim, "piercing-rounds-magazine")
    per = float(sim.threat.params()["turret_magazines"][0])
    sim.set_state(stock={"gun-turret": 3, "firearm-magazine": 25}, next_wave=1e9)
    act(sim, "build", "gun-turret", n=3)
    assert sim.threat.ammo_names == ["piercing-rounds-magazine", "firearm-magazine"]
    assert sim.threat.held[0].tolist() == [0.0, 25.0] and float(sim.raw().stock[0, fm]) == 0.0  # 3 turrets would take 30
    sim.set_state(stock={"piercing-rounds-magazine": 40})
    act(sim, "wait")  # better magazines arrive: the old ones go back
    assert sim.threat.held[0].tolist() == [3 * per, 0.0] and float(sim.raw().stock[0, fm]) == 25.0 and float(sim.raw().stock[0, pm]) == 40 - 3 * per
    # a destroyed turret takes its magazines with it; turrets that are overrun die
    weak = make(dspec, **SURE)
    weak.set_state(machines={"gun-turret": 2}, stock={"firearm-magazine": 20}, next_wave=1e9, evolution=0.75, attack=40000.0)
    act(weak, "wait_long", n=3)
    raw = weak.raw()
    assert float(raw.machines[0, dspec.kind_index["gun-turret"]]) == 0.0 and float(raw.losses[0]) == 2.0 and float(weak.threat.held.sum()) == 0.0
    assert counter(raw.consumed, dspec, "firearm-magazine") + float(weak.stock[0, fm]) == pytest.approx(20.0, rel=1e-5)


def test_piercing_rounds_and_damage_research_pay_against_medium_biters(dspec):
    """A fight the turrets cannot finish in time: kills are in inverse proportion to the bullets a kill takes."""
    def fight(ammo, techs=()):
        sim = make(dspec, **SURE, spitter_share=0.0)
        sim.set_state(stock={ammo: 5000}, machines={**DISTRICT, "gun-turret": 4}, techs=list(techs), next_wave=1e9, evolution=0.5, attack=1e5)
        act(sim, "wait")
        th = sim.threat
        mix = dict(zip(th.unit_names, th.unit_mix(th.evolution(), torch.zeros(1))[0].tolist()))
        mult = float(th.gun_multiplier(sim.tech_done)[0])
        speed = 1 + sum(float(dspec.tech_bullet_speed[dspec.techs.index(t)]) for t in techs)
        cost = sum(s * dspec.gd.threat["units"][u]["pollution_cost"] for u, s in mix.items())
        need = sum(s * bullets(dspec, ammo, u, mult) for u, s in mix.items() if s > 0)  # bullets per attacker of the mix
        shots = 4 * TICKS_PER_SECOND / dspec.gd.threat["turrets"]["gun-turret"]["cooldown_ticks"] * speed * 10
        raw = sim.raw()
        assert mix["medium-biter"] > 0.7 and float(raw.kills[0]) == pytest.approx(shots / need, rel=1e-3)
        assert counter(raw.consumed, dspec, ammo) == pytest.approx(shots / dspec.gd.threat["ammo"][ammo]["magazine_size"], rel=1e-3)
        return float(raw.kills[0])
    damage = ("physical-projectile-damage-1", "physical-projectile-damage-2")
    plain, pierce = fight("firearm-magazine"), fight("piercing-rounds-magazine")
    assert pierce > 3 * plain and fight("firearm-magazine", damage) > 2.5 * plain and fight("piercing-rounds-magazine", damage) > 1.5 * pierce
    assert fight("firearm-magazine", ("weapon-shooting-speed-1",)) == pytest.approx(plain * (1 + float(dspec.tech_bullet_speed[dspec.techs.index("weapon-shooting-speed-1")])), rel=1e-3)


def test_repair_packs_keep_damaged_machines_alive(dspec):
    out = []
    for packs in (0, 500):
        sim = make(dspec)
        sim.set_state(stock={"repair-pack": packs, "coal": 500}, machines={**DISTRICT}, next_wave=1e9, attack=small_biters(dspec, 5))
        act(sim, "wait_long", n=10)
        th = sim.threat
        used = counter(sim.raw().consumed, dspec, "repair-pack")
        assert used * float(th.params()["repair_hp"][0]) == pytest.approx(float(th.repaired[0]), rel=1e-4)
        out.append((float(th.losses[0]), used, float(th.damage[0]), float(th.repaired[0])))
    share = float(make(dspec).threat.params()["repair_share"][0])
    assert out[0][1] == 0 and out[1][1] > 5 and out[1][3] == pytest.approx(share * out[1][2], rel=1e-3)
    assert out[1][0] < (1 - share) * out[0][0] + len(DISTRICT) + 1 and out[1][0] < out[0][0]


def test_repairs_keep_up_with_a_handful_of_biters_but_not_with_a_group(dspec):
    """The executor restores `repair_rate` health per second to a damaged building; the group at it
    deals `chew_dps` per pollution worth.  (In the real game a policy trained on unbounded repairs
    met its first attack with 400 repair packs and empty turrets, and lost the factory.)"""
    ratio, lost = {}, {}
    for n in (5, 40):
        sim = make(dspec)
        sim.set_state(stock={"repair-pack": 2000, "coal": 500}, machines={**DISTRICT}, next_wave=1e9, attack=small_biters(dspec, n))
        act(sim, "wait")
        th = sim.threat
        p = {k: float(v[0]) for k, v in th.params().items()}
        ratio[n], lost[n] = float(th.repaired[0]) / float(th.damage[0]), float(th.damage[0]) - float(th.repaired[0])  # (health lost for good)
    assert small_biters(dspec, 5) * p["chew_dps"] < p["repair_rate"] < small_biters(dspec, 40) * p["chew_dps"]
    assert ratio[5] == pytest.approx(p["repair_share"], rel=1e-4)
    assert small_biters(dspec, 40) > p["raid_group"]  # more than one group: each is at a building of its own
    assert ratio[40] == pytest.approx(p["repair_rate"] / (p["chew_dps"] * p["raid_group"]), rel=1e-3)
    assert ratio[40] < 0.5 * ratio[5] and lost[40] > lost[5]


def test_a_destroyed_silo_takes_its_rocket_and_a_destroyed_drill_its_ore(dspec):
    sim = make(dspec)
    silo = dspec.kinds[int(dspec.silo_kinds[0])].name
    sim.set_state(machines={silo: 1}, rocket_parts=40.0, next_wave=1e9, attack=small_biters(dspec, 20))
    act(sim, "wait_long", n=3)
    assert float(sim.machines[0, dspec.kind_index[silo]]) == 0.0 and float(sim.raw().rocket_parts[0]) == 0.0 and float(sim.raw().losses[0]) == 1.0
    drills = make(dspec, victim_outpost=1.0)
    name = "electric-mining-drill:iron-ore"
    drills.set_state(machines={name: 8}, stock={"iron-ore": 150.0}, next_wave=1e9)  # (the ore stock is at its cap: the drills stand still)
    reach0 = float(drills.reach()[0, dspec.kind_index[name]])
    drills.set_state(attack=small_biters(dspec, 1))
    act(drills, "wait_long", n=2)
    left = float(drills.machines[0, dspec.kind_index[name]])
    assert 0 < left < 8 and float(drills.reach()[0, dspec.kind_index[name]]) == pytest.approx(reach0 * left / 8, rel=1e-3)


def test_threat_parameters_are_set_by_name(dspec, spec):
    from factorio_rl.sim.threat import THREAT_PARAMS
    cfg = SimConfig(map_absorb=123.0, raid_dps=(1.0, 3.0), enemies=True)
    sim = FactorySim(dspec, 64, "cpu", cfg, seed=2)
    P = sim.threat.params()
    assert set(P) == set(THREAT_PARAMS) and all(hasattr(cfg, n) for n in THREAT_PARAMS)
    assert bool((P["map_absorb"] == 123.0).all()) and 1.0 <= float(P["raid_dps"].min()) < float(P["raid_dps"].max()) <= 3.0
    for name in THREAT_PARAMS:  # every parameter is sampled inside its range, per episode
        lo, hi = (getattr(cfg, name),) * 2 if isinstance(getattr(cfg, name), (int, float)) else getattr(cfg, name)
        assert lo - 1e-4 <= float(P[name].min()) and float(P[name].max()) <= hi + 1e-4, name
    mid = make(dspec).threat.params()
    assert float(mid["cloud_seconds"][0]) == pytest.approx(sum(SimConfig().cloud_seconds) / 2)
    sim.set_state(slice(0, 2), threat={"map_absorb": 5.0, "wave_seconds": 90.0})
    assert sim.threat.params()["map_absorb"][:3].tolist() == [5.0, 5.0, 123.0] and sim.threat.period[:2].tolist() == [5400, 5400]
    before = sim.threat.params()["raid_dps"].clone()
    sim.reset(torch.tensor([3]))
    after = sim.threat.params()["raid_dps"]
    assert after[3] != before[3] and torch.equal(after[4:], before[4:])
    with pytest.raises(KeyError):
        sim.set_state(threat={"no_such_parameter": 1.0})
    with pytest.raises(ValueError):
        FactorySim(dspec, 1, "cpu", SimConfig(raid_seconds=0.0))
    with pytest.raises(ValueError):
        FactorySim(dspec, 1, "cpu", SimConfig(map_absorb=(5.0, 1.0)))
    with pytest.raises(ValueError):
        FactorySim(spec, 1, "cpu", SimConfig()).set_state(threat={"map_absorb": 1.0})


def test_fuzz_with_enemies(dspec, dcodec):
    """Random valid actions while attack groups arrive every minute: finite, non-negative, whole machines, no rejected action."""
    hot = dict(map_absorb=0.0, nest_share=(0.5, 1.0), wave_seconds=(60.0, 120.0), wave_min=1.0)
    sim = FactorySim(dspec, 48, "cpu", SimConfig(**hot), seed=13)
    rich_state(sim, dspec, seed=4)
    env = MacroVecEnv(sim, dcodec, EnvConfig(max_steps=10**9, max_game_seconds=1e12))
    env._raw = sim.raw()
    env._state = dcodec.init_state(env._raw)
    seen = {"losses": torch.zeros(48), "kills": torch.zeros(48)}

    def check(i, a, done):
        raw, th = env.raw, sim.threat
        assert bool((raw.machines == raw.machines.floor()).all()) and float(raw.machines.min()) >= 0
        assert bool((raw.losses >= seen["losses"]).all()) and bool((raw.kills >= seen["kills"] - 1e-4).all())
        seen["losses"], seen["kills"] = raw.losses.clone(), raw.kills.clone()
        assert 0 <= float(raw.evolution.min()) and float(raw.evolution.max()) < 1
        for x in (th.held, th.wound, th.cloud, th.bank, th.engaged, th.loose, th.emitted):
            assert bool(torch.isfinite(x).all()) and float(x.min()) >= 0
        assert bool((th.held[:, :th.NA].sum(1) <= raw.machines[:, dspec.kind_index["gun-turret"]] * th.params()["turret_magazines"] + 1e-3).all())

    types = fuzz(env, sim, dspec, 400, seed=8, per_step=check)
    assert bool((types[:5] > 0).all()) and int(sim.invalid_count.sum()) == 0
    assert float(sim.threat.waves.min()) >= 1 and float(seen["losses"].sum()) > 100 and float(seen["kills"].sum()) > 10
    # from the start, with short episodes: resets clear the enemy side
    sim2 = FactorySim(dspec, 32, "cpu", SimConfig(**hot), seed=14)
    env2 = MacroVecEnv(sim2, dcodec, EnvConfig(max_steps=120))
    fuzz(env2, sim2, dspec, 300, seed=9)
    assert int(sim2.invalid_count.sum()) == 0 and float(sim2.threat.emitted.max()) < 1e6
    fresh = torch.nonzero(sim2.tick == 0).flatten()
    assert bool((sim2.threat.emitted[fresh] == 0).all()) and bool((sim2.threat.losses[fresh] == 0).all())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_enemies_on_cuda(dspec, dcodec):
    sim = FactorySim(dspec, 32, "cuda", SimConfig(map_absorb=0.0, nest_share=1.0, wave_seconds=60.0, wave_min=1.0), seed=15)
    rich_state(sim, dspec, seed=5)
    env = MacroVecEnv(sim, MacroCodec(dspec, "cuda"), EnvConfig(max_steps=10**9, max_game_seconds=1e12))
    env._raw = sim.raw()
    env._state = env.codec.init_state(env._raw)
    fuzz(env, sim, dspec, 150, seed=10)
    assert int(sim.invalid_count.sum()) == 0 and float(sim.threat.waves.min()) >= 1 and float(sim.threat.kills.sum()) > 100


# ============================================================================= research switching (MacroSpec(research_switch=True))
@pytest.fixture(scope="module")
def sspec(spec):
    return MacroSpec(spec.gd, research_switch=True)


SCIENCE = {"automation-science-pack": 500, "logistic-science-pack": 500, "coal": 500}
# with these done, technologies that cost red packs and technologies that cost red and green packs are available
GREEN_TECHS = ["electronics", "steam-power", "automation-science-pack", "logistic-science-pack", "steel-processing"]


def research_state(sim, env=0):
    """(current research or None, {technology: share done} of the unfinished technologies that have been started)."""
    raw, names = sim.raw(), sim.spec.techs
    cur, tp = int(raw.research_cur[env]), raw.tech_progress
    assert bool((tp >= 0).all()) and bool((tp < 1).all()) and not bool((tp * raw.tech_done).any())
    assert cur < 0 or float(tp[env, cur]) == float(raw.research_frac[env])  # the current research: its own progress
    return (names[cur] if cur >= 0 else None), {names[i]: float(tp[env, i]) for i in torch.nonzero(tp[env]).flatten().tolist()}


def test_a_research_that_is_switched_away_from_keeps_its_progress(sspec):
    """a (red packs) runs, b (red and green packs) takes the laboratories over, a comes back and is finished, then b:
    each continues from where it was left, every unit of research is paid for with packs once and rewarded once."""
    spec = sspec
    a, b, red, green = "logistics", "engine", "automation-science-pack", "logistic-science-pack"
    ia, ib = spec.techs.index(a), spec.techs.index(b)
    assert spec.tech_packs[ia, spec.item_index[green]] == 0 and spec.tech_packs[ib, spec.item_index[green]] == 1
    labs = 2
    rate = lambda tech: labs * float(spec.lab_speed[0]) / lab_seconds(spec, tech)  # share of a technology per second
    sim = make(spec)
    sim.set_state(stock=SCIENCE, machines={"lab": labs, **POWER}, techs=GREEN_TECHS)
    codec = sim.codec
    book = {"st": codec.init_state(sim.raw()), "paid": 0.0}
    units0 = float(book["st"].research_units)  # (the technologies the state starts with)

    def go(verb, arg=None, n=1):
        for _ in range(n):
            act(sim, verb, arg)
            _, book["st"], terms = codec.step_state(book["st"], sim.raw())
            book["paid"] += float(terms["research"])
        return research_state(sim)

    assert research_state(sim) == (None, {})
    go("research", a)
    cur, prog = go("wait", n=3)
    assert cur == a and prog == pytest.approx({a: 30.5 * rate(a)})
    mask = codec.action_mask(sim.raw())[0]
    assert not mask[spec.encode_action("research", a)] and mask[spec.encode_action("research", b)]
    # b takes over: a keeps exactly what it has, b starts from nothing (and makes the half second of the action)
    left_a = prog[a]
    cur, prog = go("research", b)
    assert cur == b and prog[a] == left_a and prog == pytest.approx({a: left_a, b: 0.5 * rate(b)})
    cur, prog = go("wait", n=5)
    assert cur == b and prog[a] == left_a and prog == pytest.approx({a: left_a, b: 50.5 * rate(b)})
    assert counter(sim.raw().consumed, spec, green) == pytest.approx(50.5 * rate(b) * spec.tech_cost[ib], rel=1e-4)  # the labs work on b
    # back to a: it goes on from where it was left, b waits with what it has
    left_b = prog[b]
    cur, prog = go("research", a)
    assert cur == a and prog[b] == left_b and prog == pytest.approx({a: left_a + 0.5 * rate(a), b: left_b})
    # a needs (1 - 0.2067) / rate = 119 s more: from nothing it would need 150 s
    cur, prog = go("wait_long")
    assert cur == a and not bool(sim.raw().tech_done[0, ia])
    cur, prog = go("wait_long")
    assert cur is None and prog == {b: left_b} and bool(sim.raw().tech_done[0, ia])
    assert counter(sim.raw().consumed, spec, red) == pytest.approx(spec.tech_cost[ia] + left_b * spec.tech_cost[ib], rel=1e-4)
    # b resumes: 699 s are left of its 750 s
    cur, prog = go("research", b)
    assert cur == b and prog == pytest.approx({b: left_b + 0.5 * rate(b)})
    cur, prog = go("wait_long", n=11)
    assert cur == b and prog == pytest.approx({b: left_b + 660.5 * rate(b)}, rel=1e-4) and prog[b] > 0.94
    cur, prog = go("wait_long")
    raw = sim.raw()
    assert cur is None and prog == {} and bool(raw.tech_done[0, ia]) and bool(raw.tech_done[0, ib])
    assert float(sim.research_left.abs().sum()) == 0.0
    # every unit was paid for with packs once ...
    assert counter(raw.consumed, spec, red) == pytest.approx(spec.tech_cost[ia] + spec.tech_cost[ib], rel=1e-4)
    assert counter(raw.consumed, spec, green) == pytest.approx(spec.tech_cost[ib], rel=1e-4)
    # ... and rewarded once: the research terms of the whole story are the value of the two technologies
    value = float(spec.tech_value[ia] + spec.tech_value[ib])
    assert book["paid"] == pytest.approx(codec.rw.research_total * value / spec.total_research_value, rel=1e-4)
    assert float(book["st"].research_units) - units0 == pytest.approx(float(spec.tech_cost[ia] + spec.tech_cost[ib]), rel=1e-5)


def test_research_switching_is_decided_env_by_env(sspec):
    """One batch, five stories: switch, stay, switch and switch back, start late, no laboratory."""
    spec = sspec
    a, b = "logistics", "radar"  # both cost red packs
    sa, sb = lab_seconds(spec, a), lab_seconds(spec, b)
    sim = make(spec, 5)
    sim.set_state(stock=SCIENCE, machines={"lab": 1, **POWER}, techs=GREEN_TECHS)
    sim.set_state(4, machines={"lab": 0})
    A, B, W = spec.encode_action("research", a), spec.encode_action("research", b), spec.A_WAIT
    state = lambda: [research_state(sim, e) for e in range(5)]
    sim.step(torch.tensor([A, A, B, W, A]))
    assert sim.last_valid.tolist() == [True, True, True, True, False]  # no research without a laboratory
    sim.step(torch.tensor([W, W, W, W, W]))
    assert state() == [(a, pytest.approx({a: 10.5 / sa})), (a, pytest.approx({a: 10.5 / sa})), (b, pytest.approx({b: 10.5 / sb})), (None, {}), (None, {})]
    sim.step(torch.tensor([B, W, A, A, W]))
    assert bool(sim.last_valid.all())
    assert state() == [(b, pytest.approx({a: 10.5 / sa, b: 0.5 / sb})), (a, pytest.approx({a: 20.5 / sa})),
                       (a, pytest.approx({a: 0.5 / sa, b: 10.5 / sb})), (a, pytest.approx({a: 0.5 / sa})), (None, {})]
    sim.step(torch.tensor([B, B, B, W, W]))
    assert sim.last_valid.tolist() == [False, True, True, True, True]  # env 0: b is the current research already
    assert state() == [(b, pytest.approx({a: 10.5 / sa, b: 1.0 / sb})), (b, pytest.approx({a: 20.5 / sa, b: 0.5 / sb})),
                       (b, pytest.approx({a: 0.5 / sa, b: 11.0 / sb})), (a, pytest.approx({a: 10.5 / sa})), (None, {})]
    assert sim.invalid_count.tolist() == [1, 0, 0, 0, 1]
    # a new episode starts without anything left over; the other envs keep theirs
    left = sim.research_left.clone()
    assert bool((left[:3].sum(1) > 0).all())
    sim.reset(torch.tensor([0, 2]))
    assert state()[0] == (None, {}) and state()[2] == (None, {}) and state()[1][0] == b
    assert torch.equal(sim.research_left[[1, 3, 4]], left[[1, 3, 4]]) and float(sim.research_left[[0, 2]].abs().sum()) == 0.0


def test_without_research_switching_a_running_research_holds_the_laboratories(spec):
    """The default MDP: RESEARCH during a research is invalid and changes nothing; tech_progress is filled all the same."""
    a, b = "logistics", "radar"
    sim = make(spec)
    sim.set_state(stock=SCIENCE, machines={"lab": 1, **POWER}, techs=GREEN_TECHS)
    assert not spec.research_switch
    act(sim, "research", a)
    act(sim, "wait")
    assert research_state(sim) == (a, pytest.approx({a: 10.5 / lab_seconds(spec, a)}))
    raw = sim.raw()
    assert not sim.codec.action_mask(raw)[0, spec.research_slice].any()
    act(sim, "research", b, check=False)  # (past the mask)
    assert not bool(sim.last_valid[0]) and int(sim.invalid_count[0]) == 1
    # only time has passed: a went on for the half second of the refused action
    assert research_state(sim) == (a, pytest.approx({a: 11.0 / lab_seconds(spec, a)}))
    assert float(sim.research_left.abs().sum()) == 0.0
    act(sim, "wait_long", n=5)
    assert research_state(sim) == (None, {}) and bool(sim.raw().tech_done[0, spec.techs.index(a)])


@pytest.mark.parametrize("defence", [False, True])
def test_fuzz_with_research_switching(spec, defence):
    """Random valid actions under the variant's mask: the simulator accepts every one (mask => precondition), a
    switch makes the chosen technology the current one and leaves the other its progress, no progress is ever lost.
    Also on the defence spec, while attack groups arrive every minute and laboratories are destroyed."""
    spec = MacroSpec(spec.gd, defence=defence, research_switch=True)
    codec = MacroCodec(spec)
    hot = dict(map_absorb=0.0, nest_share=(0.5, 1.0), wave_seconds=(60.0, 120.0), wave_min=1.0) if defence else {}
    sim = make(spec, 48, seed=16, cfg=SimConfig(**hot))
    rich_state(sim, spec, seed=6)
    late = [spec.techs.index(t) for t in spec.techs if spec.tech_packs[spec.techs.index(t), spec.item_index["logistic-science-pack"]] > 0]
    sim.tech_done[:, late[len(late) // 2:]] = False  # leave research to do: something is available nearly everywhere
    done0 = int(sim.tech_done.sum())
    env = MacroVecEnv(sim, codec, EnvConfig(max_steps=10**9, max_game_seconds=1e12))
    env._raw = sim.raw()
    env._state = codec.init_state(env._raw)
    assert env.obs_dim == codec.obs_dim + spec.n_actions
    seen = {"cur": env.raw.research_cur.clone(), "frac": env.raw.research_frac.clone(), "units": codec.research_units(env.raw),
            "value": codec.research_value(env.raw), "switches": 0, "resumed": 0}

    def check(i, a, done):
        raw = env.raw
        tp, cur = raw.tech_progress, raw.research_cur
        assert bool((tp >= 0).all()) and bool((tp < 1).all()) and not bool((tp * raw.tech_done).any())
        has = cur >= 0
        assert torch.equal(tp.gather(1, cur.clamp(min=0).unsqueeze(1))[:, 0][has], raw.research_frac[has])
        tech = sim.act_tech[a]
        switched = (sim.act_type[a] == 4) & (seen["cur"] >= 0) & ~done
        done_now = raw.tech_done.gather(1, tech.unsqueeze(1))[:, 0]
        assert bool(((cur == tech) | done_now)[switched].all())  # the chosen technology runs (or was a moment from being finished)
        old = tp.gather(1, seen["cur"].clamp(min=0).unsqueeze(1))[:, 0]
        assert torch.equal(old[switched], seen["frac"][switched])  # ... and the interrupted one has what it had
        units, value = codec.research_units(raw), codec.research_value(raw)
        # The measure never falls, not by a rounding error: the reward pays its rises, so a dip that is made up again would be paid twice.
        assert bool((units >= seen["units"])[~done].all()) and bool((value >= seen["value"])[~done].all())
        seen["switches"] += int(switched.sum())
        seen["resumed"] += int((switched & (raw.research_frac > 0.02) & ~done_now).sum())
        seen.update(cur=cur.clone(), frac=raw.research_frac.clone(), units=units, value=value)

    types = fuzz(env, sim, spec, 400, seed=9, per_step=check)
    assert bool((types[:5] > 0).all()) and int(sim.invalid_count.sum()) == 0
    assert seen["switches"] > 500 and seen["resumed"] > 50, seen
    assert float(sim.research_left.sum()) > 0 and int(sim.tech_done.sum()) > done0  # research is left waiting, research gets done
    assert not defence or float(sim.threat.losses.sum()) > 100


@pytest.mark.parametrize("defence", [False, True])
def test_without_a_switch_research_switching_plays_the_default_game(spec, defence):
    """The variant differs from the default MDP in one thing: what a RESEARCH given during a research does.  Played
    with actions that the default mask allows - never such a RESEARCH - the two are the same game bit for bit:
    simulator state, RawObs, the default's part of the observation; and they pay the same reward."""
    base = MacroSpec(spec.gd, defence=defence)
    var = MacroSpec(spec.gd, defence=defence, research_switch=True)
    envs = []
    for sp in (base, var):
        sim = make(sp, 8, seed=18, cfg=SimConfig())
        open_techs = [t for t in sp.techs if sp.techs.index(t) in sp.research_techs]
        sim.set_state(stock={**{p: 3000.0 for p in sp.science_packs}, "coal": 3000.0}, machines={"lab": 30, **POWER},
                      techs=[t for t in sp.techs if t not in open_techs])  # everything is left to research, and the means to do it
        env = MacroVecEnv(sim, MacroCodec(sp), EnvConfig(max_steps=200, max_game_seconds=1e12))  # (an episode end is part of it)
        env._raw = sim.raw()
        env._state = env.codec.init_state(env._raw)
        envs.append(env)
    eb, ev = envs
    (ob, mb), (ov, mv) = eb._observe(), ev._observe()
    D, T, rs = eb.codec.obs_dim, base.n_techs, base.research_slice
    assert ev.codec.obs_dim == D + T and ev.obs_dim == eb.obs_dim + T
    other = torch.ones(base.n_actions, dtype=torch.bool)
    other[rs] = False
    g = torch.Generator().manual_seed(8)
    paid = torch.zeros(2, 8, dtype=torch.float64)
    researches = wider = ended = 0
    for step in range(250):
        # the observation: the default's features, then where every technology stands (then the mask)
        assert torch.equal(ov[:, :D], ob[:, :D]) and torch.equal(ov[:, D:D + T], ev.raw.tech_progress), step
        # the mask: equal outside the research actions; there the variant offers what the default offers, and the switches
        assert torch.equal(mv[:, other], mb[:, other]) and bool((mv | ~mb).all()), step
        wider += int((mv & ~mb).any(1).sum())
        only_research = torch.zeros_like(mb)
        only_research[:, rs] = mb[:, rs]
        prefer = (torch.rand(8, generator=g) < 0.5) & mb[:, rs].any(1)  # a new research half of the times one may be started
        a = torch.multinomial(torch.where(prefer.unsqueeze(1), only_research, mb).float(), 1, generator=g)[:, 0]
        researches += int(((a >= rs.start) & (a < rs.stop)).sum())
        ob, mb, _, db, ib = eb.step(a)
        ov, mv, _, dv, iv = ev.step(a)
        ended += int(db.sum())
        assert torch.equal(eb.backend.S, ev.backend.S) and torch.equal(db, dv), step
        for f in vars(eb.raw):
            assert torch.equal(getattr(eb.raw, f), getattr(ev.raw, f)), (step, f)
        assert float(ev.backend.research_left.abs().sum()) == 0.0  # nothing is ever left waiting
        for k, term in ib["terms"].items():
            if k == "research":  # two formulas for the same number: they differ by float32 rounding
                assert torch.allclose(term, iv["terms"][k], rtol=0, atol=1e-5), step
            else:
                assert torch.equal(term, iv["terms"][k]), (step, k)
        paid[0] += ib["terms"]["research"].double()
        paid[1] += iv["terms"]["research"].double()
    assert int(eb.backend.invalid_count.sum()) == 0 and int(ev.backend.invalid_count.sum()) == 0
    assert researches > 100 and wider > 1000 and ended == 8, (researches, wider, ended)  # many researches, and the variant offered switches all along
    assert float(paid[0].min()) > 1.0 and torch.allclose(paid[0], paid[1], rtol=1e-5, atol=0)


def test_the_simulator_and_the_codec_are_of_one_spec(spec, sspec, codec):
    """Research switching changes no tensor shape, so a simulator of one variant under the mask of the other would run -
    and refuse the switches the mask offers (or never be offered the ones it could do).  It is refused instead."""
    scodec = MacroCodec(sspec)
    with pytest.raises(ValueError, match="another spec"):
        FactorySim(spec, 1, "cpu", SimConfig.deterministic(), codec=scodec)
    with pytest.raises(ValueError, match="another spec"):
        FactorySim(sspec, 1, "cpu", SimConfig.deterministic(), codec=codec)
    with pytest.raises(ValueError, match="different specs"):
        MacroVecEnv(make(spec), scodec)
    with pytest.raises(ValueError, match="different specs"):
        MacroVecEnv(make(sspec), codec)
    # a spec built a second time is the same MDP (same fingerprint)
    again = MacroSpec(spec.gd, research_switch=True)
    assert again is not sspec and FactorySim(again, 1, "cpu", SimConfig.deterministic(), codec=scodec).codec is scodec
    assert MacroVecEnv(make(again), scodec).spec is sspec and MacroVecEnv(make(spec), codec).spec is spec


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_research_switching_on_cuda(sspec):
    cpu, acts = run_fixed(sspec, "cpu", seed=17, steps=150)
    gpu, _ = run_fixed(sspec, "cuda", seed=17, steps=150, actions=acts)
    assert int(cpu.invalid_count.sum()) == 0 and int(gpu.invalid_count.sum()) == 0
    ra, rb = cpu.raw(), gpu.raw().to("cpu")
    for f in vars(ra):
        x, y = getattr(ra, f), getattr(rb, f)
        assert x.dtype == y.dtype and torch.allclose(x.double(), y.double(), rtol=2e-4, atol=2e-3), f
    assert float(cpu.research_left.sum()) > 0 and torch.allclose(cpu.research_left, gpu.research_left.cpu(), rtol=2e-4, atol=2e-3)


# ============================================================================= logistics (MacroSpec(logistics=...))
@pytest.mark.parametrize("defence", [False, True])
@pytest.mark.parametrize("stage", ["inserters", "belts", "robots"])
def test_fuzz_with_the_logistics_variants(spec, stage, defence):
    """Wave 1 gives the simulator the variant's vocabulary and fields, no new dynamics: random valid actions under the
    variant's mask are all accepted (mask => precondition), the new items are crafted and made by assemblers like any
    other, and the measured features read zero ("not measured") throughout."""
    sp = MacroSpec(spec.gd, defence=defence, logistics=stage, _unlanded=True)  # (the later stages stay under test, built privately)
    codec = MacroCodec(sp)
    sim = make(sp, 32, seed=21, cfg=SimConfig())
    rich_state(sim, sp, seed=7)
    env = MacroVecEnv(sim, codec, EnvConfig(max_steps=10**9, max_game_seconds=1e12))
    env._raw = sim.raw()
    env._state = codec.init_state(env._raw)
    assert env.obs_dim == codec.obs_dim + sp.n_actions and codec.logistics_dim > 0

    def check(i, a, done):
        raw = env.raw
        for f in ("idle_cause", "flow_eta", "site_dist", "ore_dist", "water_dist", "base_extent", "skill_record", "builder_busy",
                  "link_tiles", "entities_per_pack"):
            x = getattr(raw, f)
            assert x.shape[0] == 32 and not bool(x.any()), (i, f)

    types = fuzz(env, sim, sp, 250, seed=3, per_step=check)
    assert bool((types[:5] > 0).all()) and int(sim.invalid_count.sum()) == 0
    made = [sp.item_index[i] for i in sp.logistics_items]
    assert float(sim.produced[:, made].sum()) > 0  # the new items are made, by hand and by assemblers, like any other


def test_the_simulator_of_one_logistics_stage_refuses_the_codec_of_another(spec):
    lspec, bspec = MacroSpec(spec.gd, logistics="inserters"), MacroSpec(spec.gd, logistics="belts", _unlanded=True)
    with pytest.raises(ValueError, match="another spec"):
        FactorySim(spec, 1, "cpu", SimConfig.deterministic(), codec=MacroCodec(lspec))
    with pytest.raises(ValueError, match="another spec"):
        FactorySim(lspec, 1, "cpu", SimConfig.deterministic(), codec=MacroCodec(bspec))
    with pytest.raises(ValueError, match="different specs"):
        MacroVecEnv(make(lspec), MacroCodec(bspec))
    with pytest.raises(ValueError, match="different specs"):
        MacroVecEnv(make(spec), MacroCodec(lspec))
    again = MacroSpec(spec.gd, logistics="inserters")
    assert again is not lspec and MacroVecEnv(make(again), MacroCodec(lspec)).spec is lspec


def test_the_default_simulator_reports_the_new_fields_as_zeros(spec):
    """The default spec's RawObs has the new fields too, with their shapes and all zero.  (That the default game itself is
    unchanged is PEACEFUL_FINGERPRINT above and the stored-batch check in tests/test_spec.py.)"""
    sim = make(spec, 4, seed=1, cfg=SimConfig())
    raw = sim.raw()
    assert raw.idle_cause.shape == (4, spec.n_kinds, 4) and raw.flow_eta.shape == (4, spec.n_items)
    assert raw.ore_dist.shape == (4, len(RESOURCES)) and raw.base_extent.shape == (4, 2) and raw.builder_busy.shape == (4,)
    for f in ("idle_cause", "flow_eta", "site_dist", "ore_dist", "water_dist", "base_extent", "skill_record", "builder_busy",
              "link_tiles", "entities_per_pack"):
        assert not bool(getattr(raw, f).any()), f


# ============================================================================= landfill (MacroSpec(landfill=True), issue 36)
def test_a_field_across_water_takes_its_landfill_with_the_first_pumpjack_and_the_default_has_no_such_field(spec):
    """``SimConfig.oil_fill_share`` / ``oil_fill_tiles`` under ``MacroSpec(landfill=True)``: the line to a further oil field that lies across
    water takes landfill as well as poles, charged once with the field's first pumpjack; the BUILD is refused, as the codec masks it, until
    the tiles are in stock.  Without the spec's setting the share does nothing, and with it the maps are the ones they were."""
    from factorio_rl.sim.factory_sim import SURVEYED_OIL_FILL

    sp = MacroSpec(spec.gd, landfill=True)
    codec = MacroCodec(sp)
    mix = dict(oil_fields=(0.08, 0.42, 0.35, 0.15))
    sim = FactorySim(sp, 2048, "cpu", SimConfig(**mix, oil_fill_share=SURVEYED_OIL_FILL), seed=3)
    sim.reset()
    f = sim.oil_fill
    assert not f[:, 0].any() and 0.05 < float((f.sum(1) > 0).float().mean()) < 0.13  # never the first field; 6 % of 1.6 further fields a map
    assert float(f[f > 0].min()) >= 1 and float(f[f > 0].max()) <= 15 and bool((f == f.floor()).all())
    assert not sim.raw().landfill_need.any()  # nothing until the pumpjacks reach that field
    plain = FactorySim(sp, 2048, "cpu", SimConfig(**mix), seed=3)
    plain.reset()
    assert not plain.oil_fill.any() and torch.equal(plain.slots, sim.slots) and torch.equal(plain.oil_line, sim.oil_line) and torch.equal(plain.S, sim.S)
    off = FactorySim(spec, 8, "cpu", SimConfig(**mix, oil_fill_share=1.0), seed=3)  # the default spec: no landfill item, no such field
    off.reset()
    assert not off.oil_fill.any() and off.raw().landfill_need.shape == (8, 0)  # not reported

    # three fields of three wells, the second across water with five tiles
    e, kp, act, fi = 0, sp.kind_index["pumpjack:crude-oil"], sp.encode_action("build", "pumpjack:crude-oil"), sp.item_index["landfill"]
    sim.set_state(e, techs=list(sp.techs), stock={"pumpjack": 30, "small-electric-pole": 200, "landfill": 4}, slots={"crude-oil": 9})
    sim.oil_cum[e] = torch.tensor([3.0, 6.0, 9.0, 9.0])
    sim.oil_line[e] = torch.tensor([10.0, 40.0, 30.0, 0.0])
    sim.oil_fill[e] = torch.tensor([0.0, 5.0, 0.0, 0.0])
    sim.oil_paid[e] = 0.0
    a = torch.zeros(sim.num_envs, dtype=torch.long)
    a[e] = act
    seen = []
    for n in range(9):
        sim.set_state(e, stock={"small-electric-pole": 200})
        raw = sim.raw()
        need, legal = float(raw.landfill_need[e, kp]), bool(codec.action_mask(raw)[e, act])
        assert int((raw.landfill_need[e] > 0).sum()) == (1 if need else 0)  # the pumpjack kind only
        if n == 3:  # the first pumpjack of the second field: 5 tiles, 4 in stock
            assert (need, float(raw.pole_need[e, kp]), legal) == (5.0, 40.0, False)
            bad = int(sim.invalid_count[e])
            sim.step(a)  # refused by the simulator as well: nothing is built and nothing is taken
            assert int(sim.invalid_count[e]) == bad + 1 and float(sim.machines[e, kp]) == 3 and float(sim.S[e, fi]) == 4
            sim.set_state(e, stock={"landfill": 7, "small-electric-pole": 200})
            raw = sim.raw()
            assert bool(codec.action_mask(raw)[e, act])
        before = float(sim.S[e, fi])
        sim.step(a)
        assert bool(sim.last_valid[e]) and float(sim.machines[e, kp]) == n + 1
        seen.append((need, before - float(sim.S[e, fi])))
    assert seen == [(0.0, 0.0)] * 3 + [(5.0, 5.0)] + [(0.0, 0.0)] * 5  # charged once, with the line; the third field is on land
    assert float(sim.S[e, fi]) == 2.0

