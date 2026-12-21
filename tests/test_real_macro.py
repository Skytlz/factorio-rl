"""The macro executor in the real game (``RealBackend`` + mod/factorio_rl_bridge/scripts/macro*.lua).

Every test drives a headless Factorio server through the same interface the agent uses and
compares what the *game* reports with docs/MACRO_SPEC.md.  The technologies and items a
late-game test needs are handed over with the test-only ``cheat`` op; every placement,
all production, electricity, research and the rocket are real engine mechanics.

Instance ids 20-22.  The whole file takes about three minutes.
"""
import json
import sys
from collections import Counter
from dataclasses import fields
from pathlib import Path

import pytest
import torch

from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv
from factorio_rl.envs.real_backend import RealBackend, RealConfig
from factorio_rl.spec import DUR_CRAFT, DUR_MINE, DUR_WAIT, DUR_WAIT_LONG, RESOURCES, MacroCodec, MacroSpec, RawObs

pytestmark = pytest.mark.factorio

SEED = 1234


@pytest.fixture(scope="module")
def spec():
    return MacroSpec()


@pytest.fixture(scope="module")
def codec(spec):
    return MacroCodec(spec)


@pytest.fixture(scope="module")
def backend(spec):
    """One game on a fixed map; every test starts with ``backend.reset()``."""
    be = RealBackend(spec, 1, instance_ids=[20], seed=SEED, cfg=RealConfig(reseed=False))
    yield be
    be.close()


class Game:
    """Small helper around one env of a backend: named actions, named lookups."""

    def __init__(self, backend: RealBackend, codec: MacroCodec, env: int = 0):
        self.be, self.codec, self.spec, self.env = backend, codec, codec.spec, env
        pole_names = {self.spec.items[i] for i in self.spec.pole_idx.tolist()}
        self.pole_makers = torch.tensor([k.recipe in pole_names for k in self.spec.kinds])

    @property
    def raw(self) -> RawObs:
        return self.be.raw().index(slice(self.env, self.env + 1))

    def do(self, verb, arg=None, n=1):
        for _ in range(n):
            assert self.valid(verb, arg), f"{verb}({arg}) is masked out"
            self.be.do(self.env, verb, arg)
            assert self.be.rejected_actions[self.env] == 0, self.be.last_reject[self.env]
        return self.raw

    def valid(self, verb, arg=None) -> bool:
        return bool(self.codec.action_mask(self.raw)[0, self.spec.encode_action(verb, arg)])

    def stock(self, item) -> float:
        return float(self.raw.stock[0, self.spec.item_index[item]])

    def produced(self, item) -> float:
        return float(self.raw.produced[0, self.spec.item_index[item]])

    def consumed(self, item) -> float:
        return float(self.raw.consumed[0, self.spec.item_index[item]])

    def machines(self, kind) -> float:
        return float(self.raw.machines[0, self.spec.kind_index[kind]])

    def working(self, kind) -> float:
        return float(self.raw.working[0, self.spec.kind_index[kind]])

    def pole_need(self, kind) -> int:
        return int(self.raw.pole_need[0, self.spec.kind_index[kind]])

    def tech(self, name) -> bool:
        return bool(self.raw.tech_done[0, self.spec.techs.index(name)])

    def t(self) -> float:
        return float(self.raw.t[0])

    def build(self, kind, n=1):
        """BUILD and check its cost: one machine item, the announced number of poles, a chest for drills."""
        s = self.spec
        k = s.kind_index[kind]
        for _ in range(n):
            before = self.raw
            need = int(before.pole_need[0, k])
            self.do("build", kind)
            after = self.raw
            assert after.machines[0, k] == before.machines[0, k] + 1
            spent = before.stock[0] - after.stock[0]
            quiet = int(before.queue_len[0]) == 0  # no hand craft delivers during the step
            if quiet and not after.machines[0, self.pole_makers].any():  # ... and no machine makes poles
                if s.kinds[k].role == "generator":
                    # an engine never requires poles, but one that no pole supplies yet is wired
                    # up from the stockpile at once when the poles are there (at most a few)
                    assert need == 0 and 0 <= float(spent[s.pole_idx].sum()) <= 6, f"{kind}: spent {spent[s.pole_idx]}"
                else:
                    assert float(spent[s.pole_idx].sum()) == need, f"{kind}: pole_need {need}"
            if quiet and not before.machines[0].any():
                assert float(spent[s.chest_idx].sum()) == (1.0 if s.kind_needs_chest[k] else 0.0)
                assert spent[int(s.kind_item[k])] == 1.0
        return self.raw


@pytest.fixture()
def game(backend, codec):
    backend.reset()
    backend.rejected_actions[0] = 0
    return Game(backend, codec)


POWER_TECHS = ["electronics", "steam-power", "automation-science-pack"]


# ----------------------------------------------------------------------------- reset / observation
def test_reset_gives_the_spec_start_state(game, spec, codec):
    raw, blank = game.raw, codec.blank_raw(1)
    for f in fields(RawObs):
        a, b = getattr(raw, f.name), getattr(blank, f.name)
        assert a.shape == b.shape and a.dtype == b.dtype, f.name
    assert raw.t.item() == 0.0
    assert torch.equal(raw.stock, blank.stock)  # START_ITEMS
    for name in ("produced", "consumed", "machines", "working", "power_cap", "power_demand", "queue_time", "rocket_parts", "research_frac"):
        assert not getattr(raw, name).any(), name
    assert not raw.tech_done.any() and raw.research_cur.item() == -1 and raw.queue_len.item() == 0
    assert raw.power_sat.item() == 1.0 and not raw.rocket_ready.item() and not raw.launched.item()
    # the world of this seed: starting patches, oil far away, water and trees
    info = game.be.reset_info[0]
    assert info["map_seed"] == SEED and info["wells"] >= 3 and info["nearest_well"] > 100 and info["offshore_sites"] >= 1
    assert raw.mine_ok.all()
    assert (raw.ore[0, :4] > 1e5).all() and 1.0 < raw.ore[0, 4].item() < 100.0  # crude oil: summed yield
    assert (raw.spots_free[0, :4] >= 10).all() and raw.spots_free[0, 4].item() == info["wells"]
    assert raw.site_ok.all()
    # no pole exists yet: any electric consumer starts the network with one pole; nothing else needs poles
    electric = torch.as_tensor(spec.kind_is_electric)
    assert (raw.pole_need[0, electric] == 1).all() and (raw.pole_need[0, ~electric] == 0).all()
    # the mask of the very first decision
    assert game.valid("wait") and game.valid("mine", "wood") and game.valid("craft", "iron-gear-wheel")
    assert game.valid("build", "stone-furnace:iron-plate")
    assert not game.valid("build", "burner-mining-drill:iron-ore")  # no chest yet
    assert not game.valid("build", "lab") and not game.valid("launch") and not game.valid("research", "automation")


def test_mining_crafting_and_durations_are_exact(game, spec, codec):
    ix = spec.item_index
    ore0 = game.raw.ore[0].clone()
    raw = game.do("mine", "iron-ore")
    assert raw.t.item() == DUR_MINE / 60
    assert game.stock("iron-ore") == 5 == game.produced("iron-ore") and raw.ore[0, 0] == ore0[0] - 5
    raw = game.do("mine", "wood")
    assert game.stock("wood") == 1 + 36 and game.produced("wood") == 36
    raw = game.do("mine", "stone")
    assert game.stock("stone") == 5 and raw.ore[0, RESOURCES.index("stone")] == ore0[3] - 5
    assert raw.t.item() == 3 * DUR_MINE / 60
    # a hand craft with an intermediate: transport belt = gear (2 plates) + plate
    h = torch.tensor([spec.hand_index["transport-belt"]])
    ok, consume, gain, seconds = codec.craft_execute(raw.stock, raw.tech_done, h)
    assert ok.item() and seconds.item() == pytest.approx(1.0)
    before = raw.stock.clone()
    raw = game.do("craft", "transport-belt")
    assert raw.t.item() == pytest.approx(3 * DUR_MINE / 60 + DUR_CRAFT / 60)
    assert raw.stock[0, ix["iron-plate"]] == before[0, ix["iron-plate"]] - consume[0, ix["iron-plate"]] == 5
    assert raw.queue_len.item() == 1 and raw.queue_time.item() == pytest.approx(seconds.item() - DUR_CRAFT / 60, abs=0.06)
    assert not game.valid("craft", "burner-mining-drill")  # 5 plates left: not enough for 3 gears + 3 plates
    raw = game.do("wait")
    assert torch.equal(raw.stock, before - consume + gain)
    assert raw.queue_len.item() == 0 and raw.queue_time.item() == 0
    # the executor counts hand crafts like the game does for a player (intermediates included)
    assert game.produced("transport-belt") == 2 and game.produced("iron-gear-wheel") == 1
    assert game.consumed("iron-plate") == 3 and game.consumed("iron-gear-wheel") == 1
    assert raw.t.item() == pytest.approx((3 * DUR_MINE + DUR_CRAFT + DUR_WAIT) / 60)


# ----------------------------------------------------------------------------- burner economy (no cheats)
def test_burner_drill_and_furnace_run_on_real_fuel(game, spec):
    game.do("mine", "wood")
    game.do("craft", "wooden-chest")
    game.do("wait")
    assert game.valid("build", "burner-mining-drill:iron-ore")
    game.build("burner-mining-drill:iron-ore")
    game.build("stone-furnace:iron-plate")
    assert game.stock("burner-mining-drill") == 0 and game.stock("stone-furnace") == 0 and game.stock("wooden-chest") == 0
    game.do("mine", "coal")
    t0, mined0 = game.t(), game.produced("iron-ore")
    raw = game.do("wait_long", n=3)
    assert raw.t.item() == pytest.approx(t0 + 3 * DUR_WAIT_LONG / 60)
    # a burner drill mines 0.25 ore/s (spec.kind_rate), the furnace smelts 0.3125/s
    k_drill = spec.kind_index["burner-mining-drill:iron-ore"]
    mined = game.produced("iron-ore")
    assert mined - mined0 == pytest.approx(180 * spec.kind_rate[k_drill], abs=1.5)
    plates = game.produced("iron-plate")
    assert mined - 6 <= plates <= mined  # the rest is on its way: chest, furnace input, being smelted
    assert 8 + plates - 1 <= game.stock("iron-plate") <= 8 + plates  # nothing consumes them
    assert game.working("burner-mining-drill:iron-ore") == 1
    # fuel: coal first, then wood (FUEL_PRIORITY); burnt fuel shows up as consumption
    assert game.stock("coal") == 0 and game.consumed("coal") == 5 and game.consumed("wood") >= 2 + 4
    in_fuel_slots = 37 - game.consumed("wood") - game.stock("wood")  # wood consumed = 2 (chest) + burnt
    assert 0 <= in_fuel_slots <= 2
    # trigger technology of the real game: 50 iron plates -> steam-power
    assert not game.tech("steam-power")
    game.do("wait_long", n=2)
    assert game.produced("iron-plate") >= 50 and game.tech("steam-power")
    info = game.be.info(0, entities=True)
    status = {e["kind"]: e["status"] for e in info["entities"]}
    assert status["burner-mining-drill:iron-ore"] == "working"
    assert status["stone-furnace:iron-plate"] in ("working", "no_ingredients")  # it is faster than one drill
    assert info["rejects"] == 0 and info["poles"] == 0


def test_a_planned_drill_site_that_runs_dry_is_replaced(game, spec):
    """The ore under the next drill slot disappears (here: removed by script, as mining would):
    the plan moves to another slot and the BUILD still succeeds."""
    be = game.be
    key = "ore:iron-ore:2b"  # burner drill (2x2) on iron ore
    x0, y0, x1, y1 = be.info(0, sites=True)["sites"][key]["fp"]
    spots = game.raw.spots_free[0, 0].item()
    # deplete() raises on_resource_depleted, exactly like the last unit being mined
    n = int(be.instances[0].lua(
        f"local n = 0 for _, e in pairs(game.surfaces.nauvis.find_entities_filtered{{area = {{{{{x0 - 2}, {y0 - 2}}}, {{{x1 + 3}, {y1 + 3}}}}}, "
        "type = 'resource'}) do e.deplete() n = n + 1 end rcon.print(n)"))
    assert n >= 4
    game.do("wait")
    site = be.info(0, sites=True)["sites"][key]
    assert site and site["fp"] != [x0, y0, x1, y1]
    assert game.raw.site_ok[0, spec.kind_index["burner-mining-drill:iron-ore"]]
    assert game.raw.spots_free[0, 0].item() < spots
    be.cheat(0, items={"wooden-chest": 1})
    game.build("burner-mining-drill:iron-ore")
    be.cheat(0, items={"coal": 5})
    game.do("wait_long")
    assert game.produced("iron-ore") >= 10  # the drill on the new slot mines


def test_drills_move_on_when_their_ore_is_exhausted(game, spec):
    """Ore is one pool per resource in the macro MDP: a drill whose slot is mined out is moved
    (with its chest, without cost) to the next free slot - an electric one to a supplied slot."""
    be = game.be
    be.cheat(0, techs=POWER_TECHS + ["electric-mining-drill"],
             items={"offshore-pump": 1, "boiler": 1, "steam-engine": 1, "electric-mining-drill": 1, "wooden-chest": 2,
                    "small-electric-pole": 20, "coal": 100})
    for kind in ("offshore-pump", "boiler", "steam-engine", "burner-mining-drill:iron-ore", "electric-mining-drill:iron-ore"):
        game.build(kind)
    game.do("wait", n=2)
    kinds = ("burner-mining-drill:iron-ore", "electric-mining-drill:iron-ore")
    assert all(game.working(k) == 1 for k in kinds)
    before = {e["kind"]: e for e in be.info(0, entities=True)["entities"]}
    spots, stock = game.raw.spots_free[0, 0].item(), game.raw.stock[0].clone()
    # mine out everything under both drills (deplete() is what the last mined unit does)
    for k in kinds:
        x, y = before[k]["x"], before[k]["y"]
        be.instances[0].lua(f"for _, e in pairs(game.surfaces.nauvis.find_entities_filtered{{area = {{{{{x - 4.4}, {y - 4.4}}}, "
                            f"{{{x + 4.4}, {y + 4.4}}}}}, type = 'resource'}}) do e.deplete() end")
    raw = game.do("wait", n=3)
    info = be.info(0, entities=True)
    after = {e["kind"]: e for e in info["entities"]}
    assert info["relocated"] == 2 and info["rejects"] == 0
    for k in kinds:
        assert (after[k]["x"], after[k]["y"]) != (before[k]["x"], before[k]["y"]) and after[k]["status"] == "working", k
        assert game.machines(k) == 1 and game.working(k) == 1
    assert after["electric-mining-drill:iron-ore"]["connected"]
    assert raw.spots_free[0, 0].item() <= spots - 2
    # nothing was paid for the move
    for item in ("wooden-chest", "small-electric-pole", "burner-mining-drill", "electric-mining-drill"):
        assert raw.stock[0, spec.item_index[item]] == stock[spec.item_index[item]], item
    mined = game.produced("iron-ore")
    game.do("wait_long")
    assert game.produced("iron-ore") - mined == pytest.approx(60 * (0.25 + 0.5), abs=3)


def test_an_exhausted_drill_without_a_free_slot_is_picked_up(game, spec):
    """No slot left to move to: drill and chest come back as items and the machine count drops,
    so that the strategist sees the lost capacity and can build again elsewhere."""
    be = game.be
    kind = "burner-mining-drill:stone"
    be.cheat(0, items={"wooden-chest": 1, "coal": 20})
    game.build(kind)
    game.do("wait")
    assert game.machines(kind) == 1 and game.stock("burner-mining-drill") == 0 and game.stock("wooden-chest") == 0
    e = be.info(0, entities=True)["entities"][0]
    # every other stone slot is declared exhausted, then the ore around the drill is mined out
    be.instances[0].command("/sc __factorio_rl_bridge__ local P = storage.macro.P for _, r in ipairs(P.ore['stone']) do "
                            "if not r.used then r.dead2 = true r.dead3 = true end end P.version = P.version + 1")
    be.instances[0].lua(f"for _, r in pairs(game.surfaces.nauvis.find_entities_filtered{{area = {{{{{e['x'] - 5}, {e['y'] - 5}}}, "
                        f"{{{e['x'] + 5}, {e['y'] + 5}}}}}, type = 'resource'}}) do r.deplete() end")
    raw = game.do("wait", n=2)
    info = be.info(0, entities=True)
    assert info["picked_up"] == 1 and info["relocated"] == 0 and not info["entities"] and info["machines"] == 0
    assert game.machines(kind) == 0 and game.working(kind) == 0
    assert game.stock("burner-mining-drill") == 1 and game.stock("wooden-chest") == 1
    assert not raw.site_ok[0, spec.kind_index[kind]] and not game.valid("build", kind)
    assert game.valid("build", "burner-mining-drill:iron-ore")  # the drill can go to work on another resource


def test_a_burner_drill_gets_at_the_whole_slot(game, spec):
    """A burner drill mines 2x2 tiles; when they are empty the executor gathers the rest of the
    slot's ore (what an electric drill there would reach) under it, so no ore is stranded."""
    be = game.be
    kind = "burner-mining-drill:iron-ore"
    be.cheat(0, items={"wooden-chest": 1, "coal": 50})
    game.build(kind)
    game.do("wait")
    e0 = be.info(0, entities=True)["entities"][0]
    x, y = e0["x"], e0["y"]
    count = ("local n, a = 0, 0 for _, e in pairs(game.surfaces.nauvis.find_entities_filtered{area = {{%f, %f}, {%f, %f}}, "
             "name = 'iron-ore'}) do n = n + 1 a = a + e.amount end rcon.print(n .. ' ' .. a)")
    around = lambda r: [int(v) for v in be.instances[0].lua(count % (x - r, y - r, x + r, y + r)).split()]
    tiles_slot, ore_slot = around(3.4)
    assert tiles_slot > 4
    # the four tiles under the drill are mined out
    be.instances[0].lua(f"for _, e in pairs(game.surfaces.nauvis.find_entities_filtered{{area = {{{{{x - 0.9}, {y - 0.9}}}, "
                        f"{{{x + 0.9}, {y + 0.9}}}}}, name = 'iron-ore'}}) do e.destroy() end")
    assert around(0.9) == [0, 0] and 0 < around(3.4)[1] < ore_slot
    wide = around(8.4)[1]
    mined0 = game.produced("iron-ore")
    game.do("wait", n=3)
    info = be.info(0, entities=True)
    e1 = info["entities"][0]
    assert info["gathered"] == 1 and info["relocated"] == 0 and (e1["x"], e1["y"]) == (x, y)
    assert e1["status"] == "working" and game.working(kind) == 1
    tiles_under, ore_under = around(0.9)
    assert tiles_under == 4 and ore_under > 1000  # the rest of the slot's ore now lies under the drill
    mined = game.produced("iron-ore") - mined0
    assert mined >= 4 and around(8.4)[1] == wide - mined  # ... and none of it was lost or invented


# ----------------------------------------------------------------------------- electricity and research
def test_power_research_and_brownout(game, spec, codec):
    be = game.be
    be.cheat(0, techs=POWER_TECHS + ["advanced-material-processing", "advanced-material-processing-2"],
             items={"offshore-pump": 1, "boiler": 1, "steam-engine": 1, "lab": 1, "small-electric-pole": 30, "coal": 300,
                    "automation-science-pack": 20, "electric-furnace": 8, "copper-ore": 3000})
    game.build("offshore-pump")
    game.build("boiler")
    # Generators never *require* poles (pole_need 0, docs/MACRO_SPEC.md), but an engine that no
    # pole supplies is wired up from the stockpile as soon as the poles are there - here at once.
    poles0 = game.stock("small-electric-pole")
    assert game.pole_need("steam-engine") == 0
    game.do("build", "steam-engine")
    assert be.info(0)["pending"] == 0 and 1 <= poles0 - game.stock("small-electric-pole") <= 3
    assert game.raw.power_cap.item() == pytest.approx(min(spec.boiler_w[0], spec.generator_w[0]))
    assert game.pole_need("lab") >= 1
    assert not game.valid("research", "automation")  # no lab
    game.build("lab")
    raw = game.raw
    assert be.info(0)["pending"] == 0
    assert raw.power_cap.item() == pytest.approx(min(spec.boiler_w[0], spec.generator_w[0]))  # 1 boiler, 1 engine
    assert all(e["connected"] for e in be.info(0, entities=True)["entities"] if e["kind"] in ("lab", "steam-engine"))
    # research: 10 units of 10 s in one lab of speed 1
    ti = spec.techs.index("automation")
    assert spec.tech_cost[ti] == 10 and spec.tech_time[ti] == 10 and spec.lab_speed[0] == 1
    t0 = game.t()
    game.do("research", "automation")
    assert not game.valid("research", "logistic-science-pack")  # one research at a time
    raw = game.do("wait", n=3)
    assert raw.research_cur.item() == ti
    elapsed = game.t() - t0
    assert raw.research_frac.item() == pytest.approx(elapsed / 100.0, abs=0.02)
    assert raw.power_demand.item() == pytest.approx(60e3, rel=0.01) and raw.power_sat.item() == 1.0
    assert game.working("lab") == 1 and game.working("steam-engine") == 1
    raw = game.do("wait", n=8)
    assert game.tech("automation") and raw.research_cur.item() == -1 and game.consumed("automation-science-pack") == 10
    assert game.valid("research", "logistic-science-pack")
    # brown-out: eight electric furnaces (180 kW each) on one 900 kW steam engine.  Their poles
    # are medium ones this time (POLE_PRIORITY: small poles first, but none are left)
    be.cheat(0, items={"small-electric-pole": -game.stock("small-electric-pole"), "medium-electric-pole": 20})
    kf = "electric-furnace:copper-plate"
    game.build(kf, n=8)
    assert 0 < 20 - game.stock("medium-electric-pole") <= 8 and game.stock("small-electric-pole") == 0
    assert all(e["connected"] for e in be.info(0, entities=True)["entities"] if e["kind"] == kf)
    raw = game.do("wait", n=2)
    cap, demand, sat = raw.power_cap.item(), raw.power_demand.item(), raw.power_sat.item()
    assert cap == pytest.approx(900e3) and demand > 8 * 180e3
    assert sat == pytest.approx(cap / demand, rel=1e-3) and 0.5 < sat < 0.7
    assert game.working(kf) == pytest.approx(8 * sat, abs=0.01)  # all of them run, slowed down
    # ... and the boiler burns fuel worth the electricity generated (4 MJ per coal)
    c0, t0 = game.consumed("coal"), game.t()
    be.cheat(0, items={"copper-plate": -game.stock("copper-plate")})  # keep the output below its cap
    game.do("wait", n=4)
    burnt_w = (game.consumed("coal") - c0) * 4e6 / (game.t() - t0)
    assert burnt_w == pytest.approx(cap, rel=0.25)


@pytest.fixture()
def narrow_game(spec, codec):
    """A game on the map of `backend` with the executor's old oil search (`min_wells` 3: the survey stops at the first ring, 5 wells).
    Instance 21 also serves the two-env and research-switching tests, whenever they run."""
    with RealBackend(spec, 1, instance_ids=[21], seed=SEED, cfg=RealConfig(reseed=False, executor={"min_wells": 3})) as be:
        be.reset()
        yield Game(be, codec)


def test_pumpjacks_on_every_well_with_a_pole_line(narrow_game, spec):
    """The oil field is 354 tiles away on this map: the first pumpjack pays for the pole line,
    the others for a pole or two; one well needs a pole off the lattice (its node is under it).
    Played with `min_wells` 3, the executor's setting before 8 became the default: the first ring holds these 5 wells."""
    game = narrow_game
    be = game.be
    wells = int(game.raw.spots_free[0, RESOURCES.index("crude-oil")])
    assert wells == be.reset_info[0]["wells"] == 5
    be.cheat(0, techs=[t for t in spec.techs if t != "oil-processing"],
             items={"pumpjack": wells + 1, "small-electric-pole": 120, "offshore-pump": 1, "boiler": 1, "steam-engine": 2,
                    "coal": 200, "lab": 1})
    for kind in ("offshore-pump", "boiler", "steam-engine", "steam-engine", "lab"):
        game.build(kind)
    assert not game.tech("oil-processing")
    kp = "pumpjack:crude-oil"
    needs = []
    for _ in range(wells):
        needs.append(game.pole_need(kp))
        game.build(kp)  # checks that exactly pole_need poles are consumed
    assert 45 <= needs[0] <= 80 and max(needs[1:]) <= 5, needs
    assert needs == [60, 2, 1, 2, 1], needs  # the game is deterministic per seed
    assert not game.valid("build", kp) and not game.raw.site_ok[0, spec.kind_index[kp]]  # every well is taken
    assert game.raw.spots_free[0, RESOURCES.index("crude-oil")] == 0
    yield0 = game.raw.ore[0, RESOURCES.index("crude-oil")].item()
    raw = game.do("wait_long")
    info = be.info(0, entities=True)
    jacks = [e for e in info["entities"] if e["kind"] == kp]
    assert len(jacks) == wells and all(e["connected"] and e["status"] == "working" and e["moved"] > 0 for e in jacks)
    assert info["extra_poles"] == 1 and info["pending"] == 0
    # 10 crude oil per second and per 100 % of yield; pumping lowers the yield
    oil = game.produced("crude-oil")
    assert oil == pytest.approx(10 * yield0 * 60, rel=0.1)
    assert raw.ore[0, RESOURCES.index("crude-oil")].item() < yield0
    assert game.tech("oil-processing")  # the "mine crude oil" trigger technology


POLES_IN_WELLS = r"""
local S = storage.macro
local out = { wells = 0, used = 0, poles = {} }
for _, w in ipairs(S.P.wells) do
  out.wells = out.wells + 1
  if w.used then out.used = out.used + 1 end
  local x, y = math.floor(w.e.position.x), math.floor(w.e.position.y)
  for _, e in ipairs(S.surface.find_entities_filtered{ area = { { x - 0.9, y - 0.9 }, { x + 1.9, y + 1.9 } }, type = "electric-pole" }) do
    out.poles[#out.poles + 1] = { e.position.x, e.position.y, w.e.position.x, w.e.position.y }
  end
end
rcon.print(helpers.table_to_json(out))
"""


def test_no_pole_is_planned_inside_the_footprint_of_a_well(spec, codec):
    """A pole does not collide with a resource, so the game accepts one on a tile of a well's 3x3 footprint, and no pumpjack fits
    there afterwards (issue 30).  On seed 3002 the executor knows 24 wells in fields whose wells stand a few tiles apart; before the
    planner kept poles out of the footprints, three poles of the lines to other pumpjacks took a well each (21 of 24 built)."""
    be = RealBackend(spec, 1, instance_ids=[22], seed=3002, cfg=RealConfig(reseed=False))
    try:
        be.reset()
        game = Game(be, codec)
        wells = int(game.raw.spots_free[0, RESOURCES.index("crude-oil")])
        assert wells == be.reset_info[0]["wells"] == 24
        be.cheat(0, all_techs=True, items={"pumpjack": wells + 1, "small-electric-pole": 2000, "offshore-pump": 1, "boiler": 1,
                                           "steam-engine": 2, "coal": 200, "lab": 1})
        for kind in ("offshore-pump", "boiler", "steam-engine", "steam-engine", "lab"):
            game.build(kind)
        kp = "pumpjack:crude-oil"
        built = 0
        while game.valid("build", kp):
            game.build(kp)
            built += 1
        got = json.loads(be.instances[0].command("/sc __factorio_rl_bridge__ " + POLES_IN_WELLS, timeout=60))
        assert got["poles"] == {} or got["poles"] == [], f"poles inside a well's footprint (pole x, y, well x, y): {got['poles']}"
        assert built == got["used"] == got["wells"] == wells  # every known well got its pumpjack
        assert game.raw.spots_free[0, RESOURCES.index("crude-oil")] == 0 and be.rejected_actions[0] == 0
    finally:
        be.close()


def test_a_well_the_pole_lattice_cannot_reach_across_water_is_not_a_well_the_executor_knows(spec, codec):
    """Issue 36.  On seed 3006 the second ring holds 22 wells, and four of them stand on land that no chain of lattice nodes reaches
    from the spawn (water lies between).  They used to count in `spots_free` and in the crude-oil `ore` until the strategist had built
    on the 18 others, and then each BUILD found no pole line and gave one up: the policy was shown oil it could not have.  The survey
    now floods the lattice from the spawn and keeps only the wells a pole line can reach, so every known well gets its pumpjack."""
    be = RealBackend(spec, 1, instance_ids=[22], seed=3006, cfg=RealConfig(reseed=False))
    try:
        be.reset()
        game = Game(be, codec)
        info = be.reset_info[0]
        wells = int(game.raw.spots_free[0, RESOURCES.index("crude-oil")])
        assert (info["wells_found"], info["wells_unreachable"], info["wells"], wells) == (22, 4, 18, 18)
        be.cheat(0, all_techs=True, items={"pumpjack": wells + 1, "small-electric-pole": 2000, "offshore-pump": 1, "boiler": 1,
                                           "steam-engine": 2, "coal": 200, "lab": 1})
        for kind in ("offshore-pump", "boiler", "steam-engine", "steam-engine", "lab"):
            game.build(kind)
        kp = "pumpjack:crude-oil"
        built = 0
        while game.valid("build", kp):
            game.build(kp)
            built += 1
        got = json.loads(be.instances[0].command("/sc __factorio_rl_bridge__ " + POLES_IN_WELLS, timeout=60))
        assert built == got["used"] == got["wells"] == wells == 18  # no well was given up for want of a pole line
        assert game.raw.spots_free[0, RESOURCES.index("crude-oil")] == 0 and be.rejected_actions[0] == 0
    finally:
        be.close()


def test_with_the_landfill_setting_a_pole_line_crosses_the_water_and_the_build_is_charged_the_tiles(spec):
    """Issue 36, the setting.  Seed 3068 has one well that water cuts off from the spawn's part of the pole lattice.  Under
    ``MacroSpec(landfill=True)`` the survey keeps it (18 wells, none unreachable) after the 17 that land reaches, its pumpjack reports
    the landfill its line takes, the BUILD is masked until that is in stock, and it then lays the tiles under the poles and takes them
    from the stock."""
    sp = MacroSpec(spec.gd, landfill=True)
    lcodec = MacroCodec(sp)
    be = RealBackend(sp, 1, instance_ids=[22], seed=3068, cfg=RealConfig(reseed=False))
    try:
        be.reset()
        game = Game(be, lcodec)
        info = be.reset_info[0]
        oil, fill = RESOURCES.index("crude-oil"), sp.item_index["landfill"]
        wells = int(game.raw.spots_free[0, oil])
        assert (info["wells_found"], info["wells_unreachable"], info["wells_across_water"], info["wells"], wells) == (18, 0, 1, 18, 18)
        assert game.raw.landfill_need.shape == (1, sp.n_kinds) and not game.raw.landfill_need.any()
        be.cheat(0, all_techs=True, items={"pumpjack": wells + 1, "small-electric-pole": 2000, "offshore-pump": 1, "boiler": 1,
                                           "steam-engine": 2, "coal": 200, "lab": 1})
        for kind in ("offshore-pump", "boiler", "steam-engine", "steam-engine", "lab"):
            game.build(kind)
        kp = "pumpjack:crude-oil"
        k = sp.kind_index[kp]
        built, crossings = 0, []
        while built < wells:
            need = int(game.raw.landfill_need[0, k])
            if need:
                assert int((game.raw.landfill_need[0] > 0).sum()) == 1  # the pumpjack kind only
                assert bool(game.raw.site_ok[0, k]) and not game.valid("build", kp)  # masked for want of landfill, nothing else
                be.cheat(0, items={"landfill": need + 3})
                crossings.append((built, need))
            assert game.valid("build", kp)
            before = float(game.raw.stock[0, fill])
            game.build(kp)
            assert before - float(game.raw.stock[0, fill]) == need  # exactly the tiles of the line
            built += 1
        assert crossings == [(17, 2)] and float(game.raw.stock[0, fill]) == 3  # one line across the water, two tiles, for the last well: those by land come first
        got = json.loads(be.instances[0].command("/sc __factorio_rl_bridge__ " + POLES_IN_WELLS, timeout=60))
        assert built == got["used"] == got["wells"] == wells == 18 and be.rejected_actions[0] == 0
        assert game.raw.spots_free[0, oil] == 0
        tiles = int(be.instances[0].command("/sc __factorio_rl_bridge__ rcon.print(storage.macro.surface.count_tiles_filtered{ name = 'landfill' })", timeout=60))
        assert tiles == 2  # what the map shows
    finally:
        be.close()


def test_pumpjacks_on_the_22_wells_of_the_default_search(game, spec):
    """The same map with the executor's default search (`min_wells` 8): the survey reaches the second ring and knows 22 wells in
    several fields, so a later field costs a new pole line (129 poles for the 15th pumpjack).  The game is deterministic per seed,
    so the values are exact.

    All 22 wells are built on.  Before the planner kept poles out of the footprints of wells (issue 30) this test recorded 21: build 17
    placed a small pole at (-408.5, -531.5), inside the 3x3 footprint of the free well at (-409.5, -530.5), and that well was lost.  With
    the rule that build needs 3 poles instead of 2, and the well is the last one built (4 poles).

    Production is measured across the wait only: with nothing consuming crude oil in this test the stock reaches its cap (CAP_FLUID
    10 000), the daemon's drain stops, and most pumpjacks read `waiting_for_space_in_destination`, so the rate is about
    55 % of the uncapped 10 per second and per 100 % of yield.  (The 30-tick drain itself keeps up: with 5 pumpjacks the rate is 99.9 %.)"""
    be = game.be
    wells = int(game.raw.spots_free[0, RESOURCES.index("crude-oil")])
    assert wells == be.reset_info[0]["wells"] == 22
    be.cheat(0, techs=[t for t in spec.techs if t != "oil-processing"],
             items={"pumpjack": wells + 1, "small-electric-pole": 600, "offshore-pump": 1, "boiler": 1, "steam-engine": 2,
                    "coal": 200, "lab": 1})
    for kind in ("offshore-pump", "boiler", "steam-engine", "steam-engine", "lab"):
        game.build(kind)
    assert not game.tech("oil-processing")
    kp = "pumpjack:crude-oil"
    needs = []
    while game.valid("build", kp):
        needs.append(game.pole_need(kp))
        game.build(kp)  # checks that exactly pole_need poles are consumed
    assert needs == [60, 2, 1, 2, 1, 27, 0, 1, 1, 1, 1, 1, 1, 3, 129, 3, 3, 1, 0, 1, 0, 4], needs
    built = len(needs)
    assert built == 22 == wells  # every known well (issue 30)
    assert not game.raw.site_ok[0, spec.kind_index[kp]]
    assert game.raw.spots_free[0, RESOURCES.index("crude-oil")] == 0
    yield0 = game.raw.ore[0, RESOURCES.index("crude-oil")].item()
    oil0 = game.produced("crude-oil")
    t0 = game.t()
    raw = game.do("wait_long")
    info = be.info(0, entities=True)
    jacks = [e for e in info["entities"] if e["kind"] == kp]
    assert len(jacks) == built and all(e["connected"] and e["moved"] > 0 for e in jacks)
    assert info["extra_poles"] == 6 and info["pending"] == 0
    # the rate across the wait: capped by the stock cap, about 55 % of the uncapped rate (see the docstring)
    rate = (game.produced("crude-oil") - oil0) / (10 * yield0 * (game.t() - t0))
    assert 0.45 < rate < 0.75, rate
    assert raw.ore[0, RESOURCES.index("crude-oil")].item() < yield0
    assert game.tech("oil-processing")  # the "mine crude oil" trigger technology


def test_the_oil_search_widens_until_min_wells_are_known(game, spec, codec):
    """The executor's `min_wells` is 8 by default (docs/PPO.md section 13): on this map the first ring (12 chunks) holds 5
    wells, so the default survey also generates the second ring and knows 22.  `min_wells` 3 (the old default) stops at the
    first ring.  What the survey sees of the map before the oil is unchanged: the same nearest well, the same water and trees."""
    wide = game.be.reset_info[0]
    assert wide["wells"] == wide["wells_found"] == 22 and wide["generated_chunk_radius"] == 20
    assert game.raw.spots_free[0, RESOURCES.index("crude-oil")].item() == 22
    with RealBackend(spec, 1, instance_ids=[21], seed=SEED, cfg=RealConfig(reseed=False, executor={"min_wells": 3})) as be:
        be.reset()
        narrow = be.reset_info[0]
        assert narrow["wells"] == narrow["wells_found"] == 5 and narrow["generated_chunk_radius"] == 12
        assert Game(be, codec).raw.spots_free[0, RESOURCES.index("crude-oil")].item() == 5
    for key in ("nearest_well", "trees", "water_tiles", "shore_tiles", "offshore_sites", "nearest_shore", "ore_radius"):
        assert wide[key] == narrow[key], key


# ----------------------------------------------------------------------------- stock caps
def test_stock_caps_stall_machines(game, spec, codec):
    be = game.be
    be.cheat(0, all_techs=True,
             items={"offshore-pump": 1, "boiler": 2, "steam-engine": 4, "small-electric-pole": 30, "coal": 500,
                    "assembling-machine-1": 2, "iron-plate": 3000, "oil-refinery": 1, "crude-oil": 9000})
    for kind, n in (("offshore-pump", 1), ("boiler", 2), ("steam-engine", 4)):
        game.build(kind, n)
    kg = "assembling-machine-1:iron-gear-wheel"
    game.build(kg, n=2)
    cap = float(codec.caps(game.raw.machines)[0, spec.item_index["iron-gear-wheel"]])
    assert cap == 200.0 == be.info(0, caps=True)["caps"]["iron-gear-wheel"]
    game.do("wait", n=3)
    assert game.working(kg) == 2 and 0 < game.stock("iron-gear-wheel") < cap
    game.do("wait_long", n=3)  # 2 machines x 1 gear/s for 3 minutes would be 360 gears
    gears = game.stock("iron-gear-wheel")
    assert cap <= gears <= cap + 4
    made, used = game.produced("iron-gear-wheel"), game.consumed("iron-plate")
    game.do("wait_long")
    assert game.stock("iron-gear-wheel") == gears and game.working(kg) == 0  # stalled: output blocked
    assert game.produced("iron-gear-wheel") - made <= 8 and game.consumed("iron-plate") - used <= 8
    # taking gears out of the stockpile lets them run again
    be.cheat(0, items={"iron-gear-wheel": -150})
    game.do("wait", n=2)
    assert game.working(kg) == 2 and game.stock("iron-gear-wheel") > gears - 150
    # a recipe with several products stalls when ONE of them is blocked: heavy oil at its cap
    kr = "oil-refinery:advanced-oil-processing"
    game.build(kr)
    game.do("wait", n=6)
    gas = game.produced("petroleum-gas")
    assert gas > 0 and game.working(kr) == 1
    caps = codec.caps(game.raw.machines)[0]
    be.cheat(0, items={"heavy-oil": float(caps[spec.item_index["heavy-oil"]])})
    game.do("wait", n=3)  # lets the refinery finish what it holds
    gas = game.produced("petroleum-gas")
    game.do("wait_long")
    assert game.working(kr) == 0 and game.produced("petroleum-gas") == gas and game.stock("crude-oil") > 1000


# ----------------------------------------------------------------------------- the rocket
def test_silo_rocket_and_launch_end_the_episode(backend, spec, codec):
    env = MacroVecEnv(backend, codec, EnvConfig(max_game_seconds=1e9, max_steps=10**9))
    obs, mask = env.reset()
    assert obs.shape == (1, env.obs_dim) and mask.shape == (1, spec.n_actions)
    backend.rejected_actions[0] = 0
    backend.cheat(0, all_techs=True, items={
        "offshore-pump": 1, "boiler": 3, "steam-engine": 6, "small-electric-pole": 40, "coal": 800, "rocket-silo": 1,
        "processing-unit": 1000, "low-density-structure": 1000, "rocket-fuel": 1000})
    final = {}
    env.on_episode_end = lambda ids, eps: final.update(backend.info(0))

    def act(verb, arg=None):
        a = spec.encode_action(verb, arg)
        assert bool(env.mask[0, a]), spec.describe_action(a)
        return env.step(torch.tensor([a]))

    act("wait")  # the wrapper now sees the cheated stockpile
    for kind, n in (("offshore-pump", 1), ("boiler", 3), ("steam-engine", 6)):
        for _ in range(n):
            act("build", kind)
    k_silo = spec.kind_index["rocket-silo:rocket-part"]
    assert env.raw.pole_need[0, k_silo] >= 1
    _, _, r, _, info = act("build", "rocket-silo:rocket-part")
    assert info["terms"]["silo"].item() == codec.rw.silo_built
    assert not bool(env.mask[0, spec.build_slice.start + k_silo])  # only one silo
    assert not bool(env.mask[0, spec.A_LAUNCH])
    # 100 parts x 3 s at crafting speed 1, then the silo raises the rocket
    t0 = float(env.raw.t[0])
    parts_reward = 0.0
    for _ in range(80):
        _, _, r, done, info = act("wait")
        parts_reward += info["terms"]["rocket_part"].item()
        assert not done.any()
        if bool(env.raw.rocket_ready[0]):
            break
    assert bool(env.raw.rocket_ready[0]) and env.raw.rocket_parts[0] == spec.rocket_parts_required == 100
    assert parts_reward == pytest.approx(100 * codec.rw.rocket_part)
    assert 300 <= float(env.raw.t[0]) - t0 <= 420
    for item in ("processing-unit", "low-density-structure", "rocket-fuel"):  # exactly 100 x 10 were used
        assert env.raw.stock[0, spec.item_index[item]] == 0, item
    assert bool(env.mask[0, spec.A_LAUNCH])
    t_launch = float(env.raw.t[0])
    obs, mask, r, done, info = act("launch")
    assert done.item() and info["terminated"].item() and not info["truncated"].item()
    assert info["terms"]["launch"].item() == codec.rw.launch
    ep = info["episodes"][0]
    assert ep["launched"] and ep["rocket_parts"] == 100 and ep["invalid"] == 0
    # what the game itself says (captured before the wrapper reset the env)
    assert final["launched"] and final["finished_but_continuing"] and final["rejects"] == 0
    assert 5 < final["t"] - t_launch < 60  # LAUNCH lasted until the rocket had left
    assert ep["game_hours"] * 3600 == pytest.approx(final["t"], abs=0.01)
    # the wrapper already started the next episode
    assert float(env.raw.t[0]) == 0.0 and not env.raw.launched.any() and not env.raw.machines.any()
    assert backend.episodes[0] >= 2


# ----------------------------------------------------------------------------- every kind
def test_every_kind_can_be_built_and_works(game, spec, codec):
    """One machine of each of the 116 kinds, placed by BUILD and fed by the logistics daemon:
    every crafter finishes its recipe, every drill and the pumpjack deliver, the lab researches."""
    be = game.be
    spare_tech = "research-speed-2"  # left for the lab; it unlocks no recipe
    n_boilers, n_engines = 9, 18  # 16 MW for about 100 electric machines
    items = dict(Counter(k.machine for k in spec.kinds))
    items.update({"boiler": n_boilers, "steam-engine": n_engines, "small-electric-pole": 300, "wooden-chest": 8, "coal": 300})
    be.cheat(0, items=items, techs=[t for t in spec.techs if t != spare_tech])
    game.build("offshore-pump")
    game.build("boiler", n_boilers)
    game.build("steam-engine", n_engines)
    for k in spec.kinds:
        if k.role not in ("offshore", "boiler", "generator"):
            game.build(k.name)
    raw = game.raw
    assert (raw.machines[0] >= 1).all() and raw.machines[0].sum() == spec.n_kinds + n_boilers - 1 + n_engines - 1
    assert raw.power_cap.item() == pytest.approx(n_engines * spec.generator_w[0])
    # every item at half of its stock cap: all ingredients are there and no output is blocked
    caps = codec.caps(raw.machines)[0]
    be.cheat(0, items={name: round(0.5 * float(caps[i]) - float(raw.stock[0, i])) for i, name in enumerate(spec.items)})
    game.do("research", spare_tech)
    game.do("wait_long", n=3)
    be.cheat(0, items={"coal": 400})
    raw = game.do("wait_long", n=2)
    info = be.info(0, entities=True)
    assert info["rejects"] == 0 and info["pending"] == 0 and len(info["entities"]) == raw.machines[0].sum()
    failures = []
    for e in info["entities"]:
        k = spec.kinds[spec.kind_index[e["kind"]]]
        if k.role == "crafter":
            ok = e["finished"] >= 1 and e["moved"] > 0 and e.get("recipe") in (k.recipe, None)
        elif k.role in ("miner", "pumpjack"):
            ok = e["moved"] > 0
        elif k.role == "silo":
            ok = e["finished"] >= 1
        else:
            ok = True
        if "connected" in e:
            ok = ok and e["connected"]
        if not ok:
            failures.append(e)
    assert not failures, failures
    assert raw.research_frac.item() > 0.02 and raw.research_cur.item() == spec.techs.index(spare_tech)
    assert game.produced("water") > 0 and game.working("boiler") >= 1 and game.working("steam-engine") == n_engines
    assert raw.rocket_parts.item() >= 1 and raw.power_sat.item() == 1.0
    # every product of the vocabulary has been made by some machine by now
    made = {spec.items[i] for i in torch.nonzero(raw.produced[0]).flatten().tolist()}
    assert made >= set(spec.items) - {"wood"}, set(spec.items) - made


# ----------------------------------------------------------------------------- a legitimate opening
def test_legitimate_opening_reaches_a_researched_technology(backend, spec, codec):
    """No cheats: the hand-written build order of scripts/real_smoke.py (burner drills and
    furnaces, steam power, a lab, ten hand-made science packs) researches `automation`."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import real_smoke

    env = MacroVecEnv(backend, codec, EnvConfig(max_game_seconds=1e9, max_steps=10**9))
    d = real_smoke.Driver(env, verbose=False)
    backend.rejected_actions[0] = 0
    real_smoke.opening(d, "research")
    raw = env.raw
    techs = {spec.techs[i] for i in torch.nonzero(raw.tech_done[0]).flatten().tolist()}
    assert techs == {"electronics", "steam-power", "automation-science-pack", "automation"}
    ix = spec.item_index
    assert raw.produced[0, ix["automation-science-pack"]] == 10 == raw.consumed[0, ix["automation-science-pack"]]
    assert d.machines("lab") == 1 and d.machines("steam-engine") == 1 and d.machines("burner-mining-drill:iron-ore") == 3
    assert raw.power_cap.item() == pytest.approx(900e3)
    assert backend.rejected_actions[0] == 0 and env.ep_invalid.item() == 0 and not d.done
    assert d.terms["tech"] == pytest.approx(4 * codec.rw.tech) and d.terms["first_machine"] > 0 and d.ret > 10
    assert raw.t.item() < 20 * 60  # the whole opening takes less than 20 game minutes
    info = backend.info(0, entities=True)
    assert all(e["connected"] for e in info["entities"] if "connected" in e)


# ----------------------------------------------------------------------------- mask <-> executor consistency
def test_random_valid_actions_are_never_refused(backend, spec, codec):
    """Whatever the mask allows, the game accepts - including pole lines to far-away ore and oil."""
    env = MacroVecEnv(backend, codec, EnvConfig(max_game_seconds=1e9, max_steps=10**9))
    env.reset()
    backend.rejected_actions[0] = 0
    items = {spec.items[i]: 12 for i in set(spec.kind_item.tolist())}  # some of every machine
    items.update({"small-electric-pole": 250, "medium-electric-pole": 60, "wooden-chest": 20, "iron-chest": 5, "coal": 400,
                  "iron-plate": 300, "copper-plate": 300, "steel-plate": 100, "stone": 100, "iron-gear-wheel": 100,
                  "electronic-circuit": 100, "automation-science-pack": 60, "logistic-science-pack": 60, "rocket-silo": 1})
    backend.cheat(0, items=items, techs=[t for t in spec.techs if t not in ("rocket-silo", "logistics-2", "railway")])
    env.step(torch.tensor([spec.A_WAIT]))
    # the far-away builds first (deterministic coverage), then random valid actions
    for kind in ["pumpjack:crude-oil"] + [f"electric-mining-drill:{r}" for r in RESOURCES[:4]]:
        a = spec.encode_action("build", kind)
        need = float(env.raw.pole_need[0, spec.kind_index[kind]])
        poles = float(env.raw.stock[0, spec.pole_idx].sum())
        assert bool(env.mask[0, a]) and need >= 1
        env.step(torch.tensor([a]))
        assert backend.rejected_actions[0] == 0, backend.last_reject[0]
        assert poles - float(env.raw.stock[0, spec.pole_idx].sum()) == need
    assert backend.info(0)["poles"] > 30  # the line to the oil field
    g = torch.Generator().manual_seed(7)
    durations = torch.as_tensor(spec.action_durations)
    verbs: dict[str, int] = {}
    pole_idx = spec.pole_idx
    pole_names = {spec.items[i] for i in pole_idx.tolist()}
    pole_makers = torch.tensor([k.recipe in pole_names for k in spec.kinds])
    miners = torch.tensor([k.role == "miner" for k in spec.kinds])
    checked = 0
    for _ in range(260):
        mask, raw = env.mask, env.raw
        # prefer doing something over waiting, so that many builds happen
        weights = mask[0].float()
        weights[spec.A_WAIT] = weights[spec.A_WAIT_LONG] = 0.02
        a = int(torch.multinomial(weights, 1, generator=g))
        verb, arg = spec.decode_action(a)
        verbs[verb] = verbs.get(verb, 0) + 1
        t0 = float(raw.t[0])
        before = raw.stock[0].clone()
        machines = raw.machines[0].clone()
        need = float(raw.pole_need[0, spec.kind_index[arg]]) if verb == "build" else 0.0
        queue_empty = int(raw.queue_len[0]) == 0
        _, _, _, done, info = env.step(torch.tensor([a]))
        assert backend.rejected_actions[0] == 0, backend.last_reject[0]
        assert not done.any()
        raw = env.raw
        assert float(raw.t[0]) - t0 == pytest.approx(durations[a].item() / 60, abs=1e-3)
        for f in fields(RawObs):
            assert torch.isfinite(getattr(raw, f.name).float()).all(), f.name
        assert (raw.stock >= 0).all()
        assert (raw.machines[0, ~miners] >= machines[~miners]).all()  # only exhausted drills are ever picked up
        if verb == "build":
            k = spec.kind_index[arg]
            assert raw.machines[0, k] == machines[k] + 1
            # the poles spent are exactly pole_need (checked while nothing else makes poles)
            if queue_empty and not machines[pole_makers].any():
                assert float((before - raw.stock[0])[pole_idx].sum()) == need, (arg, need)
                checked += 1
    assert env.ep_invalid.item() == 0 and checked > 20
    assert verbs.get("build", 0) > 60 and verbs.get("craft", 0) > 20 and verbs.get("mine", 0) > 5 and verbs.get("research", 0) >= 1
    # one more consumer hooks up engines that were placed last, then everything electric is on one powered network
    backend.cheat(0, items={"lab": 1, "small-electric-pole": 60, "steam-engine": 1})
    env.step(torch.tensor([spec.A_WAIT]))
    for kind in ("steam-engine", "lab"):
        env.step(torch.tensor([spec.encode_action("build", kind)]))
    info = backend.info(0, entities=True)
    assert info["rejects"] == 0 and info["pending"] == 0
    kinds = {e["kind"].split(":")[0] for e in info["entities"]}
    assert {"pumpjack", "electric-mining-drill", "lab", "assembling-machine-2", "steam-engine"} <= kinds
    electric = [e for e in info["entities"] if "connected" in e]
    assert len(electric) > 30
    assert all(e["connected"] for e in electric), [e for e in electric if not e["connected"]][:5]


# ----------------------------------------------------------------------------- determinism, seeds, vector env
OPENING = [("mine", "wood"), ("craft", "wooden-chest"), ("wait", None), ("build", "burner-mining-drill:iron-ore"),
           ("build", "stone-furnace:iron-plate"), ("mine", "coal"), ("mine", "stone"), ("wait_long", None),
           ("craft", "iron-gear-wheel"), ("mine", "copper-ore"), ("wait_long", None), ("craft", "stone-furnace"),
           ("wait", None), ("build", "stone-furnace:copper-plate"), ("wait_long", None), ("wait_long", None)]


def _play(backend, codec, actions):
    backend.reset()
    game = Game(backend, codec)
    out = [backend.raw()]
    for verb, arg in actions:
        game.do(verb, arg)
        out.append(backend.raw())
    return out


def test_same_map_and_actions_give_identical_observations(backend, codec):
    first = _play(backend, codec, OPENING)
    second = _play(backend, codec, OPENING)
    assert backend.map_seeds[0] == SEED
    for i, (a, b) in enumerate(zip(first, second)):
        for f in fields(RawObs):
            assert torch.equal(getattr(a, f.name), getattr(b, f.name)), (i, f.name)
    assert first[-1].produced[0, codec.spec.item_index["iron-plate"]] > 20


def test_an_episode_survives_saving_and_reloading_the_game(game, spec):
    """The executor's state lives in the mod's `storage`: after the server has saved and been
    restarted on the save, the observation is identical and the daemon, research and building go on."""
    be = game.be
    be.cheat(0, techs=POWER_TECHS + ["electric-mining-drill"],
             items={"offshore-pump": 1, "boiler": 1, "steam-engine": 1, "lab": 1, "small-electric-pole": 20, "coal": 100,
                    "wooden-chest": 3, "electric-mining-drill": 2, "automation-science-pack": 30, "iron-plate": 50})
    for kind in ("offshore-pump", "boiler", "steam-engine", "lab", "burner-mining-drill:iron-ore",
                 "electric-mining-drill:copper-ore", "stone-furnace:iron-plate"):
        game.build(kind)
    game.do("research", "automation")
    game.do("craft", "iron-gear-wheel")
    game.do("wait")
    before = be.raw()
    inst = be.instances[0]
    inst.stop(save=True)  # the server writes the save and quits
    inst.start(inst.saves_dir / "macro.zip")
    be._obs[0] = be._read_obs(0, 0)
    after = be.raw()
    for f in fields(RawObs):
        assert torch.equal(getattr(before, f.name), getattr(after, f.name)), f.name
    game.build("electric-mining-drill:iron-ore")
    mined = game.produced("iron-ore")
    game.do("wait_long", n=2)
    assert game.tech("automation") and game.produced("iron-ore") > mined + 50 and game.produced("iron-plate") > 30
    info = be.info(0, entities=True)
    assert info["rejects"] == 0 and all(e.get("connected", True) for e in info["entities"])


def test_two_envs_have_their_own_maps_clocks_and_resets(spec, codec):
    with RealBackend(spec, 2, instance_ids=[21, 22], seed=SEED) as be:
        be.reset()
        assert be.map_seeds == [SEED, SEED + 2]  # seeds 2n and 2n+1 generate the same map
        raw = be.raw()
        assert raw.batch == 2 and not torch.equal(raw.ore[0], raw.ore[1])
        assert torch.equal(raw.stock[0], raw.stock[1])
        # different actions, different durations
        be.step(torch.tensor([spec.A_WAIT_LONG, spec.encode_action("mine", "coal")]))
        raw = be.raw()
        assert raw.t.tolist() == [DUR_WAIT_LONG / 60, DUR_MINE / 60]
        ic = spec.item_index["coal"]
        assert raw.stock[:, ic].tolist() == [0.0, 5.0]
        # resetting env 1 leaves env 0 alone and moves env 1 to a new map
        ore0 = raw.ore[0].clone()
        be.reset(torch.tensor([1]))
        raw = be.raw()
        assert raw.t.tolist() == [DUR_WAIT_LONG / 60, 0.0] and torch.equal(raw.ore[0], ore0)
        assert raw.stock[1, ic] == 0 and be.map_seeds == [SEED, SEED + 2 * (1 + 2 * 1)] and be.episodes == [1, 2]
        be.step(torch.tensor([spec.A_WAIT, spec.A_WAIT]))
        assert be.raw().t.tolist() == [(DUR_WAIT_LONG + DUR_WAIT) / 60, DUR_WAIT / 60]
        assert be.rejected_actions == [0, 0]


def test_vector_env_truncation_starts_a_new_map(backend, spec, codec):
    backend.cfg.reseed = True
    try:
        env = MacroVecEnv(backend, codec, EnvConfig(max_game_seconds=25.0, max_steps=10**9))
        obs, mask = env.reset()
        seed0 = backend.map_seeds[0]
        ore0 = env.raw.ore[0].clone()
        wait = torch.tensor([spec.A_WAIT])
        _, _, r, done, _ = env.step(wait)
        assert r.item() == pytest.approx(-codec.rw.time_per_second * 10) and not done.any()
        env.step(wait)
        obs, mask, r, done, info = env.step(wait)
        assert done.item() and info["truncated"].item() and info["episodes"][0]["game_hours"] == pytest.approx(30 / 3600)
        assert backend.map_seeds[0] == seed0 + 2 and float(env.raw.t[0]) == 0.0
        assert not torch.equal(env.raw.ore[0], ore0)
        assert info["final_obs"].shape == obs.shape
    finally:
        backend.cfg.reseed = False


def test_an_engine_built_after_the_first_lab_is_wired_from_the_stockpile(game, spec):
    """Regression: a lab first (its single pole starts the network), then the steam plant.  The
    engine used to stay unconnected until some other electric machine was built, and a policy
    that waited for its research never had power.  Now it is hooked up as soon as the stockpile
    holds the poles - at once if they are there, by the daemon when they arrive later."""
    be = game.be
    be.cheat(0, techs=POWER_TECHS, items={"offshore-pump": 1, "boiler": 1, "steam-engine": 2, "lab": 1,
                                          "small-electric-pole": 1, "coal": 100, "automation-science-pack": 10})
    game.build("lab")  # takes the only pole
    assert game.stock("small-electric-pole") == 0
    game.build("offshore-pump")
    game.build("boiler")
    game.do("build", "steam-engine")
    assert be.info(0)["pending"] == 1 and game.raw.power_cap.item() == 0.0  # no poles to wire it with
    be.cheat(0, items={"small-electric-pole": 20})
    game.do("wait")  # the daemon notices the poles
    assert be.info(0)["pending"] == 0
    assert game.raw.power_cap.item() == pytest.approx(min(spec.boiler_w[0], spec.generator_w[0]))
    assert 1 <= 20 - game.stock("small-electric-pole") <= 12
    assert all(e["connected"] for e in be.info(0, entities=True)["entities"] if e["kind"] in ("lab", "steam-engine"))
    game.do("research", "automation")
    game.do("wait", n=11)
    assert game.tech("automation")
    # a second engine with poles in stock is wired at once
    game.do("build", "steam-engine")
    assert be.info(0)["pending"] == 0


def test_a_map_poor_in_one_resource_gets_a_wider_ore_survey(spec):
    """Seed 200 has 339k iron ore (57 drill slots) within 448 tiles of the spawn; the survey widens
    until iron offers enough ore tiles."""
    be = RealBackend(spec, 1, instance_ids=[22], seed=200, cfg=RealConfig(reseed=False))
    try:
        be.reset()
        info = be.reset_info[0]
        assert info["ore_radius"] > 448
        assert info["drill_slots"]["iron-ore"] >= 120 and info["ore"]["iron-ore"] > 1.0e6
    finally:
        be.close()


# ----------------------------------------------------------------------------- buildings that are destroyed
KILL = ("local l = game.surfaces.nauvis.find_entities_filtered{position = {%f, %f}, radius = %f, force = 'player', %s} "
        "local e = l[1] rcon.print(e and e.name or 'nothing') if e then e.%s end")


def _kill(be, x, y, what="", radius=0.4, how="die()"):
    """Remove the player's entity at (x, y) the way an enemy would (`die`) or silently (`destroy`)."""
    name = be.instances[0].lua(KILL % (x, y, radius, what, how)).strip()
    assert name != "nothing", (x, y, what)
    return name


def test_destroyed_buildings_are_unregistered_and_the_network_heals(game, spec):
    """Machines, a drill's chest and poles die (or vanish): no Lua error, the counts drop, the
    losses are counted, sites become free, and the pole network is repaired from the stockpile."""
    be = game.be
    be.cheat(0, techs=POWER_TECHS + ["automation"],
             items={"offshore-pump": 1, "boiler": 1, "steam-engine": 1, "lab": 1, "assembling-machine-1": 3, "small-electric-pole": 20,
                    "coal": 100, "wooden-chest": 2, "iron-plate": 100, "stone-furnace": 1, "burner-mining-drill": 1})
    gear, drill, furnace = "assembling-machine-1:iron-gear-wheel", "burner-mining-drill:iron-ore", "stone-furnace:iron-plate"
    for kind in ("offshore-pump", "boiler", "steam-engine", "lab", gear, gear, drill, furnace, furnace):
        game.build(kind)
    game.do("wait", n=2)
    ents = be.info(0, entities=True)["entities"]
    at = lambda kind: [(e["x"], e["y"]) for e in ents if e["kind"] == kind]
    assert all(e["connected"] for e in ents if "connected" in e)
    poles0, in_stock = be.info(0)["poles"], game.stock("small-electric-pole")
    gear_sites, drill_site, furnace_sites = at(gear), at(drill)[0], at(furnace)
    # an assembler is killed, the drill's chest is killed (the drill goes with it), a furnace vanishes
    assert _kill(be, *gear_sites[0]) == "assembling-machine-1"
    assert _kill(be, *drill_site, what="type = 'container'", radius=3.0) == "wooden-chest"
    assert _kill(be, *furnace_sites[1], how="destroy()") == "stone-furnace"
    raw = game.do("wait")
    assert game.machines(gear) == 1 and game.machines(drill) == 0 and game.machines(furnace) == 1
    assert raw.losses.item() == 3
    info = be.info(0, entities=True)
    assert info["losses"] == 3 and info["lost"] == {gear: 1, drill: 1, furnace: 1} and info["rejects"] == 0
    assert len(info["entities"]) == raw.machines[0].sum() == 6
    assert be.instances[0].lua("rcon.print(#game.surfaces.nauvis.find_entities_filtered{position = {%f, %f}, radius = 3, "
                               "name = 'burner-mining-drill'})" % drill_site).strip() == "0"  # the drill went with its chest
    # the surviving machines go on working
    be.cheat(0, items={"iron-plate": 100, "iron-gear-wheel": -game.stock("iron-gear-wheel")})
    gears = game.produced("iron-gear-wheel")
    game.do("wait", n=2)
    assert game.produced("iron-gear-wheel") > gears and game.working(gear) == 1
    # a pole dies: it is put back from the stockpile, paid like any other pole
    lab = at("lab")[0]
    assert _kill(be, *lab, what="type = 'electric-pole'", radius=5.0) == "small-electric-pole"
    game.do("wait")
    info = be.info(0, entities=True)
    assert info["poles_lost"] == 1 and info["poles_healed"] == 1 and info["broken_poles"] == 0 and info["poles"] == poles0
    assert game.stock("small-electric-pole") == in_stock - 1
    assert all(e["connected"] for e in info["entities"] if "connected" in e)
    # without a pole in stock the hole stays, and the next electric build is told to bring the pole
    be.cheat(0, items={"small-electric-pole": -game.stock("small-electric-pole")})
    _kill(be, *lab, what="type = 'electric-pole'", radius=5.0)
    game.do("wait")
    info = be.info(0, entities=True)
    assert info["broken_poles"] == 1 and info["poles"] == poles0 - 1
    assert not all(e["connected"] for e in info["entities"] if "connected" in e)
    assert game.pole_need(gear) >= 1 and not game.valid("build", gear)
    be.cheat(0, items={"small-electric-pole": 1})
    game.do("wait")
    info = be.info(0, entities=True)
    assert info["broken_poles"] == 0 and info["poles"] == poles0 and game.stock("small-electric-pole") == 0
    assert all(e["connected"] for e in info["entities"] if "connected" in e)
    # the sites of the dead machines are used again
    be.cheat(0, items={"small-electric-pole": 5, "wooden-chest": 1, "burner-mining-drill": 1, "stone-furnace": 1})
    for kind in (gear, drill, furnace):
        game.build(kind)
    ents = be.info(0, entities=True)["entities"]
    assert sorted(at(gear)) == sorted(gear_sites) and at(drill) == [drill_site] and sorted(at(furnace)) == sorted(furnace_sites)
    game.do("wait_long")
    assert game.working(drill) == 1 and be.info(0)["rejects"] == 0 and game.raw.losses.item() == 3


def test_the_agents_character_cannot_be_killed(game):
    """The character is the stockpile: part of the logistics abstraction, not a target."""
    run = lambda code: game.be.instances[0].command("/sc __factorio_rl_bridge__ " + code).strip()
    assert run("rcon.print(tostring(storage.macro.char.destructible))") == "false"
    assert run("local c = storage.macro.char rcon.print(c.damage(100000, 'enemy') .. ' ' .. tostring(c.valid) .. ' ' .. c.get_health_ratio())") == "0 true 1"
    game.do("mine", "coal")
    assert game.stock("coal") == 5


# ----------------------------------------------------------------------------- enemies (MacroSpec(defence=True))
WAVE = ("local s = game.surfaces.nauvis local g = s.create_unit_group{position = {%f, %f}, force = 'enemy'} "
        "for i = 1, %d do local p = s.find_non_colliding_position('%s', {%f + (i %% 5) * 2, %f + math.floor(i / 5) * 2}, 30, 0.5) "
        "g.add_member(s.create_entity{name = '%s', position = p, force = 'enemy'}) end "
        "g.set_command{type = defines.command.attack_area, destination = {%f, %f}, radius = 20, "
        "distraction = defines.distraction.by_anything} g.start_moving() rcon.print(#g.members)")


def _wave(be, n, unit="small-biter", start=(60.0, 30.0), target=(0.0, 0.0)):
    """An attack group of `n` enemy units that sets off from `start` towards `target`."""
    out = be.instances[0].lua(WAVE % (start[0], start[1], n, unit, start[0], start[1], unit, target[0], target[1]))
    assert int(out) == n


@pytest.fixture(scope="module")
def dspec():
    return MacroSpec(defence=True)


@pytest.fixture(scope="module")
def dcodec(dspec):
    return MacroCodec(dspec)


@pytest.fixture(scope="module")
def enemy_backend(dspec):
    """A game on a map with enemy bases and pollution (seed 200: the nearest nest is 259 tiles away)."""
    be = RealBackend(dspec, 1, instance_ids=[23], seed=200, cfg=RealConfig(enemies=True, reseed=False, executor={"threat_log": True}))
    yield be
    be.close()


@pytest.fixture()
def war(enemy_backend, dcodec):
    enemy_backend.reset()
    enemy_backend.rejected_actions[0] = 0
    return Game(enemy_backend, dcodec)


def _camp(war, turrets=0, magazines=0, repair=0, ammo="firearm-magazine"):
    """Twelve furnaces at work and `turrets` gun turrets placed by the executor's policy."""
    be = war.be
    items = {"stone-furnace": 12, "coal": 60, "iron-ore": 400}
    if turrets:
        items["gun-turret"] = turrets
    if magazines:
        items[ammo] = magazines
    if repair:
        items["repair-pack"] = repair
    be.cheat(0, items=items)
    war.build("stone-furnace:iron-plate", n=12)
    if turrets:
        assert war.pole_need("gun-turret") == 0  # gun turrets need no electricity
        war.build("gun-turret", n=turrets)
    war.do("wait")
    return be.info(0, entities=True)["entities"]


def test_enemy_mode_has_nests_pollution_and_reports_the_threat(war, dspec, game):
    # (the peaceful default first: no nests, no pollution)
    quiet = game.be.threat(0)
    assert quiet["spawners"] == 0 and quiet["emitted"] == 0 and game.raw.kills.item() == 0 and game.raw.losses.item() == 0
    be = war.be
    assert be.reset_info[0]["nests"] > 20
    th = be.threat(0)
    assert th["spawners"] > 20 and 200 < th["nearest_spawner"] < 320 and th["emitted"] == 0
    assert war.raw.evolution.item() == 0 and war.raw.kills.item() == 0
    _camp(war)
    raw = war.do("wait_long", n=2)
    th = be.threat(0)
    assert th["emitted"] > 20 and th["emitted_by"]["stone-furnace"] == pytest.approx(th["emitted"])  # 2 per minute and furnace
    assert 0 < raw.evolution.item() < 0.01 and raw.evolution.item() == pytest.approx(th["evolution"], abs=1e-4)  # time, pollution
    # a kill by the player force shows up in the observation
    be.instances[0].lua("local b = game.surfaces.nauvis.create_entity{name = 'small-biter', position = {30, 30}, force = 'enemy'} b.die('player')")
    assert war.do("wait").kills.item() == 1 and be.threat(0)["kills"] == {"small-biter": 1}


def test_an_attack_on_a_defended_factory_is_repelled_from_the_stockpile(war, dspec):
    be = war.be
    ents = _camp(war, turrets=6, magazines=80, repair=5)
    furnaces = [e for e in ents if e["kind"].startswith("stone-furnace")]
    turrets = [e for e in ents if e["kind"] == "gun-turret"]
    assert len(turrets) == 6 and all(t["ammo"] == "firearm-magazine" and t["ammo_count"] == 10 for t in turrets)
    assert war.stock("firearm-magazine") == 80 - 60  # ten magazines in every turret, the rest in the stockpile
    # the turrets stand among what they protect, within reach of each other
    cx, cy = sum(f["x"] for f in furnaces) / 12, sum(f["y"] for f in furnaces) / 12
    assert all(abs(t["x"] - cx) <= 14 and abs(t["y"] - cy) <= 14 for t in turrets)
    assert max(abs(a["x"] - b["x"]) + abs(a["y"] - b["y"]) for a in turrets for b in turrets) <= 18
    _wave(be, 25, target=(cx, cy))
    raw = war.do("wait", n=6)
    assert raw.kills.item() == 25 and raw.losses.item() == 0 and war.machines("stone-furnace:iron-plate") == 12
    info = be.info(0, entities=True)
    left = info["turret_ammo"] + war.stock("firearm-magazine")
    assert 60 < left < 80  # a magazine has 10 rounds, a small biter takes 3
    assert sum(e["kills"] for e in info["entities"] if e["kind"] == "gun-turret") == 25
    assert be.threat(0)["kills"] == {"small-biter": 25} and info["rejects"] == 0
    # better ammunition arrives: the turrets are reloaded with it and the old magazines come back
    be.cheat(0, items={"piercing-rounds-magazine": 60})
    war.do("wait")
    info = be.info(0, entities=True)
    assert all(e["ammo"] == "piercing-rounds-magazine" and e["ammo_count"] == 10 for e in info["entities"] if e["kind"] == "gun-turret")
    assert war.stock("piercing-rounds-magazine") == 0 and info["turret_ammo"] == 60
    # medium biters (75 health, armoured) against piercing rounds
    _wave(be, 10, unit="medium-biter", target=(cx, cy))
    raw = war.do("wait", n=6)
    assert raw.kills.item() == 35 and raw.losses.item() == 0 and be.info(0)["rejects"] == 0


def test_turrets_without_ammunition_are_useless_and_machines_are_lost(war, dspec):
    be = war.be
    ents = _camp(war, turrets=4)
    assert all(e.get("ammo") is None and e["ammo_count"] == 0 for e in ents if e["kind"] == "gun-turret")
    f = [e for e in ents if e["kind"].startswith("stone-furnace")]
    _wave(be, 12, target=(sum(e["x"] for e in f) / 12, sum(e["y"] for e in f) / 12))
    raw = war.do("wait_long", n=2)
    assert raw.kills.item() == 0 and raw.losses.item() >= 6
    assert raw.machines[0].sum().item() == 16 - raw.losses.item()
    info = be.info(0, entities=True)
    assert info["losses"] == raw.losses.item() and info["rejects"] == 0
    assert sum(info["lost"].values()) == info["losses"] and len(info["entities"]) == raw.machines[0].sum().item()
    assert set(be.threat(0)["hits"]) & {"stone-furnace", "gun-turret"}
    war.do("wait_long")  # ... and the game goes on


def test_a_build_goes_elsewhere_while_enemies_stand_on_the_site(war, dspec):
    """Biters that have eaten a drill stay where it stood.  A BUILD must not be offered that site
    again and again (a strategist that insists never does anything else): the site is put on hold,
    the machine goes to the next one in the same action, and the site comes back later."""
    be = war.be
    inst = be.instances[0]
    be.cheat(0, items={"stone-furnace": 4, "burner-mining-drill": 2, "wooden-chest": 2, "coal": 40})
    sites = be.info(0, sites=True)["sites"]
    fkey = next(k for k, v in sites.items() if v and v["kind"] == "district" and ":" not in k and v["fp"][2] - v["fp"][0] == 1)
    ffp, dfp = sites[fkey]["fp"], sites["ore:iron-ore:2b"]["fp"]
    spawn = ("local b = game.surfaces.nauvis.create_entity{name = 'small-biter', position = {%f + 0.7, %f + 0.5}, force = 'enemy'} "
             "b.commandable.set_command{type = defines.command.stop, ticks_to_wait = 36000, distraction = defines.distraction.none} "
             "rcon.print(b.unit_number)")
    assert int(inst.lua(spawn % (ffp[0], ffp[1]))) > 0 and int(inst.lua(spawn % (dfp[0], dfp[1]))) > 0
    inside = lambda e, fp, r=0: fp[0] - r <= e["x"] <= fp[2] + 1 + r and fp[1] - r <= e["y"] <= fp[3] + 1 + r
    war.build("stone-furnace:iron-plate", n=2)  # (Game.do checks that nothing was refused)
    war.build("burner-mining-drill:iron-ore")
    info = be.info(0, entities=True)
    furnaces = [e for e in info["entities"] if e["kind"] == "stone-furnace:iron-plate"]
    drills = [e for e in info["entities"] if e["kind"] == "burner-mining-drill:iron-ore"]
    assert len(furnaces) == 2 and not any(inside(e, ffp) for e in furnaces)
    assert len(drills) == 1 and not inside(drills[0], dfp, r=12)  # the drill slots around the biters are left alone too
    assert info["held"] == 2 and info["blocked"] == 0 and info["rejects"] == 0
    assert war.raw.losses.item() == 0
    # the biters leave; two game minutes later the sites are in play again, in the old order
    inst.lua("for _, e in ipairs(game.surfaces.nauvis.find_entities_filtered{type = 'unit', force = 'enemy', "
             "area = {{-200, -200}, {200, 200}}}) do e.destroy() end")
    war.do("wait_long", n=3)
    war.build("stone-furnace:iron-plate")
    war.build("burner-mining-drill:iron-ore")
    info = be.info(0, entities=True)
    assert sum(inside(e, ffp) for e in info["entities"] if e["kind"] == "stone-furnace:iron-plate") == 1
    assert sum(inside(e, dfp) for e in info["entities"] if e["kind"] == "burner-mining-drill:iron-ore") == 1
    assert info["held"] == 2 and info["blocked"] == 0 and info["rejects"] == 0


def test_damaged_buildings_are_repaired_with_packs_from_the_stockpile(war, dspec):
    be = war.be
    ents = _camp(war, turrets=1, magazines=10, repair=3)
    f = next(e for e in ents if e["kind"].startswith("stone-furnace"))
    t = next(e for e in ents if e["kind"] == "gun-turret")
    hurt = ("local e = game.surfaces.nauvis.find_entities_filtered{position = {%f, %f}, radius = 0.4, force = 'player'}[1] "
            "e.damage(%d, 'enemy', 'physical') rcon.print(e.health .. ' ' .. e.max_health)")
    h_f, max_f = map(float, be.instances[0].lua(hurt % (f["x"], f["y"], 150)).split())
    h_t, max_t = map(float, be.instances[0].lua(hurt % (t["x"], t["y"], 300)).split())
    assert (max_f, max_t) == (200, 400) and h_f < 120 and h_t < 180
    missing = (max_f - h_f) + (max_t - h_t)
    war.do("craft", "iron-gear-wheel")  # 30 ticks: one run of the daemon restores 60 health per building
    info = be.info(0, entities=True)
    health = {e["kind"].split(":")[0]: e["health"] for e in info["entities"] if (e["x"], e["y"]) in ((f["x"], f["y"]), (t["x"], t["y"]))}
    assert health["stone-furnace"] == pytest.approx((h_f + 60) / max_f) and health["gun-turret"] == pytest.approx((h_t + 60) / max_t)
    war.do("wait")
    info = be.info(0, entities=True)
    assert all(e["health"] == 1 for e in info["entities"])
    # one pack restores 600 health (durability 300 x speed 2): one has been opened for less than that
    assert missing < 600 and info["repairs_used"] == 1 and war.stock("repair-pack") == 2 and war.consumed("repair-pack") == 1
    # without packs only what is left of the opened one is used
    be.cheat(0, items={"repair-pack": -2})
    h2 = float(be.instances[0].lua(hurt % (f["x"], f["y"], 180)).split()[0])
    left = 600 - missing
    assert max_f - h2 > left
    war.do("wait")
    e = next(e for e in be.info(0, entities=True)["entities"] if (e["x"], e["y"]) == (f["x"], f["y"]))
    assert e["health"] == pytest.approx((h2 + left) / max_f) and be.info(0)["repairs_used"] == 1


def test_flamethrower_turrets_burn_fluid_from_the_stockpile(war, dspec):
    be = war.be
    be.cheat(0, items={"stone-furnace": 12, "coal": 60, "iron-ore": 400, "flamethrower-turret": 2, "crude-oil": 500})
    war.build("stone-furnace:iron-plate", n=12)
    war.build("flamethrower-turret", n=2)
    war.do("wait")
    ents = be.info(0, entities=True)["entities"]
    flames = [e for e in ents if e["kind"] == "flamethrower-turret"]
    assert len(flames) == 2 and all(e["fluid"] == pytest.approx(100) for e in flames)
    assert war.stock("crude-oil") == pytest.approx(300)
    f = [e for e in ents if e["kind"].startswith("stone-furnace")]
    cx, cy = sum(e["x"] for e in f) / 12, sum(e["y"] for e in f) / 12
    # the wave comes from the side the turrets look at (away from the middle of the factory)
    tx, ty = flames[0]["x"] - cx, flames[0]["y"] - cy
    norm = max(abs(tx), abs(ty), 1e-9)
    _wave(be, 15, start=(cx + 60 * tx / norm, cy + 60 * ty / norm), target=(cx, cy))
    raw = war.do("wait", n=6)
    assert raw.kills.item() >= 12 and war.stock("crude-oil") + sum(e["fluid"] for e in be.info(0, entities=True)["entities"] if "fluid" in e) < 500


def test_a_drill_with_a_full_chest_holds_one_item_outside_the_counted_slots(game):
    """Issue 54 (eleventh review), found in a game: the game's production statistic of an item is the stockpile plus the chests plus the consumption, up to ONE item per drill whose chest is full (the drill keeps
    the item it has mined; the API shows it nowhere).  The audit's removal floor allows one item per standing drill (``drill_pending``)."""
    be = game.be
    n = 14
    be.cheat(0, techs=POWER_TECHS + ["automation", "electric-mining-drill"],
             items={"offshore-pump": 1, "boiler": 1, "steam-engine": 1, "small-electric-pole": 80, "coal": 200, "wooden-chest": n + 2, "electric-mining-drill": n})
    for kind in ("offshore-pump", "boiler", "steam-engine"):
        game.build(kind)
    for _ in range(n):
        game.build("electric-mining-drill:coal")
    start = game.stock("coal")

    def residual():
        ev = be.instances[0].call("macro_evidence")
        return start + game.produced("coal") - game.consumed("coal") - game.stock("coal") - float(ev["held"].get("coal", 0.0)), float(ev["held"].get("coal", 0.0))
    game.do("wait")
    base, held = residual()
    for _ in range(60):  # until the chests are full (the mod keeps 50 items in a drill's chest)
        game.do("wait_long")
        r, h = residual()
        if h == held:
            break
        held = h
    game.do("wait_long")
    full, held2 = residual()
    assert held2 == held and held >= 50 * n - n, (held, n)
    assert n <= full - base <= n + 3, (base, full)


def test_two_of_three_filled_flamethrower_turrets_die_and_the_oil_is_noted_as_lost(war, dspec):
    """Eleventh review, 11-A1: the daemon fills each flamethrower turret with up to 100 of the stockpile's light, heavy or crude oil; the turrets that die take it with them and the mod notes it in
    ``lost_fluid`` (the audit's cap for that oil is the boxes of the turrets that left: ``kind_fluids``)."""
    be = war.be
    be.cheat(0, items={"stone-furnace": 12, "coal": 60, "iron-ore": 400, "flamethrower-turret": 3, "light-oil": 600})
    war.build("stone-furnace:iron-plate", n=12)
    war.build("flamethrower-turret", n=3)
    war.do("wait")
    ents = be.info(0, entities=True)["entities"]
    flames = [e for e in ents if e["kind"] == "flamethrower-turret"]
    assert len(flames) == 3 and all(e["fluid"] == pytest.approx(100) for e in flames)
    assert be.instances[0].call("macro_evidence")["held_fluid"].get("light-oil") == pytest.approx(300)
    for e in flames[:2]:
        assert _kill(be, e["x"], e["y"], what="name = 'flamethrower-turret'") == "flamethrower-turret"
    war.do("wait")
    ev = be.instances[0].call("macro_evidence")
    assert ev["lost_fluid"].get("light-oil") == pytest.approx(200), ev["lost_fluid"]
    assert ev["held_fluid"].get("light-oil") == pytest.approx(100)
    from factorio_rl.trace import kind_fluids
    kf = kind_fluids(dspec)
    assert all("light-oil" in kf[k] for k, kd in enumerate(dspec.kinds) if kd.machine == "flamethrower-turret")


def test_a_long_random_run_with_enemies_survives_attacks(enemy_backend, dspec, dcodec):
    """Random valid actions on a map with enemies and pollution while attack groups keep coming:
    buildings and poles die, some attacks are repelled - and the executor never errors."""
    spec, be = dspec, enemy_backend
    env = MacroVecEnv(be, dcodec, EnvConfig(max_game_seconds=1e9, max_steps=10**9))
    env.reset()
    be.rejected_actions[0] = be.blocked_actions[0] = 0
    items = {spec.items[i]: 8 for i in set(spec.kind_item.tolist())}
    items.update({"small-electric-pole": 200, "wooden-chest": 20, "coal": 400, "iron-plate": 300, "copper-plate": 300,
                  "stone": 100, "iron-gear-wheel": 100, "electronic-circuit": 100, "gun-turret": 14,
                  "firearm-magazine": 150, "repair-pack": 20, "light-oil": 2000, "flamethrower-turret": 3})
    be.cheat(0, items=items, techs=[t for t in spec.techs if t not in ("rocket-silo", "logistics-2", "railway")])
    env.step(torch.tensor([spec.A_WAIT]))
    g = torch.Generator().manual_seed(11)
    waves = {40: (18, "small-biter", (70.0, 20.0)), 110: (25, "small-biter", (-60.0, -40.0)),
             180: (8, "medium-biter", (20.0, 75.0)), 250: (40, "small-biter", (-70.0, 30.0))}
    verbs: dict[str, int] = {}
    for step in range(300):
        if step in waves:
            n, unit, start = waves[step]
            _wave(be, n, unit=unit, start=start)
            for _ in range(2):  # let the fight happen
                env.step(torch.tensor([spec.A_WAIT_LONG]))
        weights = env.mask[0].float()
        weights[spec.A_WAIT] = weights[spec.A_WAIT_LONG] = 0.02
        a = int(torch.multinomial(weights, 1, generator=g))
        verbs[spec.decode_action(a)[0]] = verbs.get(spec.decode_action(a)[0], 0) + 1
        _, _, _, done, info = env.step(torch.tensor([a]))
        assert not done.any()
        raw = env.raw
        for f in fields(RawObs):
            assert torch.isfinite(getattr(raw, f.name).float()).all(), f.name
        assert (raw.stock >= 0).all() and (raw.machines >= 0).all()
    raw = env.raw
    info = be.info(0, entities=True)
    th = be.threat(0)
    assert be.rejected_actions[0] == 0, be.last_reject[0]  # (builds blocked by enemy units on the site are not errors)
    assert env.ep_invalid.item() == 0 and verbs.get("build", 0) > 80
    assert raw.kills.item() >= 60 and raw.kills.item() == sum(th["kills"].values())  # 91 attackers were sent
    assert raw.losses.item() == info["losses"] == sum(info["lost"].values())
    assert len(info["entities"]) == raw.machines[0].sum().item()
    assert th["n_groups"] >= 4 and raw.evolution.item() > 0
    assert 0 < info["turret_ammo"] + float(raw.stock[0, spec.item_index["firearm-magazine"]]) < 150  # ammunition was used
    assert all(e["health"] > 0 for e in info["entities"])


# ----------------------------------------------------------------------------- research switching (MacroSpec(research_switch=True))
RED, GREEN, PACKS = "automation-science-pack", "logistic-science-pack", 200
RESEARCH = ("local f = game.forces.player local out = {cur = f.current_research and f.current_research.name or false, "
            "progress = f.research_progress, queue = {}, saved = {}, labs = {}} "
            "for _, t in ipairs(f.research_queue) do out.queue[#out.queue + 1] = t.name end "
            "for name, t in pairs(f.technologies) do if t.saved_progress ~= 0 then out.saved[name] = t.saved_progress end end "
            "for _, e in ipairs(game.surfaces.nauvis.find_entities_filtered{type = 'lab'}) do local c = {} "
            "for _, s in ipairs(e.get_inventory(defines.inventory.lab_input).get_contents()) do c[s.name] = s.count end "
            "out.labs[#out.labs + 1] = c end rcon.print(helpers.table_to_json(out))")


def _research(be):
    """What the game itself says: the current research and its progress (LuaForce), the research queue, the progress
    it has saved for other technologies (LuaTechnology.saved_progress), the science packs in every laboratory."""
    out = json.loads(be.instances[0].lua(RESEARCH))
    out["queue"], out["labs"] = list(out["queue"]), list(out["labs"])  # (an empty Lua table arrives as {})
    return out


GREEN_TECHS = POWER_TECHS + ["logistic-science-pack", "steel-processing"]
PLANT = {"offshore-pump": 1, "boiler": 1, "steam-engine": 1}


def _laboratories(game, labs, techs=(), items=None):
    """Steam power, laboratories and science packs; technologies that cost red packs and red + green packs are open."""
    game.be.cheat(0, techs=GREEN_TECHS + list(techs),
                  items={**PLANT, "lab": labs, "small-electric-pole": 30, "coal": 300, RED: PACKS, GREEN: PACKS, **(items or {})})
    for kind in list(PLANT) + ["lab"] * labs:
        game.build(kind)
    return game.do("wait")


def _run_out(game, seconds):
    """WAIT_LONG and WAIT for `seconds` (plus half a second, rounded up to whole WAITs): time for a research to finish."""
    seconds += 0.5
    game.do("wait_long", n=int(seconds // 60))
    return game.do("wait", n=int(seconds % 60 // 10) + 1)


def _packs(game, g, item):
    """Science packs of one type: in the stockpile, used up, inside the laboratories."""
    return game.stock(item), game.consumed(item), sum(lab.get(item, 0) for lab in g["labs"])


@pytest.fixture(scope="module")
def sspec(spec):
    return MacroSpec(spec.gd, research_switch=True)


@pytest.fixture(scope="module")
def scodec(sspec):
    return MacroCodec(sspec)


@pytest.fixture()
def switch_game(sspec, scodec):
    """A game on the map of `backend`, played with research switching.  The backend is opened for the one test:
    instance 21 also serves the two-env test, whenever that runs."""
    with RealBackend(sspec, 1, instance_ids=[21], seed=SEED, cfg=RealConfig(reseed=False)) as be:
        be.reset()
        yield Game(be, scodec)


def test_research_switching_keeps_the_progress_of_the_interrupted_technology(switch_game, sspec):
    """a (red packs) runs, b (red and green packs) takes the laboratories over, a comes back and is finished, then b.
    The game itself keeps what an interrupted technology has reached and RawObs.tech_progress reports it; the packs
    in the laboratories stay there; every unit of research is paid for once."""
    game, be, spec = switch_game, switch_game.be, sspec
    a, b, labs = "logistics", "engine", 2
    ia, ib = spec.techs.index(a), spec.techs.index(b)
    assert spec.tech_packs[ia, spec.item_index[GREEN]] == 0 and spec.tech_packs[ib, spec.item_index[GREEN]] == 1
    ra, rb = (labs * float(spec.lab_speed[0]) / float(spec.tech_cost[i] * spec.tech_time[i]) for i in (ia, ib))  # share per second
    tick = 1 / 60
    _laboratories(game, labs)
    # after a start from idle a laboratory waits for its first packs: the daemon serves it every fourth run
    wait = (4 * be.info(0)["period"] + 6) * tick
    assert not game.raw.tech_progress.any() and _research(be)["cur"] is False
    game.do("research", a)
    raw = game.do("wait", n=3)
    g = _research(be)
    pa = raw.research_frac.item()
    assert raw.research_cur.item() == ia and (30.5 - wait) * ra <= pa <= 30.5 * ra
    assert g["cur"] == a and g["queue"] == [a] and g["progress"] == pytest.approx(pa, abs=1e-6) and not g["saved"]
    assert raw.tech_progress[0, ia].item() == pa and raw.tech_progress.count_nonzero() == 1
    assert not game.valid("research", a) and game.valid("research", b)
    # b takes over: the game keeps what a has reached (LuaTechnology.saved_progress) and RawObs reports it
    raw = game.do("research", b)
    g = _research(be)
    assert raw.research_cur.item() == ib and g["cur"] == b and g["queue"] == [b]
    assert g["saved"] == {a: pytest.approx(pa, abs=1e-6)} and raw.tech_progress[0, ia].item() == pytest.approx(pa, abs=1e-6)
    assert raw.tech_progress[0, ib].item() == raw.research_frac.item() == pytest.approx(g["progress"], abs=1e-6)
    # the labs keep their red packs and are handed the green ones with the switch: they work on b from the first tick
    assert all(lab.get(RED, 0) >= 1 and lab.get(GREEN, 0) >= 1 for lab in g["labs"])
    assert raw.research_frac.item() == pytest.approx(0.5 * rb, abs=tick * rb + 2e-6)
    raw = game.do("wait", n=5)
    g = _research(be)
    pb = raw.research_frac.item()
    assert raw.research_cur.item() == ib and pb == pytest.approx(50.5 * rb, abs=tick * rb + 2e-6)
    assert g["progress"] == pytest.approx(pb, abs=1e-6) and g["saved"] == {a: pytest.approx(pa, abs=1e-6)}
    assert raw.tech_progress[0, ia].item() == pytest.approx(pa, abs=1e-6) and raw.tech_progress[0, ib].item() == pb
    assert game.working("lab") == labs and game.consumed(GREEN) >= pb * spec.tech_cost[ib] - 1  # the labs work on b now
    # back to a: it goes on from where it was left - at once, the labs still hold red packs - and b waits with what it has
    raw = game.do("research", a)
    g = _research(be)
    assert raw.research_cur.item() == ia and g["cur"] == a and g["queue"] == [a]
    assert raw.research_frac.item() == pytest.approx(pa + 0.5 * ra, abs=2 * tick * ra + 2e-6)
    assert g["progress"] == pytest.approx(raw.research_frac.item(), abs=1e-6) and g["saved"] == {b: pytest.approx(pb, abs=1e-6)}
    assert raw.tech_progress[0, ib].item() == pytest.approx(pb, abs=1e-6) and raw.tech_progress.count_nonzero() == 2
    # the green packs stay in the labs, which a does not use: none is lost and none goes back to the stockpile
    for item in (RED, GREEN):
        stock, used, in_labs = _packs(game, g, item)
        assert stock + used + in_labs == PACKS and in_labs >= labs, item
    # a is finished in the time that was left of it (121 s; from nothing it takes 150 s) ...
    raw = _run_out(game, (1 - raw.research_frac.item()) / ra)
    g = _research(be)
    assert game.tech(a) and raw.research_cur.item() == -1 and g["cur"] is False and g["queue"] == []
    assert g["saved"] == {b: pytest.approx(pb, abs=1e-6)} and raw.tech_progress[0, ia].item() == 0
    assert raw.tech_progress[0, ib].item() == pytest.approx(pb, abs=1e-6) and raw.tech_progress.count_nonzero() == 1
    # ... and b, chosen again, in what was left of b (700 s of its 750 s)
    raw = game.do("research", b)
    assert raw.research_frac.item() == pytest.approx(pb + 0.5 * rb, abs=2 * tick * rb + 2e-6) and not _research(be)["saved"]
    raw = _run_out(game, (1 - raw.research_frac.item()) / rb)
    g = _research(be)
    assert game.tech(a) and game.tech(b) and raw.research_cur.item() == -1 and not raw.tech_progress.any() and not g["saved"]
    # every unit of research was paid for once (a lab may have started one more pack when a research was done)
    units = spec.tech_cost[ia] + spec.tech_cost[ib]
    assert units <= game.consumed(RED) <= units + labs and spec.tech_cost[ib] <= game.consumed(GREEN) <= spec.tech_cost[ib] + labs
    for item in (RED, GREEN):
        stock, used, in_labs = _packs(game, g, item)
        assert stock + used + in_labs == PACKS, item
    assert be.info(0)["rejects"] == 0


def test_without_research_switching_the_executor_refuses_a_second_research(game, spec):
    """The default MDP: the mask offers no RESEARCH while one runs and the executor refuses one that comes all the
    same.  The per-technology progress is reported there too."""
    be = game.be
    a, b = "logistics", "radar"
    ia = spec.techs.index(a)
    ra = float(spec.lab_speed[0]) / float(spec.tech_cost[ia] * spec.tech_time[ia])
    _laboratories(game, 1)
    game.do("research", a)
    raw = game.do("wait", n=2)
    p = raw.research_frac.item()
    assert p > 0.03 and not game.valid("research", a) and not game.valid("research", b)
    assert raw.tech_progress[0, ia].item() == p and raw.tech_progress.count_nonzero() == 1
    be.do(0, "research", b)  # (past the mask)
    assert be.rejected_actions[0] == 1 and "another research is running" in be.last_reject[0]
    raw, g = game.raw, _research(be)
    assert raw.research_cur.item() == ia and g["cur"] == a and g["queue"] == [a] and not g["saved"]
    assert raw.research_frac.item() == pytest.approx(p + 0.5 * ra, abs=2 / 60 * ra + 2e-6)  # a went on for the action's half second
    assert raw.tech_progress[0, ia].item() == raw.research_frac.item() and raw.tech_progress.count_nonzero() == 1
    be.rejected_actions[0] = 0


def test_a_build_the_executor_refuses_carries_its_reason_for_the_trace(game, spec):
    """Issue 64: a BUILD the executor refuses through its fail() (here one past the mask, with no machine in stock) is not accepted, so its
    reason is ``last_refused``, the field play.py writes as the trace's ``refused`` (docs/LOGI_EVAL.md 5.4), not only the "blocked: ..." ones;
    the next step clears it.  The mod's own text, as the game answered it."""
    be, kind = game.be, "rocket-silo:rocket-part"
    assert game.stock("rocket-silo") == 0 and not game.valid("build", kind)
    be.do(0, "build", kind)  # (past the mask)
    why = f"build {kind}: no rocket-silo in stock"
    assert be.rejected_actions[0] == 1 and be.last_refused[0] == why and be.last_reject[0] == f"build({kind}): {why}"
    assert be.busy_refusals[0] == 0 and be.blocked_actions[0] == 0
    be.do(0, "wait")
    assert be.last_refused[0] is None and be.rejected_actions[0] == 1
    be.rejected_actions[0] = 0

def test_with_research_switching_the_executor_refuses_what_the_mask_excludes(switch_game, sspec):
    """The variant's rule - a laboratory, an available technology, not the current research - is checked by the
    executor on the game's own state.  What breaks it is refused and changes nothing: not the research, not the
    queue, not what the game has saved of an interrupted technology, not the packs in the laboratories.  Among them
    is the one request the game itself would accept: behind a running research it queues a technology that waits
    for that research, and the switch would then end with no research at all."""
    game, be, spec = switch_game, switch_game.be, sspec
    inst = be.instances[0]

    def refused(tech, why):
        """RESEARCH past the mask, as the action alone (no tick is run): the reason, and the game is as it was."""
        assert not game.valid("research", tech)
        before, count = _research(be), be.info(0)["rejects"]
        res = inst.call("macro_step", v="research", arg=tech, ticks=0)
        assert res["ok"] is False and _research(be) == before, (tech, res)
        assert res["err"] == f"research {tech}: {why}" and be.info(0)["rejects"] == count + 1, res
        return before

    # no laboratory: neither a start ...
    be.cheat(0, techs=GREEN_TECHS)
    start = refused("automation", "no laboratory")
    assert start["cur"] is False and start["queue"] == [] and start["labs"] == []
    # ... nor, with a research running, a switch (the research is put there by the test: no action can start it)
    inst.lua("game.forces.player.add_research('automation')")
    assert refused("radar", "no laboratory")["queue"] == ["automation"]
    inst.lua("game.forces.player.research_queue = {}")
    # two laboratories; radar is left with some progress, logistics runs
    a, b = "logistics", "radar"
    _laboratories(game, 2)
    game.do("research", b)
    game.do("wait")
    game.do("research", a)
    game.do("wait", n=2)
    was = refused(a, "it is the current research")
    assert was["cur"] == a and was["queue"] == [a] and was["progress"] > 0.05 and set(was["saved"]) == {b} and was["saved"][b] > 0.05
    assert all(lab.get(RED, 0) >= 1 for lab in was["labs"])
    refused("logistics-2", "a prerequisite is not researched")  # it waits for the current research: the game would queue it
    refused("concrete", "a prerequisite is not researched")  # ... and one that waits for technologies nobody is researching
    refused("steel-processing", "the game refuses")  # finished
    assert _research(be) == was
    # through the backend: counted, time passes, the research goes on
    ia = spec.techs.index(a)
    ra = 2 * float(spec.lab_speed[0]) / float(spec.tech_cost[ia] * spec.tech_time[ia])
    for n, (tech, why) in enumerate([("logistics-2", "a prerequisite is not researched"), (a, "it is the current research")], 1):
        be.do(0, "research", tech)
        assert be.rejected_actions[0] == n and be.last_reject[0] == f"research({tech}): research {tech}: {why}"
    raw, now = game.raw, _research(be)
    assert raw.research_cur.item() == ia and now["cur"] == a and now["queue"] == [a] and now["saved"] == was["saved"]
    assert now["progress"] == pytest.approx(was["progress"] + 2 * 0.5 * ra, abs=2 / 60 * ra)
    assert raw.tech_progress[0, spec.techs.index(b)].item() == pytest.approx(was["saved"][b], abs=1e-6) and raw.tech_progress.count_nonzero() == 2
    # The whole rule in this state, technology by technology: what the mask offers is carried out (the executor's own
    # checks refuse nothing that is valid), everything else is refused.
    taken = 0
    for tech in (spec.techs[i] for i in spec.research_techs):
        offered = game.valid("research", tech)
        res = inst.call("macro_step", v="research", arg=tech, ticks=0)
        assert res["ok"] is offered, (tech, res)
        if offered:  # ... and back to a, which is on offer now
            be._obs[0] = be._read_obs(0, 0)
            assert _research(be)["cur"] == tech and game.valid("research", a) and not game.valid("research", tech)
            assert inst.call("macro_step", v="research", arg=a, ticks=0)["ok"] is True
            taken += 1
        be._obs[0] = be._read_obs(0, 0)
    now = _research(be)
    assert taken >= 5 and now["cur"] == a and now["queue"] == [a] and now["saved"] == was["saved"]


def test_the_simulator_and_the_game_agree_on_a_switching_sequence(switch_game, sspec, scodec):
    """The same actions in both backends: the same current research and the same research actions on offer after
    every one, and per-technology progress that differs by nothing but the laboratories' wait for their first packs."""
    from factorio_rl.sim import FactorySim, SimConfig

    game, be, spec = switch_game, switch_game.be, sspec
    a, b, labs = "logistics", "engine", 2
    _laboratories(game, labs)
    sim = FactorySim(spec, 1, "cpu", SimConfig.deterministic())
    sim.set_state(stock={RED: PACKS, GREEN: PACKS, "coal": 300}, machines={**PLANT, "lab": labs}, techs=GREEN_TECHS)
    # Tolerance.  The simulator's laboratories work from the moment a technology is chosen.  So do the game's when a
    # research is replaced: the executor hands them the packs with the switch.  After a start from idle they begin
    # when the daemon has brought the packs, and it serves a laboratory every fourth run.  Here a is started and b is
    # only ever switched to: in a the game is behind by at most that wait in every laboratory and never ahead, in b
    # the two agree (2e-6: the observation string has six decimals).
    wait = (4 * be.info(0)["period"] + 6) / 60
    behind = torch.zeros(spec.n_techs)
    ia = spec.techs.index(a)
    behind[ia] = labs * float(spec.lab_speed[0]) * wait / float(spec.tech_cost[ia] * spec.tech_time[ia])
    plan = [("research", a), ("wait", None), ("wait", None), ("research", b), ("wait", None), ("wait", None), ("wait", None),
            ("research", a), ("wait", None), ("research", b), ("wait", None), ("wait", None), ("research", a)]
    plan += [("research", b), ("research", a)] * 10 + [("wait_long", None)]  # (switching every half second costs no laboratory time)
    sl = spec.research_slice
    for step, (verb, arg) in enumerate(plan):
        game.do(verb, arg)
        sim.step(torch.tensor([spec.encode_action(verb, arg)]))
        assert bool(sim.last_valid[0]), (step, verb, arg)
        real, model = game.raw, sim.raw()
        assert real.research_cur.item() == model.research_cur.item() and torch.equal(real.tech_done, model.tech_done), step
        assert torch.equal(scodec.action_mask(real)[:, sl], scodec.action_mask(model)[:, sl]), step
        diff = (model.tech_progress - real.tech_progress)[0]
        assert bool((diff >= -2e-6).all()) and bool((diff <= behind + 2e-6).all()), (step, verb, arg, diff[diff != 0])
    ib = spec.techs.index(b)
    assert real.research_cur.item() == ia and real.tech_progress[0, ia] > 0.5 and real.tech_progress[0, ib] > 0.03  # a runs, b waits
    assert real.tech_progress.count_nonzero() == 2 and be.rejected_actions[0] == 0


def test_the_laboratories_keep_up_when_the_research_goes_back_and_forth(switch_game, sspec, scodec):
    """A RESEARCH lasts one run of the logistics daemon, and a laboratory's turn comes every fourth run.  Decisions
    that go back and forth between two technologies - one RESEARCH per decision, or with a hand craft in between -
    show every laboratory the same technology on each of its turns, so the daemon alone would never bring half of
    them the pack that only the other technology needs: that technology would be researched at half the simulator's
    speed for as long as the rhythm lasts.  The executor hands every laboratory the packs of the new research with
    the switch, and the game keeps up with the simulator."""
    from factorio_rl.sim import FactorySim, SimConfig

    game, be, spec = switch_game, switch_game.be, sspec
    labs = 4  # one for each of the daemon's four turns
    a, b, c = "solar-energy", "processing-unit", "productivity-module-3"
    blue, purple = "chemical-science-pack", "production-science-pack"
    techs = [blue, purple, "productivity-module-2"]  # (with these done, b and c are open)
    items = {blue: PACKS, purple: PACKS, "iron-plate": 400}
    ia, ib, ic = (spec.techs.index(t) for t in (a, b, c))
    packs = lambda i: {spec.items[j] for j in spec.tech_packs[i].nonzero()[0]}
    assert packs(ib) - packs(ia) == {blue} and packs(ic) - packs(ia) == {blue, purple}  # what a laboratory does not hold from a
    lab_seconds = lambda i: float(spec.tech_cost[i] * spec.tech_time[i])
    _laboratories(game, labs, techs, items)
    sim = FactorySim(spec, 1, "cpu", SimConfig.deterministic())
    sim.set_state(stock={RED: PACKS, GREEN: PACKS, "coal": 300, **items}, machines={**PLANT, "lab": labs}, techs=GREEN_TECHS + techs)
    # a is started from idle, where the laboratories wait for the daemon once; b and c are only ever switched to
    wait = (4 * be.info(0)["period"] + 6) / 60
    behind = torch.zeros(spec.n_techs)
    behind[ia] = labs * float(spec.lab_speed[0]) * wait / lab_seconds(ia)
    sl = spec.research_slice

    def play(plan):
        for step, (verb, arg) in enumerate(plan):
            game.do(verb, arg)
            sim.step(torch.tensor([spec.encode_action(verb, arg)]))
            assert bool(sim.last_valid[0]), (step, verb, arg)
            real, model = game.raw, sim.raw()
            assert real.research_cur.item() == model.research_cur.item() and torch.equal(real.tech_done, model.tech_done), step
            assert torch.equal(scodec.action_mask(real)[:, sl], scodec.action_mask(model)[:, sl]), step
            diff = (model.tech_progress - real.tech_progress)[0]
            assert bool((diff >= -2e-6).all()) and bool((diff <= behind + 2e-6).all()), (step, verb, arg, diff[diff != 0])
        return game.raw, _research(be)

    play([("research", a), ("wait", None)])
    pairs = 150
    raw, g = play([("research", b), ("research", a)] * pairs)  # the rhythm repeats every 2 runs of the daemon
    assert raw.tech_progress[0, ib].item() == pytest.approx(labs * pairs * 0.5 / lab_seconds(ib), abs=2e-6)  # every laboratory, all the time
    assert all(lab.get(blue, 0) >= 1 for lab in g["labs"])
    craft = ("craft", "iron-gear-wheel")
    raw, g = play([("research", c), craft, ("research", a), craft] * (pairs // 2))  # ... every 4 runs
    assert raw.tech_progress[0, ic].item() == pytest.approx(labs * (pairs // 2) * 1.0 / lab_seconds(ic), abs=2e-6)
    assert all(lab.get(purple, 0) >= 1 for lab in g["labs"])
    assert raw.tech_progress[0, ib].item() == pytest.approx(labs * pairs * 0.5 / lab_seconds(ib), abs=2e-6) and raw.research_cur.item() == ia
    # no pack is lost on the way: in the stockpile, used up, or in a laboratory
    for item in (RED, GREEN, blue, purple):
        stock, used, in_labs = _packs(game, g, item)
        assert stock + used + in_labs == PACKS and labs <= in_labs <= 4 * labs, item
    assert be.info(0)["rejects"] == 0


def test_random_research_switches_are_never_refused(switch_game, sspec, scodec):
    """Whatever RESEARCH the variant's mask allows, the game carries out - while interrupted technologies pile up,
    get finished and unlock others - and RawObs agrees with the game's own book-keeping after every action."""
    game, be, spec = switch_game, switch_game.be, sspec
    _laboratories(game, 4)
    be.cheat(0, items={RED: 400, GREEN: 400})
    g = torch.Generator().manual_seed(3)
    sl = spec.research_slice
    raw = game.raw
    units, done0, switches, chosen = scodec.research_units(raw).item(), int(raw.tech_done.sum()), 0, set()
    for _ in range(120):
        options = torch.nonzero(scodec.action_mask(raw)[0, sl]).flatten() + sl.start
        if len(options) and torch.rand(1, generator=g).item() < 0.5:
            verb, arg = spec.decode_action(int(options[torch.randint(len(options), (1,), generator=g)]))
            switches += int(raw.research_cur.item() >= 0)
            chosen.add(arg)
        else:
            verb, arg = "wait", None
        raw = game.do(verb, arg)  # (checks the mask and that nothing was refused)
        book = _research(be)
        cur = raw.research_cur.item()
        assert (spec.techs[cur] if cur >= 0 else False) == book["cur"] and book["queue"] == ([book["cur"]] if book["cur"] else [])
        assert verb != "research" or book["cur"] == arg or game.tech(arg)  # it runs (or was half a second from being finished)
        want = torch.zeros(spec.n_techs)
        for name, share in book["saved"].items():
            want[spec.techs.index(name)] = share
        if cur >= 0:
            want[cur] = book["progress"]
        assert torch.allclose(raw.tech_progress[0], want, atol=1e-6) and not (raw.tech_progress * raw.tech_done).any()
        now = scodec.research_units(raw).item()
        assert now >= units  # never down, not by a rounding error: what the game saves of a technology is what it had, to the last digit
        units = now
    assert switches >= 30 and len(chosen) >= 6 and int(raw.tech_done.sum()) > done0 and raw.tech_progress.count_nonzero() >= 3
    assert be.info(0)["rejects"] == 0


def test_an_interrupted_research_survives_saving_and_reloading(switch_game, sspec):
    """What a technology was left with is part of the game's state, and the executor's setting of the mod's storage."""
    game, be, spec = switch_game, switch_game.be, sspec
    a, b = "logistics", "radar"
    ia, ib = spec.techs.index(a), spec.techs.index(b)
    _laboratories(game, 1)
    game.do("research", a)
    game.do("wait", n=2)
    game.do("research", b)
    game.do("wait")
    before = be.raw()
    assert before.research_cur.item() == ib and before.tech_progress[0, ia] > 0.03 and before.tech_progress.count_nonzero() == 2
    inst = be.instances[0]
    inst.stop(save=True)  # the server writes the save and quits
    inst.start(inst.saves_dir / "macro.zip")
    be._obs[0] = be._read_obs(0, 0)
    after = be.raw()
    for f in fields(RawObs):
        assert torch.equal(getattr(before, f.name), getattr(after, f.name)), f.name
    raw = game.do("research", a)  # still a switch, and a goes on from where it was left
    ra = float(spec.lab_speed[0]) / float(spec.tech_cost[ia] * spec.tech_time[ia])
    assert raw.research_cur.item() == ia and raw.research_frac.item() == pytest.approx(before.tech_progress[0, ia].item() + 0.5 * ra, abs=2 / 60 * ra + 2e-6)
    assert raw.tech_progress[0, ib].item() == pytest.approx(before.research_frac.item(), abs=1e-6) and be.info(0)["rejects"] == 0


def test_a_research_about_to_finish_reads_as_complete_and_is_not(switch_game, sspec, scodec):
    """RawObs.tech_progress has the six decimals of the observation string: a research within 5e-7 of its completion
    reads 1.0 and is not done - and, left for another research just then, goes on reading 1.0 for as long as it waits.
    Mask and progress measure take that as it comes (tests/test_spec.py); the game finishes it when it is chosen again."""
    game, be, spec = switch_game, switch_game.be, sspec
    a, b = "logistics", "radar"
    ia, ib = spec.techs.index(a), spec.techs.index(b)
    measure = lambda raw: scodec.research_units(raw).item()
    _laboratories(game, 1)
    game.do("research", a)
    # (a research gets there by itself when one tick of the laboratories is less than 5e-7 of it - rocket-silo with
    # one laboratory moves 2.8e-7 a tick - and otherwise by chance; here the game is told)
    be.instances[0].lua("game.forces.player.research_progress = 0.9999997")
    be._obs[0] = be._read_obs(0, 0)
    raw = game.raw
    assert raw.research_cur.item() == ia and raw.research_frac.item() == 1.0 and raw.tech_progress[0, ia].item() == 1.0
    assert not game.tech(a) and _research(be)["cur"] == a
    m0 = measure(raw)
    raw = game.do("research", b)  # a is left where it is: the game saves it, and RawObs goes on reading 1.0 for it
    g = _research(be)
    assert g["cur"] == b and g["saved"] == {a: pytest.approx(0.9999997, abs=1e-9)}
    assert raw.tech_progress[0, ia].item() == 1.0 and not game.tech(a) and game.valid("research", a)
    m1 = measure(raw)
    raw = game.do("wait")
    assert raw.tech_progress[0, ia].item() == 1.0 and not game.tech(a) and raw.tech_progress[0, ib] > 0.03
    m2 = measure(raw)
    raw = game.do("research", a)  # the laboratory holds red packs: a is finished in the first tick
    g = _research(be)
    assert game.tech(a) and raw.research_cur.item() == -1 and raw.tech_progress[0, ia].item() == 0
    assert g["cur"] is False and g["queue"] == [] and set(g["saved"]) == {b}
    assert measure(raw) == m2 and m2 > m1 >= m0  # finishing it adds nothing: it counted in full already
    assert be.info(0)["rejects"] == 0


# ----------------------------------------------------------------------------- logistics (MacroSpec(logistics=...))
def test_the_logistics_variant_plays_in_the_real_game_with_unmeasured_features():
    """Wave 1: the executor does not report the measured features of the variant yet (slice E), so the backend fills
    them with the neutral value zero; the variant's own vocabulary is accepted by the mod and played like any other."""
    lspec = MacroSpec(logistics="inserters", defence=True)
    be = RealBackend(lspec, 1, instance_ids=[95], seed=SEED, cfg=RealConfig(reseed=False))
    try:
        be.reset()
        codec = MacroCodec(lspec)
        game = Game(be, codec)
        raw = game.raw
        for f in ("idle_cause", "flow_eta", "site_dist", "ore_dist", "water_dist", "base_extent", "skill_record", "builder_busy",
                  "link_tiles", "entities_per_pack"):
            x = getattr(raw, f)
            assert x.shape[0] == 1 and not bool(x.any()), f
        assert raw.idle_cause.shape == (1, lspec.n_kinds, 4) and raw.skill_record.shape == (1, lspec.n_kinds, 5)
        assert raw.flow_eta.shape == (1, lspec.n_items) and raw.ore_dist.shape == (1, len(RESOURCES))
        assert game.stock("iron-plate") == 8
        game.do("craft", "burner-inserter")  # a recipe of the variant's vocabulary, enabled from the start
        be.do(0, "wait")
        assert game.stock("burner-inserter") == 1 and game.consumed("iron-plate") >= 2
        assert codec.encode(game.raw, codec.init_state(game.raw)).shape == (1, codec.obs_dim) and be.rejected_actions[0] == 0
        assert be.spec.fingerprint == lspec.fingerprint and be._spec_json["logistics"] == "inserters"
        # no job kind in this stage, but the variant's depot service exists: depot_hauling is declared and the audit's minimum holds
        from factorio_rl.trace import audit_virtual_scope

        first = be.counters_report(0, force=True)["virtual_scope"]
        assert "depot_hauling" in first and audit_virtual_scope(lspec, first) == []
    finally:
        be.close()


# ----------------------------------------------------------------------------- counters (docs/LOGI_EVAL.md section 5, slice E)
GROUND_LUA = (
    "local s = game.surfaces.nauvis local out = {fuel = {}, furnace_in = {}, furnace_out = {}, chest = {}, lab = {}, boiler_water = 0, "
    "engine_steam = 0, boiler_steam = 0, burners = 0} "
    "local function add(t, inv) for _, st in ipairs(inv.get_contents()) do t[st.name] = (t[st.name] or 0) + st.count end end "
    "for _, e in pairs(s.find_entities_filtered{force = 'player', type = {'furnace', 'mining-drill', 'boiler', 'lab', 'container', 'generator'}}) do "
    "if e.type == 'furnace' then add(out.furnace_in, e.get_inventory(defines.inventory.crafter_input)) "
    "add(out.furnace_out, e.get_inventory(defines.inventory.crafter_output)) end "
    "if e.type == 'lab' then add(out.lab, e.get_inventory(defines.inventory.lab_input)) end "
    "if e.type == 'container' then add(out.chest, e.get_inventory(defines.inventory.chest)) end "
    "if e.type == 'boiler' then out.boiler_water = out.boiler_water + e.get_fluid_count('water') "
    "out.boiler_steam = out.boiler_steam + e.get_fluid_count('steam') end "
    "if e.type == 'generator' then out.engine_steam = out.engine_steam + e.get_fluid_count('steam') end "
    "local f = e.get_fuel_inventory() if f then out.burners = out.burners + 1 add(out.fuel, f) end end "
    "rcon.print(helpers.table_to_json(out))"
)


def test_counters_agree_with_what_the_game_itself_holds_on_a_known_layout(game, spec):
    """The only defence against a move counted in the wrong scope (the audit cannot see mislabelling): a small fixed factory built
    with BUILD actions (a burner drill and a stone furnace on real fuel, an offshore pump, a boiler, a steam engine and a lab
    researching), run for a while, then every scope's count is compared with what the game's own inventories and production
    statistics say moved.  Counts are cumulative, so a scope is checked against the statistic plus what is still inside the entity."""
    from factorio_rl.trace import FLOW_SCOPES, _check_counters, audit_scopes

    be = game.be
    be.cheat(0, techs=POWER_TECHS, items={"offshore-pump": 1, "boiler": 1, "steam-engine": 1, "lab": 1, "small-electric-pole": 30,
                                          "coal": 300, "automation-science-pack": 20, "burner-mining-drill": 1, "stone-furnace": 1,
                                          "wooden-chest": 1})
    for kind in ("offshore-pump", "boiler", "steam-engine", "lab", "burner-mining-drill:iron-ore", "stone-furnace:iron-plate"):
        game.build(kind)
    game.do("research", "automation")
    game.do("wait_long", n=6)
    be.counters_report(0, force=True)
    rec = be.counters_report(0, force=True)
    _check_counters(rec, "known layout", spec.gd.items)
    assert audit_scopes([rec]) == []  # nothing moved in a scope the game declares real
    truth = json.loads(be.instances[0].lua(GROUND_LUA))
    mv, path = rec["moved"], rec["path"]
    side = lambda scope, key, item: mv[scope][key].get(item, 0.0)
    near = lambda a, b, tol: abs(a - b) <= tol
    produced, consumed = game.produced, game.consumed
    # drill_output: what came out of the drill's chest is what the drill mined, less what still lies in the chest
    assert near(side("drill_output", "removed", "iron-ore") + truth["chest"].get("iron-ore", 0), produced("iron-ore"), 1.5)
    assert side("drill_output", "inserted", "iron-ore") == 0
    # ingredients / products: the furnace was fed iron ore and its plates were taken out; nothing else was moved in these scopes
    assert near(side("ingredients", "inserted", "iron-ore"), consumed("iron-ore") + truth["furnace_in"].get("iron-ore", 0), 1.5)
    assert near(side("products", "removed", "iron-plate"), produced("iron-plate") - truth["furnace_out"].get("iron-plate", 0), 1.5)
    assert side("ingredients", "removed", "iron-ore") == 0 and side("products", "inserted", "iron-plate") == 0
    assert side("ingredients", "inserted", "iron-plate") == 0 and side("ingredients", "inserted", "automation-science-pack") == 0
    # fuel: coal and wood into the drill, the furnace and the boiler: put in = burnt + what still lies in the fuel slots
    assert truth["burners"] == 3  # drill, furnace, boiler
    for f in ("coal", "wood"):
        assert near(side("fuel", "inserted", f), consumed(f) + truth["fuel"].get(f, 0), float(truth["burners"])), f
    # lab_packs: the packs put into the lab are the packs the research used plus the packs still in the lab (a pack in use is counted
    # as consumed when it starts)
    assert near(side("lab_packs", "inserted", "automation-science-pack"),
                consumed("automation-science-pack") + truth["lab"].get("automation-science-pack", 0), 1.5)
    assert side("silo_parts", "inserted", "rocket-part") == 0
    # boiler_water: the boilers' intake is what they burnt to steam (the game's statistics) plus what is still in them.  The pump's
    # credit is checked against two things the script does not write: it is the water the boilers took plus the water still in the
    # stockpile's pool (read from the observation), and (below) the steam by amount against the game's steam statistics.
    fs = json.loads(be.instances[0].lua(
        "local f = game.forces.player.get_fluid_production_statistics(game.surfaces.nauvis) "
        "rcon.print(helpers.table_to_json({water_used = f.get_output_count('water'), steam_made = f.get_input_count('steam'), "
        "steam_used = f.get_output_count('steam')}))"))
    taken = side("boiler_water", "inserted", "water")
    assert near(taken, fs["water_used"] + truth["boiler_water"], 5.0 + 0.02 * fs["water_used"])
    assert near(side("boiler_water", "removed", "water"), taken + game.stock("water"), 5.0 + 0.02 * taken)
    # what the path block says, item by item, is the sum over the scopes (the format checks it) and the game's statistics
    assert near(path["iron-ore"]["produced"], produced("iron-ore"), 1e-9) and near(path["iron-plate"]["consumed"], consumed("iron-plate"), 1e-9)
    assert path["iron-plate"]["daemon_removed"] == side("products", "removed", "iron-plate")
    assert path["iron-ore"]["daemon_inserted"] == side("ingredients", "inserted", "iron-ore")
    # the steam moved is outside the item vocabulary: it is kept apart, and it is the boiler's steam handed to the engine
    steam = rec["moved"]["steam"]  # steam is a name of the format (logi-counters/3)
    assert rec["path"]["steam"]["daemon_removed"] == steam["removed"]["steam"] and "moved_unlisted" not in rec
    assert steam["removed"]["steam"] > 0 and steam["inserted"]["steam"] > 0
    assert steam["inserted"]["steam"] <= steam["removed"]["steam"] + 1e-6
    # by amount: the steam the daemon took out of the boilers is what they made less what still lies in them, and what it handed to the
    # engines is what they used plus what still lies in them (the game's own statistics and fluid boxes)
    assert near(steam["removed"]["steam"], fs["steam_made"] - truth["boiler_steam"], 20.0 + 0.05 * fs["steam_made"])
    assert near(steam["inserted"]["steam"], fs["steam_used"] + truth["engine_steam"], 20.0 + 0.05 * fs["steam_used"])
    # nothing in the ordinary game moves in a scope the daemon does not serve here
    for scope in ("depot_hauling", "ammunition", "repairs"):
        assert not any(mv[scope]["inserted"].values()) and not any(mv[scope]["removed"].values())
    assert set(mv) == set(FLOW_SCOPES)
    assert rec["entities"]["lost"]["machines"] == 0 and rec["entities"]["rebuilt"]["machines"] == 0


def test_the_declared_virtual_scope_is_derived_from_the_games_state_and_never_changes(game, spec):
    """Each class of the default game's virtual_scope follows from the flag or code path of the running game; the list is the same on
    every report; it satisfies the audit's minimum for the variant; and the abstractions follow the game's real state (here the
    inventory bonus, read from the force)."""
    from factorio_rl.trace import audit_virtual_scope, min_virtual_scope

    be = game.be
    first = be.counters_report(0, force=True)["virtual_scope"]
    # depot_hauling is declared only where a cell with a depot chest can exist (not in the default game); the audit's minimum for the
    # default variant no longer lists it (logi-counters/3), so the declaration passes the audit as it is
    assert audit_virtual_scope(spec, first) == []
    bonus = int(be.instances[0].lua("rcon.print(game.forces.player.character_inventory_slots_bonus)"))
    assert bonus > 0 and "inventory_bonus" in first
    assert be.instances[0].lua("rcon.print(tostring(game.surfaces.nauvis.find_entities_filtered{name = 'character'}[1].destructible))").strip() == "false"
    assert "character_indestructible" in first
    assert "depot_hauling" not in first  # no depot chest in this game: the daemon's moves are all in their own scopes
    assert "port_selection" not in first and "oracle_skill_stub" not in first  # the variant's, not the default's
    assert "ammunition" not in first and "repairs" not in first and "battery_planner" not in first  # no turret in the default spec
    game.do("mine", "wood")
    game.do("wait_long", n=3)
    again = be.counters_report(0, force=True)["virtual_scope"]
    assert again == first
    # the declaration is recomputed from the game on every report and a change during a game is an error, not a stale declaration
    flip = "game.surfaces.nauvis.find_entities_filtered{name = 'character'}[1].destructible = %s"
    be.instances[0].lua(flip % "true")
    try:
        with pytest.raises(Exception, match="virtual_scope changed"):
            be.counters_report(0, force=True)
    finally:
        be.instances[0].lua(flip % "false")
    assert be.counters_report(0, force=True)["virtual_scope"] == first
    # a game that has no inventory bonus does not declare it: the flag is read from the game, not written down
    lean = RealBackend(spec, 1, instance_ids=[91], seed=SEED, cfg=RealConfig(reseed=False, executor={"inventory_bonus": 0}))
    try:
        lean.reset()
        scope = lean.counters_report(0, force=True)["virtual_scope"]
        assert "inventory_bonus" not in scope and set(scope) == set(first) - {"inventory_bonus"}
    finally:
        lean.close()


def test_ammunition_repairs_and_pumpjack_counters_agree_with_the_game(war, dspec):
    """The scopes the default layout cannot reach, against what the game itself holds: magazines loaded into gun turrets (the turrets'
    own inventories), repair packs spent (the stockpile before and after) and a pumpjack's crude oil (the game's own production statistic)."""
    be = war.be
    ents = _camp(war, turrets=2, magazines=40, repair=4)
    war.do("wait")
    mv = be.counters_report(0, force=True)["moved"]
    loaded = int(be.instances[0].lua(
        "local n = 0 for _, e in pairs(game.surfaces.nauvis.find_entities_filtered{name = 'gun-turret', force = 'player'}) do "
        "n = n + e.get_inventory(defines.inventory.turret_ammo).get_item_count() end rcon.print(n)"))
    assert loaded > 0 and mv["ammunition"]["inserted"].get("firearm-magazine", 0) == loaded + war.consumed("firearm-magazine")
    assert war.stock("firearm-magazine") == 40 - loaded  # what left the stockpile is what the turrets hold
    t = next(e for e in ents if e["kind"] == "gun-turret")
    before = war.stock("repair-pack")
    hurt = ("local e = game.surfaces.nauvis.find_entities_filtered{position = {%f, %f}, radius = 0.4, force = 'player'}[1] "
            "e.damage(300, 'enemy', 'physical') rcon.print(e.max_health - e.health)")
    missing = float(be.instances[0].lua(hurt % (t["x"], t["y"])))
    war.do("wait")
    rep = be.counters_report(0, force=True)["moved"]["repairs"]["inserted"]
    assert rep.get("repair-pack", 0) == before - war.stock("repair-pack") >= 1 and war.consumed("repair-pack") == rep["repair-pack"]
    assert be.info(0)["repairs_used"] == rep["repair-pack"] and missing >= 300
    # a pumpjack: the oil the daemon takes out of its fluid box is what the game counts as produced
    be.cheat(0, techs=[x for x in dspec.techs if x != "oil-processing"],
             items={"pumpjack": 1, "small-electric-pole": 120, "offshore-pump": 1, "boiler": 1, "steam-engine": 2, "coal": 200})
    for kind in ("offshore-pump", "boiler", "steam-engine", "steam-engine"):
        war.build(kind)
    war.build("pumpjack:crude-oil")
    war.do("wait_long")
    oil = be.counters_report(0, force=True)["moved"]["drill_output"]["removed"].get("crude-oil", 0)
    assert oil > 0 and oil == pytest.approx(war.produced("crude-oil"), rel=0.1, abs=50)  # the game's own production statistic
    # fluid INGREDIENTS (a refinery's, a chemical plant's) are not exercised here: they need the oil chain's technologies and a pole
    # line to a second site; they go through the same feed() as the solids and are covered by the audit's path equality only

