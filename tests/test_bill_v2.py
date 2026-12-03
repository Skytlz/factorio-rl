"""Bill v2 (second review, bug 1): ``MacroSpec(bill=True)`` can be played from the start inventory.

Under v1 the bill of the first furnace cell asked for inserters (and chests) that the player cannot have yet: an inserter needs the technology
``electronics``, whose trigger is 10 copper plates produced, which only a furnace makes.  BUILD stayed masked for ever (0 furnaces, 0 technologies).
Under v2 (``MacroCodec.bill_need``) a part of the bill that cannot be obtained yet, the inserter and the chest while no unlocked hand recipe makes
them, counts only as far as the stock holds it; the furnace cell of the first minutes is hand-fed, as a player builds it.  Pure tests (CPU).
"""
import pytest
import torch

from factorio_rl import spec as spec_module
from factorio_rl.baselines import ScriptedStrategist
from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv
from factorio_rl.sim import FactorySim, SimConfig
from factorio_rl.sim.durations import DurationTable
from factorio_rl.spec import START_ITEMS, MacroCodec, MacroSpec

FURNACE = "stone-furnace:iron-plate"
V1_FINGERPRINT = "8821ecb15967"  # bill + builder_jobs under bill v1, retired: nothing was trained on it


@pytest.fixture(scope="module")
def bspec():
    return MacroSpec(bill=True, builder_jobs=True)


@pytest.fixture(scope="module")
def codec(bspec):
    return MacroCodec(bspec)


def start_raw(codec, **extra):
    """The start inventory of the game, no technology, a site for every kind."""
    s = codec.spec
    raw = codec.blank_raw(1)
    raw.stock[:] = 0
    for n, a in {**START_ITEMS, **extra}.items():
        raw.stock[0, s.item_index[n.replace("_", "-")]] = a
    raw.tech_done[:] = False
    raw.site_ok[:] = True
    return raw


def test_bill_v1_is_retired_and_v2_has_its_own_fingerprint(bspec):
    assert bspec.fingerprint != V1_FINGERPRINT and spec_module.JOB_SETTINGS["bill"] == 2


def test_the_first_furnace_cell_is_legal_from_the_start_stock_once_the_chests_can_be_made(bspec, codec):
    """The deadlock itself: START_ITEMS (8 iron plates, 1 wood, a drill, a furnace) and no technology.  v1 asked for 3 inserters; v2 asks for the two
    chests only (an inserter cannot be made yet), and the wood for them (2 each) is what the player mines."""
    k = bspec.kind_index[FURNACE]
    a = bspec.build_slice.start + k
    raw = start_raw(codec)
    need = codec.bill_need(raw.stock, raw.tech_done, raw.pole_need)[0, k]
    assert need[bspec.item_index["inserter"]] == 0 and need[bspec.item_index["wooden-chest"]] == 2 and need[bspec.item_index["stone-furnace"]] == 1
    assert not codec.action_mask(raw)[0, a]  # one wood: no chests yet
    assert codec.action_mask(start_raw(codec, wood=4))[0, a]  # mined: the first furnace cell is legal
    assert not codec.action_mask(start_raw(codec, wood=3))[0, a]  # a chest short (two wood each)
    assert not codec.action_mask(start_raw(codec, wood=4, stone_furnace=0))[0, a]  # the machine itself is never waived


def test_a_part_that_cannot_be_obtained_counts_up_to_the_stock_and_the_job_takes_what_is_there(bspec, codec):
    k = bspec.kind_index[FURNACE]
    kk = torch.tensor([k])
    ins = bspec.item_index["inserter"]
    raw = start_raw(codec, wood=4, inserter=1)
    assert codec.bill_need(raw.stock, raw.tech_done, raw.pole_need)[0, k, ins] == 1  # min(2, 1)
    ok, consume, gain, secs = codec.build_execute(raw.stock, raw.tech_done, kk, raw.pole_need)
    assert ok[0] and consume[0, ins] == 1 and consume[0, bspec.item_index["wood"]] == 4 and consume[0, bspec.item_index["stone-furnace"]] == 1
    raw = start_raw(codec, wood=4)
    ok, consume, _, _ = codec.build_execute(raw.stock, raw.tech_done, kk, raw.pole_need)
    assert ok[0] and consume[0, ins] == 0  # nothing to take, nothing charged: mask and execution agree


def test_the_part_counts_in_full_again_once_its_recipe_is_unlocked(bspec, codec):
    k = bspec.kind_index[FURNACE]
    ins, ch = bspec.item_index["inserter"], bspec.item_index["wooden-chest"]
    raw = start_raw(codec, wood=4)
    assert codec.bill_unobtainable(raw.tech_done)[0].nonzero().flatten().tolist() == [ins]  # the chest's recipe is open from the start, the inserter's is not
    unlock = bspec.hand_unlock[:, bspec.item_hand[ins]].nonzero()[0]  # the technology that opens the inserter
    raw.tech_done[:, unlock] = True
    assert not codec.bill_unobtainable(raw.tech_done).any()
    assert codec.bill_need(raw.stock, raw.tech_done, raw.pole_need)[0, k, ins] == 2 and codec.bill_need(raw.stock, raw.tech_done, raw.pole_need)[0, k, ch] == 2
    assert not codec.action_mask(raw)[0, bspec.build_slice.start + k]  # no copper plates for the circuits: the hand cannot make the inserters
    raw.stock[0, bspec.item_index["copper-plate"]] = 10
    raw.stock[0, bspec.item_index["iron-plate"]] = 40
    assert codec.action_mask(raw)[0, bspec.build_slice.start + k]  # hand-craftable from plates, as in v1


def test_a_burner_crafter_has_no_inserter_for_its_fuel(bspec):
    """Bill v2: fuel and ore share the depot chest and the ingredient inserter (a mixed chest)."""
    row = bspec.kind_bill[bspec.kind_index[FURNACE]]
    assert {bspec.items[i]: float(row[i]) for i in row.nonzero()[0]} == {"stone-furnace": 1.0, "inserter": 2.0, "wooden-chest": 2.0}


def play(spec, mode, steps, B=4):
    codec = MacroCodec(spec)
    sim = FactorySim(spec, B, "cpu", SimConfig.deterministic(), seed=1, duration_table=DurationTable.load())
    env = MacroVecEnv(sim, codec, EnvConfig(max_steps=steps + 10))
    agent = ScriptedStrategist(spec)
    _, mask = env.reset()
    g = torch.Generator().manual_seed(0)
    fur = [k for k in range(spec.n_kinds) if spec.kinds[k].name.startswith("stone-furnace")]
    for _ in range(steps):
        a = agent.act(env.raw, mask) if mode == "scripted" else torch.multinomial(mask.float(), 1, generator=g)[:, 0]
        _, mask, _, _, _ = env.step(a)
    raw = env.raw
    lab_techs = torch.tensor([bool(spec.gd.techs[n].unit_ingredients) for n in spec.techs])  # a technology a lab researches (its unit has ingredients), read from the data
    return raw.machines[:, fur].sum(1), raw.tech_done.sum(1), (raw.tech_done & lab_techs).sum(1)


def test_the_scripted_game_places_its_first_furnace_and_reaches_science_from_the_start_in_the_simulator(bspec):
    """bill + builder_jobs, the default start, the scripted strategist: under v1 this game ends with 0 furnaces and 0 technologies."""
    furnaces, techs, researched = play(bspec, "scripted", 200)
    assert (furnaces >= 1).all() and (techs >= 3).all(), (furnaces, techs)
    assert (researched >= 1).all(), researched  # a technology that needs a lab: science packs reached one (electronics alone is a trigger technology)


def test_a_random_masked_game_places_its_first_furnace_and_makes_progress_from_the_start_in_the_simulator(bspec):
    furnaces, techs, _ = play(bspec, "random", 800)
    assert (furnaces >= 1).all() and (techs >= 1).any(), (furnaces, techs)  # (256 games of 3000 decisions had 0 furnaces under v1)


def test_the_default_spec_does_not_depend_on_the_bill_items(monkeypatch):
    """Second review, 'should fix': game data without a bill item refuses the settings that use the table, not the default spec."""
    base = MacroSpec().fingerprint
    monkeypatch.setitem(spec_module.BILL_ITEMS, "chest", "no-such-chest")
    sp = MacroSpec()
    assert sp.fingerprint == base and not sp.bill_waivable.any() and (sp.kind_bill.sum(1) == 1).all()  # the machine items alone
    for kw in (dict(bill=True, builder_jobs=True), dict(remove=True, builder_jobs=True), dict(logistics="belts")):
        with pytest.raises(ValueError, match="bill"):
            MacroSpec(**kw)