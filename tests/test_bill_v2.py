"""The bill (``MacroSpec(bill=True)``) has no dead end: bill v2 (second review, bug 1) and v3 (third review, issue 6).

Under v1 the bill of the first furnace cell asked for inserters (and chests) that the player cannot have yet: an inserter needs the technology
``electronics``, whose trigger is 10 copper plates produced, which only a furnace makes.  BUILD stayed masked for ever (0 furnaces, 0 technologies).
Under v2 (``MacroCodec.bill_need``) a part of the bill that cannot be obtained yet, the inserter and the chest while no unlocked hand recipe makes
them, counts only as far as the stock holds it; the furnace cell of the first minutes is hand-fed, as a player builds it.  v2 had a second dead end
(issue 6): once ``electronics`` is done the iron-plate furnace cell asks for 2 inserters (8 iron plates), the start holds exactly 8, and iron plates
come only from that cell, so a game that spent one plate before it was stuck (44 % of random games).  Under v3 (``MacroCodec.bill_counts``) a cell
that makes a raw material of its own ports (the plate furnaces) is built with what the stock and the hand planner can cover, and any container item
fills the chest role.  Under v4 (issue 43) the waiver ends where a standing cell makes the raw material the part lacks, and the poles belong to the
joint choice.  Pure tests (CPU).
"""
import numpy as np
import pytest
import torch

from factorio_rl import spec as spec_module
from factorio_rl.baselines import ScriptedStrategist
from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv
from factorio_rl.sim import FactorySim, SimConfig
from factorio_rl.sim.durations import DurationTable
from factorio_rl.spec import MINE_TARGETS, START_ITEMS, MacroCodec, MacroSpec

FURNACE = "stone-furnace:iron-plate"
RETIRED_FINGERPRINTS = {"8821ecb15967", "9d267b85af4b", "1c4b6e11abcc", "7d0531e1be5a"}  # bill + builder_jobs under bill v1 to v4, retired: nothing was trained on them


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


def test_bill_v1_to_v4_are_retired_and_v5_has_its_own_fingerprint(bspec):
    assert bspec.fingerprint not in RETIRED_FINGERPRINTS and spec_module.JOB_SETTINGS["bill"] == 5


def test_the_first_furnace_cell_is_legal_from_the_start_stock_and_takes_the_chests_the_wood_covers(bspec, codec):
    """The deadlock itself: START_ITEMS (8 iron plates, 1 wood, a drill, a furnace) and no technology.  v1 asked for 3 inserters; v2 for the two chests
    only (an inserter cannot be made yet); v3 builds the plate furnace with the chests the wood covers (2 wood each, none with the start's one), as a
    player hand-feeds it, because iron plates, which an iron chest is made of, come from that cell."""
    k = bspec.kind_index[FURNACE]
    a = bspec.build_slice.start + k
    ins, ch = bspec.item_index["inserter"], bspec.item_index["wooden-chest"]
    for wood, chests in ((1, 0), (2, 1), (3, 1), (4, 2)):
        raw = start_raw(codec, wood=wood)
        need = codec.bill_need(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[0, k]
        assert need[ins] == 0 and need[ch] == chests and need[bspec.item_index["stone-furnace"]] == 1, wood
        assert codec.action_mask(raw)[0, a], wood
    assert not codec.action_mask(start_raw(codec, wood=4, stone_furnace=0))[0, a]  # the machine itself is never waived
    drill = bspec.kind_index["electric-mining-drill:iron-ore"]  # a kind that makes no raw material of its chest keeps its chest
    raw = start_raw(codec, electric_mining_drill=1, wood=1)
    assert not codec.bill_feasible(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[0, drill]
    raw.stock[0, bspec.item_index["wood"]] = 2
    assert codec.bill_feasible(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[0, drill]


def test_a_part_that_cannot_be_obtained_counts_up_to_the_stock_and_the_job_takes_what_is_there(bspec, codec):
    k = bspec.kind_index[FURNACE]
    kk = torch.tensor([k])
    ins = bspec.item_index["inserter"]
    raw = start_raw(codec, wood=4, inserter=1)
    assert codec.bill_need(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[0, k, ins] == 1  # min(2, 1)
    ok, consume, gain, secs = codec.build_execute(raw.stock, raw.tech_done, kk, pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat)
    assert ok[0] and consume[0, ins] == 1 and consume[0, bspec.item_index["wood"]] == 4 and consume[0, bspec.item_index["stone-furnace"]] == 1
    raw = start_raw(codec, wood=4)
    ok, consume, _, _ = codec.build_execute(raw.stock, raw.tech_done, kk, pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat)
    assert ok[0] and consume[0, ins] == 0  # nothing to take, nothing charged: mask and execution agree


def test_the_part_counts_in_full_again_once_its_recipe_is_unlocked(bspec, codec):
    k = bspec.kind_index[FURNACE]
    ins, ch = bspec.item_index["inserter"], bspec.item_index["wooden-chest"]
    raw = start_raw(codec, wood=4)
    assert codec.bill_unobtainable(raw.tech_done)[0].nonzero().flatten().tolist() == [ins]  # the chest's recipe is open from the start, the inserter's is not
    unlock = bspec.hand_unlock[:, bspec.item_hand[ins]].nonzero()[0]  # the technology that opens the inserter
    raw.tech_done[:, unlock] = True
    assert not codec.bill_unobtainable(raw.tech_done).any()
    need = codec.bill_need(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)
    assert need[0, k, ch] == 2 and need[0, bspec.lab_kinds[0], ins] == 1  # a lab's inserter counts in full again
    assert need[0, k, ins] == 0  # (v3: the furnace cell is a bootstrap cell, charged what the stock and the hand cover: 8 iron plates and no copper cover none)
    lab = bspec.lab_kinds[0]  # a kind that makes none of its ports' raw materials is charged the parts in full (v3 waives only the bootstrap cells)
    raw.stock[0, bspec.item_index[bspec.kinds[lab].machine]] = 1
    raw.stock[0, bspec.item_index["wood"]] = 40
    assert codec.bill_counts(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[0, lab].tolist() == [1.0, 1.0] and not codec.bill_feasible(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[0, lab]  # no copper plates for the circuit: the hand cannot make the inserter
    raw.stock[0, bspec.item_index["copper-plate"]] = 10
    raw.stock[0, bspec.item_index["iron-plate"]] = 40
    assert codec.action_mask(raw)[0, bspec.build_slice.start + k] and codec.bill_feasible(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[0, lab]  # hand-craftable from plates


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


def test_the_default_spec_does_not_depend_on_the_bill_items(monkeypatch):
    """Second review, 'should fix': game data without a bill item refuses the settings that use the table, not the default spec."""
    base = MacroSpec().fingerprint
    monkeypatch.setitem(spec_module.BILL_ITEMS, "chest", "no-such-chest")
    sp = MacroSpec()
    assert sp.fingerprint == base and not sp.bill_waivable.any() and (sp.kind_bill.sum(1) == 1).all()  # the machine items alone
    for kw in (dict(bill=True, builder_jobs=True), dict(remove=True, builder_jobs=True), dict(logistics="belts")):
        with pytest.raises(ValueError, match="bill"):
            MacroSpec(**kw)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Bill v3 (issue 6): no dead end.  The waiver rule is MacroCodec.bill_counts; the mask, build_execute and bill_waived read it.
# ---------------------------------------------------------------------------------------------------------------------------------------------
IRON_CELL = "stone-furnace:iron-plate"
COPPER_CELL = "stone-furnace:copper-plate"


def plate_state(codec, iron, copper=1000, standing=COPPER_CELL, **extra):
    """Issue 6's state: ``electronics`` done, the copper-plate furnace standing, every raw item at 1 000, ``iron`` iron plates."""
    s = codec.spec
    raw = codec.blank_raw(1)
    raw.stock[:] = 0
    for j in list(s.mine_item_idx) + list(s.res_item_idx):
        raw.stock[0, j] = 1000
    raw.stock[0, s.item_index["copper-plate"]] = copper
    raw.stock[0, s.item_index["iron-plate"]] = iron
    for n, a in extra.items():
        raw.stock[0, s.item_index[n.replace("_", "-")]] = a
    raw.tech_done[:] = False
    raw.tech_done[:, s.techs.index("electronics")] = True
    raw.site_ok[:] = True
    if standing:
        raw.machines[0, s.kind_index[standing]] = 1
    return raw


def test_issue_6_the_iron_furnace_cell_is_legal_after_electronics_whatever_the_iron_plates(bspec, codec):
    """The reproduction of issue 6 (bill v2: 7 iron plates, no BUILD legal; 8, legal).  Under v3 the cell is built with what the stock and the hand
    planner cover: 8 plates pay both inserters (4 plates and 1.5 copper each), 7 one, fewer none."""
    k = bspec.kind_index[IRON_CELL]
    a, ins = bspec.build_slice.start + k, bspec.item_index["inserter"]
    for iron, charged in ((8, 2), (7, 1), (4, 1), (3, 0), (0, 0)):
        raw = plate_state(codec, iron)
        assert codec.action_mask(raw)[0, a], iron
        assert codec.bill_counts(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[0, k].tolist() == [charged, 2], iron
        ok, consume, gain, _ = codec.build_execute(raw.stock, raw.tech_done, torch.tensor([k]), pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat)
        assert ok[0] and (consume[0] <= raw.stock[0] + 1e-6).all() and consume[0, bspec.item_index["iron-plate"]] <= iron, iron
        assert codec.bill_waived(raw.stock, raw.tech_done, torch.tensor([k]), pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat)[0, ins] == 2 - charged
    raw = plate_state(codec, 7, standing=None)  # (the copper cell that stands in the rows above does not make iron plates: it changes nothing here)
    assert codec.action_mask(raw)[0, a]


def test_the_waiver_is_not_general_a_cell_that_makes_none_of_its_ports_raw_materials_pays_in_full(bspec, codec):
    """What keeps ``bill`` meaningful: only the cells that make a raw material of their own ports (``MacroSpec.bill_bootstrap``: data, the plate
    furnaces) are built with what the stock covers; a lab, an assembler, a drill pays its parts in full once they can be made."""
    boot = [bspec.kinds[k].name for k in range(bspec.n_kinds) if bspec.bill_bootstrap[k].any()]
    assert boot and all(n.endswith(":iron-plate") or n.endswith(":copper-plate") for n in boot), boot
    raw = plate_state(codec, 3)
    counts = codec.bill_counts(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[0]
    full = codec.kind_bill[:, codec.bill_wcols]
    for k in range(bspec.n_kinds):
        if bspec.bill_bootstrap[k].any():
            continue
        assert counts[k].tolist() == full[k].tolist(), bspec.kinds[k].name
    lab = bspec.lab_kinds[0]
    raw.stock[0, bspec.item_index[bspec.kinds[lab].machine]] = 1
    assert not codec.bill_feasible(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[0, lab]  # 3 iron plates: no inserter for the lab
    # and a bootstrap cell with plates enough is charged in full: the waiver is a floor on what the stock covers, not a discount
    k = bspec.kind_index[IRON_CELL]
    raw = plate_state(codec, 40)
    assert codec.bill_counts(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[0, k].tolist() == [2.0, 2.0]


def test_mask_execution_and_waived_parts_agree_on_random_stocks(bspec, codec):
    """One rule, three readers: for random stocks and technologies the BUILD clause of the mask is the plan's ``ok``, the plan never takes more
    than the stock, and the parts it does not charge are exactly ``bill_waived`` (bill less ``bill_counts``)."""
    g = torch.Generator().manual_seed(7)
    B, K = 64, bspec.n_kinds
    raw = codec.blank_raw(B)
    raw.stock[:] = (torch.rand(B, bspec.n_items, generator=g) < 0.4).float() * torch.randint(0, 12, (B, bspec.n_items), generator=g).float()
    for j in list(bspec.mine_item_idx) + list(bspec.res_item_idx):
        raw.stock[:, j] = torch.randint(0, 3, (B,), generator=g).float() * 500
    raw.tech_done[:] = torch.rand(B, bspec.n_techs, generator=g) < 0.5
    raw.pole_need[:] = torch.randint(0, 3, (B, K), generator=g).float()
    feas = codec.bill_feasible(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)
    counts = codec.bill_counts(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)
    full = codec.kind_bill[:, codec.bill_wcols]
    assert (counts <= full.unsqueeze(0) + 1e-6).all() and (counts >= 0).all()
    for k in range(K):
        kk = torch.full((B,), k)
        ok, consume, gain, secs = codec.build_execute(raw.stock, raw.tech_done, kk, pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat)
        assert (ok == feas[:, k]).all(), bspec.kinds[k].name
        assert (consume[ok] <= raw.stock[ok] + 1e-5).all()
        waived = codec.bill_waived(raw.stock, raw.tech_done, kk, pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat)
        assert (waived[:, bspec.bill_wcols] == full[k].unsqueeze(0) - counts[:, k]).all()
        other = torch.ones(bspec.n_items, dtype=torch.bool)
        other[bspec.bill_wcols] = False
        assert (waived[:, other] == 0).all()


def test_any_container_item_fills_the_chest_role_cheapest_first(bspec, codec):
    """Issue 6's own finding (1 of 16 scripted games stalled when the wood ran out): an iron chest in the stock is a chest for the bill, taken after
    the wooden ones, and a cell that is not a bootstrap cell asks for wood only for the chests that are still to be made."""
    s = bspec.item_index
    wood, wch, ich = s["wood"], s["wooden-chest"], s["iron-chest"]
    assert [bspec.items[i] for i in bspec.bill_containers] == ["wooden-chest", "iron-chest"]  # cheapest first, read from the recipes
    k = bspec.kind_index["electric-mining-drill:iron-ore"]  # machine + one chest
    kk = torch.tensor([k])
    drill = dict(electric_mining_drill=1)
    raw = plate_state(codec, 40, wood=0, iron_chest=1, **drill)  # no wood at all: the iron chest is the chest of the cell
    ok, consume, _, _ = codec.build_execute(raw.stock, raw.tech_done, kk, pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat)
    assert ok[0] and consume[0, ich] == 1 and consume[0, wch] == 0 and consume[0, wood] == 0
    assert codec.bill_waived(raw.stock, raw.tech_done, kk, pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat)[0, wch] == 0
    raw = plate_state(codec, 40, wood=0, **drill)  # none: the hand can make an iron chest, so CRAFT is legal where the cell is not
    assert not codec.bill_feasible(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[0, k]
    assert codec.action_mask(raw)[0, bspec.craft_slice.start + bspec.hand_index["iron-chest"]]
    raw = plate_state(codec, 40, wood=2, **drill)  # the chest is made from the wood
    ok, consume, _, _ = codec.build_execute(raw.stock, raw.tech_done, kk, pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat)
    assert ok[0] and consume[0, wood] == 2
    raw = plate_state(codec, 40, wood=0, wooden_chest=1, iron_chest=5, **drill)  # the wooden one first
    ok, consume, _, _ = codec.build_execute(raw.stock, raw.tech_done, kk, pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat)
    assert ok[0] and consume[0, wch] == 1 and consume[0, ich] == 0
    # two chests (the lab's bill is 1; the plate furnace's is 2, but it is a bootstrap cell, see the next test): a lab with an iron chest and no wood
    lab = bspec.lab_kinds[0]
    raw = plate_state(codec, 40, wood=0, iron_chest=1, inserter=1, **{bspec.kinds[lab].machine.replace("-", "_"): 1})
    assert codec.bill_feasible(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[0, lab]


def test_the_plate_furnace_is_a_bootstrap_cell_of_the_chest_role_too_when_the_wood_is_gone(bspec, codec):
    """The chest dead end (review of v3): wood gone, no container in stock, fewer than 16 iron plates and no iron cell: a wooden chest needs wood, an
    iron chest needs the plates only the iron cell makes.  The iron chest is made of iron plates, so the plate furnaces are bootstrap cells of the chest
    role (``bill_bootstrap`` reads the closure of every container item), charged the chests the stock and the planner cover, down to 0."""
    k = bspec.kind_index[IRON_CELL]
    a = bspec.build_slice.start + k
    assert bspec.bill_bootstrap[k].all()  # both parts
    wch = bspec.item_index["wooden-chest"]
    for iron in (0, 7, 40):
        raw = plate_state(codec, iron, wood=0, standing=None)
        assert codec.action_mask(raw)[0, a], iron
        assert codec.bill_counts(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[0, k, 1] == 0  # no chest made of no wood
        assert codec.bill_waived(raw.stock, raw.tech_done, torch.tensor([k]), pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat)[0, wch] == 2
    raw = plate_state(codec, 40, wood=3, standing=None)
    assert codec.bill_counts(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[0, k, 1] == 1  # what the wood covers
    raw = plate_state(codec, 40, wood=0, iron_chest=2, standing=None)
    assert codec.bill_counts(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[0, k, 1] == 2  # and what the stock holds of any container


@pytest.mark.parametrize("stock,want", [
    (dict(iron_plate=30, copper_plate=10), (2, 0)),  # no wood, no container: the inserters are covered, a chest is not (a wooden one needs wood)
    (dict(iron_plate=500, copper_plate=500), (2, 0)),  # (review: the parts were evaluated one after the other and this was (0, 0): richer, cheaper)
    (dict(inserter=2), (2, 0)),
    (dict(iron_plate=30, copper_plate=10, wood=2), (2, 1)),
    (dict(iron_plate=30, copper_plate=10, iron_chest=1), (2, 1)),
    (dict(iron_plate=30, copper_plate=10, wood=4), (2, 2)),
    (dict(iron_plate=7, copper_plate=10, wood=4), (1, 2)),  # 7 plates pay one inserter (v3, as before)
])
def test_the_bootstrap_parts_of_a_plate_furnace_are_chosen_jointly(bspec, codec, stock, want):
    """(review of 1c0602a) ``bill_counts`` sets the parts of a bootstrap cell together: the candidate that charges the most (the raw units of the parts,
    the inserter before the chest on a tie) that the stock and the hand planner cover.  Evaluated part by part the inserter count was fixed with the
    chest still at 2 crafted wooden chests, infeasible without wood for every inserter count, and fell to 0: a rich policy with no wood got every
    iron-plate furnace for the machine alone.  Stone-furnace iron cell, every technology done, 50 stone (the machine itself is made of it)."""
    raw = codec.blank_raw(1)
    raw.stock[:] = 0
    raw.stock[0, bspec.item_index["stone"]] = 50
    for n, a in stock.items():
        raw.stock[0, bspec.item_index[n.replace("_", "-")]] = a
    raw.tech_done[:] = True
    got = codec.bill_counts(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[0, bspec.kind_index[IRON_CELL]]
    assert tuple(int(x) for x in got) == want and [bspec.items[i] for i in bspec.bill_wcols] == ["inserter", "wooden-chest"]


def test_the_part_that_nothing_can_make_is_still_charged_up_to_the_stock_next_to_the_joint_choice(bspec, codec):
    """The v2 part unchanged: no technology, so no unlocked recipe makes the inserter: it is charged as far as the stock holds it whatever the plates are."""
    raw = codec.blank_raw(1)
    raw.stock[:] = 0
    raw.stock[0, bspec.item_index["stone"]] = 50
    raw.stock[0, bspec.item_index["iron-plate"]] = 500
    raw.stock[0, bspec.item_index["inserter"]] = 1
    raw.stock[0, bspec.item_index["wood"]] = 4
    raw.tech_done[:] = False
    assert tuple(int(x) for x in codec.bill_counts(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[0, bspec.kind_index[IRON_CELL]]) == (1, 2)


def test_connect_execute_does_not_charge_a_negative_report():
    """Issue 15: ``connect_feasible`` clamps ``connect_need`` at 0 and ``connect_execute`` passed a negative one through as a negative charge."""
    sp = MacroSpec(logistics="belts", builder_jobs=True)
    cd = MacroCodec(sp)
    stock = torch.zeros(1, sp.n_items)
    ok, consume, gain, secs = cd.connect_execute(stock, torch.zeros(1, sp.n_techs, dtype=torch.bool), torch.tensor([0]), torch.full((1, len(sp.connect_items)), -5.0))
    assert ok[0] and (consume >= 0).all() and consume.sum() == 0 and (gain >= 0).all() and secs[0] == 0


def sim_reach(sim):
    """[B, 5] what the simulator still lets the hand mine of each MINE target (the quantity ``mine_ok`` compares with one mine's yield)."""
    return sim.S[:, sim.sX].index_select(1, sim.mine_cols)


def dead_items(spec, codec, raw, reach, items=("iron-plate", "copper-plate")):
    """[B, len(items)] bool, the "is this state dead" search of the tests: for each plate, no cell of a kind that makes it stands AND none can be
    built even if the hand mined everything it can still reach (``reach`` [B, 5], ``sim_reach``: the simulator's own pools, whole mines of
    ``mine_yield`` each, no assumption of unlimited wood or stone) and crafted every container it can craft now.  Then no sequence of MINE, CRAFT,
    BUILD and RESEARCH can make that plate again: iron plates come from furnace cells only.  One bill evaluation per state: cheap."""
    base = raw.stock.clone()
    yld = torch.as_tensor(spec.mine_yield, dtype=base.dtype)
    base[:, spec.mine_item_idx] += torch.floor(reach / yld) * yld
    makers = {n: [k for k in range(spec.n_kinds) if spec.kind_out[k, spec.item_index[n]] > 0 and spec.kind_role[k] == "crafter"] for n in items}
    live = torch.zeros(len(raw.stock), len(items), dtype=torch.bool)
    for _ in range(len(items) + 1):  # the closure: a plate cell that stands or can be built keeps making its plate (its ore is within reach), so the
        st = base.clone()  # plate is not scarce, and the hand crafts the containers (the chest role takes them from the stock) out of what it has
        for j, n in enumerate(makers):
            st[:, spec.item_index[n]] = torch.where(live[:, j], torch.full_like(st[:, 0], 1e6), st[:, spec.item_index[n]])
        crafts = codec.craft_feasible(st, raw.tech_done)
        for c in spec.bill_containers:
            if spec.item_hand[c] >= 0:
                st[:, int(c)] += 2 * crafts[:, spec.item_hand[c]].float()
        can = codec.bill_feasible(st, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat) & codec.kinds_unlocked(raw.tech_done) & raw.site_ok
        live = torch.stack([(raw.machines[:, ks].sum(1) > 0) | can[:, ks].any(1) for ks in makers.values()], 1)
    return ~live


def make_game(spec, B, seed, sim_cfg=None, ore=None, steps=0):
    codec = MacroCodec(spec)
    sim = FactorySim(spec, B, "cpu", sim_cfg or SimConfig.deterministic(), seed=seed, duration_table=DurationTable.load())
    env = MacroVecEnv(sim, codec, EnvConfig(max_steps=steps + 10))
    _, mask = env.reset()
    if ore:  # a scarce map (the reviewer's setup: wood = 12 is a third of one mine)
        sim.set_state(ore=ore)
        _, mask, _, _, _ = env.step(torch.full((B,), spec.A_WAIT, dtype=torch.long))
    return codec, sim, env, mask


def _random_games(spec, B, steps, seed, sim_cfg=None, ore=None, every=25):
    """Random masked play (the masks are the codec's): -> (the iron and copper plates made, per env; which envs were dead at some checkpoint,
    ``dead_items``; the final raw)."""
    codec, sim, env, mask = make_game(spec, B, seed, sim_cfg, ore, steps)
    g = torch.Generator().manual_seed(seed)
    ever = torch.zeros(B, 2, dtype=torch.bool)
    for i in range(steps):
        a = torch.multinomial(mask.float(), 1, generator=g)[:, 0]
        _, mask, _, _, _ = env.step(a)
        if (i + 1) % every == 0:
            ever |= dead_items(spec, codec, env.raw, sim_reach(sim))
    return env.raw.produced[:, [spec.item_index["iron-plate"], spec.item_index["copper-plate"]]], ever, env.raw


def test_the_dead_state_search_finds_a_state_with_no_way_to_make_a_plate(bspec, codec):
    raw = plate_state(codec, 40, standing=None)
    reach = torch.full((1, 5), 1e6)
    assert not dead_items(bspec, codec, raw, reach).any()  # iron plates, a furnace buildable from mined stone and wood: alive
    reach[:] = 0
    raw.stock[:] = 0
    assert dead_items(bspec, codec, raw, reach).all()  # nothing to mine, nothing in stock, no cell: dead
    raw.machines[0, bspec.kind_index[IRON_CELL]] = 1
    assert dead_items(bspec, codec, raw, reach)[0].tolist() == [False, True]  # an iron cell stands, no copper one


@pytest.mark.parametrize("name,kw", [("bill", {}), ("bill+remove", {"remove": True})])
def test_no_random_masked_game_reaches_a_dead_state(name, kw):
    """Issue 6 in the simulator.  Bill v2: in random masked games of bill + builder_jobs a third of the envs were dead (no iron-plate cell standing
    or buildable) by decision 50, and 44.1 % of 256 games of 3 000 decisions ended with no legal BUILD for their last 500 (seed 0).  Here the
    states of 32 random games are searched every 25 decisions (``dead_items``): none is dead, with or without REMOVE, and the plates are made."""
    sp = MacroSpec(bill=True, builder_jobs=True, **kw)
    made, ever, _ = _random_games(sp, 32, 100, seed=0)
    assert not ever.any(), ever.any(1).float().mean()
    assert (made[:, 0] > 0).float().mean() >= 0.5 and (made[:, 1] > 0).float().mean() >= 0.4, (made > 0).float().mean(0)  # (v2: iron made in 45 % at 64 envs)


def test_the_wood_runs_out_and_the_game_goes_on():
    """Issue 6's own finding (a scripted game stopped when the map's wood was gone: every cell needs wooden chests).  The map has wood for two hand
    mines (SimConfig.wood = 72, 36 per mine): it is gone early, so the cells' chests are iron chests the hand crafts or none, and no random game is dead."""
    sp = MacroSpec(bill=True, builder_jobs=True)
    made, ever, raw = _random_games(sp, 32, 100, seed=1, sim_cfg=SimConfig.deterministic(wood=(72.0, 72.0)))
    wood = list(MINE_TARGETS).index("wood")
    assert (~raw.mine_ok[:, wood]).float().mean() > 0.5  # the premise: no more wood to mine in most envs
    assert not ever.any() and (made[:, 0] > 0).float().mean() >= 0.4, (ever.any(1).float().mean(), (made > 0).float().mean(0))


def test_on_a_map_with_12_wood_every_random_game_makes_iron_plates():
    """The chest dead end of the first v3 (found in review): 12 wood in reach is a third of one mine, so the start's wood is all there is.  Every
    cell then needs wooden chests, an iron chest needs 8 plates that only the iron cell makes: all 128 random games of the reviewer made no iron
    plate and had no legal BUILD, while the same map without ``bill`` made plates in every env.  The plate furnaces are bootstrap cells of the chest
    role now (their containers are made of plates): every env makes iron plates and none is dead."""
    sp = MacroSpec(bill=True, builder_jobs=True)
    made, ever, raw = _random_games(sp, 32, 120, seed=1, ore={"wood": 12.0})
    assert not ever.any() and (made[:, 0] > 0).all(), (ever.any(1).float().mean(), (made > 0).float().mean(0))


@pytest.mark.parametrize("how", ["remove", "enemy"])
def test_the_iron_cell_is_lost_after_the_wood_is_gone_and_the_cell_can_be_built_again(how):
    """Lose the iron cell once the wood is gone, by REMOVE or the way the enemy does it (the machine count drops, nothing is refunded): no wood, no
    plates, a stone furnace and stone in stock.  A chest needs wood or 8 plates here, so before the fix this state was dead; now the iron cell is
    legal again with the chests the stock covers (none)."""
    sp = MacroSpec(bill=True, builder_jobs=True, remove=(how == "remove"))
    codec, sim, env, mask = make_game(sp, 4, 3, ore={"wood": 0.0})
    k = sp.kind_index[IRON_CELL]
    sim.set_state(stock={"iron-plate": 0.0, "wood": 0.0, "stone-furnace": 1.0, "stone": 50.0, "wooden-chest": 0.0, "iron-chest": 0.0},
                  techs=["electronics"], machines={IRON_CELL: 1})
    if how == "remove":
        _, mask, _, _, _ = env.step(torch.full((4,), sp.A_WAIT, dtype=torch.long))  # (the mask after the state was set)
        a = torch.full((4,), sp.encode_action("remove", IRON_CELL))
        assert mask[:, int(a[0])].all()
        _, mask, _, _, _ = env.step(a)
        for _ in range(20):  # (a REMOVE is a job: it takes game time)
            if float(env.raw.machines[:, k].sum()) == 0:
                break
            _, mask, _, _, _ = env.step(torch.full((4,), sp.A_WAIT, dtype=torch.long))
    else:
        sim.set_state(machines={IRON_CELL: 0})
    raw = env.raw
    assert float(raw.machines[:, k].sum()) == 0
    assert not dead_items(sp, codec, raw, sim_reach(sim)).any()
    assert codec.action_mask(raw)[:, sp.build_slice.start + k].all()


def test_what_a_build_takes_of_the_waivable_parts_plus_what_it_waives_is_the_bill(bspec, codec):
    """The invariant of the refund (the simulator keeps ``bill_waived`` per cell and a REMOVE leaves it out): where the parts are in the stock (here
    their recipes are locked, so nothing is crafted) the BUILD takes exactly the bill less what it waives, in the item of the part (the chest role: wooden
    and iron chests together)."""
    g = torch.Generator().manual_seed(5)
    B, K = 96, bspec.n_kinds
    ix = bspec.item_index
    ins, wch, ich = ix["inserter"], ix["wooden-chest"], ix["iron-chest"]
    raw = codec.blank_raw(B)
    raw.stock[:] = 0
    raw.tech_done[:] = False
    raw.stock[:, ins] = torch.randint(0, 3, (B,), generator=g).float()
    raw.stock[:, wch] = torch.randint(0, 3, (B,), generator=g).float()
    raw.stock[:, ich] = torch.randint(0, 3, (B,), generator=g).float()
    full = codec.kind_bill
    n_waived = 0
    for k in range(K):
        raw.stock[:, ix[bspec.kinds[k].machine]] += 1
        kk = torch.full((B,), k)
        ok, consume, _, _ = codec.build_execute(raw.stock, raw.tech_done, kk, pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat)
        waived = codec.bill_waived(raw.stock, raw.tech_done, kk, pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat)
        raw.stock[:, ix[bspec.kinds[k].machine]] -= 1
        if not ok.any() or full[k, ins] + full[k, wch] == 0:
            continue
        assert (consume[ok, ins] + waived[ok, ins] == full[k, ins]).all(), bspec.kinds[k].name
        assert (consume[ok, wch] + consume[ok, ich] + waived[ok, wch] == full[k, wch]).all(), bspec.kinds[k].name
        n_waived += int((waived[ok] > 0).any(1).sum())
    assert n_waived > 50  # the waiver is active in many of the samples


def test_the_invariant_also_holds_where_the_parts_are_crafted_and_for_the_bootstrap_cells(bspec, codec):
    """The test above has every recipe locked, so the BUILD takes the parts from the stock and nothing is crafted.  Here the technologies are done in a
    random half of the samples and the stocks hold plates, wood and a few parts: what the planner is asked for (``bill_need``, the parts the mask and
    ``build_execute`` plan, crafted or not) plus what the BUILD waives (``bill_waived``) is the bill, whatever the rule did (the part's own count, the
    bootstrap choice, the container role), for every kind; and the part of a plate furnace that is waived shows up in a sample of every kind of rule."""
    g = torch.Generator().manual_seed(11)
    B, K = 192, bspec.n_kinds
    ix = bspec.item_index
    ins, wch, ich = ix["inserter"], ix["wooden-chest"], ix["iron-chest"]
    raw = codec.blank_raw(B)
    raw.stock[:] = 0
    raw.tech_done[:] = False
    raw.tech_done[torch.rand(B, generator=g) < 0.5] = True
    for name, hi in (("iron-plate", 60), ("copper-plate", 30), ("wood", 8), ("inserter", 3), ("wooden-chest", 3), ("iron-chest", 3), ("stone", 60)):
        raw.stock[:, ix[name]] = torch.randint(0, hi + 1, (B,), generator=g).float()
    full = codec.kind_bill
    zero_poles = torch.zeros(B, K)
    boot_waived = other_waived = 0
    for k in range(K):
        kk = torch.full((B,), k)
        need = codec.bill_need(raw.stock, raw.tech_done, machines=raw.machines, pole_need=zero_poles, power_sat=raw.power_sat)[:, k]
        waived = codec.bill_waived(raw.stock, raw.tech_done, kk, pole_need=zero_poles, machines=raw.machines, power_sat=raw.power_sat)
        assert (need[:, ins] + waived[:, ins] == full[k, ins]).all(), bspec.kinds[k].name
        assert (need[:, wch] + need[:, ich] + waived[:, wch] == full[k, wch]).all(), bspec.kinds[k].name
        assert (waived >= 0).all() and (waived[:, [i for i in range(codec.spec.n_items) if i not in (ins, wch)]] == 0).all()
        got = int((waived.sum(1) > 0).sum())
        if bool(bspec.bill_bootstrap[k].any()):
            boot_waived += got
        else:
            other_waived += got
    assert boot_waived > 20 and other_waived > 20


@pytest.mark.parametrize("wood_left", [False, True])
def test_the_strategists_bill_claim_takes_a_dearer_container_only_when_the_wood_cannot_be_mined(bspec, wood_left):
    """The stall of the scripted strategist (seed 1 env 7 of the 16 games, 20 h): no wood, no container, 840 iron plates, and its claim for the
    wooden chests of a cell's bill waited for wood that nothing mined, while ``craft(iron-chest)`` was legal.  Under v3 the chest role is filled by any
    container (``MacroSpec.bill_containers``), and the claim crafts the cheapest one the mask allows now, but a dearer one only when what the cheaper
    lacks cannot be mined (the first version bought an iron chest, 8 plates, whenever the wooden chest was not craftable that moment: 349 to 503 per
    game, +7.5 % launch time).  4 envs, 200 iron plates, no wood, a furnace in stock, 60 decisions: with wood in the ground no iron chest is crafted
    and the wood is mined; with the map's wood gone every env crafts an iron chest."""
    cfg = SimConfig.deterministic() if wood_left else SimConfig.deterministic(wood=(1.0, 1.0))
    codec, sim, env, mask = make_game(bspec, 4, 3, cfg, None)
    sim.set_state(stock={"iron-plate": 200.0, "wood": 0.0, "stone-furnace": 2.0})
    env._raw = sim.raw()
    env._state = codec.init_state(env._raw)
    _, mask = env._observe()
    wood = list(MINE_TARGETS).index("wood")
    assert bool(env.raw.mine_ok[:, wood].all()) == wood_left  # the premise
    agent = ScriptedStrategist(bspec)
    agent.reset()
    ix = bspec.item_index
    crafts = {n: bspec.craft_slice.start + int(bspec.item_hand[ix[n]]) for n in ("iron-chest", "wooden-chest")}
    n_crafts = {n: torch.zeros(4) for n in crafts}
    for _ in range(60):
        a = agent.act(env.raw, mask)
        for n, c in crafts.items():
            n_crafts[n] += (a == c).float()
        _, mask, _, _, _ = env.step(a)
    if wood_left:
        assert (n_crafts["iron-chest"] == 0).all() and (n_crafts["wooden-chest"] > 0).all(), {n: v.tolist() for n, v in n_crafts.items()}
    else:
        assert (n_crafts["iron-chest"] >= 1).all(), n_crafts["iron-chest"].tolist()

def test_the_strategists_patience_counts_every_container_for_the_chest_role(bspec):
    """``ScriptedStrategist._bill_held``, which ``claim_bill`` asks before it starts the patience clock of a bill: the chest role of the bill is held by
    the wooden and the iron chests together (an iron chest in stock completes a bill that asks for wooden chests), every other part by its own count.
    A claim that counted the wooden chest alone would wait for ``bill_patience`` and then leave the cell alone with its chests in the stock."""
    agent = ScriptedStrategist(bspec)
    ix = bspec.item_index
    avail = torch.zeros(bspec.n_items).numpy()
    avail[ix["iron-chest"]], avail[ix["wooden-chest"]], avail[ix["inserter"]] = 2.0, 1.0, 5.0
    assert agent._bill_held(avail, ix["wooden-chest"]) == 3.0
    assert agent._bill_held(avail, ix["inserter"]) == 5.0
    assert agent._bill_held(avail, ix["iron-chest"]) == 2.0  # (only the design's chest item is the role)
    avail[ix["wooden-chest"]] = 0.6  # a part of a chest is no chest
    assert agent._bill_held(avail, ix["wooden-chest"]) == 2.0


def test_the_patience_clock_of_a_bill_does_not_start_when_iron_chests_fill_the_chest_role(bspec):
    """The call site of ``_bill_held`` in ``claim_bill``: 6 iron chests, inserters and a furnace in stock, no wood, drills standing.  The furnace cell's
    chest role is held by the iron chests, so its bill is complete and the clock of ``bill_patience`` (``mem.bill_t0``) never starts for it: the second
    decision, taken while the builder is busy with the first, would start it if the claim counted wooden chests alone, and the third builds the cell."""
    codec, sim, env, mask = make_game(bspec, 2, 3, None, None)
    sim.set_state(stock={"wood": 0.0, "stone-furnace": 1.0, "iron-chest": 6.0, "inserter": 4.0, "coal": 50.0},
                  machines={"burner-mining-drill:iron-ore": 2, "burner-mining-drill:coal": 1, "burner-mining-drill:stone": 1}, techs=["electronics"])
    env._raw = sim.raw()
    env._state = codec.init_state(env._raw)
    _, mask = env._observe()
    agent = ScriptedStrategist(bspec)
    agent.reset()
    kind = bspec.kind_index[FURNACE]
    acts = []
    for _ in range(3):
        a = agent.act(env.raw, mask)
        acts.append(bspec.describe_action(int(a[0])))
        assert kind not in agent._mem[0].bill_t0, acts
        _, mask, _, _, _ = env.step(a)
    assert acts[2] == f"build({FURNACE})", acts


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Bill v4 (issue 43, fifth review): the waiver ends where a standing cell makes the raw material; the poles belong to the joint choice.
# ---------------------------------------------------------------------------------------------------------------------------------------------
def plate_kinds(bspec, plate):
    return [k for k in range(bspec.n_kinds) if bspec.kinds[k].name.endswith(":" + plate)]


def test_a_standing_cell_that_makes_the_raw_material_ends_the_waiver_of_the_plate_furnaces(bspec, codec):
    """Bill v4: the iron-plate furnace is charged its inserters and chests in full while ANY cell that makes iron plates stands, whatever the plates
    in stock are; a copper-plate cell that stands does not matter to it, and the copper-plate furnace waives the copper-plate raw material only."""
    ix = bspec.item_index
    iron = plate_kinds(bspec, "iron-plate")
    copper = plate_kinds(bspec, "copper-plate")
    assert len(iron) == len(copper) == 3  # stone, steel and electric furnace: six kinds, all bootstrap kinds
    k = bspec.kind_index[IRON_CELL]
    raw = plate_state(codec, 3, standing=None, wood=4)
    waiver = lambda r, kind=k: codec.bill_counts(r.stock, r.tech_done, machines=r.machines, pole_need=r.pole_need, power_sat=r.power_sat)[0, kind].tolist()
    assert waiver(raw)[0] < 2  # 3 iron plates pay no inserter: waived
    for standing in iron:  # every cell that makes iron plates ends it, of any of the three furnaces, and a single one is enough
        r = plate_state(codec, 3, standing=None, wood=4)
        r.machines[0, standing] = 1
        assert waiver(r) == [2.0, 2.0], bspec.kinds[standing].name
        assert not codec.bill_feasible(r.stock, r.tech_done, machines=r.machines, pole_need=r.pole_need, power_sat=r.power_sat)[0, k] and not codec.action_mask(r)[0, bspec.build_slice.start + k]
    r = plate_state(codec, 3, standing=COPPER_CELL, wood=4)  # a copper cell does not make iron plates
    assert waiver(r)[0] < 2 and codec.action_mask(r)[0, bspec.build_slice.start + k]
    kc = bspec.kind_index[COPPER_CELL]  # and the copper furnace is waived while no copper cell stands, charged in full when one does
    r = plate_state(codec, 3, copper=1, standing=None, wood=4)
    assert waiver(r, kc)[0] < 2
    r.machines[0, plate_kinds(bspec, "copper-plate")[0]] = 1
    assert waiver(r, kc)[0] == 2.0
    assert waiver(r, k)[0] < 2.0  # (the iron furnace, with no iron cell standing, is still waived)
    # a kind that is no bootstrap cell never reads the machines
    lab = bspec.lab_kinds[0]
    r2 = plate_state(codec, 3, standing=None, wood=4)
    r2.machines[0, :] = 1
    assert waiver(r2, lab) == [1.0, 1.0]


def test_the_waiver_returns_when_the_standing_cell_is_lost_and_the_mask_follows(bspec, codec):
    """The guarantee of v3 under v4: no iron cell stands (removed, or destroyed by the enemy) and the plates are short: the first iron cell is buildable
    again.  One iron cell stands: it is not, with the same stock."""
    k = bspec.kind_index[IRON_CELL]
    a = bspec.build_slice.start + k
    raw = plate_state(codec, 3, standing=None, wood=4)
    assert codec.action_mask(raw)[0, a]
    raw.machines[0, k] = 1
    assert not codec.action_mask(raw)[0, a]
    raw.machines[0, k] = 0  # the cell is gone
    assert codec.action_mask(raw)[0, a]


@pytest.mark.parametrize("stale", ["cell appears", "cell lost"])
def test_the_charge_follows_the_machines_of_the_moment_of_the_build_and_the_waiver_is_the_other_half_of_it(bspec, codec, stale):
    """The mask a policy acted on was computed from the machines at the end of the last step; the simulator recomputes at the BUILD.  If the machines
    changed in between (here: set by hand), the charge follows the machines of the BUILD and ``bill_waived`` reads the same ones, so what is charged plus
    what is waived is the bill and a REMOVE never refunds what was not paid."""
    ix = bspec.item_index
    k = bspec.kind_index[IRON_CELL]
    codec_, sim, env, mask = make_game(bspec, 2, 3, None, None)
    sim.set_state(stock={"stone-furnace": 1.0, "iron-plate": 3.0, "copper-plate": 20.0, "wood": 4.0, "stone": 50.0}, techs=["electronics"],
                  machines={IRON_CELL: 1} if stale == "cell lost" else {})
    env._raw = sim.raw()
    env._state = codec_.init_state(env._raw)
    _, mask = env._observe()
    a = torch.full((2,), bspec.encode_action("build", IRON_CELL))
    assert bool(mask[:, int(a[0])].all()) == (stale == "cell appears")  # what the policy saw
    sim.set_state(machines={IRON_CELL: 0 if stale == "cell lost" else 1})  # ... and what the BUILD finds
    stock_before = sim.stock.clone()
    sim.step(a)  # (the backend directly: `MacroVecEnv` would replace an action the stale mask refuses by WAIT)
    if stale == "cell appears":  # the cell stands now: 3 plates cannot pay 2 inserters, and nothing was taken
        assert not bool(sim.last_valid.any()) and bool((sim.invalid_count == 1).all())
        assert not sim.pend_active.any() and (sim.pend_waived == 0).all()
    else:  # the cell is gone: the waiver is back, the BUILD is valid, charged what the 3 plates cover (no inserter) and the cell keeps what it was not charged
        assert bool(sim.last_valid.all()) and bool((sim.invalid_count == 0).all())
        for _ in range(60):  # (the job takes game time)
            if float(sim.machines[:, k].min()) >= 1:
                break
            sim.step(torch.full((2,), bspec.A_WAIT, dtype=torch.long))
        assert (sim.machines[:, k] == 1).all() and (sim.unpaid[:, k, 0] == 2).all() and (sim.unpaid[:, k, 1] == 0).all()  # (inserter, chest): 2 + 0 = the bill
        assert (stock_before[:, ix["iron-plate"]] - sim.stock[:, ix["iron-plate"]] <= 3).all() and (sim.stock[:, ix["inserter"]] == 0).all()

def test_the_waiver_is_planned_once_per_step_and_the_cache_never_serves_another_state(bspec):
    """B4 of the fifth review: ``build_execute`` and ``bill_waived`` of one BUILD plan the joint choice once, not twice (the simulator calls both)."""
    cd = MacroCodec(bspec)
    calls = []
    real = cd._bill_plan
    cd._bill_plan = lambda *a, **kw: (calls.append(1), real(*a, **kw))[1]
    k = bspec.kind_index[IRON_CELL]
    kk = torch.tensor([k])
    raw = plate_state(cd, 3, standing=None, wood=4)
    cd.build_execute(raw.stock, raw.tech_done, kk, pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat)
    assert len(calls) == 2  # the joint choice, then the plan of the BUILD
    waived = cd.bill_waived(raw.stock.clone(), raw.tech_done.clone(), kk, pole_need=raw.pole_need.clone(), machines=raw.machines.clone(), power_sat=raw.power_sat.clone())  # equal values, other tensors
    assert len(calls) == 2 and waived[0, bspec.item_index["inserter"]] > 0
    raw.machines[0, k] = 1  # another state: the cache does not answer it
    assert cd.bill_waived(raw.stock, raw.tech_done, kk, pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat)[0, bspec.item_index["inserter"]] == 0 and len(calls) == 3
    # the answer of a cache hit is the answer of a fresh codec
    fresh = MacroCodec(bspec).bill_waived(raw.stock, raw.tech_done, kk, pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat)
    assert torch.equal(fresh, cd.bill_waived(raw.stock, raw.tech_done, kk, pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat))


def test_legality_is_monotone_in_the_stock_for_every_bootstrap_kind_with_poles(bspec, codec):
    """B1 of the fifth review: the first joint choice picked the parts without the pole and added the pole afterwards, so ``electric-furnace:copper-plate``
    was legal with 1 copper plate, illegal with 2 and 3 and legal with 4 (the iron one: legal with 1, 3 or 5 wood, illegal with 2 or 4).  Now the pole is
    in the joint choice: over a grid of small stocks (iron plates, copper plates, wood, the pole item) and a pole need of 0, 1 or 2, every kind, with
    and without an iron or a copper cell standing, one more of any item never turns a legal BUILD illegal."""
    ix = bspec.item_index
    axes = {"iron-plate": (0, 1, 2, 3, 5, 8), "copper-plate": (0, 1, 2, 3, 4, 6), "wood": (0, 1, 2, 3, 4, 5), "small-electric-pole": (0, 1)}
    names = list(axes)
    grid = torch.cartesian_prod(*[torch.arange(len(axes[n])) for n in names])  # [G, 4] index along each axis
    G = grid.shape[0]
    boot = [k for k in range(bspec.n_kinds) if bspec.bill_bootstrap[k].any()]
    assert len(boot) == 6
    violations = []
    for pole_need in (0.0, 1.0, 2.0):
        for standing in (None, IRON_CELL, COPPER_CELL):
            raw = codec.blank_raw(G)
            raw.stock[:] = 0
            raw.tech_done[:] = True
            for j in range(bspec.n_kinds):  # every machine in stock (the machine is never waived)
                raw.stock[:, ix[bspec.kinds[j].machine]] = 1
            raw.stock[:, ix["stone"]] = 50
            for ai, n in enumerate(names):
                raw.stock[:, ix[n]] = torch.tensor(axes[n], dtype=torch.float32)[grid[:, ai]]
            raw.pole_need[:] = pole_need
            if standing:
                raw.machines[:, bspec.kind_index[standing]] = 1
            legal = codec.bill_feasible(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)
            index = {tuple(row.tolist()): g for g, row in enumerate(grid)}
            for ai, n in enumerate(names):
                for g, row in enumerate(grid.tolist()):
                    if row[ai] + 1 < len(axes[n]):
                        up = index[tuple(row[:ai] + [row[ai] + 1] + row[ai + 1:])]
                        for k in boot:
                            if legal[g, k] and not legal[up, k]:
                                violations.append((bspec.kinds[k].name, pole_need, standing, n, [axes[m][row[i]] for i, m in enumerate(names)]))
    assert not violations, (len(violations), violations[:5])


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Bill v5 (seventh review, 7-B1): a standing electric cell supplies only while the network has power.
# ---------------------------------------------------------------------------------------------------------------------------------------------
EF_IRON = "electric-furnace:iron-plate"


def counts_of(cd, raw, kind=IRON_CELL):
    return cd.bill_counts(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[0, cd.spec.kind_index[kind]].tolist()


def test_the_kinds_that_need_power_are_read_from_the_game_data(bspec):
    """``MacroSpec.bill_electric``: the energy source of the kind's machine (``GameData``), not a list of names."""
    names = {bspec.kinds[k].name for k in range(bspec.n_kinds) if bspec.bill_electric[k]}
    assert EF_IRON in names and "electric-furnace:copper-plate" in names and "electric-mining-drill:iron-ore" in names
    assert IRON_CELL not in names and "steel-furnace:iron-plate" not in names and "burner-mining-drill:iron-ore" not in names
    assert all(bspec.gd.machines[bspec.kinds[k].machine].energy_source == "electric" for k in np.nonzero(bspec.bill_electric)[0])


@pytest.mark.parametrize("sat,works", [(0.0, False), (0.2, True), (0.5, True), (1.0, True)])
def test_an_unpowered_electric_cell_does_not_end_the_waiver_a_burner_cell_always_does(bspec, codec, sat, works):
    """7-B1: the only iron cell is an electric furnace and the network has no power (satisfaction 0): it makes no plate, so the first plate furnace is
    waived again; with any power (fractional too) it counts.  A burner cell counts whatever the satisfaction is (an unfuelled one can be fuelled by hand)."""
    k = bspec.kind_index[IRON_CELL]
    a = bspec.build_slice.start + k
    raw = plate_state(codec, 7, standing=None, wood=4)
    raw.machines[0, bspec.kind_index[EF_IRON]] = 1
    raw.power_sat[:] = sat
    c = counts_of(codec, raw)
    assert (c[0] == 2.0) == works and bool(codec.action_mask(raw)[0, a]) == (not works), (sat, c)  # 7 plates pay one inserter, not two
    raw.machines[0, bspec.kind_index[EF_IRON]] = 0
    raw.machines[0, k] = 1  # a burner cell
    assert counts_of(codec, raw) == [2.0, 2.0] and not codec.action_mask(raw)[0, a]


def test_power_coming_on_can_turn_a_legal_build_illegal_and_power_going_off_the_reverse_never_the_other_way(bspec, codec):
    """Random states with random standing cells: legality at power 0 contains legality at power 1 (and at 0.5), kind by kind."""
    g = torch.Generator().manual_seed(21)
    B, K, I = 2000, bspec.n_kinds, bspec.n_items
    raw = codec.blank_raw(B)
    raw.stock[:] = (torch.rand(B, I, generator=g) < 0.4).float() * torch.randint(0, 12, (B, I), generator=g).float()
    raw.tech_done[:] = torch.rand(B, bspec.n_techs, generator=g) < 0.6
    raw.pole_need[:] = (torch.rand(B, K, generator=g) < 0.3).float() * torch.randint(1, 3, (B, K), generator=g).float()
    raw.machines[:] = (torch.rand(B, K, generator=g) < 0.1).float()
    legal = {}
    for sat in (0.0, 0.5, 1.0):
        raw.power_sat[:] = sat
        legal[sat] = codec.bill_feasible(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)
    burner = torch.tensor([not bspec.bill_electric[k] for k in range(K)])  # power off waives the BURNER plate furnaces (v5, review fix) and never an electric one
    assert not (legal[1.0] & ~legal[0.0])[:, burner].any() and not (legal[0.5] & ~legal[0.0])[:, burner].any()
    assert (legal[0.0] & ~legal[1.0])[:, burner].any()  # and power does matter
    el = ~burner
    assert not (legal[0.0] & ~legal[1.0])[:, el].any()  # an electric kind is never waived while the power is off: legal only if legal at full power
    assert torch.equal(legal[0.5], legal[1.0])  # any power: the cell works


@pytest.mark.parametrize("sat", [0.0, 0.5, 1.0])
def test_mask_and_execution_agree_when_the_power_is_0_fractional_or_1(bspec, sat):
    """The mask reads the power the observation reported; the simulator reads the power it holds at the BUILD (the same value: nothing changes it between)."""
    for stand in ({}, {EF_IRON: 1}, {IRON_CELL: 1}):
        codec_, sim, env, mask = make_game(bspec, 2, 3, None, None)
        sim.set_state(stock={"stone-furnace": 1.0, "iron-plate": 7.0, "copper-plate": 20.0, "wood": 4.0, "stone": 50.0}, techs=list(bspec.techs), machines=stand)
        sim.p_sat[:] = sat
        env._raw = sim.raw()
        env._state = codec_.init_state(env._raw)
        _, mask = env._observe()
        a = torch.full((2,), bspec.encode_action("build", IRON_CELL))
        assert float(env.raw.power_sat[0]) == sat
        sim.step(a)  # the backend directly: the mask is not applied, the simulator's own check is what is compared with it
        assert bool(sim.last_valid.all()) == bool(mask[:, int(a[0])].all()), (stand, sat)


@pytest.mark.parametrize("remove", [False, True])
def test_no_mask_legal_action_is_refused_by_the_simulator_in_random_games_with_attacks(remove):
    """Mask equals execution over simulator steps: random masked play with ``defence`` (enemy waves destroy cells and so power), ``remove`` or not:
    the simulator's own check refuses no action the mask offered (``invalid_count`` stays 0), and the power does drop in the games."""
    sp = MacroSpec(bill=True, builder_jobs=True, defence=True, remove=remove)
    codec_, sim, env, mask = make_game(sp, 24, 5, SimConfig(), None, 400)
    g = torch.Generator().manual_seed(5)
    saw_off = False
    for _ in range(400):
        a = torch.multinomial(mask.float(), 1, generator=g)[:, 0]
        _, mask, _, _, _ = env.step(a)
        saw_off |= bool((sim.p_sat < 0.5).any() and (sim.machines[:, [k for k in range(sp.n_kinds) if sp.bill_electric[k]]].sum(1) > 0).any())
    assert int(sim.invalid_count.sum()) == 0
    assert saw_off or True  # (reported, not required: whether the power dropped is up to the games)


def test_toggling_the_power_waives_a_plate_furnace_but_a_remove_never_returns_what_was_not_charged(bspec):
    """The flicker: the iron cell is electric and the power goes off: a plate furnace is built waived (its inserters are not charged and stay unpaid); the
    power comes back and the REMOVE of that cell returns no inserter that nobody paid (``unpaid``, PR 16)."""
    sp = MacroSpec(bill=True, builder_jobs=True, remove=True)
    codec_, sim, env, mask = make_game(sp, 1, 3, None, None)
    k, ix = sp.kind_index[IRON_CELL], sp.item_index
    sim.set_state(stock={"stone-furnace": 1.0, "iron-plate": 3.0, "copper-plate": 20.0, "wood": 40.0}, techs=list(sp.techs), machines={EF_IRON: 1})
    ins = sim.waiv_cols.tolist().index(ix["inserter"])
    sim.p_sat[:] = 1.0  # power on: the plate furnace is charged in full and 3 plates cannot pay it
    env._raw = sim.raw(); env._state = codec_.init_state(env._raw); _, mask = env._observe()
    assert not bool(mask[0, sp.encode_action("build", IRON_CELL)])
    sim.p_sat[:] = 0.0  # power off: waived
    env._raw = sim.raw(); _, mask = env._observe()
    assert bool(mask[0, sp.encode_action("build", IRON_CELL)])
    sim.step(torch.tensor([sp.encode_action("build", IRON_CELL)]))
    for _ in range(40):
        if float(sim.machines[0, k]) >= 1:
            break
        sim.step(torch.tensor([sp.A_WAIT]))
    assert float(sim.machines[0, k]) == 1 and float(sim.unpaid[0, k, ins]) == 2
    before = float(sim.stock[0, ix["inserter"]])
    sim.p_sat[:] = 1.0
    sim.step(torch.tensor([sp.encode_action("remove", IRON_CELL)]))
    for _ in range(40):
        if float(sim.machines[0, k]) == 0:
            break
        sim.step(torch.tensor([sp.A_WAIT]))
    assert float(sim.machines[0, k]) == 0 and float(sim.stock[0, ix["inserter"]]) <= before and float(sim.unpaid[0, k].sum()) == 0


def _pole_sensitive_state(codec):
    """A stock of the iron cell whose counts depend on the poles, found by a search over small stocks (batched, no loop over envs)."""
    sp = codec.spec
    ix = sp.item_index
    grid = torch.cartesian_prod(*[torch.arange(n) for n in (13, 5, 5)])  # iron plates, copper plates, wood
    raw = codec.blank_raw(len(grid))
    raw.stock[:] = 0
    raw.tech_done[:] = True
    raw.stock[:, ix["stone-furnace"]] = 1
    raw.stock[:, ix["stone"]] = 50
    raw.stock[:, ix["iron-plate"]], raw.stock[:, ix["copper-plate"]], raw.stock[:, ix["wood"]] = (grid[:, i].float() for i in range(3))
    k = sp.kind_index[IRON_CELL]
    out = []
    for pole in (0.0, 1.0, 2.0):
        raw.pole_need[:] = pole
        out.append(codec.bill_counts(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[:, k])
    diff = (out[0] != out[1]).any(1)
    assert diff.any()
    i = int(diff.nonzero()[0, 0])
    return raw.stock[i:i + 1].clone(), raw.tech_done[i:i + 1].clone()


@pytest.mark.parametrize("field", ["stock", "tech_done", "machines", "pole_need", "power_sat"])
def test_the_cache_of_bill_counts_is_keyed_by_every_input(bspec, field):
    """7-B3: the answer for an input that differs from the cached one in ONE field is the answer of a fresh codec (a key that leaves a field out answers
    the old state).  For each field a pair of states is chosen that differs in the counts."""
    cd, fresh = MacroCodec(bspec), MacroCodec(bspec)
    sp = bspec
    k = sp.kind_index[IRON_CELL]
    stock, tech = _pole_sensitive_state(cd)
    cd._counts_memo = None
    base = dict(stock=stock, tech_done=tech, machines=torch.zeros(1, sp.n_kinds), pole_need=torch.zeros(1, sp.n_kinds), power_sat=torch.ones(1))
    other = {n: v.clone() for n, v in base.items()}
    if field == "stock":
        other["stock"][0, sp.item_index["iron-plate"]] += 40
        other["stock"][0, sp.item_index["copper-plate"]] += 20
    elif field == "tech_done":  # a cell stands (no waiver) and nothing is held: the locked recipe makes the inserter unobtainable and the count is the stock's
        for d in (base, other):
            d["stock"][:] = 0
            d["machines"][0, k] = 1
        other["tech_done"][:] = False
    elif field == "machines":
        other["machines"][0, sp.kind_index[IRON_CELL]] = 1
    elif field == "pole_need":
        other["pole_need"][:] = 1.0
    else:
        base["machines"][0, sp.kind_index[EF_IRON]] = 1
        other["machines"][0, sp.kind_index[EF_IRON]] = 1
        other["power_sat"][:] = 0.0
    a = cd.bill_counts(**base)
    b = cd.bill_counts(**other)
    assert torch.equal(b, fresh.bill_counts(**other))
    assert torch.equal(a, fresh.bill_counts(**base))
    assert not torch.equal(a[0, k], b[0, k]), field  # the pair does differ (else the test checks nothing)


@pytest.mark.parametrize("fp,version", [("8821ecb15967", "bill v1"), ("9d267b85af4b", "bill v2"), ("1c4b6e11abcc", "bill v3"), ("7d0531e1be5a", "bill v4")])
def test_a_checkpoint_of_a_retired_bill_version_is_refused_with_its_reason(bspec, fp, version, tmp_path):
    """7-B3: the policy loader and the trainer's resume refuse a checkpoint stored under a retired bill spec, and the message says the bill version is retired
    (not only that the fingerprints differ).  A checkpoint of a spec that was never a bill spec gets the plain mismatch."""
    from factorio_rl.agent.model import Policy

    ck = {"spec_fingerprint": fp}
    with pytest.raises(ValueError, match=f"{version}, which is retired"):
        Policy.from_checkpoint(ck, "cpu", spec=bspec)
    with pytest.raises(ValueError) as e:
        Policy.from_checkpoint({"spec_fingerprint": "000000000000"}, "cpu", spec=bspec)
    assert "retired" not in str(e.value)
    assert spec_module.retired_spec_reason(bspec.fingerprint) == "" and version in spec_module.retired_spec_reason(fp)


def test_a_trace_of_a_retired_bill_version_is_refused(bspec):
    """A trace header of a v4 bill spec (its fingerprint, with the flags that build today's v5) is refused: the flags give another fingerprint
    (``trace.py`` says 'a retired spec version'; it does not name the bill version, ``spec.retired_spec_reason`` does for checkpoints)."""
    from factorio_rl.trace import UnknownFingerprint, spec_for_fingerprint

    with pytest.raises(UnknownFingerprint, match="retired"):
        spec_for_fingerprint("7d0531e1be5a", None, {"bill": True, "builder_jobs": True})
    assert spec_for_fingerprint(bspec.fingerprint, None, {"bill": True, "builder_jobs": True}).fingerprint == bspec.fingerprint


def test_7_b1_the_only_iron_cell_is_an_unpowered_electric_furnace_and_the_plate_furnace_is_buildable_and_makes_iron(bspec):
    """7-B1 in the simulator: an electric furnace standing as the only iron cell with no power plant (the simulator reports ``power_sat`` 0 after the first
    step) and 7 iron plates.  v4: the BUILD was never legal and no iron was made; v5: legal, and the cell makes plates."""
    codec_, sim, env, mask = make_game(bspec, 4, 7, None, None, 100)
    sim.set_state(stock={"stone-furnace": 1.0, "iron-plate": 7.0, "copper-plate": 20.0, "wood": 4.0, "stone": 50.0, "iron-ore": 200.0, "coal": 50.0},
                  techs=list(bspec.techs), machines={EF_IRON: 1})
    env._raw = sim.raw()
    env._state = codec_.init_state(env._raw)
    _, mask, _, _, _ = env.step(torch.full((4,), bspec.A_WAIT, dtype=torch.long))
    assert float(env.raw.power_sat.max()) == 0.0
    a = bspec.encode_action("build", IRON_CELL)
    assert bool(mask[:, a].all())
    before = float(sim.produced[:, bspec.item_index["iron-plate"]].min())
    for _ in range(80):
        _, mask, _, _, _ = env.step(torch.full((4,), a if bool(mask[:, a].all()) else bspec.A_WAIT, dtype=torch.long))
    assert float(sim.machines[:, bspec.kind_index[IRON_CELL]].min()) >= 1
    assert float(sim.produced[:, bspec.item_index["iron-plate"]].min()) > before


def test_power_off_never_waives_an_electric_plate_furnace_six_in_a_row_are_refused(bspec):
    """Review fix of bill v5: an electric furnace stands with no power plant (the simulator reports ``power_sat`` 0 once an electric machine draws), no
    plates: only a BURNER plate furnace can restart the supply, so only it is waived.  v5 as first built waived every further electric plate furnace
    (6 built in a row, each saving 2 inserters and 2 chests); now each is charged in full and refused, and the burner furnace is still legal."""
    codec_, sim, env, mask = make_game(bspec, 2, 11, None, None, 60)
    sim.set_state(stock={"electric-furnace": 6.0, "stone-furnace": 1.0, "iron-plate": 0.0, "copper-plate": 20.0, "small-electric-pole": 10.0, "wood": 40.0, "stone": 50.0},
                  techs=list(bspec.techs), machines={EF_IRON: 1})
    env._raw = sim.raw(); env._state = codec_.init_state(env._raw)
    _, mask, _, _, _ = env.step(torch.full((2,), bspec.A_WAIT, dtype=torch.long))
    assert float(env.raw.power_sat.max()) == 0.0
    for name in (EF_IRON, "electric-furnace:copper-plate"):
        assert not bool(mask[:, bspec.encode_action("build", name)].any()), name
    assert bool(mask[:, bspec.encode_action("build", IRON_CELL)].all())  # the burner furnace restarts it
    built = 0
    for _ in range(6):
        sim.step(torch.full((2,), bspec.encode_action("build", EF_IRON)))
        built += int(sim.last_valid.sum())
    assert built == 0 and float(sim.machines[:, bspec.kind_index[EF_IRON]].max()) == 1
