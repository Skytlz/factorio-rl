"""The bill (``MacroSpec(bill=True)``) has no dead end: bill v2 (second review, bug 1) and v3 (third review, issue 6).

Under v1 the bill of the first furnace cell asked for inserters (and chests) that the player cannot have yet: an inserter needs the technology
``electronics``, whose trigger is 10 copper plates produced, which only a furnace makes.  BUILD stayed masked for ever (0 furnaces, 0 technologies).
Under v2 (``MacroCodec.bill_need``) a part of the bill that cannot be obtained yet, the inserter and the chest while no unlocked hand recipe makes
them, counts only as far as the stock holds it; the furnace cell of the first minutes is hand-fed, as a player builds it.  v2 had a second dead end
(issue 6): once ``electronics`` is done the iron-plate furnace cell asks for 2 inserters (8 iron plates), the start holds exactly 8, and iron plates
come only from that cell, so a game that spent one plate before it was stuck (44 % of random games).  Under v3 (``MacroCodec.bill_counts``) a cell
that makes a raw material of its own ports (the plate furnaces) is built with what the stock and the hand planner can cover, and any container item
fills the chest role.  Pure tests (CPU).
"""
import pytest
import torch

from factorio_rl import spec as spec_module
from factorio_rl.baselines import ScriptedStrategist
from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv
from factorio_rl.sim import FactorySim, SimConfig
from factorio_rl.sim.durations import DurationTable
from factorio_rl.spec import MINE_TARGETS, START_ITEMS, MacroCodec, MacroSpec

FURNACE = "stone-furnace:iron-plate"
RETIRED_FINGERPRINTS = {"8821ecb15967", "9d267b85af4b"}  # bill + builder_jobs under bill v1 and v2, retired: nothing was trained on them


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


def test_bill_v1_and_v2_are_retired_and_v3_has_its_own_fingerprint(bspec):
    assert bspec.fingerprint not in RETIRED_FINGERPRINTS and spec_module.JOB_SETTINGS["bill"] == 3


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
    need = codec.bill_need(raw.stock, raw.tech_done, raw.pole_need)
    assert need[0, k, ch] == 2 and need[0, bspec.lab_kinds[0], ins] == 1  # a lab's inserter counts in full again
    assert need[0, k, ins] == 0  # (v3: the furnace cell is a bootstrap cell, charged what the stock and the hand cover: 8 iron plates and no copper cover none)
    lab = bspec.lab_kinds[0]  # a kind that makes none of its ports' raw materials is charged the parts in full (v3 waives only the bootstrap cells)
    raw.stock[0, bspec.item_index[bspec.kinds[lab].machine]] = 1
    raw.stock[0, bspec.item_index["wood"]] = 40
    assert codec.bill_counts(raw.stock, raw.tech_done)[0, lab].tolist() == [1.0, 1.0] and not codec.bill_feasible(raw.stock, raw.tech_done, raw.pole_need)[0, lab]  # no copper plates for the circuit: the hand cannot make the inserter
    raw.stock[0, bspec.item_index["copper-plate"]] = 10
    raw.stock[0, bspec.item_index["iron-plate"]] = 40
    assert codec.action_mask(raw)[0, bspec.build_slice.start + k] and codec.bill_feasible(raw.stock, raw.tech_done, raw.pole_need)[0, lab]  # hand-craftable from plates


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
        assert codec.bill_counts(raw.stock, raw.tech_done)[0, k].tolist() == [charged, 2], iron
        ok, consume, gain, _ = codec.build_execute(raw.stock, raw.tech_done, torch.tensor([k]), raw.pole_need)
        assert ok[0] and (consume[0] <= raw.stock[0] + 1e-6).all() and consume[0, bspec.item_index["iron-plate"]] <= iron, iron
        assert codec.bill_waived(raw.stock, raw.tech_done, torch.tensor([k]))[0, ins] == 2 - charged
    raw = plate_state(codec, 7, standing=None)  # (the rule reads the stock and the technologies only: it needs no standing cell)
    assert codec.action_mask(raw)[0, a]


def test_the_waiver_is_not_general_a_cell_that_makes_none_of_its_ports_raw_materials_pays_in_full(bspec, codec):
    """What keeps ``bill`` meaningful: only the cells that make a raw material of their own ports (``MacroSpec.bill_bootstrap``: data, the plate
    furnaces) are built with what the stock covers; a lab, an assembler, a drill pays its parts in full once they can be made."""
    boot = [bspec.kinds[k].name for k in range(bspec.n_kinds) if bspec.bill_bootstrap[k].any()]
    assert boot and all(n.endswith(":iron-plate") or n.endswith(":copper-plate") for n in boot), boot
    raw = plate_state(codec, 3)
    counts = codec.bill_counts(raw.stock, raw.tech_done)[0]
    full = codec.kind_bill[:, codec.bill_wcols]
    for k in range(bspec.n_kinds):
        if bspec.bill_bootstrap[k].any():
            continue
        assert counts[k].tolist() == full[k].tolist(), bspec.kinds[k].name
    lab = bspec.lab_kinds[0]
    raw.stock[0, bspec.item_index[bspec.kinds[lab].machine]] = 1
    assert not codec.bill_feasible(raw.stock, raw.tech_done, raw.pole_need)[0, lab]  # 3 iron plates: no inserter for the lab
    # and a bootstrap cell with plates enough is charged in full: the waiver is a floor on what the stock covers, not a discount
    k = bspec.kind_index[IRON_CELL]
    assert codec.bill_counts(*(lambda r: (r.stock, r.tech_done))(plate_state(codec, 40)))[0, k].tolist() == [2.0, 2.0]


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
    feas = codec.bill_feasible(raw.stock, raw.tech_done, raw.pole_need)
    counts = codec.bill_counts(raw.stock, raw.tech_done)
    full = codec.kind_bill[:, codec.bill_wcols]
    assert (counts <= full.unsqueeze(0) + 1e-6).all() and (counts >= 0).all()
    for k in range(K):
        kk = torch.full((B,), k)
        ok, consume, gain, secs = codec.build_execute(raw.stock, raw.tech_done, kk, raw.pole_need)
        assert (ok == feas[:, k]).all(), bspec.kinds[k].name
        assert (consume[ok] <= raw.stock[ok] + 1e-5).all()
        waived = codec.bill_waived(raw.stock, raw.tech_done, kk)
        assert (waived[:, bspec.bill_wcols] == full[k].unsqueeze(0) - counts[:, k]).all()
        other = torch.ones(bspec.n_items, dtype=torch.bool)
        other[bspec.bill_wcols] = False
        assert (waived[:, other] == 0).all()


def test_any_container_item_fills_the_chest_role_cheapest_first(bspec, codec):
    """Issue 6's own finding (1 of 16 scripted games stalled when the wood ran out): an iron chest in the stock is a chest for the bill, taken after
    the wooden ones, and the mask asks for wood only for the chests that are still to be made."""
    s = bspec.item_index
    wood, wch, ich = s["wood"], s["wooden-chest"], s["iron-chest"]
    assert [bspec.items[i] for i in bspec.bill_containers] == ["wooden-chest", "iron-chest"]  # cheapest first, read from the recipes
    k = bspec.kind_index[IRON_CELL]
    kk = torch.tensor([k])
    a = bspec.build_slice.start + k
    raw = plate_state(codec, 40, wood=0, iron_chest=2)  # no wood at all: two iron chests are the two chests of the cell
    assert codec.action_mask(raw)[0, a] and codec.bill_waived(raw.stock, raw.tech_done, kk)[0, wch] == 0
    ok, consume, _, _ = codec.build_execute(raw.stock, raw.tech_done, kk, raw.pole_need)
    assert ok[0] and consume[0, ich] == 2 and consume[0, wch] == 0 and consume[0, wood] == 0
    raw = plate_state(codec, 40, wood=0, iron_chest=1)  # one iron chest, and no wood for the second
    assert not codec.action_mask(raw)[0, a]  # the chest is not waived (wood is mined): the policy mines wood or crafts an iron chest
    raw = plate_state(codec, 40, wood=2, iron_chest=1)  # the missing one is a wooden chest made from the wood
    ok, consume, _, _ = codec.build_execute(raw.stock, raw.tech_done, kk, raw.pole_need)
    assert ok[0] and consume[0, ich] == 1 and consume[0, wood] == 2
    raw = plate_state(codec, 40, wood=0, wooden_chest=1, iron_chest=5)  # the wooden one first, then the iron
    ok, consume, _, _ = codec.build_execute(raw.stock, raw.tech_done, kk, raw.pole_need)
    assert ok[0] and consume[0, wch] == 1 and consume[0, ich] == 1
    raw = plate_state(codec, 40, wood=0)  # the hand can make an iron chest: CRAFT is legal where BUILD is not, so the game goes on
    assert not codec.action_mask(raw)[0, a] and codec.action_mask(raw)[0, bspec.craft_slice.start + bspec.hand_index["iron-chest"]]


def test_connect_execute_does_not_charge_a_negative_report():
    """Issue 15: ``connect_feasible`` clamps ``connect_need`` at 0 and ``connect_execute`` passed a negative one through as a negative charge."""
    sp = MacroSpec(logistics="belts", builder_jobs=True)
    cd = MacroCodec(sp)
    stock = torch.zeros(1, sp.n_items)
    ok, consume, gain, secs = cd.connect_execute(stock, torch.zeros(1, sp.n_techs, dtype=torch.bool), torch.tensor([0]), torch.full((1, len(sp.connect_items)), -5.0))
    assert ok[0] and (consume >= 0).all() and consume.sum() == 0 and (gain >= 0).all() and secs[0] == 0


def dead_items(spec, codec, raw, items=("iron-plate", "copper-plate")):
    """[B, len(items)] bool, the "is this state dead" search of the tests: for each plate, no cell of a kind that makes it stands AND none can be
    built even if every raw item the hand can mine at this moment (``mine_ok``) were unlimited and every container the hand can craft now were in
    stock.  Then no sequence of MINE, CRAFT, BUILD and RESEARCH can ever make that plate again: iron plates come from furnace cells only, so
    with no iron cell standing and none buildable the bill of the game has no way out.  One bill evaluation per state: cheap."""
    st = raw.stock.clone()
    mined = spec.mine_item_idx
    st[:, mined] = torch.where(raw.mine_ok, torch.full_like(st[:, mined], 1e6), st[:, mined])
    crafts = codec.craft_feasible(raw.stock, raw.tech_done)
    for c in spec.bill_containers:
        if spec.item_hand[c] >= 0:
            st[:, int(c)] += 2 * crafts[:, spec.item_hand[c]].float()
    can = codec.bill_feasible(st, raw.tech_done, raw.pole_need) & codec.kinds_unlocked(raw.tech_done) & raw.site_ok
    out = []
    for n in items:
        ks = [k for k in range(spec.n_kinds) if spec.kind_out[k, spec.item_index[n]] > 0 and spec.kind_role[k] == "crafter"]
        out.append(~((raw.machines[:, ks].sum(1) > 0) | can[:, ks].any(1)))
    return torch.stack(out, 1)


def _random_games(spec, B, steps, seed, sim_cfg=None, every=25):
    """Random masked play (the masks are the codec's): -> (the iron and copper plates made, per env; the share of envs that were dead at some
    checkpoint, ``dead_items``; the final raw)."""
    codec = MacroCodec(spec)
    sim = FactorySim(spec, B, "cpu", sim_cfg or SimConfig.deterministic(), seed=seed, duration_table=DurationTable.load())
    env = MacroVecEnv(sim, codec, EnvConfig(max_steps=steps + 10))
    _, mask = env.reset()
    g = torch.Generator().manual_seed(seed)
    ever = torch.zeros(B, 2, dtype=torch.bool)
    for i in range(steps):
        a = torch.multinomial(mask.float(), 1, generator=g)[:, 0]
        _, mask, _, _, _ = env.step(a)
        if (i + 1) % every == 0:
            ever |= dead_items(spec, codec, env.raw)
    return env.raw.produced[:, [spec.item_index["iron-plate"], spec.item_index["copper-plate"]]], ever, env.raw


def test_the_dead_state_search_finds_a_state_with_no_way_to_make_a_plate(bspec, codec):
    raw = plate_state(codec, 40, standing=None)
    raw.mine_ok[:] = True
    assert not dead_items(bspec, codec, raw).any()  # iron plates, a furnace buildable from mined stone and wood: alive
    raw.mine_ok[:] = False
    raw.stock[:] = 0
    assert dead_items(bspec, codec, raw).all()  # nothing to mine, nothing in stock, no cell: dead
    raw.machines[0, bspec.kind_index[IRON_CELL]] = 1
    assert dead_items(bspec, codec, raw)[0].tolist() == [False, True]  # an iron cell stands, no copper one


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
        ok, consume, _, _ = codec.build_execute(raw.stock, raw.tech_done, kk, raw.pole_need)
        waived = codec.bill_waived(raw.stock, raw.tech_done, kk)
        raw.stock[:, ix[bspec.kinds[k].machine]] -= 1
        if not ok.any() or full[k, ins] + full[k, wch] == 0:
            continue
        assert (consume[ok, ins] + waived[ok, ins] == full[k, ins]).all(), bspec.kinds[k].name
        assert (consume[ok, wch] + consume[ok, ich] + waived[ok, wch] == full[k, wch]).all(), bspec.kinds[k].name
        n_waived += int((waived[ok] > 0).any(1).sum())
    assert n_waived > 50  # the waiver is active in many of the samples