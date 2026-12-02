"""The macro-MDP contract: vocabularies, masks, hand-crafting planner, rewards, encoding."""
import hashlib
import json
import math
import sys

import pytest
import torch

from factorio_rl.spec import CRAFT_QUEUE_MAX, IDLE_CAUSES, LOGISTICS_FIELDS, LOGISTICS_ITEMS, LOGISTICS_LAYOUT, LOGISTICS_SELECTABLE, LOGISTICS_STAGES, MacroCodec, MacroSpec, START_ITEMS


@pytest.fixture(scope="module")
def spec():
    return MacroSpec()


@pytest.fixture(scope="module")
def codec(spec):
    return MacroCodec(spec)


def valid(spec, codec, raw):
    m = codec.action_mask(raw)[0]
    return {spec.describe_action(a) for a in torch.nonzero(m).flatten().tolist()}


def test_vocabulary_covers_the_rocket_chain(spec):
    for item in ("processing-unit", "low-density-structure", "rocket-fuel", "rocket-silo", "utility-science-pack",
                 "production-science-pack", "lubricant", "sulfuric-acid", "electric-mining-drill", "water"):
        assert item in spec.item_index, item
    assert "rocket-silo" in spec.techs and "electric-mining-drill" in spec.techs
    names = {k.name for k in spec.kinds}
    for k in ("rocket-silo:rocket-part", "oil-refinery:advanced-oil-processing", "chemical-plant:heavy-oil-cracking",
              "pumpjack:crude-oil", "lab", "boiler", "steam-engine", "offshore-pump", "assembling-machine-2:processing-unit"):
        assert k in names, k
    # every action index round-trips through its description
    for a in range(spec.n_actions):
        verb, arg = spec.decode_action(a)
        assert spec.encode_action(verb, arg) == a
    assert spec.rocket_parts_required == 100


def test_every_kind_and_hand_recipe_is_reachable(spec):
    # with all techs done, every kind and hand recipe is unlocked
    codec = MacroCodec(spec)
    done = torch.ones(1, spec.n_techs, dtype=torch.bool)
    assert codec.kinds_unlocked(done).all()
    assert codec.hand_unlocked(done).all()
    # with nothing researched only the recipes enabled from the start are
    none = torch.zeros(1, spec.n_techs, dtype=torch.bool)
    unlocked = {spec.hand[i] for i in torch.nonzero(codec.hand_unlocked(none)[0]).flatten().tolist()}
    assert unlocked == {"burner-mining-drill", "iron-chest", "iron-gear-wheel", "stone-furnace", "transport-belt", "wooden-chest"}


def test_start_state_mask(spec, codec):
    raw = codec.blank_raw(1)
    v = valid(spec, codec, raw)
    assert {"wait", "wait_long", "mine(iron-ore)", "mine(wood)"} <= v
    assert "craft(iron-gear-wheel)" in v and "craft(iron-chest)" in v
    assert "craft(transport-belt)" in v  # needs a gear that is crafted as an intermediate
    assert "craft(wooden-chest)" not in v  # 1 wood < 2
    assert "craft(burner-mining-drill)" not in v  # would need 9 plates (the furnace is in stock)
    assert "build(stone-furnace:iron-plate)" in v
    assert "build(burner-mining-drill:iron-ore)" not in v  # drills drop into a chest; none yet
    assert not any(x.startswith("research(") for x in v) and "launch" not in v
    raw.stock[0, spec.item_index["wooden-chest"]] = 1
    assert "build(burner-mining-drill:iron-ore)" in valid(spec, codec, raw)
    raw.site_ok[0, spec.kind_index["burner-mining-drill:iron-ore"]] = False
    assert "build(burner-mining-drill:iron-ore)" not in valid(spec, codec, raw)


def test_hand_plan_uses_inventory_then_crafts_intermediates(spec, codec):
    ix = spec.item_index
    raw = codec.blank_raw(1)
    raw.tech_done[0, spec.techs.index("electronics")] = True
    stock = torch.zeros(1, spec.n_items)
    stock[0, ix["iron-plate"]] = 2
    stock[0, ix["copper-plate"]] = 2
    stock[0, ix["copper-cable"]] = 1
    h = torch.tensor([spec.hand_index["electronic-circuit"]])
    ok, consume, gain, seconds = codec.craft_execute(stock, raw.tech_done, h)
    # needs 3 cables: uses the 1 in stock, crafts 1x copper-cable (2 cables) from 1 copper plate
    assert ok.item()
    assert consume[0, ix["copper-cable"]] == 1 and consume[0, ix["copper-plate"]] == 1 and consume[0, ix["iron-plate"]] == 1
    assert gain[0, ix["electronic-circuit"]] == 1 and gain[0, ix["copper-cable"]] == 0
    gd = spec.gd
    assert seconds.item() == pytest.approx(gd.recipes["electronic-circuit"].time + gd.recipes["copper-cable"].time)
    # with no cables at all: 2 cable crafts -> 4 cables, one left over
    stock[0, ix["copper-cable"]] = 0
    ok, consume, gain, seconds = codec.craft_execute(stock, raw.tech_done, h)
    assert ok.item() and consume[0, ix["copper-plate"]] == 2 and gain[0, ix["copper-cable"]] == 1
    # not enough copper -> infeasible
    stock[0, ix["copper-plate"]] = 1
    ok, *_ = codec.craft_execute(stock, raw.tech_done, h)
    assert not ok.item()
    # locked recipe -> infeasible even with materials
    stock[0, ix["copper-plate"]] = 50
    ok, *_ = codec.craft_execute(stock, torch.zeros_like(raw.tech_done), h)
    assert not ok.item()


def test_deep_hand_chain_lab(spec, codec):
    """A lab from plates only: 10 circuits (15 cable crafts), 10 gears, 4 belts (2 crafts, 2 gears)."""
    ix, gd = spec.item_index, spec.gd
    tech = torch.zeros(1, spec.n_techs, dtype=torch.bool)
    tech[0, spec.techs.index("electronics")] = True
    stock = torch.zeros(1, spec.n_items)
    iron = 10 * 1 + 10 * 2 + 2 * (1 + 2)  # circuits + gears + belt crafts (plate + gear)
    copper = 15
    stock[0, ix["iron-plate"]], stock[0, ix["copper-plate"]] = iron, copper
    h = torch.tensor([spec.hand_index["lab"]])
    ok, consume, gain, seconds = codec.craft_execute(stock, tech, h)
    assert ok.item()
    assert consume[0, ix["iron-plate"]] == iron and consume[0, ix["copper-plate"]] == copper
    assert gain[0, ix["lab"]] == 1 and gain.sum() == 1
    r = gd.recipes
    expect = r["lab"].time + 10 * r["electronic-circuit"].time + 15 * r["copper-cable"].time + 12 * r["iron-gear-wheel"].time + 2 * r["transport-belt"].time
    assert seconds.item() == pytest.approx(expect)
    stock[0, ix["iron-plate"]] = iron - 1
    assert not codec.craft_execute(stock, tech, h)[0].item()
    assert codec.craft_feasible(stock, tech)[0, spec.hand_index["lab"]].item() is False


def test_mask_matches_execute_for_all_hand_recipes(spec, codec):
    g = torch.Generator().manual_seed(0)
    B = 64
    stock = torch.floor(torch.rand(B, spec.n_items, generator=g) ** 3 * 40)
    tech = torch.rand(B, spec.n_techs, generator=g) < 0.5
    feas = codec.craft_feasible(stock, tech)
    for hi in range(spec.n_hand):
        ok, consume, gain, seconds = codec.craft_execute(stock, tech, torch.full((B,), hi))
        assert torch.equal(ok, feas[:, hi]), spec.hand[hi]
        assert (consume[ok] <= stock[ok] + 1e-5).all()  # never takes more than is there
        assert (gain[ok] >= -1e-5).all() and (seconds[ok] > 0).all()


def test_research_and_launch_masks(spec, codec):
    raw = codec.blank_raw(1)
    raw.tech_done[0, [spec.techs.index(t) for t in ("electronics", "steam-power", "automation-science-pack")]] = True
    assert not any(x.startswith("research(") for x in valid(spec, codec, raw))  # no lab yet
    raw.machines[0, spec.kind_index["lab"]] = 1
    v = {x for x in valid(spec, codec, raw) if x.startswith("research(")}
    assert "research(automation)" in v and "research(logistic-science-pack)" in v and "research(electric-mining-drill)" in v
    assert "research(automation-2)" not in v and "research(rocket-silo)" not in v
    raw.research_cur[0] = spec.techs.index("automation")
    assert not any(x.startswith("research(") for x in valid(spec, codec, raw))  # one at a time
    assert "launch" not in valid(spec, codec, raw)
    raw.rocket_ready[0] = True
    assert "launch" in valid(spec, codec, raw)
    raw.queue_len[0] = CRAFT_QUEUE_MAX
    assert not any(x.startswith("craft(") for x in valid(spec, codec, raw))


def test_electric_build_needs_poles(spec, codec):
    raw = codec.blank_raw(1)
    k = spec.kind_index["lab"]
    raw.tech_done[:] = True
    raw.stock[0, spec.item_index["lab"]] = 1
    raw.pole_need[0, k] = 3
    assert "build(lab)" not in valid(spec, codec, raw)
    raw.stock[0, spec.item_index["small-electric-pole"]] = 2
    assert "build(lab)" not in valid(spec, codec, raw)
    raw.stock[0, spec.item_index["medium-electric-pole"]] = 3  # either pole type may cover the need
    assert "build(lab)" in valid(spec, codec, raw)


def test_reward_and_encoding(spec, codec):
    raw = codec.blank_raw(2)
    st = codec.init_state(raw)
    obs = codec.encode(raw, st)
    assert obs.shape == (2, codec.obs_dim) and torch.isfinite(obs).all()
    nxt = codec.blank_raw(2)
    nxt.t[:] = 10.0
    nxt.produced[0, spec.item_index["iron-gear-wheel"]] = 1  # env 0 makes its first gear
    nxt.stock[0, spec.item_index["iron-gear-wheel"]] = 1
    nxt.produced[:, spec.item_index["iron-ore"]] = 5
    r, st2, terms = codec.step_state(st, nxt)
    rw = codec.rw
    assert r[1].item() == pytest.approx(rw.first_item - rw.time_per_second * 10)  # first ore
    assert r[0].item() == pytest.approx(2 * rw.first_item - rw.time_per_second * 10)
    assert st2.rate_prod[0, spec.item_index["iron-ore"]] > 0
    # launching pays the big bonus exactly once
    fin = codec.blank_raw(2)
    fin.t[:] = 20.0
    fin.produced[:] = nxt.produced
    fin.stock[:] = nxt.stock
    fin.launched[0] = True
    r2, st3, _ = codec.step_state(st2, fin)
    assert r2[0].item() == pytest.approx(rw.launch - rw.time_per_second * 10)
    r3, _, _ = codec.step_state(st3, fin)
    assert r3[0].item() == pytest.approx(0.0)


def test_caps_grow_with_consumers(spec, codec):
    m = torch.zeros(1, spec.n_kinds)
    base = codec.caps(m)[0]
    gear = spec.item_index["iron-gear-wheel"]
    assert base[gear] == 200 and base[spec.item_index["steel-plate"]] == 2000  # 2x the silo recipe
    m[0, spec.kind_index["assembling-machine-2:automation-science-pack"]] = 200
    assert codec.caps(m)[0, gear] > base[gear]


def test_start_items_match_spec(spec):
    assert all(n in spec.item_index for n in START_ITEMS)
    assert spec.start_stock.sum() == sum(START_ITEMS.values())


# ----------------------------------------------------------------------------- research switching (MacroSpec(research_switch=True))
@pytest.fixture(scope="module")
def sspec(spec):
    return MacroSpec(spec.gd, research_switch=True)


@pytest.fixture(scope="module")
def scodec(sspec):
    return MacroCodec(sspec)


def researching(codec, cur=None, labs=1, done=("electronics", "steam-power", "automation-science-pack"), **progress):
    """A RawObs with laboratories, finished technologies, a current research and per-technology progress."""
    s = codec.spec
    raw = codec.blank_raw(1)
    raw.machines[0, s.kind_index["lab"]] = labs
    raw.tech_done[0, [s.techs.index(t) for t in done]] = True
    for name, frac in progress.items():
        raw.tech_progress[0, s.techs.index(name.replace("_", "-"))] = frac
    if cur is not None:
        raw.research_cur[0] = s.techs.index(cur)
        raw.research_frac[0] = raw.tech_progress[0, s.techs.index(cur)]
    return raw


def test_the_default_spec_knows_no_research_switching(spec, codec):
    """The flag is opt-in: without it the fingerprint, the observation and the masks are what they were."""
    assert spec.research_switch is False and spec.to_json()["research_switch"] is False
    assert "research-switch" not in spec.summary()
    # the hashed blob is the one from before the flag existed, so every checkpoint still loads
    blob = json.dumps({"items": spec.items, "kinds": [k.name for k in spec.kinds], "hand": spec.hand, "techs": spec.techs,
                       "n_actions": spec.n_actions, "version": spec.gd.version}, sort_keys=True)
    assert spec.fingerprint == hashlib.sha1(blob.encode()).hexdigest()[:12] == MacroSpec(spec.gd, research_switch=False).fingerprint
    assert codec.obs_dim == 3 * spec.n_items + 4 * spec.n_kinds + 3 * spec.n_techs + 22
    raw = researching(codec, cur="automation", automation=0.4)
    assert not codec.action_mask(raw)[0, spec.research_slice].any()  # one research at a time
    # the progress measure is "finished + the current one's progress", whatever tech_progress says
    raw.tech_progress[0, spec.techs.index("logistics")] = 0.5
    ia = spec.techs.index("automation")
    assert codec.research_units(raw).item() == pytest.approx(0.4 * spec.tech_cost[ia])
    assert codec.research_value(raw).item() == pytest.approx(0.4 * spec.tech_value[ia])
    assert codec.encode(raw, codec.init_state(raw)).shape == (1, codec.obs_dim)


def test_research_switch_is_a_variant_with_its_own_fingerprint(spec, codec, sspec, scodec):
    assert sspec.research_switch is True and sspec.to_json()["research_switch"] is True and "+research-switch" in sspec.summary()
    # the same vocabularies and actions ...
    assert (sspec.items, sspec.techs, sspec.hand, [k.name for k in sspec.kinds]) == (spec.items, spec.techs, spec.hand, [k.name for k in spec.kinds])
    assert sspec.n_actions == spec.n_actions and sspec.research_slice == spec.research_slice
    assert [sspec.describe_action(a) for a in range(sspec.n_actions)] == [spec.describe_action(a) for a in range(spec.n_actions)]
    # ... but another MDP: checkpoints of the two cannot be mixed up
    defence, both = MacroSpec(spec.gd, defence=True), MacroSpec(spec.gd, defence=True, research_switch=True)
    assert len({spec.fingerprint, sspec.fingerprint, defence.fingerprint, both.fingerprint}) == 4
    assert "+defence +research-switch" in both.summary()
    # the observation gains one feature per technology, after everything else
    assert scodec.obs_dim == codec.obs_dim + spec.n_techs
    assert MacroCodec(both).obs_dim == MacroCodec(defence).obs_dim + both.n_techs
    raw = researching(scodec, cur="logistics", logistics=0.25, automation=0.4)
    raw.stock[0, spec.item_index["iron-plate"]] = 37
    obs, plain = scodec.encode(raw, scodec.init_state(raw)), codec.encode(raw, codec.init_state(raw))
    assert obs.shape == (1, scodec.obs_dim) and torch.equal(obs[:, :codec.obs_dim], plain)
    assert torch.equal(obs[:, codec.obs_dim:], raw.tech_progress) and obs[0, codec.obs_dim + spec.techs.index("automation")] == 0.4


def test_research_switch_mask(spec, codec, sspec, scodec):
    """A research action is valid iff there is a lab, the technology is available and it is not the current research."""
    research = lambda raw: {x for x in valid(sspec, scodec, raw) if x.startswith("research(")}
    idle = researching(scodec)
    start = research(idle)
    assert start == {x for x in valid(spec, codec, idle) if x.startswith("research(")}  # nothing runs: as without the flag
    assert {"research(automation)", "research(logistics)", "research(logistic-science-pack)"} <= start
    busy = researching(scodec, cur="automation", automation=0.4)
    assert research(busy) == start - {"research(automation)"}  # everything else can take the laboratories over
    assert "research(automation-2)" not in research(busy)  # prerequisites missing
    done = researching(scodec, cur="automation", done=("electronics", "steam-power", "automation-science-pack", "logistics"))
    assert "research(logistics)" not in research(done) and "research(logistics-2)" not in research(done)  # finished / still locked
    assert not research(researching(scodec, cur="automation", labs=0)) and not research(researching(scodec, labs=0))
    # all states at once: the rule, and nothing but the research actions differs from the default mask
    g = torch.Generator().manual_seed(0)
    B = 256
    raw = scodec.blank_raw(B)
    raw.tech_done = torch.rand(B, spec.n_techs, generator=g) < 0.5
    raw.machines[:, spec.kind_index["lab"]] = (torch.rand(B, generator=g) < 0.8).float()
    raw.research_cur = torch.randint(-1, spec.n_techs, (B,), generator=g)
    ids = torch.as_tensor(spec.research_techs)
    avail = scodec.tech_available(raw.tech_done)[:, ids] & (raw.machines[:, spec.kind_index["lab"]] > 0).unsqueeze(1)
    mask, plain = scodec.action_mask(raw), codec.action_mask(raw)
    sl = spec.research_slice
    assert torch.equal(mask[:, sl], avail & (ids != raw.research_cur.unsqueeze(1)))
    assert torch.equal(plain[:, sl], avail & (raw.research_cur < 0).unsqueeze(1))
    assert torch.equal(mask[:, :sl.start], plain[:, :sl.start]) and torch.equal(mask[:, sl.stop:], plain[:, sl.stop:])
    assert mask[:, sl].any(1).sum() > plain[:, sl].any(1).sum() > 0


def test_force_research_is_a_variant_with_its_own_fingerprint(spec, codec, sspec):
    fspec = MacroSpec(spec.gd, force_research=True)
    both = MacroSpec(spec.gd, research_switch=True, force_research=True)
    assert spec.force_research is False and spec.to_json()["force_research"] is False and "force-research" not in spec.summary()
    assert fspec.to_json()["force_research"] is True and "+force-research" in fspec.summary()
    assert "+research-switch +force-research" in both.summary()
    # the same vocabularies, actions and observation; only the mask differs, so the fingerprint does too
    assert [fspec.describe_action(a) for a in range(fspec.n_actions)] == [spec.describe_action(a) for a in range(spec.n_actions)]
    assert MacroCodec(fspec).obs_dim == codec.obs_dim and MacroCodec(both).obs_dim == MacroCodec(sspec).obs_dim
    assert len({spec.fingerprint, sspec.fingerprint, fspec.fingerprint, both.fingerprint}) == 4


def test_force_research_mask(spec, codec, sspec):
    """While no research runs and an available technology has every pack it needs in stock, the only valid actions are
    the RESEARCH actions of such technologies; in every other state the mask is the one without the flag."""
    sl = spec.research_slice
    for base in (spec, sspec):
        bcodec = MacroCodec(base)
        fcodec = MacroCodec(MacroSpec(spec.gd, research_switch=base.research_switch, force_research=True))
        idle = researching(fcodec)  # automation, logistics, ... are available; no packs in stock yet
        assert torch.equal(fcodec.action_mask(idle), bcodec.action_mask(idle))  # nothing could run: unchanged
        idle.stock[0, spec.item_index["automation-science-pack"]] = 5
        m = fcodec.action_mask(idle)[0]
        on = {spec.describe_action(a) for a in torch.nonzero(m).flatten().tolist()}
        assert on and all(x.startswith("research(") for x in on)  # research it must be ...
        assert "research(automation)" in on and on == {x for x in valid(base, bcodec, idle) if x.startswith("research(")}
        # later: everything available needs logistic packs as well; automation packs alone force nothing
        later = researching(fcodec, done=("electronics", "steam-power", "automation-science-pack", "logistic-science-pack",
                                          "automation", "logistics", "steel-processing", "electric-mining-drill", "radar"))
        later.stock[0, spec.item_index["automation-science-pack"]] = 5
        assert torch.equal(fcodec.action_mask(later), bcodec.action_mask(later))
        later.stock[0, spec.item_index["logistic-science-pack"]] = 1
        on = {spec.describe_action(a) for a in torch.nonzero(fcodec.action_mask(later)[0]).flatten().tolist()}
        assert {"research(automation-2)", "research(engine)"} <= on and all(x.startswith("research(") for x in on)
        busy = researching(fcodec, cur="automation", automation=0.4)
        busy.stock[0, spec.item_index["automation-science-pack"]] = 5
        assert torch.equal(fcodec.action_mask(busy), bcodec.action_mask(busy))  # a research runs: unchanged
        # random states: forced rows hold research only; all other rows equal the mask without the flag
        g = torch.Generator().manual_seed(1)
        B = 512
        raw = fcodec.blank_raw(B)
        raw.tech_done = torch.rand(B, spec.n_techs, generator=g) < 0.5
        raw.machines[:, spec.kind_index["lab"]] = (torch.rand(B, generator=g) < 0.8).float()
        raw.research_cur = torch.where(torch.rand(B, generator=g) < 0.5, -1, torch.randint(0, spec.n_techs, (B,), generator=g))
        raw.stock[:, torch.as_tensor(spec.science_idx)] = (torch.rand(B, len(spec.science_idx), generator=g) < 0.6).float() * 10
        fm, bm = fcodec.action_mask(raw), bcodec.action_mask(raw)
        ids = torch.as_tensor(spec.research_techs)
        needs = torch.as_tensor(spec.tech_packs)[ids] > 0
        supplied = ~(needs.unsqueeze(0) & (raw.stock < 1).unsqueeze(1)).any(-1)
        runnable = bm[:, sl] & supplied & (raw.research_cur < 0).unsqueeze(1)
        forced = runnable.any(1)
        assert 0 < int(forced.sum()) < B
        assert torch.equal(fm[~forced], bm[~forced])
        assert torch.equal(fm[forced][:, sl], runnable[forced])
        assert not fm[forced][:, :sl.start].any() and not fm[forced][:, sl.stop:].any()


def test_craft_cap_and_force_launch_masks(spec, codec):
    """craft_cap: a hand craft is valid only while its product is below MacroCodec.caps; force_launch: a ready rocket
    leaves LAUNCH as the only valid action.  Both are mask-only variants with fingerprints of their own."""
    cspec = MacroSpec(spec.gd, craft_cap=True, force_launch=True)
    assert len({spec.fingerprint, cspec.fingerprint, MacroSpec(spec.gd, craft_cap=True).fingerprint,
                MacroSpec(spec.gd, force_launch=True).fingerprint}) == 4
    assert "+craft-cap +force-launch" in cspec.summary() and cspec.to_json()["craft_cap"] is True
    ccodec = MacroCodec(cspec)
    assert ccodec.obs_dim == codec.obs_dim
    g = torch.Generator().manual_seed(2)
    B = 512
    raw = codec.blank_raw(B)
    raw.tech_done = torch.rand(B, spec.n_techs, generator=g) < 0.6
    raw.stock = (torch.rand(B, spec.n_items, generator=g) < 0.7).float() * torch.rand(B, spec.n_items, generator=g) * 600
    raw.machines = (torch.rand(B, spec.n_kinds, generator=g) < 0.1).float() * 3
    raw.rocket_ready = torch.rand(B, generator=g) < 0.2
    base, capped = codec.action_mask(raw), ccodec.action_mask(raw)
    sl = spec.craft_slice
    below = raw.stock < codec.caps(raw.machines)
    makes = torch.as_tensor(spec.hand_out) > 0
    ok = ~(makes.unsqueeze(0) & ~below.unsqueeze(1)).any(-1)  # [B, H]
    ready = base[:, spec.A_LAUNCH]
    assert ready.any() and (~ready).any()
    # not ready: crafts are the base crafts minus those at their cap, everything else unchanged
    assert torch.equal(capped[~ready][:, sl], (base[:, sl] & ok)[~ready])
    assert torch.equal(capped[~ready][:, :sl.start], base[~ready][:, :sl.start])
    assert torch.equal(capped[~ready][:, sl.stop:], base[~ready][:, sl.stop:])
    assert (base[:, sl] & ~ok).any()  # the cap does remove crafts in these states
    # ready: LAUNCH only
    assert capped[ready][:, spec.A_LAUNCH].all() and capped[ready].sum(-1).eq(1).all()


def test_force_launch_takes_precedence_over_force_research(spec):
    """The recipe's flags together: a ready rocket is launched even when a research could start (LAUNCH only); without
    a ready rocket the mask is that of force_research alone."""
    fcodec = MacroCodec(MacroSpec(spec.gd, force_research=True))
    both = MacroCodec(MacroSpec(spec.gd, force_research=True, force_launch=True))
    idle = researching(both)
    idle.stock[0, spec.item_index["automation-science-pack"]] = 5  # a research could start ...
    assert not fcodec.action_mask(idle)[0, spec.A_LAUNCH]
    assert torch.equal(both.action_mask(idle), fcodec.action_mask(idle))  # ... and no rocket is ready: research
    idle.rocket_ready[0] = True
    m = both.action_mask(idle)[0]
    assert m[spec.A_LAUNCH] and int(m.sum()) == 1  # ready rocket: LAUNCH only


def test_research_switch_reward_pays_every_unit_of_progress_once(spec, codec, sspec, scodec):
    """Start A, progress, switch to B, progress, back to A, finish: the research terms add up to the progress measure
    of the end - the sum over all technologies of value x share done - and the switches themselves pay nothing."""
    a, b = "logistics", "automation"
    ia, ib = spec.techs.index(a), spec.techs.index(b)
    rw, total = scodec.rw, sspec.total_research_value
    finished = ("electronics", "steam-power", "automation-science-pack", a)
    steps = [("start a", researching(scodec, cur=a)),
             ("progress", researching(scodec, cur=a, logistics=0.4)),
             ("switch to b", researching(scodec, cur=b, logistics=0.4)),
             ("progress", researching(scodec, cur=b, logistics=0.4, automation=0.25)),
             ("switch back", researching(scodec, cur=a, logistics=0.4, automation=0.25)),
             ("progress", researching(scodec, cur=a, logistics=0.9, automation=0.25)),
             ("a is done", researching(scodec, done=finished, automation=0.25))]
    st = scodec.init_state(researching(scodec))
    paid, values = [], []
    for name, raw in steps:
        reward, st, terms = scodec.step_state(st, raw)
        paid.append(terms["research"].item())
        values.append(scodec.research_value(raw).item())
        assert reward.item() == pytest.approx(terms["research"].item() + (rw.tech if name == "a is done" else 0.0))
        if name.startswith("switch"):
            assert terms["research"].item() == 0.0, name
    va, vb = float(sspec.tech_value[ia]), float(sspec.tech_value[ib])
    measure = va + 0.25 * vb  # a finished, a quarter of b
    assert values == sorted(values) and values[-1] == pytest.approx(measure)
    assert sum(paid) == pytest.approx(rw.research_total * measure / total, rel=1e-5)  # (float32 sums)
    assert paid[1] == pytest.approx(rw.research_total * 0.4 * va / total, rel=1e-5)
    assert st.research_units.item() == pytest.approx(float(sspec.tech_cost[ia] + 0.25 * sspec.tech_cost[ib]))
    # Why the measure differs: "finished + the current one's progress" (the default, which never meets a switch)
    # would take b's quarter back and pay for a's first 40 % a second time - 0.4 + 0.4 + 0.5 + 0.1 of a.
    st, plain = codec.init_state(researching(codec)), 0.0
    for _, raw in steps:
        _, st, terms = codec.step_state(st, raw)
        plain += terms["research"].item()
    assert 0.25 * vb < 0.4 * va and plain == pytest.approx(codec.rw.research_total * 1.4 * va / spec.total_research_value, rel=1e-5)


def test_a_research_that_reads_as_complete_is_still_to_be_finished(spec, codec, sspec, scodec):
    """RawObs.tech_progress is the share of an unfinished technology, and the real game reports it with six decimals:
    a research within 5e-7 of its completion reads 1.0 while tech_done is still False - also one that is left for
    another research just then, for as long as it waits.  The codec takes the 1.0 as it comes: the technology stays
    on offer, it counts in full, and finishing it adds nothing to the progress measure."""
    a, b = "logistics", "automation"
    ia = spec.techs.index(a)
    finished = ("electronics", "steam-power", "automation-science-pack", a)
    research = lambda raw: {x for x in valid(sspec, scodec, raw) if x.startswith("research(")}
    almost = researching(scodec, cur=a, logistics=1.0)
    assert almost.research_frac.item() == 1.0 and not almost.tech_done[0, ia]
    assert f"research({a})" not in research(almost) and f"research({b})" in research(almost)  # it is the current research
    left = researching(scodec, cur=b, logistics=1.0)  # ... left at that point: it is not done, so it can be taken up again
    assert f"research({a})" in research(left) and f"research({b})" not in research(left)
    obs = scodec.encode(left, scodec.init_state(left))
    assert obs[0, codec.obs_dim + ia] == 1.0 and obs[0, 3 * spec.n_items + 4 * spec.n_kinds + ia] == 0.0  # progress 1, not done
    steps = [researching(scodec, cur=a, logistics=0.6), almost, left, researching(scodec, cur=a, logistics=1.0),
             researching(scodec, done=finished)]
    st = scodec.init_state(researching(scodec))
    paid, units = [], []
    for raw in steps:
        reward, st, terms = scodec.step_state(st, raw)
        paid.append(terms["research"].item())
        units.append(scodec.research_units(raw).item())
    cost, share = float(sspec.tech_cost[ia]), scodec.rw.research_total * float(sspec.tech_value[ia]) / sspec.total_research_value
    assert units == pytest.approx([0.6 * cost, cost, cost, cost, cost]) and units == sorted(units)
    assert paid == pytest.approx([0.6 * share, 0.4 * share, 0.0, 0.0, 0.0], abs=1e-7)  # paid when it was researched, not when it was done
    assert reward.item() == pytest.approx(scodec.rw.tech)  # (finishing it earns what every finished technology earns)
    # the default MDP meets the same reading in research_frac, and takes it the same way
    st = codec.init_state(researching(codec))
    plain = [codec.step_state(st, raw)[2]["research"].item() for raw in (researching(codec, cur=a, logistics=1.0),)]
    assert plain == pytest.approx([share], abs=1e-7) and codec.research_units(researching(codec, cur=a, logistics=1.0)).item() == pytest.approx(cost)
    assert codec.research_units(researching(codec, done=finished)).item() == pytest.approx(cost)


# ----------------------------------------------------------------------------- logistics (MacroSpec(logistics=...))
# docs/LEARNED_LOGISTICS.md sections 3.4 and 6, docs/MACRO_SPEC.md section 10.
# What the default MDP was before the variant existed (commit 7718636): the four fingerprints, and a digest of what the codec
# makes of a fixed batch of RawObs (masks of two batches, the observation, the reward) for each of them.
DEFAULT_FINGERPRINTS = {"peaceful": "55897a13be6c", "defence": "b6eec2a0d3cf", "research_switch": "bd71220efd8c", "both": "e87ffc8938e4"}
DEFAULT_FLAGS = {"peaceful": {}, "defence": {"defence": True}, "research_switch": {"research_switch": True},
                 "both": {"defence": True, "research_switch": True}}
STORED_BATCH_STATS = {
    "peaceful": {"masks": "30a49d4ab3561e32", "encode": 127632.10876540405, "encode_weighted": 514302.6254645641, "reward": 4743.679460525513},
    "defence": {"masks": "de0d7751400ac4b8", "encode": 150597.780439058, "encode_weighted": 603666.7836573021, "reward": 5237.055213928223},
    "research_switch": {"masks": "298cf80d2c87e263", "encode": 129705.0750765608, "encode_weighted": 522582.6047450359, "reward": 4556.405113220215},
    "both": {"masks": "11b3bc85f0359ca4", "encode": 153219.36875859805, "encode_weighted": 613889.8258274543, "reward": 4999.913625717163},
}
STATS_RTOL = 2e-7  # the float sums are float64 sums of float32 values: other builds differ by rounding, 1e-6 of scale must still fail
# the fields RawObs had before the variant; the batch is built from these alone
_OLD_FIELDS = ("t", "stock", "produced", "consumed", "machines", "working", "tech_done", "research_cur", "research_frac", "tech_progress",
               "queue_len", "queue_time", "power_cap", "power_demand", "power_sat", "ore", "spots_free", "mine_ok", "site_ok",
               "pole_need", "rocket_parts", "rocket_ready", "launched", "evolution", "kills", "losses")
_LOGISTICS_FIELDS = ("idle_cause", "flow_eta", "site_dist", "ore_dist", "water_dist", "base_extent", "skill_record", "builder_busy",
                     "link_tiles", "entities_per_pack")


def stored_batch(codec, seed, batch=24):
    """A reproducible batch of RawObs, random but fixed, made of the fields that existed before the logistics variant."""
    s = codec.spec
    g = torch.Generator().manual_seed(seed)
    raw = codec.blank_raw(batch)
    for name in _OLD_FIELDS:
        x = getattr(raw, name)
        if x.dtype == torch.bool:
            v = torch.rand(x.shape, generator=g) < 0.5
        elif x.dtype == torch.long:
            v = torch.randint(-1, s.n_techs if name == "research_cur" else 8, x.shape, generator=g)
        else:
            v = torch.rand(x.shape, generator=g) * (torch.rand(x.shape, generator=g) < 0.6) * 40.0
        setattr(raw, name, v.to(x.dtype))
    raw.power_sat = raw.power_sat.clamp(max=1.0)
    raw.research_frac = raw.research_frac / 40.0
    raw.tech_progress = raw.tech_progress / 40.0
    return raw


def codec_stats(spec):
    """What the codec makes of three stored batches: an exact digest of every boolean mask, and float64 sums of the
    observations (plain and position-weighted) and of the rewards, to compare with a relative tolerance."""
    codec = MacroCodec(spec)
    h, enc, wenc, rew = hashlib.sha1(), 0.0, 0.0, 0.0
    for seed in (1, 2, 3):
        raw, raw2 = stored_batch(codec, seed), stored_batch(codec, seed + 100)
        raw2.t = raw.t + 30.0
        st = codec.init_state(raw)
        reward, st2, _ = codec.step_state(st, raw2)
        for m in (codec.action_mask(raw), codec.action_mask(raw2)):
            h.update(m.contiguous().numpy().tobytes())
        for o in (codec.encode(raw, st), codec.encode(raw2, st2)):
            o = o.double()
            enc += float(o.sum())
            wenc += float((o * (1.0 + torch.arange(o.shape[-1], dtype=torch.float64) % 7.0)).sum())
        rew += float(reward.double().sum())
    return {"masks": h.hexdigest()[:16], "encode": enc, "encode_weighted": wenc, "reward": rew}


def check_stats(got, want):
    """The masks exactly, the float sums to STATS_RTOL."""
    assert got["masks"] == want["masks"]
    for k in ("encode", "encode_weighted", "reward"):
        assert got[k] == pytest.approx(want[k], rel=STATS_RTOL, abs=0), k


@pytest.mark.parametrize("name", list(DEFAULT_FLAGS))
def test_the_default_mdp_is_unchanged_bit_for_bit(spec, name):
    """The check list of docs/LEARNED_LOGISTICS.md section 6: without the flag the fingerprint is what it was, and the
    codec makes the same masks, observations and rewards of a stored batch of RawObs (recorded on the commit
    before the variant: the masks as an exact digest, the float tensors as float64 sums compared to a relative 2e-7, as
    PEACEFUL_FINGERPRINT is, so that another torch or CPU build passes and a 1e-6 change of scale does not)."""
    sp = MacroSpec(spec.gd, **DEFAULT_FLAGS[name])
    assert sp.logistics is None and sp.to_json()["logistics"] is None and "logistics" not in sp.summary()
    assert sp.fingerprint == DEFAULT_FINGERPRINTS[name]
    blob = {"items": sp.items, "kinds": [k.name for k in sp.kinds], "hand": sp.hand, "techs": sp.techs, "n_actions": sp.n_actions,
            "version": sp.gd.version}
    if sp.research_switch:
        blob["research_switch"] = True
    assert sp.fingerprint == hashlib.sha1(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:12]
    codec = MacroCodec(sp)
    assert codec.logistics_dim == 0
    assert codec.obs_dim == 3 * sp.n_items + 4 * sp.n_kinds + 3 * sp.n_techs + 22 + (4 if sp.defence else 0) + (sp.n_techs if sp.research_switch else 0)
    check_stats(codec_stats(sp), STORED_BATCH_STATS[name])
    if name == "peaceful":
        assert (sp.n_items, sp.n_kinds, sp.n_techs, sp.n_actions) == (61, 116, 47, 203)


@pytest.fixture(scope="module")
def lspec(spec):
    return MacroSpec(spec.gd, logistics="inserters")


@pytest.fixture(scope="module")
def lcodec(lspec):
    return MacroCodec(lspec)


def test_logistics_is_a_variant_with_its_own_fingerprint(spec, lspec):
    assert lspec.logistics == "inserters" and lspec.to_json()["logistics"] == "inserters" and "+logistics-inserters" in lspec.summary()
    specs = {(st, d, r): MacroSpec(spec.gd, defence=d, research_switch=r, logistics=st, _unlanded=True)
             for st in (None, "inserters", "belts", "robots") for d in (False, True) for r in (False, True)}
    assert len({sp.fingerprint for sp in specs.values()}) == 16  # every combination is an MDP of its own ...
    names = {(False, False): "peaceful", (True, False): "defence", (False, True): "research_switch", (True, True): "both"}
    for (st, d, r), sp in specs.items():  # ... and without the flag the others are what they were
        if st is None:
            assert sp.fingerprint == DEFAULT_FINGERPRINTS[names[(d, r)]]
    assert "+defence +logistics-inserters" in specs[("inserters", True, False)].summary()
    assert specs[("belts", True, True)].summary().count(" +") == 3
    assert MacroSpec(spec.gd, logistics="inserters").fingerprint == lspec.fingerprint  # built a second time: the same MDP
    with pytest.raises(ValueError, match="logistics must be"):
        MacroSpec(spec.gd, logistics="trains")
    # only "inserters" can be selected today; the others are built through the private argument that keeps them covered
    assert LOGISTICS_SELECTABLE == ("inserters",)
    for stage in ("belts", "robots"):
        with pytest.raises(ValueError, match="not available yet"):
            MacroSpec(spec.gd, logistics=stage)
        with pytest.raises(ValueError, match="not available yet"):
            MacroSpec(spec.gd, defence=True, logistics=stage)
        assert MacroSpec(spec.gd, logistics=stage, _unlanded=True).logistics == stage
    # the fingerprint hashes the stage together with the layout version
    blob = {"items": lspec.items, "kinds": [k.name for k in lspec.kinds], "hand": lspec.hand, "techs": lspec.techs,
            "n_actions": lspec.n_actions, "version": lspec.gd.version, "logistics": f"inserters/{LOGISTICS_LAYOUT}"}
    assert lspec.fingerprint == hashlib.sha1(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:12]
    # the pinned numbers (docs/MACRO_SPEC.md section 10): items, kinds, technologies, actions
    got = {k: (sp.n_items, sp.n_kinds, sp.n_techs, sp.n_actions) for k, sp in specs.items()}
    assert got[(None, False, False)] == (61, 116, 47, 203) and got[("inserters", False, False)] == (64, 122, 48, 213)
    assert got[("belts", False, False)] == (67, 128, 48, 222) and got[("robots", False, False)] == (76, 146, 51, 252)
    assert got[("inserters", True, False)] == (72, 140, 62, 253)


def test_the_logistics_vocabulary_adds_only_what_the_closure_lacks(spec):
    gd = spec.gd
    for stage_no, stage in enumerate(LOGISTICS_STAGES):
        sp = MacroSpec(gd, logistics=stage, _unlanded=True)
        named = [i for st in LOGISTICS_STAGES[:stage_no + 1] for i in LOGISTICS_ITEMS[st]]
        assert not set(named) & set(spec.items), "a listed item is in the default vocabulary already"
        extra = set(sp.items) - set(spec.items)
        assert set(named) <= extra and sp.logistics_items == tuple(named)
        # whatever else came in is an ingredient (direct or further down) of a listed item: a closure derived from the recipes
        reach, todo = set(named), list(named)
        while todo:
            for r in gd.recipes_producing(todo.pop()):
                for i in r.ingredients:
                    if i not in reach:
                        reach.add(i)
                        todo.append(i)
        assert extra <= reach, extra - reach
        assert set(spec.items) <= set(sp.items) and set(spec.techs) <= set(sp.techs) and {k.name for k in spec.kinds} <= {k.name for k in sp.kinds}
        for item in named:  # each is made by hand and by an assembler, and its recipe is enabled or unlocked by a technology in the list
            assert sp.item_hand[sp.item_index[item]] >= 0
            assert f"assembling-machine-1:{item}" in sp.kind_index and f"assembling-machine-2:{item}" in sp.kind_index
            assert gd.recipes[item].enabled or any(item in gd.techs[t].unlocks for t in sp.techs)
    # defence and logistics add up
    d, l, dl = MacroSpec(gd, defence=True), MacroSpec(gd, logistics="inserters"), MacroSpec(gd, defence=True, logistics="inserters")
    assert set(dl.items) == set(d.items) | set(l.items) and set(dl.techs) == set(d.techs) | set(l.techs)
    assert dl.n_actions == d.n_actions + l.n_actions - spec.n_actions
    assert set(l.techs) - set(spec.techs) == {"fast-inserter"}  # the first stage's one technology outside the default list


def test_the_logistics_stage_adds_no_action_but_those_of_its_vocabulary(spec, lspec):
    """Wave 1 is the variant's plumbing: no REMOVE and no CONNECT yet (docs/MACRO_SPEC.md section 10, design choice 1)."""
    verbs = {lspec.decode_action(a)[0] for a in range(lspec.n_actions)}
    assert verbs == {"wait", "wait_long", "mine", "craft", "build", "research", "launch"}
    assert lspec.n_actions - spec.n_actions == (lspec.n_hand - spec.n_hand) + (lspec.n_kinds - spec.n_kinds) + \
        (len(lspec.research_techs) - len(spec.research_techs))
    for a in range(lspec.n_actions):
        verb, arg = lspec.decode_action(a)
        assert lspec.encode_action(verb, arg) == a


def test_the_logistics_observation_is_appended_last(spec, lspec, lcodec):
    s = lspec
    base = 3 * s.n_items + 4 * s.n_kinds + 3 * s.n_techs + 22
    assert lcodec.logistics_dim == 4 * s.n_kinds + s.n_items + s.n_kinds + 5 + 1 + 2 + 5 * s.n_kinds + 3
    assert lcodec.obs_dim == base + lcodec.logistics_dim
    # on top of defence and research switching, last
    for kw in ({"defence": True}, {"research_switch": True}, {"defence": True, "research_switch": True}):
        sp = MacroSpec(spec.gd, logistics="inserters", **kw)
        c = MacroCodec(sp)
        assert c.obs_dim == 3 * sp.n_items + 4 * sp.n_kinds + 3 * sp.n_techs + 22 + (4 if sp.defence else 0) + \
            (sp.n_techs if sp.research_switch else 0) + c.logistics_dim
        raw = c.blank_raw(2)
        raw.tech_progress[:] = 0.5
        raw.builder_busy[:] = 60.0
        obs = c.encode(raw, c.init_state(raw))
        assert obs.shape == (2, c.obs_dim) and torch.isfinite(obs).all()
        assert torch.equal(obs[:, -c.logistics_dim:], c._logistics_features(raw))
        assert obs[0, -3].item() == pytest.approx(math.log1p(60.0) / 6.0)
        if sp.research_switch:  # tech_progress stays where it was, before the new block
            assert torch.equal(obs[:, c.obs_dim - c.logistics_dim - sp.n_techs:c.obs_dim - c.logistics_dim], raw.tech_progress)
    # nothing measured: the block is zero (the variant sees what the default sees, plus zeros)
    raw = lcodec.blank_raw(3)
    assert not lcodec._logistics_features(raw).any()
    for f in _LOGISTICS_FIELDS:
        assert not getattr(raw, f).any() and getattr(raw, f).shape[0] == 3
    # every measured value is seen, bounded and finite
    for f in _LOGISTICS_FIELDS:
        setattr(raw, f, torch.full_like(getattr(raw, f), 500.0))
    feats = lcodec._logistics_features(raw)
    assert torch.isfinite(feats).all() and float(feats.max()) <= 2.0 + 1e-6 and float(feats.min()) >= 0.0
    # RawObs.index and .to carry the new fields
    assert raw.index(slice(1, 3)).idle_cause.shape == (2, s.n_kinds, 4) and raw.to("cpu").skill_record.shape == (3, s.n_kinds, 5)


def test_the_logistics_variant_changes_no_mask_in_wave_1(lspec, lcodec):
    """Wave 1 is plumbing: the measured features are inputs only.  The masks come from the fields that the default has."""
    g = torch.Generator().manual_seed(5)
    raw = stored_batch(lcodec, 4)
    before = lcodec.action_mask(raw)
    for f in _LOGISTICS_FIELDS:
        setattr(raw, f, torch.rand(getattr(raw, f).shape, generator=g) * 50.0)
    assert torch.equal(lcodec.action_mask(raw), before)
    raw.builder_busy[:] = 1e6  # a busy builder masks nothing yet (that is a rule of wave 2)
    assert torch.equal(lcodec.action_mask(raw), before)


def test_the_new_items_are_ordinary_hand_crafts_and_builds(lspec, lcodec):
    raw = lcodec.blank_raw(1)
    ok = lambda: {lspec.describe_action(a) for a in torch.nonzero(lcodec.action_mask(raw)[0]).flatten().tolist()}
    assert "craft(burner-inserter)" in ok()  # a plate and a gear from the 8 plates of the start: a hand craft like the transport belt
    raw.stock[0, lspec.item_index["iron-plate"]] = 100
    assert "craft(long-handed-inserter)" not in ok() and "craft(fast-inserter)" not in ok()  # need research and an inserter


def test_a_backend_of_another_logistics_stage_is_refused(spec, lspec, lcodec):
    from factorio_rl.envs.macro_vec import MacroVecEnv
    from factorio_rl.sim import FactorySim, SimConfig
    sim = FactorySim(lspec, 1, "cpu", SimConfig.deterministic())
    assert MacroVecEnv(sim, lcodec).spec is lspec
    for other in (MacroSpec(spec.gd), MacroSpec(spec.gd, logistics="belts", _unlanded=True),
                  MacroSpec(spec.gd, defence=True, logistics="inserters")):
        with pytest.raises(ValueError, match="another spec"):
            FactorySim(lspec, 1, "cpu", SimConfig.deterministic(), codec=MacroCodec(other))
        with pytest.raises(ValueError, match="different specs"):
            MacroVecEnv(sim, MacroCodec(other))
        with pytest.raises(ValueError, match="different specs"):
            MacroVecEnv(FactorySim(other, 1, "cpu", SimConfig.deterministic()), lcodec)


def _script(name):
    """A script of scripts/ as a module (they are no package)."""
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py"
    module_spec = importlib.util.spec_from_file_location(f"script_{name}", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def test_train_macro_builds_the_logistics_mdp(spec):
    from factorio_rl import train_macro
    args = vars(train_macro.build_parser().parse_args(["--logistics", "inserters", "--defence"]))
    assert args["logistics"] == "inserters" and "logistics" not in vars(train_macro.build_parser().parse_args([]))
    for refused in ("trains", "belts", "robots"):  # (the stages whose waves have not landed cannot be selected)
        with pytest.raises(SystemExit):
            train_macro.build_parser().parse_args(["--logistics", refused])
    with pytest.raises(ValueError, match="not available yet"):  # nor through the settings of a resumed run
        train_macro.build_env({"backend": "sim", "num_envs": 2, "logistics": "robots"}, 2, torch.device("cpu"), 0)
    for setting, expect in (({}, None), ({"logistics": "none"}, None), ({"logistics": "inserters"}, "inserters"),
                            ({"logistics": "inserters", "defence": True}, "inserters")):
        env = train_macro.build_env({"backend": "sim", "num_envs": 2, **setting}, 2, torch.device("cpu"), 0)
        sp = env.spec
        assert sp.logistics == expect
        assert sp.fingerprint == MacroSpec(spec.gd, defence=bool(setting.get("defence")), logistics=expect).fingerprint
        assert env.codec.obs_dim == 3 * sp.n_items + 4 * sp.n_kinds + 3 * sp.n_techs + 22 + (4 if sp.defence else 0) + env.codec.logistics_dim
        train_macro.macro_action_groups(env)  # the action groups follow the vocabulary
        raw = env.backend.raw()
        assert raw.idle_cause.shape == (2, sp.n_kinds, 4) and raw.skill_record.shape == (2, sp.n_kinds, 5) and not raw.skill_record.any()
        env.close()


def test_play_and_eval_real_take_the_logistics_flag(spec, monkeypatch, tmp_path):
    from factorio_rl.trace import Trace
    monkeypatch.chdir(tmp_path)  # play.py writes runs/play/<name>.jsonl under the working directory
    play_script = _script("play")
    short = ["--backend", "sim", "--max-steps", "8", "--quiet"]
    for stage in ("inserters",):
        monkeypatch.setattr(sys, "argv", ["play.py", "--policy", "random", "--logistics", stage, "--name", stage, *short])
        assert play_script.main() == 0
        tr = Trace.load(tmp_path / "runs" / "play" / f"{stage}.jsonl")
        assert tr.spec_fingerprint == MacroSpec(spec.gd, logistics=stage).fingerprint and len(tr.steps) == 8
    monkeypatch.setattr(sys, "argv", ["play.py", "--policy", "random", "--name", "default", *short])
    assert play_script.main() == 0
    assert Trace.load(tmp_path / "runs" / "play" / "default.jsonl").spec_fingerprint == spec.fingerprint
    for refused in ("trains", "belts", "robots"):
        monkeypatch.setattr(sys, "argv", ["play.py", "--policy", "random", "--logistics", refused, *short])
        with pytest.raises(SystemExit):
            play_script.main()
    # eval_real passes the flag on to the game it starts (and starts none here)
    eval_script = _script("eval_real")
    started = []

    class Stop(Exception):
        pass

    def popen(cmd, **kw):
        started.append(cmd)
        raise Stop

    (tmp_path / "runs" / "play").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(eval_script, "ROOT", tmp_path)
    monkeypatch.setattr(eval_script.subprocess, "Popen", popen)
    for argv in (["--logistics", "inserters", "--defence"], []):
        started.clear()
        monkeypatch.setattr(sys, "argv", ["eval_real.py", "--policy", "random", "--seeds", "1", *argv])
        with pytest.raises(Stop):
            eval_script.main()
        cmd = started[0]
        if argv:
            assert cmd[cmd.index("--logistics"):cmd.index("--logistics") + 2] == ["--logistics", "inserters"] and "--defence" in cmd
        else:
            assert "--logistics" not in cmd


def test_the_stored_batch_check_is_strong_enough(spec, monkeypatch):
    """Proof that the check of the default MDP is not vacuous: an encoding scaled by 1 + 1e-6, one flipped mask bit and a
    reward shifted by 1e-3 each make it fail, and the unperturbed codec passes."""
    check_stats(codec_stats(spec), STORED_BATCH_STATS["peaceful"])
    real_encode, real_mask, real_step = MacroCodec.encode, MacroCodec.action_mask, MacroCodec.step_state

    def scaled(self, raw, st, *a, **kw):
        return real_encode(self, raw, st, *a, **kw) * (1.0 + 1e-6)

    def flipped(self, raw):
        m = real_mask(self, raw).clone()
        m[0, 0] = ~m[0, 0]
        return m

    def shifted(self, st, raw):
        reward, st2, terms = real_step(self, st, raw)
        return reward + 1e-3, st2, terms

    for name, patched in (("encode", scaled), ("action_mask", flipped), ("step_state", shifted)):
        with monkeypatch.context() as m:
            m.setattr(MacroCodec, name, patched)
            with pytest.raises(AssertionError):
                check_stats(codec_stats(spec), STORED_BATCH_STATS["peaceful"])




def logistics_stats(spec):
    """float64 sums of the variant's feature block for a seeded random batch with NON-ZERO values in every measured field:
    plain, and weighted by (1 + position) / width so that a swap of two blocks, however far apart, changes it."""
    codec = MacroCodec(spec)
    g = torch.Generator().manual_seed(7)
    raw = codec.blank_raw(16)
    u = lambda *shape: torch.rand(16, *shape, generator=g)
    raw.idle_cause, raw.flow_eta = u(spec.n_kinds, 4), 0.2 + 1.3 * u(spec.n_items)
    raw.site_dist, raw.ore_dist, raw.water_dist = 1.0 + 200.0 * u(spec.n_kinds), 1.0 + 300.0 * u(5), 1.0 + 500.0 * u()
    raw.base_extent = 1.0 + 400.0 * u(2)
    raw.skill_record = torch.stack([u(spec.n_kinds), 30.0 * u(spec.n_kinds), 100.0 * u(spec.n_kinds), 5000.0 * u(spec.n_kinds),
                                    1.0 + 50.0 * u(spec.n_kinds)], -1)
    raw.builder_busy, raw.link_tiles, raw.entities_per_pack = 1.0 + 300.0 * u(), 20.0 * u(), 100.0 * u()
    f = codec._logistics_features(raw).double()
    assert f.shape == (16, codec.logistics_dim)
    w = (1.0 + torch.arange(f.shape[-1], dtype=torch.float64)) / f.shape[-1]
    return {"plain": float(f.sum()), "weighted": float((f * w).sum())}


# What _logistics_features makes of that batch, recorded from the code at LOGISTICS_LAYOUT 1.  A change of a constant, of a
# clamp, of the order of the blocks: this pin fails, and the change means BUMPING LOGISTICS_LAYOUT and re-recording these.
LOGISTICS_FEATURE_STATS = {
    "inserters": {"plain": 12676.211361784488, "weighted": 6706.915070835747},
    "inserters_defence": {"plain": 14520.988293514587, "weighted": 7680.972912516689},
}


def test_the_logistics_layout_is_versioned_with_its_fields(lspec):
    """Change the fields or their encoding => bump LOGISTICS_LAYOUT (it is in the fingerprint), and this pin with it.  A
    change of the same size would otherwise load an old checkpoint silently."""
    from dataclasses import fields as dc_fields
    from factorio_rl.spec import RawObs, SKILL_RECORD
    assert (LOGISTICS_LAYOUT, LOGISTICS_FIELDS, IDLE_CAUSES, SKILL_RECORD) == (
        1, ("idle_cause", "flow_eta", "site_dist", "ore_dist", "water_dist", "base_extent", "skill_record", "builder_busy",
            "link_tiles", "entities_per_pack"),
        ("no-ingredients", "output-full", "no-power", "no-fuel"), ("success", "placements", "items", "ticks", "jobs"))
    assert tuple(f.name for f in dc_fields(RawObs))[-len(LOGISTICS_FIELDS):] == LOGISTICS_FIELDS == _LOGISTICS_FIELDS
    assert f"inserters/{LOGISTICS_LAYOUT}" in json.dumps({"logistics": f"inserters/{LOGISTICS_LAYOUT}"})
    # the encoding of the features, not only their names, is pinned with the version
    for name, kw in (("inserters", {}), ("inserters_defence", {"defence": True})):
        got = logistics_stats(MacroSpec(lspec.gd, logistics="inserters", **kw))
        for k in ("plain", "weighted"):
            assert got[k] == pytest.approx(LOGISTICS_FEATURE_STATS[name][k], rel=2e-7, abs=0), (name, k)
    # the job count tells "no jobs yet" from a success share of 0
    codec = MacroCodec(lspec)
    raw = codec.blank_raw(1)
    none_yet = codec._logistics_features(raw)
    raw.skill_record[0, 0, 4] = 3.0
    after = codec._logistics_features(raw)
    assert (after != none_yet).sum() == 1 and (after - none_yet).max().item() == pytest.approx(math.log1p(3.0) / 4.0)


def test_a_wrongly_sized_measured_field_is_a_bridge_error(lspec):
    """The executor's value for a measured feature must have the field's size; anything else is named, not a bare reshape error."""
    import numpy as np
    from factorio_rl.envs.real_backend import RealBackend
    from factorio_rl.instance import BridgeError
    # No game, no install, no instance directory: raw() reads only spec, device and _obs (and _threat only _obs and device).
    be = object.__new__(RealBackend)
    be.spec, be.device = lspec, torch.device("cpu")
    raw = MacroCodec(lspec).blank_raw(1)
    obs = {}
    for f in dc_fields_of(raw):
        v = getattr(raw, f)[0].numpy()
        obs[f] = v
    be._obs = [dict(obs)]
    assert not be.raw().idle_cause.any()  # a well-sized value is taken
    obs["skill_record"] = np.ones((lspec.n_kinds, 4), np.float32)  # the layout before the job count
    be._obs = [obs]
    with pytest.raises(BridgeError, match=r"skill_record.*%d values, expected %d" % (lspec.n_kinds * 4, lspec.n_kinds * 5)):
        be.raw()
    obs["skill_record"] = np.zeros((lspec.n_kinds, 5), np.float32)
    obs["idle_cause"] = np.full((lspec.n_kinds, 4), 0.25, np.float32)
    be._obs = [obs]
    assert float(be.raw().idle_cause.mean()) == pytest.approx(0.25)


def dc_fields_of(raw):
    from dataclasses import fields as dc_fields
    return [f.name for f in dc_fields(raw)]
