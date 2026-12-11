"""The macro-MDP contract: vocabularies, masks, hand-crafting planner, rewards, encoding."""
import hashlib
import json
import math
import sys

import numpy as np
import pytest
import torch

from factorio_rl.spec import (BILL_ITEMS, CAPS_OFF, CLIFF_ITEM, CONNECT_LAYOUT, CRAFT_QUEUE_MAX, DUR_BUILD, DUR_CRAFT, DUR_ISSUE, IDLE_CAUSES,
                              JOB_FIELDS, JOB_SETTINGS, LOGISTICS_FIELDS, LOGISTICS_ITEMS, LOGISTICS_LAYOUT, LOGISTICS_SELECTABLE,
                              LOGISTICS_STAGES, PENDING_HOUSEKEEPING, PENDING_NONE, POWER_TARGET, MacroCodec, MacroSpec, RawObs,
                              START_ITEMS)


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


def test_craft_ticks_changes_the_duration_of_craft_decisions_only(spec, codec):
    """craft_ticks: how long a CRAFT decision lasts.  The default is the MDP as it was (same fingerprint); another
    value is another timing of the same vocabularies, observation and mask, with a fingerprint of its own."""
    from factorio_rl.spec import DUR_BUILD, DUR_CRAFT

    assert MacroSpec(spec.gd, craft_ticks=DUR_CRAFT).fingerprint == spec.fingerprint and "craft-ticks" not in spec.summary()
    tspec = MacroSpec(spec.gd, craft_ticks=DUR_BUILD)
    assert tspec.fingerprint not in (spec.fingerprint, MacroSpec(spec.gd, craft_ticks=60).fingerprint)
    assert "craft-ticks=120" in tspec.summary() and tspec.to_json()["craft_ticks"] == DUR_BUILD
    craft = np.zeros(spec.n_actions, bool)
    craft[spec.craft_slice] = True
    assert (tspec.action_durations[craft] == DUR_BUILD).all() and (spec.action_durations[craft] == DUR_CRAFT).all()
    assert (tspec.action_durations[~craft] == spec.action_durations[~craft]).all()
    tcodec = MacroCodec(tspec)
    assert tcodec.obs_dim == codec.obs_dim and torch.equal(tcodec.action_ticks[craft], torch.full((spec.n_hand,), DUR_BUILD))
    with pytest.raises(ValueError):
        MacroSpec(spec.gd, craft_ticks=0)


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
    # "inserters" and "belts" (slice N: it adds CONNECT) can be selected; "robots" is built through the private argument that keeps it covered
    assert LOGISTICS_SELECTABLE == ("inserters", "belts")
    assert MacroSpec(spec.gd, logistics="belts").logistics == "belts"
    for stage in ("robots",):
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
    # (belts and robots carry the CONNECT actions: 46 and 47 targets, docs/MACRO_SPEC.md section 10.5; their items, kinds, techs are as before)
    assert got[("belts", False, False)] == (67, 128, 48, 268) and got[("robots", False, False)] == (76, 146, 51, 299)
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
    for refused in ("trains", "robots"):  # (the stages whose waves have not landed cannot be selected; "belts" can since slice N)
        with pytest.raises(SystemExit):
            train_macro.build_parser().parse_args(["--logistics", refused])
    assert vars(train_macro.build_parser().parse_args(["--logistics", "belts"]))["logistics"] == "belts"
    with pytest.raises(ValueError, match="not available yet"):  # nor through the settings of a resumed run
        train_macro.build_env({"backend": "sim", "num_envs": 2, "logistics": "robots"}, 2, torch.device("cpu"), 0)
    for setting, expect in (({}, None), ({"logistics": "none"}, None), ({"logistics": "inserters"}, "inserters"),
                            ({"logistics": "inserters", "defence": True}, "inserters"), ({"logistics": "belts"}, "belts")):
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
    for stage in ("inserters", "belts"):
        monkeypatch.setattr(sys, "argv", ["play.py", "--policy", "random", "--logistics", stage, "--name", stage, *short])
        assert play_script.main() == 0
        tr = Trace.load(tmp_path / "runs" / "play" / f"{stage}.jsonl")
        assert tr.spec_fingerprint == MacroSpec(spec.gd, logistics=stage).fingerprint and len(tr.steps) == 8
    monkeypatch.setattr(sys, "argv", ["play.py", "--policy", "random", "--name", "default", *short])
    assert play_script.main() == 0
    assert Trace.load(tmp_path / "runs" / "play" / "default.jsonl").spec_fingerprint == spec.fingerprint
    for refused in ("trains", "robots"):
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
    names = tuple(f.name for f in dc_fields(RawObs))
    assert names[-len(LOGISTICS_FIELDS) - len(JOB_FIELDS):-len(JOB_FIELDS)] == LOGISTICS_FIELDS == _LOGISTICS_FIELDS and names[-len(JOB_FIELDS):] == JOB_FIELDS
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

# ============================================================================================================================
# The job settings of slice N (docs/MACRO_SPEC.md sections 10.1 - 10.7): REMOVE, the bill clause, the builder-busy clause, belts with
# CONNECT, cliffs, caps off.  Each is off by default, enters the fingerprint only when set and has a test where its clause changes
# a mask, an observation or a table.
# ============================================================================================================================
SETTINGS = tuple(JOB_SETTINGS)  # remove, bill, builder_jobs, cliffs, caps_off, landfill
# fingerprint, (items, kinds, techs, hand, actions) and observation size of each setting alone on the default MDP (peaceful), pinned
JOB_PINS = {
    # remove and bill are jobs of the builder: the spec refuses them without builder_jobs (slice O, part 1), so these two are pinned WITH it
    # (the old pins of the refused combinations were remove alone 43d52d3b0f79 / 810 and bill alone 0117318ec593 / 810)
    "remove": ("c44ad37ce7cb", (61, 116, 47, 36, 319), 1045),
    # bill v5 (seventh review, 7-B1); retired, nothing was trained on them: v4 7d0531e1be5a, v3 1c4b6e11abcc, v2 9d267b85af4b, v1 8821ecb15967
    "bill": ("0ed9e29ef045", (61, 116, 47, 36, 203), 929),
    "builder_jobs": ("ef49674aaae2", (61, 116, 47, 36, 203), 929),
    "cliffs": ("3cd3ff0eaa05", (65, 123, 51, 39, 217), 862),
    "caps_off": ("28213734cd7e", (61, 116, 47, 36, 203), 810),
    "landfill": ("0cc0c2370441", (62, 118, 48, 37, 207), 942),  # issue 36: the item, its technology, two assembler kinds, a hand recipe; landfill_need per kind
}
BELTS_PINS = {"belts": ("b2491f05333d", (67, 128, 48, 42, 268), 2237)}
JOB_PIN_KW = {"remove": dict(remove=True, builder_jobs=True), "bill": dict(bill=True, builder_jobs=True)}  # the valid spec each pin is of


def sizes(sp):
    return (sp.n_items, sp.n_kinds, sp.n_techs, sp.n_hand, sp.n_actions)


def test_the_eight_existing_fingerprints_and_sizes_are_what_they_were(spec):
    """The hard constraint of slice N: the four default MDPs and the four "inserters" MDPs, with their observation sizes and action counts."""
    want = {  # flags: (fingerprint, observation size, actions) of the default MDP and of "inserters"
        (): (("55897a13be6c", 810, 203), ("cf2b31eaa26b", 2141, 213)),
        ("defence",): (("b6eec2a0d3cf", 952, 243), ("5603e85e514b", 2471, 253)),
        ("research_switch",): (("bd71220efd8c", 857, 203), ("9b1b2196068d", 2189, 213)),
        ("defence", "research_switch"): (("e87ffc8938e4", 1013, 243), ("41ddec34a675", 2533, 253)),
    }
    for flags, pair in want.items():
        for stage, expected in zip((None, "inserters"), pair):
            sp = MacroSpec(spec.gd, logistics=stage, **{f: True for f in flags})
            assert (sp.fingerprint, MacroCodec(sp).obs_dim, sp.n_actions) == expected, (stage, flags)
            for name in SETTINGS:  # off: the attribute reads False and nothing of it is in the tables
                assert getattr(sp, name) is False
            assert sp.connect is False and sp.connect_items == () and sp.remove_slice == slice(sp.A_LAUNCH + 1, sp.A_LAUNCH + 1) == sp.connect_slice


def test_the_job_settings_are_versioned_and_each_has_its_own_fingerprint_part(spec):
    assert JOB_SETTINGS == {"remove": 1, "bill": 5, "builder_jobs": 1, "cliffs": 1, "caps_off": 1, "landfill": 1} and CONNECT_LAYOUT == 1
    assert JOB_FIELDS == ("pending_job", "connect_ok", "connect_need", "landfill_need") and (PENDING_NONE, PENDING_HOUSEKEEPING) == (-1, -2)
    assert (DUR_ISSUE, DUR_CRAFT, DUR_BUILD) == (30, 30, 120)
    base = MacroSpec(spec.gd)
    seen = {base.fingerprint}
    for name, (fp, size, obs) in JOB_PINS.items():
        kw = JOB_PIN_KW.get(name, {name: True})
        sp = MacroSpec(spec.gd, **kw)
        assert (sp.fingerprint, sizes(sp), MacroCodec(sp).obs_dim) == (fp, size, obs), name
        assert getattr(sp, name) is True and f"+{name.replace('_', '-')}" in sp.summary() and sp.to_json()[name] is True
        # the blob: the default's, plus ONE key of its own, "v<version>"
        blob = {"items": sp.items, "kinds": [k.name for k in sp.kinds], "hand": sp.hand, "techs": sp.techs, "n_actions": sp.n_actions,
                "version": sp.gd.version, **{k: f"v{JOB_SETTINGS[k]}" for k in kw}}
        assert sp.fingerprint == hashlib.sha1(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:12]
        seen.add(sp.fingerprint)
    assert len(seen) == 1 + len(SETTINGS)
    # settings that change nothing in the vocabulary or the action table are told apart by their key alone
    bj = MacroSpec(spec.gd, bill=True, builder_jobs=True)
    assert sizes(bj) == sizes(base) == sizes(MacroSpec(spec.gd, caps_off=True))
    assert bj.fingerprint != base.fingerprint != MacroSpec(spec.gd, caps_off=True).fingerprint
    # every valid combination of the settings is an MDP of its own, on the default and on the other stages, and the default is the default
    import itertools
    fps, valid = set(), 0
    for stage in (None, "inserters", "belts"):
        for combo in itertools.product((False, True), repeat=len(SETTINGS)):
            given = dict(zip(SETTINGS, combo))
            if (given["remove"] or given["bill"]) and not given["builder_jobs"]:  # refused by the spec (the next test)
                with pytest.raises(ValueError, match="builder_jobs"):
                    MacroSpec(spec.gd, logistics=stage, **given)
                continue
            if given["landfill"] and (given["builder_jobs"] or stage):  # the landfill of a line is charged by the flat BUILD only (10.10)
                with pytest.raises(ValueError, match="landfill"):
                    MacroSpec(spec.gd, logistics=stage, **given)
                continue
            valid += 1
            sp = MacroSpec(spec.gd, logistics=stage, **given)
            fps.add(sp.fingerprint)
            if not any(combo) and stage is None:
                assert sp.fingerprint == "55897a13be6c"
    assert len(fps) == valid == 3 * 20 + 4  # of the 32 combinations of the first five, 12 ask for REMOVE or the bill without the builder; landfill joins cliffs and caps_off on the default stage only
    # belts: CONNECT is part of the logistics key of the fingerprint
    for stage, (fp, size, obs) in BELTS_PINS.items():
        sp = MacroSpec(spec.gd, logistics=stage)
        assert (sp.fingerprint, sizes(sp), MacroCodec(sp).obs_dim) == (fp, size, obs)
        blob = {"items": sp.items, "kinds": [k.name for k in sp.kinds], "hand": sp.hand, "techs": sp.techs, "n_actions": sp.n_actions,
                "version": sp.gd.version, "logistics": f"belts/{LOGISTICS_LAYOUT}+connect/{CONNECT_LAYOUT}"}
        assert sp.fingerprint == hashlib.sha1(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:12]
    # the guards compare fingerprints, so a backend or codec of another setting is refused without a line of change
    from factorio_rl.envs.macro_vec import MacroVecEnv
    from factorio_rl.sim import FactorySim, SimConfig
    sim = FactorySim(base, 1, "cpu", SimConfig.deterministic())
    for name in SETTINGS:
        with pytest.raises(ValueError, match="different specs"):
            MacroVecEnv(sim, MacroCodec(MacroSpec(spec.gd, **JOB_PIN_KW.get(name, {name: True}))))
        with pytest.raises(ValueError, match="another spec"):
            FactorySim(base, 1, "cpu", SimConfig.deterministic(), codec=MacroCodec(MacroSpec(spec.gd, **JOB_PIN_KW.get(name, {name: True}))))


def test_remove_and_bill_are_refused_without_the_builder_and_belts_are_not(spec):
    """Slice O part 1: the rule is the simulator's (REMOVE and the bill of a BUILD are jobs of the builder), so both backends see the same specs.
    logistics=\"belts\" alone stays selectable: its CONNECT is never legal while no route is reported."""
    for kw in (dict(remove=True), dict(bill=True), dict(remove=True, bill=True), dict(remove=True, cliffs=True), dict(logistics="inserters", bill=True),
               dict(logistics="belts", remove=True, bill=True, caps_off=True)):
        with pytest.raises(ValueError, match="builder_jobs"):
            MacroSpec(spec.gd, **kw)
    for kw in (dict(logistics="belts"), dict(builder_jobs=True), dict(remove=True, builder_jobs=True), dict(bill=True, builder_jobs=True),
               dict(logistics="belts", remove=True, bill=True, builder_jobs=True), dict(cliffs=True, caps_off=True)):
        MacroSpec(spec.gd, **kw)
    assert MacroSpec(spec.gd, logistics="belts").connect is True and MacroSpec(spec.gd, logistics="belts").builder_jobs is False


def test_connect_execute_is_the_plan_of_a_connect_and_agrees_with_the_mask(spec):
    """Slice O part 1b: the public twin of build_execute for CONNECT (the simulator calls it); the same planner as the mask, per env."""
    s = MacroSpec(spec.gd, logistics="belts", builder_jobs=True)
    c = MacroCodec(s)
    B, C = 12, len(s.connect_items)
    g = torch.Generator().manual_seed(4)
    raw = c.blank_raw(B)
    raw.tech_done[:] = True
    stock = (torch.rand(B, s.n_items, generator=g) * 12).floor()
    target = torch.randint(0, C, (B,), generator=g)
    need = torch.randint(0, 9, (B, C), generator=g).float()
    ok, consume, gain, seconds = c.connect_execute(stock, raw.tech_done, target, need)
    assert ok.shape == (B,) and consume.shape == gain.shape == (B, s.n_items) and seconds.shape == (B,)
    for b in range(B):
        t = int(target[b])
        full = torch.zeros(1, 1, s.n_items)
        full[0, 0, c.connect_mover[t]] = need[b, t]
        rok, rcons, rgain, rsec = c._bill_plan(stock[b:b + 1], raw.tech_done[b:b + 1], full, True)
        assert bool(ok[b]) == bool(rok[0, 0]) and torch.equal(consume[b], rcons[0, 0]) and torch.equal(gain[b], rgain[0, 0]) and float(seconds[b]) == float(rsec[0, 0])
    assert ok.any() and (~ok).any()
    # the mask's own clause is the same planner: a target is feasible there exactly when the plan is ok and a route exists
    raw.stock = stock
    raw.connect_ok = torch.ones(B, C, dtype=torch.bool)
    raw.connect_need = need
    feas = c.connect_feasible(raw)
    assert torch.equal(feas[torch.arange(B), target], ok)


def test_the_new_raw_fields_default_to_not_reported():
    sp = MacroSpec()
    raw = MacroCodec(sp).blank_raw(3)
    names = ("t", "stock", "produced", "consumed", "machines", "working", "tech_done", "research_cur", "research_frac", "tech_progress",
             "queue_len", "queue_time", "power_cap", "power_demand", "power_sat", "ore", "spots_free", "mine_ok", "site_ok", "pole_need",
             "rocket_parts", "rocket_ready", "launched", "evolution", "kills", "losses", *LOGISTICS_FIELDS)
    old = RawObs(**{f: getattr(raw, f) for f in names})  # a backend of before slice N: no job field
    assert old.pending_job.tolist() == [PENDING_NONE] * 3 and old.pending_job.dtype == torch.long
    assert old.connect_ok.shape == (3, 0) and old.connect_ok.dtype == torch.bool and old.connect_need.shape == (3, 0)
    assert old.index(slice(0, 2)).pending_job.shape == (2,) and old.to("cpu").connect_ok.shape == (3, 0) and old.index(1).pending_job.shape == ()
    # blank_raw of the default and of a spec with CONNECT: the shapes the fields would have
    assert MacroCodec(sp).blank_raw(2).connect_ok.shape == (2, 0)
    bs = MacroSpec(sp.gd, logistics="belts")
    blank = MacroCodec(bs).blank_raw(2)
    assert blank.connect_ok.shape == blank.connect_need.shape == (2, len(bs.connect_items)) and blank.pending_job.tolist() == [PENDING_NONE] * 2


# ---------------------------------------------------------------------------------------------------------------- REMOVE
@pytest.fixture(scope="module")
def rspec(spec):
    return MacroSpec(spec.gd, logistics="belts", remove=True, builder_jobs=True)


def test_remove_actions_come_after_launch_and_connect_after_remove(spec, rspec):
    s = rspec
    plain = MacroSpec(spec.gd, logistics="belts")
    assert s.A_LAUNCH == plain.A_LAUNCH  # every id of the table without the settings is unchanged
    assert s.remove_slice == slice(s.A_LAUNCH + 1, s.A_LAUNCH + 1 + s.n_kinds) and s.connect_slice == slice(s.remove_slice.stop, s.remove_slice.stop + 46)
    assert s.n_actions == s.connect_slice.stop == 396 and len(s.connect_items) == 46
    for k in s.kinds:
        a = s.encode_action("remove", k.name)
        assert a == s.remove_slice.start + k.index and s.decode_action(a) == ("remove", k.name) and s.describe_action(a) == f"remove({k.name})"
    for i, name in enumerate(s.connect_items):
        a = s.encode_action("connect", name)
        assert a == s.connect_slice.start + i and s.decode_action(a) == ("connect", name)
    assert s.connect_items[-1] == POWER_TARGET and s.decode_action(s.n_actions - 1) == ("connect", POWER_TARGET)
    with pytest.raises(IndexError):
        s.decode_action(s.n_actions)
    with pytest.raises(ValueError):  # the verb does not exist in the spec without the setting
        MacroSpec(spec.gd).encode_action("remove", "lab")
    assert [s.decode_action(a) for a in range(s.A_LAUNCH + 1)] == [plain.decode_action(a) for a in range(s.A_LAUNCH + 1)]
    # durations: the issue time (REMOVE needs builder_jobs); belts alone keep the flat 120 ticks for CONNECT
    assert {int(plain.action_durations[a]) for a in range(plain.connect_slice.start, plain.n_actions)} == {DUR_BUILD}
    j = s
    assert {int(j.action_durations[a]) for a in range(j.remove_slice.start, j.n_actions)} == {DUR_ISSUE}
    assert {int(j.action_durations[a]) for a in range(j.build_slice.start, j.build_slice.stop)} == {DUR_ISSUE}
    assert j.action_durations[j.A_WAIT] == 600 and j.action_durations[j.mine_slice.start] == 600 and j.action_durations[j.A_LAUNCH] == 60
    assert int(spec.action_durations[spec.build_slice.start]) == DUR_BUILD


def test_the_remove_mask_offers_a_kind_that_stands_and_never_the_silo(spec, rspec):
    c = MacroCodec(rspec)
    raw = c.blank_raw(2)
    assert not c.action_mask(raw)[:, rspec.remove_slice].any()  # nothing built, nothing to remove
    k = rspec.kind_index["stone-furnace:iron-plate"]
    raw.machines[1, k] = 3
    raw.machines[:, rspec.silo_kinds] = 1.0
    m = c.action_mask(raw)
    assert m[1, rspec.remove_slice.start + k] and not m[0, rspec.remove_slice.start + k]
    assert not m[:, rspec.remove_slice.start + rspec.silo_kinds].any()  # a silo stands, REMOVE is not offered
    assert m[1, rspec.remove_slice].sum() == 1 and not m[0, rspec.remove_slice].any()  # only the furnace; nothing in the other env
    # the rest of the mask is the mask of the spec without REMOVE (same ids up to the end of the default table)
    b = MacroSpec(spec.gd, logistics="belts")
    cb = MacroCodec(b)
    rawb = cb.blank_raw(2)
    rawb.machines[1, k] = 3
    rawb.machines[:, b.silo_kinds] = 1.0
    assert torch.equal(c.action_mask(raw)[:, :b.A_LAUNCH + 1], cb.action_mask(rawb)[:, :b.A_LAUNCH + 1])


# -------------------------------------------------------------------------------------------------------------------- bill
@pytest.fixture(scope="module")
def bspec(spec):
    return MacroSpec(spec.gd, logistics="inserters", bill=True, builder_jobs=True)


@pytest.fixture(scope="module")
def bcodec(bspec):
    return MacroCodec(bspec)


def bill_of(sp, kind):
    row = sp.kind_bill[sp.kind_index[kind]]
    return {sp.items[i]: float(row[i]) for i in row.nonzero()[0]}


def test_the_bill_table_is_derived_and_hand_worked_for_five_kinds(bspec):
    s = bspec
    assert BILL_ITEMS == {"inserter": "inserter", "chest": "wooden-chest", "pole": "small-electric-pole", "belt": "transport-belt", "pipe": "pipe"}
    # iron ore to plate in a stone furnace (burner): the machine, an inserter for the ore (and the fuel: a mixed chest), one for the plate, two depot chests
    assert bill_of(s, "stone-furnace:iron-plate") == {"stone-furnace": 1.0, "inserter": 2.0, "wooden-chest": 2.0}
    # a drill drops into its chest: no inserter
    assert bill_of(s, "electric-mining-drill:iron-ore") == {"electric-mining-drill": 1.0, "wooden-chest": 1.0}
    # a lab: one inserter, one chest of packs; a pump: the machine alone (its water goes by pipe)
    assert bill_of(s, "lab") == {"lab": 1.0, "inserter": 1.0, "wooden-chest": 1.0} and bill_of(s, "offshore-pump") == {"offshore-pump": 1.0}
    # a gear assembler (electric): iron plate in, gear out
    assert bill_of(s, "assembling-machine-1:iron-gear-wheel") == {"assembling-machine-1": 1.0, "inserter": 2.0, "wooden-chest": 2.0}
    # derived, not typed: every row follows the same rule from the recipe of the kind
    gd = s.gd
    for k in s.kinds:
        row = bill_of(s, k.name)
        assert row[k.machine] == 1.0
        if k.role in ("crafter", "silo"):
            rec = gd.recipes[k.recipe]
            n_in = sum(1 for i in rec.ingredients if not gd.items[i].is_fluid)
            n_out = sum(1 for p in rec.products if p in s.item_index and not gd.items[p].is_fluid)
            assert row.get("inserter", 0.0) == n_in + n_out and row.get("wooden-chest", 0.0) == int(n_in > 0) + int(n_out > 0), k.name
        elif k.role in ("lab", "turret"):
            assert (row.get("inserter"), row.get("wooden-chest")) == (1.0, 1.0)
        elif k.role == "miner":
            assert (row.get("inserter", 0.0), row.get("wooden-chest")) == (0.0, 1.0)
        else:
            assert set(row) == {k.machine}
    # the planner of a bill sees every item of every bill (and every mover of CONNECT): construction would refuse otherwise
    assert all(s.bill_covered[i] for i in s.kind_bill.sum(0).nonzero()[0])
    assert all(MacroSpec(gd, logistics="belts").bill_covered[i] for i in MacroSpec(gd, logistics="belts").connect_mover)


def with_stock(codec, **items):
    raw = codec.blank_raw(1)
    raw.stock[:] = 0
    raw.tech_done[:] = True
    raw.site_ok[:] = True
    for n, a in items.items():
        raw.stock[0, codec.spec.item_index[n.replace("_", "-")]] = a
    return raw


def test_the_bill_clause_changes_the_build_mask_both_ways(spec, bspec, bcodec):
    """Where the default mask and the bill mask differ, and why: a furnace in stock is not a cell; a cell can be crafted from plates."""
    d = MacroSpec(spec.gd, logistics="inserters")
    dc = MacroCodec(d)
    f = "stone-furnace:iron-plate"
    a_d, a_b = d.build_slice.start + d.kind_index[f], bspec.build_slice.start + bspec.kind_index[f]
    # (1) the machine alone: the default builds; the bill builds the plate furnace bare (v3, 0 plates: nothing it is charged can be made) but not a lab
    assert dc.action_mask(with_stock(dc, stone_furnace=1))[0, a_d] and bcodec.action_mask(with_stock(bcodec, stone_furnace=1))[0, a_b]
    assert not bcodec.action_mask(with_stock(bcodec, lab=1))[0, bspec.build_slice.start + bspec.kind_index["lab"]]
    # (2) the machine, the two inserters and the two chests in stock: both build; one chest short: the bill does not
    full = dict(stone_furnace=1, inserter=2, wooden_chest=2)
    assert dc.action_mask(with_stock(dc, **full))[0, a_d] and bcodec.action_mask(with_stock(bcodec, **full))[0, a_b]
    assert bcodec.action_mask(with_stock(bcodec, stone_furnace=1, inserter=2, wooden_chest=1))[0, a_b]  # (bill v3) one chest short: the plate furnace is charged the one it has
    # (3) nothing built but raw material: the default refuses, the bill hand-crafts the cell (furnace from stone, inserters from plates, chests from wood)
    raw_stock = dict(stone=5, iron_plate=60, copper_plate=40, wood=4)
    assert not dc.action_mask(with_stock(dc, **raw_stock))[0, a_d] and bcodec.action_mask(with_stock(bcodec, **raw_stock))[0, a_b]
    # (bill v3) no copper: no circuits, no inserters: the lab's bill is out of reach, the plate furnace (a bootstrap cell) is built with the inserters the hand can make (none)
    assert not bcodec.action_mask(with_stock(bcodec, lab=1, wooden_chest=1, iron_plate=60, copper_plate=0))[0, bspec.build_slice.start + bspec.kind_index["lab"]]
    assert bcodec.action_mask(with_stock(bcodec, **{**raw_stock, "copper_plate": 0}))[0, a_b]
    assert bcodec.action_mask(with_stock(bcodec, **{**raw_stock, "wood": 3}))[0, a_b]  # (bill v3) a chest short (two wood each): the plate furnace is charged the one it can make
    rl = with_stock(bcodec, lab=1, inserter=1, wood=1)
    assert not bcodec.action_mask(rl)[0, bspec.build_slice.start + bspec.kind_index["lab"]]  # the lab is charged its chest in full
    # (4) poles are in the bill: a lab with pole_need 2 asks for two small poles, stocked or crafted
    kl = bspec.kind_index["lab"]
    al = bspec.build_slice.start + kl
    r = with_stock(bcodec, lab=1, inserter=1, wooden_chest=1)
    assert bcodec.action_mask(r)[0, al]
    r.pole_need[0, kl] = 2
    assert not bcodec.action_mask(r)[0, al]
    r.stock[0, bspec.item_index["small-electric-pole"]] = 2
    assert bcodec.action_mask(r)[0, al]
    r.stock[0, bspec.item_index["small-electric-pole"]] = 0
    r.stock[0, bspec.item_index["wood"]], r.stock[0, bspec.item_index["copper-plate"]] = 1, 1  # a wooden pole: a wood and a cable make two
    assert bcodec.action_mask(r)[0, al]
    # (5) the other clauses stay: a kind without a site is refused whatever the stock; a locked kind too
    r2 = with_stock(bcodec, **full)
    r2.site_ok[0, bspec.kind_index[f]] = False
    assert not bcodec.action_mask(r2)[0, a_b]
    r3 = with_stock(bcodec, **full)
    r3.tech_done[:] = False
    assert bcodec.action_mask(r3)[0, a_b] == bool(bspec.kind_enabled0[bspec.kind_index[f]])
    ks = bspec.kind_index["stone-furnace:steel-plate"]  # its recipe is locked until steel-processing is researched
    r4 = with_stock(bcodec, **full)
    r4.tech_done[:] = False
    assert not bspec.kind_enabled0[ks] and not bcodec.action_mask(r4)[0, bspec.build_slice.start + ks]
    r4.tech_done[:] = True
    assert bcodec.action_mask(r4)[0, bspec.build_slice.start + ks]


def reference_flags(sp, k, machines_row, power):
    """(bill v4) Which of the two waivable parts (inserter, chest) of kind ``k`` the waiver may touch, from the NAMES alone (no table of the spec): a plate
    furnace (``machine:iron-plate`` / ``machine:copper-plate``) makes a raw material of its inserters (iron and copper plates) and, for the iron plate, of an
    iron chest; it is waived only while no standing cell that can work makes that plate (an electric one needs power).  -> (inserter part, chest part)."""
    plate = sp.kinds[k].name.split(":")[-1]
    if plate not in ("iron-plate", "copper-plate"):
        return (False, False)
    standing = any(float(machines_row[j]) > 0 and sp.kinds[j].name.split(":")[-1] == plate and (power > 0 or not sp.kinds[j].machine.startswith("electric"))
                   for j in range(sp.n_kinds))  # (bill v5: an electric cell works only while the network has power; the electric ones are the machines named electric-*)
    if power <= 0 and sp.kinds[k].machine.startswith("electric"):  # (bill v5, review fix: with no power only a burner plate furnace is waived)
        return (False, False)
    return (not standing, not standing and plate == "iron-plate")


def reference_bill(sp, hand_ok, stock, need, bootstrap=(False, False)):
    """(bill v4) An independent statement of the waiver rule (10.3) and an independent hand planner for the plan itself.  The rule: the parts of a bill that
    nothing can make (the inserter and the chest while their recipe is locked) count only as far as the stock holds them; the chest role is filled by the
    wooden chests in stock, then the iron chests, and the rest is crafted as wooden chests; a ``bootstrap`` cell (it makes a plate its inserters are made of)
    is charged the parts JOINTLY: of every (inserters, chests) up to the above that the planner covers together with the rest of its bill AND the poles, the
    one with the larger count of the earlier part (the inserter), then of the chests.  ``bootstrap`` comes from :func:`reference_flags`.  -> (feasible, (inserters, chests)).
    The planner: the items in an order where each comes after everything that needs it; an item is taken from stock
    first and the rest is crafted by the hand recipe that makes it, whose ingredients join the needs.  No tensors, no levels."""
    gd = sp.gd
    rec = {}
    for i, name in enumerate(sp.items):
        h = int(sp.item_hand[i])
        if h >= 0 and hand_ok[h]:
            rec[name] = gd.recipes[sp.hand[h]]
    order, seen = [], set()

    def visit(n):
        if n not in seen:
            seen.add(n)
            for ing in (rec[n].ingredients if n in rec else ()):
                visit(ing)
            order.append(n)
    for n in sp.items:
        visit(n)
    poles = float(need.get("small-electric-pole", 0.0))
    base = {n: float(v) for n, v in need.items() if v > 0 and n != "small-electric-pole"}

    def plan(req):
        req = dict(req)
        ok = True
        for n in reversed(order):  # parents first
            q = req.get(n, 0.0)
            deficit = q - min(q, stock.get(n, 0.0))
            if deficit <= 1e-6:
                continue
            if n not in rec:
                ok = False
                continue
            crafts = math.ceil(deficit / rec[n].products[n] - 1e-6)
            for ing, a in rec[n].ingredients.items():
                req[ing] = req.get(ing, 0.0) + crafts * a
        return ok

    def with_parts(n_ins, chests):
        req = {k: v for k, v in base.items() if k not in ("inserter", "wooden-chest")}
        if poles > 0:
            req["small-electric-pole"] = poles
        if n_ins:
            req["inserter"] = n_ins
        if "wooden-chest" not in rec:  # (the recipe is locked: only what the containers in stock cover)
            chests = min(chests, math.floor(stock.get("wooden-chest", 0.0)) + math.floor(stock.get("iron-chest", 0.0)))
        use_w = min(chests, math.floor(stock.get("wooden-chest", 0.0)))
        use_i = min(chests - use_w, math.floor(stock.get("iron-chest", 0.0)))
        if use_i:
            req["iron-chest"] = use_i
        if chests - use_i:
            req["wooden-chest"] = chests - use_i
        return req

    n_ins = base.get("inserter", 0.0)
    n_ch = base.get("wooden-chest", 0.0)
    if "inserter" not in rec:
        n_ins = min(n_ins, math.floor(stock.get("inserter", 0.0)))
    if "wooden-chest" not in rec:  # (the recipe is locked: only what the containers in stock cover)
        n_ch = min(n_ch, math.floor(stock.get("wooden-chest", 0.0)) + math.floor(stock.get("iron-chest", 0.0)))
    if bootstrap[0] or bootstrap[1]:  # (the chest role too: its containers are made of plates as well)
        cands = [(a, b) for a in (range(int(n_ins) + 1) if bootstrap[0] else [n_ins]) for b in (range(int(n_ch) + 1) if bootstrap[1] else [n_ch])
                 if plan(with_parts(a, b))]
        n_ins, n_ch = max(cands) if cands else (
            0.0 if bootstrap[0] else n_ins, 0.0 if bootstrap[1] else n_ch)
    return plan(with_parts(n_ins, n_ch)), (n_ins, n_ch)


def reference_feasible(*args, **kw):
    return reference_bill(*args, **kw)[0]


@pytest.mark.parametrize("unlocked", [True, False])
def test_the_bill_clause_agrees_with_the_hand_planner_on_random_stocks(bspec, bcodec, unlocked):
    """Property: for random stocks, the clause equals an independently written planner on the bill of every kind, with poles."""
    s = bspec
    g = torch.Generator().manual_seed(11 if unlocked else 12)
    B = 24
    base_items = ("iron-plate", "copper-plate", "stone", "wood", "iron-gear-wheel", "inserter", "wooden-chest", "stone-furnace", "electronic-circuit",
                  "small-electric-pole", "copper-cable", "pipe", "iron-chest", "stone-brick", "lab", "electric-mining-drill", "assembling-machine-1")
    stock = torch.zeros(B, s.n_items)
    for n in base_items:
        choice = torch.randint(0, 6, (B,), generator=g)
        stock[:, s.item_index[n]] = torch.tensor([0.0, 0.0, 1.0, 3.0, 12.0, 60.0])[choice]
    for n in ("stone-furnace", "electric-mining-drill", "lab", "assembling-machine-1", "offshore-pump", "boiler"):  # machines in stock
        stock[:, s.item_index[n]] = torch.randint(0, 3, (B,), generator=g).float()
    pole_need = (torch.rand(B, s.n_kinds, generator=g) < 0.3).float() * torch.randint(1, 5, (B, s.n_kinds), generator=g).float()
    machines = (torch.rand(B, s.n_kinds, generator=g) < 0.08).float()  # standing cells: a few, of every kind
    power_sat = torch.tensor([0.0, 0.5, 1.0])[torch.randint(0, 3, (B,), generator=g)]  # no power, some, all
    tech = torch.full((B, s.n_techs), unlocked)
    hand_ok = bcodec.hand_unlocked(tech).numpy()
    got = bcodec.bill_feasible(stock, tech, machines=machines, pole_need=pole_need, power_sat=power_sat).numpy()
    counts = bcodec.bill_counts(stock, tech, machines=machines, pole_need=pole_need, power_sat=power_sat)  # [B, K, W] (inserter, chest), against the reference's joint choice
    n_true = 0
    for b in range(B):
        st = {s.items[i]: float(stock[b, i]) for i in range(s.n_items) if stock[b, i] > 0}
        for k in range(s.n_kinds):
            need = dict(bill_of(s, s.kinds[k].name))
            need["small-electric-pole"] = need.get("small-electric-pole", 0.0) + float(pole_need[b, k])
            want, parts = reference_bill(s, hand_ok[b], st, need, bootstrap=reference_flags(s, k, machines[b], float(power_sat[b])))
            assert bool(got[b, k]) == want, (b, s.kinds[k].name, need)
            assert tuple(float(x) for x in counts[b, k]) == tuple(float(x) for x in parts), (b, s.kinds[k].name, need, counts[b, k].tolist(), parts)
            n_true += want
    assert 100 < n_true < B * s.n_kinds - 100  # the sample has both answers, many times


def test_build_execute_plans_the_bill_with_the_planner_of_the_mask(bspec, bcodec):
    s, c = bspec, bcodec
    k = s.kind_index["stone-furnace:iron-plate"]
    kk = torch.tensor([k, k])
    raw = c.blank_raw(2)
    raw.stock[:] = 0
    raw.tech_done[:] = True
    for n, a in (("stone-furnace", 1.0), ("inserter", 2.0), ("wooden-chest", 2.0)):  # the bill itself
        raw.stock[0, s.item_index[n]] = a
    for n, a in (("stone", 5.0), ("iron-plate", 60.0), ("copper-plate", 40.0), ("wood", 4.0)):  # raw material
        raw.stock[1, s.item_index[n]] = a
    ok, consume, gain, secs = c.build_execute(raw.stock, raw.tech_done, kk, pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat)
    assert ok.tolist() == [True, True] == c.bill_feasible(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)[:, k].tolist()
    assert (consume <= raw.stock + 1e-5).all() and (secs >= 0).all()
    # all in stock: exactly the bill leaves, nothing is crafted, nothing returns
    want = torch.zeros(s.n_items)
    for n, a in bill_of(s, "stone-furnace:iron-plate").items():
        want[s.item_index[n]] = a
    assert torch.equal(consume[0], want) and secs[0] == 0 and not gain[0].any()
    # from raw material: only raw material leaves, and hand-craft time is charged
    assert consume[1, s.item_index["stone-furnace"]] == 0 and consume[1, s.item_index["stone"]] == 5 and secs[1] > 0
    assert consume[1, s.item_index["wood"]] == 4 and consume[1, s.item_index["iron-plate"]] > 0 and consume[1, s.item_index["copper-plate"]] > 0
    # what cannot be made is not ok: the machine (a plate furnace is built with the chests the wood covers, v3)
    raw.stock[1, s.item_index["stone"]] = 4
    assert not c.build_execute(raw.stock, raw.tech_done, kk, pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat)[0][1]
    raw.stock[1, s.item_index["stone"]] = 5
    raw.stock[1, s.item_index["wood"]] = 0  # no wood: the chests are iron chests of the plates (the plate furnace is a bootstrap cell of the chest role)
    assert c.build_execute(raw.stock, raw.tech_done, kk, pole_need=raw.pole_need, machines=raw.machines, power_sat=raw.power_sat)[0][1]


def test_the_bill_clause_is_off_without_the_setting_and_the_table_is_always_there(spec):
    assert spec.kind_bill.shape == (spec.n_kinds, spec.n_items) and (spec.kind_bill.sum(1) >= 1).all()  # built always (a REMOVE returns it)
    c = MacroCodec(spec)
    raw = with_stock(c, stone_furnace=1)
    assert c.action_mask(raw)[0, spec.build_slice.start + spec.kind_index["stone-furnace:iron-plate"]]  # the default rule: the machine suffices
    assert "bill_items" not in spec.to_json() and "kind_bill" not in spec.to_json()
    sp = MacroSpec(spec.gd, bill=True, builder_jobs=True)
    assert sp.to_json()["bill_items"] == dict(BILL_ITEMS) and len(sp.to_json()["kind_bill"]) == sp.n_kinds


# ------------------------------------------------------------------------------------------------------------- builder busy
@pytest.fixture(scope="module")
def jspec(spec):
    return MacroSpec(spec.gd, logistics="belts", remove=True, builder_jobs=True)


@pytest.fixture(scope="module")
def jcodec(jspec):
    return MacroCodec(jspec)


def test_a_busy_builder_masks_jobs_and_hand_mining_only(spec, jspec, jcodec):
    s, c = jspec, jcodec
    raw = c.blank_raw(2)
    raw.tech_done[:] = True
    raw.stock[:] = 50.0
    raw.site_ok[:] = True
    raw.machines[:] = 1.0
    raw.machines[:, s.silo_kinds] = 0.0
    raw.connect_ok[:] = True
    raw.connect_need[:] = 1.0
    raw.mine_ok[:] = True
    raw.rocket_ready[:] = True
    raw.builder_busy[:] = torch.tensor([0.0, 12.5])
    m = c.action_mask(raw)
    for sl in (s.mine_slice, s.build_slice, s.remove_slice, s.connect_slice):
        assert m[0, sl].any() and not m[1, sl].any()  # idle: offered; busy: none of them
    # what goes on beside the job: WAIT, CRAFT, RESEARCH, LAUNCH
    assert m[1, s.A_WAIT] and m[1, s.A_WAIT_LONG] and m[1, s.A_LAUNCH] and m[1, s.craft_slice].any()
    assert torch.equal(m[0, s.craft_slice], m[1, s.craft_slice]) and torch.equal(m[0, s.research_slice], m[1, s.research_slice])
    # an idle builder (busy 0) gives the mask of the spec without the clause, and a busy builder changes nothing without the setting
    pc = MacroCodec(MacroSpec(spec.gd, logistics="belts"))  # (REMOVE needs the builder: compare the ids both tables have)
    raw.builder_busy[:] = 0.0
    idle = c.action_mask(raw)
    same = lambda a, b: torch.equal(a[:, :s.A_LAUNCH + 1], b[:, :s.A_LAUNCH + 1]) and torch.equal(a[:, pc.spec.connect_slice], b[:, s.connect_slice])
    assert same(pc.action_mask(raw), idle) and idle[0, s.build_slice].any()
    raw.builder_busy[:] = 1e6
    assert same(pc.action_mask(raw), idle)
    assert not c.action_mask(raw)[:, s.build_slice].any()


def test_the_jobs_block_of_the_observation_shows_the_builder_and_its_job(spec, jspec, jcodec):
    s, c = jspec, jcodec
    nb, nr, nc = s.n_kinds, s.n_kinds, len(s.connect_items)
    assert c.jobs_dim == 2 + nb + nr + nc + 1 and c.obs_dim == MacroCodec(MacroSpec(spec.gd, logistics="belts")).obs_dim + c.jobs_dim
    raw = c.blank_raw(4)
    k = s.kind_index["lab"]
    raw.builder_busy[:] = torch.tensor([0.0, 30.0, 30.0, 30.0])
    raw.pending_job[:] = torch.tensor([PENDING_NONE, s.build_slice.start + k, s.remove_slice.start + k, s.connect_slice.start + 3])
    f = c._jobs_features(raw)
    assert f.shape == (4, c.jobs_dim) and torch.isfinite(f).all()
    assert f[0].sum() == 0 and f[1, 0] == pytest.approx(math.log1p(30.0) / 6.0) and f[1, 1] == 1.0
    assert f[1, 2 + k] == 1.0 and f[2, 2 + nb + k] == 1.0 and f[3, 2 + nb + nr + 3] == 1.0 and (f[1:, 2:-1].sum(-1) == 1.0).all()
    raw.pending_job[0] = PENDING_HOUSEKEEPING
    raw.builder_busy[0] = 5.0
    f = c._jobs_features(raw)
    assert f[0, -1] == 1.0 and f[0, 2:-1].sum() == 0 and f[1, -1] == 0
    obs = c.encode(raw, c.init_state(raw))
    assert obs.shape == (4, c.obs_dim) and torch.equal(obs[:, -c.jobs_dim:], f)  # appended last
    # without the setting the fields are not read: the observation does not depend on them
    plain = MacroCodec(MacroSpec(spec.gd, logistics="belts"))
    raw2 = plain.blank_raw(4)
    o1 = plain.encode(raw2, plain.init_state(raw2))
    raw2.pending_job[:] = s.build_slice.start
    assert torch.equal(plain.encode(raw2, plain.init_state(raw2)), o1)
    # an action that is not a job (hand mining) shows as no job
    raw.pending_job[:] = s.mine_slice.start
    assert not c._jobs_features(raw)[:, 2:-1].any()


def jobs_stats(spec):
    codec = MacroCodec(spec)
    g = torch.Generator().manual_seed(9)
    raw = codec.blank_raw(16)
    raw.builder_busy = 1.0 + 300.0 * torch.rand(16, generator=g)
    ids = torch.cat([torch.arange(spec.build_slice.start, spec.build_slice.stop), torch.arange(spec.remove_slice.start, spec.remove_slice.stop),
                     torch.arange(spec.connect_slice.start, spec.connect_slice.stop), torch.tensor([PENDING_NONE, PENDING_HOUSEKEEPING])])
    raw.pending_job = ids[torch.randint(0, len(ids), (16,), generator=g)]
    f = codec._jobs_features(raw).double()
    w = (1.0 + torch.arange(f.shape[-1], dtype=torch.float64)) / f.shape[-1]
    return {"plain": float(f.sum()), "weighted": float((f * w).sum())}


JOBS_FEATURE_STATS = {"plain": 45.32446378469467, "weighted": 7.827293323884245}  # recorded from the code at JOB_SETTINGS["builder_jobs"] 1


def test_the_jobs_features_are_pinned_with_the_setting_version(jspec):
    """The encoding of the block (log1p / 6, the flag, the one-hots) is pinned with its version: change it, bump JOB_SETTINGS["builder_jobs"], re-record."""
    assert JOB_SETTINGS["builder_jobs"] == 1
    got = jobs_stats(jspec)
    for k in ("plain", "weighted"):
        assert got[k] == pytest.approx(JOBS_FEATURE_STATS[k], rel=2e-7, abs=0), k


# ---------------------------------------------------------------------------------------------------------------- caps off
def test_caps_off_removes_the_stock_cap_and_nothing_else(spec):
    off = MacroSpec(spec.gd, caps_off=True)
    c, co = MacroCodec(spec), MacroCodec(off)
    machines = torch.rand(3, spec.n_kinds) * 20.0
    cap = c.caps(machines)
    assert (cap < 1e6).all() and (cap >= torch.as_tensor(spec.cap_base)).all()  # the default: finite caps (200 / 1000 / 50 / 10000 and the consumers')
    capo = co.caps(machines)
    assert capo.shape == cap.shape and (capo == CAPS_OFF).all() and torch.isfinite(capo).all() and CAPS_OFF == 1e20
    assert off.to_json()["caps_off"] is True and "caps_off" not in spec.to_json()
    # the tables, masks, observation and reward are the default's: only the cap differs
    assert sizes(off) == sizes(spec) and co.obs_dim == c.obs_dim
    raw = stored_batch(c, 5)
    assert torch.equal(co.action_mask(raw), c.action_mask(raw)) and torch.equal(co.encode(raw, co.init_state(raw)), c.encode(raw, c.init_state(raw)))
    assert (off.cap_base == spec.cap_base).all()  # the static table stays; the bridge mod must read the flag (docs/MACRO_SPEC.md 10.7)


# ------------------------------------------------------------------------------------------------------------------ CONNECT
@pytest.fixture(scope="module")
def bespec(spec):
    return MacroSpec(spec.gd, logistics="belts")


@pytest.fixture(scope="module")
def becodec(bespec):
    return MacroCodec(bespec)


def test_connect_targets_are_what_some_machine_consumes(spec, bespec):
    gd, s = spec.gd, bespec
    consumed = set()
    for k in s.kinds:
        if k.role in ("crafter", "silo"):
            consumed |= set(gd.recipes[k.recipe].ingredients)
        elif k.role == "lab":
            consumed |= set(gd.lab_inputs)
    consumed &= set(s.items)  # (the lab takes packs that the vocabulary does not hold: military, space)
    assert consumed <= set(s.connect_items) and set(s.connect_items[:-1]) <= consumed | {"water", "coal", "solid-fuel", "wood"}  # + boilers' water and fuel
    assert s.connect_items == tuple(i for i in s.items if i in s.connect_items) + (POWER_TARGET,)  # item order, then power
    assert "water" in s.connect_items and "automation-science-pack" in s.connect_items and "iron-plate" in s.connect_items
    # the movers: belts for solids, pipes for fluids, small poles for power
    for i, name in enumerate(s.connect_items):
        want = BILL_ITEMS["pole"] if name == POWER_TARGET else BILL_ITEMS["pipe"] if gd.items[name].is_fluid else BILL_ITEMS["belt"]
        assert s.items[s.connect_mover[i]] == want
    assert MacroSpec(spec.gd, logistics="inserters").connect_items == ()


def test_the_connect_mask_needs_a_route_and_the_pieces(bespec, becodec):
    s, c = bespec, becodec
    j = s.connect_items.index("iron-plate")
    a, w = s.connect_slice.start + j, s.connect_slice.start + s.connect_items.index("water")
    raw = with_stock(c)
    assert not c.action_mask(raw)[0, s.connect_slice].any()  # not reported (the default of every backend today): CONNECT is never offered
    raw.connect_ok = torch.zeros(1, len(s.connect_items), dtype=torch.bool)
    raw.connect_need = torch.zeros(1, len(s.connect_items))
    raw.connect_ok[0, j], raw.connect_need[0, j] = True, 6.0
    assert not c.action_mask(raw)[0, a]  # a route, and no belt and no material
    raw.stock[0, s.item_index["transport-belt"]] = 6
    assert c.action_mask(raw)[0, a] and not c.action_mask(raw)[0, w]  # exactly that target
    raw.stock[0, s.item_index["transport-belt"]] = 5
    assert not c.action_mask(raw)[0, a]  # one belt short
    raw.stock[0, s.item_index["iron-plate"]] = 30  # a hand craft makes two belts from a plate and a gear (3 plates)
    assert c.action_mask(raw)[0, a]
    raw.connect_need[0, j] = 1000.0
    assert not c.action_mask(raw)[0, a]  # more than 30 plates can make
    raw.stock[0, s.item_index["transport-belt"]] = 1000
    assert c.action_mask(raw)[0, a]
    raw.connect_ok[0, j] = False
    assert not c.action_mask(raw)[0, a]  # the pieces are there and there is no route
    raw.connect_ok = torch.zeros(1, 3, dtype=torch.bool)  # a field of a wrong size is named
    with pytest.raises(ValueError, match="connect_ok has 3 entries"):
        c.action_mask(raw)
    # CONNECT touches no other part of the mask
    r2 = with_stock(c, stone_furnace=1)
    base = c.action_mask(r2)
    r2.connect_ok = torch.ones(1, len(s.connect_items), dtype=torch.bool)
    r2.connect_need = torch.ones(1, len(s.connect_items))
    r2.stock[0, s.item_index["transport-belt"]] = 5
    assert torch.equal(base[:, :s.connect_slice.start], c.action_mask(r2)[:, :s.connect_slice.start])


def test_the_power_connect_uses_poles(bespec, becodec):
    s, c = bespec, becodec
    p = s.connect_items.index(POWER_TARGET)
    raw = with_stock(c)
    raw.connect_ok = torch.zeros(1, len(s.connect_items), dtype=torch.bool)
    raw.connect_need = torch.zeros(1, len(s.connect_items))
    raw.connect_ok[0, p], raw.connect_need[0, p] = True, 12.0
    assert not c.action_mask(raw)[0, s.connect_slice.start + p]
    raw.stock[0, s.item_index["small-electric-pole"]] = 12
    assert c.action_mask(raw)[0, s.connect_slice.start + p]


# -------------------------------------------------------------------------------------------------------------------- cliffs
def capsule_chain(gd):
    """The capsule's recipe chain from the game's data alone, as far as it is forced: an item with ONE recipe that makes it brings that
    recipe and its ingredients; an item with several (an alternative such as coal liquefaction) is left to `choices`, the producers
    of which at least one must be available.  -> (items, mandatory recipes, {item: producing recipes})."""
    items, recipes, choices, todo = set(), set(), {}, [CLIFF_ITEM]
    raw = {p for r in gd.resources.values() for p in r.products} | {"water", "wood"}
    while todo:
        item = todo.pop()
        if item in items or item in raw:
            continue
        items.add(item)
        prods = [r for r in gd.recipes_producing(item) if not r.hidden and r.subgroup not in ("fill-barrel", "empty-barrel")]
        if len(prods) == 1:
            recipes.add(prods[0].name)
            todo.extend(prods[0].ingredients)
        else:
            choices[item] = [r.name for r in prods]
    return items, recipes, choices


def test_landfill_adds_the_item_and_its_technology_and_a_build_waits_for_the_landfill_of_its_line(spec):
    """``MacroSpec(landfill=True)`` (issue 36, docs/MACRO_SPEC.md 10.10): the tile item with its recipe and technology from the game data, one
    observation feature per kind, and one mask clause: a BUILD whose pole line crosses water is legal when the landfill is in stock."""
    from factorio_rl.spec import LANDFILL_ITEM
    sp = MacroSpec(spec.gd, landfill=True)
    assert [i for i in sp.items if i not in spec.items] == [LANDFILL_ITEM] == ["landfill"]
    assert [t for t in sp.techs if t not in spec.techs] == ["landfill"] and [h for h in sp.hand if h not in spec.hand] == ["landfill"]
    assert [k.name for k in sp.kinds if k.name not in spec.kind_index] == ["assembling-machine-1:landfill", "assembling-machine-2:landfill"]
    assert spec.gd.recipes["landfill"].ingredients == {"stone": 50.0}  # what a tile costs (the range of SimConfig.oil_fill_tiles, 1 to 15, is 50 to 750 stone)
    assert MacroSpec(spec.gd).fingerprint == spec.fingerprint == "55897a13be6c" and "landfill" not in spec.to_json() and "landfill_item" not in spec.to_json()
    assert sp.to_json()["landfill"] is True and sp.to_json()["landfill_item"] == "landfill"
    for kw in (dict(builder_jobs=True), dict(logistics="inserters"), dict(logistics="belts")):  # the charge is the flat BUILD's
        with pytest.raises(ValueError, match="landfill"):
            MacroSpec(spec.gd, landfill=True, **kw)
    assert MacroSpec(spec.gd, landfill=True, defence=True, cliffs=True, caps_off=True, research_switch=True).landfill  # the others combine

    base, codec = MacroCodec(spec), MacroCodec(sp)
    assert codec.obs_dim == base.obs_dim + 3 + 4 * 2 + 3 + sp.n_kinds and base.fill_idx == -1 and codec.fill_idx == sp.item_index["landfill"]
    raw = codec.blank_raw(2)
    assert raw.landfill_need.shape == (2, 0) and raw.to("cpu").landfill_need.shape == (2, 0) and raw.index(torch.tensor([0])).landfill_need.shape == (1, 0)
    kp = sp.kind_index["pumpjack:crude-oil"]
    act = sp.encode_action("build", "pumpjack:crude-oil")
    raw.tech_done[:] = True
    raw.stock[:, sp.item_index["pumpjack"]] = 1
    raw.stock[:, sp.item_index["small-electric-pole"]] = 50
    state = codec.init_state(raw)
    assert codec.action_mask(raw)[:, act].all()  # a backend that reports no landfill_need: no placement needs any
    assert not codec.encode(raw, state)[:, -sp.n_kinds:].any()
    raw.landfill_need = torch.zeros(2, sp.n_kinds)
    raw.landfill_need[1, kp] = 5.0
    raw.stock[1, codec.fill_idx] = 4.0
    mask = codec.action_mask(raw)
    assert mask[0, act] and not mask[1, act]  # one tile short
    others = [sp.encode_action("build", k.name) for k in sp.kinds if k.index != kp]
    assert (mask[1, others] == mask[0, others]).all()  # the clause is the kind's own
    raw.stock[1, codec.fill_idx] = 5.0
    assert codec.action_mask(raw)[1, act]
    obs = codec.encode(raw, state)
    assert obs[1, -sp.n_kinds + kp] == pytest.approx(5.0 / 20.0) and obs[:, -sp.n_kinds:].sum() == pytest.approx(0.25)
    # the default codec does not read the field at all
    raw0 = base.blank_raw(1)
    raw0.landfill_need = torch.full((1, spec.n_kinds), 99.0)
    plain = base.blank_raw(1)
    assert torch.equal(base.action_mask(raw0), base.action_mask(plain)) and torch.equal(base.encode(raw0, base.init_state(raw0)), base.encode(plain, base.init_state(plain)))


def test_cliffs_pulls_the_technology_closure_of_the_capsule_from_the_game_data(spec):
    gd = spec.gd
    cl = MacroSpec(gd, cliffs=True)
    chain_items, chain_recipes, choices = capsule_chain(gd)
    assert {"explosives", "grenade", "barrel", CLIFF_ITEM} <= chain_items and {"explosives", "grenade", "barrel", CLIFF_ITEM} <= chain_recipes
    # the capsule's recipe, from the data: 10 explosives, a grenade and a barrel; it is not available from the start
    assert gd.recipes[CLIFF_ITEM].ingredients == {"explosives": 10.0, "grenade": 1.0, "barrel": 1.0} and not gd.recipes[CLIFF_ITEM].enabled
    # the technologies the chain needs: those that unlock a recipe of it that is not available from the start, and all their prerequisites
    unlockers = {t for r in chain_recipes if not gd.recipes[r].enabled for t, x in gd.techs.items() if r in x.unlocks}
    need_techs = set()
    for t in unlockers:
        need_techs |= set(gd.tech_closure(t))
    assert need_techs <= set(cl.techs), sorted(need_techs - set(cl.techs))
    assert chain_items <= set(cl.items), sorted(chain_items - set(cl.items))
    # every forced recipe of the chain is in the spec and available in it (enabled, or unlocked by a technology that is in it); of an item with
    # alternatives at least one is; and the vocabulary is closed: every ingredient of every recipe of the spec is an item of it
    avail = lambda r: r in cl.recipes and (gd.recipes[r].enabled or any(r in gd.techs[t].unlocks for t in cl.techs))
    assert all(avail(r) for r in chain_recipes) and all(any(avail(r) for r in rs) for rs in choices.values())
    assert all(set(gd.recipes[r].ingredients) <= set(cl.items) for r in cl.recipes)
    # what it adds over the default, computed from the data and then written out: four items and four technologies
    assert set(cl.items) - set(spec.items) == chain_items - set(spec.items) == {"explosives", "barrel", "grenade", CLIFF_ITEM}
    assert set(cl.techs) - set(spec.techs) == need_techs - set(spec.techs) == {"explosives", "cliff-explosives", "military", "military-2"}
    # the reading of the dump, verified against it: without `defence` the grenade comes with military-2, which needs military; the barrel's
    # recipe is unlocked by fluid-handling, a technology of the default spec already (its item is not in it)
    assert "grenade" in gd.techs["military-2"].unlocks and "military" in gd.techs["military-2"].prerequisites
    assert "barrel" in gd.techs["fluid-handling"].unlocks and "fluid-handling" in spec.techs and "barrel" not in spec.items
    assert "military" not in spec.techs and "grenade" not in spec.items  # the default has neither: they are `defence`'s
    assert {k.name for k in cl.kinds} - {k.name for k in spec.kinds} == {
        "assembling-machine-1:barrel", "assembling-machine-2:barrel", "assembling-machine-1:grenade", "assembling-machine-2:grenade",
        "assembling-machine-1:cliff-explosives", "assembling-machine-2:cliff-explosives", "chemical-plant:explosives"}
    assert sizes(cl) == (65, 123, 51, 39, 217)
    # with defence on, military and the grenade are there already, and the closure adds the rest
    d, cd = MacroSpec(gd, defence=True), MacroSpec(gd, defence=True, cliffs=True)
    assert set(cd.items) - set(d.items) == {"explosives", "barrel", CLIFF_ITEM} and set(cd.techs) - set(d.techs) == {"explosives", "cliff-explosives"}
    assert need_techs <= set(cd.techs) and chain_items <= set(cd.items)


def test_cliffs_off_leaves_the_vocabulary_unchanged(spec):
    off = MacroSpec(spec.gd, cliffs=False)
    assert off.fingerprint == "55897a13be6c" and off.items == spec.items and off.techs == spec.techs and off.recipes == spec.recipes
    assert [k.name for k in off.kinds] == [k.name for k in spec.kinds] and CLIFF_ITEM not in off.item_index
    on = MacroSpec(spec.gd, cliffs=True)
    assert on.fingerprint != off.fingerprint and CLIFF_ITEM in on.item_index and on.cliffs and not off.cliffs
    # the capsule is an ordinary hand craft once its ingredients are in stock
    c = MacroCodec(on)
    raw = c.blank_raw(1)
    raw.tech_done[:] = True
    raw.stock[:] = 0
    for n, a in (("explosives", 10), ("grenade", 1), ("barrel", 1)):
        raw.stock[0, on.item_index[n]] = a
    assert f"craft({CLIFF_ITEM})" in valid(on, c, raw)


# sha1[:16] of json.dumps(to_json(), sort_keys=True).  Until issue 18 these were the values of the spec at origin/Yunushans_Branch 150c3bf
# (the owner's three flags included), before slice N.  The pole stock cap of 200 (CAP_POLE, agreed by both owners on 2026-12-04) changes
# ``cap_base`` of the two pole items and nothing else of the JSON (``test_the_pole_cap_is_the_only_change_of_the_spec_json_since_origin``),
# so they were recorded again with it.
ORIGIN_JSON = {
    (): "40fa39fc20e616b7", (("defence", True),): "dbc864e41db604a7", (("research_switch", True),): "de85dae5063fec7b",
    (("defence", True), ("research_switch", True)): "f0b82e5c2e54ef95", (("logistics", "inserters"),): "63d59c864302def3",
    (("logistics", "inserters"), ("defence", True)): "a35353db06e16f19",
}
ORIGIN_JSON_CAP_50 = {  # the same with the poles at the cap of a placeable item: the origin's values
    (): "9185963e2d6ab3b5", (("defence", True),): "a927890194ce32fc", (("research_switch", True),): "c01bd7c2d91dd449",
    (("defence", True), ("research_switch", True)): "cc7740edb3b7b23a", (("logistics", "inserters"),): "ab4cae6f05ed0ab4",
    (("logistics", "inserters"), ("defence", True)): "86f1dfd09c0b68b7",
}


@pytest.mark.parametrize("kw", list(ORIGIN_JSON))
def test_to_json_of_specs_without_job_settings_is_byte_identical_to_origin(spec, kw):
    j = json.dumps(MacroSpec(spec.gd, **dict(kw)).to_json(), sort_keys=True)
    assert hashlib.sha1(j.encode()).hexdigest()[:16] == ORIGIN_JSON[kw]


@pytest.mark.parametrize("kw", list(ORIGIN_JSON))
def test_the_pole_cap_is_the_only_change_of_the_spec_json_since_origin(spec, kw, monkeypatch):
    """With CAP_POLE put back to the cap of a placeable item the spec's JSON is byte for byte the origin's, and with it the two pole
    items' caps are the only entries that differ (issue 18)."""
    from factorio_rl import spec as S
    new = MacroSpec(spec.gd, **dict(kw))
    monkeypatch.setattr(S, "CAP_POLE", S.CAP_PLACEABLE)
    old = MacroSpec(spec.gd, **dict(kw))
    assert hashlib.sha1(json.dumps(old.to_json(), sort_keys=True).encode()).hexdigest()[:16] == ORIGIN_JSON_CAP_50[kw]
    assert old.fingerprint == new.fingerprint  # a cap is no part of the fingerprint: checkpoints load as before
    differ = np.flatnonzero(new.cap_base != old.cap_base)
    assert [new.items[i] for i in differ] == [n for n in new.items if n in S.POLE_PRIORITY] and len(differ) == 2
    assert (new.cap_base[differ] == 200.0).all() and (old.cap_base[differ] == 50.0).all()
    a, b = new.to_json(), old.to_json()
    assert set(a) == set(b) and [k for k in a if a[k] != b[k]] == ["items"]  # (an item's entry holds its cap_base)


def test_to_json_new_keys_only_when_set(spec):
    base = set(spec.to_json())
    assert set(MacroSpec(spec.gd, remove=True, builder_jobs=True).to_json()) == base | {"remove", "builder_jobs"}
    assert set(MacroSpec(spec.gd, bill=True, builder_jobs=True).to_json()) == base | {"bill", "bill_items", "kind_bill", "builder_jobs"}
    assert "connect_items" in MacroSpec(spec.gd, logistics="belts").to_json() and "connect_items" not in spec.to_json()


def test_bill_items_are_guarded_by_prototype_type(spec, monkeypatch):
    from factorio_rl import spec as S
    S._check_bill_items(spec.gd)
    monkeypatch.setitem(S.BILL_ITEMS, "inserter", "transport-belt")  # a belt is not an inserter
    if S._prototype_names(spec.gd, "inserter") is not None:
        with pytest.raises(ValueError, match="not a inserter prototype"):
            S._check_bill_items(spec.gd)
    monkeypatch.setitem(S.BILL_ITEMS, "inserter", "no-such-item")
    with pytest.raises(ValueError, match="not a placeable item"):
        S._check_bill_items(spec.gd)
    monkeypatch.setitem(S.BILL_ITEMS, "inserter", "inserter")
    monkeypatch.setattr(S, "CONNECT_ALWAYS", ("iron-plate",))
    with pytest.raises(ValueError, match="not a fluid"):
        S._check_bill_items(spec.gd)

# ---------------------------------------------------------------------------------------------- the merge with the owner's mask-only flags (slice N)
JOBS_ALL = dict(remove=True, bill=True, builder_jobs=True)


def merged_state(codec, B, seed, p_lab=0.8, p_rocket=0.3):
    """A seeded random batch for every action family: labs, researches running or not, packs in stock, a ready rocket, a busy builder, and
    (with belts) routes and runs for CONNECT."""
    s = codec.spec
    g = torch.Generator().manual_seed(seed)
    raw = codec.blank_raw(B)
    raw.stock = (torch.rand(B, s.n_items, generator=g) < 0.7).float() * 60
    raw.tech_done = torch.rand(B, s.n_techs, generator=g) < 0.5
    raw.machines = (torch.rand(B, s.n_kinds, generator=g) < 0.4).float() * 2
    raw.machines[:, s.kind_index["lab"]] = (torch.rand(B, generator=g) < p_lab).float()
    raw.research_cur = torch.where(torch.rand(B, generator=g) < 0.5, -1, torch.randint(0, s.n_techs, (B,), generator=g))
    raw.stock[:, torch.as_tensor(s.science_idx)] = (torch.rand(B, len(s.science_idx), generator=g) < 0.6).float() * 10
    raw.site_ok = torch.rand(B, s.n_kinds, generator=g) < 0.6
    raw.mine_ok = torch.rand(B, *raw.mine_ok.shape[1:], generator=g) < 0.6
    raw.rocket_ready = torch.rand(B, generator=g) < p_rocket
    raw.builder_busy = (torch.rand(B, generator=g) < 0.5).float() * 30.0
    C = len(s.connect_items)
    if C:
        raw.connect_ok = torch.rand(B, C, generator=g) < 0.7
        raw.connect_need = torch.ones(B, C)
    return raw


def test_force_research_leaves_nothing_of_the_job_settings(spec):
    """While research is forced the RESEARCH actions are the only valid ones, REMOVE and CONNECT included in what is cleared, with the
    job settings on: forced rows hold research alone; without the force the same rows do offer REMOVE or CONNECT (the test would pass vacuously else)."""
    sp = MacroSpec(spec.gd, logistics="belts", force_research=True, **JOBS_ALL)
    free = MacroSpec(spec.gd, logistics="belts", **JOBS_ALL)
    codec, fcodec = MacroCodec(sp), MacroCodec(free)
    raw = merged_state(codec, 512, 3)
    fm, bm = codec.action_mask(raw), fcodec.action_mask(raw)
    sl = sp.research_slice
    needs = torch.as_tensor(sp.tech_packs)[torch.as_tensor(sp.research_techs)] > 0
    supplied = ~(needs.unsqueeze(0) & (raw.stock < 1).unsqueeze(1)).any(-1)
    labs = raw.machines[:, sp.lab_kinds].sum(-1) > 0
    can = fcodec.tech_available(raw.tech_done)[:, sp.research_techs]
    forced = (can & labs.unsqueeze(1) & supplied & (raw.research_cur < 0).unsqueeze(1)).any(1) & ~raw.rocket_ready
    assert 0 < int(forced.sum()) < 512
    extra = torch.cat([torch.arange(sp.remove_slice.start, sp.remove_slice.stop), torch.arange(sp.connect_slice.start, sp.connect_slice.stop)])
    assert bm[forced][:, extra].any()  # without the force these rows do offer a REMOVE or a CONNECT
    assert not fm[forced][:, extra].any() and not fm[forced][:, :sl.start].any() and not fm[forced][:, sl.stop:].any() and fm[forced][:, sl].any()
    assert torch.equal(fm[~forced & ~raw.rocket_ready], bm[~forced & ~raw.rocket_ready])  # every other row: the mask without the force


@pytest.mark.parametrize("logistics", [None, "belts"])
def test_no_combination_of_the_flags_leaves_an_empty_mask(spec, logistics):
    for fr in (False, True):
        for fl in (False, True):
            for cc in (False, True):
                for jobs in ({}, JOBS_ALL, dict(JOBS_ALL, caps_off=True, cliffs=True)):
                    sp = MacroSpec(spec.gd, logistics=logistics, force_research=fr, force_launch=fl, craft_cap=cc, **jobs)
                    codec = MacroCodec(sp)
                    for seed in range(3):
                        raw = merged_state(codec, 128, seed, p_lab=0.9 if seed else 0.0)
                        m = codec.action_mask(raw)
                        assert m.any(-1).all(), (fr, fl, cc, jobs, logistics, seed)
                        busy = raw.builder_busy > 0
                        assert busy.any()
                        if not (fr or fl):  # a forced row holds RESEARCH or LAUNCH alone; every other row, a busy builder included, still waits
                            assert (m[busy][:, sp.A_WAIT]).all()


def test_mask_order_craft_cap_then_bill_then_job_clauses_then_the_forced_rules(spec):
    """The merged action_mask applies the owner's craft_cap to the craft slice, the bill to the build slice, then REMOVE / CONNECT / the builder, then
    force_research and force_launch last (they clear what the clauses before them set)."""
    both = MacroSpec(spec.gd, craft_cap=True, bill=True, builder_jobs=True)
    cc, bi = MacroSpec(spec.gd, craft_cap=True), MacroSpec(spec.gd, bill=True, builder_jobs=True)
    codec = MacroCodec(both)
    raw = merged_state(codec, 256, 5)
    raw.stock[:, :] = 5000.0  # far above every cap: craft_cap bites
    m, mc, mb = codec.action_mask(raw), MacroCodec(cc).action_mask(raw), MacroCodec(bi).action_mask(raw)
    assert torch.equal(m[:, both.craft_slice], mc[:, both.craft_slice]) and torch.equal(m[:, both.build_slice], mb[:, both.build_slice])
    assert not torch.equal(mc[:, both.craft_slice], MacroCodec(spec).action_mask(raw)[:, both.craft_slice])  # the flag did something
    fl = MacroSpec(spec.gd, logistics="belts", force_launch=True, force_research=True, **JOBS_ALL)
    fcodec = MacroCodec(fl)
    raw = merged_state(fcodec, 256, 6)
    fm = fcodec.action_mask(raw)
    ready = raw.rocket_ready & ~raw.launched
    assert ready.any() and fm[ready].sum(-1).eq(1).all() and fm[ready][:, fl.A_LAUNCH].all()  # a ready rocket: LAUNCH alone


def test_craft_cap_does_nothing_under_caps_off(spec):
    on = MacroSpec(spec.gd, craft_cap=True, caps_off=True)
    off = MacroSpec(spec.gd, caps_off=True)
    capped = MacroSpec(spec.gd, craft_cap=True)
    raw = merged_state(MacroCodec(on), 256, 8)
    raw.stock[:, :] = 5000.0
    assert torch.equal(MacroCodec(on).action_mask(raw), MacroCodec(off).action_mask(raw))
    assert not torch.equal(MacroCodec(capped).action_mask(raw), MacroCodec(spec).action_mask(raw))  # with the cap it would have bitten
    assert on.fingerprint != off.fingerprint != capped.fingerprint


def test_base_of_forced_passes_the_job_settings_through(spec, tmp_path):
    """A checkpoint of the base spec (same job settings, fewer of the owner's mask-only flags) is recognised: a resume with remove / bill /
    builder_jobs / cliffs / caps_off plus force flags is not refused for the settings."""
    from types import SimpleNamespace

    from factorio_rl.train_macro import _base_of_forced

    for jobs in (dict(remove=True, builder_jobs=True), dict(bill=True, builder_jobs=True), dict(cliffs=True, caps_off=True)):
        sp = MacroSpec(spec.gd, force_research=True, force_launch=True, **jobs)
        env = SimpleNamespace(spec=sp)
        ck = tmp_path / "base.pt"
        torch.save({"spec_fingerprint": MacroSpec(spec.gd, force_research=True, **jobs).fingerprint}, ck)
        assert _base_of_forced(env, ck) is True
        torch.save({"spec_fingerprint": MacroSpec(spec.gd, force_research=True).fingerprint}, ck)  # the base WITHOUT the settings: another MDP
        assert _base_of_forced(env, ck) is False


def test_build_env_refuses_craft_ticks_zero_like_the_spec_does():
    import torch
    from factorio_rl import train_macro
    with pytest.raises(ValueError, match="craft_ticks"):
        train_macro.build_env({"backend": "sim", "num_envs": 2, "craft_ticks": 0}, 2, torch.device("cpu"), 0)
    env = train_macro.build_env({"backend": "sim", "num_envs": 2, "craft_ticks": 90}, 2, torch.device("cpu"), 0)
    assert env.spec.craft_ticks == 90
