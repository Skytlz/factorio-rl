"""The macro-MDP contract: vocabularies, masks, hand-crafting planner, rewards, encoding."""
import hashlib
import json

import numpy as np
import pytest
import torch

from factorio_rl.spec import CRAFT_QUEUE_MAX, MacroCodec, MacroSpec, START_ITEMS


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
