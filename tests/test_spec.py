"""The macro-MDP contract: vocabularies, masks, hand-crafting planner, rewards, encoding."""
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
