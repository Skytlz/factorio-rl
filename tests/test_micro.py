"""The skill-level ("micro") environment, tested against the real game.

Offline tests (encoding, geometry, the timing formula, the oracle's planning) need only the
cached prototype dump; everything marked ``factorio`` starts headless servers with the
``factorio_rl_micro`` mod (instance ids 40-47; the whole file takes about 20 seconds).
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from factorio_rl.envs.micro_env import (
    LEVELS, ORE_LEVELS, MicroConfig, MicroSpec, MicroVecEnv, ScriptedOracle, expected_plates, random_valid_actions,
    rotate, run_policy, sample_patches, summarize, task_numbers,
)

factorio = pytest.mark.factorio
D, F, I, C = "burner-mining-drill", "stone-furnace", "burner-inserter", "wooden-chest"
WINDOW = 3600
FULL = 14  # plates of one drill -> furnace line in a 3600-tick window (measured; see docs/MICRO.md)


# ============================================================================== offline
def test_spec_encoding_roundtrip():
    for level, (n_actions, planes) in {1: (721, 11), 2: (721, 11), 3: (1441, 16)}.items():
        spec = MicroSpec(level)
        assert spec.n_actions == n_actions and spec.obs_shape == (planes, 12, 12) and spec.obs_dim == planes * 144
        assert spec.placement_steps == sum(c for _, c in LEVELS[level])
        seen = set()
        for a in range(spec.n_actions - 1):
            k, x, y, d = spec.decode_action(a)
            assert spec.encode_action(k, x, y, d) == a and spec.encode_action(spec.types[k], x, y, d) == a
            seen.add((k, d))
        assert seen == set(spec.channels) and spec.decode_action(spec.A_DONE) is None
        assert spec.describe_action(spec.A_DONE) == "done" and "facing east" in spec.describe_action(spec.encode_action(D, 3, 4, 1))
        with pytest.raises(ValueError):
            spec.encode_action(F, 0, 0, 1)  # a furnace has no direction
    assert MicroSpec(1).fingerprint == MicroSpec(2, placement_steps=2, inventory=LEVELS[1]).fingerprint
    assert MicroSpec(1).fingerprint != MicroSpec(2).fingerprint != MicroSpec(3).fingerprint


def test_geometry_comes_from_the_prototypes():
    spec = MicroSpec(3)
    g = spec.geometry
    assert (g[D]["w"], g[D]["h"], g[D]["dirs"]) == (2, 2, 4) and (g[F]["w"], g[F]["h"], g[F]["dirs"]) == (2, 2, 1)
    assert (g[I]["w"], g[I]["dirs"]) == (1, 4) and (g[C]["w"], g[C]["dirs"]) == (1, 1)
    assert g[D]["radius"] < 1.0  # a burner drill mines only the four tiles it stands on
    assert rotate((1.0, 0.0), 1) == (0.0, 1.0) and rotate((0.0, -1.0), 2) == (0.0, 1.0)
    # drill anchored at (4, 4): the drop tile lies just outside its footprint, one per direction
    kd, ki = spec.type_index(D), spec.type_index(I)
    assert [spec.drop_tile(kd, 4, 4, d) for d in range(4)] == [(4, 3), (6, 4), (5, 6), (3, 5)]
    # an inserter picks up one tile "ahead" of its direction and drops one tile behind it
    assert [spec.pickup_tile(ki, 5, 5, d) for d in range(4)] == [(5, 4), (6, 5), (5, 6), (4, 5)]
    assert [spec.drop_tile(ki, 5, 5, d) for d in range(4)] == [(5, 6), (4, 5), (5, 4), (6, 5)]
    assert spec.drop_tile(spec.type_index(F), 0, 0, 0) is None


def test_expected_plates_formula():
    n = task_numbers()
    assert (n["mining_ticks"], n["smelting_ticks"]) == (240, 192)  # 0.25 ore/s, 3.2 s per plate
    assert [expected_plates(t) for t in (0, 436, 437, 675, 676, 916, 3555, 3556, 3600)] == [0, 0, 1, 1, 2, 3, 13, 14, 14]
    assert expected_plates(3600, pairs=2) == 28
    assert [expected_plates(t, via_inserter=True) for t in (475, 476, 714, 715, 3594, 3595, 3600)] == [0, 1, 1, 2, 13, 14, 14]


def test_patches_are_random_and_never_empty():
    rng = np.random.default_rng(0)
    p = sample_patches(rng, 500, 12)
    assert p.shape == (500, 12, 12) and p.dtype == np.uint8 and p.max() <= ORE_LEVELS
    tiles = (p > 0).sum((1, 2))
    assert tiles.min() >= 1 and tiles.max() <= 40 and 6 <= tiles.mean() <= 20
    assert len({a.tobytes() for a in p}) > 490  # practically all different
    cy = np.array([np.nonzero(a)[0].mean() for a in p])
    assert cy.min() < 2.5 and cy.max() > 9.5  # patches reach every part of the arena
    assert np.array_equal(sample_patches(np.random.default_rng(7), 5, 12), sample_patches(np.random.default_rng(7), 5, 12))


def _fake_planes(spec, ore, placed=()):
    """Observation planes as the env would produce them for ``placed`` = [(entity, x, y, d), ...]."""
    planes = np.zeros(spec.obs_shape, np.float32)
    planes[spec.C_ORE] = ore / ORE_LEVELS
    inv = spec.counts.copy()
    for name, x, y, d in placed:
        k = spec.type_index(name)
        w, h = spec.footprint[k]
        planes[spec.C_OCC + k, y:y + h, x:x + w] = 1
        if spec.n_dirs[k] > 1:
            planes[spec.C_DIR + d, y:y + h, x:x + w] = 1
        inv[k] -= 1
    planes[spec.C_INV:spec.C_INV + spec.n_types] = (inv / spec.counts)[:, None, None]
    return planes


def test_oracle_plans_whole_chains_offline():
    ore = np.zeros((12, 12), np.uint8)
    ore[4:6, 4:6] = 9
    # levels 1 and 3 own one drill; in level 2 two drills fit on a 2x2 patch (one corner tile each)
    for level, chains in ((1, 1), (2, 2), (3, 1)):
        spec = MicroSpec(level)
        oracle = ScriptedOracle(spec)
        placed, planes = [], _fake_planes(spec, ore)
        for _ in range(spec.placement_steps):
            a = oracle.act_one(planes, np.ones(spec.n_actions, bool))
            if a == spec.A_DONE:
                break
            k, x, y, d = spec.decode_action(a)
            placed.append((spec.types[k], x, y, d))
            planes = _fake_planes(spec, ore, placed)
        assert oracle.chains(oracle.parse(planes)) == chains, (level, placed)
        assert len(placed) == spec.placement_steps
        if chains == 1:
            assert placed[0] == (D, 4, 4, 0)  # the richest site: the drill covers the whole patch
    # level 2 with room for two drills: both chains are built, each with its own furnace
    ore[4:6, 6:8] = 5
    spec = MicroSpec(2)
    oracle = ScriptedOracle(spec)
    plan = oracle.plan(_fake_planes(spec, ore))
    assert len(plan) == 4 and [spec.types[spec.decode_action(a)[0]] for a in plan] == [D, F, D, F]
    # a patch squeezed into a corner (or a single ore tile) admits one drill only: the oracle
    # settles for one chain instead of giving up
    corner, single = np.zeros((12, 12), np.uint8), np.zeros((12, 12), np.uint8)
    corner[0:2, 0:2] = 9
    single[7, 3] = 1
    for patch in (corner, single):
        plan = oracle.plan(_fake_planes(spec, patch))
        assert [spec.types[spec.decode_action(a)[0]] for a in plan] == [D, F]
    # nothing to mine: nothing to do
    assert oracle.act_one(_fake_planes(spec, np.zeros((12, 12), np.uint8)), np.ones(spec.n_actions, bool)) == spec.A_DONE
    # a drill already placed (on ore, facing east): the next step is a furnace on its drop tile (6, 4)
    a = oracle.act_one(_fake_planes(MicroSpec(1), ore, [(D, 4, 4, 1)]), np.ones(721, bool))
    k, x, y, _ = MicroSpec(1).decode_action(a)
    assert MicroSpec(1).types[k] == F and x <= 6 < x + 2 and y <= 4 < y + 2


def test_grid_policy_of_the_training_script_obeys_the_mask():
    """The convolutional actor-critic of scripts/micro_train.py is a valid network for the project's trainer."""
    agent_model = pytest.importorskip("factorio_rl.agent.model")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    try:
        from micro_train import GridActorCritic
    finally:
        sys.path.pop(0)
    spec = MicroSpec(3)
    torch.manual_seed(0)
    model = GridActorCritic(spec.obs_shape, spec.n_actions)
    agent_model.check_model(model)
    obs = torch.rand(9, spec.obs_dim)
    mask = torch.rand(9, spec.n_actions) > 0.97
    mask[:, spec.A_DONE] = True
    mask[0] = False
    mask[0, 5] = True  # a single valid action must be chosen with certainty
    action, log_prob, value = model.act(obs, mask)
    assert action.shape == log_prob.shape == value.shape == (9,) and mask.gather(1, action[:, None]).all()
    assert action[0] == 5 and log_prob[0].abs() < 1e-6
    assert mask.gather(1, model.act(obs, mask, deterministic=True)[0][:, None]).all()
    lp, entropy, v = model.evaluate_actions(obs, mask, action)
    assert torch.allclose(lp, log_prob, atol=1e-5) and torch.allclose(v, value, atol=1e-5) and (entropy >= 0).all() and entropy[0] < 1e-6
    # the initial policy is (nearly) uniform over the valid actions
    assert torch.allclose(entropy[1:], mask[1:].sum(1).float().log(), atol=0.05)
    before = model.value(obs)
    model.scale_value_head(3.0)
    assert torch.allclose(model.value(obs), 3.0 * before, atol=1e-5)
    clone = GridActorCritic(**model.config_dict())
    clone.load_state_dict(model.state_dict())
    assert torch.equal(clone.logits(obs), model.logits(obs))


def test_config_validation():
    with pytest.raises(ValueError):
        MicroVecEnv(MicroConfig(instance_ids=()))
    with pytest.raises(ValueError):
        MicroVecEnv(MicroConfig(arena_size=17))
    with pytest.raises(ValueError):
        MicroVecEnv(MicroConfig(eval_ticks=20000))  # a 40-ore tile would run dry


# ============================================================================== real game
@pytest.fixture(scope="module")
def env1():
    with MicroVecEnv(level=1, arenas_per_instance=16, instance_ids=(40,), seed=0) as env:
        yield env


@pytest.fixture(scope="module")
def env2():
    with MicroVecEnv(level=2, arenas_per_instance=16, instance_ids=(41,), seed=0) as env:
        yield env


@pytest.fixture(scope="module")
def env3():
    with MicroVecEnv(level=3, arenas_per_instance=8, instance_ids=(42,), seed=0) as env:
        yield env


def play(env, ore, layouts):
    """Reset with the given ore and build ``layouts[i]`` = [(entity, x, y, direction), ...] in
    arena ``i`` (then ``done``).  -> (rewards [T, N], info of the last step, records per step)."""
    spec, N = env.spec, env.num_envs
    obs, mask = env.reset(ore_levels=ore)
    rewards, records = [], []
    for t in range(env.placement_steps):
        a = [spec.encode_action(*lay[t]) if t < len(lay) else spec.A_DONE for lay in layouts]
        act = torch.tensor(a + [spec.A_DONE] * (N - len(a)))
        assert mask[torch.arange(N), act].all(), "a layout uses a placement the mask forbids"
        obs, mask, r, done, info = env.step(act)
        rewards.append(r)
        records.append(env.last_records.copy())
        assert bool(done.all()) == (t == env.placement_steps - 1)
    return torch.stack(rewards), info, records


def patch_ore():
    ore = np.zeros((12, 12), np.uint8)
    ore[4:6, 4:6] = 10  # under a drill anchored at (4, 4)
    return ore


@factorio
def test_interface(env1):
    env, spec = env1, env1.spec
    assert (env.num_envs, env.obs_dim, env.obs_shape, env.n_actions) == (16, 11 * 144, (11, 12, 12), 721)
    assert env.device == torch.device("cpu") and env.placement_steps == 2
    info = env.game_info[0]
    assert info["version"].startswith("2.") and info["n"] == 16 and [t["name"] for t in info["types"]] == [D, F]
    # replies above 4 kB must not stall for 40 ms each (delayed ACK; fixed in RconClient): the
    # reset reply of 16 arenas is 1.5 kB, so ask for a big one directly
    inst = env._instances[0]
    took = []
    for _ in range(5):
        t0 = time.perf_counter()
        assert len(inst.lua("rcon.print(string.rep('x', 30000))").rstrip()) == 30000
        took.append(time.perf_counter() - t0)
    assert sorted(took)[2] < 0.02, f"large RCON replies are slow again: {took}"
    obs, mask = env.reset()
    assert obs.shape == (16, env.obs_dim) and obs.dtype == torch.float32 and mask.shape == (16, 721) and mask.dtype == torch.bool
    planes = spec.unflatten(obs)
    assert planes.shape == (16, 11, 12, 12) and (planes[:, spec.C_TIME] == 1).all() and (planes[:, spec.C_INV:spec.C_INV + 2] == 1).all()
    assert planes[:, spec.C_OCC:spec.C_DROP + 1].sum() == 0 and (planes[:, spec.C_ORE].flatten(1).max(1).values > 0).all()
    # 2x2 entities: 11 x 11 anchors per channel, 5 channels, plus done
    assert (mask.sum(1) == 5 * 121 + 1).all() and mask[:, spec.A_DONE].all()
    assert not mask[:, spec.encode_action(F, 11, 0)].any() and not mask[:, spec.encode_action(D, 0, 11, 2)].any()
    secs = env.action_seconds(torch.zeros(16, dtype=torch.long))
    assert secs.shape == (16,) and secs.dtype == torch.float32 and (secs == 1).all()

    status = env.server_status()[0]
    tick0 = status["tick"]
    assert status["tick_paused"] is True and status["speed"] == env.cfg.idle_speed and status["n"] == 16
    a = random_valid_actions(mask, torch.Generator().manual_seed(0))
    obs, mask, r, done, info = env.step(a)
    assert env.server_status()[0]["tick"] == tick0  # placing happens while the game stands still
    assert r.shape == (16,) and r.dtype == torch.float32 and (r == 0).all() and not done.any()
    assert not info["terminated"].any() and not info["truncated"].any() and info["episodes"] == [] and "final_obs" not in info
    assert (spec.unflatten(obs)[:, spec.C_TIME] == 0.5).all() and env.steps_left == 1
    obs, mask, r, done, info = env.step(torch.full((16,), spec.A_DONE))
    assert done.all() and info["terminated"].all() and not info["truncated"].any()
    status = env.server_status()[0]
    assert status["tick"] - tick0 == env.cfg.eval_ticks == WINDOW  # the evaluation window, to the tick
    assert status["tick_paused"] is True and status["speed"] == env.cfg.idle_speed
    assert info["final_obs"].shape == obs.shape and len(info["episodes"]) == 16
    ep = info["episodes"][3]
    assert {"env", "return", "length", "plates", "smelted", "stored", "placed", "drills_on_ore", "invalid"} <= set(ep)
    assert ep["env"] == 3 and ep["length"] == 2 and ep["return"] == pytest.approx(0.1 * ep["plates"])
    assert set(info["terms"]) == {"plates", "shaping"} and torch.allclose(info["terms"]["plates"], r)
    # automatic reset: a fresh episode with a new patch, nothing placed
    planes = spec.unflatten(obs)
    assert (planes[:, spec.C_TIME] == 1).all() and planes[:, spec.C_OCC:spec.C_DROP + 1].sum() == 0
    assert (spec.unflatten(info["final_obs"])[:, spec.C_TIME] == 0).all()
    assert (mask.sum(1) == 606).all()


@factorio
def test_oracle_level1_reaches_the_expected_plates(env1):
    oracle = ScriptedOracle(env1.spec)
    eps = run_policy(env1, oracle.act, 64, seed=11)
    plates = np.array([e["plates"] for e in eps])
    assert expected_plates(WINDOW) == FULL
    assert (plates > 0).all() and (plates == FULL).all()  # deterministic physics: exactly the expected count
    assert all(e["placed"] == 2 and e["drills_on_ore"] == 1 and e["invalid"] == 0 for e in eps)
    assert all(e["return"] == pytest.approx(0.1 * e["plates"]) for e in eps)
    s = summarize(eps, full=FULL)
    assert s["full_rate"] == 1.0 and s["any_rate"] == 1.0


@factorio
def test_only_correct_layouts_produce(env1):
    """The reward is decided by the real mechanics: ore under the drill AND a furnace on the drop tile."""
    layouts = [
        [(D, 4, 4, 0), (F, 4, 2, 0)],  # 0  drill facing north, furnace on its drop tile (4, 3)
        [(D, 4, 4, 1), (F, 6, 4, 0)],  # 1  east
        [(D, 4, 4, 2), (F, 4, 6, 0)],  # 2  south (drop tile (5, 6))
        [(D, 4, 4, 3), (F, 2, 4, 0)],  # 3  west (drop tile (3, 5))
        [(D, 4, 4, 0), (F, 3, 2, 0)],  # 4  north, the other furnace anchor that covers (4, 3)
        [(D, 0, 8, 0), (F, 0, 6, 0)],  # 5  drill NOT on ore, furnace on its drop tile
        [(D, 4, 4, 0), (F, 8, 8, 0)],  # 6  drill on ore, furnace somewhere else
        [(D, 4, 4, 1), (F, 4, 2, 0)],  # 7  drill faces east, furnace to the north
        [(D, 4, 4, 0), (F, 5, 2, 0)],  # 8  furnace touches the drill but misses the drop tile (4, 3)
        [(D, 4, 4, 0)],                # 9  drill only
        [(F, 4, 2, 0)],                # 10 furnace only
        [],                            # 11 nothing
        [(D, 3, 3, 0), (F, 3, 1, 0)],  # 12 a single ore tile under the drill is enough
    ]
    rewards, info, _ = play(env1, patch_ore(), layouts)
    plates = [e["plates"] for e in info["episodes"]]
    assert plates[:5] == [FULL] * 5 and plates[5:12] == [0] * 7 and plates[12] == FULL and plates[13:] == [0] * 3
    assert rewards[0].sum() == 0 and torch.allclose(rewards[1], torch.tensor(plates, dtype=torch.float32) * 0.1)
    eps = info["episodes"]
    assert [e["drills_on_ore"] for e in eps[:13]] == [1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1]
    assert [e["placed"] for e in eps[:13]] == [2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 0, 2]


@factorio
def test_game_state_matches_observation(env2):
    """What the planes claim is what the game holds: ore, entities, directions, drop tiles, fuel."""
    env, spec = env2, env2.spec
    oracle = ScriptedOracle(spec)
    gen = torch.Generator().manual_seed(5)
    obs, mask = env.reset(seed=3)
    for t in range(3):  # three of the four placements; half the arenas play randomly
        a = oracle.act(obs, mask)
        a[::2] = random_valid_actions(mask, gen)[::2]
        obs, mask, *_ = env.step(a)
    planes = spec.unflatten(obs).numpy()
    truth = env.ground_truth()
    assert len(truth) == env.num_envs
    n_entities = 0
    for i, arena in enumerate(truth):
        ore = np.zeros((12, 12))
        occ = np.zeros((spec.n_types, 12, 12))
        dirs = np.zeros((4, 12, 12))
        drop = np.zeros((12, 12))
        for e in arena["entities"]:
            if e["type"] == "resource":
                assert e["name"] == "iron-ore"
                ore[math.floor(e["y"]), math.floor(e["x"])] = e["amount"] / (ORE_LEVELS * env.cfg.ore_unit)
                continue
            n_entities += 1
            k = spec.type_index(e["name"])
            x0, y0, x1, y1 = (math.floor(e["box"][0]), math.floor(e["box"][1]), math.ceil(e["box"][2]), math.ceil(e["box"][3]))
            assert (x1 - x0, y1 - y0) == spec.footprint[k]
            occ[k, y0:y1, x0:x1] = 1
            assert e["fuel"] == env.fuel_count  # pre-fuelled; the game is paused, nothing burnt yet
            if e["type"] == "mining-drill":
                dirs[e["direction"], y0:y1, x0:x1] = 1
                tile = (math.floor(e["drop"][0]), math.floor(e["drop"][1]))
                assert tile == spec.drop_tile(k, x0, y0, e["direction"])  # prototype geometry == the game's answer
                if 0 <= tile[0] < 12 and 0 <= tile[1] < 12:
                    drop[tile[1], tile[0]] = 1
        assert np.allclose(planes[i, spec.C_ORE], ore, atol=1e-6)
        assert np.array_equal(planes[i, spec.C_OCC:spec.C_OCC + spec.n_types], occ)
        assert np.array_equal(planes[i, spec.C_DIR:spec.C_DIR + 4], dirs)
        assert np.array_equal(planes[i, spec.C_DROP], drop)
        assert arena["inv"] == [int(v) for v in np.rint(planes[i, spec.C_INV:spec.C_INV + 2, 0, 0] * spec.counts)]
    assert n_entities >= 3 * env.num_envs - 8  # (a random 'done' is possible but rare)
    env.step(torch.full((env.num_envs,), spec.A_DONE))  # finish the episode


@factorio
def test_masks_agree_with_can_place_entity(env2, env3):
    """The incrementally maintained mask equals a fresh can_place_entity call for EVERY action
    (type x direction x anchor) at every step, and masked-valid placements really succeed."""
    for env, episodes in ((env2, 3), (env3, 3)):
        spec = env.spec
        gen = torch.Generator().manual_seed(1)
        obs, mask = env.reset(seed=9)
        compared = 0
        for ep in range(episodes):
            for t in range(env.placement_steps):
                brute = env.brute_force_mask()
                assert np.array_equal(brute, mask.numpy()), f"mask differs from the game at episode {ep} step {t}"
                compared += brute.size
                a = random_valid_actions(mask, gen)
                if t == 1:
                    a[:2] = spec.A_DONE  # 'done' locks the arena: only 'done' stays valid
                obs, mask, _, _, info = env.step(a)
                placed = env.last_records[:, 0] == 0
                assert np.array_equal(placed, a.numpy() != spec.A_DONE)  # the game built every masked-valid placement
                if t == 1 and env.placement_steps > 2:
                    assert (mask[:2].sum(1) == 1).all() and mask[:2, spec.A_DONE].all()
        assert compared >= 100_000
    # an occupied tile blocks every type; freshly placed entities shrink the mask
    spec = env2.spec
    obs, mask = env2.reset(ore_levels=patch_ore())
    a = torch.full((16,), spec.encode_action(D, 4, 4, 0))
    obs, mask, *_ = env2.step(a)
    for name in (D, F):
        for d in range(spec.n_dirs[spec.type_index(name)]):
            for x, y, ok in ((3, 3, False), (4, 4, False), (5, 5, False), (6, 4, True), (2, 4, True), (4, 6, True), (3, 2, True)):
                assert bool(mask[0, spec.encode_action(name, x, y, d)]) is ok, (name, x, y, d)
    for _ in range(3):
        env2.step(torch.full((16,), spec.A_DONE))


@factorio
def test_invalid_actions_never_reach_the_game(env1):
    spec = env1.spec
    obs, mask = env1.reset(ore_levels=patch_ore())
    a = torch.full((16,), spec.encode_action(D, 4, 4, 0))
    obs, mask, *_ = env1.step(a)
    bad = spec.encode_action(F, 4, 4)  # on top of the drill
    assert not mask[:, bad].any()
    act = torch.full((16,), spec.encode_action(F, 4, 2))
    act[0], act[1], act[2] = bad, 5000, spec.encode_action(D, 0, 0, 0)  # overlapping, out of range, no drill left
    assert not mask[2, act[2]]
    obs, mask, r, done, info = env1.step(act)
    eps = info["episodes"]
    assert [e["invalid"] for e in eps[:4]] == [1, 1, 1, 0] and [e["placed"] for e in eps[:4]] == [1, 1, 1, 2]
    assert [e["plates"] for e in eps[:4]] == [0, 0, 0, FULL] and (env1.last_records[:3, 0] == 1).all()


@factorio
def test_reset_randomises_the_patch_and_clears_the_arena(env1):
    env, spec = env1, env1.spec
    oracle = ScriptedOracle(spec)
    obs, mask = env.reset(seed=21)
    first = env.ore_levels
    assert len({a.tobytes() for a in first}) == env.num_envs  # every arena has its own patch
    for _ in range(env.placement_steps):
        obs, mask, _, done, info = env.step(oracle.act(obs, mask))
    assert done.all() and all(e["plates"] == FULL for e in info["episodes"])
    second = env.ore_levels
    assert not np.array_equal(first, second) and all(not np.array_equal(a, b) for a, b in zip(first, second))
    assert np.allclose(spec.unflatten(obs)[:, spec.C_ORE].numpy(), second / ORE_LEVELS)
    # in the game: the machines (and anything they dropped) are gone, the new ore is there
    for i, arena in enumerate(env.ground_truth()):
        assert all(e["type"] == "resource" for e in arena["entities"])
        ore = np.zeros((12, 12), np.int64)
        for e in arena["entities"]:
            ore[math.floor(e["y"]), math.floor(e["x"])] = e["amount"]
        assert np.array_equal(ore, second[i].astype(np.int64) * env.cfg.ore_unit)
        assert arena["inv"] == [1, 1] and arena["locked"] is False
    status = env.server_status()[0]
    assert status["tick_paused"] is True and status["entities"] == int((second > 0).sum())
    for _ in range(env.placement_steps):
        env.step(torch.full((env.num_envs,), spec.A_DONE))


@factorio
def test_batch_consistency(env2):
    """The same layout gives the same reward in every arena; the reward depends on the layout only."""
    ore = patch_ore()
    ore[2:4, 8:10] = 5  # a second patch under a drill at (8, 2)
    ore[2:4, 6:8] = 7  # and a third under a drill at (6, 2)
    two_lines = [(D, 4, 4, 0), (F, 4, 2, 0), (D, 8, 2, 2), (F, 8, 4, 0)]
    shared = [(D, 4, 4, 0), (F, 4, 2, 0), (D, 6, 2, 3)]  # both drills drop into the furnace at (4, 2)
    one_line = [(D, 8, 2, 2), (F, 8, 4, 0)]
    _, info, _ = play(env2, ore, [two_lines] * 16)
    assert [e["plates"] for e in info["episodes"]] == [2 * FULL] * 16
    _, info, _ = play(env2, ore, [two_lines, shared, one_line, []] * 4)
    plates = [e["plates"] for e in info["episodes"]]
    assert plates[0::4] == [2 * FULL] * 4 and plates[2::4] == [FULL] * 4 and plates[3::4] == [0] * 4
    # two drills feeding one furnace: the furnace (192 ticks per plate) is the bottleneck
    assert len(set(plates[1::4])) == 1 and FULL < plates[1] < 2 * FULL and plates[1] == 17
    # and the order of the placements does not matter
    _, info, _ = play(env2, ore, [two_lines[::-1], [two_lines[i] for i in (2, 0, 3, 1)]])
    assert [e["plates"] for e in info["episodes"][:2]] == [2 * FULL] * 2


@factorio
def test_oracle_levels_2_and_3(env2, env3):
    eps = run_policy(env2, ScriptedOracle(env2.spec).act, 64, seed=4)
    plates = np.array([e["plates"] for e in eps])
    # two lines, except for the rare patch on which only one drill can touch ore (then exactly one line)
    assert set(plates.tolist()) <= {FULL, 2 * FULL} and plates.max() == 2 * FULL and plates.mean() >= 2 * FULL - 1.0
    assert np.mean([e["placed"] for e in eps]) > 3.9
    # level 3: the reward counts only plates that reached the chest
    eps = run_policy(env3, ScriptedOracle(env3.spec).act, 24, seed=4)
    assert expected_plates(WINDOW, via_inserter=True) == FULL
    assert all(e["plates"] == e["stored"] == FULL and e["smelted"] == FULL and e["placed"] == 4 for e in eps)
    # without the chest the plates stay in the inserter's hand / the furnace: nothing is stored
    layout = [(D, 4, 4, 0), (F, 4, 2, 0), (I, 6, 2, 3)]
    _, info, _ = play(env3, patch_ore(), [layout, layout + [(C, 7, 2, 0)], layout + [(C, 9, 9, 0)]])
    eps = info["episodes"]
    assert [e["stored"] for e in eps[:3]] == [0, FULL, 0] and [e["plates"] for e in eps[:3]] == [0, FULL, 0]
    assert eps[1]["smelted"] == FULL and eps[0]["smelted"] >= 1


@factorio
def test_plate_timing_matches_the_formula():
    """expected_plates() is exact for other window lengths too (the game is deterministic)."""
    line = [(D, 4, 4, 0), (F, 4, 2, 0)]
    with MicroVecEnv(level=1, arenas_per_instance=2, instance_ids=(43,)) as env:
        for ticks in (436, 437, 675, 676, 1000, 3600):
            env.set_eval_ticks(ticks)
            _, info, _ = play(env, patch_ore(), [line, line])
            assert [e["plates"] for e in info["episodes"]] == [expected_plates(ticks)] * 2, ticks
        with pytest.raises(ValueError):
            env.set_eval_ticks(50_000)
    chain = line + [(I, 6, 2, 3), (C, 7, 2, 0)]
    with MicroVecEnv(level=3, arenas_per_instance=2, instance_ids=(43,)) as env:
        for ticks in (475, 476, 714, 715, 3600):
            env.set_eval_ticks(ticks)
            _, info, _ = play(env, patch_ore(), [chain, chain])
            assert [e["stored"] for e in info["episodes"]] == [expected_plates(ticks, via_inserter=True)] * 2, ticks


@factorio
def test_shaping_is_optional_and_pays_for_ore_under_the_drill():
    with MicroVecEnv(level=1, arenas_per_instance=4, instance_ids=(43,), shaping_ore=0.5) as env:
        layouts = [[(D, 4, 4, 0), (F, 4, 2, 0)], [(D, 0, 8, 0), (F, 0, 6, 0)], [(F, 4, 2, 0), (D, 4, 4, 0)], []]
        rewards, info, _ = play(env, patch_ore(), layouts)
        assert rewards[0].tolist() == [0.5, 0.0, 0.0, 0.0]
        assert rewards[1].tolist() == pytest.approx([0.1 * FULL, 0.0, 0.5 + 0.1 * FULL, 0.0])
        assert [e["return"] for e in info["episodes"]] == pytest.approx([0.5 + 0.1 * FULL, 0.0, 0.5 + 0.1 * FULL, 0.0])
        assert info["terms"]["shaping"].tolist() == [0.0, 0.0, 0.5, 0.0]
    # level 3: only stored plates count; shaping_smelted pays a fraction for plates that were merely smelted
    with MicroVecEnv(level=3, arenas_per_instance=3, instance_ids=(43,), shaping_smelted=0.25) as env:
        line = [(D, 4, 4, 0), (F, 4, 2, 0)]
        rewards, info, _ = play(env, patch_ore(), [line, line + [(I, 6, 2, 3), (C, 7, 2, 0)], []])
        assert rewards[:3].sum() == 0
        assert rewards[3].tolist() == pytest.approx([0.25 * 0.1 * FULL, 1.25 * 0.1 * FULL, 0.0])
        assert [e["plates"] for e in info["episodes"]] == [0, FULL, 0] and [e["smelted"] for e in info["episodes"]] == [FULL, FULL, 0]
        assert info["episodes"][0]["return"] == pytest.approx(0.25 * 0.1 * FULL)


@factorio
def test_determinism_and_several_servers():
    """Same seed + same actions -> identical observations, masks and rewards, on different
    servers and regardless of what a server did before."""
    def rollout(env, seed):
        spec = env.spec
        oracle = ScriptedOracle(spec)
        gen = torch.Generator().manual_seed(seed)
        obs, mask = env.reset(seed=seed)
        trace, plates = [], []
        for _ in range(3 * env.placement_steps):
            a = oracle.act(obs, mask)
            a[1::2] = random_valid_actions(mask, gen)[1::2]  # every other arena plays randomly
            obs, mask, r, done, info = env.step(a)
            trace.append((obs.clone(), mask.clone(), r.clone(), done.clone()))
            plates += [e["plates"] for e in info["episodes"]]
        return trace, plates

    def same(t1, t2):
        return all(torch.equal(a, b) for s1, s2 in zip(t1, t2) for a, b in zip(s1, s2))

    with MicroVecEnv(level=2, arenas_per_instance=6, instance_ids=(44, 45), seed=0) as env:
        assert env.num_envs == 12 and len(env.game_info) == 2
        t1, p1 = rollout(env, 123)
        t2, p2 = rollout(env, 77)  # something else in between
        t3, p3 = rollout(env, 123)
        assert same(t1, t3) and p1 == p3 and not same(t1, t2)
        assert max(p1) == 2 * FULL and sum(p > 0 for p in p1) >= len(p1) // 2
        # both servers behave identically: the same patch and layout in all 12 arenas
        ore = patch_ore()
        _, info, _ = play(env, ore, [[(D, 4, 4, 0), (F, 4, 2, 0)]] * 12)
        assert [e["plates"] for e in info["episodes"]] == [FULL] * 12 and [e["env"] for e in info["episodes"]] == list(range(12))
        # arenas are addressed consistently across servers: env 7 is arena 1 of the second server
        obs, mask = env.reset(ore_levels=ore)
        a = torch.full((12,), env.spec.A_DONE)
        a[7] = env.spec.encode_action(F, 9, 9)
        env.step(a)
        truth = env.ground_truth()
        assert [sum(e["type"] == "furnace" for e in arena["entities"]) for arena in truth] == [0] * 7 + [1] + [0] * 4
    # a second, independent env object with the same seed reproduces the first rollout exactly
    with MicroVecEnv(level=2, arenas_per_instance=6, instance_ids=(46, 47), seed=5) as other:
        t4, p4 = rollout(other, 123)
        assert same(t1, t4) and p1 == p4


@factorio
def test_other_arena_sizes_and_inventories():
    """Nothing is hard-wired to 12 x 12 or to the built-in levels."""
    cases = (
        (dict(arena_size=16, inventory=((D, 3), (F, 3)), patch_radius=(2.0, 3.5)), (11, 16, 16), 5 * 256 + 1, 6, 3 * FULL),
        (dict(arena_size=8, level=1), (11, 8, 8), 5 * 64 + 1, 2, FULL),
        (dict(arena_size=12, inventory=((F, 2), (D, 2)), placement_steps=5), (11, 12, 12), 721, 5, 2 * FULL),  # other type order, a spare step
    )
    for kw, obs_shape, n_actions, steps, plates in cases:
        with MicroVecEnv(arenas_per_instance=8, instance_ids=(43,), seed=3, **kw) as env:
            assert (env.obs_shape, env.n_actions, env.placement_steps) == (obs_shape, n_actions, steps)
            eps = run_policy(env, ScriptedOracle(env.spec).act, 16, seed=5)
            assert [e["plates"] for e in eps] == [plates] * 16, kw
            gen = torch.Generator().manual_seed(0)
            obs, mask = env.reset(seed=1)
            for _ in range(steps):
                assert np.array_equal(env.brute_force_mask(), mask.numpy())
                obs, mask, *_ = env.step(random_valid_actions(mask, gen))


@factorio
def test_random_baseline_is_far_below_the_oracle(env1):
    gen = torch.Generator().manual_seed(0)
    eps = run_policy(env1, lambda obs, mask: random_valid_actions(mask, gen), 512, seed=1)
    s = summarize(eps, full=FULL)
    assert s["plates_mean"] < 1.0 and s["any_rate"] < 0.05 and s["placed_mean"] > 1.9
    assert 0.05 < s["drills_on_ore_mean"] < 0.6  # a random drill lands on ore fairly often; pairing it is the hard part


@factorio
def test_project_ppo_trains_on_it_unchanged(env1):
    """Two PPO updates through the project's trainer (interface check, not a learning test)."""
    agent = pytest.importorskip("factorio_rl.agent")
    cfg = agent.PPOConfig(rollout_len=4, total_steps=2 * 4 * env1.num_envs, minibatch_size=32, update_epochs=2,
                          hidden_size=64, num_layers=1, log_interval=0, save_interval=0)
    ppo = agent.PPO(env1, cfg, run_dir=None, tensorboard=False, verbose=False)
    row = ppo.learn()
    assert ppo.global_step == 2 * 4 * env1.num_envs and ppo.episodes_total == 4 * env1.num_envs
    assert math.isfinite(row["loss/policy_loss"]) and math.isfinite(row["loss/value_loss"]) and row["episode/invalid_mean"] == 0
    assert row["episode/length_mean"] == 2 and row["policy/valid_actions"] > 100
    eps = agent.evaluate(env1, ppo.policy, 16)
    assert len(eps) == 16 and all("plates" in e for e in eps)
