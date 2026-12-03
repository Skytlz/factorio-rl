"""The skill-level ("micro") environment, tested against the real game.

Offline tests (encoding, geometry, the timing formula, the oracle's planning) need only the
cached prototype dump; everything marked ``factorio`` starts headless servers with the
``factorio_rl_micro`` mod (instance ids 40-49, which no default of the micro scripts takes: ``--first-id 30`` with 4 instances is 30-33; the whole file takes about 20 seconds).
"""
import math
from dataclasses import replace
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


# ====================================================================================================
# Arena engine v2 (docs/MICRO.md Part II).  Instance ids 44-49 (the module fixtures hold 40-42, and kitchen24 holds 43 from its first use until the file ends; one server at a time, except the pairs that run side by side).
# ====================================================================================================
import hashlib  # noqa: E402
import math  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402

from factorio_rl.envs import micro_env as _me  # noqa: E402
from factorio_rl.envs.micro_env import (  # noqa: E402
    PLANE_CODE, ArenaConfig, ArenaSpec, ArenaVecEnv, EpisodeBatch, Placement, RewardSpec, TaskSpec, entity_info, make_level,
)

REPO = Path(__file__).resolve().parent.parent
KITCHEN = ("transport-belt", "underground-belt", "splitter", "inserter", "long-handed-inserter", "fast-inserter",
           "burner-inserter", "pipe", "pipe-to-ground", "small-electric-pole", "wooden-chest", "electric-mining-drill",
           "stone-furnace", "assembling-machine-1")


def kitchen_task(size=24, steps=3, **kw):
    kw.setdefault("build_check", "ghost_revive")  # these tests exercise mechanics on empty ground; drills need no ore under ghost_revive
    return TaskSpec(name=f"kitchen-{size}", size=size, inventory=tuple((n, 3) for n in KITCHEN), placement_steps=steps,
                    final_ticks=kw.pop("final_ticks", 60), **kw)


class FixedLevel:
    """A level for tests: ``layout(i)`` gives the fixed layout of arena ``i``, ``ore`` an optional patch."""

    def __init__(self, task, layout=None, ore=None, ideal=None):
        self.task, self._layout, self._ore, self._ideal = task, layout or (lambda i: []), ore, ideal

    def generate(self, rng, n):
        S = self.task.size
        ore = np.zeros((n, S, S), np.uint8) if self._ore is None else np.broadcast_to(self._ore, (n, S, S)).copy()
        ideal = None if self._ideal is None else np.full(n, float(self._ideal))
        return EpisodeBatch(ore=ore, layout=[list(self._layout(i)) for i in range(n)], ideal=ideal)


@pytest.fixture
def no_game(monkeypatch):
    """A test that uses this fixture fails if anything tries to start a Factorio server."""
    def boom(*a, **k):
        raise AssertionError("a pure test must not start the game")
    monkeypatch.setattr(_me, "FactorioInstance", boom)


def script_actions(spec, scripts, t):
    """Action of every arena at step ``t``: ``scripts[i][t]`` (an int, or None / missing = done)."""
    return torch.tensor([s[t] if t < len(s) and s[t] is not None else spec.A_DONE for s in scripts])


# ---------------------------------------------------------------------------------------------- pure
def test_arena_channels_follow_the_prototypes(no_game):
    spec = ArenaSpec(kitchen_task(32))
    n_dirs = {n: spec.info[n].dirs for n in KITCHEN}
    # directional: belts, undergrounds, splitter, every inserter, pipe-to-ground, drill; the rest has one channel
    assert {n for n, d in n_dirs.items() if d == 4} == {"transport-belt", "underground-belt", "splitter", "inserter", "long-handed-inserter",
                                                        "fast-inserter", "burner-inserter", "pipe-to-ground", "electric-mining-drill"}
    per = {n: sum(1 for c in spec.channels if spec.types[c.entity] == n) for n in KITCHEN}
    assert per["underground-belt"] == 8 and per["transport-belt"] == per["splitter"] == per["pipe-to-ground"] == 4
    assert per["pipe"] == per["wooden-chest"] == per["stone-furnace"] == per["assembling-machine-1"] == per["small-electric-pole"] == 1
    assert spec.n_place_channels == 45 and spec.n_channels == 46 and spec.remove_channel == 45
    assert spec.n_actions == 46 * 32 * 32 + 1 == spec.A_DONE + 1 and spec.n_actions > 4095
    assert spec.n_classes < spec.n_place_channels  # directions and variants of one entity share rows
    # the splitter rotates its footprint, the 3x3 assembler and the 2x2 drill do not
    assert spec.footprint("splitter", 0) == (2, 1) and spec.footprint("splitter", 1) == (1, 2) and spec.footprint("assembling-machine-1", 1) == (3, 3)
    assert spec.footprint("electric-mining-drill", 0) == (3, 3)


def test_arena_action_roundtrip_and_limits(no_game):
    spec = ArenaSpec(kitchen_task(32))
    seen = set()
    for a in list(range(0, spec.A_DONE, 37)) + [spec.A_DONE - 1]:
        d = spec.decode_action(a)
        if d[0] == "remove":
            assert spec.encode_remove(d[1], d[2]) == a
        else:
            w, h = spec.footprint(d[0], d[3])
            if d[1] <= spec.W - w and d[2] <= spec.H - h:  # anchors whose footprint leaves the arena exist as indices only
                assert spec.encode_action(d[0], d[1], d[2], d[3], d[4]) == a
        seen.add(d[0])
    assert spec.decode_action(spec.A_DONE) is None and spec.describe_action(spec.A_DONE) == "done"
    assert spec.encode_action("underground-belt", 31, 31, 3, "output") > 4095
    with pytest.raises(ValueError):
        spec.encode_action("splitter", 31, 0, 0)  # a 2 x 1 splitter does not fit at the last column
    assert spec.encode_action("splitter", 31, 0, 1) > 0  # facing east it is 1 x 2
    with pytest.raises(ValueError):
        spec.encode_action("underground-belt", 0, 0, 0)  # an underground belt needs a variant
    assert "(input)" in spec.describe_action(spec.encode_action("underground-belt", 2, 3, 1, "input"))
    # 65 535 actions is the wire limit: a vocabulary that needs more is refused
    more = ("fast-underground-belt", "express-underground-belt", "fast-transport-belt", "express-transport-belt", "fast-splitter",
            "express-splitter", "bulk-inserter", "iron-chest")
    with pytest.raises(ValueError, match="hex digits"):
        ArenaSpec(TaskSpec(name="big", size=32, inventory=tuple((n, 1) for n in KITCHEN + more)))
    assert ArenaSpec(TaskSpec(name="ok", size=32, inventory=tuple((n, 1) for n in KITCHEN + more[2:4]))).n_actions < 65536
    assert ArenaSpec(kitchen_task(32)).fingerprint == ArenaSpec(kitchen_task(32)).fingerprint != ArenaSpec(kitchen_task(24)).fingerprint


def test_arena_planes_and_task_validation(no_game):
    spec = ArenaSpec(kitchen_task(24, items=("iron-plate", "copper-plate"), fluids=("water",), goal_planes=2))
    n = spec.plane_names
    assert n[0] == "ore" and n[1] == "occ:transport-belt" and spec.plane("dir:3") == spec.plane("dir:0") + 3
    assert n[-2:] == ["time", "run"] and spec.plane("goal:1") == spec.plane("goal:0") + 1 and spec.unflatten(torch.zeros(2, spec.obs_dim)).shape == (2, spec.n_planes, 24, 24)
    assert len(set(n)) == len(n) and spec.n_planes == len(n)
    codes = spec.code_to_plane
    assert codes[PLANE_CODE["OCC"]] == 1 and codes[PLANE_CODE["ITEM"] + 1] == spec.plane("item:copper-plate") and codes[200] == -1
    with pytest.raises(ValueError):
        TaskSpec(name="x", size=33, inventory=(("wooden-chest", 1),))
    with pytest.raises(ValueError):
        TaskSpec(name="x", inventory=(("wooden-chest", 1),), vocabulary=("stone-furnace",))
    with pytest.raises(ValueError):
        TaskSpec(name="x", inventory=(("wooden-chest", 1),), runs=((99, 10),))
    with pytest.raises(KeyError):
        ArenaSpec(TaskSpec(name="x", inventory=(("not-an-entity", 1),)))
    assert make_level("demo-chest-chain").task.name == "demo-chest-chain" and make_level("demo-belt").task.size == 16


def test_entity_info_reads_the_dump(no_game):
    inf = entity_info(["electric-energy-interface", "inserter", "long-handed-inserter", "pipe", "small-electric-pole", "boiler", "burner-mining-drill"])
    assert (inf["electric-energy-interface"].w, inf["electric-energy-interface"].dirs) == (2, 1)
    assert inf["long-handed-inserter"].pickup == (0, -2) and inf["small-electric-pole"].supply == 2.5
    assert inf["pipe"].fluid_volume == 100 and inf["pipe"].dirs == 1
    assert (inf["boiler"].w, inf["boiler"].h, inf["boiler"].dirs) == (3, 2, 4) and inf["boiler"].burner_w > 1e6
    assert inf["burner-mining-drill"].burner_w > 0 and inf["inserter"].burner_w == 0


def test_planes_encoder_master_and_copy_are_identical(tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        import sync_planes
    finally:
        sys.path.pop(0)
    master, copy = sync_planes.MASTER, sync_planes.COPY
    assert master.exists() and copy.exists(), "run python scripts/sync_planes.py"
    norm = lambda p: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()  # noqa: E731
    assert norm(master) == norm(copy), "mod/factorio_rl_bridge/scripts/planes.lua differs from the master: run scripts/sync_planes.py"
    assert sync_planes.main(["--check"]) == 0
    # the check fails when the copy is edited
    other = tmp_path / "planes.lua"
    other.write_bytes(copy.read_bytes() + b"\n-- edited\n")
    assert sync_planes.main(["--check", "--copy", str(other)]) == 1
    assert sync_planes.main(["--copy", str(other)]) == 0 and sync_planes.main(["--check", "--copy", str(other)]) == 0


def test_plane_codes_in_python_equal_the_lua_master():
    text = (REPO / "mod" / "factorio_rl_micro" / "scripts" / "planes.lua").read_text()
    block = text[text.index("planes.CODE = {"):text.index("}", text.index("planes.CODE = {"))]
    lua = {k: int(v) for k, v in re.findall(r"^\s*(\w+)\s*=\s*(\d+)", block, re.M)}
    assert lua == PLANE_CODE


# ---------------------------------------------------------------------------------------------- game
@pytest.fixture(scope="module")
def kitchen24():
    spec = ArenaSpec(kitchen_task(24, steps=6))
    n = spec.n_place_channels + 3
    with ArenaVecEnv(FixedLevel(kitchen_task(24, steps=6)), ArenaConfig(instance_ids=(43,), arenas_per_instance=n, seed=0)) as env:
        yield env


def finish(env):
    """Step with `done` everywhere until the episode ends; -> the last info."""
    while True:
        obs, mask, r, done, info = env.step(torch.full((env.num_envs,), env.spec.A_DONE))
        if done.all():
            return info


@factorio
def test_every_channel_places_removes_and_shows_in_its_plane(kitchen24):
    env = kitchen24
    spec = env.spec
    N = env.num_envs
    obs, mask0 = env.reset(seed=1)
    mask0 = mask0.clone()
    assert mask0.shape == (N, spec.n_actions) and bool((mask0[:, :spec.remove_channel * spec.cells]).any())
    assert not mask0[:, spec.remove_channel * spec.cells:-1].any()  # nothing to remove yet
    acts = [i * spec.cells + 10 * spec.W + 10 if i < spec.n_place_channels else None for i in range(N)]
    obs, mask, r, done, info = env.step(script_actions(spec, [[a] for a in acts], 0))
    planes = spec.unflatten(obs).numpy()
    truth = env.ground_truth()
    for i in range(spec.n_place_channels):
        ch = spec.channels[i]
        name = spec.types[ch.entity]
        tiles = set(spec.tiles(name, 10, 10, ch.direction))
        occ = planes[i, spec.plane(f"occ:{name}")]
        assert {(x, y) for y, x in zip(*np.nonzero(occ))} == tiles, (name, ch)
        assert planes[i, spec.C_OCC:spec.C_OCC + spec.n_types].sum() == len(tiles)  # no other type's plane lights up
        dirs = planes[i, spec.plane("dir:0"):spec.plane("dir:0") + 4]
        if spec.info[name].dirs > 1:
            assert {(x, y) for y, x in zip(*np.nonzero(dirs[ch.direction]))} == tiles and dirs.sum() == len(tiles), (name, ch)
        else:
            assert dirs.sum() == 0
        ents = [e for e in truth[i]["entities"] if e["type"] not in ("resource", "item-entity")]
        assert len(ents) == 1 and ents[0]["name"] == name
        w, h = spec.footprint(name, ch.direction)
        assert (ents[0]["x"] - w / 2, ents[0]["y"] - h / 2) == (10, 10), (name, ents[0])
        if spec.info[name].dirs > 1:
            assert ents[0]["direction"] == ch.direction, (name, ch, ents[0])
        if ch.variant:
            assert ents[0]["variant"] == ch.variant
        assert truth[i]["inv"][ch.entity] == 2
        assert mask[i, spec.remove_channel * spec.cells + 10 * spec.W + 10] and mask[i, spec.remove_channel * spec.cells:-1].sum() == len(tiles)
        assert not mask[i, i * spec.cells + 10 * spec.W + 10]  # the spot is taken
    # remove: the tile of the entity is enough; planes and mask return to the start
    rem = [spec.encode_remove(10, 10) if i < spec.n_place_channels else None for i in range(N)]
    obs, mask, r, done, info = env.step(script_actions(spec, [[a, b] for a, b in zip(acts, rem)], 1))
    planes = spec.unflatten(obs).numpy()
    for i in range(spec.n_place_channels):
        assert planes[i, spec.C_OCC:spec.C_OCC + spec.n_types].sum() == 0 and planes[i, spec.plane("dir:0"):spec.plane("dir:0") + 4].sum() == 0
        assert planes[i, spec.plane("drop")].sum() == 0 and planes[i, spec.plane("pick")].sum() == 0
        assert planes[i, spec.C_INV + spec.channels[i].entity].min() == 1.0
    live = torch.arange(N) < spec.n_place_channels
    assert torch.equal(mask[live], mask0[live])
    truth = env.ground_truth(range(spec.n_place_channels))
    assert all(not [e for e in t["entities"] if e["type"] not in ("resource", "item-entity")] for t in truth)
    assert all(t["inv"][spec.channels[i].entity] == 3 for i, t in enumerate(truth))
    info = finish(env)
    assert [e["placed"] for e in info["episodes"][:spec.n_place_channels]] == [1] * spec.n_place_channels
    assert all(e["removed"] == 1 for e in info["episodes"][:spec.n_place_channels])


def _kitchen8(steps):
    return TaskSpec(name="kitchen-8", size=8, inventory=tuple((n, 4) for n in KITCHEN), placement_steps=steps, final_ticks=60,
                    build_check="ghost_revive")


@factorio
def test_mask_equals_fresh_can_place_entity_for_belts_undergrounds_splitters_and_the_rest():
    """The brute-force check of the old test, extended to the whole new vocabulary: every action of every
    arena, at every step of a random episode in an arena so small that entities keep colliding."""
    steps = 14
    with ArenaVecEnv(FixedLevel(_kitchen8(steps)), ArenaConfig(instance_ids=(44,), arenas_per_instance=6, seed=2)) as env:
        spec = env.spec
        obs, mask = env.reset(seed=4)
        gen = torch.Generator().manual_seed(9)
        bits_checked = 0
        for t in range(steps):
            brute = torch.from_numpy(env.brute_force_mask())
            assert torch.equal(brute, mask), f"step {t}: {(brute != mask).sum()} mask bits differ from can_place_entity"
            bits_checked += mask.numel()
            m = mask.clone()
            m[:, spec.A_DONE] = False
            m[:, spec.A_DONE] = ~m.any(1)  # done only when nothing else is possible
            a = random_valid_actions(m, gen)
            if t == steps - 1:
                break
            obs, mask, r, done, info = env.step(a)
            planes = spec.unflatten(obs).numpy()
            # while we are here: the planes agree with what the game holds
            for i, arena in enumerate(env.ground_truth()):
                occ = np.zeros((spec.n_types, 8, 8), bool)
                for e in arena["entities"]:
                    if e["type"] in ("resource", "item-entity"):
                        continue
                    k = spec.types.index(e["name"])
                    d = e.get("direction") or 0
                    w, h = spec.footprint(e["name"], d)
                    x0, y0 = round(e["x"] - w / 2), round(e["y"] - h / 2)
                    occ[k, y0:y0 + h, x0:x0 + w] = True
                assert np.array_equal(planes[i, spec.C_OCC:spec.C_OCC + spec.n_types] > 0.5, occ), (t, i)
        assert bits_checked > 100_000
        assert env.last_records is not None


@factorio
def test_mask_deltas_reconstruct_the_full_mask_and_are_smaller():
    steps = 10
    cfg = dict(arenas_per_instance=6, seed=3)
    with ArenaVecEnv(FixedLevel(_kitchen8(steps)), ArenaConfig(instance_ids=(45,), mask_deltas=True, **cfg)) as a, \
            ArenaVecEnv(FixedLevel(_kitchen8(steps)), ArenaConfig(instance_ids=(46,), mask_deltas=False, **cfg)) as b:
        oa, ma = a.reset(seed=5)
        ob, mb = b.reset(seed=5)
        assert torch.equal(oa, ob) and torch.equal(ma, mb)
        gen = torch.Generator().manual_seed(1)
        for t in range(steps - 1):
            act = random_valid_actions(ma, gen)
            oa, ma, ra, da, _ = a.step(act)
            ob, mb, rb, db, _ = b.step(act)
            assert torch.equal(ma, mb) and torch.equal(oa, ob) and torch.equal(ra, rb), f"step {t}"
        assert a.wire_bytes["mask"] * 3 < b.wire_bytes["mask"]  # deltas are much smaller than full rows (here 8 x 8)


@factorio
def test_open_end_planes_match_what_the_game_reports(kitchen24):
    env, spec = kitchen24, kitchen24.spec
    N = env.num_envs
    env.reset(seed=2)
    B = lambda x, y, d=1: spec.encode_action("transport-belt", x, y, d)  # noqa: E731
    P = lambda x, y: spec.encode_action("pipe", x, y)  # noqa: E731
    G = lambda x, y, d: spec.encode_action("pipe-to-ground", x, y, d)  # noqa: E731
    S = lambda x, y, d: spec.encode_action("splitter", x, y, d)  # noqa: E731
    U = lambda x, y, v: spec.encode_action("underground-belt", x, y, 1, v)  # noqa: E731
    scripts = [None] * N
    scripts[0] = [B(3, 3), B(4, 3), B(5, 3)]                      # a growing belt line: only the last tile is open
    scripts[1] = [P(3, 5), P(5, 5), P(4, 5)]                      # two pipes with a gap, then the pipe that joins them
    scripts[2] = [G(3, 8, 1), G(9, 8, 3), P(10, 8), P(2, 8)]      # pipe-to-ground pair facing each other, with pipes beside them
    scripts[3] = [B(3, 3), B(4, 3), S(5, 3, 1), B(6, 3)]          # belts into a splitter (east: 1 x 2), belt after it
    scripts[4] = [U(3, 4, "input"), U(7, 4, "output"), B(8, 4)]   # underground entrance and exit with a belt behind
    for t in range(4):
        acts = torch.tensor([(sc[t] if sc and t < len(sc) else spec.A_DONE) for sc in scripts])
        obs, mask, r, done, info = env.step(acts)
        planes = spec.unflatten(obs).numpy()
        truth = env.ground_truth(range(5))
        for i in range(5):
            ob, op = planes[i, spec.plane("open_belt")], planes[i, spec.plane("open_pipe")]
            exp_b, exp_p = np.zeros_like(ob, bool), np.zeros_like(op, bool)
            for e in truth[i]["entities"]:
                if e["type"] in ("resource", "item-entity"):
                    continue
                d = e.get("direction") or 0
                w, h = spec.footprint(e["name"], d)
                x0, y0 = round(e["x"] - w / 2), round(e["y"] - h / 2)
                if e["type"] == "underground-belt" and e["variant"] == "input":
                    exp_b[y0, x0] = not e["paired"]
                elif e["type"] == "splitter":  # each output tile is open unless a belt stands in front of it
                    ux, uy = [(0, -1), (1, 0), (0, 1), (-1, 0)][d]
                    covered = {(math.floor(bx), math.floor(by)) for bx, by in e["belt_out_at"]}
                    for j in range(h):
                        for i in range(w):
                            exp_b[y0 + j, x0 + i] = (x0 + i + ux, y0 + j + uy) not in covered
                elif "belt_out" in e and e["type"] in ("transport-belt", "underground-belt"):
                    exp_b[y0:y0 + h, x0:x0 + w] = e["belt_out"] == 0
                if e["type"] == "pipe":
                    exp_p[y0, x0] = e["fluid_neighbours"] < 2
                if e["type"] == "pipe-to-ground":
                    exp_p[y0, x0] = e["open_connections"] > 0
            assert np.array_equal(ob > 0.5, exp_b), f"arena {i} step {t}: open_belt\n{ob}\n{exp_b}"
            assert np.array_equal(op > 0.5, exp_p), f"arena {i} step {t}: open_pipe"
        if t == 3:  # the splitter (5,3)+(5,4) facing east: a belt stands in front of its first tile only
            ob3 = planes[3, spec.plane("open_belt")]
            assert ob3[3, 5] == 0 and ob3[4, 5] == 1
        if t < 3:  # the hand-checked cases: the belt line is open at its last tile only
            ys, xs = np.nonzero(planes[0, spec.plane("open_belt")])
            assert xs.tolist() == [3 + t] and ys.tolist() == [3]
        if t == 1:  # the underground pair: the entrance has its exit and is closed, the exit has no belt behind it yet
            ob4 = planes[4, spec.plane("open_belt")]
            assert ob4[4, 3] == 0 and ob4[4, 7] == 1
        if t == 2:  # a belt behind the exit closes it; the belt itself is the open end
            ob4 = planes[4, spec.plane("open_belt")]
            assert ob4[4, 7] == 0 and ob4[4, 8] == 1 and ob4[4, 3] == 0
        if t == 1:  # two lone pipes: both open
            assert planes[1, spec.plane("open_pipe"), 5, 3] == planes[1, spec.plane("open_pipe"), 5, 5] == 1
        if t == 2:  # the joining pipe has two neighbours: closed, the ends stay open
            assert planes[1, spec.plane("open_pipe"), 5, 4] == 0 and planes[1, spec.plane("open_pipe"), 5, 3] == planes[1, spec.plane("open_pipe"), 5, 5] == 1
    finish(env)


@factorio
def test_larger_arena_and_action_indices_above_4095():
    task = kitchen_task(32, steps=2)
    with ArenaVecEnv(FixedLevel(task), ArenaConfig(instance_ids=(47,), arenas_per_instance=3, seed=0)) as env:
        spec = env.spec
        assert spec.n_actions == 47105 and env.obs_shape[1:] == (32, 32) and env.n_actions > 4095
        obs, mask = env.reset()
        assert mask.shape == (3, 47105)
        a = spec.encode_action("electric-mining-drill", 28, 29, 2)  # the last anchors of a 32 x 32 arena
        assert a > 4095 and mask[:, a].all()
        b = spec.encode_action("splitter", 31, 30, 1)
        assert b > 4095
        obs, mask, r, done, info = env.step(torch.tensor([a, b, spec.A_DONE]))
        truth = env.ground_truth()
        e0 = [e for e in truth[0]["entities"] if e["type"] == "mining-drill"][0]
        e1 = [e for e in truth[1]["entities"] if e["type"] == "splitter"][0]
        assert (round(e0["x"] - 1.5), round(e0["y"] - 1.5), e0["direction"]) == (28, 29, 2)
        assert (round(e1["x"] - 0.5), round(e1["y"] - 1), e1["direction"]) == (31, 30, 1)
        planes = spec.unflatten(obs).numpy()
        assert planes[0, spec.plane("occ:electric-mining-drill"), 29:32, 28:31].sum() == 9
        assert planes[1, spec.plane("occ:splitter"), 30:32, 31].sum() == 2
        env.step(torch.full((3,), spec.A_DONE))


def power_level(size=12):
    task = TaskSpec(name="power", size=size, vocabulary=("inserter", "small-electric-pole", "wooden-chest"),
                    inventory=(("inserter", 1), ("small-electric-pole", 2), ("wooden-chest", 1)), placement_steps=4,
                    runs=((4, 120),), final_ticks=1200, reward=RewardSpec("stored", "iron-plate", 0.1), items=("iron-plate",))

    def layout(i):
        return [Placement("wooden-chest", 3, 5, items=(("iron-plate", 100),)), Placement("electric-energy-interface", 8, 8, role="source")]
    return FixedLevel(task, layout)


@factorio
def test_an_electric_inserter_does_nothing_without_poles_and_works_with_them():
    level = power_level()
    with ArenaVecEnv(level, ArenaConfig(instance_ids=(48,), arenas_per_instance=4, seed=0)) as env:
        spec = env.spec
        obs, mask = env.reset()
        I = spec.encode_action("inserter", 4, 5, 3)   # picks the chest on its west side, drops on (5, 5)
        C = spec.encode_action("wooden-chest", 5, 5)
        pole_near = spec.encode_action("small-electric-pole", 6, 6)  # supply area 5 x 5 reaches the source at (8, 8) and the inserter
        no_pole = [I, C, None, None]
        wired = [I, C, pole_near, None]
        scripts = [no_pole, wired, wired, no_pole]
        tick0 = env.server_status()[0]["tick"]
        for t in range(3):
            obs, mask, r, done, info = env.step(script_actions(spec, scripts, t))
        assert not done.any()
        planes = spec.unflatten(obs).numpy()
        pw = spec.plane("powered")
        assert planes[1, pw, 5, 4] == 1 and planes[1, pw].sum() > 0 and planes[0, pw].sum() == 0  # coverage plane
        obs, mask, r, done, info = env.step(script_actions(spec, scripts, 3))
        eps = info["episodes"]
        assert eps[0]["stored"] == 0 and eps[3]["stored"] == 0, "an unpowered inserter must not move anything"
        assert eps[1]["stored"] > 5 and eps[1]["stored"] == eps[2]["stored"]
        assert env.server_status()[0]["tick"] - tick0 == 120 + 1200
        fo = spec.unflatten(info["final_obs"]).numpy()
        assert fo[0, spec.plane("st:no_power")].sum() >= 1 and fo[1, spec.plane("st:no_power")].sum() == 0
        assert fo[1, spec.plane("item:iron-plate"), 5, 5] > 0  # the chest in the pole's reach holds plates


def belt_run_level(length=6, final_ticks=3600, runs=(), source_ticks=None):
    task = TaskSpec(name="belt-run", size=16, vocabulary=("transport-belt", "underground-belt", "splitter"),
                    inventory=(("transport-belt", length),), placement_steps=length, runs=tuple(runs), final_ticks=final_ticks,
                    reward=RewardSpec("flow", "iron-plate", 1.0), items=("iron-plate",))

    def layout(i):
        y = 3 + i
        return [Placement("transport-belt", 0, y, 1, role="feeder", items=(("iron-plate", 1),)),
                Placement("transport-belt", 1 + length, y, 1, role="drain")]
    return FixedLevel(task, layout, ideal=1.0)


@factorio
def test_a_belt_run_built_by_actions_carries_items_at_the_prototype_speed():
    length = 6
    level = belt_run_level(length, final_ticks=3600, runs=((length, 600),))  # the mid run fills the belt first
    speed = json.loads((_me.paths.GAMEDATA_CACHE / "data-raw-dump.json").read_text())["transport-belt"]["transport-belt"]["speed"]
    with ArenaVecEnv(level, ArenaConfig(instance_ids=(49,), arenas_per_instance=4, seed=0)) as env:
        spec = env.spec
        obs, mask = env.reset()
        scripts = [[spec.encode_action("transport-belt", 1 + k, 3 + i, 1) for k in range(length)] for i in range(4)]
        scripts[3] = scripts[3][:-1]  # one belt missing: the run has a gap and nothing arrives
        for t in range(length):
            obs, mask, r, done, info = env.step(script_actions(spec, scripts, t))
        eps = info["episodes"]
        per_s = [e["drained"] * 60 / 3600 for e in eps]
        assert eps[3]["drained"] == 0
        full = speed * 60 * 8  # tiles/s x items per tile: the wiki's 15 items/s (8 items per tile: measured below as `fill`)
        assert all(0.97 * full <= p <= 1.03 * full for p in per_s[:3]), per_s
        assert eps[0]["drained"] == eps[1]["drained"] == eps[2]["drained"]  # deterministic, identical in every arena
        assert spec.unflatten(info["final_obs"]).numpy()[0, spec.plane("fill"), 3, 3] > 0.9  # a saturated belt tile
        assert env.game_info[0]["lane_capacity"] == 4  # measured by the mod on a fresh belt: 4 items per lane and tile, 8 per tile


@factorio
def test_scheduled_runs_and_the_reward_window():
    """The reward counts the final window only: window(0..600) + window(600..1800 after a mid run of 600) == window(0..1800)."""
    def go(runs, final, iid):
        level = belt_run_level(3, final_ticks=final, runs=runs)
        with ArenaVecEnv(level, ArenaConfig(instance_ids=(iid,), arenas_per_instance=2, seed=0)) as env:
            spec = env.spec
            obs, mask = env.reset()
            tick0 = env.server_status()[0]["tick"]
            scripts = [[spec.encode_action("transport-belt", 1 + k, 3 + i, 1) for k in range(3)] for i in range(2)]
            for t in range(3):
                obs, mask, r, done, info = env.step(script_actions(spec, scripts, t))
                if runs and t + 1 == runs[0][0] and t + 1 < 3:
                    assert env.server_status()[0]["tick"] - tick0 == runs[0][1]  # the mid-episode run happened after this step
                    assert not done.any()
            return info["episodes"][0]["drained"], env.server_status()[0]["tick"] - tick0
    first, t1 = go((), 600, 44)
    late, t2 = go(((3, 600),), 1200, 45)
    both, t3 = go((), 1800, 46)
    assert (t1, t2, t3) == (600, 1800, 1800)
    assert first > 0 and late > 0 and first + late == both


@factorio
def test_all_arenas_done_early_still_runs_the_scheduled_windows():
    task = TaskSpec(name="early", size=8, vocabulary=("wooden-chest",), inventory=(("wooden-chest", 1),), placement_steps=4,
                    runs=((2, 100), (4, 300)), final_ticks=200)
    with ArenaVecEnv(FixedLevel(task), ArenaConfig(instance_ids=(47,), arenas_per_instance=3)) as env:
        spec = env.spec
        obs, mask = env.reset()
        tick0 = env.server_status()[0]["tick"]
        obs, mask, r, done, info = env.step(torch.full((3,), spec.A_DONE))
        assert done.all()  # every arena said done on the first step: the episode ends at once
        assert env.server_status()[0]["tick"] - tick0 == 100 + 300 + 200
        assert info["episodes"][0]["steps"] == 1 and info["episodes"][0]["length"] == 4


@factorio
def test_arena_episodes_are_deterministic_for_a_fixed_seed():
    steps = 8
    def episode(env, seed):
        obs, mask = env.reset(seed=seed)
        h = hashlib.sha256()
        gen = torch.Generator().manual_seed(seed)
        for t in range(steps):
            h.update(obs.numpy().tobytes()); h.update(mask.numpy().tobytes())
            obs, mask, r, done, info = env.step(random_valid_actions(mask, gen))
            h.update(r.numpy().tobytes())
        return h.hexdigest()
    with ArenaVecEnv(FixedLevel(_kitchen8(steps)), ArenaConfig(instance_ids=(44,), arenas_per_instance=4)) as env, \
            ArenaVecEnv(FixedLevel(_kitchen8(steps)), ArenaConfig(instance_ids=(45,), arenas_per_instance=4, seed=99)) as other:
        d1, d2 = episode(env, 7), episode(env, 7)
        d3 = episode(other, 7)
        assert d1 == d2 == d3
        assert episode(env, 8) != d1


# ====================================================================================================
# Review fixes: arena isolation, power from real producers, the offshore pump, save and load, speed-ups.
# Instance ids 46-49.
# ====================================================================================================
def _raw(kind, name):
    return json.loads((_me.paths.GAMEDATA_CACHE / "data-raw-dump.json").read_text())[kind][name]


def test_the_arena_gap_is_sized_from_prototype_reach(no_game):
    def spec_of(*names):
        return ArenaSpec(TaskSpec(name="gap", size=12, inventory=tuple((n, 1) for n in names)))
    ug = _raw("underground-belt", "underground-belt")["max_distance"]
    wire = _raw("electric-pole", "small-electric-pole")["maximum_wire_distance"]
    p2g = max(c["max_underground_distance"] for c in _raw("pipe-to-ground", "pipe-to-ground")["fluid_box"]["pipe_connections"]
              if "max_underground_distance" in c)
    assert spec_of("wooden-chest", "transport-belt").min_gap == 1
    assert spec_of("transport-belt", "underground-belt").min_gap == math.ceil(ug) + 1
    assert spec_of("small-electric-pole", "wooden-chest").min_gap == math.ceil(wire) + 1
    assert spec_of("pipe", "pipe-to-ground").min_gap == math.ceil(p2g) + 1
    assert spec_of("underground-belt", "small-electric-pole", "pipe-to-ground").min_gap == max(math.ceil(ug), math.ceil(wire), math.ceil(p2g)) + 1
    # a bigger pole reaches further: the gap follows the prototype, not a constant
    assert spec_of("substation").min_gap == math.ceil(_raw("electric-pole", "substation")["maximum_wire_distance"]) + 1
    # a layout entity whose reach is not below the gap is refused; an entity without reach is not
    spec = spec_of("wooden-chest", "transport-belt")
    spec.check_layout([Placement("wooden-chest", 1, 1), Placement("transport-belt", 2, 2)], 4)
    with pytest.raises(ValueError, match="small-electric-pole"):
        spec.check_layout([Placement("small-electric-pole", 1, 1)], 8)
    spec.check_layout([Placement("small-electric-pole", 1, 1)], 9)
    assert ArenaSpec(TaskSpec(name="gap", size=12, inventory=(("wooden-chest", 1),), layout_entities=("underground-belt",))).min_gap == math.ceil(ug) + 1


def test_the_offshore_pump_footprint_is_the_prototypes_tile_size(no_game):
    raw = _raw("offshore-pump", "offshore-pump")
    inf = entity_info(["offshore-pump", "splitter", "boiler"])
    assert (inf["offshore-pump"].w, inf["offshore-pump"].h) == (raw["tile_width"], raw["tile_height"]) == (1, 1)
    assert raw["collision_box"][1][1] - raw["collision_box"][0][1] > 1  # the box alone would give 2 tiles
    assert (inf["splitter"].w, inf["splitter"].h) == (2, 1) and (inf["boiler"].w, inf["boiler"].h) == (3, 2)


def border_level(size=12):
    names = ("wooden-chest", "inserter", "small-electric-pole", "underground-belt", "pipe-to-ground")
    task = TaskSpec(name="border", size=size, vocabulary=names, inventory=(("wooden-chest", 1),), placement_steps=1, final_ticks=600,
                    reward=RewardSpec("stored", "iron-plate", 0.1), items=("iron-plate",), layout_entities=("electric-energy-interface",))
    e, w = size - 1, 0

    def layout(i):
        if i % 2 == 0:  # the left arena of a pair: its things stand on the right edge, facing its neighbour
            return [Placement("small-electric-pole", e, 2), Placement("electric-energy-interface", e - 2, 2, role="source"),
                    Placement("transport-belt", e - 1, 5, 1, role="feeder", items=(("iron-plate", 1),)),
                    Placement("underground-belt", e, 5, 1, variant="input"),
                    Placement("pipe-to-ground", e, 8, 3)]
        return [Placement("small-electric-pole", w, 2),
                Placement("wooden-chest", w, 3, items=(("iron-plate", 100),)), Placement("inserter", w + 1, 3, 3),
                Placement("wooden-chest", w + 2, 3, role="sink"),
                Placement("underground-belt", w, 5, 1, variant="output"), Placement("transport-belt", w + 1, 5, 1, role="drain"),
                Placement("pipe-to-ground", w, 8, 1)]
    return FixedLevel(task, layout)


def _border_probe(iid, gap_override=None):
    cfg = ArenaConfig(instance_ids=(iid,), arenas_per_instance=4, seed=0, arena_gap_override=gap_override)
    with ArenaVecEnv(border_level(), cfg) as env:
        spec = env.spec
        env.reset()
        info = finish(env)
        truth = env.ground_truth()
        fo = spec.unflatten(info["final_obs"]).numpy()
        assert info["episodes"][0]["length"] == 1
        side = {}
        for k in (0, 1):
            ents = {(e["type"], e["name"]): e for e in truth[k]["entities"] if e["type"] not in ("resource",)}
            side[k] = ents
        out = {
            "gap": env.gap,
            "network": [side[0][("electric-pole", "small-electric-pole")]["network"], side[1][("electric-pole", "small-electric-pole")]["network"]],
            "paired": [side[0][("underground-belt", "underground-belt")]["paired"], side[1][("underground-belt", "underground-belt")]["paired"]],
            "p2g_open": [side[0][("pipe-to-ground", "pipe-to-ground")]["open_connections"], side[1][("pipe-to-ground", "pipe-to-ground")]["open_connections"]],
            "drained": info["episodes"][1]["drained"],
            "sink": info["episodes"][1]["sink"],  # plates in the sink chest of arena 1 at the end of the window
            "powered": float(fo[1, spec.plane("powered")].sum()),
            "unpowered_inserter": float(fo[1, spec.plane("st:no_power")].sum()),
            "env": info["episodes"][1],
        }
    return out


@factorio
def test_neighbouring_arenas_do_not_connect_across_their_shared_border():
    """A pole, an underground belt and a pipe to ground on the facing edges of two arenas stay unconnected."""
    probe = _border_probe(46)
    spec_gap = ArenaSpec(border_level().task).min_gap
    assert probe["gap"] == max(4, spec_gap) and probe["gap"] > 4
    assert probe["network"][0] != probe["network"][1], probe
    assert probe["paired"] == [False, False], probe
    assert probe["p2g_open"] == [2, 2], probe  # surface side and underground side both free: the pair did not join
    assert probe["drained"] == 0 and probe["sink"] == 0, probe  # nothing crossed on the belt, the inserter had no power
    assert probe["powered"] == 0 and probe["unpowered_inserter"] >= 1, probe  # the plane agrees with the game


@factorio
def test_the_leak_is_real_without_the_computed_gap():
    """Control for the test above: with the old gap of 4 the same layout does connect, so the probe can fail."""
    probe = _border_probe(47, gap_override=4)
    assert probe["gap"] == 4
    assert probe["network"][0] == probe["network"][1], probe
    assert probe["paired"] == [True, True] and probe["drained"] > 0, probe
    assert probe["sink"] > 0 and probe["p2g_open"] == [1, 1], probe


def solar_level(size=12):
    task = TaskSpec(name="solar", size=size, vocabulary=("inserter", "small-electric-pole", "wooden-chest"),
                    inventory=(("inserter", 1), ("small-electric-pole", 1), ("wooden-chest", 1)), placement_steps=4,
                    runs=((4, 180),), final_ticks=1200, reward=RewardSpec("stored", "iron-plate", 0.1), items=("iron-plate",),
                    layout_entities=("solar-panel",))

    def layout(i):
        return [Placement("wooden-chest", 3, 5, items=(("iron-plate", 100),)), Placement("solar-panel", 7, 1)]
    return FixedLevel(task, layout)


@factorio
def test_the_powered_plane_counts_a_real_generator_not_only_the_rig_source():
    level = solar_level()
    with ArenaVecEnv(level, ArenaConfig(instance_ids=(48,), arenas_per_instance=2, seed=0)) as env:
        spec = env.spec
        env.reset()
        I = spec.encode_action("inserter", 4, 5, 3)
        C = spec.encode_action("wooden-chest", 5, 5)
        P = spec.encode_action("small-electric-pole", 6, 3)   # supply area covers the panel's left column and the inserter
        scripts = [[I, C, P, None], [I, C, None, None]]
        for t in range(4):
            obs, mask, r, done, info = env.step(script_actions(spec, scripts, t))
        eps = info["episodes"]
        fo = spec.unflatten(info["final_obs"]).numpy()
        pw = spec.plane("powered")
        assert fo[0, pw, 5, 4] == 1 and fo[0, pw].sum() > 0 and fo[1, pw].sum() == 0
        assert eps[0]["stored"] > 5 and eps[1]["stored"] == 0  # the plane and the game agree: only the wired inserter worked


class _WaterLevel(FixedLevel):
    """Water on the two westmost columns of every arena, an ore patch on land (optional)."""

    def __init__(self, task, layout=None, ore=None, **kw):
        super().__init__(task, layout, **kw)
        self.patch = ore

    def generate(self, rng, n):
        b = super().generate(rng, n)
        S = self.task.size
        wet = np.zeros((n, S, S), bool)
        wet[:, :, :2] = True
        b.blocked = wet
        if self.patch is not None:
            (y0, y1, x0, x1, lvl) = self.patch
            b.ore[:, y0:y1, x0:x1] = lvl
        return b


def shore_task(check, **kw):
    return TaskSpec(name="shore", size=12, vocabulary=("offshore-pump", "burner-mining-drill", "electric-mining-drill", "pipe", "wooden-chest"),
                    inventory=(("offshore-pump", 2), ("burner-mining-drill", 2), ("electric-mining-drill", 2), ("pipe", 3), ("wooden-chest", 2)),
                    placement_steps=kw.pop("steps", 4), final_ticks=kw.pop("final_ticks", 300), fluids=("water",), build_check=check, **kw)


_UNIT = [(0, -1), (1, 0), (0, 1), (-1, 0)]


def _valid_anchors(spec, m, name):
    """{(direction, x, y)} of the placement channels of ``name`` that arena row ``m`` allows."""
    out = set()
    for c, ch in enumerate(spec.channels):
        if spec.types[ch.entity] == name:
            for a in np.nonzero(m[c * spec.cells:(c + 1) * spec.cells])[0]:
                out.add((ch.direction, int(a) % spec.W, int(a) // spec.W))
    return out


@factorio
def test_the_manual_check_allows_the_pump_only_on_the_shore_and_drills_only_over_ore():
    """Under the player's rules the pump needs the shore facing the water and a drill needs resources in its mining area;
    under ghost_revive (the old levels) both go anywhere on land.  Every mask equals the fresh game answer."""
    patch = (6, 10, 5, 9, 5)  # rows 6..9, columns 5..8
    with ArenaVecEnv(_WaterLevel(shore_task("manual"), ore=patch), ArenaConfig(instance_ids=(49,), arenas_per_instance=2, seed=0)) as env:
        spec = env.spec
        obs, mask = env.reset()
        m = mask.numpy()
        assert np.array_equal(m, env.brute_force_mask())
        wet = spec.unflatten(obs).numpy()[0, spec.plane("blocked")] > 0.5
        pumps = _valid_anchors(spec, m[0], "offshore-pump")
        assert pumps and len(pumps) < 20, pumps
        for d, x, y in pumps:  # on land, on the shore: water on the tile it faces (or next to it)
            assert not wet[y, x] and any(wet[y + dy, x + dx] for dx, dy in _UNIT if 0 <= y + dy < 12 and 0 <= x + dx < 12), (d, x, y)
        info = entity_info(["electric-mining-drill", "burner-mining-drill"])
        for name in ("electric-mining-drill", "burner-mining-drill"):
            inf = info[name]
            valid = {(x, y) for _, x, y in _valid_anchors(spec, m[0], name)}
            assert valid, name
            for x, y in valid:  # the mining area (centre +- radius) overlaps an ore tile
                cx, cy = x + inf.w / 2, y + inf.h / 2
                assert any(patch[0] <= ty < patch[1] and patch[2] <= tx < patch[3] and cx - inf.radius < tx + 1 and tx < cx + inf.radius
                           and cy - inf.radius < ty + 1 and ty < cy + inf.radius for tx in range(12) for ty in range(12)), (name, x, y)
            for ty in range(patch[0], patch[1]):  # a drill whose footprint centre is over an ore tile is valid
                for tx in range(patch[2], patch[3]):
                    x, y = tx - inf.w // 2, ty - inf.h // 2
                    if x >= 2 and y >= 0 and x + inf.w <= 12 and y + inf.h <= 12:
                        assert (x, y) in valid, (name, x, y)
            assert (2, 1) not in valid  # nowhere near the ore
    with ArenaVecEnv(_WaterLevel(shore_task("ghost_revive"), ore=patch), ArenaConfig(instance_ids=(49,), arenas_per_instance=2, seed=0)) as env:
        spec = env.spec
        obs, mask = env.reset()
        m = mask.numpy()
        assert np.array_equal(m, env.brute_force_mask())
        assert len(_valid_anchors(spec, m[0], "offshore-pump")) > 100  # anywhere on land
        assert (2, 1) in {(x, y) for _, x, y in _valid_anchors(spec, m[0], "electric-mining-drill")}  # a drill without ore


@factorio
def test_a_pump_on_the_shore_pumps_water_and_a_pump_on_land_does_not():
    def run(check, anchor_of):
        with ArenaVecEnv(_WaterLevel(shore_task(check, steps=4)), ArenaConfig(instance_ids=(48,), arenas_per_instance=2, seed=0)) as env:
            spec = env.spec
            obs, mask = env.reset()
            d, x, y = anchor_of(spec, mask.numpy()[0])
            ux, uy = _UNIT[d]
            acts = [spec.encode_action("offshore-pump", x, y, d)]
            for px, py in ((x - ux, y - uy), (x + uy, y - ux), (x - uy, y + ux)):  # the tile behind the pump and the two beside it
                if 0 <= px < 12 and 0 <= py < 12 and not (px < 2):
                    acts.append(spec.encode_action("pipe", px, py))
            acts += [None] * (4 - len(acts))
            for t in range(4):
                obs, mask, r, done, info = env.step(script_actions(spec, [acts, acts], t))
            fo = spec.unflatten(info["final_obs"]).numpy()
            return float(fo[0, spec.plane("fluid:water")].max()), float(fo[0, spec.plane("st:working")].max())
    shore = lambda spec, m: sorted(_valid_anchors(spec, m, "offshore-pump"))[0]  # noqa: E731
    water, _ = run("manual", shore)
    assert water > 0, "a pump on the shore must fill its pipe"
    # ghost_revive allows a pump on land: the game calls it "working" but it pumps nothing
    land = lambda spec, m: (3, 8, 5)  # noqa: E731  (facing west, nowhere near the water)
    water, working = run("ghost_revive", land)
    assert water == 0 and working == 1


@factorio
def test_ore_that_runs_out_changes_the_drill_mask_and_the_mask_follows():
    task = TaskSpec(name="depletion", size=12, vocabulary=("burner-mining-drill", "electric-mining-drill", "wooden-chest"),
                    inventory=(("burner-mining-drill", 1), ("electric-mining-drill", 1), ("wooden-chest", 1)), placement_steps=3,
                    runs=((2, 3600),), final_ticks=60, ore_unit=1, build_check="manual")
    level = _WaterLevel(task, ore=(6, 8, 6, 8, 1))   # four tiles with one ore each
    with ArenaVecEnv(level, ArenaConfig(instance_ids=(47,), arenas_per_instance=2, seed=0)) as env:
        spec = env.spec
        obs, mask = env.reset()
        east = spec.channel_index("electric-mining-drill")
        a_el = spec.encode_action("electric-mining-drill", 3, 6)
        assert mask[0, a_el]  # its mining area reaches the patch
        burner = spec.encode_action("burner-mining-drill", 6, 6, 1)
        dx, dy = spec.drop_tile("burner-mining-drill", 6, 6, 1)   # a chest where the drill drops, or it stops after one ore
        chest = spec.encode_action("wooden-chest", dx, dy)
        obs, mask, r, done, info = env.step(torch.tensor([burner, burner]))
        obs, mask, r, done, info = env.step(torch.tensor([chest, chest]))
        assert env.server_status()[0]["tick"] >= 3600
        gt = env.ground_truth([0])[0]
        assert not [e for e in gt["entities"] if e["type"] == "resource"], "the patch should be mined out after the run"
        assert not mask[0, a_el], "the drill mask must follow the game when the ore is gone"
        assert np.array_equal(mask.numpy(), env.brute_force_mask())


@factorio
def test_masks_of_the_other_entities_are_identical_under_both_check_types():
    names = tuple(n for n in KITCHEN if n != "electric-mining-drill") + ("iron-chest", "storage-tank", "boiler", "steam-engine", "lab",
                                                                         "fast-transport-belt", "medium-electric-pole", "fast-underground-belt", "assembling-machine-2", "steel-chest")
    steps = 8

    def task(check):
        return TaskSpec(name="other", size=12, inventory=tuple((n, 3) for n in names), placement_steps=steps, final_ticks=60, build_check=check)
    runs = {}
    for check, iid in (("ghost_revive", 46), ("manual", 47)):
        with ArenaVecEnv(FixedLevel(task(check)), ArenaConfig(instance_ids=(iid,), arenas_per_instance=6, seed=1)) as env:
            obs, mask = env.reset(seed=3)
            gen = torch.Generator().manual_seed(11)
            masks = [mask.clone()]
            for t in range(steps - 1):
                obs, mask, r, done, info = env.step(random_valid_actions(mask, gen))
                masks.append(mask.clone())
            runs[check] = masks
    assert len(names) >= 22
    for t, (a, b) in enumerate(zip(runs["ghost_revive"], runs["manual"])):
        assert torch.equal(a, b), f"step {t}: {(a != b).sum()} bits differ between the check types"


@factorio
def test_mask_deltas_stay_exact_under_manual_with_ore_and_water():
    steps = 8
    names = ("offshore-pump", "burner-mining-drill", "electric-mining-drill", "transport-belt", "pipe", "wooden-chest", "stone-furnace",
             "small-electric-pole")

    def level():
        task = TaskSpec(name="mixed", size=12, inventory=tuple((n, 3) for n in names), placement_steps=steps, final_ticks=60,
                        build_check="manual")
        return _WaterLevel(task, ore=(5, 10, 4, 10, 6))
    cfg = dict(arenas_per_instance=6, seed=3)
    with ArenaVecEnv(level(), ArenaConfig(instance_ids=(46,), mask_deltas=True, **cfg)) as a, \
            ArenaVecEnv(level(), ArenaConfig(instance_ids=(47,), mask_deltas=False, **cfg)) as b:
        oa, ma = a.reset(seed=5)
        ob, mb = b.reset(seed=5)
        assert torch.equal(oa, ob) and torch.equal(ma, mb) and np.array_equal(ma.numpy(), a.brute_force_mask())
        gen = torch.Generator().manual_seed(2)
        placed_drill = False
        for t in range(steps - 1):
            act = random_valid_actions(ma, gen)
            oa, ma, ra, da, _ = a.step(act)
            ob, mb, rb, db, _ = b.step(act)
            assert torch.equal(ma, mb) and torch.equal(oa, ob) and torch.equal(ra, rb), f"step {t}"
            assert np.array_equal(ma.numpy(), a.brute_force_mask()), f"step {t}: the delta mask differs from the game"
            placed_drill |= any(a.spec.types[r["t"]] in ("burner-mining-drill", "electric-mining-drill") for r in a.last_records if r["s"] == 0)
        assert a.wire_bytes["mask"] * 3 < b.wire_bytes["mask"]


def test_an_explicit_batch_is_checked_like_a_generated_one(no_game):
    """reset(batch=...) used to skip the layout check: an entity that reaches across the gap could bridge two arenas."""
    task = TaskSpec(name="v", size=8, inventory=(("wooden-chest", 1),))
    spec = ArenaSpec(task)
    env = ArenaVecEnv.__new__(ArenaVecEnv)   # no servers: only the checks are under test
    env.spec, env.task, env.cfg, env.num_envs, env.gap, env._started = spec, task, ArenaConfig(), 2, spec.min_gap, True
    ore = np.zeros((2, 8, 8), np.uint8)
    good = EpisodeBatch(ore=ore, layout=[[Placement("wooden-chest", 1, 1)], []])
    assert env._validate(good) is good
    bad = EpisodeBatch(ore=ore, layout=[[Placement("wooden-chest", 1, 1)], [Placement("small-electric-pole", 7, 7)]])
    with pytest.raises(ValueError, match="small-electric-pole"):
        env._validate(bad)
    with pytest.raises(ValueError, match="small-electric-pole"):
        env.reset(batch=bad)                      # the explicit-batch path of reset
    with pytest.raises(ValueError, match="ore"):
        env.reset(batch=EpisodeBatch(ore=ore[:1], layout=[[], []]))
    with pytest.raises(ValueError, match="blocked"):
        env._validate(EpisodeBatch(ore=ore, layout=[[], []], blocked=np.zeros((2, 4, 4), bool)))
    env.cfg = ArenaConfig(arena_gap_override=4)   # the test-only override skips the reach check
    assert env._validate(bad) is bad


def _spill_level(size=12):
    task = TaskSpec(name="spill", size=size, vocabulary=("inserter", "wooden-chest", "small-electric-pole"),
                    inventory=(("inserter", 2), ("wooden-chest", 2), ("small-electric-pole", 1)), placement_steps=3,
                    runs=((1, 300),), final_ticks=60, items=("iron-plate",), build_check="manual")

    def layout(i):  # an inserter that has nowhere to drop: it puts one plate on the ground at (5, 5)
        return [Placement("wooden-chest", 3, 5, items=(("iron-plate", 50),)), Placement("inserter", 4, 5, 3),
                Placement("small-electric-pole", 4, 6), Placement("electric-energy-interface", 6, 7, role="source")]
    return FixedLevel(task, layout)


@factorio
def test_items_spilled_on_the_ground_do_not_change_the_mask_and_do_not_block_a_build():
    with ArenaVecEnv(_spill_level(), ArenaConfig(instance_ids=(48,), arenas_per_instance=2, seed=0)) as env:
        spec = env.spec
        obs, mask = env.reset()
        here = spec.encode_action("inserter", 5, 5, 0)
        assert mask[0, here]
        mark = spec.encode_action("wooden-chest", 1, 1)
        obs, mask, r, done, info = env.step(torch.tensor([mark, mark]))   # the run of 300 ticks follows this step
        gt = env.ground_truth([0])[0]
        assert [e for e in gt["entities"] if e["type"] == "item-entity"], "the inserter should have put a plate on the ground"
        assert np.array_equal(mask.numpy(), env.brute_force_mask()), "the mask went stale over an item on the ground"
        assert mask[0, here], "an item on the ground does not block a build (the player's rule)"
        obs, mask, r, done, info = env.step(torch.tensor([here, here]))
        assert env.last_records[0]["s"] == 0, "placing over the item must succeed"
        assert np.array_equal(mask.numpy(), env.brute_force_mask())


@factorio
def test_the_mask_equals_the_game_after_every_run_of_a_random_episode_with_ore_water_and_spills():
    names = ("burner-mining-drill", "electric-mining-drill", "inserter", "burner-inserter", "wooden-chest", "transport-belt", "pipe",
             "small-electric-pole", "stone-furnace", "offshore-pump")
    steps = 9
    task = TaskSpec(name="probe14", size=14, inventory=tuple((n, 4) for n in names), placement_steps=steps, runs=((3, 600), (6, 600)),
                    final_ticks=60, build_check="manual", ore_unit=3)

    def layout(i):
        return [Placement("wooden-chest", 6, 2, items=(("iron-plate", 100),)), Placement("wooden-chest", 10, 4, items=(("iron-plate", 100),)),
                Placement("wooden-chest", 5, 11, items=(("iron-plate", 100),)), Placement("electric-energy-interface", 11, 11, role="source")]
    level = _WaterLevel(task, layout, ore=(5, 11, 4, 11, 4))
    runs_seen = removed = spilled = 0
    with ArenaVecEnv(level, ArenaConfig(instance_ids=(47,), arenas_per_instance=8, seed=1)) as env:
        spec = env.spec
        for seed in (3, 4):
            obs, mask = env.reset(seed=seed)
            gen = torch.Generator().manual_seed(seed)
            for t in range(steps - 1):
                act = random_valid_actions(mask, gen)
                if t in (2, 4, 7):  # take back something that is on the ground where the arena has anything to remove
                    lo, hi = spec.remove_channel * spec.cells, spec.remove_channel * spec.cells + spec.cells
                    for i in range(mask.shape[0]):
                        cand = torch.nonzero(mask[i, lo:hi]).flatten()
                        if len(cand):
                            act[i] = lo + int(cand[int(torch.randint(len(cand), (1,), generator=gen))]); removed += 1
                obs, mask, r, done, info = env.step(act)
                brute = env.brute_force_mask()
                assert np.array_equal(mask.numpy(), brute), f"seed {seed} step {t}: {(mask.numpy() != brute).sum()} mask bits differ from the game"
                if t + 1 in (3, 6):
                    runs_seen += 1
                    spilled += sum(1 for g in env.ground_truth() for e in g["entities"] if e["type"] == "item-entity")
    assert runs_seen == 4 and removed > 0 and spilled > 0, (runs_seen, removed, spilled)


@factorio
def test_manual_allows_nothing_that_would_stack_two_entities_and_ignores_items():
    """Every pair of ladder entities on one tile: the player's check says yes only where can_fast_replace does too (a rotate, a
    replace, an upgrade), so `manual and not can_fast_replace` never lets create_entity stack two entities.  Items on the ground never matter."""
    names = ["transport-belt", "fast-transport-belt", "underground-belt", "fast-underground-belt", "splitter", "fast-splitter", "inserter",
             "burner-inserter", "long-handed-inserter", "fast-inserter", "pipe", "pipe-to-ground", "storage-tank", "small-electric-pole",
             "medium-electric-pole", "wooden-chest", "iron-chest", "steel-chest", "stone-furnace", "steel-furnace", "assembling-machine-1",
             "assembling-machine-2", "electric-mining-drill", "burner-mining-drill", "offshore-pump", "boiler", "steam-engine", "lab"]
    lst = "{" + ",".join(f'"{n}"' for n in names) + "}"
    with ArenaVecEnv("demo-belt", ArenaConfig(instance_ids=(46,), arenas_per_instance=1)) as env:
        inst, surf = env._instances[0], env.server_status()[0]["surface"]
        mc, fr, gh = ("defines.build_check_type." + k for k in ("manual", "ghost_revive", "ghost_revive"))
        code = f"""
local s = game.surfaces['{surf}']
local names = {lst}
local out = {{}}
local function pos(n) local p = prototypes.entity[n]; return {{x = 3 + p.tile_width/2, y = 3 + p.tile_height/2}} end
for _, a in ipairs(names) do
  local e = s.create_entity{{name=a, position=pos(a), direction=defines.direction.north, force='player'}}
  if not e then out[#out+1] = a .. ' could not be created' else
    for _, b in ipairs(names) do
      local m = s.can_place_entity{{name=b, position=pos(b), direction=defines.direction.north, force='player', build_check_type=defines.build_check_type.manual}}
      local f = s.can_fast_replace{{name=b, position=pos(b), direction=defines.direction.north, force='player'}}
      if m and not f then out[#out+1] = a .. ' -> ' .. b end
    end
    e.destroy()
  end
end
for _, n in ipairs({{'inserter','wooden-chest','pipe','small-electric-pole','stone-furnace','assembling-machine-1','transport-belt','splitter','underground-belt'}}) do
  local p = pos(n)
  s.create_entity{{name='item-on-ground', position=p, stack={{name='iron-ore', count=1}}}}
  local m = s.can_place_entity{{name=n, position=p, direction=defines.direction.north, force='player', build_check_type=defines.build_check_type.manual}}
  local f = s.can_fast_replace{{name=n, position=p, direction=defines.direction.north, force='player'}}
  if not m or f then out[#out+1] = 'item blocks or is fast-replace: ' .. n end
  for _, it in pairs(s.find_entities_filtered{{name='item-on-ground'}}) do it.destroy() end
end
rcon.print(table.concat(out, ' ; '))
"""
        assert inst.lua(code).strip() == ""
        cases = [("inserter", "inserter"), ("transport-belt", "transport-belt"), ("burner-inserter", "inserter"), ("burner-inserter", "fast-inserter"),
                 ("wooden-chest", "iron-chest"), ("stone-furnace", "steel-furnace"), ("pipe", "pipe-to-ground"), ("small-electric-pole", "medium-electric-pole")]
        code2 = f"""
local s = game.surfaces['{surf}']
local out = {{}}
local function pos(n) local p = prototypes.entity[n]; return {{x = 3 + p.tile_width/2, y = 3 + p.tile_height/2}} end
local cases = {{{",".join('{"%s","%s"}' % c for c in cases)}}}
for _, c in ipairs(cases) do
  local e = s.create_entity{{name=c[1], position=pos(c[1]), direction=defines.direction.north, force='player'}}
  local m = s.can_place_entity{{name=c[2], position=pos(c[2]), direction=defines.direction.east, force='player', build_check_type=defines.build_check_type.manual}}
  local f = s.can_fast_replace{{name=c[2], position=pos(c[2]), direction=defines.direction.east, force='player'}}
  if not (m and f) then out[#out+1] = c[1] .. '->' .. c[2] end
  e.destroy()
end
rcon.print(table.concat(out, ' ; '))
"""
        assert inst.lua(code2).strip() == ""


@factorio
def test_a_saved_and_reloaded_server_continues_the_episode():
    level = power_level()
    with ArenaVecEnv(level, ArenaConfig(instance_ids=(48,), arenas_per_instance=4, seed=0)) as env:
        spec = env.spec
        env.reset()
        I = spec.encode_action("inserter", 4, 5, 3)
        C = spec.encode_action("wooden-chest", 5, 5)
        P = spec.encode_action("small-electric-pole", 6, 6)
        scripts = [[I, C, P, None]] * 4
        for t in range(3):
            env.step(script_actions(spec, scripts, t))
        inst = env._instances[0]
        before = inst.call("arena_sense")["s"]
        inst.stop(save=True)
        inst.start(inst.saves_dir / "micro.zip")
        after = inst.call("arena_sense")["s"]  # the plane codes live in storage, the encoder is rebuilt on demand
        assert before == after
        obs, mask, r, done, info = env.step(script_actions(spec, scripts, 3))
        assert done.all() and all(e["stored"] > 5 for e in info["episodes"])


@factorio
def test_the_fused_mark_and_the_skipped_final_sense_change_no_result():
    def episode(iid, **kw):
        level = belt_run_level(3, final_ticks=600)
        with ArenaVecEnv(level, ArenaConfig(instance_ids=(iid,), arenas_per_instance=2, seed=0, **kw)) as env:
            spec = env.spec
            env.reset()
            scripts = [[spec.encode_action("transport-belt", 1 + k, 3 + i, 1) for k in range(3)] for i in range(2)]
            for t in range(3):
                obs, mask, r, done, info = env.step(script_actions(spec, scripts, t))
            return r.tolist(), [e["drained"] for e in info["episodes"]], "final_obs" in info, env.wire_bytes["sense"]
    r1, d1, has1, sense1 = episode(46)
    r2, d2, has2, sense2 = episode(47, final_obs=False)
    assert r1 == r2 and d1 == d2 and d1[0] > 0
    assert has1 and not has2 and sense2 < sense1


def test_a_ghost_revive_task_cannot_have_scheduled_runs(no_game):
    with pytest.raises(ValueError, match="ghost_revive"):
        TaskSpec(name="x", size=8, inventory=(("wooden-chest", 1),), runs=((1, 100),), build_check="ghost_revive")
    TaskSpec(name="x", size=8, inventory=(("wooden-chest", 1),), runs=((1, 100),), build_check="manual")
    TaskSpec(name="x", size=8, inventory=(("wooden-chest", 1),), build_check="ghost_revive")


@factorio
def test_the_powered_plane_of_a_pole_lattice_is_the_union_of_the_supply_areas():
    """The plane is written from cached per-tile strings (the powered records were the cost of a reset with many poles);
    a lattice of nine small poles on a powered network must give exactly the 5 x 5 squares around the poles, clipped, in every arena."""
    task = TaskSpec(name="lattice", size=12, inventory=(("wooden-chest", 1),), placement_steps=1, final_ticks=60, build_check="manual",
                    layout_entities=("small-electric-pole", "electric-energy-interface"))
    poles = [(x, y) for x in (2, 5, 8) for y in (2, 5, 8)]
    layout = [Placement("electric-energy-interface", 10, 10, role="source")] + [Placement("small-electric-pole", x, y) for x, y in poles]
    expect = np.zeros((12, 12), np.float32)
    for x, y in poles:
        expect[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = 1
    with ArenaVecEnv(FixedLevel(task, lambda i: layout), ArenaConfig(instance_ids=(47,), arenas_per_instance=4, seed=0)) as env:
        obs, mask = env.reset()
        pw = env.spec.unflatten(obs).numpy()[:, env.spec.plane("powered")]
        for i in range(4):
            assert np.array_equal(pw[i], expect), f"arena {i}: the powered plane differs from the union of the supply squares"
        obs, mask, r, done, info = env.step(torch.full((4,), int(env.spec.A_DONE)))
        pw = env.spec.unflatten(info["final_obs"]).numpy()[:, env.spec.plane("powered")]
        assert all(np.array_equal(pw[i], expect) for i in range(4))


# ============================================================================================ owner review fixes (slice R2)
@pytest.fixture
def offline(no_game, monkeypatch):
    """An ArenaVecEnv that is built but starts no server: only its Python side is under test."""
    monkeypatch.setattr(ArenaVecEnv, "_start_instance", lambda self, iid: object())


def _own_env(task, level=None):
    return ArenaVecEnv(level or FixedLevel(task), ArenaConfig(instance_ids=(40,), arenas_per_instance=2, seed=0))


def test_an_agent_entity_outside_the_vocabulary_is_refused(offline):
    """The game records every agent==1 entity as the agent's (a_register), so Python must be able to name it: _begin_episode owns only
    vocabulary types, and a removal of any other would arrive with the type NONE."""
    task = TaskSpec(name="own", size=8, inventory=(("wooden-chest", 1),), layout_entities=("iron-chest",))
    env = _own_env(task)
    ore = np.zeros((2, 8, 8), np.uint8)
    good = EpisodeBatch(ore=ore, layout=[[Placement("wooden-chest", 1, 1, agent=True), Placement("iron-chest", 5, 5)], []])
    assert env._validate(good) is good  # scenery is not the agent's
    bad = EpisodeBatch(ore=ore, layout=[[], [Placement("iron-chest", 5, 5, agent=True)]])
    with pytest.raises(ValueError, match="iron-chest.*vocabulary"):
        env._validate(bad)


def test_the_cost_term_charges_only_what_the_policy_placed(offline):
    reward = RewardSpec("stored", "iron-plate", 1.0, cost=(("wooden-chest", 2.0),), cost_weight=0.5)
    task = TaskSpec(name="cost", size=8, inventory=(("wooden-chest", 3),), placement_steps=3, reward=reward)
    env = _own_env(task, FixedLevel(task, lambda i: [Placement("wooden-chest", 1, 1, agent=True)] if i == 0 else []))
    k = env.spec.type_index("wooden-chest")
    env._begin_episode(env._validate(env._generate()), [np.zeros(0)], [np.zeros(0)])
    assert env._ep_spent.tolist() == [0.0, 0.0] and env._own[0, 1, 1] and not env._own[1].any()  # the prefix chest is owned, not charged
    assert env._inv[:, k].tolist() == [2, 3]

    def record(arena, status, x, y):
        rec = np.zeros(2, _me._ARECORD)
        rec["s"], rec["t"] = 255, k
        rec["s"][arena], rec["x"][arena], rec["y"][arena] = status, x, y
        env._apply_records(rec)
    record(0, 3, 1, 1)  # the policy removes the pre-placed chest: no refund, so no negative cost
    assert env._ep_spent.tolist() == [0.0, 0.0]
    record(0, 0, 3, 3)
    record(1, 0, 3, 3)
    assert env._ep_spent.tolist() == [2.0, 2.0] and (reward.cost_weight * env._ep_spent).tolist() == [1.0, 1.0]
    record(0, 3, 3, 3)  # its own chest comes back out: refunded
    assert env._ep_spent.tolist() == [0.0, 2.0]
    # a pre-placed chest of the same type still stands in another arena: place an own one and remove it, it is refunded all the same
    env._begin_episode(env._validate(env._generate()), [np.zeros(0)], [np.zeros(0)])
    record(0, 0, 3, 3)
    assert env._ep_spent[0] == 2.0 and env._own[0, 1, 1]
    record(0, 3, 3, 3)
    assert env._ep_spent.tolist() == [0.0, 0.0] and env._own[0, 1, 1] and env._prefix[0, 1, 1]
    record(0, 3, 1, 1)  # now the prefix chest goes: no refund, the flag is cleared
    assert env._ep_spent[0] == 0.0 and not env._prefix[0].any()
    plain = RewardSpec("stored", "iron-plate", 1.0, cost=(("wooden-chest", 2.0),))  # cost_weight 0 (the default): the term is always 0
    assert plain.cost_weight * env._ep_spent.max() == 0.0


def test_fuel_is_sized_for_burners_listed_only_in_layout_entities(offline):
    def fuel(**kw):
        task = TaskSpec(name="fuel", size=8, inventory=(("wooden-chest", 1),), final_ticks=36000, **kw)
        return _own_env(task).fuel_count
    base = fuel()
    assert base == 5  # the floor: nothing in the arena burns
    assert fuel(layout_entities=("stone-furnace",)) == fuel(fuel_entities=("stone-furnace",)) > base


def test_planes_lua_checks_valid_before_it_reads_a_property_of_an_entity():
    """Reading ``e.type`` of an invalid entity raises in the game: ``e.valid`` must come first in every test of it (review: Enc:power)."""
    text = (REPO / "mod" / "factorio_rl_micro" / "scripts" / "planes.lua").read_text(encoding="utf-8")
    bad = [ln for ln in text.splitlines() if re.search(r"\be\.type\b.*\band\s+e\.valid\b", ln)]
    assert not bad, bad
    assert "e.valid and e.type == SOURCE" in text and "e.valid and e.type == POLE" in text


# ============================================================================== wave 2, slice T: the opt-in engine features (docs/MICRO.md 12.11)
def test_the_new_task_fields_are_off_by_default_and_validated(no_game):
    t = TaskSpec(name="plain", inventory=(("wooden-chest", 1),))
    assert (t.recipes, t.recipe_planes, t.margin, t.n_sinks, t.share_every) == ((), (), 0, 0, 10) and RewardSpec().share == ()
    assert Placement("iron-chest", 0, 0).recipe is None
    inv = (("assembling-machine-1", 1), ("wooden-chest", 1))
    for bad, msg in [(dict(recipes=(("assembling-machine-1", "no-such-recipe"),)), "unknown recipe"),
                     (dict(recipe_planes=("no-such-recipe",)), "unknown recipe"),
                     (dict(recipes=(("stone-furnace", "iron-gear-wheel"),)), "not in the vocabulary"),
                     (dict(recipes=(("assembling-machine-1", "iron-plate"),)), "cannot craft"),  # a smelting recipe: the machine would stay empty
                     (dict(recipes=(("assembling-machine-1", "engine-unit"),)), "not enabled"),  # needs research: the machine would not run
                     (dict(recipe_planes=tuple(f"r{i}" for i in range(17))), "at most 16"),
                     (dict(margin=33), "margin"), (dict(n_sinks=65), "n_sinks"),
                     (dict(reward=RewardSpec("flow_min", "iron-plate")), "flow_min"),
                     (dict(reward=RewardSpec("share")), "share"),
                     (dict(reward=RewardSpec("stored", share=(("stone-furnace", "working"),))), "share"),
                     (dict(reward=RewardSpec("share", share=(("stone-furnace", "asleep"),))), "condition")]:
        with pytest.raises(ValueError, match=msg):
            TaskSpec(name="bad", inventory=inv, **bad)


def test_a_task_that_uses_no_new_feature_keeps_its_spec_and_the_new_features_change_it(no_game):
    base = TaskSpec(name="fp", size=8, inventory=(("assembling-machine-1", 1), ("wooden-chest", 1)), placement_steps=2)
    fp0 = ArenaSpec(base).fingerprint
    assert ArenaSpec(base)._extras() == {}
    for kw in (dict(recipes=(("assembling-machine-1", "iron-gear-wheel"),)), dict(margin=2), dict(n_sinks=2),
               dict(reward=RewardSpec("share", None, 1.0, share=(("stone-furnace", "working"),)))):
        assert ArenaSpec(replace(base, **kw)).fingerprint != fp0, kw
    # recipe planes: one plane per recipe, written by the mod under the code RECIPE + k, cleared when the entity is removed
    s = ArenaSpec(replace(base, recipe_planes=("iron-gear-wheel", "copper-cable")))
    assert s.plane("recipe:copper-cable") == s.plane("recipe:iron-gear-wheel") + 1 and s.n_planes == ArenaSpec(base).n_planes + 2
    assert s.code_to_plane[PLANE_CODE["RECIPE"] + 1] == s.plane("recipe:copper-cable") and s.code_to_plane[PLANE_CODE["RECIPE"] + 2] == -1
    assert s.plane("recipe:iron-gear-wheel") in s.entity_planes


def test_layout_checks_of_the_margin_the_agent_window_and_the_sink_count(offline):
    task = TaskSpec(name="own2", size=8, margin=3, n_sinks=1, inventory=(("wooden-chest", 1),), layout_entities=("iron-chest",),
                    reward=RewardSpec("flow_min", "iron-plate"))
    env = _own_env(task)
    ore = np.zeros((2, 8, 8), np.uint8)
    sink = Placement("wooden-chest", 5, 5, role="sink")
    ok = EpisodeBatch(ore=ore, layout=[[sink, Placement("iron-chest", -3, 0), Placement("iron-chest", 10, 10)], [sink]])
    assert env._validate(ok) is ok  # scenery may stand anywhere in the arena: the window plus 3 tiles on every side
    for lay, msg in [([sink, Placement("iron-chest", -4, 0)], "outside the arena"), ([sink, Placement("iron-chest", 8 + 3, 0)], "outside the arena"),
                     ([sink, Placement("wooden-chest", -1, 0, agent=True)], "outside the window"), ([], "1 sinks per arena"),
                     ([sink, Placement("wooden-chest", 0, 0, role="sink")], "1 sinks per arena")]:
        with pytest.raises(ValueError, match=msg):
            env._validate(EpisodeBatch(ore=ore, layout=[lay, [sink]]))


def test_the_lua_plane_codes_include_the_recipe_planes():
    text = (REPO / "mod" / "factorio_rl_micro" / "scripts" / "planes.lua").read_text(encoding="utf-8")
    assert re.search(r"RECIPE = (\d+),", text).group(1) == str(PLANE_CODE["RECIPE"]) and PLANE_CODE["RECIPE"] > PLANE_CODE["FLUID"] + 7


GEAR = "iron-gear-wheel"


def recipe_task():
    return TaskSpec(name="recipes", size=10, vocabulary=("assembling-machine-1", "wooden-chest"), inventory=(("assembling-machine-1", 1),),
                    placement_steps=3, final_ticks=60, recipes=(("assembling-machine-1", GEAR),), recipe_planes=(GEAR, "copper-cable"))


@factorio
def test_a_recipe_is_set_by_the_task_and_shown_in_its_plane():
    """Scenery with an explicit recipe, an agent-placed machine, a reverse-curriculum prefix machine and plain scenery: the game holds the
    recipe, the recipe plane shows it, and removing the machine clears the plane."""
    am = "assembling-machine-1"
    layouts = [lambda: [Placement(am, 4, 4, recipe="copper-cable")], lambda: [], lambda: [Placement(am, 1, 1, agent=True)], lambda: [Placement(am, 6, 6)]]
    level = FixedLevel(recipe_task(), lambda i: layouts[i]())
    with ArenaVecEnv(level, ArenaConfig(instance_ids=(47,), arenas_per_instance=4, seed=0)) as env:
        spec = env.spec
        g, c = spec.plane(f"recipe:{GEAR}"), spec.plane("recipe:copper-cable")
        obs, mask = env.reset()
        pl = spec.unflatten(obs).numpy()
        assert [int(pl[i, g].sum()) for i in range(4)] == [0, 0, 9, 0] and [int(pl[i, c].sum()) for i in range(4)] == [9, 0, 0, 0]
        assert pl[2, g, 1:4, 1:4].all() and pl[0, c, 4:7, 4:7].all()
        truth = {e["env"]: [x.get("recipe") for x in e["entities"] if x["name"] == am] for e in env.ground_truth()}
        assert truth == {0: ["copper-cable"], 1: [], 2: [GEAR], 3: [None]}  # an explicit recipe wins; a scenery machine without one has none
        place = spec.encode_action(am, 5, 5)
        obs, mask, r, done, info = env.step(torch.tensor([spec.A_DONE, place, spec.A_DONE, spec.A_DONE]))
        pl = spec.unflatten(obs).numpy()
        assert pl[1, g, 5:8, 5:8].all() and pl[1, g].sum() == 9 and pl[1, c].sum() == 0
        assert [x.get("recipe") for x in env.ground_truth([1])[0]["entities"] if x["name"] == am] == [GEAR]
        obs, mask, r, done, info = env.step(torch.tensor([spec.A_DONE, spec.encode_remove(6, 6), spec.A_DONE, spec.A_DONE]))
        assert spec.unflatten(obs).numpy()[1, g].sum() == 0  # the removal cleared the plane (the machine is the agent's)


def sink_split_task(n_sinks=2, source="flow_min"):
    return TaskSpec(name="split", size=10, vocabulary=("burner-inserter", "wooden-chest"), inventory=(("wooden-chest", 1),), placement_steps=1,
                    final_ticks=1800, n_sinks=n_sinks, reward=RewardSpec(source, "iron-plate", 1.0), items=("iron-plate",),
                    layout_entities=("burner-inserter",))


@factorio
def test_per_sink_counters_report_every_sink_and_flow_min_is_the_lowest():
    """One source chest, two sink chests, one inserter to each (arena 0) or to one only (arena 1).  The sum of the sinks is what ``flow`` would
    pay; ``flow_min`` pays the lowest, so a layout that serves one sink scores 0."""
    def lay(i):
        out = [Placement("wooden-chest", 4, 5, items=(("iron-plate", 400),)), Placement("burner-inserter", 5, 5, 3),
               Placement("wooden-chest", 6, 5, role="sink")]
        return out + [Placement("burner-inserter", 3, 5, 1), Placement("wooden-chest", 2, 5, role="sink")] if i == 0 else \
            out + [Placement("wooden-chest", 2, 5, role="sink")]
    with ArenaVecEnv(FixedLevel(sink_split_task(), lay), ArenaConfig(instance_ids=(48,), arenas_per_instance=2, seed=0)) as env:
        env.reset()
        eps = finish(env)["episodes"]
        a, b = eps
        assert a["sinks"][0] > 5 and a["sinks"][1] > 5 and abs(a["sinks"][0] - a["sinks"][1]) <= 1, a  # both served: 1800 ticks = 30 s at 0.79 items/s
        assert b["sinks"][0] > 5 and b["sinks"][1] == 0, b
        assert a["sink"] == sum(a["sinks"]) and b["sink"] == sum(b["sinks"])  # the old counter is the sum
        per_min = 3600 / 1800
        assert a["value"] == min(a["sinks"]) * per_min and b["value"] == 0.0 and a["flow"] == a["sink"] * per_min
        assert "sinks" in a and env.spec.task.n_sinks == 2


def margin_task(margin=4):
    return TaskSpec(name="margin", size=8, margin=margin, vocabulary=("burner-inserter", "wooden-chest"),
                    inventory=(("burner-inserter", 1), ("wooden-chest", 1)), placement_steps=3, final_ticks=1200,
                    reward=RewardSpec("stored", "iron-plate", 0.1), items=("iron-plate",))


@factorio
def test_an_arena_larger_than_the_window_holds_scenery_outside_it_and_the_mask_stays_exact():
    """The window is 8 x 8 inside an arena of 16 x 16.  The plate chest stands OUTSIDE the window (x = -1, in the margin): it is in no
    plane, the agent's inserter on the window edge picks from it and its chest inside the window stores the plates; the mask equals the
    game's answer for every action (brute force), and the arena pitch is arena side plus gap."""
    src = lambda i: [Placement("wooden-chest", -1, 3, items=(("iron-plate", 100),)), Placement("wooden-chest", 10, 3)]  # noqa: E731
    with ArenaVecEnv(FixedLevel(margin_task(), src), ArenaConfig(instance_ids=(49,), arenas_per_instance=4, seed=0)) as env:
        spec = env.spec
        obs, mask = env.reset()
        pl = spec.unflatten(obs).numpy()
        assert pl[:, spec.plane("fixed")].sum() == 0 and pl[:, spec.plane("occ:wooden-chest")].sum() == 0  # outside the window: not observed
        assert (env.brute_force_mask() == mask.numpy()).all()
        truth = env.ground_truth()
        o = [t["origin"] for t in truth]
        assert o[1][0] - o[0][0] == 8 + 2 * 4 + env.gap and o[2][1] - o[0][1] == 8 + 2 * 4 + env.gap  # 2 x 2 arenas of side 8 + 2 * margin
        chests = [x for x in truth[0]["entities"] if x["name"] == "wooden-chest"]
        assert sorted(round(x["x"], 1) for x in chests) == [-0.5, 10.5]  # positions relative to the window origin: outside it on both sides
        scripts = [[spec.encode_action("burner-inserter", 0, 3, 3), spec.encode_action("wooden-chest", 1, 3), None]] * 4
        for t in range(3):
            obs, mask, r, done, info = env.step(script_actions(spec, scripts, t))
            if not done.all():
                assert (env.brute_force_mask() == mask.numpy()).all()
        assert all(e["stored"] > 5 and e["invalid"] == 0 for e in info["episodes"]), info["episodes"][0]  # 1200 ticks, 0.79 items/s: about 15


def share_task():
    return TaskSpec(name="share", size=8, inventory=(("wooden-chest", 1),), placement_steps=1, final_ticks=3600, free_fuel=False,
                    reward=RewardSpec("share", None, 1.0, share=(("stone-furnace", "working"),)), items=("coal", "iron-ore"),
                    layout_entities=("stone-furnace",))


@factorio
def test_the_share_source_counts_the_part_of_the_window_a_machine_was_working():
    """Four furnaces: coal and ore for the whole window, ore without coal, ore with ONE coal (it burns for fuel value / power of the
    furnace, from the dump: about 2667 of the 3600 ticks), coal without ore.  The share is working samples over samples."""
    ore, coal = ("iron-ore", 50), ("coal", 1)
    lay = lambda i: [Placement("stone-furnace", 2, 2, items=[(ore, ("coal", 20)), (ore,), (ore, coal), (("coal", 20),)][i])]  # noqa: E731
    with ArenaVecEnv(FixedLevel(share_task(), lay), ArenaConfig(instance_ids=(47,), arenas_per_instance=4, seed=0)) as env:
        env.reset()
        eps = finish(env)["episodes"]
        nums = task_numbers()
        one_coal = nums["fuel_joules"] / entity_info(["stone-furnace"])["stone-furnace"].burner_w * 60 / 3600  # share of the window one coal lasts
        sh = [e["share"] for e in eps]
        assert sh[0] > 0.98 and sh[1] == 0.0 and sh[3] == 0.0, sh
        assert abs(sh[2] - one_coal) < 0.02, (sh[2], one_coal)
        assert all(abs(e["share_samples"] - 3600 / 10) <= 1 for e in eps) and [e["value"] for e in eps] == sh
        assert eps[0]["smelted"] > 15 and eps[1]["smelted"] == 0  # the share agrees with the plates the furnaces made


def test_the_collect_reply_has_one_counter_per_sink_and_the_share_pair(offline):
    """The wire format of arena_collect: 5 counters, then one per sink chest, then (share only) hits and samples, 6 hex digits each."""
    share = RewardSpec("share", None, 1.0, share=(("boiler", "fuelled"),))
    for kw, n in [({}, 5), (dict(n_sinks=3), 8), (dict(reward=share), 7), (dict(n_sinks=2, reward=share), 9)]:
        task = TaskSpec(name="wire", size=6, inventory=(("wooden-chest", 1),), **kw)
        assert _own_env(task).n_counters == n


def edge_task(margin=4):
    return TaskSpec(name="edge", size=8, margin=margin, vocabulary=("assembling-machine-1", "wooden-chest"),
                    inventory=(("assembling-machine-1", 1), ("wooden-chest", 1)), placement_steps=3, final_ticks=60,
                    reward=RewardSpec("stored", "iron-plate", 0.1), items=("iron-plate",))


@factorio
def test_a_multi_tile_entity_under_a_margin_is_never_allowed_to_stick_out_of_the_window():
    """8 x 8 window, margin 4, a 3 x 3 machine: with the margin the tiles beyond the window are ground, so the game would accept an anchor
    whose footprint leaves the window (the mask once allowed all 28 of them and the step crashed).  No such bit at reset, none after a
    placement, and the mask equals brute force at both moments."""
    am = "assembling-machine-1"
    with ArenaVecEnv(FixedLevel(edge_task()), ArenaConfig(instance_ids=(49,), arenas_per_instance=2, seed=0)) as env:
        spec = env.spec
        obs, mask = env.reset()
        m = mask.numpy()
        assert (env.brute_force_mask() == m).all()
        c = spec.channel_index(am, 0, None)  # encode_action refuses the anchors the mask must refuse, so index them by hand
        edge = [c * 64 + y * 8 + x for x in range(8) for y in range(8) if x + 3 > 8 or y + 3 > 8]
        inside = [spec.encode_action(am, x, y) for x in range(6) for y in range(6)]
        assert len(edge) == 64 - 36 and not m[:, edge].any() and m[:, inside].all()
        obs, mask, r, done, info = env.step(torch.tensor([spec.encode_action("wooden-chest", 7, 3)] * 2))
        assert (env.brute_force_mask() == mask.numpy()).all() and not mask.numpy()[:, edge].any()
        # the edge anchor the mask now refuses is also refused by the game: the step is counted invalid, nothing is placed outside
        obs, mask, r, done, info = env.step(torch.tensor([c * 64 + 7 * 8 + 7] * 2))  # not in the mask: counted invalid, nothing placed
        assert (env.brute_force_mask() == mask.numpy()).all() and not mask.numpy()[:, edge].any()


@factorio
def test_a_recipe_the_machine_cannot_use_fails_loudly_in_the_game():
    """What TaskSpec validation lets through (a layout placement and a spec edited after construction) is still refused by the mod: a
    smelting recipe on an assembling machine leaves it without a recipe, an unresearched recipe leaves it idle."""
    am = "assembling-machine-1"
    with pytest.raises(Exception, match="recipe"):
        with ArenaVecEnv(FixedLevel(recipe_task(), lambda i: [Placement(am, 4, 4, recipe="iron-plate")]),
                         ArenaConfig(instance_ids=(47,), arenas_per_instance=1, seed=0)) as env:
            env.reset()
    task = recipe_task()
    object.__setattr__(task, "recipes", ((am, "engine-unit"),))  # bypasses the pure check on purpose
    with pytest.raises(Exception, match="not enabled"):
        with ArenaVecEnv(FixedLevel(task), ArenaConfig(instance_ids=(47,), arenas_per_instance=1, seed=0)) as env:
            env.reset()
