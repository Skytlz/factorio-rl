"""MacroVecEnv bookkeeping, tested against a trivial fake backend (no game, no simulator)."""
import pytest
import torch

from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv
from factorio_rl.spec import MacroCodec, MacroSpec, RewardConfig, TICKS_PER_SECOND


class FakeBackend:
    """Time passes per action duration; the rocket is 'ready' after 100 s; LAUNCH wins."""

    def __init__(self, codec: MacroCodec, num_envs: int):
        self.codec, self.num_envs, self.device = codec, num_envs, torch.device("cpu")
        self.t = torch.zeros(num_envs)
        self.launched = torch.zeros(num_envs, dtype=torch.bool)
        self.resets = 0
        self.parts_rate = None

    def reset(self, env_ids=None):
        ids = torch.arange(self.num_envs) if env_ids is None else env_ids
        self.t[ids] = 0.0
        self.launched[ids] = False
        self.resets += len(ids)

    def raw(self):
        raw = self.codec.blank_raw(self.num_envs)
        raw.t = self.t.clone()
        raw.rocket_ready = self.t >= 100.0
        raw.launched = self.launched.clone()
        if self.parts_rate is not None:  # slow, steady progress (rocket parts per second)
            raw.rocket_parts = (self.t * self.parts_rate).to(raw.rocket_parts.dtype)
        return raw

    def step(self, actions):
        self.t += self.codec.action_ticks[actions].float() / TICKS_PER_SECOND
        self.launched |= actions == self.codec.spec.A_LAUNCH

    def close(self):
        pass


@pytest.fixture(scope="module")
def codec():
    return MacroCodec(MacroSpec())


def test_time_reward_termination_and_autoreset(codec):
    spec = codec.spec
    env = MacroVecEnv(FakeBackend(codec, 3), codec, EnvConfig(max_game_seconds=1e9, max_steps=10**9))
    obs, mask = env.reset()
    assert obs.shape == (3, env.obs_dim) and mask.shape == (3, env.n_actions)
    assert not mask[:, spec.A_LAUNCH].any()
    a = torch.tensor([spec.A_WAIT_LONG, spec.A_WAIT, spec.A_WAIT])
    obs, mask, r, done, info = env.step(a)
    c = codec.rw.time_per_second
    assert r.tolist() == pytest.approx([-60 * c, -10 * c, -10 * c])
    assert not done.any() and "final_obs" not in info
    env.step(a)  # env 0 is now at 120 s -> rocket ready
    assert env.mask[0, spec.A_LAUNCH] and not env.mask[1, spec.A_LAUNCH]
    a = torch.tensor([spec.A_LAUNCH, spec.A_WAIT, spec.A_WAIT])
    obs, mask, r, done, info = env.step(a)
    assert done.tolist() == [True, False, False] and info["terminated"].tolist() == [True, False, False]
    assert r[0].item() == pytest.approx(codec.rw.launch - codec.rw.time_per_second * 1.0)
    ep = info["episodes"][0]
    assert ep["launched"] and ep["length"] == 3 and ep["game_hours"] == pytest.approx(121 / 3600)
    assert ep["return"] == pytest.approx(codec.rw.launch - codec.rw.time_per_second * 121)
    # auto-reset: env 0 starts over, the others keep running
    assert env.raw.t.tolist() == pytest.approx([0.0, 30.0, 30.0])
    assert not env.mask[0, spec.A_LAUNCH]
    assert info["final_obs"].shape == obs.shape and not torch.equal(info["final_obs"][0], obs[0])
    assert env.ep_len.tolist() == [0, 3, 3]
    # the first step of the new episode is rewarded like any other (no leakage from the old one)
    _, _, r, _, _ = env.step(torch.full((3,), spec.A_WAIT))
    assert r.tolist() == pytest.approx([-10 * c, -10 * c, -10 * c])


def test_truncation_and_invalid_actions(codec):
    spec = codec.spec
    env = MacroVecEnv(FakeBackend(codec, 2), codec, EnvConfig(max_game_seconds=25.0, max_steps=10**9))
    env.reset()
    # LAUNCH is invalid at t=0: it must be replaced by WAIT, counted, and never reach the backend
    obs, mask, r, done, info = env.step(torch.tensor([spec.A_LAUNCH, spec.A_WAIT]))
    assert env.backend.launched.sum() == 0 and env.ep_invalid.tolist() == [1, 0]
    assert env.raw.t.tolist() == pytest.approx([10.0, 10.0])
    env.step(torch.full((2,), spec.A_WAIT))
    obs, mask, r, done, info = env.step(torch.full((2,), spec.A_WAIT))
    assert done.all() and info["truncated"].all() and not info["terminated"].any()
    assert [e["invalid"] for e in info["episodes"]] == [1, 0]
    assert env.ep_invalid.tolist() == [0, 0]

    env = MacroVecEnv(FakeBackend(codec, 2), codec, EnvConfig(max_game_seconds=1e9, max_steps=2))
    env.reset()
    env.step(torch.full((2,), spec.A_WAIT))
    _, _, _, done, info = env.step(torch.full((2,), spec.A_WAIT))
    assert done.all() and info["truncated"].all()


def test_time_limit_can_be_a_real_end(codec):
    """time_limit_terminal: the game-time limit terminates the episode (no bootstrap); the decision limit still
    truncates."""
    spec = codec.spec
    env = MacroVecEnv(FakeBackend(codec, 2), codec, EnvConfig(max_game_seconds=25.0, max_steps=10**9, time_limit_terminal=True))
    env.reset()
    for _ in range(2):
        _, _, _, done, info = env.step(torch.full((2,), spec.A_WAIT))
        assert not done.any()
    _, _, _, done, info = env.step(torch.full((2,), spec.A_WAIT))
    assert done.all() and info["terminated"].all() and not info["truncated"].any()
    assert not any(e["launched"] for e in info["episodes"])  # an end, not a launch
    env = MacroVecEnv(FakeBackend(codec, 2), codec, EnvConfig(max_game_seconds=1e9, max_steps=2, time_limit_terminal=True))
    env.reset()
    env.step(torch.full((2,), spec.A_WAIT))
    _, _, _, done, info = env.step(torch.full((2,), spec.A_WAIT))
    assert done.all() and info["truncated"].all() and not info["terminated"].any()


def test_action_cost_is_paid_by_active_decisions_only():
    """RewardConfig.action_cost: every action but WAIT and WAIT_LONG pays it (term "action"); a cost term, so the
    stall clock ignores it."""
    spec = MacroSpec()
    plain, costly = MacroCodec(spec), MacroCodec(spec, reward=RewardConfig(action_cost=0.01))
    acts = torch.tensor([spec.A_WAIT, spec.A_WAIT_LONG, spec.mine_slice.start, spec.A_WAIT])
    r = {}
    for name, c in (("plain", plain), ("costly", costly)):
        env = MacroVecEnv(FakeBackend(c, 4), c, EnvConfig(max_game_seconds=1e9, max_steps=10**9))
        env.reset()
        _, _, r[name], _, info = env.step(acts)
        if name == "costly":
            assert info["terms"]["action"].tolist() == pytest.approx([0.0, 0.0, -0.01, 0.0])
        else:
            assert "action" not in info["terms"]
    assert (r["costly"] - r["plain"]).tolist() == pytest.approx([0.0, 0.0, -0.01, 0.0])
    from factorio_rl.envs.macro_vec import COST_TERMS
    assert "action" in COST_TERMS


def test_action_cost_schedule_moves_linearly_with_training_progress():
    """RewardConfig.action_cost_final: MacroCodec.set_progress moves the cost from action_cost to action_cost_final
    between the two progress fractions, and the env pays the current value; without a final value it stays put."""
    spec = MacroSpec()
    c = MacroCodec(spec, reward=RewardConfig(action_cost=0.002, action_cost_final=0.01,
                                             action_cost_ramp_start=0.25, action_cost_ramp_end=0.5))
    assert c.cur_action_cost == pytest.approx(0.002)
    for frac, want in ((0.0, 0.002), (0.25, 0.002), (0.375, 0.006), (0.5, 0.01), (1.0, 0.01)):
        assert c.set_progress(frac) == pytest.approx(want)
    env = MacroVecEnv(FakeBackend(c, 2), c, EnvConfig(max_game_seconds=1e9, max_steps=10**9))
    env.reset()
    c.set_progress(0.375)
    _, _, _, _, info = env.step(torch.tensor([spec.mine_slice.start, spec.A_WAIT]))
    assert info["terms"]["action"].tolist() == pytest.approx([-0.006, 0.0])
    fixed = MacroCodec(spec, reward=RewardConfig(action_cost=0.002))
    assert fixed.set_progress(0.9) == pytest.approx(0.002)


def test_stall_truncation(codec):
    """Episodes without any positive reward term for `stall_seconds` are truncated."""
    spec = codec.spec
    env = MacroVecEnv(FakeBackend(codec, 2), codec, EnvConfig(max_game_seconds=1e9, max_steps=10**9, stall_seconds=120.0))
    env.reset()
    a = torch.full((2,), spec.A_WAIT_LONG)
    _, _, _, done, info = env.step(a)
    assert not done.any()
    _, _, _, done, info = env.step(a)  # 120 s without progress
    assert done.all() and info["truncated"].all() and info["stalled"].all()
    assert all(e["stalled"] for e in info["episodes"])
    # after the auto-reset the stall clock starts again
    _, _, _, done, _ = env.step(a)
    assert not done.any()
    # progress resets the clock: env 0 launches (reward) and terminates, env 1 stalls
    env = MacroVecEnv(FakeBackend(codec, 2), codec, EnvConfig(max_game_seconds=1e9, max_steps=10**9, stall_seconds=150.0))
    env.reset()
    env.step(a)
    _, _, _, done, info = env.step(a)
    assert not done.any()
    _, _, _, done, info = env.step(torch.tensor([spec.A_LAUNCH, spec.A_WAIT_LONG]))
    assert info["terminated"].tolist() == [True, False] and info["truncated"].tolist() == [False, True]
    assert info["stalled"].tolist() == [False, True]


def test_costs_do_not_hide_progress_from_the_stall_clock():
    """The cost of a decision is larger than the progress of one step of slow research or rocket
    building.  The stall clock must see that progress all the same: when it compared the sum of
    all terms with zero, a policy that paid a decision cost was cut off 45 game minutes after its
    last technology - in the middle of the rocket-silo research (runs/sim_defence_v3)."""
    spec = MacroSpec()
    codec = MacroCodec(spec, reward=RewardConfig(decision=0.003))
    be = FakeBackend(codec, 2)
    be.parts_rate = torch.tensor([1e-4, 0.0])  # env 0: 0.4 * 1e-4 * 10 s = 0.0004 reward per WAIT; env 1: nothing
    env = MacroVecEnv(be, codec, EnvConfig(max_game_seconds=1e9, max_steps=10**9, stall_seconds=30.0))
    env.reset()
    a = torch.full((2,), spec.A_WAIT)
    for _ in range(2):
        _, _, reward, done, info = env.step(a)
        assert not done.any() and (reward < 0).all()  # the decision cost outweighs the progress of the step
        assert info["terms"]["decision"].tolist() == pytest.approx([-0.003, -0.003])
    _, _, _, done, info = env.step(a)  # 30 s: env 1 has stalled, env 0 is making its rocket
    assert done.tolist() == [False, True] and info["stalled"].tolist() == [False, True]


def test_a_backend_of_another_spec_is_refused(codec):
    """Mask, observation and reward come from the codec, the dynamics from the backend: both have to be built from
    the same spec.  A variant that changes no tensor shape (research switching) would otherwise run under the other
    one's mask, and what the mask offers would silently not happen."""
    spec = codec.spec
    be = FakeBackend(codec, 2)
    be.spec = MacroSpec(spec.gd, research_switch=True)
    with pytest.raises(ValueError, match="different specs"):
        MacroVecEnv(be, codec)
    be.spec = MacroSpec(spec.gd, defence=True)
    with pytest.raises(ValueError, match="different specs"):
        MacroVecEnv(be, codec)
    be.spec = MacroSpec(spec.gd)  # the same MDP, built a second time
    assert be.spec is not spec and MacroVecEnv(be, codec).spec is spec
    assert MacroVecEnv(FakeBackend(codec, 2), codec).spec is spec  # (a backend that names no spec is taken on trust)


def _with_spec(be, spec):
    be.spec = spec
    return be


def test_a_backend_of_another_logistics_stage_is_refused(codec):
    """The variant adds items and kinds, so the tensor shapes differ; a backend that names a spec is still checked."""
    spec = codec.spec
    be = FakeBackend(codec, 2)
    for other in (MacroSpec(spec.gd, logistics="inserters"), MacroSpec(spec.gd, defence=True, logistics="inserters")):
        be.spec = other
        with pytest.raises(ValueError, match="different specs"):
            MacroVecEnv(be, codec)
    lcodec = MacroCodec(MacroSpec(spec.gd, logistics="inserters"))
    be.spec = MacroSpec(spec.gd, logistics="belts", _unlanded=True)
    with pytest.raises(ValueError, match="different specs"):
        MacroVecEnv(be, lcodec)
    be.spec = MacroSpec(spec.gd, logistics="inserters")  # the same MDP, built a second time
    assert MacroVecEnv(_with_spec(FakeBackend(lcodec, 2), be.spec), lcodec).spec is lcodec.spec


def test_step_limit_as_a_real_end_with_the_budget_in_the_observation(codec):
    """EnvConfig.step_limit_terminal: the decision limit terminates (no bootstrap), and the share of the budget used
    is the last feature of the observation - of the final observation too; the default layout is its prefix."""
    spec = codec.spec
    plain = MacroVecEnv(FakeBackend(codec, 2), codec, EnvConfig(max_game_seconds=1e9, max_steps=4))
    env = MacroVecEnv(FakeBackend(codec, 2), codec, EnvConfig(max_game_seconds=1e9, max_steps=4, step_limit_terminal=True))
    assert env.obs_dim == plain.obs_dim + 1
    o0, _ = plain.reset()
    obs, _ = env.reset()
    assert torch.equal(obs[:, :-1], o0) and obs[:, -1].tolist() == [0.0, 0.0]
    a = torch.full((2,), spec.A_WAIT)
    for used in (0.25, 0.5, 0.75):
        obs, _, _, done, info = env.step(a)
        assert not done.any() and obs[:, -1].tolist() == pytest.approx([used, used])
    obs, _, _, done, info = env.step(a)
    assert done.all() and info["terminated"].all() and not info["truncated"].any()
    assert info["final_obs"][:, -1].tolist() == [1.0, 1.0] and obs[:, -1].tolist() == [0.0, 0.0]
    for _ in range(4):  # the plain env truncates at the same step
        _, _, _, done, info = plain.step(a)
    assert done.all() and info["truncated"].all() and not info["terminated"].any()


@pytest.mark.parametrize("terminal", [False, True])
def test_truncate_next_is_a_truncation_whatever_the_limits_are(codec, terminal):
    """MacroVecEnv.truncate_next cuts the marked episodes in the next step as truncations and leaves the step counter
    true (the staggered first episodes must not look like the end of the decision budget)."""
    spec = codec.spec
    env = MacroVecEnv(FakeBackend(codec, 3), codec, EnvConfig(max_game_seconds=1e9, max_steps=100, step_limit_terminal=terminal))
    env.reset()
    a = torch.full((3,), spec.A_WAIT)
    env.step(a)
    env.truncate_next(torch.tensor([False, True, False]))
    _, _, _, done, info = env.step(a)
    assert done.tolist() == [False, True, False] and info["truncated"].tolist() == [False, True, False]
    assert not info["terminated"].any() and info["episodes"][0]["length"] == 2
    if terminal:
        assert info["final_obs"][1, -1].item() == pytest.approx(0.02)
    _, _, _, done, _ = env.step(a)  # the mark is used up
    assert not done.any() and env.ep_len.tolist() == [3, 1, 3]


def test_stagger_cuts_first_episodes_as_truncations_where_the_step_limit_is_terminal(codec):
    """EpisodeStagger on a MacroVecEnv with step_limit_terminal: its forced cuts stay truncations (bootstrapped),
    the limit itself terminates."""
    from factorio_rl.agent.ppo import EpisodeStagger

    spec = codec.spec
    env = MacroVecEnv(FakeBackend(codec, 64), codec, EnvConfig(max_game_seconds=1e9, max_steps=20, step_limit_terminal=True))
    env.reset()
    st = EpisodeStagger.create(env, torch.Generator().manual_seed(0))
    budget = st.step_budget.long()
    a = torch.full((64,), spec.A_WAIT)
    secs = env.action_seconds(a)
    first = torch.ones(64, dtype=torch.bool)
    for t in range(1, 41):
        st.before_step(secs)
        _, _, _, done, info = env.step(a)
        st.after_step(done)
        cut = torch.tensor(st.take_forced())
        early = first & (budget == t) & (budget < 20)  # a budget of the whole limit ends at the limit: a real end
        assert torch.equal(info["truncated"], early) and torch.equal(cut & done, first & (budget == t))
        assert torch.equal(info["terminated"], done & ~early)  # the limit itself: a real end
        first &= ~done
    assert not st.active
