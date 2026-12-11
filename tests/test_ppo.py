"""PPO agent: masking, GAE, normalisers, checkpoints and real learning on toy vector envs (CPU only)."""
import csv
import math

import numpy as np
import pytest
import torch

from factorio_rl.agent import PPO, PPOConfig, Policy, ReturnScaler, compute_gae, evaluate, schedule, summarize_episodes
from factorio_rl.agent import distributions as D
from factorio_rl.agent.model import ActorCritic
from factorio_rl.agent.ppo import EpisodeStagger
from factorio_rl.agent.toy_envs import (ConstRewardEnv, DummyVecEnv, RateEnv, SometimesValidEnv, TechTreeEnv,
                                        random_valid_actions)


@pytest.fixture(autouse=True, scope="module")
def _few_threads():
    """Small batches: a handful of threads is faster than all cores (and friendlier to a shared machine)."""
    n = torch.get_num_threads()
    torch.set_num_threads(min(4, n))
    yield
    torch.set_num_threads(n)


def small_cfg(**kw) -> PPOConfig:
    base = dict(rollout_len=32, minibatch_size=2048, hidden_size=64, num_layers=2, lr=3e-3, log_interval=0, save_interval=0)
    base.update(kw)
    return PPOConfig(**base)


# =============================================================================== GAE
def test_gae_hand_computed_continue_truncate_terminate():
    """gamma = 0.5, lambda = 0.5; three envs with the same rewards / values:
    env 0 never ends, env 1 is truncated at t=1 (bootstrap from V(final_obs) = 4), env 2 terminates at t=1."""
    rewards = torch.tensor([[1.0] * 3, [2.0] * 3, [3.0] * 3])
    values = torch.tensor([[0.5] * 3, [1.0] * 3, [1.5] * 3])
    last_value = torch.tensor([2.0, 2.0, 2.0])
    F, T_ = False, True
    truncated = torch.tensor([[F, F, F], [F, T_, F], [F, F, F]])
    terminated = torch.tensor([[F, F, F], [F, F, T_], [F, F, F]])
    final_values = torch.full((3, 3), 99.0)  # garbage everywhere except where an env was truncated
    final_values[1, 1] = 4.0
    adv, ret = compute_gae(rewards, values, last_value, terminated, truncated, final_values, 0.5, 0.5)
    # t=2 (all envs): delta = 3 + 0.5 * 2 - 1.5 = 2.5
    # env 0: t=1: delta = 2 + 0.5 * 1.5 - 1 = 1.75, A = 1.75 + 0.25 * 2.5 = 2.375
    #        t=0: delta = 1 + 0.5 * 1.0 - 0.5 = 1.0, A = 1.0 + 0.25 * 2.375 = 1.59375
    # env 1: t=1: delta = 2 + 0.5 * 4.0 - 1 = 3.0 (bootstrap from the final observation), trace cut
    #        t=0: A = 1.0 + 0.25 * 3.0 = 1.75
    # env 2: t=1: delta = 2 + 0 - 1 = 1.0 (terminal state has value 0), trace cut
    #        t=0: A = 1.0 + 0.25 * 1.0 = 1.25
    expect = torch.tensor([[1.59375, 1.75, 1.25], [2.375, 3.0, 1.0], [2.5, 2.5, 2.5]])
    assert torch.allclose(adv, expect, atol=1e-6)
    assert torch.allclose(ret, expect + values, atol=1e-6)


def test_gae_variable_discounts_semi_mdp():
    """lambda = 1 gives plain discounted returns; per-step discounts 0.5, 1.0, 0.25, bootstrap value 10."""
    rewards = torch.ones(3, 1)
    values = torch.zeros(3, 1)
    disc = torch.tensor([[0.5], [1.0], [0.25]])
    no = torch.zeros(3, 1, dtype=torch.bool)
    adv, ret = compute_gae(rewards, values, torch.tensor([10.0]), no, no, torch.zeros(3, 1), disc, 1.0)
    # G2 = 1 + 0.25 * 10 = 3.5 ; G1 = 1 + 1.0 * 3.5 = 4.5 ; G0 = 1 + 0.5 * 4.5 = 3.25
    assert torch.allclose(ret[:, 0], torch.tensor([3.25, 4.5, 3.5]))
    assert torch.allclose(adv, ret)


def _gae_forward_view(rewards, values, last_value, terminated, truncated, final_values, discounts, lam):
    """Slow reference straight from the definition: A_t = sum_l (prod_{j<l} disc_{t+j} lam) delta_{t+l}."""
    T, B = rewards.shape
    adv = torch.zeros(T, B, dtype=torch.float64)
    for b in range(B):
        for t in range(T):
            total, weight, k = 0.0, 1.0, t
            while k < T:
                if terminated[k, b]:
                    v_next = 0.0
                elif truncated[k, b]:
                    v_next = float(final_values[k, b])
                else:
                    v_next = float(last_value[b]) if k == T - 1 else float(values[k + 1, b])
                total += weight * (float(rewards[k, b]) + float(discounts[k, b]) * v_next - float(values[k, b]))
                if terminated[k, b] or truncated[k, b]:
                    break
                weight *= float(discounts[k, b]) * lam
                k += 1
            adv[t, b] = total
    return adv


def test_gae_matches_forward_view_reference():
    g = torch.Generator().manual_seed(0)
    T, B = 17, 6
    r = lambda *s: torch.rand(*s, generator=g, dtype=torch.float64)
    rewards, values, last, final = r(T, B) * 2 - 0.5, r(T, B) * 3, r(B) * 3, r(T, B) * 3
    disc = 0.9 ** (r(T, B) * 6)
    end = r(T, B) < 0.2
    terminated = end & (r(T, B) < 0.5)
    truncated = end & ~terminated
    adv, ret = compute_gae(rewards, values, last, terminated, truncated, final, disc, 0.9)
    ref = _gae_forward_view(rewards, values, last, terminated, truncated, final, disc, 0.9)
    assert terminated.any() and truncated.any()
    assert torch.allclose(adv, ref, atol=1e-10)
    assert torch.allclose(ret, ref + values, atol=1e-10)


# =============================================================================== masking
def _random_masks(B, A, g, p=0.3):
    mask = torch.rand(B, A, generator=g) < p
    mask[torch.arange(B), torch.randint(0, A, (B,), generator=g)] = True  # at least one valid action
    return mask


def test_masked_probabilities_are_exactly_zero_and_normalised():
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(512, 203, generator=g) * 5
    mask = _random_masks(512, 203, g)
    mask[0] = False
    mask[0, 77] = True  # a row with a single valid action
    logp, used = D.masked_log_probs(logits, mask)
    p = logp.exp()
    assert torch.equal(used, mask)
    assert (p[~mask] == 0).all() and torch.isneginf(logp[~mask]).all()
    assert torch.allclose(p.sum(-1), torch.ones(512), atol=1e-5)
    assert p[0, 77] == 1.0 and logp[0, 77] == 0.0
    # identical to a categorical distribution over the valid actions only
    row = 5
    ref = torch.distributions.Categorical(logits=logits[row, mask[row]])
    assert torch.allclose(p[row, mask[row]], ref.probs, atol=1e-6)
    assert torch.allclose(D.entropy(logp, mask)[row], ref.entropy(), atol=1e-5)


def test_sampling_never_returns_an_invalid_action():
    g = torch.Generator().manual_seed(2)
    A = 203
    total = 0
    for _ in range(50):
        logits = torch.randn(4096, A, generator=g) * 8  # includes strongly preferred *invalid* actions
        mask = _random_masks(4096, A, g, p=0.1)
        mask[:64] = False
        mask[torch.arange(64), torch.randint(0, A, (64,), generator=g)] = True  # single-valid rows
        logp, mask = D.masked_log_probs(logits, mask)
        for a in (D.sample(logp, mask, g), D.mode(logp, mask)):
            assert mask.gather(1, a.unsqueeze(1)).all()
            total += a.numel()
    assert total == 50 * 2 * 4096


def test_sampling_frequencies_match_probabilities():
    g = torch.Generator().manual_seed(3)
    logits = torch.tensor([2.0, 1.0, 0.0, 5.0, -1.0, 0.5])
    mask = torch.tensor([True, True, False, False, True, True])
    n = 200_000
    logp, m = D.masked_log_probs(logits.expand(n, -1), mask.expand(n, -1))
    freq = torch.bincount(D.sample(logp, m, g), minlength=6).double() / n
    p = logp[0].exp().double()
    assert freq[2] == 0 and freq[3] == 0  # the masked actions (one of them has the largest logit)
    sigma = torch.sqrt(p * (1 - p) / n)
    assert ((freq - p).abs() <= 5 * sigma + 1e-12).all(), (freq, p)


def test_entropy_of_masked_distributions():
    logits = torch.randn(4, 9)
    one = torch.zeros(4, 9, dtype=torch.bool)
    one[:, 3] = True
    logp, m = D.masked_log_probs(logits, one)
    ent = D.entropy(logp, m)
    assert (ent == 0).all() and not torch.signbit(ent).any()  # all-but-one masked: entropy exactly 0
    k = torch.zeros(1, 9, dtype=torch.bool)
    k[0, [0, 2, 5, 8]] = True
    logp, m = D.masked_log_probs(torch.zeros(1, 9), k)
    assert D.entropy(logp, m).item() == pytest.approx(math.log(4.0), abs=1e-6)  # uniform over the 4 valid actions


def test_gradients_are_finite_and_zero_for_masked_logits():
    g = torch.Generator().manual_seed(4)
    logits = torch.randn(64, 20, generator=g, requires_grad=True)
    mask = _random_masks(64, 20, g)
    mask[0] = False
    mask[0, 4] = True
    logp, m = D.masked_log_probs(logits, mask)
    a = D.sample(logp, m, g)
    loss = (logp.gather(1, a.unsqueeze(1)).squeeze(1) * torch.randn(64, generator=g)).sum() - D.entropy(logp, m).sum()
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert (logits.grad[~mask] == 0).all()
    assert (logits.grad[0] == 0).all()  # a forced action carries no policy gradient


def test_row_without_valid_action_is_guarded():
    logits = torch.randn(3, 5, requires_grad=True)
    mask = torch.zeros(3, 5, dtype=torch.bool)
    mask[1, 2] = True
    logp, used = D.masked_log_probs(logits, mask)
    assert torch.isfinite(logp[0]).all() and used[0].all() and used[2].all()  # treated as all-valid, never NaN
    assert torch.equal(used[1], mask[1])
    D.entropy(logp, used).sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_actor_critic_never_emits_invalid_actions_even_with_nan_logits():
    torch.manual_seed(0)
    net = ActorCritic(12, 30, hidden_size=32, num_layers=2)
    with torch.no_grad():
        net.pi_head.weight.mul_(300.0)  # strong preferences instead of the near-uniform initial policy
    g = torch.Generator().manual_seed(5)
    obs = torch.randn(2000, 12, generator=g)
    mask = _random_masks(2000, 30, g, p=0.15)
    for det in (False, True):
        out = net.act(obs, mask, deterministic=det, generator=g)
        assert mask.gather(1, out.action.unsqueeze(1)).all()
        logp, ent, value = net.evaluate_actions(obs, mask, out.action)
        assert torch.allclose(logp, out.log_prob, atol=1e-5) and torch.allclose(value, out.value, atol=1e-5)
        assert (ent >= 0).all()
    # even a broken network (NaN outputs) cannot make the policy emit a masked action
    with torch.no_grad():
        net.pi_head.bias.fill_(float("nan"))
    out = net.act(obs, mask, generator=g)
    assert mask.gather(1, out.action.unsqueeze(1)).all()


def test_initial_policy_is_uniform_over_valid_actions():
    torch.manual_seed(0)
    net = ActorCritic(50, 203)  # default 3 x 512 with LayerNorm, separate value trunk
    assert net.kwargs["hidden_size"] == 512 and net.kwargs["num_layers"] == 3 and net.v_trunk is not None
    assert sum(isinstance(m, torch.nn.LayerNorm) for m in net.modules()) == 6
    g = torch.Generator().manual_seed(0)
    mask = _random_masks(256, 203, g, p=0.2)
    logp, m = D.masked_log_probs(net.logits(torch.rand(256, 50, generator=g) * 2), mask)
    max_ent = torch.log(mask.sum(-1).float())
    assert (D.entropy(logp, m) > max_ent - 0.01).all()  # small-gain policy head


# =============================================================================== Policy API
def test_policy_act_api_batch_single_numpy():
    torch.manual_seed(0)
    policy = Policy(ActorCritic(7, 11, hidden_size=16, num_layers=1), value_denorm=3.0, seed=0)
    obs = np.random.default_rng(0).random((5, 7), dtype=np.float32)
    mask = np.zeros((5, 11), dtype=bool)
    mask[:, [1, 4, 9]] = True
    a = policy.act(obs, mask)  # numpy in, LongTensor out
    assert a.shape == (5,) and a.dtype == torch.long and all(int(x) in (1, 4, 9) for x in a)
    a_det = policy.act(torch.as_tensor(obs), torch.as_tensor(mask), deterministic=True)
    probs = policy.probs(obs, mask)
    assert torch.equal(a_det, probs.argmax(-1)) and (probs[:, [0, 2, 3, 5, 6, 7, 8, 10]] == 0).all()
    # a single state (batch size 1 on the cpu is how the real game is driven)
    a1 = policy.act(obs[0], mask[0], deterministic=True)
    assert a1.shape == () and int(a1) == int(a_det[0])
    info = policy.act_info(obs[:1], mask[:1], deterministic=True)
    assert int(info["action"][0]) == int(a_det[0]) and info["probs"].shape == (1, 11)
    assert info["value"].item() == pytest.approx(3.0 * policy.model.value(torch.as_tensor(obs[:1])).item(), rel=1e-5)
    assert policy.value(obs).shape == (5,)
    with pytest.raises(ValueError):
        policy.act(obs[:, :6], mask)
    with pytest.raises(ValueError):
        policy.act(obs, mask[:, :10])


# =============================================================================== normalisers / schedules
def test_return_scaler_tracks_std_of_discounted_return():
    g = torch.Generator().manual_seed(6)
    B, T = 7, 400
    scaler = ReturnScaler(B, "cpu")
    assert scaler.std == 1.0 and scaler.scale == 1.0
    ret = np.zeros(B)
    seen = []
    for t in range(T):
        r = torch.randn(B, generator=g) * 3 + 1
        disc = 0.99 ** (torch.rand(B, generator=g) * 5)
        done = torch.rand(B, generator=g) < 0.02
        scaler.step(r, disc, done)
        ret = ret * disc.numpy() + r.numpy()
        seen.append(ret.copy())
        ret[done.numpy()] = 0.0
        if t == T // 2:
            scaler.commit()  # statistics accumulate across commits
    scaler.commit()
    assert scaler.std == pytest.approx(np.std(np.concatenate(seen)), rel=1e-4)
    other = ReturnScaler(B, "cpu")
    other.load_state_dict(scaler.state_dict())
    assert other.scale == scaler.scale


def test_value_head_rescaling_keeps_raw_values_when_reward_scale_changes():
    env = TechTreeEnv(16, seed=0)
    ppo = PPO(env, small_cfg(rollout_len=16, minibatch_size=256), verbose=False)
    with torch.no_grad():
        ppo.model.v_head.bias.fill_(0.7)  # a critic that predicts something
    obs = torch.rand(32, env.obs_dim)
    before = ppo.policy.value(obs)
    scale0 = ppo.reward_scale
    ppo.collect()  # the first rollout sets the reward scale from the observed returns
    assert ppo.reward_scale != scale0 and ppo.reward_scale == pytest.approx(1.0 / ppo.ret_scaler.std)
    assert torch.allclose(ppo.policy.value(obs), before, rtol=1e-4, atol=1e-5)
    # the stored rollout values are in the new units too: raw = scaled / scale
    v = ppo.model.value(ppo.buffer.obs[3])
    assert torch.allclose(ppo.buffer.values[3], v, rtol=1e-4, atol=1e-5)


def test_schedules():
    assert schedule("constant", 1.0, 0.0, 0.7) == 1.0
    assert schedule("linear", 1.0, 0.0, 0.25) == pytest.approx(0.75)
    assert schedule("linear", 1.0, 0.5, 2.0) == pytest.approx(0.5)  # clamped
    assert schedule("cosine", 1.0, 0.0, 0.5) == pytest.approx(0.5)
    assert schedule("cosine", 1.0, 0.2, 1.0) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        schedule("nope", 1.0, 0.0, 0.5)
    ppo = PPO(DummyVecEnv(4, obs_dim=8, n_actions=5), small_cfg(lr=1e-3, lr_end_frac=0.1, ent_coef=0.02, ent_coef_final=0.0,
                                                                 total_steps=1000, rollout_len=8), verbose=False)
    assert ppo.hyper() == (pytest.approx(1e-3), pytest.approx(0.02))
    ppo.global_step = 500
    assert ppo.hyper() == (pytest.approx(5.5e-4), pytest.approx(0.01))


# =============================================================================== env plumbing
def test_evaluate_returns_exact_number_of_episodes_with_per_env_quota():
    env = TechTreeEnv(8, seed=0, max_steps=20)

    class RandomPolicy:
        def act(self, obs, mask, deterministic=False):
            return random_valid_actions(mask)

    eps = evaluate(env, RandomPolicy(), 20)
    assert len(eps) == 20
    counts = np.bincount([e["env"] for e in eps], minlength=8)
    assert counts.tolist() == [3, 3, 3, 3, 2, 2, 2, 2]  # no bias towards envs whose episodes end early
    for key in ("return", "length", "game_hours", "launched", "techs", "rocket_parts", "research_units", "invalid"):
        assert key in eps[0]
    s = summarize_episodes(eps)
    assert s["length_mean"] == 20 and s["invalid_mean"] == 0 and s["launched_rate"] == 0
    assert math.isnan(summarize_episodes([])["return_mean"])


def test_stagger_spreads_step_and_time_limit_resets_and_hides_shortened_episodes():
    # ---- step limit: the first episode of every env ends after its own random budget of decisions
    ppo = PPO(TechTreeEnv(64, seed=0, max_steps=40), small_cfg(rollout_len=100, stagger_resets=True), verbose=False)
    ppo._reset_env()
    assert EpisodeStagger.limits(ppo.env) == (40, math.inf)
    budget = ppo._stagger.step_budget.long()
    assert int(budget.min()) >= 1 and int(budget.max()) <= 40 and len(torch.unique(budget)) > 20
    ppo.collect()
    done = ppo.buffer.terminated | ppo.buffer.truncated
    assert not ppo.buffer.terminated.any()
    assert torch.equal(done.float().argmax(0) + 1, budget)  # first truncation exactly when the budget is used up
    # ... and from then on every env keeps its own phase: full 40-step episodes
    for i in (0, 17, 63):
        assert done[:, i].nonzero().flatten().tolist() == list(range(int(budget[i]) - 1, 100, 40))
    # the shortened first episodes never enter the statistics
    assert len(ppo.recent) == int(done.sum()) - 64 and all(e["length"] == 40 for e in ppo.recent)
    assert ppo._stagger is None  # nothing left to do once every env has finished its first episode

    # ---- game-time limit (200 s; the actions take 1 s or 20 s; no step limit)
    ppo = PPO(RateEnv(64, seed=0), small_cfg(rollout_len=256, stagger_resets=True), verbose=False)
    ppo._reset_env()
    assert EpisodeStagger.limits(ppo.env) == (10 ** 9, 200.0) and torch.isinf(ppo._stagger.step_budget).all()
    budget = ppo._stagger.sec_budget.clone()
    assert float(budget.min()) > 0 and float(budget.max()) <= 200 and float(budget.max() - budget.min()) > 150
    ppo.collect()
    buf, rows = ppo.buffer, torch.arange(64)
    secs = ppo.env.action_secs[buf.actions]
    assert buf.truncated.any(0).all()
    first_end = buf.truncated.float().argmax(0)
    before = torch.stack([secs[: int(first_end[i]), i].sum() for i in range(64)])  # game time before the last action
    assert ((before < budget) & (before + secs[first_end, rows] >= budget - 1e-3)).all()
    assert len(ppo.recent) > 0 and all(e["game_hours"] * 3600 >= 200 for e in ppo.recent)

    # ---- without staggering every env is truncated at the same steps; envs without a limit are left alone
    ppo = PPO(TechTreeEnv(64, seed=0, max_steps=40), small_cfg(rollout_len=100, stagger_resets=False), verbose=False)
    ppo.collect()
    assert torch.equal(ppo.buffer.truncated.any(1).nonzero().flatten(), torch.tensor([39, 79]))
    assert len(ppo.recent) == 128
    assert EpisodeStagger.create(ConstRewardEnv(4, terminate=True)) is None


def test_rollout_storage_matches_environment_stream():
    """The buffer holds exactly what the env produced: masks allow the stored actions, discounts follow durations."""
    env = TechTreeEnv(32, seed=3, max_steps=50)
    cfg = small_cfg(rollout_len=64, gamma=0.99, tau=10.0, stagger_resets=False)
    ppo = PPO(env, cfg, verbose=False)
    ppo.collect()
    buf = ppo.buffer
    assert buf.obs.shape == (64, 32, env.obs_dim) and buf.mask.dtype == torch.bool and buf.obs.device == env.device
    assert buf.mask.gather(2, buf.actions.unsqueeze(2)).all()  # never an invalid action
    secs = env.action_secs[buf.actions]
    assert torch.allclose(buf.discounts, 0.99 ** (secs / 10.0), atol=1e-6)  # gamma ** (seconds / tau)
    assert buf.truncated[49].all() and not buf.terminated.any()  # step limit -> truncation, bootstrapped
    assert (buf.final_values[49] != 0).any() and (buf.final_values[:49] == 0).all()
    assert torch.isfinite(buf.advantages).all() and torch.isfinite(buf.returns).all()
    # log-probs stored while acting are reproduced by the update-time forward pass
    logp, _, value = ppo.model.evaluate_actions(buf.obs[7], buf.mask[7], buf.actions[7])
    assert torch.allclose(logp, buf.log_probs[7], atol=1e-5)
    per_step = PPO(TechTreeEnv(8, seed=3), small_cfg(rollout_len=8, gamma=0.97, duration_discount=False), verbose=False)
    per_step.collect()
    assert torch.allclose(per_step.buffer.discounts, torch.full((8, 8), 0.97))


def test_gae_lambda_per_game_time():
    """lambda_tau > 0: each step's GAE lambda is lambda ** (seconds / lambda_tau), and the advantages are those of
    compute_gae with exactly these per-step lambdas; lambda_tau = 0 keeps one lambda per decision."""
    env = TechTreeEnv(16, seed=5, max_steps=40)
    cfg = small_cfg(rollout_len=48, gamma=0.99, tau=10.0, gae_lambda=0.9, lambda_tau=10.0, stagger_resets=False)
    ppo = PPO(env, cfg, verbose=False)
    ppo.collect()
    buf = ppo.buffer
    secs = env.action_secs[buf.actions]
    assert secs.unique().numel() > 1  # actions of different durations, so the lambdas differ
    assert torch.allclose(buf.lambdas, 0.9 ** (secs / 10.0), atol=1e-6)
    rewards = buf.rewards * ppo.reward_scale
    adv, ret = compute_gae(rewards, buf.values, buf.last_value, buf.terminated, buf.truncated, buf.final_values,
                           buf.discounts, buf.lambdas)
    assert torch.allclose(buf.advantages, adv) and torch.allclose(buf.returns, ret)
    # a tensor of lambdas equal to the scalar gives the scalar's advantages
    same = torch.full_like(buf.discounts, 0.9)
    a1, _ = compute_gae(rewards, buf.values, buf.last_value, buf.terminated, buf.truncated, buf.final_values,
                        buf.discounts, same)
    a2, _ = compute_gae(rewards, buf.values, buf.last_value, buf.terminated, buf.truncated, buf.final_values,
                        buf.discounts, 0.9)
    assert torch.allclose(a1, a2, atol=1e-6)

    class NoSeconds:  # an env without action durations, which lambda per game time cannot work with
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            if name == "action_seconds":
                raise AttributeError(name)
            return getattr(self._inner, name)

    with pytest.raises(ValueError):
        PPO(NoSeconds(DummyVecEnv(4)), small_cfg(lambda_tau=10.0), verbose=False)


def test_warm_up_plays_without_learning():
    """PPO.warm_up (used after a resume): the envs move on, the network, counters and schedules do not."""
    env = TechTreeEnv(16, seed=4, max_steps=40)
    ppo = PPO(env, small_cfg(rollout_len=8), verbose=False)
    obs, mask = env.reset()
    before = ppo.policy.probs(obs, mask)
    n = ppo.warm_up(120)  # three episodes' worth: the first ones are shortened by the stagger and not counted
    assert n == 15 and ppo.global_step == 0 and ppo.update_idx == 0
    assert torch.equal(ppo.policy.probs(obs, mask), before)  # the policy is untouched (the value head follows the
    assert ppo.episodes_total > 0                            # reward scaling, whose statistics do move)


def test_value_expectile_below_one_half_makes_the_critic_pessimistic():
    """value_expectile < 0.5 fits a lower expectile of the noisy returns than the mean that 0.5 fits."""
    def mean_value(expectile):
        torch.manual_seed(0)
        env = DummyVecEnv(64, seed=1, obs_dim=8, n_actions=4, valid_frac=1.0, mean_episode_len=20, max_steps=40)
        cfg = small_cfg(total_steps=64 * 32 * 12, value_expectile=expectile, lr=3e-3, ent_coef=0.0, ent_coef_final=0.0)
        ppo = PPO(env, cfg, verbose=False)
        ppo.learn()
        ppo.collect()
        return float(ppo.buffer.values.mean()) / ppo.reward_scale
    assert mean_value(0.2) < mean_value(0.5) - 0.05


def test_a_stalled_episode_can_be_an_end_instead_of_a_time_limit():
    """`stall_is_terminal`: episodes the env cut off because nothing moved (info["stalled"]) are stored as
    terminated, without a bootstrap value; other truncations keep theirs."""
    class Stalling(TechTreeEnv):
        def step(self, actions):
            obs, mask, reward, done, info = super().step(actions)
            info["stalled"] = info["truncated"] & (torch.arange(self.num_envs, device=self.device) % 2 == 0)  # even envs "stall"
            return obs, mask, reward, done, info

    even = torch.arange(32) % 2 == 0
    for flag in (False, True):
        ppo = PPO(Stalling(32, seed=3, max_steps=50), small_cfg(rollout_len=64, stagger_resets=False, stall_is_terminal=flag), verbose=False)
        ppo.collect()
        buf = ppo.buffer
        if flag:
            assert buf.terminated[49].cpu().tolist() == even.tolist() and buf.truncated[49].cpu().tolist() == (~even).tolist()
            assert (buf.final_values[49].cpu()[even] == 0).all() and (buf.final_values[49].cpu()[~even] != 0).any()
        else:
            assert buf.truncated[49].all() and not buf.terminated.any()
        assert torch.isfinite(buf.advantages).all()


# =============================================================================== value learning
def test_critic_learns_exact_values_for_termination_and_truncation():
    """Reward 1 per step, 8-step episodes, gamma 0.9.  Terminating episodes: V(k) = (1 - g^(8-k)) / (1 - g).
    Truncated episodes with bootstrapping from the final observation: V = 1 / (1 - g) = 10 everywhere."""
    g, n = 0.9, 8
    cfg = dict(total_steps=64 * 32 * 60, gamma=g, duration_discount=False, minibatch_size=512, stagger_resets=False)
    ppo = PPO(ConstRewardEnv(64, episode_len=n, terminate=True), small_cfg(**cfg), verbose=False)
    ppo.learn()
    true = torch.tensor([(1 - g ** (n - k)) / (1 - g) for k in range(n)])
    assert torch.allclose(ppo.policy.value(torch.eye(n)), true, rtol=0.03)  # raw units despite reward scaling

    ppo = PPO(ConstRewardEnv(64, episode_len=n, terminate=False), small_cfg(**cfg), verbose=False)
    ppo.learn()
    assert ppo.policy.value(torch.ones(1, 1)).item() == pytest.approx(1 / (1 - g), rel=0.03)
    assert ppo.history[-1]["loss/explained_var"] > 0.9 or ppo.history[-1]["loss/value_loss"] < 1e-3

    # treating the time limit as a termination gives a very different (wrong for this task) answer
    ppo = PPO(ConstRewardEnv(64, episode_len=n, terminate=False), small_cfg(bootstrap_truncation=False, **cfg), verbose=False)
    ppo.learn()
    assert ppo.policy.value(torch.ones(1, 1)).item() < 5.0


# =============================================================================== learning
def _run_scripted(env, act, episodes):
    obs, mask = env.reset()
    out = []
    while len(out) < episodes:
        obs, mask, _, _, info = env.step(act(env, mask))
        out += info["episodes"]
    return summarize_episodes(out[:episodes])


def test_learning_long_masked_tech_tree_chain():
    """30-tech chain behind masks, mined resource, labs as investment, dense + terminal reward, action
    durations from 2 s to 60 s, truncation after 400 decisions.  PPO must get close to the scripted oracle."""
    g = torch.Generator().manual_seed(0)
    oracle = _run_scripted(TechTreeEnv(128, seed=11), lambda e, m: e.oracle_actions(), 128)
    rand = _run_scripted(TechTreeEnv(128, seed=12), lambda e, m: random_valid_actions(m, g), 128)
    assert oracle["launched_rate"] == 1.0 and oracle["length_mean"] >= 200  # long horizon even when played well
    assert rand["launched_rate"] == 0.0 and rand["return_mean"] < 0.25 * oracle["return_mean"]

    cfg = PPOConfig(rollout_len=64, total_steps=600_000, minibatch_size=4096, hidden_size=128, num_layers=2, lr=1e-3,
                    log_interval=0, save_interval=0, seed=0)
    ppo = PPO(TechTreeEnv(256, seed=0), cfg, verbose=False)
    ppo.learn()
    eps = evaluate(TechTreeEnv(128, seed=99), ppo.policy, 128, deterministic=False, max_env_steps=4000)
    s = summarize_episodes(eps)
    gap_closed = (s["return_mean"] - rand["return_mean"]) / (oracle["return_mean"] - rand["return_mean"])
    print(f"tech tree: PPO {s['return_mean']:.2f} (len {s['length_mean']:.0f}, win {s['launched_rate']:.2f}) "
          f"oracle {oracle['return_mean']:.2f} (len {oracle['length_mean']:.0f}) random {rand['return_mean']:.2f}")
    assert len(eps) == 128 and s["invalid_mean"] == 0
    assert s["launched_rate"] >= 0.95
    assert gap_closed >= 0.9, (s, oracle, rand)
    assert s["length_mean"] >= 200
    # the training statistics tell the same story and never saw an invalid action
    last = ppo.history[-1]
    assert last["episode/launched_rate"] >= 0.9 and last["episode/invalid_mean"] == 0
    assert last["loss/explained_var"] > 0.8


def test_learning_when_best_action_is_only_sometimes_valid():
    env = SometimesValidEnv(256, seed=0)
    cfg = small_cfg(total_steps=150_000, gamma=0.9, duration_discount=False, ent_coef=0.01, ent_coef_final=0.0)
    ppo = PPO(env, cfg, verbose=False)
    ppo.learn()
    opt = env.optimal_reward_per_step
    ev = SometimesValidEnv(256, seed=1)
    sto = summarize_episodes(evaluate(ev, ppo.policy, 512, deterministic=False))["return_mean"] / 32
    det = summarize_episodes(evaluate(ev, ppo.policy, 512, deterministic=True))["return_mean"] / 32
    print(f"sometimes-valid: stochastic {sto:.3f} deterministic {det:.3f} optimal {opt:.3f}")
    assert sto >= 0.95 * opt and det >= 0.97 * opt
    # the learnt preference order: jackpot > best-for-context > good-for-context, whatever the mask allows
    K, policy = env.K, ppo.policy
    obs = torch.eye(K)
    ctx = torch.arange(K)
    mask = torch.ones(K, env.n_actions, dtype=torch.bool)
    assert (policy.act(obs, mask, deterministic=True) == env.A_JACKPOT).all()
    mask[:, env.A_JACKPOT] = False
    assert torch.equal(policy.act(obs, mask, deterministic=True), 1 + ctx)
    mask[ctx, 1 + ctx] = False  # the best action is not available now -> fall back to the good one
    assert torch.equal(policy.act(obs, mask, deterministic=True), 1 + K + ctx)
    p = policy.probs(obs, mask)
    assert (p[:, env.A_JACKPOT] == 0).all() and (p[ctx, 1 + ctx] == 0).all()
    assert (p[ctx, 1 + K + ctx] > 0.9).all()


def test_duration_aware_discounting_maximises_reward_rate():
    """Quick action: 1 reward / 1 s.  Slow action: 3 reward / 20 s.  Episodes last 200 s of game time."""
    def train(duration_discount):
        cfg = small_cfg(total_steps=120_000, gamma=0.98, tau=1.0, duration_discount=duration_discount)
        ppo = PPO(RateEnv(64, seed=0), cfg, verbose=False)
        ppo.learn()
        return summarize_episodes(evaluate(RateEnv(64, seed=1), ppo.policy, 64, deterministic=False))["return_mean"]

    assert train(True) >= 190.0  # optimum 200: always the quick action
    assert train(False) <= 60.0  # per-decision discounting is fooled by the larger reward per decision


# =============================================================================== checkpoints / logging
def test_checkpoint_roundtrip_reproduces_actions_and_resumes(tmp_path):
    cfg = small_cfg(rollout_len=16, minibatch_size=256, total_steps=3 * 16 * 32, save_interval=1, log_interval=1,
                    hidden_size=48, num_layers=2, seed=3)
    env = TechTreeEnv(32, seed=0)
    ppo = PPO(env, cfg, run_dir=tmp_path / "run", spec_fingerprint="abc123", verbose=False)
    ppo.learn()
    ckpt = tmp_path / "run" / "ckpt_latest.pt"
    assert ckpt.exists() and ppo.update_idx == 3 and ppo.global_step == 3 * 16 * 32

    # ---- the stored policy acts exactly like the trainer's
    obs, mask = TechTreeEnv(64, seed=5).reset()
    live = ppo.policy
    loaded = Policy.load(ckpt, "cpu", spec="abc123", seed=7)
    assert loaded.spec_fingerprint == "abc123" and loaded.meta["global_step"] == ppo.global_step
    assert torch.equal(loaded.act(obs, mask, deterministic=True), live.act(obs, mask, deterministic=True))
    assert torch.equal(loaded.probs(obs, mask), live.probs(obs, mask))
    assert torch.allclose(loaded.value(obs), live.value(obs), rtol=1e-6)
    assert loaded.value_denorm == pytest.approx(ppo.value_denorm)
    again = Policy.load(ckpt, "cpu", seed=7)
    assert torch.equal(loaded.act(obs, mask), again.act(obs, mask))  # same seed -> same sampled actions
    with pytest.raises(ValueError):
        Policy.load(ckpt, "cpu", spec="another-spec")
    assert Policy.load(ckpt, "cpu", spec="another-spec", strict_spec=False) is not None
    # the checkpoint names its network class; one written before that key existed is read as the default MLP
    state = torch.load(ckpt, weights_only=True)
    assert state["model_class"] == "factorio_rl.agent.model.ActorCritic" and loaded.meta["model_class"] == state["model_class"]
    del state["model_class"]
    torch.save(state, tmp_path / "legacy.pt")
    legacy = Policy.load(tmp_path / "legacy.pt", "cpu", spec="abc123")
    assert torch.equal(legacy.probs(obs, mask), live.probs(obs, mask))
    PPO(TechTreeEnv(32, seed=0), cfg, spec_fingerprint="abc123", verbose=False).load(tmp_path / "legacy.pt")

    # ---- resume: model, optimiser, normaliser statistics and counters come back
    ppo2 = PPO(TechTreeEnv(32, seed=0), cfg, spec_fingerprint="abc123", verbose=False)
    state = ppo2.load(ckpt)
    assert state["config"]["hidden_size"] == 48
    assert ppo2.global_step == ppo.global_step and ppo2.update_idx == 3 and ppo2.episodes_total == ppo.episodes_total
    assert ppo2.ret_scaler.state_dict() == ppo.ret_scaler.state_dict() and ppo2.reward_scale == ppo.reward_scale
    for a, b in zip(ppo.model.parameters(), ppo2.model.parameters()):
        assert torch.equal(a, b)
    sd1, sd2 = ppo.optimizer.state_dict()["state"], ppo2.optimizer.state_dict()["state"]
    assert len(sd1) > 0 and all(torch.equal(sd1[k]["exp_avg_sq"], sd2[k]["exp_avg_sq"]) for k in sd1)
    ppo2.learn(total_steps=5 * 16 * 32)
    assert ppo2.update_idx == 5 and ppo2.global_step == 5 * 16 * 32
    with pytest.raises(ValueError):
        PPO(TechTreeEnv(32, seed=0), cfg, spec_fingerprint="zzz", verbose=False).load(ckpt)
    with pytest.raises(ValueError):  # a different network cannot silently load the weights
        PPO(TechTreeEnv(32, seed=0), small_cfg(rollout_len=16, hidden_size=32), spec_fingerprint="abc123", verbose=False).load(ckpt)

    # ---- log files
    ppo.close()
    rows = list(csv.DictReader(open(tmp_path / "run" / "progress.csv")))
    assert [int(r["update"]) for r in rows] == [1, 2, 3] and int(rows[-1]["steps"]) == ppo.global_step
    for col in ("fps", "episode/return_mean", "episode/length_mean", "episode/game_hours_mean", "episode/launched_rate",
                "episode/techs_mean", "episode/techs_max", "episode/rocket_parts_max", "reward/step_mean", "reward/research",
                "reward/tech", "reward/launch", "reward/time", "loss/entropy", "loss/approx_kl", "loss/clip_frac",
                "loss/explained_var", "loss/value_loss", "loss/policy_loss", "opt/lr"):
        assert col in rows[0], col
    assert float(rows[0]["fps"]) > 0 and float(rows[0]["loss/entropy"]) > 0
    assert (tmp_path / "run" / "config.json").exists()
    assert list((tmp_path / "run" / "tb").glob("events.out.tfevents.*"))


def test_snapshots_are_written_at_step_multiples_and_load_and_resume(tmp_path):
    """snapshot_steps: a model-only file each time the step counter passes a multiple; Policy.load and PPO.load take it."""
    cfg = small_cfg(rollout_len=16, minibatch_size=256, total_steps=5 * 16 * 32, hidden_size=48, num_layers=2, seed=3,
                    snapshot_steps=1000)  # 512 decisions per update: passes 1000 at update 2 (1024) and 2000 at update 4 (2048)
    ppo = PPO(TechTreeEnv(32, seed=0), cfg, run_dir=tmp_path / "run", spec_fingerprint="abc123", tensorboard=False, verbose=False)
    at_update_4 = {}
    ppo.learn(callback=lambda tr, row: at_update_4.update({k: v.clone() for k, v in tr.model.state_dict().items()})
              if tr.update_idx == 4 else None)
    snaps = sorted((tmp_path / "run" / "snapshots").glob("*.pt"))
    assert [p.name for p in snaps] == ["snap_000000001024.pt", "snap_000000002048.pt"]
    state = torch.load(snaps[1], weights_only=True)
    assert state["snapshot"] is True and state["global_step"] == 2048 and state["update"] == 4
    assert "optimizer" not in state and "recent_episodes" not in state and state["spec_fingerprint"] == "abc123"
    assert all(torch.equal(state["model"][k], v) for k, v in at_update_4.items())  # the policy of that update, exactly
    assert snaps[1].stat().st_size < 0.5 * (tmp_path / "run" / "ckpt_latest.pt").stat().st_size

    obs, mask = TechTreeEnv(64, seed=5).reset()
    pol = Policy.load(snaps[1], "cpu", spec="abc123")
    assert pol.meta["global_step"] == 2048 and pol.value_denorm == pytest.approx(1.0 / state["reward_scale"])
    assert mask.gather(1, pol.act(obs, mask).unsqueeze(1)).all()
    with pytest.raises(ValueError):
        Policy.load(snaps[1], "cpu", spec="another-spec")

    # ---- resume from a snapshot: weights, counters and reward scaling come back, Adam starts afresh
    ppo2 = PPO(TechTreeEnv(32, seed=0), cfg, spec_fingerprint="abc123", verbose=False)
    ppo2.load(snaps[1])
    assert ppo2.global_step == 2048 and ppo2.update_idx == 4 and ppo2.reward_scale == state["reward_scale"]
    assert not ppo2.optimizer.state_dict()["state"]
    assert all(torch.equal(ppo2.model.state_dict()[k], v) for k, v in at_update_4.items())
    ppo2.learn(total_steps=6 * 16 * 32)
    assert ppo2.update_idx == 6

    # ---- off by default, and never without a run directory
    PPO(TechTreeEnv(32, seed=0), small_cfg(rollout_len=16, total_steps=2 * 16 * 32), run_dir=tmp_path / "plain", tensorboard=False,
        verbose=False).learn()
    PPO(TechTreeEnv(32, seed=0), cfg, verbose=False).learn(total_steps=2 * 16 * 32)
    assert (tmp_path / "plain" / "ckpt_latest.pt").exists() and not (tmp_path / "plain" / "snapshots").exists()


def _select_script():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("select_checkpoint", Path(__file__).resolve().parents[1] / "scripts" / "select_checkpoint.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_train_macro_snapshots_resume_from_one_and_select_by_evaluation(tmp_path):
    import json

    from factorio_rl import train_macro

    common = ["--runs-dir", str(tmp_path), "--device", "cpu", "--no-tensorboard"]
    net = ["--hidden-size", "64", "--num-layers", "2", "--lr", "1e-3", "--minibatch-size", "1024", "--rollout-len", "32"]
    train_macro.main(["--backend", "toy-techtree", "--num-envs", "64", "--total-steps", "2e4", "--run-name", "cli", "--seed", "1",
                      "--save-interval", "2", "--snapshot-steps", "4e3", *net, *common])  # 2 048 per update: 10 updates
    run = tmp_path / "cli"
    snaps = sorted((run / "snapshots").glob("snap_*.pt"))
    assert [int(p.stem[5:]) for p in snaps] == [4096, 8192, 12288, 16384, 20480]
    assert json.loads((run / "run.json").read_text())["ppo"]["snapshot_steps"] == 4000

    # ---- a snapshot is an earlier point of the run: training on from it needs a run of its own
    latest_before = (run / "ckpt_latest.pt").read_bytes()
    for name in ([], ["--run-name", "cli"]):  # naming the run itself is the same run
        with pytest.raises(SystemExit, match="another --run-name"):
            train_macro.main(["--resume", str(snaps[1]), "--total-steps", "3e4", *name, *common])
    res = train_macro.main(["--resume", str(snaps[1]), "--total-steps", "1.2e4", "--run-name", "cont", *common])
    assert res["global_step"] == 6 * 2048  # from 8 192, the settings of the run's run.json (toy-techtree, 64 envs, ...)
    assert json.loads((tmp_path / "cont" / "run.json").read_text())["settings"]["backend"] == "toy-techtree"
    assert (run / "ckpt_latest.pt").read_bytes() == latest_before
    for name in ([], ["--run-name", "cli"]):  # the run's own latest: no question asked
        train_macro.main(["--resume", str(run), "--total-steps", "2e4", *name, *common])
    assert sorted(p.name for p in (run / "snapshots").iterdir()) == [p.name for p in snaps]  # no line was abandoned in the run
    train_macro.main(["--resume", str(snaps[0]), "--eval-only", "--eval-episodes", "4", *common])  # its eval.json is the run's
    assert json.loads((run / "eval.json").read_text())["global_step"] == 4096 and not (run / "snapshots" / "eval.json").exists()

    # ---- selection: every candidate is evaluated, the best is copied, the winner plays fresh games
    sel = _select_script()
    assert [c["global_step"] for c in sel.candidates(run, 10_000)] == [12288, 16384, 20480]
    out = sel.main([str(run), "--episodes", "8", "--fresh-episodes", "8", "--batch", "3", "--device", "cpu", "--no-write"])
    assert not (run / "ckpt_selected.pt").exists() and not (run / "select.json").exists()
    assert [c["global_step"] for c in out["candidates"]] == [4096, 8192, 12288, 16384, 20480]  # best and latest share a step
    assert any("ckpt_latest.pt" in c["files"] for c in out["candidates"] if c["global_step"] == 20480)
    out = sel.main([str(run), "--episodes", "8", "--fresh-episodes", "8", "--batch", "3", "--device", "cpu"])
    key = lambda c: (c["launched_rate"], c["return_mean"], c["global_step"])
    best = max(out["candidates"], key=key)
    assert out["selected"]["global_step"] == best["global_step"] and out["selected"]["fresh"]["episodes"] == 8
    assert all(c["episodes"] == 8 for c in out["candidates"])
    chosen = torch.load(run / "ckpt_selected.pt", weights_only=True)
    assert chosen["global_step"] == best["global_step"] and json.loads((run / "select.json").read_text())["selected"]["global_step"] == best["global_step"]
    assert Policy.load(run / "ckpt_selected.pt", "cpu").meta["global_step"] == best["global_step"]
    # with --batch 1 every candidate plays the same maps: a policy evaluated twice scores the same
    a = sel.main([str(run), "--episodes", "8", "--fresh-episodes", "0", "--batch", "1", "--device", "cpu", "--no-write", "--min-steps", "2e4"])
    b = sel.main([str(run), "--episodes", "8", "--fresh-episodes", "0", "--batch", "1", "--device", "cpu", "--no-write", "--min-steps", "2e4"])
    assert a["candidates"] == b["candidates"] and a["selected"]["fresh"] is None


class TinyConvAC(torch.nn.Module):
    """A foreign network: convolutional, plain-tuple outputs, nothing but the five methods the trainer asks for."""

    def __init__(self, shape, n_actions, channels=16):
        super().__init__()
        self.shape, self.n_actions, self.channels = tuple(shape), int(n_actions), int(channels)
        c, h, w = self.shape
        self.conv = torch.nn.Conv2d(c, channels, 3, padding=1)
        self.pi = torch.nn.Linear(channels * h * w, n_actions)
        self.v = torch.nn.Linear(channels * h * w, 1)

    def _heads(self, obs):
        h = torch.relu(self.conv(obs.view(-1, *self.shape))).flatten(1)  # the env delivers flat observations
        return self.pi(h), self.v(h).squeeze(-1)

    def act(self, obs, mask, deterministic=False, generator=None):
        logits, value = self._heads(obs)
        logp, mask = D.masked_log_probs(logits, mask)
        a = D.mode(logp, mask) if deterministic else D.sample(logp, mask, generator)
        return a, logp.gather(1, a.unsqueeze(1)).squeeze(1), value

    def value(self, obs):
        return self._heads(obs)[1]

    def evaluate_actions(self, obs, mask, actions):
        logits, value = self._heads(obs)
        logp, mask = D.masked_log_probs(logits, mask)
        return logp.gather(1, actions.unsqueeze(1)).squeeze(1), D.entropy(logp, mask), value

    @torch.no_grad()
    def scale_value_head(self, factor):
        self.v.weight.mul_(factor)
        self.v.bias.mul_(factor)

    def config_dict(self):
        return {"shape": list(self.shape), "n_actions": self.n_actions, "channels": self.channels}


def test_custom_model_trains_checkpoints_and_loads(tmp_path):
    """PPO(env, cfg, model=...) with a network that is not the MLP: it learns, is rescaled, saved, resumed, deployed."""
    env = SometimesValidEnv(128, seed=0)  # observation: one-hot of 6 contexts, seen by the network as a 1 x 2 x 3 image
    make = lambda: TinyConvAC((1, 2, 3), env.n_actions)
    cfg = small_cfg(total_steps=80_000, minibatch_size=1024, gamma=0.9, duration_discount=False, ent_coef=0.01,
                    ent_coef_final=0.0, hidden_size=999)  # the network fields of the config are not used
    torch.manual_seed(0)
    net = make()
    ppo = PPO(env, cfg, model=net, run_dir=tmp_path / "run", tensorboard=False, verbose=False)
    assert ppo.model is net and ppo.describe()["model"].endswith("TinyConvAC")
    ppo.learn()
    opt = env.optimal_reward_per_step
    ev = SometimesValidEnv(128, seed=1)
    sto = summarize_episodes(evaluate(ev, ppo.policy, 256, deterministic=False))["return_mean"] / 32
    det = summarize_episodes(evaluate(ev, ppo.policy, 256, deterministic=True))["return_mean"] / 32
    print(f"custom conv model: stochastic {sto:.3f} deterministic {det:.3f} optimal {opt:.3f}")
    assert sto >= 0.85 * opt and det >= 0.93 * opt  # a random policy gets 0.12
    assert ppo.reward_scale != 1.0  # scale_value_head was exercised: raw values stay meaningful
    obs, mask = ev.reset()
    raw_value = ppo.policy.value(obs)
    assert raw_value.shape == (128,) and 2.0 < float(raw_value.mean()) < 20.0  # about opt / (1 - 0.9) = 9.75

    # ---- deployment: the checkpoint cannot be opened as the default MLP, but with the module (or a factory)
    ckpt = tmp_path / "run" / "ckpt_latest.pt"
    assert torch.load(ckpt, weights_only=True)["model_class"].endswith("TinyConvAC")
    with pytest.raises(ValueError, match="model="):
        Policy.load(ckpt)
    live = ppo.policy
    for arg in (make(), lambda cfg_: TinyConvAC(**cfg_)):
        loaded = Policy.load(ckpt, "cpu", model=arg, seed=3)
        assert torch.equal(loaded.act(obs, mask, deterministic=True), live.act(obs, mask, deterministic=True))
        assert torch.allclose(loaded.value(obs), raw_value, rtol=1e-5)
        assert mask.gather(1, loaded.act(obs, mask).unsqueeze(1)).all()
    with pytest.raises(TypeError, match="forward"):
        loaded.probs(obs, mask)  # optional feature: needs model(obs) -> (logits, value)
    with pytest.raises(ValueError):
        loaded.act(obs, mask[:, :5])

    # ---- resume: into the same kind of network only
    ppo2 = PPO(SometimesValidEnv(128, seed=0), cfg, model=make(), verbose=False)
    ppo2.load(ckpt)
    assert ppo2.global_step == ppo.global_step and ppo2.reward_scale == ppo.reward_scale
    assert all(torch.equal(a, b) for a, b in zip(ppo.model.parameters(), ppo2.model.parameters()))
    ppo2.learn(total_steps=ppo.global_step + 2 * 32 * 128)
    assert ppo2.update_idx == ppo.update_idx + 2
    with pytest.raises(ValueError):  # a trainer with the default MLP must not swallow these weights
        PPO(SometimesValidEnv(128, seed=0), cfg, verbose=False).load(ckpt)
    with pytest.raises(ValueError):  # ... nor one with a differently configured custom network
        PPO(SometimesValidEnv(128, seed=0), cfg, model=TinyConvAC((1, 2, 3), env.n_actions, channels=8), verbose=False).load(ckpt)
    with pytest.raises(TypeError, match="scale_value_head"):
        PPO(env, cfg, model=torch.nn.Linear(6, 14), verbose=False)


class _CountdownBackend:
    """Minimal ``MacroBackend``: time passes per action duration, the rocket is ready after 100 s, LAUNCH wins."""

    def __init__(self, codec, num_envs):
        self.codec, self.num_envs, self.device = codec, num_envs, torch.device("cpu")
        self.t = torch.zeros(num_envs)
        self.launched = torch.zeros(num_envs, dtype=torch.bool)

    def reset(self, env_ids=None):
        ids = torch.arange(self.num_envs) if env_ids is None else env_ids
        self.t[ids] = 0.0
        self.launched[ids] = False

    def raw(self):
        raw = self.codec.blank_raw(self.num_envs)
        raw.t = self.t.clone()
        raw.rocket_ready = self.t >= 100.0
        raw.launched = self.launched.clone()
        return raw

    def step(self, actions):
        self.t += self.codec.action_ticks[actions].float() / 60.0
        self.launched |= actions == self.codec.spec.A_LAUNCH

    def close(self):
        pass


def test_ppo_drives_the_real_macro_env_wrapper(tmp_path):
    """The trainer against the real ``MacroVecEnv`` + ``MacroCodec`` (observations, 203-action masks, durations,
    episode summaries); only the dynamics are a stand-in.  The policy has to learn: let 100 s pass, then launch."""
    macro_vec = pytest.importorskip("factorio_rl.envs.macro_vec")
    from factorio_rl import train_macro
    from factorio_rl.spec import MacroCodec, MacroSpec

    spec = MacroSpec()
    codec = MacroCodec(spec)
    make = lambda n: macro_vec.MacroVecEnv(_CountdownBackend(codec, n), codec,
                                           macro_vec.EnvConfig(max_game_seconds=400.0, max_steps=10 ** 9))
    g = torch.Generator().manual_seed(0)

    class RandomPolicy:
        def act(self, obs, mask, deterministic=False):
            return random_valid_actions(mask, g)

    rand = summarize_episodes(evaluate(make(64), RandomPolicy(), 128))
    env = make(64)
    cfg = small_cfg(total_steps=40_000, minibatch_size=1024, lr=1e-3, save_interval=0)
    ppo = PPO(env, cfg, run_dir=tmp_path / "run", action_groups=train_macro.macro_action_groups(env),
              stats_hook=train_macro.macro_live_stats, tensorboard=False, verbose=False)
    assert ppo.obs_dim == env.obs_dim and ppo.n_actions == spec.n_actions and ppo.spec_fingerprint == spec.fingerprint
    assert EpisodeStagger.limits(env) == (10 ** 9, 400.0)  # the limits of the real wrapper are found in env.cfg
    ppo.learn()
    buf = ppo.buffer
    assert buf.mask.gather(2, buf.actions.unsqueeze(2)).all()
    secs = env.action_seconds(buf.actions)
    assert torch.allclose(buf.discounts, cfg.gamma ** (secs / cfg.tau), atol=1e-6) and len(torch.unique(secs)) >= 3
    sto = summarize_episodes(evaluate(make(64), ppo.policy, 128, deterministic=False))
    det = summarize_episodes(evaluate(make(64), ppo.policy, 128, deterministic=True))
    print(f"macro wrapper: random win {rand['launched_rate']:.2f} in {rand['game_hours_mean'] * 3600:.0f} s / "
          f"{rand['length_mean']:.1f} decisions; PPO win {sto['launched_rate']:.2f} in {sto['game_hours_mean'] * 3600:.0f} s / "
          f"{sto['length_mean']:.1f} decisions (arg-max: {det['game_hours_mean'] * 3600:.0f} s)")
    assert rand["length_mean"] > 10 and sto["game_hours_mean"] < 0.75 * rand["game_hours_mean"]
    assert sto["launched_rate"] >= 0.99 and det["launched_rate"] >= 0.99 and sto["invalid_mean"] == 0
    assert sto["length_mean"] <= 5.0 and sto["game_hours_mean"] * 3600 <= 160.0  # optimum: 3 decisions, 121 s
    assert det["length_mean"] <= 4.0 and det["game_hours_mean"] * 3600 <= 135.0
    row = ppo.history[-1]
    for key in ("reward/launch", "reward/time", "reward/tech", "episode/stalled_rate", "actions/launch", "actions/wait",
                "actions/build", "live/techs_mean", "live/game_hours_mean"):
        assert key in row, key
    assert row["actions/launch"] > 0.2 and row["actions/research"] == 0.0 and row["episode/launched_rate"] >= 0.99
    assert sum(v for k, v in row.items() if k.startswith("actions/")) == pytest.approx(1.0)
    # the checkpoint is tied to the spec it was trained for
    policy = Policy.load(tmp_path / "run" / "ckpt_latest.pt", "cpu", spec=spec)
    obs, mask = make(4).reset()
    assert policy.spec_fingerprint == spec.fingerprint and mask.gather(1, policy.act(obs, mask).unsqueeze(1)).all()
    with pytest.raises(ValueError):
        Policy.load(tmp_path / "run" / "ckpt_latest.pt", "cpu", spec="not-this-spec")


def test_train_macro_cli_train_resume_evaluate(tmp_path):
    from factorio_rl import train_macro

    common = ["--runs-dir", str(tmp_path), "--device", "cpu", "--no-tensorboard"]
    net = ["--hidden-size", "64", "--num-layers", "2", "--lr", "1e-3", "--minibatch-size", "1024", "--rollout-len", "32"]
    res = train_macro.main(["--backend", "toy-techtree", "--num-envs", "64", "--total-steps", "2e4", "--run-name", "cli",
                            "--seed", "1", "--save-interval", "2", *net, *common])
    run = tmp_path / "cli"
    assert res["global_step"] == 10 * 32 * 64 and (run / "ckpt_latest.pt").exists() and (run / "run.json").exists()
    # resume: settings (backend, num_envs, network, ...) come from the run; only the new step budget is given
    res2 = train_macro.main(["--resume", str(run), "--total-steps", "3e4", *common])
    assert res2["run_dir"] == str(run) and res2["global_step"] == 15 * 32 * 64 and res2["updates"] == 15
    rows = list(csv.DictReader(open(run / "progress.csv")))
    assert [int(r["update"]) for r in rows] == list(range(1, 16))  # one table, continued
    ev = train_macro.main(["--resume", str(run / "ckpt_latest.pt"), "--eval-only", "--eval-episodes", "16", *common])
    assert set(ev["eval"]) == {"deterministic", "stochastic"}
    assert ev["eval"]["stochastic"]["episodes"] == 16 and len(ev["episodes"]["deterministic"]) == 16
    assert (run / "eval.json").exists()
    with pytest.raises(SystemExit):
        train_macro.main(["--eval-only", *common])


def test_select_checkpoint_scores_the_snapshots_from_before_a_resume_that_added_a_mask_only_flag(tmp_path):
    """A run resumed with --force-research holds snapshots of the base spec; train_macro trains on from them, so the selection scores them
    too, under the run's settings (a few hundred decisions in the simulator)."""
    from factorio_rl import train_macro

    common = ["--runs-dir", str(tmp_path), "--device", "cpu", "--no-tensorboard"]
    tiny = ["--backend", "sim", "--num-envs", "8", "--rollout-len", "8", "--hidden-size", "32", "--num-layers", "1",
            "--minibatch-size", "32", "--max-steps", "50", "--seed", "1"]
    train_macro.main([*tiny, "--total-steps", "128", "--snapshot-steps", "64", "--run-name", "r", *common])
    train_macro.main(["--resume", str(tmp_path / "r"), "--force-research", "--total-steps", "256", *common])
    out = _select_script().main([str(tmp_path / "r"), "--episodes", "2", "--fresh-episodes", "2", "--batch", "4", "--device", "cpu",
                                 "--no-write"])
    assert [c["global_step"] for c in out["candidates"]] == [64, 128, 192, 256]
    assert [c.get("skipped") for c in out["candidates"]] == [None] * 4 and out["selected"]["fresh"]["episodes"] == 2
    # a winner of the base spec: ckpt_selected.pt carries the run's spec, under which it was scored, so play.py takes it with the run's flags
    import json

    from factorio_rl.spec import MacroSpec

    run, plain, forced = tmp_path / "r", MacroSpec().fingerprint, MacroSpec(force_research=True).fingerprint
    for f in [*(run / "snapshots").glob("snap_*.pt"), run / "ckpt_best.pt", run / "ckpt_latest.pt"]:
        if f.exists() and torch.load(f, weights_only=True)["spec_fingerprint"] != plain:
            f.unlink()  # leaves the two snapshots from before the resume
    out = _select_script().main([str(run), "--episodes", "2", "--fresh-episodes", "0", "--device", "cpu"])
    src = torch.load(run / out["selected"]["files"][0], weights_only=True)
    chosen = torch.load(run / "ckpt_selected.pt", weights_only=True)
    assert out["selected"]["global_step"] in (64, 128) and src["spec_fingerprint"] == plain
    assert chosen["spec_fingerprint"] == forced and chosen["trained_spec_fingerprint"] == plain
    assert all(torch.equal(chosen["model"][k], v) for k, v in src["model"].items())
    assert Policy.load(run / "ckpt_selected.pt", "cpu", spec=MacroSpec(force_research=True)).meta["global_step"] == src["global_step"]
    sel = json.loads((run / "select.json").read_text())["selected"]
    assert (sel["spec_fingerprint"], sel["trained_spec_fingerprint"]) == (forced, plain)


def test_train_macro_cli_research_switch_is_a_setting_of_the_run(tmp_path):
    """--research-switch selects the MDP variant like --defence does: it is stored with the run, a resumed run
    inherits it, and the checkpoint belongs to the variant's spec (a few hundred decisions in the simulator)."""
    import json

    from factorio_rl import train_macro
    from factorio_rl.spec import MacroCodec, MacroSpec

    common = ["--runs-dir", str(tmp_path), "--device", "cpu", "--no-tensorboard"]
    tiny = ["--backend", "sim", "--num-envs", "8", "--rollout-len", "8", "--hidden-size", "32", "--num-layers", "1",
            "--minibatch-size", "32", "--max-steps", "50", "--seed", "1"]
    plain, switch = MacroSpec(), MacroSpec(research_switch=True)
    settings = lambda name: json.loads((tmp_path / name / "run.json").read_text())["settings"]
    res = train_macro.main([*tiny, "--research-switch", "--total-steps", "128", "--run-name", "switch", *common])
    assert res["global_step"] == 128 and settings("switch")["research_switch"] is True
    policy = Policy.load(tmp_path / "switch" / "ckpt_latest.pt", "cpu", spec=switch)
    assert policy.spec_fingerprint == switch.fingerprint != plain.fingerprint
    assert policy.obs_dim == MacroCodec(switch).obs_dim + switch.n_actions == MacroCodec(plain).obs_dim + plain.n_techs + plain.n_actions
    with pytest.raises(ValueError):
        Policy.load(tmp_path / "switch" / "ckpt_latest.pt", "cpu", spec=plain)
    # resumed without the option: the variant of the run
    res = train_macro.main(["--resume", str(tmp_path / "switch"), "--total-steps", "256", *common])
    assert res["global_step"] == 256 and settings("switch")["research_switch"] is True
    # ... and never the other one: the checkpoint refuses the default MDP
    with pytest.raises(ValueError):
        train_macro.main(["--resume", str(tmp_path / "switch"), "--no-research-switch", "--total-steps", "384", *common])
    # without the option nothing changes: the default spec, no such setting
    train_macro.main([*tiny, "--total-steps", "128", "--run-name", "plain", *common])
    assert "research_switch" not in settings("plain")
    assert Policy.load(tmp_path / "plain" / "ckpt_latest.pt", "cpu", spec=plain).spec_fingerprint == plain.fingerprint
    # --force-research (only the mask differs) is a setting of the run as well; a checkpoint of the same MDP without
    # it may be trained on in the forced variant, and what comes out belongs to the variant
    forced = MacroSpec(force_research=True)
    res = train_macro.main(["--resume", str(tmp_path / "plain" / "ckpt_latest.pt"), "--force-research", "--total-steps",
                            "256", "--run-name", "forced", *common])
    assert res["global_step"] == 256 and settings("forced")["force_research"] is True
    assert Policy.load(tmp_path / "forced" / "ckpt_latest.pt", "cpu", spec=forced).spec_fingerprint == forced.fingerprint
    with pytest.raises(ValueError):  # ... but no other change of the MDP: a research-switching checkpoint is refused
        train_macro.main(["--resume", str(tmp_path / "switch"), "--no-research-switch", "--force-research",
                          "--total-steps", "512", "--run-name", "forced2", *common])


def test_train_macro_job_settings_are_options_of_the_run(tmp_path, monkeypatch, capsys):
    """--builder-jobs, --remove, --bill, --cliffs, --caps-off and --duration-table (docs/PPO.md section 5): parser, the
    spec of build_env, errors for combinations the spec refuses, run.json, inheritance on resume and refusals."""
    import json

    import torch

    from factorio_rl import train_macro
    from factorio_rl.sim.durations import PRIOR_FILE, DurationTable, content_hash
    from factorio_rl.spec import JOB_SETTINGS, MacroSpec

    # parser: every job setting is an option; absent options stay absent (a resumed run keeps its settings)
    parser = train_macro.build_parser()
    assert all("--" + n.replace("_", "-") in parser._option_string_actions for n in JOB_SETTINGS)
    assert not {n for n in (*JOB_SETTINGS, "duration_table") if n in vars(parser.parse_args([]))}
    got = vars(parser.parse_args(["--builder-jobs", "--remove", "--no-bill", "--cliffs", "--no-caps-off", "--duration-table", "t.json"]))
    assert (got["builder_jobs"], got["remove"], got["bill"], got["cliffs"], got["caps_off"], got["duration_table"]) == \
        (True, True, False, True, False, "t.json")

    # build_env: the spec (fingerprints of docs/MACRO_SPEC.md section 10.1) and the table of the simulator
    def env_of(**flags):
        return train_macro.build_env({"backend": "sim", **flags}, 2, torch.device("cpu"), 1)

    assert env_of().spec.fingerprint == MacroSpec().fingerprint == "55897a13be6c"
    for flags, fp in (({"builder_jobs": True}, "ef49674aaae2"), ({"builder_jobs": True, "remove": True}, "c44ad37ce7cb"),
                      ({"builder_jobs": True, "bill": True}, "0ed9e29ef045")):
        env = env_of(**flags)
        assert env.spec.fingerprint == fp
        assert env.backend.duration_table.hash == DurationTable.load().hash  # the shipped prior
        assert env_of(**flags).spec.fingerprint == fp
    # combinations the spec refuses are a command-line error, not a traceback
    for argv in (["--remove"], ["--bill"], ["--remove", "--bill"]):
        with pytest.raises(SystemExit, match="builder_jobs"):
            train_macro.main(["--backend", "sim", "--num-envs", "2", "--device", "cpu", "--total-steps", "8", "--runs-dir",
                              str(tmp_path / "x"), *argv])
    for argv in (["--duration-table", "t.json"], ["--no-builder-jobs", "--duration-table", "t.json"]):
        with pytest.raises(SystemExit, match="--duration-table"):
            train_macro.main(["--backend", "sim", "--num-envs", "2", "--device", "cpu", "--total-steps", "8", "--runs-dir",
                              str(tmp_path / "x"), *argv])
    with pytest.raises(SystemExit, match="--duration-table"):  # a table that is not there
        train_macro.main(["--backend", "sim", "--num-envs", "2", "--device", "cpu", "--total-steps", "8", "--builder-jobs",
                          "--duration-table", str(tmp_path / "missing.json"), "--runs-dir", str(tmp_path / "x")])

    common = ["--runs-dir", str(tmp_path), "--device", "cpu", "--no-tensorboard"]
    tiny = ["--backend", "sim", "--num-envs", "8", "--rollout-len", "8", "--hidden-size", "32", "--num-layers", "1",
            "--minibatch-size", "32", "--max-steps", "50", "--seed", "1"]
    run = lambda name: json.loads((tmp_path / name / "run.json").read_text())
    prior = DurationTable.load()
    # a default run has none of it in run.json
    train_macro.main([*tiny, "--total-steps", "64", "--run-name", "plain", *common])
    assert not {n for n in (*JOB_SETTINGS, "duration_table") if n in run("plain")["settings"]} and "job_meta" not in run("plain")
    # a builder_jobs run stores the settings and the job model (the table's meta), and a resumed run inherits them
    res = train_macro.main([*tiny, "--builder-jobs", "--total-steps", "64", "--run-name", "jobs", *common])
    assert res["global_step"] == 64 and run("jobs")["settings"]["builder_jobs"] is True
    assert run("jobs")["job_meta"]["duration_table"] == prior.meta() and "duration_table" not in run("jobs")["settings"]
    policy = Policy.load(tmp_path / "jobs" / "ckpt_latest.pt", "cpu", spec=MacroSpec(builder_jobs=True))
    assert policy.spec_fingerprint == "ef49674aaae2"
    res = train_macro.main(["--resume", str(tmp_path / "jobs"), "--total-steps", "128", *common])
    assert res["global_step"] == 128 and run("jobs")["settings"]["builder_jobs"] is True and run("jobs")["job_meta"]["duration_table"] == prior.meta()
    ev = train_macro.main(["--resume", str(tmp_path / "jobs"), "--eval-only", "--eval-episodes", "2", "--eval-envs", "2",
                           "--eval-mode", "stochastic", *common])
    assert "stochastic" in ev["eval"]
    # every evaluation result names its abstraction; a default run's eval.json has no such key
    assert json.loads((tmp_path / "jobs" / "eval.json").read_text())["job_meta"] == run("jobs")["job_meta"]
    train_macro.main(["--resume", str(tmp_path / "plain"), "--eval-only", "--eval-episodes", "2", "--eval-envs", "2",
                      "--eval-mode", "stochastic", *common])
    assert "job_meta" not in json.loads((tmp_path / "plain" / "eval.json").read_text())
    # refused: another MDP (the fingerprint)
    with pytest.raises(ValueError, match="spec"):
        train_macro.main(["--resume", str(tmp_path / "jobs"), "--no-builder-jobs", "--total-steps", "192", *common])
    with pytest.raises(ValueError, match="spec"):
        train_macro.main(["--resume", str(tmp_path / "jobs"), "--cliffs", "--total-steps", "192", *common])
    with pytest.raises(ValueError, match="spec"):
        train_macro.main(["--resume", str(tmp_path / "plain"), "--builder-jobs", "--total-steps", "192", *common])
    # --cliffs and --caps-off are settings of the run, inherited, and the checkpoint refuses the MDP without them
    train_macro.main([*tiny, "--cliffs", "--caps-off", "--total-steps", "64", "--run-name", "cc", *common])
    assert run("cc")["settings"]["cliffs"] is True and run("cc")["settings"]["caps_off"] is True and "job_meta" not in run("cc")
    assert Policy.load(tmp_path / "cc" / "ckpt_latest.pt", "cpu", spec=MacroSpec(cliffs=True, caps_off=True)).spec_fingerprint \
        == MacroSpec(cliffs=True, caps_off=True).fingerprint
    train_macro.main(["--resume", str(tmp_path / "cc"), "--total-steps", "128", *common])
    assert run("cc")["settings"]["caps_off"] is True
    with pytest.raises(ValueError, match="spec"):
        train_macro.main(["--resume", str(tmp_path / "cc"), "--no-caps-off", "--total-steps", "192", *common])
    # a MacroSpec error without a job setting stays what it was (only the job settings turn it into a command-line error)
    with pytest.raises(ValueError, match="craft_ticks"):
        train_macro.build_env({"backend": "sim", "craft_ticks": 0}, 2, torch.device("cpu"), 1)
    # another table is a warning, not a refusal: the table is simulator data, not part of the fingerprint
    doc = prior.to_dict()
    doc["min_jobs"] = prior.min_jobs + 1
    doc["hash"] = content_hash(doc)
    other = tmp_path / "other_table.json"
    other.write_text(json.dumps(doc))
    assert DurationTable.load(other).hash != prior.hash
    with pytest.warns(UserWarning, match=f"duration table: trained with prior table {prior.hash}, now prior table {doc['hash']}"):
        ev = train_macro.main(["--resume", str(tmp_path / "jobs"), "--eval-only", "--duration-table", str(other), "--eval-episodes", "2",
                               "--eval-envs", "2", "--eval-mode", "stochastic", *common])  # a prior-trained policy on another table
    assert "stochastic" in ev["eval"] and f"warning: eval {tmp_path / 'jobs' / 'ckpt_latest.pt'}: duration table" in capsys.readouterr().out
    assert json.loads((tmp_path / "jobs" / "eval.json").read_text())["job_meta"]["duration_table"]["hash"] == doc["hash"]
    assert run("jobs")["job_meta"]["duration_table"] == prior.meta()  # --eval-only does not touch run.json
    # a run with an explicit table stores its absolute path; a resume from another directory finds it; a swap on resume warns
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path)
    train_macro.main([*tiny, "--builder-jobs", "--duration-table", "other_table.json", "--total-steps", "64", "--run-name", "own", *common])
    assert run("own")["settings"]["duration_table"] == str(other.resolve()) and run("own")["job_meta"]["duration_table"]["hash"] == doc["hash"]
    monkeypatch.chdir(tmp_path / "sub")
    train_macro.main(["--resume", str(tmp_path / "own"), "--total-steps", "128", *common])
    assert run("own")["job_meta"]["duration_table"]["hash"] == doc["hash"]
    capsys.readouterr()
    with pytest.warns(UserWarning, match="duration table"):
        train_macro.main(["--resume", str(tmp_path / "own"), "--duration-table", str(PRIOR_FILE), "--total-steps", "192", *common])
    assert "warning: resume" in capsys.readouterr().out and run("own")["job_meta"]["duration_table"]["hash"] == prior.hash
    # ... and the run says that it is a result of both tables, from which step on
    assert "job_meta_history" not in run("jobs") and "job_meta_history" not in run("plain")  # no swap, no key
    hist = run("own")["job_meta_history"]
    assert [(h["from_step"], h["job_meta"]["duration_table"]["hash"]) for h in hist] == [(0, doc["hash"]), (128, prior.hash)]
    train_macro.main(["--resume", str(tmp_path / "own"), "--total-steps", "256", *common])  # a later resume without a swap keeps it
    assert run("own")["job_meta_history"] == hist
    # the table is loaded once per run, for the training and the evaluation env alike
    loads = []
    real_load = DurationTable.load.__func__
    monkeypatch.setattr(DurationTable, "load", classmethod(lambda cls, path=None: loads.append(path) or real_load(cls, path)))
    train_macro.main([*tiny, "--builder-jobs", "--total-steps", "64", "--final-eval", "--eval-episodes", "2", "--eval-envs", "2",
                      "--eval-mode", "stochastic", "--run-name", "once", *common])
    assert len(loads) == 1
    monkeypatch.undo()
    # a run.json without the job model (older runs, another driver) is not compared: one line says so
    meta = run("own")
    meta.pop("job_meta")
    (tmp_path / "own" / "run.json").write_text(json.dumps(meta))
    train_macro.main(["--resume", str(tmp_path / "own"), "--total-steps", "320", *common])
    assert "the duration table cannot be compared" in capsys.readouterr().out


def test_train_macro_job_settings_small_rules(tmp_path, capsys):
    """Issue 46: the help of --duration-table says what the code does (another table warns), a toy backend refuses the job settings
    as a command-line error, and a resume with nothing left to train leaves run.json as it is (also under another table)."""
    import json
    import warnings

    from factorio_rl import train_macro
    from factorio_rl.sim.durations import DurationTable, content_hash

    table_help = " ".join(train_macro.build_parser()._option_string_actions["--duration-table"].help.split())
    assert "warns" in table_help and "refused" not in table_help

    # a toy backend has no MacroSpec and no simulator: the job settings are an error there, also when inherited from nothing but the flag
    for argv in (["--builder-jobs"], ["--cliffs"], ["--caps-off"], ["--builder-jobs", "--duration-table", "t.json"]):
        with pytest.raises(SystemExit, match="job setting of the simulator's MDP"):
            train_macro.main(["--backend", "toy-techtree", "--num-envs", "4", "--device", "cpu", "--total-steps", "8", "--runs-dir",
                              str(tmp_path / "x"), *argv])
    assert not (tmp_path / "x").exists()
    res = train_macro.main(["--backend", "toy-techtree", "--num-envs", "4", "--rollout-len", "4", "--hidden-size", "16", "--num-layers", "1",
                            "--minibatch-size", "8", "--no-builder-jobs", "--total-steps", "16", "--run-name", "toy", "--runs-dir",
                            str(tmp_path), "--device", "cpu", "--no-tensorboard"])  # switched off: nothing to refuse
    assert res["global_step"] == 16

    common = ["--runs-dir", str(tmp_path), "--device", "cpu", "--no-tensorboard"]
    tiny = ["--backend", "sim", "--num-envs", "8", "--rollout-len", "8", "--hidden-size", "32", "--num-layers", "1",
            "--minibatch-size", "32", "--max-steps", "50", "--seed", "1"]
    prior = DurationTable.load()
    doc = prior.to_dict()
    doc["min_jobs"] = prior.min_jobs + 1
    doc["hash"] = content_hash(doc)
    other = tmp_path / "other_table.json"
    other.write_text(json.dumps(doc))
    train_macro.main([*tiny, "--builder-jobs", "--total-steps", "64", "--run-name", "jobs", *common])
    run_file = tmp_path / "jobs" / "run.json"
    before = run_file.read_text()
    capsys.readouterr()
    # nothing left to train: another table is warned about, and the run stays a result of the table it was trained under
    with pytest.warns(UserWarning, match="duration table"):
        res = train_macro.main(["--resume", str(tmp_path / "jobs"), "--duration-table", str(other), "--total-steps", "64", *common])
    out = capsys.readouterr().out
    assert res["global_step"] == 64 and "nothing to do" in out and "run.json is left as it is" in out
    assert run_file.read_text() == before and "job_meta_history" not in json.loads(before)
    # ... nor does another setting of such a resume reach run.json
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        train_macro.main(["--resume", str(tmp_path / "jobs"), "--max-steps", "60", "--total-steps", "64", *common])
    assert run_file.read_text() == before
    # a resume that trains records the swap, from the step it starts at
    with pytest.warns(UserWarning, match="duration table"):
        train_macro.main(["--resume", str(tmp_path / "jobs"), "--duration-table", str(other), "--total-steps", "128", *common])
    after = json.loads(run_file.read_text())
    assert [(h["from_step"], h["job_meta"]["duration_table"]["hash"]) for h in after["job_meta_history"]] == [(0, prior.hash), (64, doc["hash"])]
    # a checkpoint without a run.json gets one, also when there is nothing to train
    run_file.unlink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        train_macro.main(["--resume", str(tmp_path / "jobs"), "--builder-jobs", "--total-steps", "128", *common])
    assert json.loads(run_file.read_text())["settings"]["builder_jobs"] is True


def test_play_py_plays_the_job_settings_in_the_simulator_and_refuses_them_in_the_real_game(tmp_path):
    """Issue 46, T4: ``scripts/play.py`` has the options of the job settings for ``--backend sim`` (the trace header records the flags and the job
    model), a checkpoint trained with them plays there, and the real backend, which runs none of them yet, refuses before a game starts."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    from factorio_rl import train_macro
    from factorio_rl.spec import JOB_SETTINGS, MacroSpec
    from factorio_rl.trace import Trace, spec_for_trace

    root = Path(__file__).resolve().parent.parent
    env = {**__import__("os").environ, "PYTHONPATH": str(root)}

    def play(*argv):
        return subprocess.run([sys.executable, str(root / "scripts" / "play.py"), "--max-steps", "40", "--quiet", *argv], cwd=tmp_path, env=env,
                              capture_output=True, text=True, timeout=300)

    train_macro.main(["--backend", "sim", "--num-envs", "8", "--rollout-len", "8", "--hidden-size", "32", "--num-layers", "1", "--minibatch-size", "32",
                      "--max-steps", "50", "--seed", "1", "--builder-jobs", "--bill", "--total-steps", "64", "--run-name", "jobs", "--runs-dir",
                      str(tmp_path), "--device", "cpu", "--no-tensorboard"])
    ckpt = f"ckpt:{tmp_path / 'jobs' / 'ckpt_latest.pt'}"

    r = play("--backend", "sim", "--policy", ckpt, "--builder-jobs", "--bill", "--name", "jobs")
    assert r.returncode == 0, r.stdout + r.stderr
    tr = Trace.load(tmp_path / "runs" / "play" / "jobs.jsonl")
    want = MacroSpec(builder_jobs=True, bill=True)
    assert tr.spec_fingerprint == want.fingerprint and spec_for_trace(tr).fingerprint == want.fingerprint
    assert {n for n in JOB_SETTINGS if tr.meta["spec_flags"].get(n)} == {"builder_jobs", "bill"}
    run_meta = json.loads((tmp_path / "jobs" / "run.json").read_text())["job_meta"]
    assert tr.meta["job_meta"] == run_meta and run_meta["duration_table"]["label"] == "prior"  # the job model the game was played under, as the run records it

    r = play("--backend", "sim", "--policy", ckpt, "--name", "plain")  # the checkpoint against the default spec: the fingerprint refuses it
    assert r.returncode != 0 and "was trained for spec" in r.stderr and not (tmp_path / "runs" / "play" / "plain.jsonl").exists()
    assert "its run.json names the spec options --bill --builder-jobs" in r.stderr and "play with --backend sim only" in r.stderr  # what to pass, not two hashes only

    r = play("--backend", "sim", "--policy", "scripted", "--cliffs", "--caps-off", "--name", "nojobs")  # settings without the builder: no table, no job model
    assert r.returncode == 0, r.stdout + r.stderr
    meta = Trace.load(tmp_path / "runs" / "play" / "nojobs.jsonl").meta
    assert meta["spec_flags"].get("cliffs") and meta["spec_flags"].get("caps_off") and "job_meta" not in meta
    r = play("--backend", "sim", "--policy", "scripted", "--name", "default")  # the default game's header is what it was
    assert r.returncode == 0, r.stdout + r.stderr
    meta = Trace.load(tmp_path / "runs" / "play" / "default.jsonl").meta
    assert "spec_flags" not in meta and "job_meta" not in meta

    for name in JOB_SETTINGS:  # every setting is refused for the real game by the parser: no server is started
        if name == "builder_kinds":  # the real builder's setting (docs/EXECUTOR.md 15.11): the real game runs it, with --real-builder only
            r = play("--backend", "real", "--policy", "scripted", "--instance", "97", "--builder-kinds", "--name", "real")
            assert r.returncode == 2 and "--builder-kinds" in r.stderr and "--real-builder" in r.stderr, r.stderr
            continue
        flags = ["--" + name.replace("_", "-")] + (["--builder-jobs"] if name in ("remove", "bill") else [])
        r = play("--backend", "real", "--policy", "scripted", "--instance", "97", *flags, "--name", "real")
        assert r.returncode == 2 and "the real backend does not run the job settings yet" in r.stderr, r.stderr
    for argv, said in ((["--remove"], "need builder_jobs=True"), (["--bill"], "need builder_jobs=True"),
                       (["--duration-table", "t.json"], "is the duration table of --builder-jobs"),
                       (["--builder-jobs", "--duration-table", "missing.json"], "--duration-table missing.json")):
        r = play("--backend", "sim", "--policy", "scripted", *argv, "--name", "bad")
        assert r.returncode != 0 and said in r.stderr, r.stderr
    assert not (tmp_path / "runs" / "play" / "real.jsonl").exists() and not (tmp_path / "runs" / "play" / "bad.jsonl").exists()
