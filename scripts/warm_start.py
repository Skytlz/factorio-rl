#!/usr/bin/env python3
"""Warm-start a strategist policy from the scripted strategist, then let PPO take over (simulator).

    .venv/bin/python scripts/warm_start.py --defence --run-name sim_defence_ws --ppo-steps 3e8

Why: on the defence MDP a policy trained from scratch learns to defend, but it decides so
often that a training episode ends hours before the rocket (docs/PPO.md section 11).  The
scripted strategist reaches the launch in the simulator, so its decisions are a place to start.

1. **Imitation (DAgger).**  The scripted strategist labels every state of ``--bc-envs``
   simulated games.  A growing share of the decisions (``--beta-max``) is taken by the learner
   instead, so the labels also cover the states that its own mistakes lead to.  The samples
   go into a reservoir (a uniform sample of everything seen), the policy network is trained
   on it with the masked cross-entropy.
2. **Critic warm-up.**  PPO's critic knows nothing yet: the policy is frozen for
   ``--critic-updates`` updates while the critic learns the value of that policy.
3. **PPO** as in ``factorio_rl.train_macro`` (same trainer, same checkpoints), with a lower
   learning rate and entropy bonus, since it does not start from noise.

Files in ``runs/<run-name>``: ``ckpt_bc.pt`` (after stage 1), ``ckpt_latest.pt``, ``progress.csv``,
``warm_start.json`` (settings, imitation curve, evaluations).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from factorio_rl import paths  # noqa: E402
from factorio_rl.agent.model import ActorCritic, Policy  # noqa: E402
from factorio_rl.agent.ppo import PPO, PPOConfig, evaluate, summarize_episodes  # noqa: E402
from factorio_rl.baselines.scripted import ScriptedStrategist  # noqa: E402
from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv  # noqa: E402
from factorio_rl.sim.factory_sim import FactorySim  # noqa: E402
from factorio_rl.spec import MacroCodec, MacroSpec, RewardConfig  # noqa: E402
from factorio_rl.train_macro import macro_action_groups, macro_live_stats  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--defence", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=12000, help="decisions per episode (all stages)")
    ap.add_argument("--max-game-hours", type=float, default=12.0)
    g = ap.add_argument_group("imitation")
    g.add_argument("--bc-envs", type=int, default=512)
    g.add_argument("--collect-steps", type=int, default=6000, help="vector steps of data collection")
    g.add_argument("--beta-max", type=float, default=0.5, help="largest share of decisions taken by the learner")
    g.add_argument("--beta-warm", type=int, default=1200, help="vector steps with the scripted strategist alone")
    g.add_argument("--beta-ramp", type=int, default=2400, help="vector steps over which the learner's share grows")
    g.add_argument("--buffer", type=int, default=1_200_000, help="reservoir size (samples)")
    g.add_argument("--bc-lr", type=float, default=1e-3)
    g.add_argument("--bc-batch", type=int, default=4096)
    g.add_argument("--bc-updates", type=int, default=2, help="minibatches per vector step while collecting")
    g.add_argument("--bc-polish", type=int, default=3000, help="minibatches after the collection")
    g.add_argument("--eval-episodes", type=int, default=128)
    g = ap.add_argument_group("PPO")
    g.add_argument("--ppo-envs", type=int, default=4096)
    g.add_argument("--ppo-steps", type=float, default=3e8, help="decisions of stages 2 + 3 (0: stop after the imitation)")
    g.add_argument("--critic-updates", type=int, default=100)
    g.add_argument("--ppo-lr", type=float, default=1e-4)
    g.add_argument("--ent", type=float, default=0.003)
    g.add_argument("--decision-cost", type=float, default=0.003, help="RewardConfig.decision while training")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    spec = MacroSpec(defence=a.defence)
    run_dir = Path(paths.RUNS_DIR) / a.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"args": vars(a), "spec": spec.fingerprint, "imitation": [], "eval": {}}

    def make_env(n: int, seed: int, reward: RewardConfig | None = None) -> MacroVecEnv:
        return MacroVecEnv(FactorySim(spec, n, device, None, seed), MacroCodec(spec, device, reward),
                           EnvConfig(max_game_seconds=a.max_game_hours * 3600.0, max_steps=a.max_steps))

    def play(model, tag: str) -> dict:
        env = make_env(min(a.eval_episodes, 256), a.seed + 10_000)
        t0 = time.time()
        eps = evaluate(env, Policy(model, spec_fingerprint=spec.fingerprint), a.eval_episodes)
        env.close()
        s = summarize_episodes(eps)
        print(f"eval [{tag}]: " + " ".join(f"{k}={v:.4g}" for k, v in s.items()) + f"  ({time.time() - t0:.0f}s)", flush=True)
        report["eval"][tag] = s
        (run_dir / "warm_start.json").write_text(json.dumps(report, indent=1))
        return s

    cfg = PPOConfig(total_steps=int(a.ppo_steps), lr=a.ppo_lr, ent_coef=a.ent, ent_coef_final=a.ent / 3.0, seed=a.seed)

    # ------------------------------------------------------------------ 1. imitation
    env = make_env(a.bc_envs, a.seed)
    model = ActorCritic(env.obs_dim, env.n_actions, **cfg.model_kwargs()).to(device)
    policy_params = list(model.pi_trunk.parameters()) + list(model.pi_head.parameters())
    opt = torch.optim.Adam(policy_params, lr=a.bc_lr)
    strat = ScriptedStrategist(spec)
    gen = torch.Generator(device=device)
    gen.manual_seed(a.seed)
    cap, B = a.buffer, a.bc_envs
    b_obs = torch.empty((cap, env.obs_dim), dtype=torch.float16, device=device)
    b_mask = torch.empty((cap, env.n_actions), dtype=torch.bool, device=device)
    b_act = torch.empty((cap,), dtype=torch.long, device=device)
    seen, episodes, t0 = 0, [], time.time()
    agree_sum, agree_n, loss_val = 0.0, 0, float("nan")

    def bc_step(lr: float) -> float:
        size = min(seen, cap)
        idx = torch.randint(size, (a.bc_batch,), device=device, generator=gen)
        logp, _, _ = model.evaluate_actions(b_obs[idx].float(), b_mask[idx], b_act[idx])
        loss = -logp.mean()
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return float(loss)

    obs, mask = env.reset()
    for step in range(a.collect_steps):
        expert = strat.act(env.raw, mask)
        with torch.no_grad():
            out = model.act(obs, mask, generator=gen)
            agree_sum += float((model.act(obs, mask, deterministic=True).action == expert).float().mean())
            agree_n += 1
        # reservoir: every sample seen so far is in the buffer with the same probability
        g_idx = seen + torch.arange(B, device=device)
        slot = torch.where(g_idx < cap, g_idx, (torch.rand(B, device=device, generator=gen) * (g_idx + 1).float()).long())
        keep = slot < cap
        b_obs[slot[keep]] = obs[keep].to(torch.float16)
        b_mask[slot[keep]] = mask[keep].bool()
        b_act[slot[keep]] = expert[keep]
        seen += B
        beta = min(a.beta_max, max(0.0, (step - a.beta_warm) / max(1, a.beta_ramp)) * a.beta_max)
        own = torch.rand(B, device=device, generator=gen) < beta
        with torch.no_grad():
            obs, mask, _, _, info = env.step(torch.where(own, out.action, expert))
        episodes += info["episodes"]
        if min(seen, cap) >= 4 * a.bc_batch:
            model.train()
            for _ in range(a.bc_updates):
                loss_val = bc_step(a.bc_lr)
            model.eval()
        if (step + 1) % 250 == 0:
            recent = episodes[-256:]
            row = {"step": step + 1, "samples": seen, "beta": round(beta, 3), "loss": round(loss_val, 4),
                   "agree": round(agree_sum / max(agree_n, 1), 4), "episodes": len(episodes),
                   "launched": round(sum(e["launched"] for e in recent) / max(len(recent), 1), 3),
                   "hours": round(sum(e["game_hours"] for e in recent) / max(len(recent), 1), 2), "wall_s": round(time.time() - t0)}
            report["imitation"].append(row)
            print("imitation " + " ".join(f"{k}={v}" for k, v in row.items()), flush=True)
            agree_sum, agree_n = 0.0, 0
    env.close()
    model.train()
    for i in range(a.bc_polish):  # a few more passes over the reservoir, learning rate decaying to a tenth
        loss_val = bc_step(a.bc_lr * (1.0 - 0.9 * i / max(1, a.bc_polish)))
    model.eval()
    print(f"imitation done: {seen} samples, final loss {loss_val:.4f}, {time.time() - t0:.0f}s", flush=True)
    del b_obs, b_mask, b_act
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------ 2. + 3. PPO
    reward = RewardConfig(decision=a.decision_cost) if a.decision_cost else None
    env = make_env(a.ppo_envs, a.seed + 1, reward)
    trainer = PPO(env, cfg, model=model, run_dir=run_dir, action_groups=macro_action_groups(env), stats_hook=macro_live_stats)
    trainer.save(run_dir / "ckpt_bc.pt")
    play(model, "imitation")
    if a.ppo_steps <= 0:
        trainer.close()
        return 0
    for p in policy_params:
        p.requires_grad_(False)
    for _ in range(a.critic_updates):
        trainer.train_one_update()
    for p in policy_params:
        p.requires_grad_(True)
    trainer.save(run_dir / "ckpt_critic.pt")
    print(f"critic warm-up done at step {trainer.global_step}", flush=True)
    trainer.learn()
    trainer.save(run_dir / "ckpt_latest.pt")
    play(model, "ppo")
    trainer.close()
    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
