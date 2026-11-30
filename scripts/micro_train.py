#!/usr/bin/env python3
"""Train the project's PPO on the skill-level ("micro") environment in the real game.

The trainer is ``factorio_rl.agent.PPO`` exactly as it is used for the strategist level; only
the hyper-parameters differ (episodes are 2-4 decisions long and all end together).

    .venv/bin/python scripts/micro_train.py --minutes 3                       # level 1, default MLP
    .venv/bin/python scripts/micro_train.py --minutes 5 --shaping 0.3 --run micro_l1_shaped
    .venv/bin/python scripts/micro_train.py --level 2 --minutes 10 --model grid

Writes ``runs/<run>/progress.csv`` (one row per update with ``micro/plates`` = mean plates per
episode of that update, ``micro/full`` = share of episodes with a complete drill -> furnace
line, ...), ``curve.json`` (the learning curve plus oracle / random reference scores) and the
PPO checkpoints.  Uses Factorio instance ids 30.. (one per server).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorio_rl import paths  # noqa: E402
from factorio_rl.agent import PPO, PPOConfig  # noqa: E402
from factorio_rl.agent import distributions as D  # noqa: E402
from factorio_rl.envs.micro_env import (  # noqa: E402
    MicroConfig, MicroVecEnv, ScriptedOracle, exit_on_sigterm, expected_plates, random_valid_actions, run_policy, summarize,
)


class GridActorCritic(nn.Module):
    """A small fully convolutional actor-critic for the ``[C, H, W]`` grid observation.

    The placement logits are a ``[channels, H, W]`` map computed by 3x3 convolutions, so the
    rule "a furnace goes where the drop marker is" is learned once and holds at every tile -
    the flat MLP of ``factorio_rl.agent`` has to learn it separately for each of the 121
    anchors.  It plugs into the unchanged trainer through ``PPO(env, cfg, model=...)``
    (the ``ActorCriticLike`` protocol of ``factorio_rl/agent/model.py``).
    """

    def __init__(self, obs_shape, n_actions: int, width: int = 64, depth: int = 4, policy_head_gain: float = 0.01):
        super().__init__()
        C, H, W = (int(v) for v in obs_shape)
        self.obs_shape, self.n_actions, self.width, self.depth = (C, H, W), int(n_actions), int(width), int(depth)
        self.policy_head_gain = float(policy_head_gain)
        self.n_channels = (self.n_actions - 1) // (H * W)
        assert self.n_channels * H * W + 1 == self.n_actions, "n_actions must be channels * H * W + 1"

        def tower() -> nn.Sequential:
            mods, c = [], C
            for _ in range(depth):
                mods += [nn.Conv2d(c, width, 3, padding=1), nn.ReLU()]
                c = width
            return nn.Sequential(*mods)

        self.pi_body, self.v_body = tower(), tower()
        self.pi_map = nn.Conv2d(width, self.n_channels, 1)
        self.pi_done = nn.Linear(2 * width, 1)
        self.v_head = nn.Sequential(nn.Linear(2 * width, 128), nn.ReLU(), nn.Linear(128, 1))
        with torch.no_grad():  # start from a (nearly) uniform policy over the valid actions
            self.pi_map.weight.mul_(self.policy_head_gain)
            self.pi_map.bias.zero_()
            self.pi_done.weight.mul_(self.policy_head_gain)
            self.pi_done.bias.zero_()

    @staticmethod
    def _pool(h: torch.Tensor) -> torch.Tensor:
        return torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)

    def _grid(self, obs: torch.Tensor) -> torch.Tensor:
        return obs.reshape(obs.shape[0], *self.obs_shape)

    def logits(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.pi_body(self._grid(obs))
        return torch.cat([self.pi_map(h).flatten(1), self.pi_done(self._pool(h))], 1)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.v_head(self._pool(self.v_body(self._grid(obs)))).squeeze(-1)

    def forward(self, obs: torch.Tensor):
        return self.logits(obs), self.value(obs)

    def act(self, obs, mask, deterministic: bool = False, generator: torch.Generator | None = None):
        logits, value = self.forward(obs)
        logp_all, mask = D.masked_log_probs(logits, mask)
        action = D.mode(logp_all, mask) if deterministic else D.sample(logp_all, mask, generator)
        return action, logp_all.gather(-1, action.unsqueeze(-1)).squeeze(-1), value

    def evaluate_actions(self, obs, mask, actions):
        logits, value = self.forward(obs)
        logp_all, mask = D.masked_log_probs(logits, mask)
        return logp_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1), D.entropy(logp_all, mask), value

    @torch.no_grad()
    def scale_value_head(self, factor: float) -> None:
        last = self.v_head[-1]
        last.weight.mul_(factor)
        last.bias.mul_(factor)

    def config_dict(self) -> dict:
        return {"obs_shape": list(self.obs_shape), "n_actions": self.n_actions, "width": self.width, "depth": self.depth,
                "policy_head_gain": self.policy_head_gain}

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--level", type=int, default=1)
    p.add_argument("--arenas", type=int, default=256, help="arenas per server")
    p.add_argument("--instances", type=int, default=4, help="number of servers")
    p.add_argument("--first-id", type=int, default=30)
    p.add_argument("--eval-ticks", type=int, default=3600)
    p.add_argument("--shaping", type=float, default=0.0, help="reward for a drill placed on ore (0 = plates only)")
    p.add_argument("--shaping-smelted", type=float, default=0.0,
                   help="level 3: fraction of a stored plate paid for every smelted plate (0 = stored plates only)")
    p.add_argument("--minutes", type=float, default=3.0, help="wall-clock training budget")
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many env decisions (0 = time budget only)")
    p.add_argument("--model", choices=["mlp", "grid"], default="mlp", help="mlp = the project's default ActorCritic")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--episodes-per-update", type=int, default=4, help="episodes per arena between PPO updates")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--ent-coef-final", type=float, default=0.001)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=2048)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run", default=None, help="run name under runs/ (default: micro_l<level>_<model>)")
    p.add_argument("--baseline-episodes", type=int, default=2048, help="episodes for the oracle / random reference scores")
    args = p.parse_args()
    exit_on_sigterm()

    run_dir = paths.RUNS_DIR / (args.run or f"micro_l{args.level}_{args.model}")
    cfg = MicroConfig(level=args.level, arenas_per_instance=args.arenas, eval_ticks=args.eval_ticks, shaping_ore=args.shaping,
                      shaping_smelted=args.shaping_smelted,
                      instance_ids=tuple(range(args.first_id, args.first_id + args.instances)), seed=args.seed, device=args.device)
    with MicroVecEnv(cfg) as env:
        spec = env.spec
        print(spec.summary())
        print(f"{env.num_envs} arenas on {env.n_instances} servers, evaluation window {cfg.eval_ticks} ticks, device {env.device}")
        full = expected_plates(cfg.eval_ticks, env.max_chains, via_inserter=env.reward_source == "stored")

        # reference scores on this very env
        gen = torch.Generator(device=env.device).manual_seed(args.seed)
        ref = {
            "oracle": summarize(run_policy(env, ScriptedOracle(spec).act, args.baseline_episodes, seed=10_000), full=full),
            "random": summarize(run_policy(env, lambda o, m: random_valid_actions(m, gen), args.baseline_episodes, seed=10_000), full=full),
        }
        env.pop_stats()
        for name, s in ref.items():
            print(f"  {name:6s}: {s['plates_mean']:6.2f} plates/episode, all chains in {s['full_rate']:.1%} of {s['episodes']} episodes")

        T = spec.placement_steps * args.episodes_per_update
        total = args.max_steps if args.max_steps > 0 else 10 ** 12
        ppo_cfg = PPOConfig(
            rollout_len=T, total_steps=total, gamma=1.0, gae_lambda=0.95, lr=args.lr, lr_schedule="constant",
            ent_coef=args.ent_coef, ent_coef_final=args.ent_coef_final, ent_schedule="constant" if args.max_steps <= 0 else "linear",
            update_epochs=args.epochs, minibatch_size=args.minibatch, hidden_size=args.hidden, num_layers=args.layers,
            seed=args.seed, stat_window=env.num_envs * args.episodes_per_update, save_interval=0, log_interval=0,
        )
        model = GridActorCritic(spec.obs_shape, spec.n_actions) if args.model == "grid" else None
        ppo = PPO(env, ppo_cfg, model=model, run_dir=run_dir, stats_hook=lambda trainer: env.pop_stats(), tensorboard=False, verbose=False)
        n_params = sum(q.numel() for q in ppo.model.parameters())
        print(f"PPO: {type(ppo.model).__name__} with {n_params:,} parameters, {T} steps x {env.num_envs} arenas = {T * env.num_envs} samples per update")

        curve: list[dict] = []
        t0 = time.perf_counter()
        deadline = t0 + 60.0 * args.minutes
        entropy_span = (args.ent_coef, args.ent_coef_final)

        def callback(trainer: PPO, row: dict):
            now = time.perf_counter() - t0
            point = {"update": int(row["update"]), "seconds": now, "episodes": trainer.episodes_total, "steps": int(row["steps"]),
                     "plates": row.get("micro/plates"), "full": row.get("micro/full"), "all": row.get("micro/all"),
                     "any": row.get("micro/any"), "drills_on_ore": row.get("micro/drills_on_ore"), "return": row["episode/return_mean"],
                     "entropy": row["loss/entropy"], "fps": row["fps"]}
            curve.append(point)
            trainer.logger.log(trainer.global_step, row)
            if point["update"] % 10 == 0 or point["update"] <= 3:
                print(f"[{point['update']:4d}] {now:6.1f}s  episodes {point['episodes']:8d}  plates {point['plates']:6.2f}  "
                      f"all-chains {point['all']:6.1%}  any {point['any']:6.1%}  drill-on-ore {point['drills_on_ore']:.2f}  "
                      f"entropy {point['entropy']:.2f}  {point['fps']:.0f} steps/s", flush=True)
            if args.max_steps <= 0:
                # anneal the entropy bonus over the time budget (the step budget is unknown in advance)
                frac = min(1.0, now / (60.0 * args.minutes))
                trainer.cfg.ent_coef = entropy_span[0] + (entropy_span[1] - entropy_span[0]) * frac
            return time.perf_counter() < deadline

        ppo.learn(callback=callback)
        train_seconds = time.perf_counter() - t0
        ppo.save(run_dir / "ckpt_latest.pt")

        # final evaluation of the learned policy (sampled and arg-max) on fresh patches
        pol = ppo.policy
        final = {
            "sampled": summarize(run_policy(env, lambda o, m: pol.act(o, m, False), args.baseline_episodes, seed=20_000), full=full),
            "argmax": summarize(run_policy(env, lambda o, m: pol.act(o, m, True), args.baseline_episodes, seed=20_000), full=full),
        }
        for name, s in final.items():
            print(f"  PPO {name:7s}: {s['plates_mean']:6.2f} plates/episode, all chains in {s['full_rate']:.1%} of {s['episodes']} episodes")
        out = {"args": vars(args), "spec": spec.summary(), "num_envs": env.num_envs, "full_plates": full, "reference": ref,
               "final": final, "train_seconds": train_seconds, "episodes": ppo.episodes_total, "parameters": n_params,
               "model": type(ppo.model).__name__, "curve": curve}
        (run_dir / "curve.json").write_text(json.dumps(out, indent=1))
        ppo.close()
        print(f"trained {ppo.episodes_total} episodes in {train_seconds:.0f} s ({ppo.episodes_total / train_seconds:.0f} episodes/s incl. PPO updates); "
              f"wrote {run_dir}/curve.json")


if __name__ == "__main__":
    main()
