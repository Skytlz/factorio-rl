#!/usr/bin/env python3
"""Evaluate a policy trained by ``scripts/micro_train.py`` in the real game and show what it builds.

    .venv/bin/python scripts/micro_eval.py runs/micro_exp_grid_a/ckpt_latest.pt
    .venv/bin/python scripts/micro_eval.py runs/micro_exp_l2_grid/ckpt_latest.pt --level 2 --show 3
    .venv/bin/python scripts/micro_eval.py runs/micro_exp_mlp_default/ckpt_latest.pt --argmax

The checkpoint's spec fingerprint must match the level.  Uses Factorio instance ids 30.. .
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from factorio_rl.agent import Policy  # noqa: E402
from factorio_rl.envs.micro_env import (  # noqa: E402
    MicroConfig, MicroVecEnv, exit_on_sigterm, expected_plates, render, summarize,
)
from micro_train import GridActorCritic  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("checkpoint")
    p.add_argument("--level", type=int, default=1)
    p.add_argument("--episodes", type=int, default=1024)
    p.add_argument("--arenas", type=int, default=256, help="arenas per server")
    p.add_argument("--instances", type=int, default=1)
    p.add_argument("--first-id", type=int, default=30)
    p.add_argument("--eval-ticks", type=int, default=3600)
    p.add_argument("--argmax", action="store_true", help="most probable action instead of sampling")
    p.add_argument("--show", type=int, default=1, help="print this many finished layouts")
    p.add_argument("--seed", type=int, default=20_000)
    args = p.parse_args()
    exit_on_sigterm()
    cfg = MicroConfig(level=args.level, arenas_per_instance=args.arenas, eval_ticks=args.eval_ticks,
                      instance_ids=tuple(range(args.first_id, args.first_id + args.instances)))
    with MicroVecEnv(cfg) as env:
        spec = env.spec
        stored = torch.load(args.checkpoint, map_location="cpu", weights_only=True).get("model_class", "")
        grid = stored.endswith("GridActorCritic")  # the convolutional policy of micro_train.py; otherwise the default MLP
        policy = Policy.load(args.checkpoint, device=env.device, spec=spec, seed=args.seed,
                             model=(lambda kw: GridActorCritic(**kw)) if grid else None)
        print(f"{spec.summary()}\npolicy: {policy.meta.get('model_class')} trained for {policy.meta.get('episodes_total')} episodes")
        full = expected_plates(cfg.eval_ticks, env.max_chains, via_inserter=env.reward_source == "stored")
        obs, mask = env.reset(seed=args.seed)
        episodes, shown = [], 0
        while len(episodes) < args.episodes:
            obs, mask, _, _, info = env.step(policy.act(obs, mask, args.argmax))
            if info["episodes"]:
                episodes.extend(info["episodes"])
                while shown < args.show:
                    ep = info["episodes"][shown]
                    print(f"\narena {ep['env']}: {ep['plates']:.0f} plates, {ep['placed']} entities placed")
                    print(render(spec, info["final_obs"][ep["env"]]))
                    shown += 1
        s = summarize(episodes, full=full)
        print(f"\n{'arg-max' if args.argmax else 'sampled'} policy: {s['plates_mean']:.2f} plates/episode (maximum {full}), "
              f"every chain in {s['full_rate']:.1%}, any plate in {s['any_rate']:.1%} of {s['episodes']} episodes")


if __name__ == "__main__":
    main()
