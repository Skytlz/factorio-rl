#!/usr/bin/env python3
"""Throughput of PPO training (rollout and update separately), by default on a dummy environment.

The dummy env produces random observations / masks / rewards with the real task's shapes
(obs_dim 1013, 203 actions) at negligible cost, so its numbers are an upper bound for the
samples/s of training.  ``--backend sim`` measures the same with the simulator in the loop,
which shows what the bottleneck of real training is (env stepping, acting, or the update).

    .venv/bin/python scripts/ppo_bench.py                          # cuda and cpu, 4096 envs x 64 steps
    .venv/bin/python scripts/ppo_bench.py --devices cuda --backend sim --updates 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorio_rl.agent import PPO, PPOConfig  # noqa: E402
from factorio_rl.agent.toy_envs import DummyVecEnv, random_valid_actions  # noqa: E402


def make_env(args, dev: torch.device):
    if args.backend == "dummy":
        return DummyVecEnv(args.num_envs, dev, seed=0, obs_dim=args.obs_dim, n_actions=args.n_actions)
    from factorio_rl.train_macro import build_env

    return build_env({"backend": args.backend}, args.num_envs, dev, 0)


def bench(device: str, args) -> dict:
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats(dev)
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    env = make_env(args, dev)
    cfg = PPOConfig(rollout_len=args.rollout_len, minibatch_size=args.minibatch_size, update_epochs=args.epochs,
                    hidden_size=args.hidden_size, num_layers=args.num_layers, target_kl=0.0,  # no early stop: full cost
                    separate_value_trunk=not args.shared_trunk, log_interval=0, save_interval=0)
    ppo = PPO(env, cfg, verbose=False)
    batch = ppo.buffer.size
    lr, ent = ppo.hyper()
    # env stepping alone (uniformly random valid actions), to separate the env's cost from the agent's
    gen = torch.Generator(device=dev)
    gen.manual_seed(0)
    with torch.no_grad():
        obs, mask = env.reset()
        sync(); t0 = time.perf_counter()
        for _ in range(args.rollout_len):
            obs, mask, *_ = env.step(random_valid_actions(mask, gen))
        sync(); env_s = time.perf_counter() - t0
    collect, update = [], []
    for i in range(args.warmup + args.updates):
        sync(); t0 = time.perf_counter()
        ppo.collect()
        sync(); t1 = time.perf_counter()
        ppo.update(lr, ent)
        sync(); t2 = time.perf_counter()
        if i >= args.warmup:
            collect.append(t1 - t0)
            update.append(t2 - t1)
    c, u = sum(collect) / len(collect), sum(update) / len(update)
    grad_steps = args.epochs * -(-batch // min(args.minibatch_size, batch))
    out = {
        "device": device, "backend": args.backend, "env": type(env).__name__, "num_envs": env.num_envs,
        "rollout_len": args.rollout_len, "batch": batch, "obs_dim": env.obs_dim, "n_actions": env.n_actions,
        "params": sum(p.numel() for p in ppo.model.parameters()), "epochs": args.epochs,
        "minibatch_size": args.minibatch_size, "grad_steps_per_update": grad_steps,
        "env_only_sps": batch / env_s,  # env.step with random valid actions, no network
        "collect_s": c, "update_s": u,
        "rollout_sps": batch / c,  # acting + storage + env + GAE
        "update_sps": batch / u,  # env samples consumed per second by the PPO epochs
        "update_sample_passes_per_s": batch * args.epochs / u,
        "total_sps": batch / (c + u),
        "buffer_mib": ppo.buffer.nbytes() / 2 ** 20,
    }
    if dev.type == "cuda":
        out["cuda_peak_mib"] = torch.cuda.max_memory_allocated(dev) / 2 ** 20
    env.close()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--devices", nargs="+", default=["cuda", "cpu"])
    p.add_argument("--backend", default="dummy", help="dummy | sim | toy-techtree | toy-sometimes | toy-rate")
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--rollout-len", type=int, default=64)
    p.add_argument("--obs-dim", type=int, default=1013, help="dummy backend only")
    p.add_argument("--n-actions", type=int, default=203, help="dummy backend only")
    p.add_argument("--hidden-size", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--shared-trunk", action="store_true")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=8192)
    p.add_argument("--updates", type=int, default=5, help="measured updates on cuda")
    p.add_argument("--cpu-updates", type=int, default=1, help="measured updates on the cpu (no warm-up there)")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    p.add_argument("--json", default=None, help="write the results to this file")
    args = p.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    results = []
    for device in args.devices:
        if device.startswith("cuda") and not torch.cuda.is_available():
            print("cuda not available, skipping")
            continue
        a = argparse.Namespace(**vars(args))
        if device == "cpu":
            a.updates, a.warmup = args.cpu_updates, 0
        r = bench(device, a)
        results.append(r)
        print(f"[{device}] {r['env']}: {r['num_envs']} envs x {r['rollout_len']} steps = {r['batch']:,} samples/update, "
              f"obs {r['obs_dim']}, {r['n_actions']} actions, {r['params']:,} parameters")
        print(f"  env only: {r['env_only_sps']:14,.0f} steps/s    (random valid actions, no network)")
        print(f"  rollout : {r['collect_s'] * 1e3:8.1f} ms  -> {r['rollout_sps']:12,.0f} samples/s   (acting + env + storage + GAE)")
        print(f"  update  : {r['update_s'] * 1e3:8.1f} ms  -> {r['update_sps']:12,.0f} samples/s   ({r['epochs']} epochs, "
              f"{r['grad_steps_per_update']} gradient steps of {r['minibatch_size']}; {r['update_sample_passes_per_s']:,.0f} sample passes/s)")
        print(f"  total   : {(r['collect_s'] + r['update_s']) * 1e3:8.1f} ms  -> {r['total_sps']:12,.0f} samples/s")
        extra = f", cuda peak {r['cuda_peak_mib']:.0f} MiB" if "cuda_peak_mib" in r else ""
        print(f"  memory  : rollout buffer {r['buffer_mib']:.0f} MiB{extra}", flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
