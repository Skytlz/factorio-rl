"""What does the trainer's advantage push a checkpoint towards?  (docs/PPO.md section 12)

Loads a checkpoint into a PPO trainer built exactly like the run's (env settings, discounting, GAE, reward
scaling), plays a warm-up without learning so that the envs are spread over the phases of a game as in a
running training (by default until every env has finished its staggered first episode), then accumulates the
advantages of further rollouts by action group and game phase.  PPO
normalises advantages per batch; what changes the probability of a group is its mean advantage relative to the
batch mean, printed here in standard deviations of the batch.  Each group's first TD error
delta = r + disc * V(s') - V(s) is split into reward, the time charge of the discount (disc - 1) * V(s') and the
change of the critic's value V(s') - V(s).  Nothing is learned and nothing is written.

    python scripts/advantage_check.py runs/<run> [--checkpoint ...] [--envs 1024] [--warmup N] [--rollouts 30]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from factorio_rl.agent import PPO, PPOConfig  # noqa: E402
from factorio_rl.train_macro import build_env  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run directory with run.json")
    ap.add_argument("--checkpoint", default=None, help="default: <run>/ckpt_latest.pt")
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--warmup", type=int, default=0,
                    help="decisions per env played before measuring (default: until every env has finished its staggered "
                         "first episode, at most the run's decision limit)")
    ap.add_argument("--rollouts", type=int, default=30, help="rollouts (of rollout_len decisions per env) measured")
    ap.add_argument("--seed", type=int, default=4242)
    a = ap.parse_args()

    run = Path(a.run)
    saved = json.loads((run / "run.json").read_text())
    settings = {"backend": "sim", "num_envs": 4096, **saved.get("settings", {})}
    cfg = PPOConfig.from_dict(saved["ppo"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    env = build_env(settings, a.envs, dev, a.seed)
    ppo = PPO(env, cfg, verbose=False)
    ckpt = Path(a.checkpoint) if a.checkpoint else run / "ckpt_latest.pt"
    ppo.load(ckpt)
    spec = env.spec
    names = ["wait", "wait_long", "mine", "craft", "build", "research", "launch"]
    grp = torch.zeros(spec.n_actions, dtype=torch.long, device=dev)
    grp[spec.A_WAIT_LONG] = 1
    grp[spec.mine_slice] = 2
    grp[spec.craft_slice] = 3
    grp[spec.build_slice] = 4
    grp[spec.research_slice] = 5
    grp[spec.A_LAUNCH] = 6
    phases = ((0, 1), (1, 3), (3, 5), (5, 99))
    # the elapsed-time feature of the observation: t / obs_time_scale
    raw0 = env.codec.blank_raw(1)
    st = env.codec.init_state(raw0)
    base = env.codec.encode(raw0, st, env.cfg.obs_time_scale)
    raw0.t[0] = 3600.0
    t_col = int((env.codec.encode(raw0, st, env.cfg.obs_time_scale) - base).abs()[0].argmax())
    hour_per_unit = env.cfg.obs_time_scale / 3600.0

    if a.warmup > 0:
        ppo.warm_up(a.warmup)
    else:  # spread over the phases of a game as in a running training: until the stagger is over
        cap = -(-int(env.cfg.max_steps) // cfg.rollout_len)
        ppo.collect()  # (the stagger starts with the first rollout)
        for _ in range(cap - 1):
            if ppo._stagger is None:
                break
            ppo.collect()
    acc: dict = {}
    stds = []
    for _ in range(a.rollouts):
        ppo.collect()
        buf = ppo.buffer
        adv = buf.advantages
        mean, std = adv.mean(), adv.std()
        stds.append(float(std))
        v_next = torch.cat([buf.values[1:], buf.last_value.unsqueeze(0)])
        v_next = torch.where(buf.truncated, buf.final_values, v_next)
        v_next = torch.where(buf.terminated, torch.zeros_like(v_next), v_next)
        rew = buf.rewards * ppo.reward_scale
        tcharge = (buf.discounts - 1) * v_next
        vchange = v_next - buf.values
        g = grp[buf.actions]
        hrs = buf.obs[..., t_col] * hour_per_unit
        secs = env.action_seconds(buf.actions).float()
        for k in range(len(names)):
            s = g == k
            if not s.any():
                continue
            c = acc.setdefault(k, dict(n=0, rel=0.0, rew=0.0, tc=0.0, vc=0.0, secs=0.0, ph={}))
            c["n"] += int(s.sum())
            for key, val in (("rel", (adv - mean) / std), ("rew", rew / std), ("tc", tcharge / std),
                             ("vc", vchange / std), ("secs", secs)):
                c[key] += float(val[s].sum())
            for p, (lo, hi) in enumerate(phases):
                w = s & (hrs >= lo) & (hrs < hi)
                if w.any():
                    n0, r0 = c["ph"].get(p, (0, 0.0))
                    c["ph"][p] = (n0 + int(w.sum()), r0 + float(((adv - mean) / std)[w].sum()))
    n_all = sum(c["n"] for c in acc.values())
    print(f"{ckpt}  ({spec.summary()})")
    print(f"{n_all} decisions measured after the warm-up; advantage std {sum(stds) / len(stds):.4f} (critic units)")
    print("group      share   seconds | advantage rel. to batch | delta: reward, time charge, value change (all in std)")
    for k, n in enumerate(names):
        c = acc.get(k)
        if c:
            m = c["n"]
            print(f"  {n:9s} {m / n_all:.3f} {c['secs'] / m:6.1f} | {c['rel'] / m:+.4f} | "
                  f"{c['rew'] / m:+.4f} {c['tc'] / m:+.4f} {c['vc'] / m:+.4f}")
    print("advantage rel. to batch by game hours (decisions):")
    for k, n in enumerate(names):
        c = acc.get(k)
        if c:
            cells = [(f"{lo}-{hi}h" if hi < 99 else f"{lo}h+") + f" {r / m:+.3f} ({m})" for p, (lo, hi) in enumerate(phases)
                     for m, r in [c["ph"].get(p, (0, 0.0))] if m]
            print(f"  {n:9s} " + "  ".join(cells))


if __name__ == "__main__":
    main()
