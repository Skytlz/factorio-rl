"""How far a policy moved: the KL between two checkpoints of a run, on the states each of them visits (docs/PPO.md section 14).

    .venv/bin/python scripts/drift_kl.py runs/NAME runs/NAME/ckpt_best.pt runs/NAME/ckpt_latest.pt [--episodes 64] [--stride 16]

Both checkpoints play ``--episodes`` simulated games each under the run's settings (sampled actions, no stall rule, as the
evaluations; one env holds both, each policy in its own slice), and every ``--stride``-th decision of every env is kept until its
first game ends.  On the states of each player the script reports KL(A || B) and KL(B || A), the probability each policy puts on
each action group, and both KLs by game hour.  It sizes the anchor: a drift that ruined a run against the movement of a healthy one.
Results are simulator results under the logistics abstraction.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from factorio_rl.agent import distributions as D  # noqa: E402
from factorio_rl.train_macro import _duration_table, build_env, macro_action_groups  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from select_checkpoint import SlicedPolicy, _load  # noqa: E402

DRIFT_SEED = 40_000  # added to the run's seed
HOURS = ((0, 2), (2, 4), (4, 8), (8, 24))


def collect(env, policy: SlicedPolicy, stride: int, max_steps: int) -> dict[str, torch.Tensor]:
    """Play until every env has ended its first game; keep every ``stride``-th state of a game that is still on (CPU tensors)."""
    B = env.num_envs
    obs, mask = env.reset()
    live = torch.ones(B, dtype=torch.bool, device=obs.device)
    keep: dict[str, list[torch.Tensor]] = {"obs": [], "mask": [], "env": [], "hours": []}
    envs = torch.arange(B, device=obs.device)
    step = 0
    while bool(live.any()) and step < max_steps:
        if step % stride == 0:
            hours = env.raw.t.float() / 3600.0
            keep["obs"].append(obs[live].cpu())
            keep["mask"].append(mask[live].cpu())
            keep["env"].append(envs[live].cpu())
            keep["hours"].append(hours[live].cpu())
        with torch.no_grad():
            obs, mask, _, done, _ = env.step(policy.act(obs, mask).clone())
        live &= ~done.bool()
        step += 1
    return {k: torch.cat(v) for k, v in keep.items()}


@torch.no_grad()
def log_probs(policy, obs: torch.Tensor, mask: torch.Tensor, device: torch.device, chunk: int = 8192) -> torch.Tensor:
    out = []
    for i in range(0, obs.shape[0], chunk):
        o, m = obs[i:i + chunk].to(device), mask[i:i + chunk].to(device)
        out.append(D.masked_log_probs(policy.model(o)[0], m)[0].cpu())
    return torch.cat(out)


def compare(states: dict, la: torch.Tensor, lb: torch.Tensor, groups: dict) -> dict:
    m = D.fix_mask(states["mask"])
    ab, ba = D.kl(la, lb, m), D.kl(lb, la, m)
    pa, pb = la.exp(), lb.exp()
    out = {"states": int(m.shape[0]), "kl_a_b": float(ab.mean()), "kl_b_a": float(ba.mean()),
           "kl_a_b_p90": float(ab.quantile(0.9)) if ab.numel() else float("nan"),
           "groups": {g: {"a": float(pa[:, s:e].sum(-1).mean()), "b": float(pb[:, s:e].sum(-1).mean())} for g, (s, e) in groups.items()},
           "by_hour": {}}
    h = states["hours"]
    for lo, hi in HOURS:
        sel = (h >= lo) & (h < hi)
        if bool(sel.any()):
            out["by_hour"][f"{lo}-{hi}"] = {"states": int(sel.sum()), "kl_a_b": float(ab[sel].mean()), "kl_b_a": float(ba[sel].mean())}
    return out


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("run", help="run directory (with run.json): its settings are played")
    ap.add_argument("a", help="checkpoint A (the earlier one, say)")
    ap.add_argument("b", help="checkpoint B")
    ap.add_argument("--episodes", type=int, default=64, help="games per checkpoint")
    ap.add_argument("--stride", type=int, default=16, help="keep every N-th decision")
    ap.add_argument("--max-steps", type=int, default=25_000, help="bound on the vector steps")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="write the result as JSON")
    a = ap.parse_args(argv)

    run = Path(a.run)
    saved = json.loads((run / "run.json").read_text())
    settings, seed = saved["settings"], int(saved["ppo"]["seed"])
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    table = _duration_table(settings)
    env = build_env(settings, 2 * a.episodes, device, seed + DRIFT_SEED, evaluation=True, duration_table=table)
    pa, pb = _load(Path(a.a), env, device, seed + DRIFT_SEED), _load(Path(a.b), env, device, seed + DRIFT_SEED + 1)
    groups = macro_action_groups(env) or {}
    t0 = time.time()
    states = collect(env, SlicedPolicy([pa, pb], a.episodes), a.stride, a.max_steps)
    env.close()
    result = {"run": str(run), "a": a.a, "b": a.b, "step_a": pa.meta.get("global_step"), "step_b": pb.meta.get("global_step"),
              "episodes": a.episodes, "stride": a.stride, "seconds_play": round(time.time() - t0, 1)}
    la = log_probs(pa, states["obs"], states["mask"], device)
    lb = log_probs(pb, states["obs"], states["mask"], device)
    for who, sel in (("on_a", states["env"] < a.episodes), ("on_b", states["env"] >= a.episodes)):
        part = {k: v[sel] for k, v in states.items()}
        result[who] = compare(part, la[sel], lb[sel], groups)
    print(f"{run.name}: A step {result['step_a']}, B step {result['step_b']} ({result['seconds_play']:.0f} s)")
    for who in ("on_a", "on_b"):
        r = result[who]
        print(f"  states of {who[-1].upper()}: {r['states']:6d}  KL(A||B) {r['kl_a_b']:.3f} (p90 {r['kl_a_b_p90']:.3f})  "
              f"KL(B||A) {r['kl_b_a']:.3f}  by hour " + "  ".join(f"{h}: {v['kl_a_b']:.3f}/{v['kl_b_a']:.3f}" for h, v in r["by_hour"].items()))
        print("    groups A -> B: " + "  ".join(f"{g} {v['a']:.3f}->{v['b']:.3f}" for g, v in r["groups"].items()))
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
