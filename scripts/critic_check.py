"""How wrong is a checkpoint's critic, and where?  (docs/PPO.md section 12)

Plays sampled simulator games with the run's MDP and reward, but without the stall rule and with a decision
limit no policy reaches (30 000 decisions, 12 game hours), so that the real discounted return G of every state
under the policy is observed (a game cut at 12 game hours is bootstrapped from the critic, as in training).
Compares the critic's value V(s) with G, both in raw reward units and with the run's discount per game time:

* by game hour: mean V, G and V - G;
* by action group: V - G of the state after the action, and the error that the discounting puts on the action,
  (1 - gamma ** (dt / tau)) * (V - G): an optimistic critic charges long actions too much for their time;
* at RESEARCH decisions: how the critic's value and the real return change when a research is started (they
  should not: starting a research costs nothing).  A critic that falls there teaches the policy not to start
  research (docs/PPO.md section 12).

Writes nothing.  Usage:
    python scripts/critic_check.py runs/<run> [--checkpoint runs/<run>/ckpt_best.pt] [--envs 256] [--seed 55555]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from factorio_rl.agent import Policy  # noqa: E402
from factorio_rl.train_macro import build_env  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run directory with run.json")
    ap.add_argument("--checkpoint", default=None, help="default: <run>/ckpt_latest.pt")
    ap.add_argument("--envs", type=int, default=256, help="games (one per env)")
    ap.add_argument("--seed", type=int, default=55555, help="seed of the maps")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="decision limit of the games (default: 30000, out of reach; the run's own limit if that is a "
                         "real end, env_cfg step_limit_terminal)")
    a = ap.parse_args()

    run = Path(a.run)
    saved = json.loads((run / "run.json").read_text())
    # the run's MDP and reward (including a cost per decision: the critic was trained with it), no stall rule
    base = saved.get("settings", {})
    if a.max_steps is None:  # a limit that is a real end belongs to the MDP: the policy sees its budget and V ends there
        a.max_steps = int(base.get("max_steps", 30000)) if (base.get("env_cfg") or {}).get("step_limit_terminal") else 30000
    settings = {"backend": "sim", "num_envs": 4096, **base, "max_steps": a.max_steps, "stall_minutes": 0}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    B = a.envs
    env = build_env(settings, B, dev, a.seed)
    ckpt = Path(a.checkpoint) if a.checkpoint else run / "ckpt_latest.pt"
    pol = Policy.load(ckpt, dev, spec=env.spec, seed=a.seed + 1)
    gamma, tau = float(saved["ppo"]["gamma"]), float(saved["ppo"]["tau"])
    if not saved["ppo"].get("duration_discount", True):
        raise SystemExit("this run discounts per decision; critic_check assumes discounting by game time")
    spec = env.spec
    names = ["wait", "wait_long", "mine", "craft", "build", "research", "launch"]
    grp = torch.zeros(spec.n_actions, dtype=torch.long, device=dev)
    grp[spec.A_WAIT_LONG] = 1
    grp[spec.mine_slice] = 2
    grp[spec.craft_slice] = 3
    grp[spec.build_slice] = 4
    grp[spec.research_slice] = 5
    grp[spec.A_LAUNCH] = 6

    obs, mask = env.reset()
    V, R, S, T, G_, DONE, FV, ACT = [], [], [], [], [], [], [], []
    first = torch.ones(B, dtype=torch.bool, device=dev)  # only the first game of each env is used
    t_game = torch.zeros(B, device=dev)
    for _ in range(a.max_steps):
        if not first.any():
            break
        out = pol.act_info(obs, mask)
        act = out["action"]
        secs = env.action_seconds(act).float()
        V.append(out["value"].float()); ACT.append(act.clone()); S.append(secs); T.append(t_game.clone())
        obs, mask, r, done, info = env.step(act)
        fv = torch.zeros(B, device=dev)
        if "final_obs" in info and info["truncated"].any():
            idx = torch.nonzero(info["truncated"]).flatten()
            fv[idx] = pol.value(info["final_obs"][idx]).float()
        R.append(r.float()); DONE.append(done.clone()); G_.append(first.clone()); FV.append(fv)
        t_game = torch.where(done, torch.zeros_like(t_game), t_game + secs)
        first = first & ~done
    V, R, S, T, DONE, FIRST, FV, ACT = (torch.stack(x) for x in (V, R, S, T, DONE, G_, FV, ACT))
    disc = gamma ** (S / tau)
    G = torch.zeros_like(R)
    nxt = torch.zeros(B, device=dev)
    for t in range(R.shape[0] - 1, -1, -1):  # real discounted return (launch: 0 after; time limit: bootstrapped)
        nxt = torch.where(DONE[t], FV[t], nxt)
        nxt = R[t] + disc[t] * nxt
        G[t] = nxt
    m = FIRST
    print(f"{ckpt}  ({spec.summary()})")
    print(f"{int(m.sum())} decisions in {B} games ({m.sum().item() / B:.0f} per game); V {V[m].mean():.2f}  G {G[m].mean():.2f}  "
          f"V - G {(V - G)[m].mean():+.2f}  |V - G| {(V - G)[m].abs().mean():.2f}")
    hours = (T / 3600).floor().clamp(max=11)
    print("by game hour:  hour  share of decisions  V  G  V - G")
    for h in range(12):
        s = m & (hours == h)
        if s.any():
            print(f"   {h:2d}  {s.sum().item() / m.sum().item():.3f}  {V[s].mean():7.2f}  {G[s].mean():7.2f}  {(V - G)[s].mean():+7.2f}")
    # successor state of each decision (same game), for the per-action view
    nxt_ok = m[:-1] & ~DONE[:-1]
    dV = (V - G)[1:]
    print("by action group: share, mean seconds, V - G after the action, time-charge error (1 - gamma^(dt/tau)) * (V - G)")
    g = grp[ACT[:-1]]
    for k, n in enumerate(names):
        s = nxt_ok & (g == k)
        if s.any():
            err = ((1 - disc[:-1][s]) * dV[s]).mean()
            print(f"   {n:9s} {s.sum().item() / nxt_ok.sum().item():.3f}  {S[:-1][s].mean():5.1f} s  {dV[s].mean():+7.2f}  {err:+.4f}")
    print("change across the decision by action group (critic V(s') - V(s) against real G(s') - G(s); an action whose "
          "critic change is below its real change is penalised by the critic alone):")
    for k, n in enumerate(names):
        s = nxt_ok & (g == k)
        if s.any():
            dv, dg = (V[1:] - V[:-1])[s], (G[1:] - G[:-1])[s]
            print(f"   {n:9s} critic {dv.mean():+.3f}  real {dg.mean():+.3f}  critic - real {(dv - dg).mean():+.3f}")
    s = nxt_ok & (g == 5)
    if s.any():
        Vb, Va, Gb, Ga = V[:-1][s], V[1:][s], G[:-1][s], G[1:][s]
        tt = T[:-1][s] / 3600
        print(f"RESEARCH decisions ({int(s.sum())}): critic {Vb.mean():.2f} -> {Va.mean():.2f} (change {(Va - Vb).mean():+.3f}), "
              f"real return {Gb.mean():.2f} -> {Ga.mean():.2f} (change {(Ga - Gb).mean():+.3f})")
        for lo, hi in ((0, 2), (2, 4), (4, 12)):
            w = (tt >= lo) & (tt < hi)
            if w.any():
                print(f"   started in game hours {lo}-{hi}: {int(w.sum())} decisions, critic change {(Va - Vb)[w].mean():+.3f}, "
                      f"real change {(Ga - Gb)[w].mean():+.3f}")


if __name__ == "__main__":
    main()
