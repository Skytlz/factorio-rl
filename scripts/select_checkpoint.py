"""Choose a run's checkpoint by evaluation, not by its training curve.

    .venv/bin/python scripts/select_checkpoint.py runs/NAME                  # 256 games per checkpoint, 256 fresh games for the winner
    .venv/bin/python scripts/select_checkpoint.py runs/NAME --min-steps 1e8 --no-write

Candidates are the run's snapshots (``train_macro --snapshot-steps N``: ``runs/NAME/snapshots/snap_<steps>.pt``), ``ckpt_best.pt``
and ``ckpt_latest.pt``.  A run can drift after its peak, and ``ckpt_best.pt`` is chosen on the mean return of the training episodes,
which earlier policies played: in three drifted runs it was once worse and twice better than ``ckpt_latest.pt`` (docs/PPO.md
section 5).  Every candidate plays ``--episodes`` simulated games under the run's own settings and limits (as its final evaluation:
sampled actions, no stall rule, evaluation seed ``seed + 10000``), and the best by ``--metric`` (launch rate, ties broken by the
return) is copied to ``runs/NAME/ckpt_selected.pt``, which ``play.py --policy ckpt:...`` and ``train_macro --resume ... --run-name
NEW`` take like any checkpoint.  A snapshot from before a resume that added a mask-only flag (``--force-research``, say) plays
under the run's flags, as ``train_macro --resume`` would train on from it.

Several candidates share one batch of environments (``--batch``): candidate i acts in its own slice of ``--episodes`` envs, and each
env counts its first game only.  The slices draw different maps, so two candidates differ by sampling noise as well (about 3 points
of launch rate at 256 games); ``--batch 1`` plays every candidate on the same maps, which compares them more sharply and takes
longer.  The best of many noisy scores is too high by its selection, so the winner plays ``--fresh-episodes`` more games on another
seed (``seed + 20000``): that is the number to report.  The other candidates' scores are not selected, so they need no such step.

Writes ``ckpt_selected.pt`` (a copy of the chosen file) and ``select.json`` (every score) into the run directory; ``--no-write``
only prints.  A winner of fewer mask-only flags is written with the run's spec fingerprint, under which it was scored (as
``train_macro --resume`` stores it at its next save; its own is kept as ``trained_spec_fingerprint``), so ``play.py`` takes it
with the run's flags.  Results are simulator results under the logistics abstraction.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from factorio_rl.agent import Policy, evaluate, summarize_episodes  # noqa: E402
from factorio_rl.agent.ppo import SNAPSHOT_DIR  # noqa: E402
from factorio_rl.train_macro import _base_of_forced, _duration_table, build_env  # noqa: E402

SELECT_SEED, FRESH_SEED = 10_000, 20_000  # added to the run's seed; SELECT_SEED is that of train_macro's evaluations
METRICS = ("launched_rate", "return_mean")
SELECTED = "ckpt_selected.pt"


class SlicedPolicy:
    """Several policies over one vector env: policy i acts in envs ``[i * n, (i + 1) * n)``."""

    def __init__(self, policies: list[Policy], n: int):
        self.policies, self.n = policies, int(n)

    def act(self, obs: torch.Tensor, mask: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        n = self.n
        return torch.cat([p.act(obs[i * n:(i + 1) * n], mask[i * n:(i + 1) * n], deterministic) for i, p in enumerate(self.policies)])


def candidates(run: Path, min_steps: int = 0) -> list[dict]:
    """``[{"files": [...], "path": Path, "global_step": int}]`` sorted by step; files of the same step hold the same policy."""
    files = sorted((run / SNAPSHOT_DIR).glob("snap_*.pt")) + [run / n for n in ("ckpt_best.pt", "ckpt_latest.pt") if (run / n).exists()]
    by_step: dict[int, dict] = {}
    for f in files:
        step = int(torch.load(f, map_location="cpu", weights_only=True)["global_step"])
        if step < min_steps:
            continue
        c = by_step.setdefault(step, {"files": [], "path": f, "global_step": step})
        c["files"].append(str(f.relative_to(run)))
    return [by_step[s] for s in sorted(by_step)]


def _summary(episodes: list[dict]) -> dict:
    return {**summarize_episodes(episodes), "episodes": len(episodes)}


def _score(summary: dict, metric: str) -> tuple[float, float]:
    finite = lambda x: x if isinstance(x, (int, float)) and math.isfinite(x) else -math.inf
    return finite(summary.get(metric)), finite(summary.get("return_mean"))


def _load(path: Path, env, device: torch.device, seed: int) -> Policy:
    """As train_macro --resume: a checkpoint of the run's MDP with fewer of the mask-only flags (a snapshot from before a resume that
    added ``--force-research``, say) is taken, and plays under the run's flags."""
    return Policy.load(path, device, spec=getattr(env, "spec", None), strict_spec=not _base_of_forced(env, path, "playing it"), seed=seed)


def evaluate_batch(settings: dict, paths: list[Path], episodes: int, device: torch.device, seed: int,
                   table) -> tuple[list[dict | str], str | None]:
    """Each checkpoint plays ``episodes`` games (one per env) in its slice of one env; -> (summary dicts, or the reason a file was
    skipped; the spec fingerprint of the run's MDP, None for an env without a spec)."""
    env = build_env(settings, episodes * len(paths), device, seed + SELECT_SEED, evaluation=True, duration_table=table)
    fingerprint = getattr(getattr(env, "spec", None), "fingerprint", None)
    out: list[dict | str] = [""] * len(paths)
    policies, slots = [], []
    for i, p in enumerate(paths):
        try:
            policies.append(_load(p, env, device, seed + i))
            slots.append(i)
        except ValueError as e:  # trained for another MDP
            out[i] = f"skipped: {e}"
    if policies:
        if len(policies) < len(paths):  # rebuild so that every env in the batch belongs to a policy
            env.close()
            env = build_env(settings, episodes * len(policies), device, seed + SELECT_SEED, evaluation=True, duration_table=table)
        eps = evaluate(env, SlicedPolicy(policies, episodes), episodes * len(policies))
        for k, i in enumerate(slots):
            out[i] = _summary([e for e in eps if e["env"] // episodes == k])
    env.close()
    return out, fingerprint


def fmt_row(step: int, files: list[str], s: dict | str) -> str:
    name = " = ".join(Path(f).name for f in files)
    if isinstance(s, str):
        return f"{step / 1e6:9.2f} M  {s:<60s}  {name}"
    return (f"{step / 1e6:9.2f} M  {100 * s['launched_rate']:6.1f} %  return {s['return_mean']:8.2f}  decisions {s['length_mean']:7.0f}  "
            f"hours {s['game_hours_mean']:5.2f}  techs {s['techs_mean']:5.1f}  {name}")


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("run", help="run directory (with run.json)")
    ap.add_argument("--episodes", type=lambda s: int(float(s)), default=256, help="games per candidate")
    ap.add_argument("--fresh-episodes", type=lambda s: int(float(s)), default=256, help="games of the winner on another seed (0 = none)")
    ap.add_argument("--batch", type=int, default=8, help="candidates evaluated together in one env (1: all on the same maps)")
    ap.add_argument("--min-steps", type=lambda s: int(float(s)), default=0, help="ignore checkpoints from before this step")
    ap.add_argument("--metric", choices=METRICS, default="launched_rate", help="what to maximise (ties: the higher return)")
    ap.add_argument("--device", default=None, help="default: cuda if available")
    ap.add_argument("--no-write", action="store_true", help=f"print only; write neither {SELECTED} nor select.json")
    a = ap.parse_args(argv)

    run = Path(a.run)
    saved = json.loads((run / "run.json").read_text())
    settings, seed = saved["settings"], int(saved["ppo"]["seed"])
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")  # as train_macro: TF32 matmuls, the precision of the run's own evaluations
    table = _duration_table(settings)
    cands = candidates(run, a.min_steps)
    if not cands:
        raise SystemExit(f"{run}: no checkpoint from step {a.min_steps} on (snapshots come from train_macro --snapshot-steps N)")
    print(f"{run}: {len(cands)} candidates, {a.episodes} games each, {a.batch} per batch, metric {a.metric}, device {device}", flush=True)

    t0, run_fp = time.time(), None
    for b in range(0, len(cands), max(1, a.batch)):
        group = cands[b:b + max(1, a.batch)]
        tb = time.time()
        summaries, run_fp = evaluate_batch(settings, [c["path"] for c in group], a.episodes, device, seed, table)
        for c, s in zip(group, summaries):
            c["summary"] = s
            print(fmt_row(c["global_step"], c["files"], s), flush=True)
        print(f"  ({len(group)} candidates in {time.time() - tb:.0f} s)", flush=True)

    scored = [c for c in cands if isinstance(c["summary"], dict)]
    if not scored:
        raise SystemExit(f"{run}: every candidate was skipped")
    best = max(scored, key=lambda c: (_score(c["summary"], a.metric), c["global_step"]))  # equal scores: the later policy
    print(f"selected: {' = '.join(best['files'])} (step {best['global_step']})", flush=True)
    chosen = torch.load(best["path"], map_location="cpu", weights_only=True)
    trained_fp = chosen.get("spec_fingerprint")
    restamp = None not in (run_fp, trained_fp) and trained_fp != run_fp  # a policy of fewer mask-only flags (_load), scored under the run's
    if restamp:
        print(f"note: it was trained for spec {trained_fp}, without some of the run's mask-only flags; {SELECTED} carries the run's "
              f"spec {run_fp}, under which it was scored, as train_macro --resume would store it", flush=True)

    fresh = None
    if a.fresh_episodes > 0:
        env = build_env(settings, a.fresh_episodes, device, seed + FRESH_SEED, evaluation=True, duration_table=table)
        pol = _load(best["path"], env, device, seed + FRESH_SEED)
        fresh = _summary(evaluate(env, pol, a.fresh_episodes))
        env.close()
        print("fresh:   " + fmt_row(best["global_step"], best["files"], fresh).strip(), flush=True)

    result = {
        "run": str(run), "metric": a.metric, "episodes": a.episodes, "batch": a.batch, "min_steps": a.min_steps, "device": str(device),
        "selection_seed": seed + SELECT_SEED, "fresh_seed": seed + FRESH_SEED, "seconds": round(time.time() - t0, 1),
        "candidates": [{"files": c["files"], "global_step": c["global_step"],
                        **(c["summary"] if isinstance(c["summary"], dict) else {"skipped": c["summary"]})} for c in cands],
        "selected": {"files": best["files"], "global_step": best["global_step"], "selection": best["summary"],
                     "spec_fingerprint": run_fp if restamp else trained_fp, "trained_spec_fingerprint": trained_fp,
                     "fresh": fresh, "fresh_episodes": a.fresh_episodes},
    }
    if not a.no_write:
        tmp = run / f"{SELECTED}.tmp{os.getpid()}"
        if restamp:
            torch.save({**chosen, "spec_fingerprint": run_fp, "trained_spec_fingerprint": trained_fp}, tmp)
        else:
            shutil.copyfile(best["path"], tmp)
        os.replace(tmp, run / SELECTED)
        (run / "select.json").write_text(json.dumps(result, indent=1))
        print(f"wrote {run / SELECTED} and {run / 'select.json'}", flush=True)
    return result


if __name__ == "__main__":
    main()
