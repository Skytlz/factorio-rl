"""Record, summarise and compare macro-level episodes (simulator or real game).

A *trace* is the list of decisions of one environment: the action taken, the game time,
the reward decomposition and a compact snapshot of the ``RawObs`` after the step.  Traces
are what calibration compares (same actions replayed in the simulator vs the real game)
and what the reports print (milestone timelines).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch

from .envs.macro_vec import MacroVecEnv
from .spec import RESOURCES, MacroSpec, RawObs

PolicyFn = Callable[[RawObs, torch.Tensor, torch.Tensor], torch.Tensor]  # (raw, mask, obs) -> actions [B]


def snapshot(spec: MacroSpec, raw: RawObs, i: int = 0) -> dict:
    """Compact, JSON-serialisable view of env ``i``."""
    nz = lambda names, row, digits=2: {names[j]: round(float(row[j]), digits) for j in torch.nonzero(row).flatten().tolist()}
    kinds = [k.name for k in spec.kinds]
    cur = int(raw.research_cur[i])
    out = {
        "t": round(float(raw.t[i]), 2),
        "stock": nz(spec.items, raw.stock[i]),
        "produced": nz(spec.items, raw.produced[i], 1),
        "machines": nz(kinds, raw.machines[i], 0),
        "working": nz(kinds, raw.working[i]),
        "techs": [spec.techs[j] for j in torch.nonzero(raw.tech_done[i]).flatten().tolist()],
        "research": spec.techs[cur] if cur >= 0 else None,
        "research_frac": round(float(raw.research_frac[i]), 4),
        "queue_len": int(raw.queue_len[i]),
        "power_cap_mw": round(float(raw.power_cap[i]) / 1e6, 3),
        "power_demand_mw": round(float(raw.power_demand[i]) / 1e6, 3),
        "power_sat": round(float(raw.power_sat[i]), 3),
        "ore": {r: round(float(raw.ore[i, j]), 2) for j, r in enumerate(RESOURCES)},
        "spots_free": {r: int(raw.spots_free[i, j]) for j, r in enumerate(RESOURCES)},
        "evolution": round(float(raw.evolution[i]), 4),
        "kills": float(raw.kills[i]),
        "losses": float(raw.losses[i]),
        "rocket_parts": round(float(raw.rocket_parts[i]), 2),
        "rocket_ready": bool(raw.rocket_ready[i]),
        "launched": bool(raw.launched[i]),
    }
    if spec.research_switch:  # where every technology was left (without switching: "research" and "research_frac" say it all)
        out["tech_progress"] = nz(spec.techs, raw.tech_progress[i], 4)
    return out


@dataclass
class Trace:
    spec_fingerprint: str
    backend: str
    meta: dict = field(default_factory=dict)
    start: dict = field(default_factory=dict)  # snapshot before the first action
    steps: list[dict] = field(default_factory=list)  # {"i", "action", "reward", "terms", "after"}
    episode: dict | None = None  # MacroVecEnv episode summary when the episode ended

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write(json.dumps({"spec_fingerprint": self.spec_fingerprint, "backend": self.backend, "meta": self.meta,
                                "start": self.start, "episode": self.episode}) + "\n")
            for s in self.steps:
                f.write(json.dumps(s) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "Trace":
        with open(path) as f:
            head = json.loads(f.readline())
            steps = [json.loads(line) for line in f if line.strip()]
        return cls(head["spec_fingerprint"], head["backend"], head.get("meta", {}), head.get("start", {}), steps, head.get("episode"))

    # ------------------------------------------------------------------ summaries
    @property
    def actions(self) -> list[str]:
        return [s["action"] for s in self.steps]

    def tech_times(self) -> dict[str, float]:
        """Game time (s) at which each technology was first seen researched."""
        out: dict[str, float] = {}
        for s in self.steps:
            for t in s["after"]["techs"]:
                out.setdefault(t, s["after"]["t"])
        return out

    def first_production(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for s in self.steps:
            for item in s["after"]["produced"]:
                out.setdefault(item, s["after"]["t"])
        return out

    def series(self, section: str, key: str) -> tuple[list[float], list[float]]:
        """Time series of ``after[section][key]`` (0 when absent), e.g. ("stock", "iron-plate")."""
        ts = [s["after"]["t"] for s in self.steps]
        vs = [float(s["after"][section].get(key, 0.0)) if isinstance(s["after"][section], dict) else float(s["after"][section])
              for s in self.steps]
        return ts, vs

    def scalar(self, key: str) -> tuple[list[float], list[float]]:
        return [s["after"]["t"] for s in self.steps], [float(s["after"][key]) for s in self.steps]

    def total_reward(self) -> float:
        return sum(s["reward"] for s in self.steps)

    def reward_terms(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for s in self.steps:
            for k, v in s["terms"].items():
                out[k] = out.get(k, 0.0) + v
        return out

    def timeline(self, max_lines: int = 200) -> str:
        """Human-readable milestone list: technologies, first builds of each kind, launch."""
        lines, seen_kinds = [], set()
        tech_seen: set[str] = set()
        for s in self.steps:
            a, t = s["after"], s["after"]["t"]
            stamp = f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{int(t % 60):02d}"
            for tech in a["techs"]:
                if tech not in tech_seen:
                    tech_seen.add(tech)
                    lines.append(f"{stamp}  tech   {tech}")
            for k in a["machines"]:
                if k not in seen_kinds:
                    seen_kinds.add(k)
                    lines.append(f"{stamp}  build  {k}")
            if a["launched"]:
                lines.append(f"{stamp}  ROCKET LAUNCHED after {len(self.steps)} decisions")
                break
        if len(lines) > max_lines:
            lines = lines[: max_lines // 2] + [f"... ({len(lines) - max_lines} more) ..."] + lines[-max_lines // 2:]
        return "\n".join(lines)


def record_episode(
    env: MacroVecEnv,
    policy: PolicyFn,
    *,
    backend_name: str,
    max_steps: int = 100_000,
    env_index: int = 0,
    meta: dict | None = None,
    on_step: Callable[[int, dict], None] | None = None,
) -> Trace:
    """Run ONE episode of env ``env_index`` (the env is reset first) and return its trace.

    Other envs of a vectorised backend keep stepping with the same policy but are not
    recorded; use ``num_envs == 1`` for the real game.
    """
    spec = env.spec
    obs, mask = env.reset()
    tr = Trace(spec.fingerprint, backend_name, dict(meta or {}), snapshot(spec, env.raw, env_index))
    for i in range(max_steps):
        actions = policy(env.raw, mask, obs).to(env.device).long()
        a = int(actions[env_index])
        valid = bool(mask[env_index, a])
        prev_raw = env.raw
        obs, mask, reward, done, info = env.step(actions)
        # after a terminal step env.raw already belongs to the next episode: rebuild the final
        # snapshot from the episode summary instead
        ended = bool(done[env_index])
        after = snapshot(spec, env.raw, env_index) if not ended else None
        step = {
            "i": i, "action": spec.describe_action(a), "valid": valid, "reward": float(reward[env_index]),
            "terms": {k: round(float(v[env_index]), 5) for k, v in info["terms"].items() if float(v[env_index]) != 0.0},
        }
        if ended:
            ep = next(e for e in info["episodes"] if e["env"] == env_index)
            tr.episode = ep
            last = dict(tr.steps[-1]["after"]) if tr.steps else snapshot(spec, prev_raw, env_index)
            last = {**last, "t": round(ep["game_hours"] * 3600.0, 2), "launched": ep["launched"], "rocket_parts": ep["rocket_parts"]}
            step["after"] = last
            tr.steps.append(step)
            if on_step:
                on_step(i, step)
            break
        step["after"] = after
        tr.steps.append(step)
        if on_step:
            on_step(i, step)
    return tr


def compare(a: Trace, b: Trace, items: list[str] | None = None) -> dict:
    """Milestone-level comparison of two traces (e.g. real game vs simulator).

    Returns per-technology completion times in both, the relative timing error, and the
    final cumulative production of selected items.
    """
    ta, tb = a.tech_times(), b.tech_times()
    techs = [t for t in ta if t in tb]
    rows = [{"tech": t, "a": ta[t], "b": tb[t], "rel_err": (tb[t] - ta[t]) / max(ta[t], 1.0)} for t in techs]
    only_a = [t for t in ta if t not in tb]
    only_b = [t for t in tb if t not in ta]
    end_a, end_b = a.steps[-1]["after"], b.steps[-1]["after"]
    items = items or sorted(set(end_a["produced"]) | set(end_b["produced"]))
    prod = {i: (end_a["produced"].get(i, 0.0), end_b["produced"].get(i, 0.0)) for i in items}
    errs = [abs(r["rel_err"]) for r in rows]
    return {
        "techs": rows, "only_in_a": only_a, "only_in_b": only_b,
        "tech_time_mean_abs_rel_err": sum(errs) / len(errs) if errs else None,
        "end_t": (end_a["t"], end_b["t"]), "produced": prod,
        "launched": (end_a["launched"], end_b["launched"]),
    }
