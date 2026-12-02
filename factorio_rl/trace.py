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
from .spec import IDLE_CAUSES, LOGISTICS_SELECTABLE, RESOURCES, SKILL_RECORD, MacroSpec, RawObs

PolicyFn = Callable[[RawObs, torch.Tensor, torch.Tensor], torch.Tensor]  # (raw, mask, obs) -> actions [B]


# ---------------------------------------------------------------------------------------------- spec of a trace
class UnknownFingerprint(ValueError):
    """A trace names a spec fingerprint that none of the known variants has."""


_VARIANTS: dict[str, MacroSpec] = {}


def spec_variants(gd=None) -> dict[str, MacroSpec]:
    """Every MacroSpec a trace can have been recorded with, by fingerprint: the default MDP and each selectable
    ``logistics`` stage (``LOGISTICS_SELECTABLE``), each with and without ``defence`` and ``research_switch``.  Built once
    per process (the game data is read once)."""
    if not _VARIANTS:
        for logistics in (None, *LOGISTICS_SELECTABLE):
            for defence in (False, True):
                for research_switch in (False, True):
                    sp = MacroSpec(gd, defence=defence, research_switch=research_switch, logistics=logistics)
                    _VARIANTS[sp.fingerprint], gd = sp, sp.gd
    return _VARIANTS


def spec_for_fingerprint(fingerprint: str, gd=None) -> MacroSpec:
    """The spec a trace was recorded with.  Raises :class:`UnknownFingerprint` for a fingerprint no variant has (another
    game version, a variant of a later wave): decoding a trace under the wrong vocabulary reads the wrong item names."""
    variants = spec_variants(gd)
    if fingerprint not in variants:
        known = ", ".join(f"{fp} ({sp.summary().split(']')[0].split('[')[1]})" for fp, sp in variants.items())
        raise UnknownFingerprint(f"trace fingerprint {fingerprint!r} matches no known MacroSpec variant; known: {known}")
    return variants[fingerprint]


def describe_variant(spec: MacroSpec) -> str:
    """"default", "defence", "logistics-inserters+defence", ... (the abstraction header names it)."""
    parts = [f"logistics-{spec.logistics}"] if spec.logistics else []
    parts += ["defence"] * spec.defence + ["research-switch"] * spec.research_switch
    return "+".join(parts) or "default"


def _logistics_block(spec: MacroSpec, raw: RawObs, i: int) -> dict:
    """The ten measured RawObs fields of ``MacroSpec(logistics=...)`` (docs/MACRO_SPEC.md section 10), nonzero entries only.
    **An empty block is "not measured"** (every field reads zero until the executor reports it), never a measurement of zero."""
    kinds = [k.name for k in spec.kinds]
    nzv = lambda names, row, d=4: {names[j]: round(float(row[j]), d) for j in torch.nonzero(row).flatten().tolist()}
    out: dict = {}
    idle = {kinds[k]: nzv(IDLE_CAUSES, raw.idle_cause[i, k]) for k in range(len(kinds)) if bool(raw.idle_cause[i, k].any())}
    skill = {kinds[k]: nzv(SKILL_RECORD, raw.skill_record[i, k]) for k in range(len(kinds)) if bool(raw.skill_record[i, k].any())}
    for key, val in (
        ("idle_cause", idle), ("flow_eta", nzv(spec.items, raw.flow_eta[i])), ("site_dist", nzv(kinds, raw.site_dist[i], 2)),
        ("ore_dist", nzv(RESOURCES, raw.ore_dist[i], 2)), ("skill_record", skill),
    ):
        if val:
            out[key] = val
    if float(raw.water_dist[i]) != 0.0:
        out["water_dist"] = round(float(raw.water_dist[i]), 2)
    if bool(raw.base_extent[i].any()):
        out["base_extent"] = [round(float(x), 2) for x in raw.base_extent[i]]
    for key in ("builder_busy", "link_tiles", "entities_per_pack"):
        v = float(getattr(raw, key)[i])
        if v != 0.0:
            out[key] = round(v, 4)
    return out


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
    if spec.logistics:  # the measured features of the variant; the key is absent from the default MDP's traces
        out["logistics"] = _logistics_block(spec, raw, i)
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


# ------------------------------------------------------------------------------ records the executor reports (slice E)
# docs/LOGI_EVAL.md section 5 is the specification.  Two sidecar files lie next to the trace ``X.jsonl``:
#   ``X.counters.jsonl``  cumulative counters of what the daemon moved, one JSON line per report, ``t`` increasing
#   ``X.jobs.jsonl``      one JSON line per finished job
COUNTERS_FORMAT = "logi-counters/1"
JOBS_FORMAT = "logi-job/1"
# What the daemon (macro_logistics.lua) moves, by class: a count of items it inserted into / removed from entities.  A class
# in a game's ``virtual_scope`` may be nonzero; a class outside it must read zero, or the audit fails.
FLOW_SCOPES = (
    "ingredients",        # machine ingredients topped up
    "products",           # finished products taken out of machines (and output chests) to the stockpile
    "drill_output",       # drill chests and pumpjack fluid emptied
    "fuel",               # burner drills, furnaces, boilers
    "boiler_water",       # water to boilers, including the offshore pump's credit to the stockpile
    "steam",              # steam passed to engines
    "lab_packs",          # science packs put into labs
    "silo_parts",         # rocket-part ingredients put into the silo
    "ammunition",         # magazines and turret fluid
    "repairs",            # repair packs used on damaged entities
    "depot_hauling",      # items carried between depot chests and the stockpile
)
# Abstractions that are not item flows and so have no counter; they can only be named in ``virtual_scope``.
ABSTRACTIONS = (
    "flat_build_time",           # a BUILD takes a flat 120 ticks wherever the site is
    "free_clearing",             # trees and rocks cleared for free
    "free_drill_moves",          # exhausted drills move to fresh slots at no cost
    "character_indestructible",  # the character cannot die
    "inventory_bonus",           # the stockpile is the character's enlarged inventory, no walking
    "hand_mining_bookkeeping",   # MINE as bookkeeping on real entities
    "hand_craft_from_stockpile", # hand crafting draws on the stockpile at once
    "stock_caps",                # stock caps stand in for blocked outputs
    "battery_planner",           # the scripted planner places the turrets
    "pole_healing",              # destroyed poles are replaced from the stockpile
    "pole_lattice_wiring",       # the planner's lattice is the only wiring
)
VIRTUAL_SCOPE_ALL = FLOW_SCOPES + ABSTRACTIONS  # stage 0 (the default MDP), and every game of wave 1 (docs/MACRO_SPEC.md section 10)
JOB_STATUSES = ("connected", "partial", "failed", "entity_destroyed", "character_died", "timeout")
JOB_REQUIRED = ("job", "kind", "t_start", "t_end", "ticks", "placements", "removed", "invalid", "items_spent", "status", "eta")


def sidecar_path(trace_path: str | Path, suffix: str) -> Path:
    p = Path(trace_path)
    return p.with_name(p.stem + suffix)


def _jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path.name} line {n}: not JSON ({e})") from None
    return out


def _check_counters(rec: dict, where: str) -> None:
    if rec.get("format") != COUNTERS_FORMAT:
        raise ValueError(f"{where}: format {rec.get('format')!r}, expected {COUNTERS_FORMAT!r}")
    for key in ("t", "virtual_scope", "moved", "path"):
        if key not in rec:
            raise ValueError(f"{where}: missing {key!r}")
    bad = [x for x in rec["virtual_scope"] if x not in VIRTUAL_SCOPE_ALL]
    if bad:
        raise ValueError(f"{where}: virtual_scope names unknown classes {bad}; known: {list(VIRTUAL_SCOPE_ALL)}")
    for scope, d in rec["moved"].items():
        if scope not in FLOW_SCOPES:
            raise ValueError(f"{where}: moved[{scope!r}] is not a flow scope; known: {list(FLOW_SCOPES)}")
        if set(d) - {"inserted", "removed"}:
            raise ValueError(f"{where}: moved[{scope!r}] has keys {sorted(d)}, expected inserted / removed")
    for item, d in rec["path"].items():
        if set(d) != {"consumed", "daemon_inserted", "produced", "daemon_removed"}:
            raise ValueError(f"{where}: path[{item!r}] has keys {sorted(d)}, expected consumed, daemon_inserted, produced, daemon_removed")
        if any(float(v) < 0 for v in d.values()):
            raise ValueError(f"{where}: path[{item!r}] has a negative counter")


def load_counters(path: str | Path) -> list[dict]:
    """Parse and validate ``X.counters.jsonl`` (format in docs/LOGI_EVAL.md section 5.1).  Raises ValueError on anything
    that does not match, including counters that fall from one line to the next (they are cumulative)."""
    path = Path(path)
    recs = _jsonl(path)
    prev = None
    for n, rec in enumerate(recs, 1):
        _check_counters(rec, f"{path.name} line {n}")
        if prev is not None:
            if rec["t"] < prev["t"]:
                raise ValueError(f"{path.name} line {n}: t falls from {prev['t']} to {rec['t']}")
            for item, d in rec["path"].items():
                for k, v in d.items():
                    if v + 1e-6 < prev["path"].get(item, {}).get(k, 0.0):
                        raise ValueError(f"{path.name} line {n}: path[{item!r}][{k!r}] falls (counters are cumulative)")
        prev = rec
    return recs


def load_jobs(path: str | Path) -> list[dict]:
    """Parse and validate ``X.jobs.jsonl`` (format in docs/LOGI_EVAL.md section 5.2)."""
    path = Path(path)
    recs = _jsonl(path)
    for n, rec in enumerate(recs, 1):
        where = f"{path.name} line {n}"
        if rec.get("format") != JOBS_FORMAT:
            raise ValueError(f"{where}: format {rec.get('format')!r}, expected {JOBS_FORMAT!r}")
        missing = [k for k in JOB_REQUIRED if k not in rec]
        if missing:
            raise ValueError(f"{where}: missing {missing}")
        if rec["status"] not in JOB_STATUSES:
            raise ValueError(f"{where}: status {rec['status']!r}, expected one of {JOB_STATUSES}")
        if rec["eta"] is not None and not 0.0 <= float(rec["eta"]) <= 2.0:
            raise ValueError(f"{where}: eta {rec['eta']} outside 0..2 (null when no full window was measured)")
    return recs


def audit_scopes(counters: list[dict]) -> list[str]:
    """Problems found in the daemon's counters: the daemon moved items in a scope this game declares real (not in
    ``virtual_scope``).  Empty list: clean.  Checks every report, so a scope that was real at the end but not before fails too."""
    problems = []
    for rec in counters:
        for scope, d in rec["moved"].items():
            total = sum(float(v) for side in d.values() for v in side.values())
            if total > 0 and scope not in rec["virtual_scope"]:
                problems.append(f"t={rec['t']:.0f}s: the daemon moved {total:g} items in scope {scope!r}, which is declared real")
                break
    return problems
