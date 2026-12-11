"""Raw job records of the mod -> ``logi-job/3`` lines, and the strategist's per-kind skill record."""
from __future__ import annotations

import numpy as np

from .. import flow
from ..spec import SKILL_RECORD, MacroSpec

ORACLE_SKILL_HASH = "oracle"  # the stub oracle of macro_skill.lua: plumbing, never a learned result (virtual_scope: oracle_skill_stub)
SKILL_WINDOW = 12  # side of the window of the smelting-cell level (docs/LEARNED_LOGISTICS.md section 4.1, level 4)
SKILL_LEVEL = 4
FREE = 1e6  # items per second of any ingredient: a cell's depot chest is not the limit of its ideal flow


def _dict(v) -> dict:
    """An empty Lua table reaches Python as ``[]``."""
    return dict(v) if isinstance(v, dict) else {}


def ideal_flow(spec: MacroSpec, kind: str, product: str | None) -> float:
    """What ONE machine of ``kind`` could make of ``product`` per game second with its ingredients at hand: the reference of
    ``factorio_rl.flow`` (the same linear program as ``factory_eta`` and the per-item ``flow_eta``)."""
    if not product or product not in spec.item_index:
        return 0.0
    k = spec.kind_index[kind]
    free = {spec.items[i]: FREE for i in np.nonzero(spec.kind_in[k])[0]}
    return float(flow.ideal_rates(spec, flow.counts_vector(spec, {kind: 1}), [product], free)[product])


def job_record(spec: MacroSpec, raw: dict, skill_hash: str = ORACLE_SKILL_HASH, window: int = SKILL_WINDOW, level: int = SKILL_LEVEL) -> dict:
    """The ``logi-job/3`` line of one finished job from the mod's raw record (docs/LOGI_EVAL.md section 5.2).  ``flow`` is the measured
    items per game second of the cell's product over the last window; ``ideal`` the reference's; ``job_eta`` their ratio (null when no
    full window was measured)."""
    from ..trace import JOBS_FORMAT_3

    measured = raw.get("flow")
    ideal = ideal_flow(spec, raw["kind"], raw.get("product")) if measured is not None else None
    eta = None
    if measured is not None and ideal and ideal > 0:
        eta = float(np.clip(float(measured) / ideal, 0.0, 2.0))
    clearing = _dict(raw.get("clearing"))
    rec = {
        "format": JOBS_FORMAT_3, "job_type": "build", "job": int(raw["job"]), "kind": raw["kind"], "t_start": float(raw["t_start"]), "t_end": float(raw["t_end"]),
        "ticks": int(raw["ticks"]), "anchor": [float(x) for x in raw["anchor"]], "anchor_dist": float(raw["anchor_dist"]),
        "store_dist": float(raw["store_dist"]), "machines_at_start": int(raw["machines_at_start"]), "walk_ticks": int(raw["walk_ticks"]),
        "walk_tiles": float(raw["walk_tiles"]), "trips": int(raw["trips"]), "placements": int(raw["placements"]),
        "removed": int(raw["removed"]), "invalid": int(raw["invalid"]),
        "items_spent": {k: float(v) for k, v in _dict(raw.get("items_spent")).items()},
        "clearing": {"trees": float(clearing.get("trees", 0)), "rocks": float(clearing.get("rocks", 0))},
        "skill_hash": skill_hash, "window": window, "level": level, "status": raw["status"],
        "fail_reason": raw.get("fail_reason"), "job_eta": eta,
        "flow": None if measured is None else float(measured), "ideal": ideal,
        # beyond the format: how long the measure window really was (game seconds) and how many actions the skill took
        "window_s": None if raw.get("window_s") is None else float(raw["window_s"]), "actions": int(raw.get("actions") or 0),
    }
    for key in ("executor", "planned", "actual", "counts", "steplog", "builder_ticks", "return_walk_ticks", "walk_straight_tiles", "stuck", "steps_done",
                "steps_planned", "side_steps", "adjust_steps", "unstuck", "unstuck_log", "reactive", "stuck_near", "adjust_timeouts",
                "released", "window_ticks", "lab_samples"):  # the real builder's extras (docs/EXECUTOR.md section 15): planned against actual ticks per phase
        if raw.get(key) is not None:
            rec[key] = raw[key]
    status = _dict(raw.get("machine_status"))
    if status:
        rec["machine_status"] = {k: float(v) for k, v in status.items()}
    return rec


def skill_record_row(jobs: list[dict], last: int = 10) -> np.ndarray:
    """One kind's row of ``RawObs.skill_record`` over its last ``last`` jobs, in the order of ``SKILL_RECORD``: success share (jobs
    ``connected``), mean placements, mean items spent, mean ticks, job count (so a success share of 0 differs from "no jobs yet")."""
    row = np.zeros(len(SKILL_RECORD), np.float32)
    jobs = jobs[-last:]
    if not jobs:
        return row
    row[0] = np.mean([j["status"] == "connected" for j in jobs])
    row[1] = np.mean([j["placements"] for j in jobs])
    row[2] = np.mean([sum(j["items_spent"].values()) for j in jobs])
    row[3] = np.mean([j["ticks"] for j in jobs])
    row[4] = len(jobs)
    return row
