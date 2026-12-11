"""Record, summarise and compare macro-level episodes (simulator or real game).

A *trace* is the list of decisions of one environment: the action taken, the game time,
the reward decomposition and a compact snapshot of the ``RawObs`` after the step.  Traces
are what calibration compares (same actions replayed in the simulator vs the real game)
and what the reports print (milestone timelines).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, NamedTuple

import numpy as np
import torch

from .envs.macro_vec import MacroVecEnv
from .spec import DUR_BUILD, DUR_CRAFT, IDLE_CAUSES, JOB_SETTINGS, LOGISTICS_LAYOUT, LOGISTICS_SELECTABLE, RESOURCES, SKILL_RECORD, TURRET_FLUID_PRIORITY, MacroSpec, RawObs

PolicyFn = Callable[[RawObs, torch.Tensor, torch.Tensor], torch.Tensor]  # (raw, mask, obs) -> actions [B]


# ---------------------------------------------------------------------------------------------- spec of a trace
class UnknownFingerprint(ValueError):
    """A trace names a spec fingerprint that none of the known variants has."""


class VariantAxis(NamedTuple):
    """One flag of ``MacroSpec`` that a trace can have been recorded under: its constructor keyword, the values to build, and the
    word that ``describe_variant`` puts in the variant's name for a value (None: nothing, the default)."""
    flag: str
    values: tuple
    label: Callable[[Any], str | None]


# THE TABLE OF VARIANT AXES.  Every MacroSpec flag that can differ between two traces has a row here, and this is the only place
# that lists them: ``spec_variants`` builds the product of the rows and ``describe_variant`` names a spec from them.
#
# A MASK-ONLY flag (one that changes the action mask but not the observation, so that it enters the fingerprint only when set, such as
# the force_research, force_launch and craft_cap flags of the owner's branch ``fix-training-collapse``) MUST be added as a row too:
# the traces of a game played with it carry the fingerprint of that variant, and a variant that is not built here is not found by
# ``spec_for_fingerprint``, so ``audit_trace.py`` and ``logi_eval.py`` REFUSE the trace.  tests/test_trace.py fails while a MacroSpec
# flag has no row.  Keep the rows in the order the names should read (logistics first); the order of rows is the order of the loops.
VARIANT_AXES: tuple[VariantAxis, ...] = (
    VariantAxis("logistics", (None, *LOGISTICS_SELECTABLE), lambda v: f"logistics-{v}" if v else None),
    VariantAxis("defence", (False, True), lambda v: "defence" if v else None),
    VariantAxis("research_switch", (False, True), lambda v: "research-switch" if v else None),
    # the three mask-only flags (docs/MACRO_SPEC.md section 11; all booleans, so two values each): the recipe of docs/PPO.md section 12
    # is force_research + force_launch, craft_cap is the variant of its ablations
    VariantAxis("force_research", (False, True), lambda v: "force-research" if v else None),
    VariantAxis("force_launch", (False, True), lambda v: "force-launch" if v else None),
    VariantAxis("craft_cap", (False, True), lambda v: "craft-cap" if v else None),
    # the timing variant (docs/MACRO_SPEC.md section 11): the default and the one tested value (a CRAFT decision of DUR_BUILD ticks)
    VariantAxis("craft_ticks", (DUR_CRAFT, DUR_BUILD), lambda v: f"craft-ticks-{v}" if v != DUR_CRAFT else None),
)

# THE JOB SETTINGS (slice N, docs/MACRO_SPEC.md section 10): remove, bill, builder_jobs, cliffs, caps_off.  They are NOT rows of the table above (five
# more booleans would multiply the product by 32: 3,072 specs at every start of an audit).  A trace played with one carries the spec's flags in its
# header (``meta["spec_flags"]``, written by ``record_episode`` only when a job setting is set or ``craft_ticks`` is not 30, so the traces of every other spec stay what they were)
# and ``spec_for_fingerprint`` rebuilds the spec from them and checks the fingerprint.  tests/test_trace.py fails for a MacroSpec flag that is in
# neither this tuple nor ``VARIANT_AXES``.
JOB_SETTING_FLAGS: tuple[str, ...] = tuple(JOB_SETTINGS)

_VARIANTS: dict[int | None, tuple[Any, dict[str, MacroSpec]]] = {}  # id(game data) (None: the default data) -> (that data, its variants)


def spec_variants(gd=None) -> dict[str, MacroSpec]:
    """Every MacroSpec a trace can have been recorded with, by fingerprint: the product of ``VARIANT_AXES`` (the default MDP, each
    selectable ``logistics`` stage, with and without ``defence``, ``research_switch`` and each of the mask-only flags and each timing; the rows decide
    the count, which tests/test_trace.py pins).  Built once per game data object (the
    default data when ``gd`` is None): a different ``gd`` gets its own variants, not the ones of the first call."""
    key = None if gd is None else id(gd)
    if key not in _VARIANTS:
        out: dict[str, MacroSpec] = {}
        for combo in itertools.product(*(a.values for a in VARIANT_AXES)):
            sp = MacroSpec(gd, **{a.flag: v for a, v in zip(VARIANT_AXES, combo)})
            out[sp.fingerprint], gd = sp, sp.gd
        _VARIANTS[key] = (gd if key is not None else None, out)  # the object stays referenced, so its id is not reused
    return _VARIANTS[key][1]


def spec_flags(spec: MacroSpec) -> dict:
    """The constructor flags of ``spec`` that differ from the default (the rows of ``VARIANT_AXES`` and the job settings): what a trace header
    records so that the spec can be rebuilt directly (``spec_for_fingerprint(..., flags=...)``)."""
    out = {a.flag: getattr(spec, a.flag) for a in VARIANT_AXES if getattr(spec, a.flag) != a.values[0]}
    out.update({n: True for n in JOB_SETTING_FLAGS if getattr(spec, n)})
    return out


def spec_for_trace(tr: "Trace", gd=None) -> MacroSpec:
    """:func:`spec_for_fingerprint` for a loaded trace: its fingerprint and, when its header records them, its ``spec_flags``."""
    return spec_for_fingerprint(tr.spec_fingerprint, gd, (tr.meta or {}).get("spec_flags"))


def spec_for_fingerprint(fingerprint: str, gd=None, flags: dict | None = None) -> MacroSpec:
    """The spec a trace was recorded with.  Raises :class:`UnknownFingerprint` for a fingerprint no variant has (another
    game version, a variant of a later wave): decoding a trace under the wrong vocabulary reads the wrong item names.
    Without ``flags`` the product of ``VARIANT_AXES`` decides.  A trace of a job setting is not in it: with its header's ``flags`` the spec is
    rebuilt directly, and REFUSED (UnknownFingerprint) unless it has this very fingerprint (also when the fingerprint is in the table)."""
    variants = spec_variants(gd)
    if flags:  # a header that records its flags is always checked against them, a fingerprint of the table or not
        if not isinstance(flags, dict):
            raise UnknownFingerprint(f"trace fingerprint {fingerprint!r}: the header's spec_flags are {flags!r}, not a mapping of flag names to values")
        allowed = {a.flag for a in VARIANT_AXES} | set(JOB_SETTING_FLAGS)
        if set(flags) - allowed:
            raise UnknownFingerprint(f"trace fingerprint {fingerprint!r}: its header records the flags {sorted(set(flags) - allowed)}, which this code does not know")
        try:
            sp = MacroSpec(next(iter(variants.values())).gd, **flags)
        except (TypeError, ValueError, KeyError, AssertionError, OverflowError) as e:  # a value of the wrong type or range (``{"craft_ticks": Infinity}``: OverflowError): a malformed header, refused like an unknown flag
            raise UnknownFingerprint(f"trace fingerprint {fingerprint!r}: the header's spec_flags {flags} do not build a spec ({type(e).__name__}: {e})") from None
        if sp.fingerprint != fingerprint:
            raise UnknownFingerprint(f"trace fingerprint {fingerprint!r}: the flags of its header {flags} give the spec {sp.fingerprint!r} in this code "
                                     f"(another game version, layout, or a retired spec version): refused")
        return sp
    if fingerprint not in variants:
        found = _craft_ticks_only(fingerprint, gd)  # a trace of before the spec flags were written: only the timing is not in the table
        if found is not None:
            return found
        sp0 = next(iter(variants.values()))
        known = ", ".join(f"{fp} ({describe_variant(sp)})" for fp, sp in variants.items())
        raise UnknownFingerprint(
            f"trace fingerprint {fingerprint!r} matches no known MacroSpec variant of this code (game data version {sp0.gd.version}, "
            f"logistics layout {LOGISTICS_LAYOUT}; a trace of another game version, layout, or a retired spec version, or of a variant of a later wave, has "
            f"another fingerprint); known: {known}")
    return variants[fingerprint]


CRAFT_TICKS_SEARCH_MAX = 600  # the craft_ticks values a header without spec_flags is searched for (1 to this; a CRAFT decision of 10 s is far beyond any trained)


def _craft_ticks_only(fingerprint: str, gd=None) -> MacroSpec | None:
    """The spec of the table whose ONLY difference is a ``craft_ticks`` that the table does not list (``--craft-ticks 60``), when ``fingerprint`` is
    exactly that spec's, else None.  Traces recorded before ``spec_flags`` existed carry no flags, so a timing outside the table (30 and 120) made
    ``spec_for_fingerprint`` refuse them (docs/LEDGER.md, issue 15).  The search is the spec's own fingerprint code run on a copy of each variant
    with the timing changed (no second copy of the hash; the whole search takes a fraction of a second), and the answer is checked by building the
    spec for real.  Nothing is guessed: a fingerprint that no timing of any variant gives stays unknown and is refused."""
    import copy
    for base in spec_variants(gd).values():
        if base.craft_ticks != DUR_CRAFT:
            continue
        probe = copy.copy(base)
        for ticks in range(1, CRAFT_TICKS_SEARCH_MAX + 1):
            if ticks == DUR_CRAFT:
                continue
            probe.__dict__.pop("fingerprint", None)
            probe.craft_ticks = ticks
            if probe.fingerprint == fingerprint:
                sp = MacroSpec(base.gd, **{**spec_flags(base), "craft_ticks": ticks})
                if sp.fingerprint == fingerprint:
                    return sp
    return None


def describe_variant(spec: MacroSpec) -> str:
    """"default", "defence", "logistics-inserters+defence", ... (the abstraction header names it; the words are the rows of ``VARIANT_AXES``)."""
    parts = [a.label(getattr(spec, a.flag)) for a in VARIANT_AXES] + [n.replace("_", "-") for n in JOB_SETTING_FLAGS if getattr(spec, n)]
    return "+".join(p for p in parts if p) or "default"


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


# THE VERSION OF THE SNAPSHOT.  1: every trace recorded before slice P3 (no ``consumed``).  2: the snapshot also records ``consumed``, the game's
# own cumulative consumption statistic per item (what machines, labs, turrets, the character's hand crafts and BURNT FUEL took, and for a fluid
# its consumed flow), the twin of ``produced``; ``record_episode`` stamps it into the header's meta as ``snapshot_version``.  The audit reads
# a trace under the rules of its own version (``audit_coverage``): a version-1 trace has no consumption statistic to hold the counters to and
# keeps the recipe floor and the unbounded fluids and fuel; a version-2 trace is held to ``CONSUMED_STAT_LOWER`` of the statistic.  A stamp
# of 2 with a snapshot that lacks ``consumed`` is a finding (a downgrade cannot be done by deleting keys).  Adding the key changes no
# observation, mask, reward or fingerprint: it is read from ``RawObs`` after the step, like ``produced``.
# 3: the snapshot also records ``evidence``, what the machines HOLD, measured by the mod itself at the time of the snapshot (``macro_evidence`` of macro.lua, tagged with
# its own ``lua_version``): ``held`` (items in the crafters' output slots and the miners' output chests) and ``held_fluid`` (fluid in the machines' fluid boxes).  The trace
# is written by the recorder, not by whoever writes the counters file, so the audit holds the counters to what the game measured instead of to the stack size x machines
# and fluid box volume bounds (docs/LOGI_EVAL.md 5.6).  A stamp of 3 with a snapshot that lacks ``evidence`` is a finding; a trace of an older mod stays version 2.
SNAPSHOT_VERSION = 3
EVIDENCE_LUA_VERSION = 8  # the format of the mod's report that this reader knows (the mod bumps it whenever the table changes; 8 `kinds` (per kind machine counts, compared with the snapshot's); 1 had a differently split `real_in`/`real_out`; 3 added `links`; 4 `direct` / `direct_unmeasured`; 5 `direct` never falls: the mod keeps each consumer's highest value)
EVIDENCE_LUA_VERSIONS = (2, 3, 4, 5, 6, 7, 8)  # the formats this reader accepts: 2 and 3 do not measure the fluid that machines pass on directly (3 recorded fluid segments, which the API does not give for machine boxes: unused), so a
#   fluid's direct passing is held to the unmeasured floor; 4 measures it per fluid (``direct``: what the machines joined to a maker consumed; ``direct_unmeasured``: fluids with a pipe or a consumer without a recipe in the way)


def snapshot(spec: MacroSpec, raw: RawObs, i: int = 0) -> dict:
    """Compact, JSON-serialisable view of env ``i``."""
    nz = lambda names, row, digits=2: {names[j]: round(float(row[j]), digits) for j in torch.nonzero(row).flatten().tolist()}
    kinds = [k.name for k in spec.kinds]
    cur = int(raw.research_cur[i])
    out = {
        "t": round(float(raw.t[i]), 2),
        "stock": nz(spec.items, raw.stock[i]),
        "produced": nz(spec.items, raw.produced[i], 1),
        "consumed": nz(spec.items, raw.consumed[i], 1),  # snapshot version 2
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
    ev = getattr(raw, "evidence", None)  # set by RealBackend.raw from the mod's macro_evidence; the simulator has none (the key is absent: version 2)
    if ev is not None and ev[i] is not None:
        out["evidence"] = _evidence_block(ev[i])
    return out


def header_spec_problems(spec: MacroSpec, tr: "Trace") -> list[str]:
    """Thirteenth review, 13-A1: the header's flags against the spec the fingerprint names.  ``defence`` and the other constructor flags of the spec (the rows of ``VARIANT_AXES`` and the job settings) are
    carried by the fingerprint; a header that says otherwise was edited (the forged trace kept the defence spec's fingerprint and said ``defence: false``).  The comparison is derived from the spec's own
    attributes.  ``enemies`` is carried by no fingerprint and is not compared here."""
    meta = tr.meta or {}
    out: list[str] = []
    for flag in [a.flag for a in VARIANT_AXES] + list(JOB_SETTING_FLAGS):
        if flag not in meta:
            continue
        want, got = getattr(spec, flag, None), meta[flag]
        same = bool(got) == bool(want) if isinstance(want, bool) else (got or None) == (want or None)
        if not same:
            out.append(f"the header says {flag}={got!r} but the spec its fingerprint names has {flag}={want!r}")
    sf = meta.get("spec_flags")
    if sf is not None and dict(sf) != spec_flags(spec):
        out.append(f"the header's spec_flags {dict(sf)!r} are not the flags of the spec its fingerprint names ({spec_flags(spec)!r})")
    return out


def _evidence_block(ev: dict) -> dict:
    """The mod's ``macro_evidence`` as the snapshot keeps it: its own ``lua_version``, the game time it was taken at, and the nonzero ``held`` / ``held_fluid`` tables
    (numbers rounded to 0.1; an empty table is a measured zero)."""
    tab = lambda d: {str(k): round(float(v), 1) for k, v in sorted((d or {}).items()) if float(v) != 0.0}
    out = {"lua_version": ev.get("lua_version"), "t": round(float(ev.get("t", 0.0)), 2), "held": tab(ev.get("held")), "held_fluid": tab(ev.get("held_fluid")), "real": tab(ev.get("real")), "real_in": tab(ev.get("real_in")), "real_out": tab(ev.get("real_out"))}
    if (ev.get("lua_version") or 0) == 3 or "links" in ev:
        out["links"] = _norm_links(ev.get("links"))
    if (ev.get("lua_version") or 0) >= 4:
        out["direct"] = tab(ev.get("direct"))
        out["direct_unmeasured"] = sorted(str(f) for f in (ev.get("direct_unmeasured") or []))
    if (ev.get("lua_version") or 0) >= 6:  # eighth review, 8-A1: the fluid that left with machines that were destroyed or taken away (per fluid), and the machines whose fluid could not be read (per kind)
        out["lost_fluid"] = tab(ev.get("lost_fluid"))
        out["lost_blind"] = {str(k): int(v) for k, v in sorted((ev.get("lost_blind") or {}).items()) if float(v) != 0.0}
    if (ev.get("lua_version") or 0) >= 7:
        out["lost_items"] = tab(ev.get("lost_items"))
    return out


def _norm_links(links) -> dict:
    """``links`` of the mod's report (lua_version 3): per fluid, the fluid segments that join a machine making it (``m``: kind -> count) to a machine using it (``u``).  The
    Lua encodes an empty table as ``[]``; a segment list comes in any order: both are normalised, so that the log's block and the trace's evidence compare equal."""
    if not links:
        return {}
    if not isinstance(links, dict):
        raise ValueError(f"evidence.links must be a table of fluid names to lists of segments, not {links!r}")
    out: dict = {}
    for f, segs in links.items():
        if not isinstance(segs, (list, dict)):
            raise ValueError(f"evidence.links[{f!r}] must be a list of segments, not {segs!r}")
        norm = []
        for sg in (segs.values() if isinstance(segs, dict) else segs):
            if not isinstance(sg, dict):
                raise ValueError(f"evidence.links[{f!r}]: a segment must be a table with m and u, not {sg!r}")
            row = {}
            for side in ("m", "u"):
                tab = sg.get(side) or {}
                if not isinstance(tab, dict):
                    raise ValueError(f"evidence.links[{f!r}].{side} must be a table of machine kinds to counts, not {tab!r}")
                for k, v in tab.items():
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                        raise ValueError(f"evidence.links[{f!r}].{side}[{k!r}] must be a finite non-negative number, not {v!r}")
                row[side] = {str(k): float(v) for k, v in sorted(tab.items())}
            norm.append(row)
        out[str(f)] = sorted(norm, key=lambda r: json.dumps(r, sort_keys=True))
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
        return cls(head.get("spec_fingerprint") or "", head["backend"], head.get("meta", {}), head.get("start", {}), steps, head.get("episode"))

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
    tr.meta["snapshot_version"] = SNAPSHOT_VERSION if "evidence" in tr.start else 2  # the mod measured what the machines hold: version 3; a mod without it (or the simulator): 2
    tr.meta["audit_revision"] = AUDIT_REVISION  # stamped with it: a header with one and not the other had its snapshot_version removed (``check_stamp``)
    if any(getattr(spec, n) for n in JOB_SETTING_FLAGS) or spec.craft_ticks != DUR_CRAFT:  # a job setting, or any craft_ticks (30 and 120 are in the table, 90 is not): the flags go in the header
        tr.meta["spec_flags"] = spec_flags(spec)
    # MacroVecEnv resets a finished env inside ``step`` and calls ``on_episode_end`` first, while ``env.raw`` is still the final state:
    # take the terminal snapshot there (and pass the call on to a hook the caller installed, e.g. play.py's picture of the factory)
    final_box: dict = {}
    prev_hook = getattr(env, "on_episode_end", None)

    def _capture_final(ids, episodes) -> None:
        if env_index in [int(x) for x in ids.tolist()]:
            final_box["snap"] = snapshot(spec, env.raw, env_index)
        if prev_hook is not None:
            prev_hook(ids, episodes)

    env.on_episode_end = _capture_final
    try:
        _record_loop(env, policy, spec, tr, obs, mask, final_box, max_steps, env_index, on_step)
    finally:
        env.on_episode_end = prev_hook
    return tr


def _record_loop(env, policy, spec, tr, obs, mask, final_box, max_steps, env_index, on_step) -> None:
    for i in range(max_steps):
        actions = policy(env.raw, mask, obs).to(env.device).long()
        a = int(actions[env_index])
        valid = bool(mask[env_index, a])
        prev_raw = env.raw
        obs, mask, reward, done, info = env.step(actions)
        # after a terminal step env.raw already belongs to the next episode: the final snapshot is the one taken by the
        # ``on_episode_end`` hook before the reset (``"final": True`` on the step); only an env without that hook falls back to the
        # snapshot of the step before, patched with the episode summary, which is STALE in every counter that grew in the last step
        # (``terminal_is_stale``: the audit does not compare counters against it)
        ended = bool(done[env_index])
        after = snapshot(spec, env.raw, env_index) if not ended else None
        step = {
            "i": i, "action": spec.describe_action(a), "valid": valid, "reward": float(reward[env_index]),
            "terms": {k: round(float(v[env_index]), 5) for k, v in info["terms"].items() if float(v[env_index]) != 0.0},
        }
        if ended:
            ep = next(e for e in info["episodes"] if e["env"] == env_index)
            tr.episode = ep
            if "snap" in final_box:
                last = final_box["snap"]
                step["final"] = True
            else:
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


def terminal_is_stale(tr: "Trace") -> bool:
    """True when the last snapshot of a FINISHED episode is not a real final snapshot: the episode summary is set but the last step
    lacks ``"final": True``.  Traces recorded before the fix, and envs without the ``on_episode_end`` hook, carry the snapshot of the step
    before it with only ``t``, ``launched`` and ``rocket_parts`` patched, so every counter that grew in the last decision is too low in it
    (found 2026-12-02: crude oil 981.5 at t=5387 and at t=5447 while the pumpjack made 764 more).  A trace cut by the step cap has no
    episode summary and a real last snapshot."""
    return tr.episode is not None and len(tr.steps) > 1 and not tr.steps[-1].get("final", False)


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
# Nothing emitted version 1, so there is no reader for it.  The counters are ``logi-counters/3``; the jobs are ``logi-job/3`` (what ``skills/jobs.py``
# ``job_record`` writes: the ``/2`` record plus the required ``job_type``, so that the replacement test can tell a build from the courier's housekeeping);
# the reader accepts ``/2`` too.  NOTE: Python stamps both tags itself (``RealBackend.counters_report``, ``job_record``), the mod does not send them, so a
# tag cannot detect a mod and a Python that disagree about a record's fields: the field checks of ``load_counters`` and ``load_jobs`` are what do.
COUNTERS_FORMAT = "logi-counters/3"
JOBS_FORMAT = "logi-job/2"
JOBS_FORMAT_3 = "logi-job/3"
JOB_TYPES = ("build", "connect", "remove", "haul", "refuel", "rebuild")
HOUSEKEEPING_TYPES = ("haul", "refuel", "rebuild")  # the courier's service jobs (restocking depots is `haul`): their ticks are its housekeeping time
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
    "pole_lattice_wiring",       # the planner's lattice is the only wiring, and the A* trunk lines over it (the same abstraction)
    "planner_site_choice",       # the lattice planner (macro_plan.lua) chooses the anchor of a build
    "port_selection",            # the nearest-port rule picks the source port and the starved machine
    "oracle_skill_stub",         # the oracle stub, not a learned checkpoint, does the placement of a job
    "stockpile_hub",             # the stockpile is the hub every item passes through
    "character_only_courier",    # the character is the only courier and builder
)
VIRTUAL_SCOPE_ALL = FLOW_SCOPES + ABSTRACTIONS  # stage 0 (the default MDP), and every game of wave 1 (docs/MACRO_SPEC.md section 10)
# The 27 classes in the three groups the header prints (docs/SCRIPTED_EXECUTOR.md section 7.1, [designed]): what a scripted executor puts to the list is
# that a script that CHOOSES is not a daemon that MOVES.  A partition: tests/test_trace.py fails while a class is in none or in two.
DECIDER_CLASSES = ("planner_site_choice", "port_selection", "oracle_skill_stub", "battery_planner", "pole_lattice_wiring")  # a script chooses, the game runs it
ACCEPTED_RULE_CLASSES = ("character_only_courier",)  # accepted by the owner: "the character is the courier ... as a human plays the early game"
PHYSICS_CLASSES = tuple(c for c in VIRTUAL_SCOPE_ALL if c not in DECIDER_CLASSES + ACCEPTED_RULE_CLASSES)  # the game would do it differently (21)
# The executor's steps (docs/SCRIPTED_EXECUTOR.md section 7.2).  A game's step is the explicit field ``executor_step`` of its settings
# (``X.logi.json``) or of the trace's ``meta``; absent, the audit keeps its old rule keyed on the spec alone (``min_virtual_scope``).
EXECUTOR_STEPS = ("R0", "R1", "R2", "R3", "R4", "R5", "R6")
# The pieces of the executor (docs/SCRIPTED_EXECUTOR.md section 7.1, docs/LEARNED_LOGISTICS.md 3.7.1 rule 6): each is ``scripted`` or ``learned:<hash>``.
EXECUTOR_PIECES = ("cells", "short_belts", "long_connect", "poles", "fuel_feed", "site_choice", "trips", "clearing", "turret_placement")
ENTITY_CLASSES = ("machines", "poles", "belts", "inserters", "turrets", "other")
# Script moves that belong to no flow scope (``other_moves`` of the counters line), and the abstraction each one is an instance of: a
# positive count of a key whose abstraction the game does not declare is a finding.  ``cheat`` (the test-only macro_cheat op) belongs
# to none: it always fails the audit of a real game.
OTHER_MOVES = {"mine": "hand_mining_bookkeeping", "pickup": "free_drill_moves", "ore_moved": "free_drill_moves",
               "drill_moved": "free_drill_moves", "cheat": None}
COUNTERS_REQUIRED = ("t", "virtual_scope", "moved", "path", "entities", "other_moves", "placed", "cleared")
COUNTERS_OPTIONAL = ("real_moves",)  # items a REAL entity (inserter, belt, pipe) moved: the only positive evidence of real movement
CLEARED_KEYS = ("trees", "rocks")
JOB_STATUSES = ("connected", "partial", "failed", "entity_destroyed", "character_died", "timeout")
JOB_REQUIRED = ("job", "kind", "t_start", "t_end", "ticks", "placements", "removed", "invalid", "items_spent", "status", "job_eta",
                "anchor", "anchor_dist", "store_dist", "machines_at_start", "walk_ticks", "walk_tiles", "trips", "clearing", "skill_hash",
                "window", "level", "fail_reason", "flow", "ideal")


def _min_by_spec(spec: MacroSpec) -> tuple[str, ...]:
    """The classes a game of this variant MUST declare virtual: what the design leaves abstract in the variant's stage whatever
    the executor does.  A game that declares fewer claims more realism than the stage has, and the audit fails it.

    NOTE (for a follow-up in slice F's files): this belongs beside the spec's variant constants (``LOGISTICS_STAGES`` in
    ``spec.py``); it lives here for now because ``spec.py`` is not slice G's.  Sources, all in docs/LEARNED_LOGISTICS.md:

    default (stage 0, section 2.2 first column and section 1.1): every class the executor's daemon and planner serve - all
    flow scopes except ``depot_hauling`` (the variant's depot chests: no depot, no count; ``ammunition`` and ``repairs`` only with
    ``defence``: no turret without it) and the abstractions
    flat_build_time, free_clearing, free_drill_moves, character_indestructible, inventory_bonus, hand_mining_bookkeeping,
    hand_craft_from_stockpile, stock_caps, pole_lattice_wiring, planner_site_choice, stockpile_hub, character_only_courier
    (section 1.1 rows macro.lua, the character, macro_plan.lua, spec.py caps), plus battery_planner and pole_healing with defence
    (section 2.5 table rows 2, 4, 5).

    ``logistics="inserters"`` (stage 1 as landed in waves 1 - 2): what section 2.2's "still abstracted" cell and the removal stages
    leave: the daemon between cells and for fuel (flow scopes depot_hauling and fuel: section 2.2 stage 1 cell, section 8 slice E
    gate 2), and every class whose removal stage is 2 or later: boiler_water, steam (stage 2 "offshore-pump water credit; steam
    hand-over"), lab_packs and silo_parts (stage 2 "everything between machines of one factory"), ammunition (2.5 table row 2: stage 2)
    and repairs (row 3: stage 3) with defence.  Abstractions: free_clearing (3.7: removed wave 2), hand_mining_bookkeeping (3.7: wave 3),
    character_indestructible (2.5: wave 2), hand_craft_from_stockpile (2.2 stage 2 "the character's hands"), stock_caps (5.1 last
    paragraph: kept for what is under the daemon), pole_lattice_wiring (3.7 pole rows: trunk power is CONNECT, wave 2), planner_site_choice
    and port_selection (3.7: wave 3), stockpile_hub (2.2 stage 2 removes "the stockpile as a hub"), character_only_courier (2.2 stage 3),
    plus battery_planner (2.5 row 4: stage 2) and pole_healing (2.5 row 5: stage 1 once a repair job exists, wave 2) with defence.
    NOT required in stage 1 (the stage removes them, so a game may declare them or not): ingredients, products, drill_output
    (2.2 stage 1: transfers inside a cell and the drill hand-over become real), flat_build_time (game time is charged: slice E),
    free_drill_moves (2.2 stage 1), inventory_bonus (3.7 / 2.3: real 80-slot inventory from stage 1), oracle_skill_stub (3.7: gone
    when the checkpoint passes the wave 1 gate; a game that uses the stub should declare it, which the audit cannot know).

    Rows of the tables that map to no class: the oracles (BFS router, furnace column, battery planner as an oracle: baselines, not
    abstractions of a game), the window re-centring rule (a camera rule, permanent), the minimum bill of materials in the BUILD
    mask (grants nothing), and the two arena rows (free power, free fuel: arenas only).  "Lab and silo feeding" have no row of
    their own: they are mapped by the stage 2 "everything between machines" cell."""
    if spec.logistics is None:
        # no depot_hauling: a default game has no depot, its count is always 0 there, and requiring it hid an ingredient feed
        # mislabelled as depot_hauling from the scope rule (the executor review's mutation)
        flows = [s for s in FLOW_SCOPES if (spec.defence or s not in ("ammunition", "repairs")) and s != "depot_hauling"]
        absts = ["flat_build_time", "free_clearing", "free_drill_moves", "character_indestructible", "inventory_bonus", "hand_mining_bookkeeping",
                 "hand_craft_from_stockpile", "stock_caps", "pole_lattice_wiring", "planner_site_choice", "stockpile_hub", "character_only_courier"]
    else:
        flows = ["depot_hauling", "fuel", "boiler_water", "steam", "lab_packs", "silo_parts"] + (["ammunition", "repairs"] if spec.defence else [])
        absts = ["free_clearing", "hand_mining_bookkeeping", "character_indestructible", "hand_craft_from_stockpile", "stock_caps",
                 "pole_lattice_wiring", "planner_site_choice", "port_selection", "stockpile_hub", "character_only_courier"]
    if spec.defence:
        absts += ["battery_planner", "pole_healing"]
    return tuple(flows + absts)


def check_step(step: str | None) -> str | None:
    if step is not None and step not in EXECUTOR_STEPS:
        raise ValueError(f"executor step {step!r} is not one of {EXECUTOR_STEPS}")
    return step


def min_virtual_scope(spec: MacroSpec, step: str | None = None, *, caps_off: bool = False, no_repairs: bool = False,
                      skill_checkpoint: str | None = None) -> tuple[str, ...]:
    """The classes a game of this variant AND executor step must declare virtual (the audit fails a game that declares fewer; declaring
    more is always fine).  With ``step=None`` the rule is the old one keyed on the spec alone (``_min_by_spec``: every existing trace audits
    as before).  With a step it is the table of docs/SCRIPTED_EXECUTOR.md section 7.2 (**[designed]**), the classes the step still
    leaves to the daemon or the script (the section's 'physics classes still declared' and 'deciders declared' columns):

    * ``R0``: the stage 0 game (the default spec): the old rule; a logistics spec at R0 is an error.
    * ``R1``: the old rule of the ``logistics`` variants (slice E's stage 1: one cell kind real).  ``ingredients``, ``products``,
      ``drill_output``, ``flat_build_time``, ``free_drill_moves`` and ``inventory_bonus`` are declared there for every kind not built by a
      job, which the audit cannot know: not required (as today).  ``oracle_skill_stub``: not required, as today.
    * ``R2`` (a real builder): R1 without ``free_clearing``, ``hand_craft_from_stockpile``, ``character_indestructible``.
    * ``R3`` (the first realistic game): ``fuel``, ``boiler_water``, ``steam``, ``hand_mining_bookkeeping``, ``stock_caps``, and
      ``ingredients``, ``products``, ``drill_output``, ``flat_build_time`` (the fluid kinds stay flat jobs), the deciders
      ``planner_site_choice``, ``port_selection``, ``pole_lattice_wiring`` and ``character_only_courier``; with ``defence`` also
      ``ammunition``, ``repairs``, ``pole_healing``, ``battery_planner``.  ``depot_hauling``, ``lab_packs``, ``silo_parts`` and
      ``stockpile_hub`` are not required any more (the courier walks to chests, cells are real inserter cells).
    * ``R4``: ``hand_mining_bookkeeping``, ``stock_caps`` unless the SPEC has a caps-off setting that is on (slice N adds it; read from
      ``spec.caps_off`` when it exists), ``planner_site_choice``, ``port_selection``, ``character_only_courier``; with ``defence``
      ``repairs``, ``battery_planner``.
    * ``R5``: as R4 without ``hand_mining_bookkeeping``; with ``defence`` ``repairs`` unless ``no_repairs`` (the executor does not repair
      and the game is labelled "no repairs": an OPERATOR LABEL until the executor writes it into the counters, so it is printed in the header).
    * ``R6`` (robots): ``stock_caps`` (a ``MacroCodec`` rule that robots do not remove) unless the spec's caps-off setting is on,
      ``planner_site_choice``, ``port_selection``; with ``defence`` ``battery_planner``.  The courier rule no longer holds.

    ``caps_off=True`` raises ValueError unless the spec itself has the setting on: an operator flag must not be able to relax the audit.
    ``skill_checkpoint="none"`` (the run's settings) adds ``oracle_skill_stub`` at R1 to R6: no learned checkpoint plays, so the stub does (**[designed]**);
    None (not recorded) adds nothing, as before.
    ``defence`` stands for 'with enemies' as everywhere in the variant table.  A step that does not fit the spec (``R1`` or later with the
    default spec; ``R0`` with a logistics spec) is a ValueError: the audit refuses the trace (exit 2) instead of guessing."""
    check_step(step)
    spec_caps = bool(getattr(spec, "caps_off", False))
    if caps_off and not spec_caps:
        raise ValueError("caps_off: the spec has no caps-off setting that is on (spec.py gets it with slice N); an operator flag cannot relax the audit")
    caps_off = spec_caps
    if step is None:
        return _min_by_spec(spec)
    if step == "R0":
        if spec.logistics is not None:
            raise ValueError(f"executor step R0 is the default MDP, but the spec is {describe_variant(spec)}")
        return _min_by_spec(spec)
    if spec.logistics is None:
        raise ValueError(f"executor step {step} needs a logistics variant, but the spec is {describe_variant(spec)}")
    stub = ("oracle_skill_stub",) if skill_checkpoint == "none" else ()
    if step == "R1":
        return _min_by_spec(spec) + stub
    d = spec.defence
    if step == "R2":
        need = {"depot_hauling", "fuel", "boiler_water", "steam", "lab_packs", "silo_parts", "hand_mining_bookkeeping", "stock_caps", "pole_lattice_wiring",
                "planner_site_choice", "port_selection", "stockpile_hub", "character_only_courier"}
        if d:
            need |= {"ammunition", "repairs", "battery_planner", "pole_healing"}
    elif step == "R3":
        need = {"fuel", "boiler_water", "steam", "ingredients", "products", "drill_output", "flat_build_time", "hand_mining_bookkeeping", "stock_caps",
                "pole_lattice_wiring", "planner_site_choice", "port_selection", "character_only_courier"}
        if d:
            need |= {"ammunition", "repairs", "battery_planner", "pole_healing"}
    elif step == "R4":
        need = {"hand_mining_bookkeeping", "planner_site_choice", "port_selection", "character_only_courier"} | (set() if caps_off else {"stock_caps"})
        if d:
            need |= {"repairs", "battery_planner"}
    elif step == "R5":
        need = {"planner_site_choice", "port_selection", "character_only_courier"} | (set() if caps_off else {"stock_caps"})
        if d:
            need |= {"battery_planner"} | (set() if no_repairs else {"repairs"})
    else:  # R6
        need = {"planner_site_choice", "port_selection"} | (set() if caps_off else {"stock_caps"}) | ({"battery_planner"} if d else set())
    return tuple(c for c in VIRTUAL_SCOPE_ALL if c in need or c in stub)


def audit_virtual_scope(spec: MacroSpec, declared: list[str], step: str | None = None, **kw) -> list[str]:
    """Classes this variant (at this executor step) must declare virtual that the game's ``virtual_scope`` leaves out (empty list: fine)."""
    missing = [c for c in min_virtual_scope(spec, step, **kw) if c not in declared]
    where = describe_variant(spec) + (f" game at executor step {step}" if step else " game")
    return [f"virtual_scope of a {where} lacks {missing}: it claims realism the variant{' and step' if step else ''} does not have"] if missing else []


def scope_groups(scope) -> dict[str, list[str]]:
    """``scope`` (a declared ``virtual_scope``) split into the three groups of the header: ``physics``, ``deciders``, ``accepted_rule``."""
    s = set(scope)
    return {"physics": [c for c in PHYSICS_CLASSES if c in s], "deciders": [c for c in DECIDER_CLASSES if c in s],
            "accepted_rule": [c for c in ACCEPTED_RULE_CLASSES if c in s]}


def check_pieces(pieces) -> dict[str, str]:
    """The executor's piece table as a dict piece -> ``scripted`` or ``learned:<hash>``; unknown pieces and values are an error, a piece left
    out is simply not in the dict (the header says 'not recorded' for it)."""
    if not isinstance(pieces, dict):
        raise ValueError("pieces must map piece names to 'scripted' or 'learned:<hash>'")
    bad = [k for k in pieces if k not in EXECUTOR_PIECES]
    if bad:
        raise ValueError(f"unknown pieces {bad}; the executor's pieces are {EXECUTOR_PIECES}")
    for k, v in pieces.items():
        if not (v == "scripted" or (isinstance(v, str) and v.startswith("learned:") and len(v) > len("learned:"))):
            raise ValueError(f"piece {k!r} is {v!r}, expected 'scripted' or 'learned:<hash>'")
    return dict(pieces)


def executor_info(src: dict) -> dict:
    """The executor fields of a settings dict (``X.logi.json`` over the trace's ``meta``): ``executor_step`` (None: not recorded, the old rule keyed on
    the spec), ``pieces`` (None: not recorded), ``no_repairs`` (an operator label), ``skill_checkpoint`` (None: not recorded), and ``caps_off``, which a
    settings file cannot honour: it is passed on and ``min_virtual_scope`` refuses it (the caps-off setting belongs to the spec).  A malformed value is a
    ValueError."""
    return {"executor_step": check_step(src.get("executor_step")), "pieces": check_pieces(src["pieces"]) if src.get("pieces") is not None else None,
            "caps_off": bool(src.get("caps_off", False)), "no_repairs": bool(src.get("no_repairs", False)), "skill_checkpoint": src.get("skill_checkpoint")}


def run_settings(path: str | Path, tr: "Trace | None" = None) -> dict:
    """How a game was run, from its settings file ``X.logi.json`` (which wins) over the trace's ``meta``: ``executor_step`` (None when not
    recorded: the old rule), ``pieces`` (None when not recorded), ``caps_off``, ``no_repairs``, ``skill_checkpoint``.  Raises ValueError for a malformed value."""
    src: dict = dict((tr.meta if tr is not None else {}) or {})
    lp = sidecar_path(path, ".logi.json")
    if lp.exists():
        src.update(json.loads(lp.read_text(encoding="utf-8")))
    return executor_info(src)


def sidecar_path(trace_path: str | Path, suffix: str) -> Path:
    p = Path(trace_path)
    return p.with_name(p.stem + suffix)


def counters_state(path: str | Path) -> str:
    """"missing", "empty" (no line but blanks) or "present": the one reading of a ``.counters.jsonl`` that ``audit_trace.py`` and
    ``logi_eval.load_game`` share, so that an empty file gets the same verdict from both (UNAUDITED: nothing was checked)."""
    p = Path(path)
    if not p.exists():
        return "missing"
    return "present" if p.read_text(encoding="utf-8").strip() else "empty"


def _jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path.name} line {n}: not JSON ({e})") from None
                if not isinstance(out[-1], dict):
                    raise ValueError(f"{path.name} line {n}: a JSON object is expected")
    return out


def _num(v, where: str, *, lo: float | None = 0.0) -> float:
    """A finite number (not a bool, not a string) not below ``lo``; else ValueError naming where."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v in (float("inf"), float("-inf")):
        raise ValueError(f"{where}: {v!r} is not a finite number")
    if lo is not None and v < lo:
        raise ValueError(f"{where}: {v!r} is below {lo:g} (counters are cumulative and never negative)")
    return float(v)


def _check_counters(rec: dict, where: str, items=None) -> None:
    if rec.get("format") != COUNTERS_FORMAT:
        raise ValueError(f"{where}: format {rec.get('format')!r}, expected {COUNTERS_FORMAT!r}")
    for key in COUNTERS_REQUIRED:
        if key not in rec:
            raise ValueError(f"{where}: missing {key!r}")
    extra = sorted(set(rec) - set(COUNTERS_REQUIRED) - set(COUNTERS_OPTIONAL) - {"format"})
    if extra:  # nothing is accepted and ignored: an unknown key could carry a move the audit never sees
        hint = " (fluids such as steam are names of `moved` and `path` in logi-counters/3, not a separate key)" if "moved_unlisted" in extra else ""
        raise ValueError(f"{where}: unknown keys {extra}{hint}")
    _num(rec["t"], f"{where}: t")
    if not isinstance(rec["virtual_scope"], list):
        raise ValueError(f"{where}: virtual_scope must be a list")
    bad = [x for x in rec["virtual_scope"] if x not in VIRTUAL_SCOPE_ALL]
    if bad:
        raise ValueError(f"{where}: virtual_scope names unknown classes {bad}; known: {list(VIRTUAL_SCOPE_ALL)}")
    if len(set(rec["virtual_scope"])) != len(rec["virtual_scope"]):
        raise ValueError(f"{where}: virtual_scope names a class twice")
    unknown_item = lambda it: items is not None and it not in items
    ins_sum: dict[str, float] = {}
    rem_sum: dict[str, float] = {}
    for scope, d in rec["moved"].items():
        if scope not in FLOW_SCOPES:
            raise ValueError(f"{where}: moved[{scope!r}] is not a flow scope; known: {list(FLOW_SCOPES)}")
        if not isinstance(d, dict) or set(d) != {"inserted", "removed"}:
            raise ValueError(f"{where}: moved[{scope!r}] needs exactly the keys inserted and removed")
        for side, tab in d.items():
            if not isinstance(tab, dict):
                raise ValueError(f"{where}: moved[{scope!r}][{side!r}] must map item names to counts")
            for it, v in tab.items():
                if unknown_item(it):
                    raise ValueError(f"{where}: moved[{scope!r}][{side!r}] names an unknown item {it!r}")
                v = _num(v, f"{where}: moved[{scope!r}][{side!r}][{it!r}]")
                (ins_sum if side == "inserted" else rem_sum)[it] = (ins_sum if side == "inserted" else rem_sum).get(it, 0.0) + v
    for it, d in rec["path"].items():
        if unknown_item(it):
            raise ValueError(f"{where}: path names an unknown item {it!r}")
        if not isinstance(d, dict) or set(d) != {"consumed", "daemon_inserted", "produced", "daemon_removed"}:
            raise ValueError(f"{where}: path[{it!r}] needs exactly the keys consumed, daemon_inserted, produced, daemon_removed")
        for k, v in d.items():
            _num(v, f"{where}: path[{it!r}][{k!r}]")
    # what the daemon moved, summed over scopes, is what the path counters say it inserted and removed
    for it in set(ins_sum) | set(rem_sum) | set(rec["path"]):
        p = rec["path"].get(it, {"daemon_inserted": 0.0, "daemon_removed": 0.0})
        for side, tot, key in (("inserted", ins_sum.get(it, 0.0), "daemon_inserted"), ("removed", rem_sum.get(it, 0.0), "daemon_removed")):
            if abs(tot - float(p[key])) > 1e-6 * max(1.0, abs(tot)):
                raise ValueError(f"{where}: {it!r}: the scopes' {side} sum to {tot:g} but path[{it!r}][{key!r}] is {float(p[key]):g}")
    om = rec["other_moves"]
    if not isinstance(om, dict) or set(om) - set(OTHER_MOVES):
        raise ValueError(f"{where}: other_moves must map keys from {list(OTHER_MOVES)} to {{item: count}}")
    for k, tab in om.items():
        if not isinstance(tab, dict):
            raise ValueError(f"{where}: other_moves[{k!r}] must map item names to counts")
        for it, v in tab.items():
            if unknown_item(it):
                raise ValueError(f"{where}: other_moves[{k!r}] names an unknown item {it!r}")
            _num(v, f"{where}: other_moves[{k!r}][{it!r}]")
    _num(rec["placed"], f"{where}: placed")
    cl = rec["cleared"]
    if not isinstance(cl, dict) or set(cl) != set(CLEARED_KEYS):
        raise ValueError(f"{where}: cleared must be {{'trees': n, 'rocks': n}}")
    for k, v in cl.items():
        _num(v, f"{where}: cleared[{k!r}]")
    if "real_moves" in rec:
        if not isinstance(rec["real_moves"], dict):
            raise ValueError(f"{where}: real_moves must map item names to counts")
        for it, v in rec["real_moves"].items():
            if unknown_item(it):
                raise ValueError(f"{where}: real_moves names an unknown item {it!r}")
            _num(v, f"{where}: real_moves[{it!r}]")
    ent = rec["entities"]
    if not isinstance(ent, dict) or set(ent) != {"lost", "rebuilt"}:
        raise ValueError(f"{where}: entities needs exactly the keys lost and rebuilt")
    for side, tab in ent.items():
        if not isinstance(tab, dict) or set(tab) - set(ENTITY_CLASSES):
            raise ValueError(f"{where}: entities[{side!r}] must map classes from {list(ENTITY_CLASSES)} to counts")
        for cls, v in tab.items():
            _num(v, f"{where}: entities[{side!r}][{cls!r}]")


def load_counters(path: str | Path, items=None) -> list[dict]:
    """Parse and validate ``X.counters.jsonl`` (format in docs/LOGI_EVAL.md section 5.1); ``items`` (the names of the game's data,
    ``spec.gd.items``: items AND fluids, so steam is a name) also rejects unknown names.  Unknown keys of a line are refused.  Raises ValueError, with the line and the field, on anything that does not match: an empty
    file, a negative or non-numeric count, ``moved`` that disagrees with ``path``, counters that fall from one line to the
    next, a ``virtual_scope`` that changes during the game."""
    path = Path(path)
    recs = _jsonl(path)
    if not recs:
        raise ValueError(f"{path.name}: empty (a counters file has at least the report at the end of the game)")
    prev = None
    for n, rec in enumerate(recs, 1):
        where = f"{path.name} line {n}"
        _check_counters(rec, where, items)
        if prev is not None:
            if rec["t"] < prev["t"]:
                raise ValueError(f"{where}: t falls from {prev['t']} to {rec['t']}")
            if sorted(rec["virtual_scope"]) != sorted(prev["virtual_scope"]):
                raise ValueError(f"{where}: virtual_scope changes during the game (it is declared once for the whole game)")
            falls = []
            for it, d in prev["path"].items():
                falls += [(f"path[{it!r}][{k!r}]", v, rec["path"].get(it, {}).get(k, 0.0)) for k, v in d.items()]
            for scope, d in prev["moved"].items():
                for side, tab in d.items():
                    falls += [(f"moved[{scope!r}][{side!r}][{it!r}]", v, rec["moved"].get(scope, {}).get(side, {}).get(it, 0.0)) for it, v in tab.items()]
            for side, tab in prev["entities"].items():
                falls += [(f"entities[{side!r}][{c!r}]", v, rec["entities"][side].get(c, 0.0)) for c, v in tab.items()]
            for k, tab in prev["other_moves"].items():
                falls += [(f"other_moves[{k!r}][{it!r}]", v, rec["other_moves"].get(k, {}).get(it, 0.0)) for it, v in tab.items()]
            falls += [("placed", prev["placed"], rec["placed"])]
            falls += [(f"cleared[{k!r}]", v, rec["cleared"][k]) for k, v in prev["cleared"].items()]
            falls += [(f"real_moves[{it!r}]", v, rec.get("real_moves", {}).get(it, 0.0)) for it, v in prev.get("real_moves", {}).items()]
            for name, was, now in falls:
                if now + 1e-6 < was:
                    raise ValueError(f"{where}: {name} falls from {was:g} to {now:g} (counters are cumulative)")
        prev = rec
    return recs


def load_jobs(path: str | Path, items=None, kinds=None) -> list[dict]:
    """Parse and validate ``X.jobs.jsonl`` (format in docs/LOGI_EVAL.md section 5.2); ``items`` and ``kinds`` (the spec's item
    names and kind names, any container supporting ``in``) also reject unknown names."""
    path = Path(path)
    recs = _jsonl(path)
    for n, rec in enumerate(recs, 1):
        where = f"{path.name} line {n}"
        if rec.get("format") not in (JOBS_FORMAT, JOBS_FORMAT_3):
            raise ValueError(f"{where}: format {rec.get('format')!r}, expected {JOBS_FORMAT!r} or {JOBS_FORMAT_3!r}")
        missing = [k for k in JOB_REQUIRED if k not in rec] + (["job_type"] if rec["format"] == JOBS_FORMAT_3 and "job_type" not in rec else [])
        if "job_type" in rec and rec["job_type"] not in JOB_TYPES:
            raise ValueError(f"{where}: job_type {rec['job_type']!r}, expected one of {JOB_TYPES}")
        if missing:
            raise ValueError(f"{where}: missing {missing}")
        if rec["status"] not in JOB_STATUSES:
            raise ValueError(f"{where}: status {rec['status']!r}, expected one of {JOB_STATUSES}")
        for k in ("t_start", "t_end", "ticks", "placements", "removed", "invalid", "machines_at_start", "walk_ticks", "walk_tiles", "trips",
                  "anchor_dist", "store_dist", "level", "window"):
            _num(rec[k], f"{where}: {k}")
        if rec["t_end"] < rec["t_start"]:
            raise ValueError(f"{where}: t_end {rec['t_end']} is before t_start {rec['t_start']}")
        if not isinstance(rec["kind"], str) or (kinds is not None and rec["kind"] not in kinds):
            raise ValueError(f"{where}: kind {rec['kind']!r} is not one of the spec's kinds")
        if rec["job_eta"] is not None and not 0.0 <= _num(rec["job_eta"], f"{where}: job_eta", lo=None) <= 2.0:
            raise ValueError(f"{where}: job_eta {rec['job_eta']} outside 0..2 (null when no full window was measured)")
        if not (isinstance(rec["anchor"], list) and len(rec["anchor"]) == 2):
            raise ValueError(f"{where}: anchor must be [x, y] in tiles")
        for ax, v in zip("xy", rec["anchor"]):
            _num(v, f"{where}: anchor {ax}", lo=None)
        if not (isinstance(rec["clearing"], dict) and set(rec["clearing"]) == {"trees", "rocks"}):
            raise ValueError(f"{where}: clearing must be {{'trees': n, 'rocks': n}}")
        for k, v in rec["clearing"].items():
            _num(v, f"{where}: clearing {k}")
        if not isinstance(rec["items_spent"], dict):
            raise ValueError(f"{where}: items_spent must map item names to counts")
        for it, v in rec["items_spent"].items():
            _num(v, f"{where}: items_spent[{it!r}]")
        if "executor" in rec and not isinstance(rec["executor"], str):
            raise ValueError(f"{where}: executor must be a string (the builder that made the job: 'e3'), not {rec['executor']!r}")
        if not isinstance(rec["skill_hash"], str):
            raise ValueError(f"{where}: skill_hash must be a string (a checkpoint hash, or the literal 'oracle')")
        if (rec["status"] == "connected") != (rec["fail_reason"] is None):
            raise ValueError(f"{where}: fail_reason is null exactly when the status is 'connected'")
        for k in ("flow", "ideal"):
            if rec[k] is not None:
                _num(rec[k], f"{where}: {k}")
        if items is not None:
            bad = [i for i in rec["items_spent"] if i not in items]
            if bad:
                raise ValueError(f"{where}: items_spent names unknown items {bad}")
    return recs


def audit_scopes(counters: list[dict]) -> list[str]:
    """Problems found in the daemon's counters: the daemon moved items in a scope this game declares real (not in
    ``virtual_scope``).  Empty list: clean.  Checks every report, so a scope that was real at the end but not before fails too."""
    problems = []
    for rec in counters:
        for scope, d in rec["moved"].items():
            if any(float(v) > 0 for side in d.values() for v in side.values()) and scope not in rec["virtual_scope"]:
                total = sum(float(v) for side in d.values() for v in side.values())
                problems.append(f"t={rec['t']:.0f}s: the daemon moved {total:g} items in scope {scope!r}, which is declared real")
                break
    return problems


def audit_abstractions(counters: list[dict]) -> list[str]:
    """The counters' other keys against the declared ``virtual_scope``: a positive ``other_moves`` count of a key whose abstraction
    (``OTHER_MOVES``) is not declared; ``cheat`` with any positive count (always, it exists for tests); ``cleared`` trees or rocks
    without ``free_clearing`` declared (clearing has no real cost yet).  Empty list: clean."""
    problems = []
    seen: set[str] = set()
    for rec in counters:
        for key, tab in rec["other_moves"].items():
            tot = sum(float(v) for v in tab.values())
            if tot <= 0 or key in seen:
                continue
            seen.add(key)
            abst = OTHER_MOVES[key]
            if abst is None:
                problems.append(f"t={rec['t']:.0f}s: other_moves[{key!r}] is {tot:g}: a cheat in a real game")
            elif abst not in rec["virtual_scope"]:
                problems.append(f"t={rec['t']:.0f}s: other_moves[{key!r}] moved {tot:g} items, an instance of {abst!r}, which is declared real")
        if "cleared" not in seen and sum(float(v) for v in rec["cleared"].values()) > 0 and "free_clearing" not in rec["virtual_scope"]:
            seen.add("cleared")
            problems.append(f"t={rec['t']:.0f}s: trees or rocks were cleared but free_clearing is declared real (clearing has no real cost yet)")
    return problems


def cannot_occur(spec: MacroSpec) -> frozenset[str]:
    """Classes a game of this variant cannot have at all, whatever it declares: a depot (``depot_hauling``), port selection and the
    oracle skill stub need the logistics variant's cells and jobs, and turrets (``ammunition``, ``repairs``, ``battery_planner``,
    ``pole_healing``) need ``defence``.  A move counted in such a flow scope is a finding even when the game declares the class virtual
    (a declaration alone is not an error): otherwise declaring it would hide an ingredient feed mislabelled into it.  Like
    ``min_virtual_scope`` this belongs beside the spec's variant constants.  Sources: docs/LEARNED_LOGISTICS.md section 2.2 (the
    default stage has no depot or cell service), section 2.5 (turrets exist only with ``defence``), section 3.7 (port selection and the
    skill stub are the logistics variant's); ``derive_virtual`` in the executor gives each of them its own condition (a depot, a depot
    service, a job kind, a turret)."""
    out: set[str] = set()
    if spec.logistics is None:
        out |= {"depot_hauling", "port_selection", "oracle_skill_stub"}
    if not spec.defence:
        out |= {"ammunition", "repairs", "battery_planner", "pole_healing"}
    return frozenset(out)


def audit_cannot_occur(spec: MacroSpec, counters: list[dict]) -> list[str]:
    """A positive move in a flow scope the variant cannot have (``cannot_occur``), declared virtual or not."""
    bad = cannot_occur(spec)
    problems, seen = [], set()
    for rec in counters:
        for scope, d in rec["moved"].items():
            tot = sum(float(v) for side in d.values() for v in side.values() if float(v) > 0)
            if scope in bad and tot > 0 and scope not in seen:
                seen.add(scope)
                problems.append(f"t={rec['t']:.0f}s: the daemon moved {tot:g} items in scope {scope!r}, a class a {describe_variant(spec)} game cannot have "
                                f"(declaring it virtual does not excuse a move: a mislabelled feed)")
    return problems


def audit_skill_stub(counters: list[dict], jobs: list[dict] | None) -> list[str]:
    """``oracle_skill_stub`` is declared whenever a job of the game was done by the stub: the jobs record the skill (``skill_hash``, ``"oracle"`` for the
    stub of ``macro_skill.lua``), so the audit CAN know what ``min_virtual_scope`` could not.  The reverse (the stub declared although the jobs ran a
    learned hash, which the mod's ``derive_virtual`` does for any kind with a job skill) claims less realism, not more: ``logi_eval`` warns about it."""
    if not jobs or not counters:
        return []
    n = sum(1 for j in jobs if j["skill_hash"] == "oracle")
    if n and "oracle_skill_stub" not in counters[-1]["virtual_scope"]:
        return [f"{n} job(s) of the game were done by the oracle stub (skill_hash 'oracle') but oracle_skill_stub is not declared virtual: the game claims a learned skill it did not use"]
    return []


def rules_version(tr: "Trace") -> int:
    """The rule set the counters audit applies to this trace: 2 when every snapshot records the game's consumption statistic (``consumed``), else 1 (the recipe
    floor; fuel and fluids unbounded).  Printed by ``audit_trace.py`` and carried in ``logi_eval``'s header so that a result says which rules it passed."""
    good = [tr.start] + [x["after"] for x in tr.steps]
    snaps = [s for s in good if "produced" in s]
    if not (snaps and all(isinstance(s.get("consumed"), dict) for s in snaps)):
        return 1
    return 3 if (tr.meta or {}).get("snapshot_version") == 3 and all(isinstance(s.get("evidence"), dict) for s in good) else 2


# ------------------------------------------------------------------------------------------------ the mod's own log (snapshot version 3)
MODLOG_FORMAT = 10  # 10: the evidence line carries the machines per kind (``kinds``, evidence 8: eleventh review, item 1); 9: the logged text also holds the real builder's own fields of the record (``JOB_EXT_KEYS``, as JSON, the last field: tenth review 10-A4); 8: the job line carries ``rc``, the exact canonical text of the record that ``rh`` hashes (no float is re-rendered by python: the game's "%.14g" is not correctly rounded, so a re-rendering fails on about 1 % of honest job records); 7: the evidence of lua_version 7 (``lost_items``: the items in the output slots and chests of the machines that left); 6: the evidence of lua_version 6 (``lost_fluid``, ``lost_blind``: fluid that left with machines destroyed or taken away, eighth review 8-A1); the first line of the mod's log says which format it is (scripts/macro_log.lua); 2 adds the job_start / job lines (fifth review, A3); 3 the hash of the whole job record; 4 the hash also covers machine_status, job_skill carries window and level (confirmation review of issue 40)
#   (``rh`` of the job line, ``job_canon``) and the job_skill lines (review of issue 40, fix 2)
MODLOG_FORMATS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
JOB_EXT_KEYS = ("planned", "actual", "counts", "steplog", "builder_ticks", "return_walk_ticks", "walk_straight_tiles", "stuck", "steps_done", "steps_planned", "side_steps", "adjust_steps", "unstuck", "unstuck_log", "reactive",
                "stuck_near", "adjust_timeouts")  # the real builder's own fields of a job record (docs/EXECUTOR.md 15; ``skills/jobs.py`` copies them): in the hash from log format 9
JOB_TEXT_TOL = 1e-9  # a number of the record against the number the mod logged in ``rc`` (relative to max(1, |logged|)): the record went through the game's JSON printer (about 15 digits) and the log text has 14, so honest differences are below 1e-13; a forged value hides behind it only if it changes the number by less than 1e-9 of itself (a flow of 0.5 by 5e-10, a time of 5000 s by 5e-6 s, a count by under 1e-9)
MODLOG_MIN_FORMAT = {4: 4, 5: 5, 6: 6, 7: 7, 8: 10}  # the log format a mod writes when its evidence is of this lua_version: evidence of a version above the log's format means the log was relabelled
DIRECT_MEASURED_LUA = 5  # the evidence lua_version from which `direct` is monotone and measured (4: a consumer lost and rebuilt restarted the count): older evidence keeps the flat floor
MODLOG_JOB_TOL_S = 0.05  # a job record's t_start / t_end against the mod's job line (both are tick / 60: the same number)
MODLOG_TICK_TOL = 1.0  # s: an action's game time against the end of the decision before it
_MODLOG_ZERO = "0" * 64


def parse_modlog(text: str) -> tuple[list[dict], list[str]]:
    """The records of the mod's log (``X.modlog.jsonl``) and what is wrong with its CHAIN: every line is ``<sha256 hex> <json>``, the hash being that of the
    previous line's hash and this line's json (the first: 64 zeros), so that a line cannot be dropped, inserted or changed without breaking the lines after
    it.  Parsing stops at the first broken line."""
    import hashlib

    recs: list[dict] = []
    prev = _MODLOG_ZERO
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    for n, line in enumerate(lines, 1):
        h, sep, body = line.partition(" ")
        if not sep or len(h) != 64:
            return recs, [f"the mod's log is broken at line {n}: not '<hash> <json>'"]
        if hashlib.sha256((prev + body).encode("utf-8")).hexdigest() != h:
            return recs, [f"the mod's log is broken at line {n}: its hash does not follow from the line before (a line was dropped, changed or inserted)"]
        try:
            rec = json.loads(body)
        except ValueError:
            return recs, [f"the mod's log is broken at line {n}: not JSON"]
        if not isinstance(rec, dict):
            return recs, [f"the mod's log is broken at line {n}: not an object"]
        recs.append(rec)
        prev = h
    return recs, []


def job_canon(j: dict, machine_status: bool = True, executor: bool = False) -> str:
    """The canonical text of a job record of ``X.jobs.jsonl``: the fields the python side copies unchanged from the mod's raw record, in the order and with the number format
    (``%.14g``) of ``canon_job`` in ``mod/.../macro_skill.lua``.  Its SHA-256 is the ``rh`` of the mod's job line (log format 3; ``machine_status`` is part of it from log format 4)."""
    def n(x) -> str:
        return "%.14g" % float(x)

    sp = ",".join(f"{k}:{n(v)}" for k, v in sorted((j.get("items_spent") or {}).items()))
    an, cl = j.get("anchor") or [0, 0], j.get("clearing") or {}
    return "|".join([n(j["job"]), str(j["kind"]), str(j["status"]), str(j.get("fail_reason") or ""), n(j["t_start"]), n(j["t_end"]), n(j["ticks"]), n(an[0]), n(an[1]),
                     n(j["anchor_dist"]), n(j["store_dist"]), n(j["machines_at_start"]), n(j["walk_ticks"]), n(j["walk_tiles"]), n(j["trips"]), n(j["placements"]), n(j["removed"]),
                     n(j["invalid"]), sp, n(cl.get("trees", 0)), n(cl.get("rocks", 0)), "-" if j.get("flow") is None else n(j["flow"]),
                     "-" if j.get("window_s") is None else n(j["window_s"]), n(j.get("actions") or 0)]
                    + ([",".join(f"{k}:{n(v)}" for k, v in sorted((j.get("machine_status") or {}).items())) or "-"] if machine_status else [])
                    + ([str(j.get("executor") or "-")] if executor else []))  # log format 6 (seventh review 7-A4): the executor of the record is part of what the mod vouches for


def _deep_close(a, b) -> bool:
    """The record's value against the value in the logged JSON: words equal, numbers within ``JOB_TEXT_TOL``, tables key for key; an empty list and an empty table are the same (the game prints an empty table as a list)."""
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return a is b or a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (math.isfinite(a) and math.isfinite(b)):  # eleventh review, 11-A4: the tolerance is scaled by the LOGGED value; an infinity is never close (it was scaled by the record's own value, which passed -Infinity)
            return False
        return a == b or abs(a - b) <= JOB_TEXT_TOL * max(1.0, abs(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_deep_close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_deep_close(x, y) for x, y in zip(a, b))
    if isinstance(a, (list, dict)) and isinstance(b, (list, dict)):
        return not a and not b
    return a == b


def job_text_problem(j: dict, text: str, machine_status: bool = True, executor: bool = True, ext: bool = False) -> str | None:
    """Log format 8: the record ``j`` of ``X.jobs.jsonl`` against ``text``, the canonical text the mod built itself, hashed (``rh``) and logged (``rc``).  Python never re-renders a float to
    match bytes: the text is split into its fields (the order of ``canon_job`` in ``macro_skill.lua``), the words (kind, status, fail_reason, executor, the item and status names) must be equal,
    and every number of the record must lie within ``JOB_TEXT_TOL`` of the number logged.  None when they agree, else what differs."""
    want = 24 + (1 if machine_status else 0) + (1 if executor else 0) + (1 if ext else 0)
    parts = text.split("|", want - 1) if ext else text.split("|")  # (the last field of format 9 is JSON, which may hold a bar)
    if len(parts) != want:
        return f"the logged text has {len(parts)} fields, not the {want} of a job record"

    def close(logged: str, value) -> bool:
        x, y = float(logged), float(value)
        return x == y or abs(x - y) <= JOB_TEXT_TOL * max(1.0, abs(x))

    def table(s: str) -> dict:
        return {} if s in ("", "-") else {k: v for k, v in (p.rsplit(":", 1) for p in s.split(","))}

    def same_table(s: str, d) -> bool:
        a, b = table(s), dict(d or {})
        return set(a) == {str(k) for k in b} and all(close(a[str(k)], v) for k, v in b.items())

    an, cl = j.get("anchor") or [0, 0], j.get("clearing") or {}
    nums = [("job", j["job"]), ("t_start", j["t_start"]), ("t_end", j["t_end"]), ("ticks", j["ticks"]), ("anchor[0]", an[0]), ("anchor[1]", an[1]), ("anchor_dist", j["anchor_dist"]),
            ("store_dist", j["store_dist"]), ("machines_at_start", j["machines_at_start"]), ("walk_ticks", j["walk_ticks"]), ("walk_tiles", j["walk_tiles"]), ("trips", j["trips"]),
            ("placements", j["placements"]), ("removed", j["removed"]), ("invalid", j["invalid"])]
    at = {"job": 0, "t_start": 4, "t_end": 5, "ticks": 6, "anchor[0]": 7, "anchor[1]": 8, "anchor_dist": 9, "store_dist": 10, "machines_at_start": 11, "walk_ticks": 12, "walk_tiles": 13, "trips": 14,
          "placements": 15, "removed": 16, "invalid": 17}
    for name, v in nums:
        if not close(parts[at[name]], v):
            return f"{name} is {v!r}, the mod logged {parts[at[name]]}"
    for pos, name in ((1, "kind"), (2, "status")):
        if parts[pos] != str(j[name]):
            return f"{name} is {j[name]!r}, the mod logged {parts[pos]!r}"
    if parts[3] != str(j.get("fail_reason") or ""):
        return f"fail_reason is {j.get('fail_reason')!r}, the mod logged {parts[3]!r}"
    if not same_table(parts[18], j.get("items_spent")):
        return f"items_spent is {j.get('items_spent')!r}, the mod logged {parts[18]!r}"
    for pos, name, val in ((19, "clearing.trees", cl.get("trees", 0)), (20, "clearing.rocks", cl.get("rocks", 0)), (23, "actions", j.get("actions") or 0)):
        if not close(parts[pos], val):
            return f"{name} is {val!r}, the mod logged {parts[pos]}"
    for pos, name in ((21, "flow"), (22, "window_s")):
        if (parts[pos] == "-") != (j.get(name) is None) or (j.get(name) is not None and not close(parts[pos], j[name])):
            return f"{name} is {j.get(name)!r}, the mod logged {parts[pos]}"
    k = 24
    if machine_status:
        if not same_table(parts[k], j.get("machine_status")):
            return f"machine_status is {j.get('machine_status')!r}, the mod logged {parts[k]!r}"
        k += 1
    if executor and parts[k] != str(j.get("executor") or "-"):
        return f"executor is {j.get('executor')!r}, the mod logged {parts[k]!r}"
    if ext:  # log format 9: the real builder's own fields
        import json as _json
        k += 1
        try:
            logged = {} if parts[k] == "-" else _json.loads(parts[k])
        except ValueError:
            return "the logged builder fields are not JSON"
        if not isinstance(logged, dict):
            return "the logged builder fields are not a table"
        have = {key: j[key] for key in JOB_EXT_KEYS if j.get(key) is not None}
        if set(logged) != set(have):
            return f"the builder fields of the record are {sorted(have)}, the mod logged {sorted(logged)}"
        for key in have:
            if not _deep_close(have[key], logged[key]):
                return f"the builder field {key} is {str(have[key])[:80]}, the mod logged {str(logged[key])[:80]}"
    return None


def modlog_jobs_problems(recs: list[dict], jobs: list[dict], spec: "MacroSpec | None" = None) -> list[str]:
    """The job log (X.jobs.jsonl) against the job lines of the mod's log (fifth review A3; whole record from log format 3): every record of the file is the job, kind, status and
    times the mod logged when that job ended, and began with a job_start line.  The file may hold NO fewer jobs than the log has job lines (tenth review, 10-A2: a record dropped from the file together with its job line is what a cut game looks like; a job that ends after the last collection is a job the final collection reads), never
    more or different ones.  The job records are the python side's copy of what the mod's skill wrote; with the log they are witnessed, without it they are not.

    Log format 3 (review of issue 40, fix 2) covers the WHOLE record: the job line's ``rh`` is the SHA-256 the mod computed of the record's canonical text (``job_canon``: items_spent,
    placements, removed, trips, the walk, the clearing, flow and window, the times), so an edit of any of those fields in the file shows; the ``skill_hash`` the record carries must be the
    one the executor reported for that job (a ``job_skill`` line: the mod does not know it); and ``job_eta`` must be ``flow / ideal`` (clipped to 2) of the record's own flow, with
    ``ideal`` one of the reference rates of the kind's products (``spec``, when given)."""
    starts = {r.get("job"): r for r in recs if r.get("k") == "job_start"}
    lines = [r for r in recs if r.get("k") == "job"]
    out0 = modlog_format_problems(recs)
    skills: dict = {}
    for r in recs:
        if r.get("k") == "job_skill":
            skills.setdefault(r.get("job"), r)
    ver = recs[0].get("v", 0) if recs else 0
    full = bool(recs) and ver >= 3
    out: list[str] = list(out0)
    if len(jobs) < len(lines):
        out.append(f"the job log has {len(jobs)} records but the mod's log has {len(lines)} job lines: records were dropped from the job log")
    if len(jobs) > len(lines):
        out.append(f"the job log has {len(jobs)} records but the mod's log has {len(lines)} job lines: records the mod never logged")
    bad = 0
    detail: list[str] = []
    for n, (j, ln) in enumerate(zip(jobs, lines)):
        try:
            same = (j.get("job") == ln.get("job") and j.get("kind") == ln.get("kind") and j.get("status") == ln.get("status")
                    and abs(float(j.get("t_start")) - float(ln.get("t_start"))) <= MODLOG_JOB_TOL_S and abs(float(j.get("t_end")) - float(ln.get("t_end"))) <= MODLOG_JOB_TOL_S)
        except (TypeError, ValueError):
            same = False
        if not same:
            bad += 1
            if bad <= 3:
                out.append(f"job record {n} ({j.get('kind')} #{j.get('job')}, {j.get('status')}, t={j.get('t_start')}..{j.get('t_end')}) is not what the mod logged "
                           f"({ln.get('kind')} #{ln.get('job')}, {ln.get('status')}, t={ln.get('t_start')}..{ln.get('t_end')})")
            continue
        if not full:
            continue
        why = None
        try:
            sk = skills.get(j.get("job"))
            if ver >= 8:  # the mod logs the text it hashed: the hash is checked over that text, the record against the text (no float is re-rendered)
                rc = ln.get("rc")
                if not isinstance(rc, str) or hashlib.sha256(rc.encode("utf-8")).hexdigest() != ln.get("rh"):
                    why = "the job line of the mod's log carries no text whose hash is its rh"
                else:
                    diff = job_text_problem(j, rc, ext=ver >= 9)
                    if diff:
                        why = f"its content is not the record whose hash the mod logged ({diff})"
            elif hashlib.sha256(job_canon(j, machine_status=ver >= 4, executor=ver >= 6).encode("utf-8")).hexdigest() != ln.get("rh"):
                why = "its content (items_spent, placements, flow, ... ) is not the record whose hash the mod logged (log formats up to 7 hash a text python re-renders with %.14g, which the game prints differently for about 1 % of honest records: docs/LOGI_EVAL.md 5.13)"
            if why:
                pass
            elif ver >= 6 and j.get("job_type") not in (None, "build"):  # the mod writes build jobs only (the python side stamps "build" on every record of the mod, skills/jobs.py): any other type is an edited file (seventh review 7-A4)
                why = f"its job_type {j.get('job_type')!r} is not 'build': the mod logs build jobs only"
            elif sk is None or sk.get("skill_hash") != j.get("skill_hash"):
                why = f"its skill_hash {j.get('skill_hash')!r} is not the one the executor reported to the mod ({None if sk is None else sk.get('skill_hash')!r})"
            elif ver >= 4 and any(sk.get(key) is None or abs(float(sk[key]) - float(j[key])) > 1e-9 for key in ("window", "level")):
                why = f"its window {j.get('window')!r} / level {j.get('level')!r} are not the ones the executor reported to the mod ({sk.get('window')!r} / {sk.get('level')!r})"
            else:
                fl, ideal, eta = j.get("flow"), j.get("ideal"), j.get("job_eta")
                want = None if (fl is None or not ideal or float(ideal) <= 0) else min(2.0, max(0.0, float(fl) / float(ideal)))
                if (eta is None) != (want is None) or (eta is not None and abs(float(eta) - want) > 1e-6):
                    why = f"its job_eta {eta!r} is not flow / ideal ({want!r})"
                elif spec is not None and fl is not None and ideal is not None:
                    from .skills.jobs import ideal_flow

                    k = spec.kind_index[j["kind"]]
                    ok = [0.0] + [ideal_flow(spec, j["kind"], spec.items[i]) for i in range(spec.n_items) if float(spec.kind_out[k, i]) > 0]
                    if not any(abs(float(ideal) - x) <= 1e-6 * max(1.0, x) for x in ok):
                        why = f"its ideal rate {ideal!r} is not the reference rate of any product of {j['kind']}"
        except (KeyError, TypeError, ValueError) as e:
            why = f"it is not a complete job record ({type(e).__name__}: {e})"
        if why:
            bad += 1
            if len(detail) < 3:
                detail.append(f"job record {n} ({j.get('kind')} #{j.get('job')}): {why}")
    out += detail
    if bad > 3:
        out.append(f"... {bad} job records in all differ from the mod's log")
    for ln, j in zip(lines[:len(jobs)], jobs):
        st = starts.get(ln.get("job"))
        if st is None:
            out.append(f"the mod's log has the end of job #{ln.get('job')} but not its start")
            break
        if st.get("kind") != ln.get("kind"):
            out.append(f"the mod's log starts job #{ln.get('job')} as {st.get('kind')!r} but ends it as {ln.get('kind')!r}")
            break
        try:
            late = bool(st.get("late")) and j.get("executor") == "e3"  # only the real builder's starts are written at the end (macro_skill.lua finish)
            if not late and (float(st["t"]) > float(ln["t_start"]) + MODLOG_JOB_TOL_S or float(st["t"]) > float(ln["t_end"]) + MODLOG_JOB_TOL_S):
                out.append(f"the mod's log starts job #{ln.get('job')} at t={float(st['t']):.2f}s, after the job's start t={float(ln['t_start']):.2f}s (a start written after the start or the end of a skill job)")
                break
        except (KeyError, TypeError, ValueError):
            out.append(f"the mod's log has a start line of job #{ln.get('job')} without a time")
            break
    return out


def modlog_format_problems(recs: list[dict]) -> list[str]:
    """The log's FORMAT label against what the log holds (confirmation review 2 of issue 40, fix 3): a job line with ``rh`` (the hash of the whole record) cannot be of a format below 3, and
    evidence of lua_version L is written by a mod whose log format is at least ``MODLOG_MIN_FORMAT[L]``: a log relabelled to an older format to drop the checks of the newer one is refused."""
    if not recs:
        return []
    v = recs[0].get("v", 0)
    out = []
    if v < 8 and any(r.get("k") == "job" and "rc" in r for r in recs):
        out.append(f"the mod's log is labelled format {v} but its job lines carry rc, the text the record's hash covers (format 8): a log relabelled to an older format")
    if v >= 8 and any(r.get("k") == "job" and not isinstance(r.get("rc"), str) for r in recs):
        out.append(f"the mod's log is labelled format {v} but a job line carries no rc (the text its hash covers, which a log of format 8 has on every job line): the line was edited or the format relabelled")
    if v < 3 and any(r.get("k") == "job" and "rh" in r for r in recs):
        out.append(f"the mod's log is labelled format {v} but its job lines carry rh, the hash of the whole job record (format 3): a log relabelled to an older format")
    for r in recs:
        if r.get("k") == "evidence" and MODLOG_MIN_FORMAT.get(r.get("lua_version"), 0) > v:
            out.append(f"the mod's log is labelled format {v} but holds evidence of lua_version {r.get('lua_version')}, which a mod of log format {MODLOG_MIN_FORMAT[r['lua_version']]} writes: a log relabelled to an older format")
            break
    return out


def modlog_late_starts(recs: list[dict]) -> int:
    """How many job_start lines were written when their job ended (the real builder's: ``late``): they are not evidence of when the job started."""
    return sum(1 for r in recs if r.get("k") == "job_start" and r.get("late"))


def jobs_witness(tr: "Trace", jobs: list[dict] | None, modlog: str | None, spec: "MacroSpec | None" = None) -> tuple[bool, str]:
    """Is the job log independently witnessed?  -> (witnessed, why).  Only a REAL game whose mod log is of format 2, intact, and agrees with the job log is: the
    job records then are what the mod's skill logged.  A simulator trace's job log is written by the same Python process as the trace and the counters, so it
    witnesses nothing (docs/LOGI_EVAL.md 5.6, fifth review A3: a job log with one cell per valid BUILD in a simulator trace lowered the virtual share from 0.937 to
    0.106 with no edit to the trace).  A real game without job lines (a game of before format 2, or without a mod log) is 'not independently witnessed' and keeps
    the credit it had: the residual covers it."""
    if jobs is None:
        return False, "there is no job log"
    if tr.backend != "real":
        return False, f"the trace is of the {tr.backend!r} backend: its job log is written by the process that wrote the trace, not witnessed by the mod"
    if modlog is None:
        return False, "no mod log: the job log is not independently witnessed"
    recs, problems = parse_modlog(modlog)
    if problems or not recs or recs[0].get("v", 0) < 2:
        return False, "the mod's log has no job lines (format 1 or unreadable): the job log is not independently witnessed"
    if modlog_jobs_problems(recs, jobs, spec):
        return False, "the job log disagrees with the mod's log"
    late = modlog_late_starts(recs)
    v = recs[0].get("v", 0)
    return True, (f"{late} job starts were logged at the end of the job (the real builder's): not evidence of when it started; " if late else "") + (f"every job record is the whole record the mod logged (format {v}: the hash covers the record's counts, walk, clearing, flow, window_s and machine_status); the skill_hash, window and level are ASSERTED BY THE EXECUTOR (job_skill line), not measured by the mod; the real builder's extra fields (planned, actual, steplog, ...) " + ("are covered (format 9)" if v >= 9 else "are NOT covered below format 9") if v >= 4
                  else "every job record is the record the mod logged (format 3: the hash covers the record's counts, walk, clearing, flow and window_s, NOT machine_status; the skill_hash is asserted by the executor, window and level are not covered)" if v >= 3
                  else "every job record is a job the mod logged (format 2: kind, status and times only)")


def audit_modlog(spec: MacroSpec, tr: "Trace", text: str, jobs: list[dict] | None = None, final: bool = False) -> list[str]:
    """The trace against the mod's own log of the game (docs/LOGI_EVAL.md 5.6): the chain is intact, the format is known, the mod ran exactly the trace's decisions
    (count, order, verb and argument, and the game time each began at), every snapshot's evidence is the block the mod logged AT THAT SNAPSHOT'S TIME (within
    ``MODLOG_TICK_TOL``; the blocks are taken in the order they were logged, so evidence swapped between snapshots, or one block repeated, is refused), and the
    log has no line of kind ``op`` (a state-changing op outside the protocol: macro_cheat, macro_test_kill_cell, macro_profile) or ``console`` (a console command
    other than the bridge's own /rl).  With ``jobs`` (the records of X.jobs.jsonl) and a log of format 2 every job record must be a job the mod logged (``job_start`` / ``job`` lines: kind, status, times);
    the file may hold fewer jobs than the log, never more or different ones (fifth review, A3).  "Consistent with the mod's unsigned log": this defeats an executor on the Python side that misreports; it does not
    defeat someone who edits both files and recomputes the chain, runs a modified mod, or whose process edits the log before it is collected (section 5.6)."""
    recs, problems = parse_modlog(text)
    if problems:
        return problems
    if not recs or recs[0].get("k") != "start":
        return ["the mod's log has no start line"]
    if recs[0].get("v") not in MODLOG_FORMATS:
        return [f"the mod's log is of format {recs[0].get('v')!r}; this reader knows formats {MODLOG_FORMATS}"]
    acts = [r for r in recs if r.get("k") == "action"]
    evs = [r for r in recs if r.get("k") == "evidence"]
    other = [r.get("k") for r in recs[1:] if r.get("k") not in ("action", "evidence", "op", "console") + ((("job_start", "job") if recs[0].get("v") >= 2 else ()) + (("job_skill",) if recs[0].get("v") >= 3 else ()) + (("end",) if recs[0].get("v") >= 6 else ()))]
    if recs[0].get("v") >= 6:  # seventh review 7-A5: a game's log of format 6 ends with the mod's `end` line, which counts the lines before it; ``final`` (a finished game's log: the audit of the counters) demands it
        ends_ = [r for r in recs if r.get("k") == "end"]
        if ends_ and (len(ends_) > 1 or recs[-1].get("k") != "end" or recs[-1].get("n") != len(recs) - 1):
            problems.append("the mod's log has an end line that is not the last line or does not count the lines before it: lines were added or dropped")
        elif final and not ends_:
            problems.append("the mod's log has no end line (format 6 logs end with one when the game ends): it is a prefix of a longer log, or its last lines were dropped")
    if other:
        problems.append(f"the mod's log has a line of kind {other[0]!r}, which this reader does not know")
    outside = [r for r in recs[1:] if r.get("k") in ("op", "console")]
    for r in outside[:3]:
        what = (f"the state-changing op {r.get('op')!r}" if r.get("k") == "op" else f"the console command /{r.get('command')} {str(r.get('parameters', ''))[:60]!r}")
        problems.append(f"the mod's log has {what} at t={float(r.get('t', 0.0)):.1f}s (tick {r.get('tick')}): something outside the executor's protocol ran in this game")
    if len(outside) > 3:
        problems.append(f"... {len(outside)} such lines in all (state-changing ops and console commands outside the protocol)")
    if jobs is not None and recs[0].get("v") >= 2:
        problems += modlog_jobs_problems(recs, jobs, spec)
    else:
        problems += modlog_format_problems(recs)
    if len(acts) != len(tr.steps):
        problems.append(f"the mod ran {len(acts)} actions but the trace has {len(tr.steps)} decisions")
    desc = {spec.decode_action(a): spec.describe_action(a) for a in range(spec.n_actions)}
    waited = spec.describe_action(spec.A_WAIT)
    ends = [float(tr.start["t"])] + [float(s["after"]["t"]) for s in tr.steps]
    bad = 0
    for i, (a, st) in enumerate(zip(acts, tr.steps)):
        asked = desc.get((a.get("v"), a.get("arg")))
        want = st["action"] if st.get("valid", True) else waited  # an invalid action never reaches the game: the env waits instead
        if asked != want:
            bad += 1
            if bad <= 3:
                problems.append(f"decision {i}: the trace says {want!r} but the mod was asked to run {asked if asked is not None else (a.get('v'), a.get('arg'))!r}")
        elif abs(float(a.get("t", 0.0)) - ends[i]) > MODLOG_TICK_TOL:
            bad += 1
            if bad <= 3:
                problems.append(f"decision {i}: the mod began it at t={float(a.get('t', 0.0)):.1f}s, the trace's decision before it ended at t={ends[i]:.1f}s")
    if bad > 3:
        problems.append(f"... {bad} decisions in all differ between the trace and the mod's log")
    blocks: list[dict] = []
    for r in evs:
        if r.get("lua_version") not in EVIDENCE_LUA_VERSIONS:
            return problems + [f"the mod's log has evidence of lua_version {r.get('lua_version')!r}; this reader knows {EVIDENCE_LUA_VERSIONS}"]
        try:
            blk = _evidence_block(r)
        except (TypeError, ValueError):
            return problems + ["the mod's log has an evidence line that is not numbers"]
        blocks.append(blk)
    for a, b in zip(blocks, blocks[1:]):
        if float(b["t"]) < float(a["t"]) - MODLOG_TICK_TOL:
            problems.append(f"the evidence blocks of the mod's log are not in time order (a block of t={float(b['t']):.1f}s comes after one of t={float(a['t']):.1f}s)")
            break
    miss = 0
    sum_bad: list[int] = []
    ptr = 0  # the next snapshot's block is looked for from the block the last one matched: the blocks come in time order
    for n, s in enumerate([tr.start] + [x["after"] for x in tr.steps]):
        ev = s.get("evidence")
        if ev is None:
            continue
        st = float(s["t"])
        hit = None
        for j in range(ptr, len(blocks)):
            bt = float(blocks[j]["t"])
            if bt > st + MODLOG_TICK_TOL:
                break
            if abs(bt - st) <= MODLOG_TICK_TOL and blocks[j] == ev:
                hit = j
                break
        if hit is not None:
            ptr = hit
            problems += _kinds_sum_problem(n, s, evs[hit], sum_bad)
            continue
        miss += 1
        if miss <= 3:
            near = [b for b in blocks if abs(float(b["t"]) - st) <= MODLOG_TICK_TOL]
            if ev in blocks:
                why = "it is a block the mod logged, but not at this snapshot's time or not in order"
            else:
                why = "it is not what the mod logged at that time" + ("" if near else " (the mod logged none then)")
            problems.append(f"snapshot {n} (t={st:.1f}s): the evidence in the trace (t={ev.get('t')}): {why}")
    if miss > 3:
        problems.append(f"... {miss} snapshots in all carry evidence the mod's log does not have")
    if len(sum_bad) > 3:
        problems.append(f"... {len(sum_bad)} snapshots in all have per-kind machine counts that are not the count the mod logged")
    return problems


def _kinds_sum_problem(n: int, s: dict, rec: dict, bad: list[int]) -> list[str]:
    """A snapshot's per-kind machine counts (``machines``, the trace's own and unwitnessed) must add up to the registry's machine count the mod LOGGED at that time (``rec["machines"]``, a line of the hash-chained
    log): counts moved between kinds or zeroed to enlarge the machines that "left the game" are a finding (eleventh review, item 1).  From evidence 8 the log also holds the count per kind (``kinds``), and each must equal."""
    out: list[str] = []
    ms = s.get("machines")
    if not isinstance(ms, dict):
        return out
    logged = rec.get("machines")
    if isinstance(logged, (int, float)) and not isinstance(logged, bool):
        if abs(sum(float(v) for v in ms.values()) - float(logged)) >= 0.5:
            bad.append(n)
            if len(bad) <= 3:
                out.append(f"snapshot {n} (t={float(s['t']):.1f}s): its machines per kind add up to {sum(float(v) for v in ms.values()):g}, the mod logged {float(logged):g} machines then")
    if int(rec.get("lua_version", 0)) >= 8:
        ks = rec.get("kinds")
        if not isinstance(ks, dict) or any(abs(float(ks.get(k, 0.0)) - float(v)) >= 0.5 for k, v in ms.items()) or any(k not in ms and float(v) >= 0.5 for k, v in ks.items()):
            bad.append(n)
            if len(bad) <= 3:
                out.append(f"snapshot {n} (t={float(s['t']):.1f}s): its machines per kind are not what the mod logged per kind")
    return out


def modlog_downgrade(tr: "Trace", modlog: str) -> list[str]:
    """A trace that audits as version 2 (no evidence in its snapshots) but has a mod log WITH evidence lines is a version 3 game whose evidence was deleted and whose stamp was set
    to 2 (review of issue 40, fix 4: such a trace audited exit 0 under the weaker rules, with the log that shows the evidence sitting beside it).  A finding, not a downgrade."""
    recs, problems = parse_modlog(modlog)
    n = sum(1 for r in recs if r.get("k") == "evidence")
    if problems or not n:
        return []
    return [f"the trace is of snapshot version {rules_version(tr)} (stamp {(tr.meta or {}).get('snapshot_version')!r}) but the mod's log of this game has {n} evidence lines: a version 3 game whose evidence was removed from the trace and whose stamp was lowered"]


def evidence_log_consistent(spec: MacroSpec, tr: "Trace", modlog: str | None, jobs: list[dict] | None = None) -> bool:
    """True when the trace is of version 3 and the mod's log of it exists and agrees (``audit_modlog``): the evidence is "consistent with the mod's unsigned log".
    That is a statement about two files, not a proof that either is genuine (docs/LOGI_EVAL.md 5.6, "what the log rests on").  A version 3 trace without
    the log has evidence that is not log-consistent."""
    # eighth review, 8-A4: the job log (``jobs``) is given to audit_modlog as ``audit_counters`` gives it, so that the two say the same
    return rules_version(tr) >= 3 and modlog is not None and not audit_modlog(spec, tr, modlog, jobs, True)


def _log_machines(text: str | None) -> dict[float, float] | None:
    """The registry's machine count of every evidence line of the mod's log, by the game time of the line (rounded to 0.01 s: the snapshot's ``evidence.t``); None without a readable log."""
    if not text:
        return None
    recs, problems = parse_modlog(text)
    if problems:
        return None
    return {round(float(r["t"]), 2): float(r["machines"]) for r in recs if r.get("k") == "evidence" and "machines" in r and "t" in r}


def audit_counters(spec: MacroSpec, tr: "Trace", counters: list[dict], step: str | None = None, *, jobs: list[dict] | None = None,
                   final_forced: bool = False, final_marked: bool = False, modlog: str | None = None, direct_trusted: bool | None = None, log_machines: dict[float, float] | None = None, allow_old_losses: bool = False, notes: list[str] | None = None, **kw) -> list[str]:
    """Every audit of a counters file, in one place (``scripts/audit_trace.py`` and LOGI-EVAL's audit status use it): moves in a scope
    declared real, the other keys against the declared abstractions, the minimum ``virtual_scope`` of the variant, the ``real_moves`` against the
    cells of the game (``audit_real_moves``), and the coverage of the game with the agreement against the trace's statistics, which includes the
    conservation of what machines consumed and produced against what the daemon moved (``audit_coverage``).  ``step`` is the executor step the
    game ran at (``min_virtual_scope``; None: the old rule keyed on the spec); ``caps_off`` and ``no_repairs`` go to it.  ``jobs`` are the validated
    records of ``X.jobs.jsonl`` (None: there is no such file, so no cell is known to have stood).  A **simulator** trace's job log is no witness of a cell (the process that wrote the trace wrote it): the cell credit of the coverage and ``real_moves`` rules is then
    as if there were no job log (fifth review, A3); ``modlog`` (format 2) compares the records with the mod's job lines.  ``final_forced``: the game is of a version whose
    backend always forces a counters report at the end (``final_report_is_forced``): the last report must then lie within ``FINAL_REPORT_GAP_S`` of
    the end of the game.  ``final_marked``: the game's final-report marker exists (``load_final_report_marker``): the marker explains why the counters end
    early, so no rule is made of how far before the end the last report lies (the verdict of such a game is UNAUDITED, never a pass: the callers say so)."""
    bad = cannot_occur(spec)
    cells = jobs if (jobs is None or tr.backend == "real") else None  # fifth review, A3: a simulator trace's job log is no witness of a cell that stood (the process that wrote the trace wrote it): no capacity, no real_moves
    # a class the variant cannot have is audited by its own rule, declared or not: take it out of the scope rule (no double report)
    declared_plus = [{**r, "virtual_scope": list(r["virtual_scope"]) + sorted(bad)} for r in counters]
    ml = audit_modlog(spec, tr, modlog, jobs, True) if modlog is not None and rules_version(tr) >= 3 else None
    trusted = (ml == []) if direct_trusted is None else direct_trusted  # the measured direct passing is used only when the evidence is log-consistent
    nolog: list[str] = []
    if direct_trusted is None and rules_version(tr) >= 3:  # seventh review, decision 4: a version 3 trace was recorded by a mod that writes the log (the evidence is in it)
        if modlog is None:
            nolog.append("the trace is of snapshot version 3 (the mod's evidence is in it, so the game was recorded with the mod's log on) but the log of the game (X.modlog.jsonl) is missing: a deleted log is a finding, "
                         "not a way to the fluid rules of master (a trace recorded with the log off carries no evidence and is of version 2)")
        if (tr.meta or {}).get("record_log") is False:
            nolog.append("the header says record_log was off, but the snapshots carry the mod's evidence, which the mod writes only with the log on: the header was edited")
    return (audit_scopes(declared_plus) + audit_cannot_occur(spec, counters) + audit_abstractions(counters)
            + audit_virtual_scope(spec, counters[-1]["virtual_scope"], step, **kw) + audit_skill_stub(counters, jobs) + audit_real_moves(spec, counters, cells)
            + audit_jobs_vs_trace(spec, tr, jobs) + audit_snapshot_counts(spec, tr)
            + audit_coverage(spec, tr, counters, jobs=cells, final_forced=final_forced, final_marked=final_marked, direct_trusted=trusted, log_machines=log_machines if log_machines is not None else (_log_machines(modlog) if trusted else None), allow_old_losses=allow_old_losses, notes=notes)
            + (ml or []) + nolog
            + (modlog_downgrade(tr, modlog) if modlog is not None and rules_version(tr) < 3 else []))


# ------------------------------------------------------------------------------------------------ coverage of the game
COVER_GAP_S = 600.0       # reports at most this far apart (and the last one this close to the trace end): section 5.1, "every 10 game minutes"
PRODUCED_UPPER = 0.10     # path.produced may exceed the trace's production statistics by at most this share ...
PRODUCED_LOWER = 0.98     # ... and at least this share of what the statistics leave to the machines (statistic minus hand crafts and MINE yields; items no machine makes are exempt)
COUNT_ABS = 100.0         # absolute slack in items (statistics are sampled at step boundaries, the report at its own time)
REMOVED_MARGIN_V3 = 0.98  # version 3: the same floor, with the output slots measured instead of bounded by stack sizes, so the share the daemon may leave out shrinks from 5 % to 2 %.  Genuine version 3 games pass up to 1.00 and the tightest (8 h) fails at 1.005, so 0.98 keeps 2 % of headroom (0.99 kept 1 %: docs/LOGI_EVAL.md 5.6)
FLUID_FLOOR = 0.98  # fluids: the same share as the solids' consumption floor (fifth review, A1).  With no pipe built by the executor, every unit of a fluid that a machine consumed
#                     (the statistic) arrived in its box by a counted move, so ``daemon_inserted`` is at least this share of the consumption statistic, and every unit that machines made left
#                     them by a counted move or still sits in a box, so ``daemon_removed`` is at least this share of the production statistic less what the boxes hold
FLUID_LINKS_TRUSTED = False  # the audit does NOT use the mod's measured ``links`` (lua_version 3) yet: a live probe (fifth review, A1) found that ``get_fluid_segment_id`` / ``has_fluid_segment`` give no
#                     segment for the fluid boxes of crafting machines, with pipes around them or not, so a machine-to-machine join is not seen and an empty ``links`` would refuse a game whose machines
#                     passed a fluid on directly.  The links are recorded and the code that uses them is tested (the tests switch this on); it goes on when a live game shows a join
FLUID_FLOOR_UNMEASURED = 0.25  # fluids whose direct passing between machines is NOT measured (evidence version 2 or none, a fluid that machines other than pumpjacks make): the least share of the
#                     consumption statistic the daemon put in, and of the production statistic (less the boxes) it took out.  The genuine game that passed a fluid on directly the most (real_polecap_1203_oilf_s3_s7026,
#                     sulfuric acid) had 0.40 and 0.50; every genuine game of the corpus is above (docs/LOGI_EVAL.md 5.6, the table of shares).  A forger can still hide the rest: 75 % of a fluid's moves
REMOVED_MARGIN = 0.95     # path.daemon_removed of a machine-made item is at least this share of what the machines made that neither the character nor a real cell took out, minus what they can hold in their output slots
REMOVED_LOWER = 0.75      # the same share when the slots cannot be sized (a trace without machine counts): then of everything made that neither of them took out
CONSERVATION_UPPER = 0.03  # path.consumed of a solid item is at most (1 + this) x (what the daemon put in + what real cells could have delivered) + the hand's use + 100.  Machines
#                            can only consume what was delivered to them (no productivity bonus acts on consumption), so this is sampling slack only: it was 0.10 (the productivity
#                            allowance of the production rules, misapplied).  All 37 genuine counters traces we hold pass at 0.0, 0.02 and 0.03; the next step down from 0.10 that keeps
#                            a margin is 0.03 (the review's 120 games are not at hand: a game of theirs that needs more shows up as a finding at the first report that does)
CONSUMED_LOWER = 0.9      # path.consumed of an ingredient is at least this share of what the machine production of the items made from it needs (recipes: the spec's kind_in / kind_out), allowing for productivity
FINAL_REPORT_GAP_S = 1.0  # a game whose backend forces the last report (``final_report_is_forced``): that report lies at most this far before the end of the game
CONSUMED_STAT_LOWER = PRODUCED_LOWER  # snapshot version 2: path.consumed is at least this share of the game's own consumption statistic (burnt fuel and fluids included), -100
# Fluids (snapshot version 2).  Adjacent machines whose fluid connections join pass a fluid on directly (the genuine game ``real_polecap_1203_oilf_s3_s7026``: sulfuric acid, the
# daemon put in 0.40 and took out 0.50 of the flow, and the next-lowest share over the co-owner's 120 games is 0.82), so NO fixed share of a fluid's flow must be counted:
# the rule is the BALANCE (what machines made and the daemon did not take out is what machines consumed without the daemon, within what the fluid boxes hold) and a
# cap on the directly passed amount that the machine pairs could carry (``_direct_cap``).  What only the balance leaves a forger: see docs/LOGI_EVAL.md 5.1, "fluids".
STAT_SLACK = 0.25   # the snapshot statistics are rounded to 0.1 items: a cumulative statistic may look this much lower than the one before it
AUDIT_REVISION = 2  # the revision of the counters audit (the rule set of snapshot version 2 as of the fourth review's fixes); printed with the result next to the snapshot version


def _direct_cap(spec: MacroSpec, kind_names: list[str], mach_max: dict[str, float], ii: int, t: float) -> float | None:
    """The most of fluid ``ii`` that machines could have passed to each other directly by game time ``t``: the least of what the machine kinds that make it could have
    made and what the kinds that use it could have taken at their rates (the spec's ``kind_rate`` x ``kind_out`` / ``kind_in``, the machines standing at any time up to
    the report).  None when no machine kind makes it or none uses it (a fluid from a pump, burnt as steam): the pair cannot be named."""
    ks = range(len(kind_names))
    makers = [k for k in ks if float(spec.kind_out[k, ii]) > 0]
    users = [k for k in ks if float(spec.kind_in[k, ii]) > 0]
    if not makers or not users:
        return None
    cap = lambda group, tab: sum(mach_max.get(kind_names[k], 0.0) * float(spec.kind_rate[k]) * float(tab[k, ii]) for k in group) * max(t, 0.0)
    return min(cap(makers, spec.kind_out), cap(users, spec.kind_in))


# The RESIDUAL of the audit's virtual share: how far below its true value a forger at the rules' minimum can push a game's reported virtual share, by game length.  Measured
# (docs/LOGI_EVAL.md 5.1, the table of the fourth review's fixes) on our five genuine version-2 games and the simulator's games: 0.22 to 0.40 at 1 h (the `inserters` games, whose cells'
# capacity is about the whole flow of a short game, are the high end), 0.21 at 4.6 h, 0.15 to 0.23 at 8 h.  The co-owner measured up to 0.32 over his 120 games with master's rules; the table
# does not shrink after 6 h until that is re-measured on games of 10 h and more.  ``logi_compare`` reads it: a difference of two games' virtual share below it is no evidence.
RESIDUAL_VIRTUAL_SHARE = ((1.5, 0.45), (6.0, 0.30), (float("inf"), 0.30))  # (game hours up to, residual)


# Version 3 (the mod measured the output slots, the fluid boxes and what the cells moved), measured on the genuine version 3 games of docs/LOGI_EVAL.md 5.6: gaps 0.16 to 0.18 at
# 1 h (and 0.18 at 0.4 h), 0.19 to 0.20 at 8 h; each class is the worst measured gap plus 0.05 to 0.07 (the margin the version 2 table kept).
RESIDUAL_VIRTUAL_SHARE_V3 = ((1.5, 0.25), (6.0, 0.25), (float("inf"), 0.25))  # PLACEHOLDER: replaced by the measurement against a forger who cannot touch the mod's log


def residual_virtual_share(hours: float, version: int = 2, log_consistent: bool = False, out_of_process: bool = False) -> float:
    """The residual for a game of ``hours`` game hours: ``RESIDUAL_VIRTUAL_SHARE_V3`` for a version 3 game whose evidence is log-consistent
    (``evidence_log_consistent``) AND whose log was collected by a process other than the recorder's (``out_of_process``: the 0.25 rests on the recorder's process not
    being able to touch the log, docs/LOGI_EVAL.md 5.6, "what the log rests on"), the version 2 table (``RESIDUAL_VIRTUAL_SHARE``) for every other game.  Nothing
    sets ``out_of_process`` today, so today every game takes the version 2 table."""
    return next(g for h, g in (RESIDUAL_VIRTUAL_SHARE_V3 if version >= 3 and log_consistent and out_of_process else RESIDUAL_VIRTUAL_SHARE) if hours <= h)


MEASURED_MAX_HOURS = 8.1  # the longest genuine game of snapshot version 1 or 2 the residual was measured on (8.01 h); the co-owner's 10.8 h game under master's rules reached 0.32, above the 0.30 of the longer classes
MEASURED_MAX_HOURS_V3 = 13.5  # version 3: the 13.48 h game (``mf8_20h_A``, the rocket launched) measured with the three forgers after the fifth review's rules: 0.148 (the rules' minimum), 0.218 (evidence at the bounds), below the 0.30 of the long classes


def measured_max_hours(version: int = 2) -> float:
    """The longest game (hours) the residual of the virtual share was measured on for a game of this snapshot version: a longer game's threshold is a guess, not a guard."""
    return MEASURED_MAX_HOURS_V3 if version >= 3 else MEASURED_MAX_HOURS


def check_content_stamp(tr: "Trace") -> None:
    """The snapshot version is decided by what the trace CONTAINS as well as by its stamp (fifth review, A4: deleting ``snapshot_version`` and ``audit_revision`` from the header
    while keeping the ``consumed`` tables skipped the statistics check and printed "snapshot version 2" all the same).  A trace whose snapshots carry the game's consumption
    statistic (version 2) or the mod's evidence (version 3) under a stamp that is missing or lower is REFUSED (ValueError, exit 2): the stamp was removed or the content was
    added.  A trace with no such content is version 1 whatever else it carries; its stamp is not the question here (``check_stamp``, ``audit_coverage``)."""
    meta = tr.meta or {}
    stamp = meta.get("snapshot_version")
    stamp = stamp if isinstance(stamp, int) and not isinstance(stamp, bool) else 1
    snaps = [tr.start] + [x["after"] for x in tr.steps]
    has_stat = any(isinstance(s.get("consumed"), dict) for s in snaps)
    has_ev = any(isinstance(s.get("evidence"), dict) for s in snaps)
    if has_ev and stamp < 3:
        raise ValueError(f"the snapshots carry the mod's evidence (snapshot version 3 content) but the header says snapshot_version {meta.get('snapshot_version')!r}: the stamp was removed or lowered")
    if has_stat and stamp < 2:
        raise ValueError(f"the snapshots carry the game's consumption statistic (snapshot version 2 content) but the header says snapshot_version {meta.get('snapshot_version')!r}: the stamp was removed or lowered "
                         "(the version-1 rules would skip the statistics check)")


def check_trace_numbers(tr: "Trace") -> None:
    """The numbers of the snapshots must be numbers: ``t``, and every entry of ``stock``, ``produced``, ``consumed`` and ``machines``, a finite non-negative number
    (``json`` reads NaN and Infinity; they compare false with everything, so a NaN in a statistic passed every bound and then ended an audit in a traceback).  A
    snapshot whose ``produced`` or ``consumed`` is not a table is NOT raised here: ``audit_coverage`` reports it (a version-2 stamp without the table is a finding).
    A ValueError is a REFUSED trace (exit 2) in every reader.  The header's ``real_builder`` and ``audit_revision`` are read here too, so a value of the wrong kind is refused."""
    real_builder_setting(tr.meta)
    trace_audit_revision(tr)
    check_content_stamp(tr)
    for n, s in enumerate([tr.start] + [x["after"] for x in tr.steps]):
        where = "the start snapshot" if n == 0 else f"the snapshot after decision {n - 1}"
        t = s.get("t")
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0:
            raise ValueError(f"{where}: t must be a finite number of seconds, not {t!r}")
        ev = s.get("evidence")
        if ev is not None:
            if not isinstance(ev, dict) or isinstance(ev.get("lua_version"), bool) or not isinstance(ev.get("lua_version"), int):
                raise ValueError(f"{where}: evidence must be a table with the integer lua_version the mod tagged it with, not {ev!r}")
            if ev["lua_version"] not in EVIDENCE_LUA_VERSIONS:
                raise ValueError(f"{where}: evidence of lua_version {ev['lua_version']}, but this reader knows only the format of lua_version {' and '.join(map(str, EVIDENCE_LUA_VERSIONS))}: "
                                 "the mod that played this game reports another format (a trace of an older or newer mod is not audited with these rules)")
            for key in ("held", "held_fluid", "real", "real_in", "real_out"):
                if not isinstance(ev.get(key), dict):
                    raise ValueError(f"{where}: evidence.{key} must be a table of item names to numbers, not {ev.get(key)!r}")
                for it, v in ev[key].items():
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                        raise ValueError(f"{where}: evidence.{key}[{it!r}] must be a finite non-negative number, not {v!r}")
            if ev["lua_version"] == 3:
                try:
                    _norm_links(ev.get("links"))
                except ValueError as e:
                    raise ValueError(f"{where}: {e}") from None
            if ev["lua_version"] >= 4:
                dd, du = ev.get("direct"), ev.get("direct_unmeasured")
                if not isinstance(dd, dict) or not isinstance(du, list) or not all(isinstance(f, str) for f in du):
                    raise ValueError(f"{where}: evidence.direct must be a table of fluid names to numbers and evidence.direct_unmeasured a list of fluid names, not {dd!r} / {du!r}")
                for f, v in dd.items():
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                        raise ValueError(f"{where}: evidence.direct[{f!r}] must be a finite non-negative number, not {v!r}")
            if ev["lua_version"] >= 6:
                for key in ("lost_fluid", "lost_blind") + (("lost_items",) if ev["lua_version"] >= 7 else ()):
                    if not isinstance(ev.get(key), dict):
                        raise ValueError(f"{where}: evidence.{key} must be a table of names to numbers (lua_version 6), not {ev.get(key)!r}")
                    for f, v in ev[key].items():
                        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                            raise ValueError(f"{where}: evidence.{key}[{f!r}] must be a finite non-negative number, not {v!r}")
        for key in ("stock", "produced", "consumed", "machines"):
            if key not in s:
                continue
            tab = s[key]
            if not isinstance(tab, dict):
                if key in ("produced", "consumed"):
                    continue
                raise ValueError(f"{where}: {key} must be a table of item or kind names to numbers, not {tab!r}")
            for it, v in tab.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                    raise ValueError(f"{where}: {key}[{it!r}] must be a finite non-negative number, not {v!r}")


def audit_statistics(spec: MacroSpec, tr: "Trace", snaps: list[dict], counters: list[dict] | None = None) -> list[str]:
    """Snapshot version 2: the trace's own statistics must be consistent with each other (``snaps``: the good snapshots in time order, each with ``produced`` and
    ``consumed`` tables of finite numbers: ``check_trace_numbers``).  A forger who empties or lowers the ``consumed`` tables lowers the floor the counters are held to;
    these rules do not need the counters at all:

    * both statistics are cumulative: no item's figure falls from one snapshot to the next (``STAT_SLACK``: they are rounded to 0.1);
    * consumption implies production: an item's ``consumed`` is at most its start stock + ``produced`` x 1.10 + 100 (what was consumed was had or made);
    * production implies consumption, through the recipes: what the machines' products need (the spec's ``kind_in`` / ``kind_out``, the kind that needs the least
      when several make an item) less what the character made or mined (the actions of the trace, ``hand_flows``) is consumed: ``consumed`` of an ingredient is at
      least ``CONSUMED_LOWER`` / 1.10 of it, -100, in EVERY snapshot.  Machines hold ingredients ahead of the craft and consumption is taken at its start, so the
      floor cannot be too high; it is the same floor ``audit_coverage`` applies to the counters, applied to the statistic that the counters' floor is taken from.
    * ``counters`` (when given): every item their paths mention with a flow above ``COUNT_ABS`` is in the statistics (the statistic of an item that is not in any snapshot is 0:
      emptied tables would otherwise be taken for a game that consumed nothing).
    Returns the findings (at most one per rule)."""
    from .flow import hand_flows
    from .spec import START_ITEMS
    if len(snaps) < 1:
        return []
    n, S = spec.n_items, len(snaps)
    P = np.array([[float(s["produced"].get(it, 0.0)) for it in spec.items] for s in snaps])
    C = np.array([[float(s["consumed"].get(it, 0.0)) for it in spec.items] for s in snaps])
    T = np.array([float(s["t"]) for s in snaps])
    out: list[str] = []
    for name, A in (("production", P), ("consumption", C)):
        if S > 1:
            bad = np.argwhere(np.diff(A, axis=0) < -STAT_SLACK)
            if len(bad):
                k, i = bad[0]
                out.append(f"the trace's {name} statistic of {spec.items[i]} falls from {A[k, i]:g} (t={T[k]:g}s) to {A[k + 1, i]:g} (t={T[k + 1]:g}s): a cumulative statistic cannot decrease")
    seen: dict[str, tuple[float, float]] = {}
    for rec in counters or ():
        for it, d in rec["path"].items():
            a, b = seen.get(it, (0.0, 0.0))
            seen[it] = (max(a, float(d.get("produced", 0.0))), max(b, float(d.get("consumed", 0.0))))
    for it, (pmax, cmax) in sorted(seen.items()):
        if pmax > COUNT_ABS and not any(it in s["produced"] for s in snaps):
            out.append(f"the counters' paths mention {it} (produced {pmax:g}) but no snapshot of the trace has it in its production statistic")
        if cmax > COUNT_ABS and not any(it in s["consumed"] for s in snaps):
            out.append(f"the counters' paths mention {it} (consumed {cmax:g}) but no snapshot of the trace has it in its consumption statistic")
    start = np.array([float(START_ITEMS.get(it, 0)) for it in spec.items])
    over = np.argwhere(C > start + P * (1 + PRODUCED_UPPER) + COUNT_ABS)
    if len(over):
        k, i = over[0]
        out.append(f"the trace's consumption statistic of {spec.items[i]} is {C[k, i]:g} at t={T[k]:g}s but the game had at most {start[i] + P[k, i] * (1 + PRODUCED_UPPER):g} of it (start stock and the production statistic {P[k, i]:g}): "
                   "consumption without production")
    stale = terminal_is_stale(tr)
    steps = sorted(tr.steps[:-1] if stale else tr.steps, key=lambda x: x["after"]["t"])
    if steps:
        H = np.zeros((len(steps) + 1, n))
        for k, st in enumerate(steps):
            hp, _ = hand_flows(spec, [st])
            H[k + 1] = H[k]
            for it, v in hp.items():
                if it in spec.item_index:
                    H[k + 1, spec.item_index[it]] += v
        idx = np.searchsorted(np.array([float(st["after"]["t"]) for st in steps]), T, side="right")
        HM = H[idx]
    else:
        HM = np.zeros_like(P)
    R = np.zeros((n, n))  # R[x, y]: ingredient y per product x
    for y, lst in _ingredient_needs(spec).items():
        for x, r in lst:
            R[x, y] = r
    want = np.maximum(P - HM, 0.0) @ R / (1 + PRODUCED_UPPER)
    low = np.argwhere(C < CONSUMED_LOWER * want - COUNT_ABS)
    if len(low):
        k, i = low[0]
        out.append(f"the trace's consumption statistic of {spec.items[i]} is {C[k, i]:g} at t={T[k]:g}s but the machines' products in its production statistic need {want[k, i]:g} of it through the recipes "
                   "(the consumption statistic is emptied or lowered, or the production statistic raised)")
    return out


def pumpjack_only_fluids(spec: MacroSpec) -> dict[str, bool]:
    """Per fluid: only pumpjacks make it (crude oil).  A pumpjack stands at its well and the executor places no consumer there, so nothing of such a fluid is passed on
    directly between machines, whatever the machine-pair cap says."""
    return {spec.items[i]: all(spec.kinds[k].machine == "pumpjack" for k in range(len(spec.kinds)) if float(spec.kind_out[k, i]) > 0) and any(float(spec.kind_out[k, i]) > 0 for k in range(len(spec.kinds)))
            for i in range(spec.n_items) if spec.is_fluid[i]}


def fluid_link_cum(spec: MacroSpec, snaps: list[dict]) -> dict[str, list[float]] | None:
    """Per fluid, the most that machines could have passed on directly by each snapshot of ``snaps`` (time order): the rate of the fluid segments that join its makers to its
    users (``_link_rate``, from the mod's ``evidence.links``), integrated over the time with the larger of both ends of each interval.  None unless every snapshot has evidence of
    lua_version 3 (the mod measured the links): then nothing is known and the machine-pair cap is the only bound."""
    if not snaps or not all(isinstance(s.get("evidence"), dict) and int(s["evidence"].get("lua_version", 0)) >= 3 for s in snaps):
        return None
    out: dict[str, list[float]] = {}
    for it in spec.items:
        ii = spec.item_index[it]
        if not spec.is_fluid[ii]:
            continue
        rates = [_link_rate(spec, _norm_links(s["evidence"].get("links")).get(it, []), ii) for s in snaps]
        cum = [0.0]
        for k in range(1, len(snaps)):
            cum.append(cum[-1] + max(rates[k - 1], rates[k]) * max(0.0, float(snaps[k]["t"]) - float(snaps[k - 1]["t"])))
        out[it] = cum
    return out


FLUID_DIRECT_SLACK = 1.0  # (the +1 craft in progress is in the mod's number already)


def fluid_direct_cum(spec: MacroSpec, snaps: list[dict]) -> dict[str, list[float]] | None:
    """Per fluid, the most that machines whose fluid boxes join a maker's box could have consumed of it, at each snapshot of ``snaps``: ``evidence.direct`` of the mod (lua_version 4:
    the sum over every consumer that was ever joined of its highest ``products_finished`` x the recipe's amount of the fluid, plus the craft in progress; LuaEntity.get_fluid_box_neighbours), the
    running maximum.  The mod's number never falls (lua_version 5 keeps each consumer's peak, also across the loss of a consumer or of its maker), so a fall is a finding (``fluid_direct_falls``), not a restart.
    None unless EVERY snapshot has evidence of lua_version 5 (``DIRECT_MEASURED_LUA``: older evidence restarted the count of a rebuilt consumer: flat floor); a fluid the mod listed as ``direct_unmeasured`` at any snapshot (a pipe or
    a tank or a consumer with no recipe in the way) is left out: it is held to the unmeasured floor.  With a fluid in the result the floors are the full ``FLUID_FLOOR`` less this."""
    if not snaps or not all(isinstance(s.get("evidence"), dict) and int(s["evidence"].get("lua_version", 0)) >= DIRECT_MEASURED_LUA for s in snaps):
        return None
    out: dict[str, list[float]] = {}
    for it in spec.items:
        if not spec.is_fluid[spec.item_index[it]] or any(it in (s["evidence"].get("direct_unmeasured") or []) for s in snaps):
            continue
        cum, m = [], 0.0
        for s in snaps:
            m = max(m, float((s["evidence"].get("direct") or {}).get(it, 0.0)))
            cum.append(m)
        out[it] = cum
    return out


def fluid_direct_falls(spec: MacroSpec, snaps: list[dict]) -> list[str]:
    """The snapshots where ``evidence.direct`` of a fluid FALLS (evidence of lua_version 5 or later, every snapshot): the mod's number never falls, so a trace whose number does (a forged sawtooth, which
    a rule that added up restarts would have turned into a huge allowance) is refused."""
    if not snaps or not all(isinstance(s.get("evidence"), dict) and int(s["evidence"].get("lua_version", 0)) >= DIRECT_MEASURED_LUA for s in snaps):
        return []
    out = []
    for it in spec.items:
        prev = 0.0
        for n, s in enumerate(snaps):
            d = float((s["evidence"].get("direct") or {}).get(it, 0.0))
            if d < prev - 1e-6:
                out.append(f"{it}: the mod's direct passing falls from {prev:g} to {d:g} at snapshot {n} (t={float(s['t']):.0f}s): the mod keeps every consumer's highest value, so its number never falls")
                break
            prev = d
    return out


def lost_fluid_falls(spec: MacroSpec, snaps: list[dict], key: str = "lost_fluid", since: int = 6) -> list[str]:
    """Eighth review, 8-A1: ``evidence.lost_fluid`` (lua_version 6) is cumulative in the mod: a snapshot where a fluid's figure FALLS is a finding (a forger cannot lower it to hide, nor raise and lower it)."""
    out = []
    for it in spec.items:
        prev = 0.0
        for n, s in enumerate(snaps):
            ev = s.get("evidence") or {}
            if int(ev.get("lua_version", 0)) < since:
                continue
            d = float((ev.get(key) or {}).get(it, 0.0))
            if d < prev - 0.15:  # the figures are rounded to 0.1
                out.append(f"{it}: the mod's {key} falls from {prev:g} to {d:g} at snapshot {n} (t={float(s['t']):.0f}s): it is cumulative")
                break
            prev = max(prev, d)
    return out


def trusted_measured(spec: MacroSpec, snaps: list[dict]) -> bool:
    """Is the evidence of this trace of the version that measures the direct passing (so that only the log-consistency is missing)?"""
    return fluid_direct_cum(spec, snaps) is not None


def fluid_hiding_note(spec: MacroSpec, tr: "Trace", trusted: bool = True) -> str | None:
    """What the audit's output says about the fluids whose direct passing is NOT measured in this trace (review of issue 40, fix 3): the oil-chain fluids that machines other than
    pumpjacks make, when the evidence is not of lua_version 5 (or the mod listed the fluid as unmeasured, or the evidence is not log-consistent: ``trusted`` False).  None when every such fluid is measured or the game has none."""
    snaps = [tr.start] + [s["after"] for s in tr.steps if isinstance(s.get("after"), dict)]
    floors = bool(trusted and rules_version(tr) >= 3)  # the fluid rules this pull request added apply only beside log-consistent evidence (``audit_coverage``, ``fl_ev``)
    meas = fluid_direct_cum(spec, snaps) if floors else None
    pj = pumpjack_only_fluids(spec)
    names = [it for it in spec.items if spec.is_fluid[spec.item_index[it]] and (not floors or (not pj.get(it) and (meas is None or it not in meas)))
             and any(float(spec.kind_out[k, spec.item_index[it]]) > 0 or float(spec.kind_in[k, spec.item_index[it]]) > 0 for k in range(len(spec.kinds)))]
    if not names:
        return None
    if not floors:  # seventh review, 7-A2: master's fluid rules, no floor: said plainly, and the verdict line of logi_eval carries it
        return (f"the fluids ({', '.join(names)}) are UNMEASURED in this trace ({'no mod log that agrees with the trace' if rules_version(tr) >= 3 else 'recorded without the mod evidence that measures them'}): they are held to the "
                "rules of master only (the balance of what machines made and consumed, and the machine-pair cap), with no floor on what the daemon moved, so a trace that hid all their daemon moves "
                f"would pass; a genuine game that passed a fluid on directly passes too.  Evidence of lua_version {DIRECT_MEASURED_LUA} beside a mod log that agrees with the trace measures them")
    # here the evidence IS log-consistent (``floors``): the reason is the measurement, never the log (eighth review, 8-A2)
    why = (f"the direct passing between machines is not measured in this trace (evidence of lua_version {DIRECT_MEASURED_LUA} measures it)" if not trusted_measured(spec, snaps) else
           "the mod listed these fluids as unmeasured (a pipe, a tank or a pump, or a machine without a recipe, stands between the machines that make and use them), so their direct passing is held to the floor")
    return (f"up to 75 % of each oil-chain fluid ({', '.join(names)}) can be hidden under these rules: {why}, so the fluids are held to the unmeasured floor of {FLUID_FLOOR_UNMEASURED:.0%}")


def _link_rate(spec: MacroSpec, segments: list[dict], ii: int) -> float:
    """What the fluid segments that join machines making fluid ``ii`` to machines using it could pass per second (``evidence.links``, lua_version 3): per segment, the least of
    what its makers could make and what its users could take at the spec's rates (``kind_rate`` x ``kind_out`` / ``kind_in``)."""
    tot = 0.0
    for sg in segments:
        mk = sum(float(n) * float(spec.kind_rate[spec.kind_index[k]]) * float(spec.kind_out[spec.kind_index[k], ii]) for k, n in sg["m"].items() if k in spec.kind_index)
        us = sum(float(n) * float(spec.kind_rate[spec.kind_index[k]]) * float(spec.kind_in[spec.kind_index[k], ii]) for k, n in sg["u"].items() if k in spec.kind_index)
        tot += min(mk, us)
    return tot


SNAPSHOT_PLACED_SLACK = 1.001  # items: the least allowance.  A genuine game has, in 14 to 103 snapshots, an item that stands as a machine or lies in stock one unit before the production statistic counts it: the
#   statistic is sampled at a step boundary and the craft that made the unit has ended in the game but is not yet in the sampled flow (measured over p3rev_def_8h, p3rev_ins_8h, mf8_8h_A1:
#   stock + placed + consumed - (start + produced) is exactly 1.0 at most, for every item and snapshot; the cause is one craft in flight, not a rounding or a hand craft).
#   Seventh review, 7-A1: the unit is not always ONE unit.  The craft in flight yields what its recipe yields (copper cable, belt, small pole, rail, iron stick: 2; a science pack: up to 3), and a
#   sampled policy orders such crafts one or two decisions before a snapshot (131 of the co-owner's 293 traces were refused).  ``snapshot_lag_allowance`` is the yield of the recipe, from the game data.


def item_max_yield(spec: MacroSpec, it: str) -> float:
    """The most units of ``it`` ONE craft of any recipe of the game data yields (whole units, rounded up; 1 for an item no recipe makes: ore, wood, fuel from the ground)."""
    ys = [float(r.products[it]) for r in spec.gd.recipes_producing(it) if it in r.products]
    return float(max(1.0, math.ceil(max(ys)))) if ys else 1.0


DAEMON_PERIOD_TICKS = 30  # the logistics daemon of the mod runs every 30 ticks (``macro.lua``, ``period``)


def hand_craft_min_ticks(spec: MacroSpec) -> float:
    """The time of the fastest recipe the CHARACTER crafts by hand, in ticks, from the game data (``spec.hand``: the character's crafting categories, no fluid; copper cable and iron stick take 0.5 s = 30 ticks).  Eighth review, 8-A3: not a hand-written number."""
    ts = [float(spec.gd.recipes[r].time) * 60.0 for r in spec.hand]
    return min(ts) if ts else float(DAEMON_PERIOD_TICKS)


def hand_max_yield(spec: MacroSpec, it: str) -> float:
    """The most units of ``it`` ONE craft of a recipe the CHARACTER can craft by hand yields (whole units, rounded up; at least 1).  Sulfur, plastic, concrete and the oil products are made by machines only
    (a fluid in the recipe, or a machine category): 1.  The allowance of a snapshot is this, because the craft in flight that the statistic lags behind is a hand craft: no craft of a machine is queued
    for a decision (docs/LOGI_EVAL.md 5.12: 2.6 million snapshots of the corpus, whose excess over the statistic is never more than a hand recipe's yield)."""
    ys = [float(spec.gd.recipes[r].products[it]) for r in spec.hand if it in spec.gd.recipes[r].products]
    return float(max(1.0, math.ceil(max(ys)))) if ys else 1.0


def daemon_crafts(tr: "Trace", spec: MacroSpec | None = None) -> tuple[int, str | None]:
    """How many crafts of one producer can be uncounted by the statistic at a snapshot, and a finding when the header's ``daemon_period`` cannot be used (seventh review, item 3).
    The hand-craft products reach the production statistic when the logistics daemon runs (``macro.lua``, ``period``, 30 ticks by default) and the fastest hand recipe takes
    ``hand_craft_min_ticks`` (read from the game data: 30 ticks), so at most ONE craft ends between two daemon runs (``DAEMON_PERIOD_TICKS`` = 30).  The recorder writes no ``daemon_period`` today (the field is reserved; a ``play.py`` hunk is proposed), so a trace without it keeps one craft and any value other than 30 is a finding: there is no widening for a longer period."""
    crafts = max(1, math.ceil(DAEMON_PERIOD_TICKS / hand_craft_min_ticks(spec))) if spec is not None else 1
    p = (tr.meta or {}).get("daemon_period")
    if p is None:
        return crafts, None
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(float(p)) or float(p) <= 0:
        return crafts, f"meta.daemon_period {p!r} is not a positive number of ticks: the header was edited"
    if float(p) != DAEMON_PERIOD_TICKS:
        return crafts, f"meta.daemon_period {p:g} is not 30: the recorder writes no daemon_period today (the field is reserved), so any other value is a header that was edited; the allowance stays one craft"
    return crafts, None


def snapshot_lag_allowance(spec: MacroSpec, it: str, fly: float = 0.0, crafts: int = 1) -> float:
    """What a snapshot's stock + standing + consumed of an item may exceed the game's production statistic by, in a genuine game (seventh review, 7-A1): ONE craft in flight, whatever its yield,
    ``hand_max_yield`` (the largest yield of a recipe the character can craft by hand, 8-A3; ``item_max_yield`` is the largest of any recipe; times ``crafts``, ``daemon_crafts``: the daemon period over the fastest hand recipe).  The statistic lags the stock by the craft that ended in the game after the sample's tick: a hand craft ordered one or two
    decisions earlier (the character crafts one recipe at a time, queued crafts end one after the other) or a machine's.  Measured: the excess is exactly the yield of one craft, 1.0 in
    every scripted game of the corpus, and 2.0 or 3.0 (never more than the item's largest yield) in the co-owner's trained-policy games and in ours (docs/LOGI_EVAL.md 5.11).  Never less than
    ``SNAPSHOT_PLACED_SLACK`` or the last decision's own hand craft (``fly``: what it yields of the item, intermediates included).  What a forger can hide per snapshot: that one allowance per
    item, a constant that does not grow with the game (cumulative counts keep the 100-item slack of ``COUNT_ABS``).
    Why ONE: the production statistic of a hand craft is fed when the logistics daemon runs (every ``period`` ticks, 30 by default, recorded as ``meta.daemon_period`` when the recorder writes it) and
    the fastest hand recipe takes 30 ticks, so at most one craft ends between two daemon runs; ``daemon_crafts`` returns one craft, and a finding for a recorded period other than 30 (the field is reserved)."""
    if it not in spec.item_index or spec.gd.items[it].is_fluid:
        return SNAPSHOT_PLACED_SLACK
    return max(SNAPSHOT_PLACED_SLACK, hand_max_yield(spec, it) * crafts + 0.001, fly + 0.001)


def audit_snapshot_counts(spec: MacroSpec, tr: "Trace") -> list[str]:
    """The machine counts of EVERY snapshot (fifth review, A2: one early snapshot with ``machines`` set to 1e6 inflated every allowance of the removal floor, because the allowances
    take the largest count over the snapshots and only the last one was checked, by ``scripts/audit_trace.py``).  Two rules, applied to each snapshot:

    * a machine kind stands at most as often as the trace has valid BUILD decisions of it up to that snapshot (a machine needs a decision; one lost and rebuilt stands once);
    * what stands and what is in the stockpile was produced: ``stock + machines placed`` of an item (+ what the game's statistic says was consumed, from snapshot version 2) is at most its start stock + ``produced`` (+ the craft in flight: ``snapshot_lag_allowance``, the largest yield of any recipe of the item, at least one unit, ``SNAPSHOT_PLACED_SLACK``).

    With the mod's log (version 3) the decisions themselves are the mod's own record (``audit_modlog``), so the first rule is then tied to what the mod ran.  Returns the
    first finding of each rule."""
    from .spec import START_ITEMS
    from .flow import _craft_totals
    out: list[str] = []
    crafts, bad_period = daemon_crafts(tr, spec)
    if bad_period:
        out.append(bad_period)
    builds: dict[str, int] = {}
    over_b = over_p = False
    snaps = [(tr.start, None)] + [(x["after"], x) for x in tr.steps]
    for n, (snap, st) in enumerate(snaps):
        if st is not None and st.get("valid", True):
            act = st["action"]
            if act.startswith("build(") and act.endswith(")"):
                builds[act[6:-1]] = builds.get(act[6:-1], 0) + 1
        fly: dict[str, float] = {}  # the craft in flight: what the last decision's hand craft yields (small-electric-pole: 2), per item, intermediates included
        if st is not None and st.get("valid", True) and st["action"].startswith("craft(") and st["action"][6:-1] in spec.gd.recipes:
            fly = dict(_craft_totals(spec, st["action"][6:-1])[0])
        mach = snap.get("machines")
        if not isinstance(mach, dict):
            continue
        where = "the start snapshot" if n == 0 else f"the snapshot after decision {n - 1}"
        if not over_b:
            for kn, v in mach.items():
                if float(v) > builds.get(kn, 0):
                    over_b = True
                    out.append(f"{where} (t={float(snap['t']):g}s) has {float(v):g} machines of {kn} but the trace records only {builds.get(kn, 0)} valid BUILD decisions of it by then")
                    break
        if not over_p and isinstance(snap.get("produced"), dict) and isinstance(snap.get("stock"), dict):
            placed: dict[str, float] = {}
            for kn, v in mach.items():
                placed[kn.split(":")[0]] = placed.get(kn.split(":")[0], 0.0) + float(v)
            for it in spec.items:
                if spec.gd.items[it].is_fluid:  # a fluid has no stock or standing count: its flows are bound by the balance and the floors
                    continue
                got = float(START_ITEMS.get(it, 0)) + float(snap["produced"].get(it, 0.0))
                used = float(snap["stock"].get(it, 0.0)) + placed.get(it, 0.0) + (float(snap["consumed"].get(it, 0.0)) if isinstance(snap.get("consumed"), dict) else 0.0)
                if used > got + snapshot_lag_allowance(spec, it, float(fly.get(it, 0.0)), crafts):
                    over_p = True
                    out.append(f"{where} (t={float(snap['t']):g}s) has {used:g} {it} in stock, standing as machines and consumed (the statistic) but the game's production statistic and the start stock give {got:g}")
                    break
        if over_b and over_p:
            break
    return out


def first_machine_fall(snaps: list[dict], log_machines: dict[float, float] | None) -> float:
    """The game time of the first snapshot at which the machine count of the mod's LOGGED evidence (``log_machines``: the evidence line's ``machines`` by its time) is below the count of the snapshot
    before it: the first loss of a game whose evidence is older than lua_version 6 (tenth review: from it the boxes of the machines that can have left are allowed).  ``inf``: no fall (or no log: a unit test
    that sets ``direct_trusted`` by hand); ``0.0``: the log's evidence lines carry no ``machines`` (no witness, the allowance holds from the start)."""
    if log_machines == {}:
        return 0.0
    if not log_machines:
        return float("inf")
    top = None
    for s in sorted((s for s in snaps if isinstance(s.get("evidence"), dict)), key=lambda s: float(s["t"])):
        m = log_machines.get(round(float(s["evidence"].get("t", s["t"])), 2))
        if m is None:
            continue
        if top is not None and m < top:
            return float(s["t"])
        top = m  # (until the first fall the counts never fall, so the last count is the highest)
    return float("inf")

def kind_fluids(spec: MacroSpec) -> dict[int, set]:
    """Per machine kind index, the fluids its boxes can hold: those of its recipes (``kind_in`` / ``kind_out``) and the filters of its boxes (the water of a boiler and the steam of an engine are in no table of
    the spec); a kind with neither (a drill, an assembler on a recipe without fluids) holds no fluid (tenth review, 10-A3)."""
    out: dict[int, set] = {}
    for k, kd in enumerate(spec.kinds):
        boxes = spec.gd.fluid_boxes.get(kd.machine, ())
        names = {spec.items[i] for i in range(spec.n_items) if spec.is_fluid[i] and (float(spec.kind_in[k, i]) > 0 or float(spec.kind_out[k, i]) > 0)}
        names |= {str(b.filter) for b in boxes if getattr(b, "filter", None)}
        if boxes and getattr(kd, "role", None) == "turret":  # a flamethrower turret (a turret with a fluid box): the daemon fills it with the spec's turret fluids (``TURRET_FLUID_PRIORITY``), its box has no filter (eleventh review, 11-A1)
            names |= {f for f in TURRET_FLUID_PRIORITY if f in spec.item_index}
        out[k] = names
    return out


def audit_coverage(spec: MacroSpec, tr: "Trace", counters: list[dict], *, jobs: list[dict] | None = None, final_forced: bool = False,
                   final_marked: bool = False, direct_trusted: bool = False, log_machines: dict[float, float] | None = None, allow_old_losses: bool = False,
                   notes: list[str] | None = None) -> list[str]:
    """Problems that make counters unfit as evidence about THIS game (empty list: fine).

    * every report lies inside the game (``0 <= t <= trace end``), the first is at most 600 s from the start, consecutive reports at
      most 600 s apart, the last at most 600 s before the trace end (a single report at t = 10 s for a one-hour game fails); with
      ``final_forced`` (a game of a backend that always takes a last report when the game ends, ``final_report_is_forced``) the last report is
      at most ``FINAL_REPORT_GAP_S`` (1 s) before the end instead: a missing final report is caught whether or not the marker of
      ``RealBackend._close_game_records`` was written;
    * **conservation, per report and non-fluid item** (``jobs``: the job records, for the cells' capacity; fluids and fuel: see the last bullet): ``path.consumed`` is at most
      ``1.10 x (daemon_inserted + what real cells could have delivered) + the character's hand-crafted consumption + 100``.  A machine can only
      consume what something put into it, and the only movers are the daemon (counted), the real cells (``real_moves``, credited only up to what the
      cells of the job records could physically have moved: ``audit_real_moves``) and the character's hand crafts (the trace).  Counters that hide
      the daemon (every ``daemon_*`` set to 0, ``real_moves`` carrying the flow) fail here.  And ``path.daemon_removed`` of an item machines make is
      at least ``REMOVED_MARGIN`` (90 %) of what they made that the character and the real cells did not take out, **less the rocks' yield** (the
      counters' ``cleared.rocks`` x the largest yield per rock in the game data: clearing a rock gives items no machine made) **and less what the machines can
      still hold in their output slots** (the most machines of each kind that made the item, from the trace's own snapshots, x the item's stack size
      from the game data; a trace without machine counts is held to ``REMOVED_LOWER``, 75 %, of it instead).  Production implies consumption: the
      machines' products, ``path.produced`` less what the character made, need their ingredients through the recipes (the spec's ``kind_in`` /
      ``kind_out``; the kind that needs the least when several make an item), so ``path.consumed`` is at least ``CONSUMED_LOWER`` (90 %, with 10 %
      allowed for productivity, -100) of that: counters cannot lower consumption (and with it the inserts the first rule demands) below the production;
    * per report and item, against the trace's own production statistics (``produced``, the game's counter) of the snapshots on both
      sides of the report's ``t`` (so a report between two steps is compared with both):
      ``path.produced`` at most 10 % (+100 items) above the larger and at least ``PRODUCED_LOWER`` (98 %, -100) of the smaller **after taking out what
      the character made**: the statistic counts hand crafts and MINE yields too, which no cell makes, so the lower bound is
      ``(statistic - hand-crafted products - mined, up to that time) * 0.98 - 100`` (the accounting of ``factorio_rl.flow.free_supply``),
      and it is not applied to items no machine kind produces (wood and other clearing yields).  A report with an empty ``path`` while
      the game made iron plates fails; ``path.consumed`` at most start inventory + the larger production +10 % (+100); and, for science packs,
      ``path.consumed`` at least 90 % (-100) of what the technologies finished by then needed (labs consume them), which fails
      ``consumed = 0`` everywhere;
    * **snapshot version 2** (the trace records the game's consumption statistic, ``SNAPSHOT_VERSION``): ``path.consumed`` of EVERY item, fuel and fluids
      included, is at least ``CONSUMED_STAT_LOWER`` (98 %, -100) of the statistic of the snapshots on both sides of the report and at most 10 % (+100) above the
      larger (not in a blind report), which REPLACES the recipe floor; and a fluid's ``path.consumed`` is at most ``daemon_inserted / FLUID_COUNTED_MIN`` + the
      hand's use + 100, its ``daemon_removed`` at least ``FLUID_REMOVED_MIN`` of what machines made;
    * the cells' allowance (100 items per cell) is given only for the items the cells of the job log handle (``_RealCapacity.at_items``); ``cleared.rocks`` is
      believed only up to the rocks the job log's ``clearing`` records show; and a BLIND report (inside the last decision of a trace whose final snapshot
      was not recorded) is held to every rule that needs no statistic of its own time: the floors against the last known statistics (cumulative, so they
      hold), the conservation and the removal rules (counter against counter, with the last decision's hand crafts, whose action is known, as allowance);
      only the upper bounds against the statistics are skipped there, and over-reporting gains a forger nothing (it raises what must be inserted)."""
    check_trace_numbers(tr)  # NaN, Infinity and negative numbers in a snapshot: refused (ValueError), not compared
    stale = terminal_is_stale(tr)
    # the game ended at the last step's time even when its snapshot is stale; a stale snapshot is left out of every comparison below
    # (its counters are those of the step before: it would make an item that grew in the last step look overproduced by the counters)
    good = [tr.start] + [x["after"] for x in (tr.steps[:-1] if stale else tr.steps)]
    snaps = sorted((s for s in good if isinstance(s.get("produced"), dict)), key=lambda s: s["t"])
    end_t = float(max(snaps[-1]["t"], tr.steps[-1]["after"]["t"] if stale else 0.0))
    ts = [float(s["t"]) for s in snaps]
    last_known_t = ts[-1]  # after it (a report inside a stale terminal step) the game's statistics are not known: no upper bound is checked
    problems: list[str] = []
    version = (tr.meta or {}).get("snapshot_version", 1)
    if isinstance(version, bool) or not isinstance(version, int) or not 1 <= version <= SNAPSHOT_VERSION:
        raise ValueError(f"the trace's meta snapshot_version must be a whole number from 1 to {SNAPSHOT_VERSION}, not {version!r}")
    use_stat = all(isinstance(s.get("consumed"), dict) for s in snaps)  # every snapshot records the consumption statistic: the version-2 rules
    if version >= 2 and any(not isinstance(s.get("produced"), dict) for s in good):
        problems.append(f"the trace is stamped snapshot_version {version} but a snapshot has no produced table (the production statistic): the version-2 rules cannot be applied")
    if version >= 2 and not use_stat:
        problems.append(f"the trace is stamped snapshot_version {version} but a snapshot has no consumed (the consumption statistic): the version-2 rules cannot be applied")
    elif use_stat and version >= 2 and snaps:
        problems += audit_statistics(spec, tr, snaps, counters)
    use_ev = version >= 3 and use_stat
    problems += header_spec_problems(spec, tr)
    if version >= 3:  # eleventh review, 11-A2: the recorder always writes the machine counts; without them the sum rule does not apply and the fluid balance, the removal floor and the solids' slot rule would switch off (have_machines)
        no_tab = [n for n, s in enumerate(good) if not isinstance(s.get("machines"), dict)]
        if no_tab:
            problems.append(f"the trace is stamped snapshot_version 3 but {len(no_tab)} of its {len(good)} snapshots (the first: {no_tab[0]}) have no machines table: the recorder writes one in every snapshot, and the rules that size what machines hold need it")
    if version >= 3:
        bad_ev = [n for n, s in enumerate(good) if not (isinstance(s.get("evidence"), dict) and s["evidence"].get("lua_version") in EVIDENCE_LUA_VERSIONS)]
        if bad_ev:
            problems.append(f"the trace is stamped snapshot_version 3 but {len(bad_ev)} of its {len(good)} snapshots (the first: {bad_ev[0]}) have no evidence from the mod (lua_version {EVIDENCE_LUA_VERSION}): "
                            "the version-3 rules cannot be applied")
            use_ev = False
    # Fluids that machines pass on directly (adjacent machines whose boxes join, later pipes) are the only fluid moves no counter sees.  With the mod's measurement of which fluid
    # segments join a maker to a user (evidence lua_version 3) the most that could have passed by each snapshot is known: the segments' rate, integrated over the time (the larger
    # of both ends of each interval).  Without it (lua_version 2, version 2 traces) only the machine-pair cap bounds it, and a fluid that only pumpjacks make (crude oil: the wells
    # stand where the oil is, no consumer is placed there) is credited none.
    link_cum = fluid_link_cum(spec, snaps) if use_ev else None
    # lua_version 5: the fluid the machines joined to a maker could have consumed, measured per fluid.  It loosens the floors ONLY when the evidence is log-consistent (``direct_trusted``: the
    # mod's log exists and agrees with the trace): a forger who raises ``direct`` and deletes the log gets the flat floor.  A fall of the number is refused whether trusted or not.
    direct_cum = fluid_direct_cum(spec, snaps) if (use_ev and direct_trusted) else None
    # Seventh review, 7-A2: the fluid rules this pull request ADDED (the floors, the pumpjack-only refusal, the mod's held_fluid as the boxes' volume) apply ONLY beside log-consistent
    # evidence (``fl_ev``).  Any other trace (every trace recorded before the pull request, and one whose log is missing or disagrees) is held to the fluid rules of master: the balance and
    # the machine-pair cap, with the boxes' volume from the game data.  A genuine game that passed a fluid on directly must keep master's exit code; the audit says the fluids are unmeasured
    # (``fluid_hiding_note``), and ``logi_eval`` carries that in its verdict line.
    fl_ev = use_ev and direct_trusted
    if use_ev:
        problems += fluid_direct_falls(spec, snaps)
        problems += lost_fluid_falls(spec, snaps) + lost_fluid_falls(spec, snaps, "lost_items", 7)
    use_links = link_cum is not None and FLUID_LINKS_TRUSTED
    pumpjack_only = pumpjack_only_fluids(spec)
    prev = 0.0
    for rec in counters:
        t = float(rec["t"])
        if t > end_t + 1.0:
            problems.append(f"a report at t={t:.0f}s lies after the end of the game ({end_t:.0f}s)")
        if t - prev > COVER_GAP_S:
            problems.append(f"no report between t={prev:.0f}s and t={t:.0f}s (more than {COVER_GAP_S:.0f}s)")
        prev = t
    if final_marked:
        pass  # the marker of the game says its last report could not be taken: nothing is made of the distance to the end (the verdict is UNAUDITED)
    elif final_forced:
        if end_t - prev > FINAL_REPORT_GAP_S:
            problems.append(f"the last report is at t={prev:.0f}s, {end_t - prev:.0f}s before the end of the game ({end_t:.0f}s), but this game's backend always takes "
                            f"a report when the game ends (within {FINAL_REPORT_GAP_S:g} s of it): the final report is missing, so the counters do not cover the game")
    elif end_t - prev > COVER_GAP_S:
        problems.append(f"the last report is at t={prev:.0f}s, {end_t - prev:.0f}s before the end of the game ({end_t:.0f}s): the counters do not cover the game")
    import bisect
    from .flow import hand_flows
    from .spec import START_ITEMS
    made_by_machines = {spec.items[i] for i in range(spec.n_items) if (spec.kind_out[:, i] > 0).any()}  # wood, clearing yields: no machine makes them
    order = sorted(range(len(tr.steps) - (1 if stale else 0)), key=lambda k: tr.steps[k]["after"]["t"])
    hm_total: dict[str, float] = {}  # what the character made or mined in the decisions up to the report (cumulative, reports are in time order)
    hc_total: dict[str, float] = {}  # what its hand crafts consumed
    next_step = 0
    # the same sums up to the snapshot AFTER the report (the decision that straddles it included): the conservation checks take the character's
    # hand flows as an allowance, so they read the larger sums
    hm_hi: dict[str, float] = {}
    hc_hi: dict[str, float] = {}
    next_hi = 0
    flows_of: dict[int, tuple[dict, dict]] = {}

    def flows(n: int) -> tuple[dict, dict]:
        if n not in flows_of:
            flows_of[n] = hand_flows(spec, [tr.steps[order[n]]])
        return flows_of[n]

    caps = _RealCapacity(spec, jobs)
    last_hp, last_hc = hand_flows(spec, [tr.steps[-1]]) if stale else ({}, {})  # the last decision's hand crafts (a blind report lies inside it)
    kind_names = [k.name for k in spec.kinds]
    makers = {ii: [k for k in range(len(kind_names)) if float(spec.kind_out[k, ii]) > 0] for ii in range(spec.n_items)}  # the machine kinds that make an item
    needs = _ingredient_needs(spec)
    fluid_vol_of = {k: sum(float(b.volume or 0.0) for b in spec.gd.fluid_boxes.get(spec.kinds[k].machine, ())) for k in range(len(kind_names))}  # the volume of a machine kind's fluid boxes (game data)
    # Eighth review, 8-A1 / 8-A5: what machines that left the game (destroyed, removed, undone, picked up) took with them, noted by the mod at the moment they left: their fluid (evidence 6,
    # ``lost_fluid``) and the items in their output slots and chests (evidence 7, ``lost_items``).  The audit adds them to what the machines hold.  A forger cannot mint slack with them:
    # they are in the hash-chained evidence, and they are bounded FROM THE TRACE ALONE, per kind: the machines of a kind that left are at most (the kind at the start + its valid BUILD
    # decisions up to the snapshot - the machines standing in that snapshot), and each held at most the kind's own fluid boxes (game data) / one stack of the item.
    build_t: dict[str, list[float]] = {}
    for s_ in tr.steps:
        if s_.get("valid", True) and str(s_["action"]).startswith("build(") and str(s_["action"]).endswith(")"):
            build_t.setdefault(str(s_["action"])[6:-1], []).append(float(s_["after"]["t"]))
    for v_ in build_t.values():
        v_.sort()
    left_cache: dict[int, dict[int, float]] = {}

    def kinds_left(hi_s: dict) -> dict[int, float]:
        """Per kind index, the most machines that can have left the game by snapshot ``hi_s``."""
        key = id(hi_s)
        if key not in left_cache:
            ht = float(hi_s["t"]) + 1e-6
            left_cache[key] = {k: max(0.0, float((tr.start.get("machines") or {}).get(kn, 0.0)) + bisect.bisect_right(build_t.get(kn, []), ht) - float((hi_s.get("machines") or {}).get(kn, 0.0)))
                               for k, kn in enumerate(kind_names)}
        return left_cache[key]

    # Which fluids a machine kind's boxes can hold (tenth review, 10-A3): the fluids of its recipes (the spec's kind_in / kind_out) and the filters of its boxes (the water of a boiler, the steam of an engine, which the spec's tables
    # leave out).  The cap of the fluid that left with machines is the boxes of the machines that left of the kinds that can hold THAT fluid, not one number every fluid may claim.
    fl_kinds = kind_fluids(spec)
    # Which machines can leave a game WITHOUT enemies (eleventh review, review of d2e24d0, fix 1): a mining drill picked up by ``relocate_drill`` (macro.lua: no ore left in reach and no free slot) and the
    # machine of a job cell a failed job undoes, which is a crafter that holds no fluid (the cells are furnaces only; the set here, every crafter without fluid, is wider than that).  Derived from the spec's roles and recipes, not from names.  The
    # header's ``enemies`` / ``defence`` is the executor's word: a forger who writes both false must not gain by it, so for evidence older than 6 the machines that left count only from these kinds
    # (none of which holds fluid: the fluid allowance of such a game is 0; the fluid that really left with destroyed machines can then be hidden only by lowering two counters together, which the other rules bound to what an
    # honest evidence-8 game allows, 1.3 to 2.4 % of a fluid's removal on the reviewer's measure, thirteenth review 13-A1: it is not that such a game fails the balance).
    # Thirteenth review (13-A1): ``defence`` is the spec's (its fingerprint; a header that contradicts it is a finding above), ``enemies`` is the header's word: no fingerprint and, for evidence older than 6, no line of the
    # mod's log shows whether the map had enemies.  A game recorded with the defence spec counts as a game with enemies whatever its header says.
    enemies_hdr = bool(spec.defence or (tr.meta or {}).get("enemies"))
    leaves_without_enemies = [spec.kinds[k].role == "miner" or (spec.kinds[k].role == "crafter" and not fl_kinds[k]) for k in range(len(kind_names))]

    def fluid_cap(it: str, hi_s: dict) -> float:
        """The most fluid ``it`` the machines that can have left the game by snapshot ``hi_s`` can have held: their boxes, per kind that can hold ``it`` (game data)."""
        left = kinds_left(hi_s)
        return sum(left[k] * fluid_vol_of.get(k, 0.0) for k in range(len(kind_names)) if it in fl_kinds[k])

    def unexplained(s: dict) -> float | None:
        """The machines the decisions leave at snapshot ``s`` (start + valid BUILDs - valid REMOVEs) minus the machines the mod's log counts then: at most the machines that left the game with no decision (the real builds are
        at most the valid ones).  None without a log line (``log_machines``) for the snapshot."""
        if not log_machines:
            return None
        ev_ = s.get("evidence")
        m_ = log_machines.get(round(float((ev_ or {}).get("t", s["t"])), 2)) if isinstance(ev_, dict) else None
        if m_ is None:
            return None
        ht_ = float(s["t"]) + 1e-6
        want_ = sum(float(v) for v in (tr.start.get("machines") or {}).values()) + sum(bisect.bisect_right(v_, ht_) for v_ in build_t.values()) - sum(bisect.bisect_right(v_, ht_) for v_ in remove_t.values())
        return max(0.0, want_ - m_)

    def lost_allow(it: str, lo_s: dict, hi_s: dict) -> float:
        """What machines that left the game took with them of fluid ``it``, at most what the boxes of the machines that left could have held (``fluid_cap``).  Evidence of lua_version 6 and later says how much
        (``lost_fluid``, ``lost_blind``).  Older evidence does not say (in a game with enemies it is refused, 11-A3 below; the rest of this comment is the rule for a game without): from the first logged fall of the machine count (``first_fall_t``) the boxes of the machines that can have left are allowed, before it
        nothing (tenth review, 10-A1: the game data's volume of every machine that ever stood was allowed instead, 129 100 of each fluid against a measured 25 to 2 815)."""
        ev = hi_s.get("evidence") or {}
        bound = fluid_cap(it, hi_s)
        if int(ev.get("lua_version", 0)) < 6:
            d_ = unexplained(hi_s)
            if d_ is not None:  # 13-A4: the per-kind counts of evidence below 8 are the trace's own; the machine TOTAL is the log's.  No more machines left than the decisions leave minus what the log counts, each with the largest box that holds ``it``
                bound = min(bound, d_ * max([fluid_vol_of.get(k, 0.0) for k in range(len(kind_names)) if it in fl_kinds[k]] or [0.0]))
            if not enemies_hdr:  # the header says no enemies (the executor's word, not checked): only the kinds that can leave a game without enemies count, and they hold no fluid (11-A3, review of d2e24d0, fix 1)
                left_ = kinds_left(hi_s)
                bound = sum(left_[k] * fluid_vol_of.get(k, 0.0) for k in range(len(kind_names)) if it in fl_kinds[k] and leaves_without_enemies[k])
            return bound if float(hi_s["t"]) >= first_fall_t else 0.0
        left = kinds_left(hi_s)
        blind = sum(min(float(n), left[kind_names.index(k)]) * fluid_vol_of.get(kind_names.index(k), 0.0) for k, n in (ev.get("lost_blind") or {}).items() if k in kind_names and it in fl_kinds[kind_names.index(k)])
        return min(float((ev.get("lost_fluid") or {}).get(it, 0.0)) + blind, bound)

    # The first loss is read from what the mod LOGGED: the evidence's ``machines`` (the registry's machine count, a line of the hash-chained log, ``log_machines``) falling from one snapshot to the next.  The
    # snapshot field ``losses`` is not in the log: a forger who writes one early loss into it would have the allowance from the start of the game instead of from the first logged fall (review, finding 1; since the
    # tenth review the allowance is the boxes of the machines that can have left, not the volume of every machine that ever stood).  Without the log (a unit test that sets ``direct_trusted`` by hand) nothing falls;
    # a log whose evidence lines carry no ``machines`` is no witness of the loss, and the allowance (the boxes of the machines that can have left) holds from the start.
    first_fall_t = first_machine_fall(snaps, log_machines)

    # Eleventh review (11-A3, the decision of the maintainers): evidence older than lua_version 6 does not measure what left with machines the game LOST (destroyed by enemies, undone).  The allowance for it
    # (``lost_allow``) is the boxes of the machines that can have left, and a forger who starts late in a game of many losses uses what has built up by then (3.7 to 44.5 % of a fluid's removal on the
    # reviewer's 700-loss game, 99.99 % on one of 5 728 losses).  Such a game is refused, unless ``allow_old_losses`` (``audit_trace.py --allow-old-evidence-losses``) opts in.  A machine that left by a
    # decision (a valid ``remove`` of its kind) is no loss.  Thirteenth review: the game must have enemies by the SPEC (``defence``, the fingerprint) or by the header's ``enemies`` (no fingerprint and no line of an old log
    # carries it), and the trace's own counts must show a machine that holds a fluid gone (13-A3: a drill picked up or a furnace undone loses no fluid).
    remove_t: dict[str, list[float]] = {}
    for s_ in tr.steps:
        if s_.get("valid", True) and str(s_["action"]).startswith("remove(") and str(s_["action"]).endswith(")"):
            remove_t.setdefault(str(s_["action"])[7:-1], []).append(float(s_["after"]["t"]))
    for v_ in remove_t.values():
        v_.sort()
    old_loss: list[tuple[float, float, float, int]] = []  # (t, machines the decisions leave, machines the log counts, lua_version) of evidence older than 6 at which machines are gone that no decision removed
    old_gone: list[tuple[float, float, float, int]] = []  # the same, whatever kind (13-A3: only the snapshots at which the trace's own counts show a machine that holds fluid gone make the game refused)
    if log_machines and enemies_hdr:  # a game with enemies: the spec's ``defence`` or the header's ``enemies`` (13-A1; the header's word is all there is for a game of the default spec)
        start_sum = sum(float(v) for v in (tr.start.get("machines") or {}).values())
        for s in snaps:
            ev_ = s.get("evidence")
            if not isinstance(ev_, dict) or int(ev_.get("lua_version", 0)) >= 6:
                continue
            m_ = log_machines.get(round(float(ev_.get("t", s["t"])), 2))
            if m_ is None:
                continue
            ht_ = float(s["t"]) + 1e-6
            want_ = start_sum + sum(bisect.bisect_right(v_, ht_) for v_ in build_t.values()) - sum(bisect.bisect_right(v_, ht_) for v_ in remove_t.values())
            if m_ < want_ - 0.5:
                old_gone.append((float(s["t"]), want_, m_, int(ev_.get("lua_version", 0))))
                if any(kl_ > 0.5 and fl_kinds[k_] for k_, kl_ in kinds_left(s).items()):  # 13-A3: a machine that holds a fluid is gone (a drill picked up or a furnace undone holds none: no fluid left with it)
                    old_loss.append(old_gone[-1])
    if old_loss and not allow_old_losses:
        t0_, want0, got0, v0 = old_loss[0]
        problems.append(f"evidence of lua_version {v0} (a mod older than the one that measures what leaves with lost machines, lua_version 6) in a game that lost machines: at t={t0_:.0f}s the mod's log counts {got0:g} machines "
                        f"where the decisions leave {want0:g} (no decision removed them), and from t={old_loss[0][0]:.0f}s on {len(old_loss)} of its snapshots are like that.  The fluid that left with them is not measured, "
                        "and the allowance for it grows with the game (docs/LOGI_EVAL.md 5.16): the game is refused.  Record it again with the current mod, or audit it with --allow-old-evidence-losses, which "
                        "prints what that allows per fluid")

    prod_techs = sorted({str(x) for s_ in snaps for x in (s_.get("techs") or []) if "mining-productivity" in str(x)})
    if prod_techs:  # a drill with mining productivity can hold more than the one item measured (15 for 14 drills with productivity 1 and 2 cheated in); the game data does not say how many, so the rule is not applied
        problems.append(f"the trace researched {', '.join(prod_techs)}: with mining productivity a full drill holds more than the one item the removal floor allows per drill (docs/LOGI_EVAL.md 5.16), and the rule does not say how many; the game is not audited")

    def drill_pending(ii: int) -> float:
        """What a mining drill holds that no slot the mod counts shows (issue 54, found in a game: ``tests/_probe`` of the eleventh review, 14 coal drills, chests full: the game's statistic of the item was 14 above
        the chests plus the stockpile plus the consumption; the reviewer's 266 drills: 255).  A drill whose output chest is full keeps the one item it has mined (the statistic counted it when it was mined, the chest
        has no room, the API shows it nowhere).  So each standing drill of a kind that makes the item can hold ONE item outside the counted slots: the most drills of those kinds that stood (``mach_max``).
        A forger hides at most that many items of the removal in all (a constant, not a share that grows with the game)."""
        return sum(mach_max.get(kind_names[k], 0.0) for k in makers[ii] if spec.kinds[k].role == "miner")

    def lost_items_allow(it: str, ii: int, hi_s: dict) -> float:
        """The items that left with machines that were destroyed or taken away (``lost_items``, evidence 7), at most one stack per machine of a kind that makes the item that can have left."""
        ev = hi_s.get("evidence") or {}
        if int(ev.get("lua_version", 0)) < 7:
            if not (allow_old_losses and enemies_hdr):  # 13-A2: below evidence 7 nothing says what the machines that were destroyed held; only under the opt-in flag, in a game with enemies, at most one stack per machine that left (no more machines than the log's total says)
                return 0.0
            d_ = unexplained(hi_s)
            left = kinds_left(hi_s)
            n_ = sum(left[k] for k in makers[ii])
            return (min(n_, d_) if d_ is not None else n_) * float(spec.gd.items[it].stack_size)
        left = kinds_left(hi_s)
        return min(float((ev.get("lost_items") or {}).get(it, 0.0)), sum(left[k] for k in makers[ii]) * float(spec.gd.items[it].stack_size))
    if old_gone and allow_old_losses and notes is not None:
        last_ = max(snaps, key=lambda s: float(s["t"]))
        per = {spec.items[i]: lost_allow(spec.items[i], last_, last_) for i in range(spec.n_items) if spec.is_fluid[i]}
        sol = {spec.items[i]: lost_items_allow(spec.items[i], i, last_) for i in range(spec.n_items) if not spec.is_fluid[i]}
        notes.append(f"OLD EVIDENCE WITH LOSSES (opt-in): {len(old_gone)} snapshots of lua_version {old_gone[0][3]} after machines the game lost (from t={old_gone[0][0]:.0f}s); UPPER BOUNDS of what may have left with them, at the end of the game "
                     "(no more machines than the log's total says, each with the largest box or one stack): fluids: " + (", ".join(f"{k} {v:,.0f}" for k, v in sorted(per.items()) if v > 0) or "none")
                     + "; solids: " + (", ".join(f"{k} {v:,.0f}" for k, v in sorted(sol.items(), key=lambda kv: -kv[1]) if v > 0) or "none"))
    rock_max: dict[str, float] = {}  # the most one cleared rock can have given of an item (the game data's rocks; the counters do not say which rock)
    for c in spec.gd.clearables.values():
        if c["kind"] == "rock":
            for item, n in c["yields"].items():
                rock_max[item] = max(rock_max.get(item, 0.0), float(n))
    tree_max: dict[str, float] = {}  # the same for trees
    for c in spec.gd.clearables.values():
        if c["kind"] != "rock":
            for item, n_ in c["yields"].items():
                tree_max[item] = max(tree_max.get(item, 0.0), float(n_))
    have_machines = bool(snaps) and all("machines" in s for s in snaps)  # the machine counts the output slots are sized from (the trace's own snapshots)
    last_act = tr.steps[-1]["action"] if tr.steps else ""
    mach_max: dict[str, float] = {}  # the most machines of each kind standing in any snapshot up to the one after the report (machines lost keep their count: they held output)
    mach_next = 0
    for rec in counters:
        t = float(rec["t"])
        if t > end_t + 1.0:
            continue
        j = bisect.bisect_right(ts, t)
        lo_s = snaps[max(j - 1, 0)]
        hi_s = snaps[min(j, len(snaps) - 1)] if j < len(snaps) else snaps[-1]
        while have_machines and mach_next <= min(j, len(snaps) - 1):
            for kn, v in snaps[mach_next]["machines"].items():
                mach_max[kn] = max(mach_max.get(kn, 0.0), float(v))
            mach_next += 1
        while next_step < len(order) and tr.steps[order[next_step]]["after"]["t"] <= lo_s["t"]:
            hp, hc = flows(next_step)
            for it, v in hp.items():
                hm_total[it] = hm_total.get(it, 0.0) + v
            for it, v in hc.items():
                hc_total[it] = hc_total.get(it, 0.0) + v
            next_step += 1
        while next_hi < len(order) and tr.steps[order[next_hi]]["after"]["t"] <= hi_s["t"]:
            hp, hc = flows(next_hi)
            for it, v in hp.items():
                hm_hi[it] = hm_hi.get(it, 0.0) + v
            for it, v in hc.items():
                hc_hi[it] = hc_hi.get(it, 0.0) + v
            next_hi += 1
        n_cells, belts, cap_in, cap_out, n_in, n_out = caps.at_items(t)
        rmd = rec.get("real_moves", {})
        rocks_ok = min(float((rec.get("cleared") or {}).get("rocks", 0.0)), caps.rocks_by(t))  # rocks the job log shows cleared by now: the claim is believed no further
        trees_ok = min(float((rec.get("cleared") or {}).get("trees", 0.0)), caps.trees_by(t))
        blind = stale and t > last_known_t + 1e-6  # the report lies in the last decision, whose final statistics were not recorded
        up_p = None  # a blind report: what an item's path.produced can be at most (the last known statistic, the machines' rates over the time since it, the hand's last craft, the clearing the log shows)
        if blind:
            mv = np.array([mach_max.get(nm, 0.0) + (1.0 if last_act == f"build({nm})" else 0.0) for nm in kind_names])  # the last decision's BUILD may have added one
            rate_p = (mv * np.asarray(spec.kind_rate, float)) @ np.asarray(spec.kind_out, float)
            dt = max(0.0, t - last_known_t)
            up_p = lambda it_, phi_: (phi_ * (1 + PRODUCED_UPPER) + COUNT_ABS + float(rate_p[spec.item_index[it_]]) * dt * (1 + PRODUCED_UPPER) + last_hp.get(it_, 0.0)
                                      + rocks_ok * rock_max.get(it_, 0.0) + trees_ok * tree_max.get(it_, 0.0))
        hm_use, hc_use = hm_hi, hc_hi
        if blind:  # the last decision's hand crafts happened before this report and are in no snapshot: its action is known, so they are an allowance
            hm_use = {k: hm_hi.get(k, 0.0) + last_hp.get(k, 0.0) for k in {*hm_hi, *last_hp}}
            hc_use = {k: hc_hi.get(k, 0.0) + last_hc.get(k, 0.0) for k in {*hc_hi, *last_hc}}
        done = set(lo_s.get("techs", []))
        need = {p: sum(float(spec.tech_packs[k, spec.item_index[p]] * spec.tech_cost[k]) for k in range(spec.n_techs) if spec.techs[k] in done)
                for p in spec.science_packs}
        bad = []
        cons_bad = []
        for it in spec.items:
            plo, phi = float(lo_s["produced"].get(it, 0.0)), float(hi_s["produced"].get(it, 0.0))
            plo, phi = min(plo, phi), max(plo, phi)
            d = rec["path"].get(it, {})
            pp, pc = float(d.get("produced", 0.0)), float(d.get("consumed", 0.0))
            if not blind and pp > phi * (1 + PRODUCED_UPPER) + COUNT_ABS:  # blind: bounded below by what the machines' rates allow since the last known statistic
                bad.append(f"{it}: path.produced {pp:g} exceeds the game's production statistics {phi:g}")
            elif blind and pp > up_p(it, phi):
                bad.append(f"{it}: path.produced {pp:g} in the last decision (its final statistics were not recorded) exceeds {up_p(it, phi):g}: the last known statistic {phi:g} and what the machines' "
                           f"rates, the hand's last craft and the clearing of the job log allow in the {dt:g} s since")
            elif it in made_by_machines and pp < (plo - hm_total.get(it, 0.0)) * PRODUCED_LOWER - COUNT_ABS:
                bad.append(f"{it}: path.produced {pp:g} is below {PRODUCED_LOWER:.0%} of what the game's production statistics {plo:g} leave to the machines "
                           f"(minus {hm_total.get(it, 0.0):g} hand-crafted or mined)")
            if not blind and pc > START_ITEMS.get(it, 0) + phi * (1 + PRODUCED_UPPER) + COUNT_ABS:
                bad.append(f"{it}: path.consumed {pc:g} exceeds start + produced")
            elif blind and pc > START_ITEMS.get(it, 0) + up_p(it, phi):
                bad.append(f"{it}: path.consumed {pc:g} in the last decision exceeds start + what could have been produced by then ({up_p(it, phi):g})")
            if use_stat:  # the game's own consumption statistic (fuel burnt and fluids included): the same floor as production, which the recipes never gave
                clo, chi = (float(lo_s["consumed"].get(it, 0.0)), float(hi_s["consumed"].get(it, 0.0)))
                clo, chi = min(clo, chi), max(clo, chi)
                if pc < CONSUMED_STAT_LOWER * clo - COUNT_ABS:
                    bad.append(f"{it}: path.consumed {pc:g} is below {CONSUMED_STAT_LOWER:.0%} of the game's consumption statistics {clo:g} (burnt fuel and fluids are in them)")
                elif not blind and pc > chi * (1 + PRODUCED_UPPER) + COUNT_ABS:
                    bad.append(f"{it}: path.consumed {pc:g} exceeds the game's consumption statistics {chi:g}")
            # not circular with ``moved`` = ``path.daemon_*``: what the daemon took OUT of entities was made by them (the game's statistic) or
            # put in before; fluids are left out (their statistics are flows, not stocks)
            if not blind and not spec.is_fluid[spec.item_index[it]] and float(d.get("daemon_removed", 0.0)) > phi * (1 + PRODUCED_UPPER) + float(d.get("daemon_inserted", 0.0)) + COUNT_ABS:
                bad.append(f"{it}: the daemon removed {float(d['daemon_removed']):g} from entities but the game produced {phi:g} and the daemon put in {float(d.get('daemon_inserted', 0.0)):g}")
            elif blind and not spec.is_fluid[spec.item_index[it]] and float(d.get("daemon_removed", 0.0)) > up_p(it, phi) + float(d.get("daemon_inserted", 0.0)):
                bad.append(f"{it}: the daemon removed {float(d['daemon_removed']):g} in the last decision, more than could have been produced ({up_p(it, phi):g}) and put in")
            if spec.is_fluid[spec.item_index[it]]:
                if use_stat:  # fluids (steam, water, the oil products) are bound from snapshot version 2 on, by the balance and the direct-pass cap (see the constants): no fixed share
                    di, dr = float(d.get("daemon_inserted", 0.0)), float(d.get("daemon_removed", 0.0))
                    if have_machines:  # what machines made and the daemon did not take out is what machines consumed without the daemon (adjacent machines whose fluid connections join pass a fluid on directly), up to what the fluid boxes hold
                        vol = sum(mach_max.get(kind_names[k], 0.0) * fluid_vol_of.get(k, 0.0) for k in range(len(kind_names)))
                        if fl_ev:  # version 3, log-consistent: the fluid the mod measured in the machines' boxes (the balance's residual IS what the boxes hold), and what left with the machines
                            vol = min(vol, max(float(s["evidence"]["held_fluid"].get(it, 0.0)) for s in (lo_s, hi_s))) + lost_allow(it, lo_s, hi_s)
                        if abs((pp - dr) - (pc - di)) > vol + COUNT_ABS:
                            cons_bad.append(f"{it}: path.produced - daemon_removed = {pp - dr:g} but path.consumed - daemon_inserted = {pc - di:g}: the two should agree (the fluid that machines pass on directly) within the "
                                            f"{vol:g} that their fluid boxes hold")
                        if use_links:  # version 3 evidence with links: what the segments the mod saw could have passed by the snapshot at or after the report
                            pair = link_cum[it][min(j, len(snaps) - 1)] if it in link_cum else 0.0
                            if pp - dr > pair * (1 + PRODUCED_UPPER) + vol + COUNT_ABS:
                                cons_bad.append(f"{it}: {pp - dr:g} passed on directly between machines (path.produced - daemon_removed) but the mod measured that the fluid segments joining the machines that make it "
                                                f"to those that use it could pass at most {pair:g} by t={t:.0f}s")
                        elif fl_ev and pumpjack_only.get(it):
                            if pp - dr > vol + COUNT_ABS:
                                cons_bad.append(f"{it}: {pp - dr:g} passed on directly between machines (path.produced - daemon_removed) but only pumpjacks make it: they stand at the wells and nothing there uses it")
                        else:
                            pair = _direct_cap(spec, kind_names, mach_max, spec.item_index[it], t)
                            if pair is not None and pp - dr > pair * (1 + PRODUCED_UPPER) + vol + COUNT_ABS:
                                cons_bad.append(f"{it}: {pp - dr:g} passed on directly between machines (path.produced - daemon_removed) but the machines that make it and the machines that use it could pass at most {pair:g} by t={t:.0f}s")
                    # the floors (fifth review, A1): the balance alone leaves a forger who lowers daemon_inserted and daemon_removed TOGETHER every unit of a fluid, and the pair cap never
                    # binds (what the machines COULD pass is many times what they made).  No pipe is built by the executor, so a fluid that a machine consumed was put into its box by a
                    # counted move: the inserts are at least the consumption statistic of the snapshot at or before the report; and what machines made left them by a counted move or sits in a box
                    clo_f = float(lo_s["consumed"].get(it, 0.0))
                    if direct_cum is not None and it in direct_cum:  # measured (lua_version 5, log-consistent): what the joined consumers consumed by the snapshot at or before the report, never more than the fluid's consumption
                        pass_lo = min(direct_cum[it][max(j - 1, 0)], clo_f)
                        floor_share = FLUID_FLOOR
                    elif use_links:  # what could have passed directly by the snapshot at or before the report (the mod measured the segments)
                        pass_lo = link_cum[it][max(j - 1, 0)] * (1 + PRODUCED_UPPER) if it in link_cum else 0.0
                    else:  # unmeasured (version 2 evidence, or none): a fluid that pumpjacks alone make is known not to pass directly (the full floor); for the others the floor is the share
                        # that the genuine games passed on directly could stay under (``FLUID_FLOOR_UNMEASURED``): hiding every unit is refused, hiding less than that is left to the residual
                        pass_lo = 0.0
                        floor_share = FLUID_FLOOR if pumpjack_only.get(it) else FLUID_FLOOR_UNMEASURED
                    if use_links and not (direct_cum is not None and it in direct_cum):
                        floor_share = FLUID_FLOOR
                    if fl_ev and di < floor_share * (clo_f - pass_lo) - COUNT_ABS:
                        cons_bad.append(f"{it}: the machines consumed {clo_f:g} by t={float(lo_s['t']):.0f}s (the game's statistic) but the daemon put in only {di:g}, and the machines could have passed at most {pass_lo:g} of it directly: the daemon's moves of it are hidden")
                    if fl_ev and have_machines and it in made_by_machines:
                        plo_f = float(lo_s["produced"].get(it, 0.0))
                        vol_b = sum(mach_max.get(kind_names[k], 0.0) * fluid_vol_of.get(k, 0.0) for k in range(len(kind_names)))
                        if use_ev:
                            vol_b = min(vol_b, float(lo_s["evidence"]["held_fluid"].get(it, 0.0))) + lost_allow(it, lo_s, hi_s)
                        if dr < floor_share * (plo_f - vol_b - min(pass_lo, plo_f)) - COUNT_ABS:
                            cons_bad.append(f"{it}: the machines made {plo_f:g} by t={float(lo_s['t']):.0f}s (the game's statistic), their boxes hold at most {vol_b:g} and at most {pass_lo:g} passed directly, but the daemon took out only {dr:g}: the daemon's moves of it are hidden")
            else:
                ii = spec.item_index[it]
                rmv = float(rmd.get(it, 0.0))
                if use_ev and not blind:  # version 3: the mod's own cumulative count of what the cells moved, in the snapshot at or after the report (the counters file cannot claim more)
                    measured_real = float(hi_s["evidence"]["real"].get(it, 0.0))
                    if rmv > measured_real + 1.0:
                        cons_bad.append(f"{it}: real_moves {rmv:g} but the mod measured that the cells had moved {measured_real:g} by the snapshot at or after t={t:.0f}s (the counters claim real movement the game did not see)")
                    rmv = min(rmv, measured_real)
                    rmv_in = min(rmv, float(hi_s["evidence"]["real_in"].get(it, 0.0)))  # what the cells delivered into machines / took out of them, each measured on its own
                    rmv_out = min(rmv, float(hi_s["evidence"]["real_out"].get(it, 0.0)))
                else:
                    rmv_in = rmv_out = rmv
                # what real cells could have delivered into / taken out of machines by now: the item's real_moves, at most the cells' capacity (belts of
                # connect jobs have no capacity figure here: their real_moves are credited as reported, which the through-flow bound still limits)
                # the 100 items of slack per cell go with the cells that HANDLE the item (an item no cell handles has no capacity and no slack: review 3, bug 8)
                cr_in = min(rmv_in, (1 + PRODUCED_UPPER) * float(cap_in[ii]) + COUNT_ABS * int(n_in[ii]))
                cr_out = min(rmv_out, (1 + PRODUCED_UPPER) * float(cap_out[ii]) + COUNT_ABS * int(n_out[ii]))
                di, dr = float(d.get("daemon_inserted", 0.0)), float(d.get("daemon_removed", 0.0))
                allowed = (1 + CONSERVATION_UPPER) * (di + cr_in) + hc_use.get(it, 0.0) + COUNT_ABS
                if pc > allowed:
                    cons_bad.append(f"{it}: path.consumed {pc:g} but the daemon put in {di:g}, real cells could have delivered {cr_in:g} (real_moves {rmv:g}) and "
                                    f"the character's hand crafts used {hc_use.get(it, 0.0):g}: machines consumed what no counted mover delivered (the daemon's moves are hidden)")
                left = pp - hm_use.get(it, 0.0) - cr_out - rocks_ok * rock_max.get(it, 0.0)
                if it in made_by_machines:
                    if have_machines:  # what stays in the machines' output slots has not been taken out yet: stack size x the machines that make the item
                        held = sum(mach_max.get(kind_names[k], 0.0) for k in makers[ii]) * float(spec.gd.items[it].stack_size)
                        if use_ev:  # version 3: what the mod measured in the output slots at the snapshots around the report (never more than the stack bound)
                            held = min(held, max(float(s["evidence"]["held"].get(it, 0.0)) for s in (lo_s, hi_s))) + lost_items_allow(it, ii, hi_s) + drill_pending(ii)
                        floor, why = (REMOVED_MARGIN_V3 if use_ev else REMOVED_MARGIN) * (left - held) - COUNT_ABS, f", their {held:g} output slots hold the rest"
                    else:
                        floor, why = REMOVED_LOWER * left - COUNT_ABS, " (the trace has no machine counts: a fraction of it is demanded)"
                    if dr < floor:
                        cons_bad.append(f"{it}: path.produced {pp:g} but the daemon removed only {dr:g} (real cells could have taken out {cr_out:g}, the character made "
                                        f"{hm_use.get(it, 0.0):g}{why}): machine output that no counted mover took out (the daemon's moves are hidden)")
                # the recipes: what machines made implies what they consumed (consumption is taken when a craft starts, the product appears when it ends)
                want = sum(r * max(0.0, float(rec["path"].get(spec.items[x], {}).get("produced", 0.0)) - hm_use.get(spec.items[x], 0.0)) for x, r in needs.get(ii, ()))
                want /= 1 + PRODUCED_UPPER  # a productivity bonus makes more than the recipe: fewer crafts for the same products
                if pc < CONSUMED_LOWER * want - COUNT_ABS:  # version 2 keeps the recipe floor as a second, independent bound beside the statistic's floor (fourth review, A2)
                    cons_bad.append(f"{it}: path.consumed {pc:g} but the machines made {want:g} {it} worth of products (path.produced less what the character made, "
                                    f"through the recipes): production that consumed nothing (the daemon's moves are hidden)")
            if it in need and pc < 0.9 * need[it] - COUNT_ABS:
                bad.append(f"{it}: path.consumed {pc:g} is below the {need[it]:g} the finished research needed")
        # real_moves (items a real entity took out of a producer or delivered into a consumer: endpoint moves only) cannot exceed the item's through-flow
        real_bad = []
        for it, rm in rec.get("real_moves", {}).items():
            d = rec["path"].get(it, {})
            thru = float(d.get("consumed", 0.0)) + float(d.get("produced", 0.0))
            # a bound on the item's own through-flow only: under the path definition a depot-served cell's depot fill and its endpoint inserter swing are
            # the same items, so real_moves may equal the through-flow although the daemon moved all of it (the evaluation, not the emitter,
            # decides how much counts as real: ``virtual_share`` clips it to what the daemon and the character left)
            if float(rm) > (1 + PRODUCED_UPPER) * thru + COUNT_ABS:
                real_bad.append(f"{it}: real_moves {float(rm):g} exceeds the item's through-flow {thru:g}")
        bad = real_bad + bad + cons_bad  # first: the message is cut after four findings
        if bad:
            problems.append(f"t={t:.0f}s: " + "; ".join(bad[:4]) + (f" (and {len(bad) - 4} more)" if len(bad) > 4 else ""))
            break  # one report's worth is evidence enough; the rest would repeat it
    return problems


# ------------------------------------------------------------------------------------------------ real entities: what the cells could have moved
CELL_JOB_TYPES = (None, "build", "rebuild")  # jobs that leave a real cell standing (a /2 record has no job_type: it is a build); "failed" jobs are undone


def _ingredient_needs(spec: MacroSpec) -> dict[int, list[tuple[int, float]]]:
    # ``{ingredient index: [(product index, least ingredient per product), ...]}`` for the non-fluid items machines make: a product made by several
    # machine kinds is credited with the kind that needs the LEAST of the ingredient (a lower bound), and an ingredient some maker does not need is not
    # implied by that product at all (the ratio is 0).  From the spec's own ``kind_in`` / ``kind_out`` (per craft).
    out: dict[int, list[tuple[int, float]]] = {}
    for x in range(spec.n_items):
        ks = [k for k in range(len(spec.kinds)) if float(spec.kind_out[k, x]) > 0]
        if not ks or spec.is_fluid[x]:
            continue
        for y in range(spec.n_items):
            if y == x or spec.is_fluid[y]:
                continue
            r = min(float(spec.kind_in[k, y]) / float(spec.kind_out[k, x]) for k in ks)
            if r > 0:
                out.setdefault(y, []).append((x, r))
    return out


class _RealCapacity:
    """What the real entities of a game could have moved by game time ``t``, from its job records alone (independent of the counters).

    A cell is a job of ``CELL_JOB_TYPES`` that placed something (``placements > 0``) and did not end ``failed`` (a failed job is undone).  Its
    machine cannot have run before the job began: by ``t`` it made at most ``kind_rate x (t - t_start) + 1`` crafts, each taking ``kind_in`` and
    giving ``kind_out`` (the spec's own numbers: crafting speed over recipe time at full power).  ``at(t)`` gives ``(cells, belts, cap_in, cap_out)``:
    the number of cells that began by ``t``, whether a ``connect`` job (belts and pipes) began, and per item index the most the cells could have taken
    in and put out.  A belt adds NO capacity: it carries what the cells at its ends make and take, so the cells' figures bound it as well (and a
    ``connect`` job alone, with no cell, is not a mover: the reviewer's forgery that one connect job disabled every bound).  A cell is counted from the
    START of its job (``t_start``).  The fourth review asked for its COMPLETION time, but the genuine game ``jobs_s100_3h`` (R1, a real game) moved 6 iron-ore through
    a cell at t = 5828 s whose job ended later (the cell's inserters work while the job still lays poles and belts), and the audit would refuse it: what stops a log of cells
    begun at t = 1 is ``audit_jobs_vs_trace`` (a cell needs a BUILD decision of the trace that began before its ``t_start``), not the capacity."""

    def __init__(self, spec: MacroSpec, jobs: list[dict] | None):
        self.spec = spec
        self.cells: list[tuple[float, int]] = []
        self.belts: list[float] = []
        self.rocks: list[tuple[float, float]] = []  # (t_start, rocks the job cleared) of every job of the log: what ``cleared.rocks`` can be believed up to
        self.trees: list[tuple[float, float]] = []  # the same for trees
        for j in jobs or []:
            self.rocks.append((float(j["t_start"]), float((j.get("clearing") or {}).get("rocks", 0.0))))
            self.trees.append((float(j["t_start"]), float((j.get("clearing") or {}).get("trees", 0.0))))
            if j["status"] == "failed" or not float(j["placements"]) > 0:
                continue
            jt = j.get("job_type")
            if jt in CELL_JOB_TYPES:
                if j["kind"] not in spec.kind_index:
                    raise ValueError(f"job {j.get('job')}: kind {j['kind']!r} is not one of the spec's kinds")
                self.cells.append((float(j["t_start"]), spec.kind_index[j["kind"]]))  # from the START of its job: the genuine game jobs_s100_3h moved 6 iron-ore through a cell before its job ended
            elif jt == "connect":
                self.belts.append(float(j["t_start"]))

    def at_items(self, t: float):
        """``(cells, belts, cap_in, cap_out, n_in, n_out)``: the cells that began by ``t``, whether a connect job began, per item the most the cells could have taken in and
        put out, and per item HOW MANY of those cells handle it (the item is in the kind's ``kind_in`` or ``kind_out``): the cells' slack is per handling cell."""
        cap_in = np.zeros(self.spec.n_items)
        cap_out = np.zeros(self.spec.n_items)
        n_in = np.zeros(self.spec.n_items, np.int64)
        n_out = np.zeros(self.spec.n_items, np.int64)
        n = 0
        for t0, k in self.cells:
            if t0 <= t:
                n += 1
                crafts = float(self.spec.kind_rate[k]) * (t - t0) + 1.0
                cap_in += crafts * self.spec.kind_in[k]
                cap_out += crafts * self.spec.kind_out[k]
                n_in += (self.spec.kind_in[k] > 0)
                n_out += (self.spec.kind_out[k] > 0)
        return n, any(t0 <= t for t0 in self.belts), cap_in, cap_out, n_in, n_out

    def at(self, t: float):
        n, belts, cap_in, cap_out, _, _ = self.at_items(t)
        return n, belts, cap_in, cap_out

    def trees_by(self, t: float) -> float:
        """The trees the jobs of the log had cleared by game time ``t`` (those that began by it)."""
        return sum(r for t0, r in self.trees if t0 <= t)

    def rocks_by(self, t: float) -> float:
        """The rocks the jobs of the log (every status: a failed job cleared its site too) had cleared by game time ``t`` (those that began by it)."""
        return sum(r for t0, r in self.rocks if t0 <= t)


JOB_START_TOL = 1.0  # s: a job may begin this much before the decision that asked for it ended its first game tick (reports and snapshots are rounded)


def real_builder_setting(meta: dict | None):
    """The real builder a game ran with, from its trace meta: ``None`` (the field is absent or false: the R1 stand-in, which every trace before the builder is), ``True`` (a
    game of the first builder commit: no settings recorded) or the settings dict (place_ticks, tree_walk, margin, radius, reach_margin, facts_hash, tolerances), canonicalised.
    A game with the builder and one without, or with other settings, are different executors: never one group, never one comparison (``logi_eval``, ``logi_compare``)."""
    v = (meta or {}).get("real_builder")
    if v is None or v is False:
        return None
    if v is True:
        return True
    if isinstance(v, dict):
        return json.loads(json.dumps(v, sort_keys=True)) if v else True
    raise ValueError(f"the trace's meta says real_builder = {v!r}: it must be true, false or the builder's settings (a dict); a value that is neither is not read as the real builder")


def trace_audit_revision(tr: "Trace") -> int:
    """The audit revision the trace was RECORDED under: the ``audit_revision`` stamp of its meta, 1 when absent (a trace recorded before the fourth review).  Not the code's
    ``AUDIT_REVISION``: ``logi_compare`` refuses a game recorded under an older revision, which a constant of the reader could never show."""
    v = (tr.meta or {}).get("audit_revision", 1)
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise ValueError(f"the header's audit_revision must be a positive integer, not {v!r}")
    return v


def builder_label(setting) -> str:
    """How the header names the builder setting: 'stand-in (no real builder)', 'REAL BUILDER (settings not recorded)' or 'REAL BUILDER (place_ticks=4, ...)'."""
    if setting is None:
        return "stand-in (no real builder)"
    if setting is True:
        return "REAL BUILDER (settings not recorded)"
    return "REAL BUILDER (" + ", ".join(f"{k}={json.dumps(v, sort_keys=True)}" for k, v in sorted(setting.items())) + ")"


def jobs_evidence_missing(tr: "Trace", jobs: list[dict] | None) -> list[str]:
    """Evidence the job-log rules need and the trace does not carry (empty: nothing missing).  The real backend writes the researched technologies (``techs``) in every
    snapshot; a real game with a job log whose snapshots have no ``techs`` key at all cannot have its jobs checked against what was researched: the manager's ruling
    is UNAUDITED (``audit_trace.py`` exit 3, ``logi_eval`` status unaudited), missing evidence and not a finding.  A game with the key and an empty list before the first research is fine.
    A simulator trace researches nothing and records none: not asked."""
    if not jobs or tr.backend != "real" or not any(j["status"] != "failed" for j in jobs):
        return []
    if any("techs" in s for s in [tr.start] + [x["after"] for x in tr.steps]):
        return []
    return ["the trace of a real game has no `techs` in any snapshot, so what its job log needed cannot be checked against what was researched (missing evidence)"]


def audit_jobs_vs_trace(spec: MacroSpec, tr: "Trace", jobs: list[dict] | None) -> list[str]:
    """The job log (``X.jobs.jsonl``) against the trace of the same game (fourth review, A3).  The log is written by the executor, and ``_RealCapacity`` takes the cells that
    back ``real_moves`` and the conservation checks from it alone, so a log forged together with the counters could credit any cell.  The trace is the policy's own record of
    the game (its actions, the snapshots' machine counts, stock and statistics): every cell the log claims must be consistent with it.

    * **a decision asked for it**: the n-th successful cell job of kind K (``job_type`` build or absent; started in time order) needs at least n valid ``build(K)``
      decisions of the trace that began at or before its ``t_start`` (+ ``JOB_START_TOL``).  A ``rebuild`` of K needs one such decision.  (Several decisions may end as
      flat builds without a job: fewer jobs than decisions is fine.)  20 rocket-silo cells in a game that never decided to build a silo, or a cell begun at t = 1, fail here;
    * **the machines stood**: the cells of kind K cannot outnumber the machines of K in the trace's snapshots (their maximum over the game) + the REMOVE decisions of K
      + the entities the game lost;
    * **the technologies were done**: at its ``t_start`` the technologies of the snapshot at or after it (the lenient one) include one that unlocks the recipe of the cell's
      machine, of its kind's recipe and of every item the job spent, unless the item is in the start inventory or its recipe is enabled from the start;
    * **the parts were made**: the items the jobs spent (``items_spent``; failed jobs are undone) by the time a job began are at most the start inventory + the production
      statistic of the snapshot at or after it x 1.10 + 100, cumulatively per item.

    What it does NOT bind: a forger who forges the trace's action record, its snapshots' machine counts and statistics as well (the trace is the policy's own record, written
    by the same process that writes the counters).  What still binds that forger: the production and consumption statistics the counters are held to, the excess check of
    ``scripts/audit_trace.py`` (everything placed or in stock was produced), the finished research, and ``tests`` that compare the record with the game
    (``ground_ore``).  Reports the problems found (at most one per rule and kind)."""
    if not jobs or spec.logistics is None:
        return []
    import bisect
    from .spec import START_ITEMS
    gd = spec.gd
    stale = terminal_is_stale(tr)
    builds: dict[str, list[float]] = {}
    removes: dict[str, int] = {}
    prev = float(tr.start["t"])
    for s in sorted(tr.steps, key=lambda s: s["after"]["t"]):
        pre, prev = prev, float(s["after"]["t"])
        act = s["action"]
        if not s.get("valid", True):
            continue
        if act.startswith("build(") and act.endswith(")"):
            builds.setdefault(act[6:-1], []).append(pre)
        elif act.startswith("remove(") and act.endswith(")"):
            removes[act[7:-1]] = removes.get(act[7:-1], 0) + 1
    good = [tr.start] + [x["after"] for x in (tr.steps[:-1] if stale else tr.steps)]
    snaps = sorted((s for s in good if isinstance(s.get("produced"), dict)), key=lambda s: s["t"])
    ts = [float(s["t"]) for s in snaps]
    mach_max: dict[str, float] = {}
    for s in good:
        for kn, v in (s.get("machines") or {}).items():
            mach_max[kn] = max(mach_max.get(kn, 0.0), float(v))
    lost = math.ceil(max([float(s.get("losses", 0.0)) for s in good] + [0.0]))
    out: list[str] = []
    builder = real_builder_setting(tr.meta) is not None  # the meta says the real builder ran: every completed build job must say "e3", and no job may say it when the meta does not
    for j in jobs:
        done_build = j["status"] != "failed" and float(j["placements"]) > 0 and j.get("job_type") in (None, "build")
        if builder and done_build and j.get("executor") != "e3":
            out.append(f"job {j.get('job')}: the trace's meta says the real builder ran, but this completed build job's executor is {j.get('executor')!r}, not 'e3'")
            break
    for j in jobs:
        if not builder and j.get("executor") == "e3":
            out.append(f"job {j.get('job')}: the job record says executor 'e3' (the real builder), but the trace's meta does not say the real builder ran")
            break
    cells = sorted((j for j in jobs if j["status"] != "failed" and float(j["placements"]) > 0 and j.get("job_type") in (None, "build")), key=lambda j: float(j["t_start"]))
    by_kind: dict[str, list[dict]] = {}
    for j in cells:
        by_kind.setdefault(j["kind"], []).append(j)
    for kind, js in sorted(by_kind.items()):
        bt = sorted(builds.get(kind, []))
        for n, j in enumerate(js):
            have = bisect.bisect_right(bt, float(j["t_start"]) + JOB_START_TOL)
            if have <= n:
                out.append(f"job {j.get('job')}: the {n + 1}th cell of {kind} in the job log began at t={float(j['t_start']):.0f}s but the trace records only {have} valid BUILD decisions of it by then: "
                           "a cell no decision of the policy asked for")
                break
        cap = mach_max.get(kind, 0.0) + removes.get(kind, 0) + lost
        if len(js) > cap:
            out.append(f"the job log has {len(js)} cells of {kind} but the trace's snapshots never show more than {mach_max.get(kind, 0.0):g} machines of it "
                       f"({removes.get(kind, 0)} REMOVE decisions, {lost} entities lost)")
    for j in sorted((j for j in jobs if j["status"] != "failed" and float(j["placements"]) > 0 and j.get("job_type") == "rebuild"), key=lambda j: float(j["t_start"])):
        if not any(b <= float(j["t_start"]) + JOB_START_TOL for b in builds.get(j["kind"], [])):
            out.append(f"job {j.get('job')}: a rebuild of {j['kind']} at t={float(j['t_start']):.0f}s but the trace records no BUILD decision of it by then")
            break

    def unlocked(recipe: str | None, done: set[str]) -> bool:
        r = gd.recipes.get(recipe) if recipe else None
        return r is None or bool(r.enabled) or any(recipe in gd.techs[x].unlocks for x in done if x in gd.techs)

    spent: dict[str, float] = {}
    tech_done = parts_done = False
    have_techs = any("techs" in s for s in good)  # PRESENT, not non-empty: before the first research the list is empty.  A real game without the key is UNAUDITED (``jobs_evidence_missing``), not a finding
    for j in sorted((j for j in jobs if j["status"] != "failed"), key=lambda j: float(j["t_start"])):
        if not snaps:
            break
        i = min(bisect.bisect_left(ts, float(j["t_start"]) - 1e-6), len(snaps) - 1)
        hi = snaps[i]
        done = set(hi.get("techs", []))
        k = spec.kind_index.get(j["kind"])
        need = [] if k is None or j.get("job_type") not in (None, "build", "rebuild") else [spec.kinds[k].machine, spec.kinds[k].recipe]
        need += [it for it, v in j["items_spent"].items() if float(v) > 0 and it not in START_ITEMS]
        late = [x for x in need if x and not unlocked(x, done)] if have_techs else []  # a simulator trace records no technologies (it researches nothing): nothing to compare
        if late and not tech_done:
            tech_done = True
            out.append(f"job {j.get('job')} ({j['kind']}) began at t={float(j['t_start']):.0f}s but no technology unlocking {late[:3]} was done by then")
        for it, v in j["items_spent"].items():
            spent[it] = spent.get(it, 0.0) + float(v)
            if not parts_done and spent[it] > START_ITEMS.get(it, 0) + float(hi["produced"].get(it, 0.0)) * (1 + PRODUCED_UPPER) + COUNT_ABS:
                parts_done = True
                out.append(f"the jobs of the log had spent {spent[it]:g} {it} by t={float(j['t_start']):.0f}s (job {j.get('job')}) but the game's production statistic has {float(hi['produced'].get(it, 0.0)):g} "
                           "(and the start inventory the rest): parts that were never made")
    return out


def audit_real_moves(spec: MacroSpec, counters: list[dict], jobs: list[dict] | None) -> list[str]:
    """``real_moves`` against the cells of the game (docs/LOGI_EVAL.md section 5.1).  A positive ``real_moves`` count is the only positive evidence of
    real movement, so it must be backed by real entities the JOB RECORDS show: (1) some cell began by the report's ``t`` - a game
    without cells, a default game above all, has no real moves; (2) per item, ``real_moves`` is at most 1.10 x what those cells could physically have taken
    in and put out by then (``_RealCapacity``) + 100 per cell THAT HANDLES THE ITEM (an item no cell's recipe has: nothing); a ``connect`` job adds nothing to it (the belts carry what the cells make and take).  Without a jobs file (``jobs`` None) no cell is known, so any positive ``real_moves`` is a finding.
    Reports one problem (the first report that fails)."""
    caps = None
    for rec in counters:
        rm = {it: float(v) for it, v in (rec.get("real_moves") or {}).items() if float(v) > 0}
        if not rm:
            continue
        t = float(rec["t"])
        who = f"t={t:.0f}s: real_moves {sum(rm.values()):g} items"
        if spec.logistics is None:  # the job path exists only in the logistics variant: nothing of a default game is real, whatever a job log says
            return [f"{who}, but no cell or connection had been built by then (a default game has none: nothing there is real)"]
        if jobs is None:
            return [f"{who}, but there is no job log (X.jobs.jsonl) to show a cell or a connection that could have moved them"]
        caps = caps or _RealCapacity(spec, jobs)
        n, belts, cin, cout, n_in, n_out = caps.at_items(t)
        if n == 0:  # belts and pipes carry what cells make and take: a connect job alone is no mover and sizes nothing
            return [f"{who}, but no cell had been built by then" + (" (a connect job carries what cells make or take: without a cell there is nothing to carry)" if belts else "")]
        over = []
        for it, v in rm.items():
            ii = spec.item_index.get(it)
            cap = (1 + PRODUCED_UPPER) * (float(cin[ii]) + float(cout[ii])) + COUNT_ABS * max(int(n_in[ii]), int(n_out[ii])) if ii is not None else 0.0  # slack per cell that handles the item
            if v > cap:
                over.append(f"{it}: real_moves {v:g} exceeds the {cap:g} that the {n} cell(s) of the job log could have moved")
        if over:
            return [f"t={t:.0f}s: " + "; ".join(over[:4]) + (f" (and {len(over) - 4} more)" if len(over) > 4 else "")]
    return []


# ------------------------------------------------------------------------------------------------ the final report of a game
# ``RealBackend._close_game_records`` takes a last counters report when a game ends and, in a logistics game, aborts the running job so that it gets
# a record.  When either fails it writes a marker (``X.final_report_missing.json`` and ``job_stats["final_report_missing"]`` of the trace's meta):
# the counters end early and the job statistics may lack the running job.  A game of that backend also stamps ``final_report_forced`` in its
# meta (``scripts/play.py``): for such a game the last report lies at the end of the game, marker or none (``audit_coverage``, ``FINAL_REPORT_GAP_S``).
FINAL_REPORT_SUFFIX = ".final_report_missing.json"
MARKER_KEYS = ("what", "error", "last_report_t", "game_t")
# every file that sits next to a trace X.jsonl and belongs to ONE game of it: ``scripts/play.py`` and ``scripts/logi_eval.py`` delete them before a game
# of the same name, so that nothing of an earlier game is read with the new trace (a leftover X.jobs.jsonl: issue 13)
SIDECAR_SUFFIXES = (".logi.json", ".audit.txt", ".counters.jsonl", ".jobs.jsonl", ".counts.json", ".modlog.jsonl", FINAL_REPORT_SUFFIX, ".png", ".log")  # .png: play.py --render; .log: logi_eval's own log (fifth review, A7)


def move_aside(trace_path: str | Path, stamp: str | None = None, skip: tuple[str, ...] = ()) -> list[Path]:
    """Move an earlier game of the same name out of the way, the trace and its sidecars TOGETHER (fourth review, A9): ``scripts/play.py --name old`` used to delete the
    sidecars of the old game but leave its trace, which then audited as a game without counters.  Everything that exists of ``X.jsonl`` and ``SIDECAR_SUFFIXES`` goes into
    ``<dir>/replaced/X.<UTC time>/``; returns what was moved (empty: there was no earlier game).  The new trace is written over the (now absent) name at the end of the game."""
    import shutil
    import time
    p = Path(trace_path)
    found = [q for q in [p] + [sidecar_path(p, s) for s in SIDECAR_SUFFIXES if s not in skip] if q.exists()]  # ``skip``: suffixes the caller leaves alone (play.py leaves the ``.log`` that logi_eval holds open: it never writes one)
    if not found:
        return []
    base = p.parent / "replaced" / f"{p.stem}.{stamp or time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    dest, n = base, 1
    while dest.exists():
        dest, n = base.with_name(f"{base.name}-{n}"), n + 1
    dest.mkdir(parents=True)
    done: list[Path] = []
    for q in found:
        try:
            os.replace(q, dest / q.name)  # a rename, never a copy: a file another process holds open fails here and is still in ONE place (shutil.move would copy it and then fail to delete the original)
        except OSError as e:  # PermissionError: a sidecar open in another process; the earlier files go back so that nothing is half moved
            for r in reversed(done):
                try:
                    os.replace(dest / r.name, r)
                except OSError:
                    pass
            try:
                dest.rmdir()
            except OSError:
                pass
            raise OSError(f"cannot move the earlier game's file {q} aside ({type(e).__name__}: {e}): is it open in another process?  Nothing was moved; close it and start again") from e
        done.append(q)
    return found


def _check_marker(raw, name: str) -> dict:
    if not isinstance(raw, dict):
        raise ValueError(f"{name}: a JSON object with the keys {list(MARKER_KEYS)} is expected")
    if set(raw) != set(MARKER_KEYS):
        raise ValueError(f"{name}: the marker needs exactly the keys {list(MARKER_KEYS)}, has {sorted(raw)}")
    for k in ("what", "error"):
        if not isinstance(raw[k], str) or not raw[k].strip():
            raise ValueError(f"{name}: {k!r} must be a non-empty string, not {raw[k]!r}")
    for k in ("last_report_t", "game_t"):
        if raw[k] is not None:
            _num(raw[k], f"{name}: {k}")
    return dict(raw)


def load_final_report_marker(trace_path: str | Path, tr: "Trace | None" = None) -> dict | None:
    """The marker of a game whose final counters report or job abort failed, or None.  Two sources, either is enough: the sidecar
    ``X.final_report_missing.json`` (``what``, ``error``, ``last_report_t``, ``game_t``) and ``tr.meta["job_stats"]["final_report_missing"]`` (the error text only;
    ``what`` is then None).  A malformed marker (not JSON, wrong keys or types) is a ValueError: the trace is refused (exit 2), never read as 'no marker'.
    The result adds ``sources`` (where it was found)."""
    marker, sources = None, []
    p = sidecar_path(trace_path, FINAL_REPORT_SUFFIX)
    if p.exists():
        try:
            marker = _check_marker(json.loads(p.read_text(encoding="utf-8")), p.name)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise ValueError(f"{p.name}: not JSON text ({e})") from None
        sources.append(p.name)
    js = ((tr.meta if tr is not None else None) or {}).get("job_stats")
    if isinstance(js, dict) and "final_report_missing" in js:
        err = js["final_report_missing"]
        if not isinstance(err, str) or not err.strip():
            raise ValueError(f"the trace's meta job_stats.final_report_missing must be the error text (a non-empty string), not {err!r}")
        sources.append("the trace's meta (job_stats)")
        if marker is None:
            marker = {"what": None, "error": err, "last_report_t": None, "game_t": None}
    return None if marker is None else {**marker, "sources": sources}


def marker_text(marker: dict) -> str:
    """The marker's fields on one line (what the audit prints beside the verdict)."""
    return (f"the final counters report or job abort of the game FAILED: what={marker['what'] if marker['what'] is not None else 'not recorded (no sidecar)'}, "
            f"error={marker['error']!r}, last_report_t={marker['last_report_t']}, game_t={marker['game_t']} (from {', '.join(marker['sources'])}): "
            f"the counters do not cover the last stretch of the game")


def marker_hides_jobs(marker: dict | None) -> bool:
    """True when the running job's record may be missing from the job log: the marker's ``what`` names the job abort, or (marker from the trace's
    meta alone, which has only the error text) it cannot be ruled out."""
    return marker is not None and (marker["what"] is None or "job abort" in marker["what"])


def final_report_is_forced(trace_path: str | Path, tr: "Trace") -> bool:
    """True when the game's meta (or settings file ``X.logi.json``) says its backend always takes a report when the game ends
    (``final_report_forced``, stamped by ``scripts/play.py`` for the real backend of this version).  Older traces lack it and keep the 600 s rule.  The trace's
    own stamp and the settings file must AGREE (``resolve_forced``): a settings file that says false for a trace stamped true switched the one-second rule off."""
    settings: dict = {}
    lp = sidecar_path(trace_path, ".logi.json")
    if lp.exists():
        settings = json.loads(lp.read_text(encoding="utf-8"))
    return check_stamp(tr, resolve_forced(tr.meta or {}, settings))


def check_stamp(tr: "Trace", forced: bool = False) -> bool:
    """A trace whose header carries ``audit_revision`` (``record_episode`` stamps it together with ``snapshot_version``, in every trace it writes since the fourth review's
    fixes) but lacks ``snapshot_version`` has had its stamp deleted: the downgrade to the weaker version-1 rules is REFUSED (ValueError), not read as a version-1 trace
    (fourth review, A6).  The review suggested ``final_report_forced`` as the marker, but 7 of the genuine games we hold (slice P2 and the mw runs) carry it and
    no ``snapshot_version``: they were recorded by a play.py that stamped one and not the other.  A forger who deletes BOTH stamps still gets a version-1 audit,
    which never exits 0 (``audit_trace.py`` exit 4, ``logi_eval`` 'AUDITED UNDER VERSION 1 RULES').  Returns ``forced``."""
    if "audit_revision" in (tr.meta or {}) and "snapshot_version" not in (tr.meta or {}):
        raise ValueError("the header has an audit_revision (written together with snapshot_version by a version of the recorder that stamps both) but no snapshot_version: the stamp was removed")
    return forced


def forced_flag(src: dict) -> bool:
    '''``final_report_forced`` of a meta or settings dict: a boolean (absent: False); anything else is a ValueError (the trace is REFUSED), in every reader.'''
    v = src.get("final_report_forced", False)
    if not isinstance(v, bool):
        raise ValueError(f"final_report_forced must be true or false, not {v!r}")
    return v


def resolve_forced(meta: dict, settings: dict | None = None) -> bool:
    """``final_report_forced`` from the trace's meta and the settings file (``X.logi.json``) together: either alone decides, and when BOTH say it they must agree
    (a ValueError, so the trace is REFUSED, otherwise: a settings file ``false`` over the trace's own stamp ``true`` switched the one-second rule off).
    A value that is not a boolean is a ValueError in either."""
    settings = settings or {}
    in_meta, in_settings = "final_report_forced" in meta, "final_report_forced" in settings
    m = forced_flag(meta) if in_meta else None
    s = forced_flag(settings) if in_settings else None
    if m is not None and s is not None and m != s:
        raise ValueError(f"final_report_forced is {m} in the trace's meta (the backend stamped it) and {s} in the settings file: the trace's own stamp cannot be overridden")
    return bool(m if m is not None else s)


def is_scripted_skill(skill_hash) -> bool:
    """A job skill that is not a learned checkpoint: the oracle stub (``oracle``) or a scripted solver (a hash that starts ``solver:``, the real builder's ``solver:e3``).
    A solver is recorded by the trace meta (``real_builder``) and the job field ``executor``, never as a learned piece."""
    h = str(skill_hash)
    return h == "oracle" or h.startswith("solver:")


def scripted_pieces(jobs: list[dict] | None = None) -> dict[str, str]:
    """The piece table of a scripted-executor game (``scripts/play.py``): every piece ``scripted``, except ``cells``, whose identity is what the game's own
    job records say (``skill_hash``): the oracle stub and a scripted solver (``solver:...``) are ``scripted``; any other hash (a checkpoint, or ``unknown``) makes it ``learned:<hash>`` (several
    hashes joined with ``+``).  No jobs (none ran, or the simulator): the stub, as before."""
    out = {p: "scripted" for p in EXECUTOR_PIECES}
    ran = sorted({str(j["skill_hash"]) for j in jobs or [] if not is_scripted_skill(j["skill_hash"])})
    if ran:
        out["cells"] = "learned:" + "+".join(ran)
    return check_pieces(out)
