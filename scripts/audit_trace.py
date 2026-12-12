#!/usr/bin/env python3
"""Audit a real-game episode: could everything the agent owned and placed have come from the game?

    python scripts/audit_trace.py runs/play/real_scripted_s1234.jsonl

Reads the trace written by scripts/play.py (and the entity counts next to its picture, when
`--render` was used) and checks, from the game's own production statistics:

* no item is in the stockpile or standing on the map as an entity that was not produced
  (or part of the freeplay start inventory);
* the science packs produced cover the research that was completed;
* the rocket inputs and raw resources are of the expected order of magnitude;
* no action was invalid;
* (traces of the executor of docs/LEARNED_LOGISTICS.md slice E, with a ``.counters.jsonl`` next to them) the daemon moved
  no item in a scope the game declares real (``virtual_scope``): docs/LOGI_EVAL.md section 5.1;
* (traces recorded with the current play.py) the ore that left the ground, summed over the game's
  own resource entities before and after the episode, is at least the ore the agent reports mining.

The spec is chosen by the fingerprint the trace carries, among every variant of the table ``factorio_rl.trace.VARIANT_AXES`` (the logistics
stages, defence, research switching, the mask-only flags and the craft timing, alone and combined: ``factorio_rl.trace.spec_variants`` builds the
product, whose size is not repeated here).  A fingerprint none of them has is
refused with exit status 2: decoding it under another vocabulary would read the wrong items.  The one exception is a header WITHOUT ``spec_flags`` (recorded
before they existed) whose fingerprint is that of a table variant with another ``craft_ticks`` (1 to 600, e.g. ``--craft-ticks 60``): the timing does not change
the vocabulary, the spec is rebuilt from the fingerprint alone, and the audit says so.  A trace of a job setting of docs/MACRO_SPEC.md
section 10 carries the spec's flags in its header (``meta["spec_flags"]``): the spec is rebuilt from them, and refused (exit 2) when they do not give the fingerprint.

* (with counters) the minimum ``virtual_scope`` is that of the game's EXECUTOR STEP (R0 to R6, docs/SCRIPTED_EXECUTOR.md section 7.2) when
  its settings (``X.logi.json`` or the trace's ``meta``: ``executor_step``, ``no_repairs`` (an operator label) for R5, ``skill_checkpoint``) say it; a
  ``caps_off`` in the settings is refused (the caps-off setting belongs to the spec); a trace
  without one is audited as before (keyed on the spec alone); a step that does not fit the spec is refused (exit 2);
* (with counters) the daemon's other keys against the declared abstractions (``other_moves``, ``cleared``; ``cheat`` always fails), and
  the counters cover the game (reports inside it, at most 600 s apart, the last within 600 s of its end; within 1 s for a trace stamped
  ``final_report_forced``, which a real game of this version always is, unless the game's final-report marker explains the missing report: UNAUDITED,
  below) and agree with the trace's production statistics
  (``factorio_rl.trace.audit_coverage``);
* (with counters) the daemon's moves cannot be hidden: what machines consumed is at most 1.10 x (what the daemon put in plus what the real cells of
  ``X.jobs.jsonl`` could physically have delivered, of the items those cells handle) plus the character's hand crafts; a machine-made item's
  ``daemon_removed`` is at least 90 % of what the machines made that the character and the cells did not take out, less what their output slots can
  hold; ``real_moves`` needs cells (or connections) in the job log and is bounded, per item, by what the cells that handle the item could have moved
  (``audit_coverage``, ``audit_real_moves``; docs/LOGI_EVAL.md section 5.1);
* (traces of snapshot version 2, recorded since slice P3: ``meta["snapshot_version"]`` and a ``consumed`` table in every snapshot) the counters'
  ``path.consumed`` of EVERY item, burnt fuel and fluids included, is at least 98 % of the game's own consumption statistic, and fluids are held to the
  daemon's counted share of their flow; older traces keep the rules they were audited under (a recipe floor on consumption, fluids and fuel unbounded);
* ``X.final_report_missing.json`` (or ``job_stats.final_report_missing`` in the trace's meta), which ``RealBackend`` writes when a game's last
  counters report or the abort of its running job failed: the counters do not cover the game, so the status is UNAUDITED (exit 3, not a pass), the
  marker's fields are printed, and a marker that names the job abort (or cannot say) also flags the job statistics as INCOMPLETE.  A malformed
  marker (or a malformed jobs file) is refused with exit 2.

* a trace audited under the version-1 rules (no ``consumed`` statistic: recorded before slice P3, or a version-2 trace whose stamp and tables were deleted) prints
  "audited under version 1 rules (weaker)" and exits 4, not 0: the version-1 rules leave fuel and fluids unbounded and hide far more (docs/LOGI_EVAL.md 5.1).  ``--allow-v1`` turns
  that 4 into 0 for a caller that knows what it is looking at (the line is still printed).  A trace whose header carries
  ``audit_revision`` (written together with ``snapshot_version`` by the recorder) but has no ``snapshot_version`` is REFUSED (2): the downgrade by deleting the stamp is not read as a version-1 trace;
* a NaN, an Infinity or a negative number in a snapshot's tables is REFUSED (2); the trace's own statistics must be finite, non-decreasing and consistent with each other
  through the recipes (``audit_statistics``), and the job log must agree with the trace (``audit_jobs_vs_trace``): findings (1).

Exit status (the worst over the traces wins: 2 over 1 over 3 over 4 over 0): 1 if an item exceeds what was produced (or the daemon moved
items in a real scope, the game's virtual_scope lacks a class its variant must declare, the counters do not cover the game, or they hide the
daemon's moves);
2 if a trace could not be audited (unknown fingerprint, unreadable counters, a malformed final-report marker or jobs file); 3 if a logistics-variant
trace has no counters, or ANY trace has an empty counters file, or the game's final-report marker exists: it is UNAUDITED (the evidence is incomplete,
nothing is claimed wrong), which is not a pass and must not be quoted as one (scripts/logi_eval.py gives the same verdict for the same files); 4 if the counters passed only
under the version-1 rules (above; 0 with ``--allow-v1``).  A game that lost machines (the mod's log counts fewer than the decisions leave) and was recorded with a mod
 older than lua_version 6 is exit 1 when the game has enemies (the spec is the defence spec, or the header says ``enemies``) and the trace's own counts show a machine that holds a fluid gone (the fluid that left with
 it is not measured); ``--allow-old-evidence-losses`` audits it as before and prints, on a separate line before the executor step, upper bounds of what may have left with the lost machines (per fluid, and the
 solids that destroyed machines held).  A header that contradicts the spec the fingerprint names is a finding.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorio_rl.spec import START_ITEMS  # noqa: E402
from factorio_rl.envs.micro_levels import SCENERY_CHEST  # noqa: E402
from factorio_rl.trace import (audit_modlog, fluid_hiding_note, jobs_witness, Trace, UnknownFingerprint, audit_counters, check_trace_numbers, jobs_evidence_missing, rules_version, evidence_log_consistent, counters_state, describe_variant, final_report_is_forced,  # noqa: E402
                               load_counters, load_final_report_marker, load_jobs, marker_hides_jobs, marker_text, run_settings, sidecar_path,
                               spec_for_trace, spec_variants, terminal_is_stale, AUDIT_REVISION)

NON_MACHINE_ENTITIES = ("wooden-chest", "iron-chest", "small-electric-pole", "medium-electric-pole")


def main() -> int:
    args = [a for a in sys.argv[1:] if a not in ("--allow-v1", "--allow-old-evidence-losses")]
    allow_v1 = "--allow-v1" in sys.argv[1:]
    allow_old_losses = "--allow-old-evidence-losses" in sys.argv[1:]  # eleventh review: a game that lost machines, recorded with a mod older than lua_version 6, is refused unless this is given
    if not args:
        print(__doc__)
        return 2
    worst = 0
    rank = {0: 0, 4: 1, 3: 2, 1: 3, 2: 4}  # 2 (refused) over 1 (finding) over 3 (unaudited) over 4 (version-1 pass) over 0
    bump = lambda w, c: c if rank[c] > rank[w] else w
    for arg in args:
        path = Path(arg)
        tr = Trace.load(path)
        try:
            check_trace_numbers(tr)  # NaN, Infinity, negative numbers: REFUSED here, not a traceback below
        except ValueError as e:
            print(f"{path.name}: REFUSED: {e}", file=sys.stderr)
            worst = bump(worst, 2)
            continue
        try:
            spec = spec_for_trace(tr)  # the variant the trace was recorded with
        except UnknownFingerprint as e:
            print(f"{path.name}: REFUSED: {e}", file=sys.stderr)
            worst = bump(worst, 2)
            continue
        try:
            ex = run_settings(path, tr)  # the executor step the game ran at, when its settings say (X.logi.json or the trace's meta)
        except ValueError as e:
            print(f"{path.name}: REFUSED: {e}", file=sys.stderr)
            worst = bump(worst, 2)
            continue
        if not (tr.meta or {}).get("spec_flags") and spec.fingerprint not in spec_variants(spec.gd):
            print(f"{path.name}: note: the header has no spec_flags and the fingerprint is none of the table's: the spec is the table's variant with craft_ticks={spec.craft_ticks} "
                  f"({describe_variant(spec)}), found by search and checked against the fingerprint")
        try:  # the marker of a failed final report (sidecar or trace meta) and whether this game's backend always forces one: a malformed one is refused
            marker = load_final_report_marker(path, tr)
            forced = final_report_is_forced(path, tr)  # also REFUSES a real-game trace that says it was written by a stamping version of play.py and has no snapshot_version
        except ValueError as e:
            print(f"{path.name}: REFUSED: {e}", file=sys.stderr)
            worst = bump(worst, 2)
            continue
        if marker:
            worst = bump(worst, 3)  # incomplete evidence: never a pass; a finding below (1) still outranks it
        # the last snapshot of a finished episode taken before the reset (``"final": True``) is complete; an older trace (and an env without the
        # on_episode_end hook) has a reconstructed one that repeats the step before it, so the one before that is the last complete snapshot
        end = tr.steps[-1]["after"] if tr.steps[-1].get("final") or len(tr.steps) < 2 else tr.steps[-2]["after"]
        final = tr.steps[-1]["after"]
        placed: dict[str, float] = defaultdict(float)
        for kind, n in end["machines"].items():
            placed[kind.split(":")[0]] += n
        counts_path = path.with_suffix(".counts.json")
        have_counts = counts_path.exists()
        if have_counts:
            for ent, n in json.loads(counts_path.read_text()).items():
                if ent in NON_MACHINE_ENTITIES:
                    placed[ent] += n
        excess = []
        grants = 0  # the job protocol's free depot chests (docs/EXECUTOR.md 14.3: the executor grants, at every job, a chest of the level's scenery type, which stands in the cell): not produced by anything
        jpath0 = sidecar_path(path, ".jobs.jsonl")
        if spec.logistics and jpath0.exists():
            grants = sum(1 for ln in jpath0.read_text(encoding="utf-8").splitlines() if ln.strip())
        for item in spec.items:
            got = START_ITEMS.get(item, 0) + end["produced"].get(item, 0.0)
            used = end["stock"].get(item, 0.0) + placed.get(item, 0.0)
            if item == SCENERY_CHEST:
                got += grants  # (a game with 10 jobs has up to 10 such chests that no machine made: review of issue 40, fix 7; the free-chest excess was reported on every --job-materials game)
            if used > got + 1e-6:
                excess.append((item, used, got))
        done = set(final.get("techs", []))  # a trace without the key is not a traceback: the job-log rules then call it UNAUDITED (jobs_evidence_missing)
        need = {p: sum(float(spec.tech_packs[t, spec.item_index[p]] * spec.tech_cost[t]) for t in range(spec.n_techs) if spec.techs[t] in done)
                for p in spec.science_packs}
        made = {p: end["produced"].get(p, 0.0) for p in spec.science_packs}
        short = {p: (made[p], need[p]) for p in need if made[p] + 1e-6 < need[p]}
        print(f"{path.name}: {len(tr.steps)} decisions, {final['t'] / 3600:.2f} game hours, launched={final['launched']}, "
              f"{len(done)}/{spec.n_techs} technologies, invalid actions {sum(1 for s in tr.steps if not s['valid'])}")
        print(f"  items owned or placed beyond start + produced: {excess if excess else 'none'}" + (f" (the {SCENERY_CHEST} count allows the {grants} depot chests the job protocol granted, one per job)" if grants else "")
              + ("" if have_counts else "   (no .counts.json: chests and poles on the map not included)"))
        print(f"  science packs produced vs needed for the completed research: "
              + ", ".join(f"{p.replace('-science-pack', '')} {int(made[p])}/{int(need[p])}" for p in need)
              + (f"   SHORT: {short}" if short else ""))
        print("  placed / produced (+start): " + ", ".join(
            f"{i} {int(n)}/{int(START_ITEMS.get(i, 0) + end['produced'].get(i, 0))}" for i, n in sorted(placed.items(), key=lambda kv: -kv[1])[:10]))
        print("  mined: " + ", ".join(f"{i} {int(end['produced'].get(i, 0)):,}" for i in ("iron-ore", "copper-ore", "coal", "stone", "crude-oil"))
              + " | rocket inputs: " + ", ".join(f"{i} {int(end['produced'].get(i, 0))}" for i in ("processing-unit", "low-density-structure", "rocket-fuel")))
        g = tr.meta.get("ground_ore") or {}
        bad_ground = False
        import math as _math
        _ground_vals = [v for k in ("start", "end") for v in (g.get(k) if isinstance(g.get(k), dict) else {}).values()] if isinstance(g, dict) else []
        _ground_keys = [r for r in ("iron-ore", "copper-ore", "coal", "stone")]
        _ground_short = isinstance(g, dict) and "start" in g and "end" in g and isinstance(g["start"], dict) and isinstance(g["end"], dict) and any(r not in g[k] for k in ("start", "end") for r in _ground_keys)  # seventh review, 7-A7: a missing key was a KeyError
        if not isinstance(g, dict) or _ground_short or any(not isinstance(v, (int, float)) or isinstance(v, bool) or not _math.isfinite(v) for v in _ground_vals) or any(k in g and not isinstance(g[k], dict) for k in ("start", "end")):
            print("  ground truth: REFUSED: meta.ground_ore is not a table of finite numbers for iron-ore, copper-ore, coal and stone, start and end (NaN, infinity, text or a missing key): the header was edited")  # fifth review, A7: a NaN used to end in a traceback; seventh review, 7-A7: so did a string or a missing key
            worst = bump(worst, 2)
            g = {}
        if "start" in g and "end" in g:
            # executor-independent: what left the ground (the game's resource entities) vs what the agent says it mined
            rows = []
            for res in ("iron-ore", "copper-ore", "coal", "stone"):
                removed = g["start"][res] - g["end"][res]
                mined = final["produced"].get(res, end["produced"].get(res, 0.0)) if final.get("produced") else end["produced"].get(res, 0.0)
                rows.append(f"{res} {int(removed):,} removed / {int(mined):,} mined")
                if mined > removed + 5:  # more ore in the factory than left the ground
                    bad_ground = True
            print("  ground truth: " + "; ".join(rows) + ("   MORE MINED THAN REMOVED" if bad_ground else ""))
        scope_problems: list[str] = []
        v1_pass = False
        counters_path = sidecar_path(path, ".counters.jsonl")
        try:
            state = counters_state(counters_path)
        except UnicodeDecodeError as e:  # bytes that are not UTF-8: unreadable, like a malformed line (not a crash)
            print(f"  daemon scopes: REFUSED: {counters_path.name} is not UTF-8 text ({e})")
            worst = bump(worst, 2)
            continue
        if state == "present":
            try:
                counters = load_counters(counters_path, spec.gd.items)
            except ValueError as e:
                print(f"  daemon scopes: REFUSED: {e}")
                worst = bump(worst, 2)  # unreadable records are not a pass and not a finding: the trace could not be audited
                continue
            jpath = sidecar_path(path, ".jobs.jsonl")
            try:
                jobs = load_jobs(jpath, spec.items, spec.kind_index) if jpath.exists() else None  # the cells the real_moves and the conservation checks rest on
                mpath = sidecar_path(path, ".modlog.jsonl")
                modlog = mpath.read_text(encoding="utf-8") if mpath.exists() else None  # the mod's own chained log (version 3 traces)
                loss_notes: list[str] = []
                scope_problems = audit_counters(spec, tr, counters, ex["executor_step"], jobs=jobs, final_forced=forced, final_marked=bool(marker), modlog=modlog, allow_old_losses=allow_old_losses, notes=loss_notes,
                                                caps_off=ex["caps_off"], no_repairs=ex["no_repairs"], skill_checkpoint=ex["skill_checkpoint"])
            except (ValueError, UnicodeDecodeError) as e:  # a step that does not fit the spec (R1 or later with the default MDP, R0 with a logistics variant)
                print(f"  daemon scopes: REFUSED: {e}")
                worst = bump(worst, 2)
                continue
            if terminal_is_stale(tr):
                print("  note: the last snapshot of this trace repeats the step before it (recorded before the final snapshot was taken): counter reports "
                      "inside the last decision are not compared against the game's statistics")
            for n_ in loss_notes:
                print("  " + n_)
            print(f"  executor step: {ex['executor_step'] or 'not recorded (the minimum virtual_scope is keyed on the spec alone)'}")
            if ex["executor_step"] is None and spec.logistics:
                print("  note: step not recorded, audited under the R1 rule (it becomes a failure once the executor writes the step into the counters line)")
            if ex["no_repairs"]:
                print("  note: no repairs (an operator label until the executor writes it: the game is labelled so, the audit relaxes `repairs` at R5 on it)")
            rv = rules_version(tr)
            _stamp = (tr.meta or {}).get("snapshot_version")
            _stamped = f"{_stamp} (stamped; the content is of version {rv}: a finding)" if isinstance(_stamp, int) and not isinstance(_stamp, bool) and _stamp != rv else str(rv)  # fix 4: a stamp finding names the STAMP
            print(f"  audit rule set: snapshot version {_stamped}, revision {AUDIT_REVISION} (" + ("the game's own consumption statistic bounds consumption, fuel and fluids included" + ("; the mod's measured output-slot and fluid-box contents bound the removals and the fluid balance" if rv >= 3 else "") if rv >= 2 else "the recipe floor; fuel and fluids unbounded: a game recorded before `consumed`, weaker evidence") + ")")
            _fn = fluid_hiding_note(spec, tr, bool(modlog is not None and rv >= 3 and not audit_modlog(spec, tr, modlog, jobs, True)))
            if _fn:  # review of issue 40, fix 3: say what the fluid rules leave open
                print("  fluids: " + _fn)
            if jobs is not None:  # fifth review, A3: what the job log can be trusted for
                _w, _why = jobs_witness(tr, jobs, modlog, spec)
                print("  job log: " + ("witnessed by the mod's own log (job_start / job lines agree with X.jobs.jsonl): " + _why if _w else f"job log not independently witnessed ({_why}); "
                                       + ("the cells it lists are credited for real_moves only as before, and the residual of the virtual share covers it" if tr.backend == "real" else "no cell is credited from it")))
            if rv >= 3:
                print("  evidence: " + ("consistent with the mod's unsigned log (X.modlog.jsonl): the trace's decisions and evidence agree with it; the log is not signed and was collected by the recorder's own process, so the version 2 residual thresholds apply (docs/LOGI_EVAL.md 5.6)" if evidence_log_consistent(spec, tr, modlog)
                                        else ("NOT LOG-CONSISTENT: there is no mod log (X.modlog.jsonl) to compare the trace's evidence with" if modlog is None else "NOT LOG-CONSISTENT: the mod's log disagrees with the trace (the findings above)")
                                        + "; the version 2 residual thresholds apply"))
            if rv < 2:
                print("  audited under version 1 rules (weaker): " + ("the findings below stand" if scope_problems else "no finding, but the version-1 rules bound neither fuel nor fluids and the consumption statistic is not there to hold the counters to") + (" (exit 0 under --allow-v1)" if allow_v1 else " (exit 4; --allow-v1 makes it 0)"))
                v1_pass = not scope_problems
            lacking = jobs_evidence_missing(tr, jobs)
            if lacking:
                print("  daemon scopes: UNAUDITED (" + "; ".join(lacking) + ")")
                worst = bump(worst, 3)
            ok_text = ("no item moved in a real scope, every class the variant must declare virtual is declared, "
                       + ("but the game's final-report marker says its counters do not cover the game" if marker else "and the counters cover the game"))
            print(f"  daemon scopes: {len(counters)} reports, virtual_scope {len(counters[-1]['virtual_scope'])} classes"
                  + ("   " + "; ".join(scope_problems) if scope_problems else "   " + ok_text))
        elif spec.logistics or state == "empty" or forced:  # an empty file says "there were counters" and holds none: unaudited in every variant, and a game of a backend that always writes them
            print(f"  daemon scopes: UNAUDITED (variant {describe_variant(spec)}: the counters file is {state}" + (", and this game's backend always writes counters" if forced and not spec.logistics else "") + ")")
            worst = bump(worst, 3)
        if marker:
            print(f"  FINAL REPORT MISSING: {marker_text(marker)}")
            print("  daemon scopes: UNAUDITED (the evidence is incomplete: a game whose final report is missing is not audited, whatever the rest says)")
            if marker_hides_jobs(marker):
                print("  job statistics: INCOMPLETE (the running job's record may be missing from the job log: "
                      + ("the marker names the job abort" if marker["what"] is not None else "the marker comes from the trace's meta and does not say which step failed")
                      + "); do not quote them as complete")
        worst = bump(worst, 1 if (excess or short or bad_ground or scope_problems) else (4 if v1_pass and not allow_v1 else 0))
    return worst


if __name__ == "__main__":
    sys.exit(main())
