#!/usr/bin/env python3
"""Play one macro-level episode with a policy on either backend and record its trace.

    # scripted strategist in the simulator
    .venv/bin/python scripts/play.py --backend sim --policy scripted
    # a trained checkpoint (sampled, as trained) in the REAL game, with a picture of the factory
    .venv/bin/python scripts/play.py --backend real --policy ckpt:runs/x/ckpt_latest.pt --render
    # random valid actions (baseline)
    .venv/bin/python scripts/play.py --backend sim --policy random --max-hours 2

Writes runs/play/<name>.jsonl (the trace; see factorio_rl/trace.py), prints the milestone
timeline and the reward decomposition.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv  # noqa: E402
from factorio_rl.spec import JOB_SETTINGS, LOGISTICS_SELECTABLE, MacroCodec, MacroSpec  # noqa: E402
from factorio_rl.trace import SIDECAR_SUFFIXES, move_aside, record_episode, sidecar_path  # noqa: E402


def make_backend(kind: str, spec: MacroSpec, codec: MacroCodec, a: argparse.Namespace):
    if kind == "sim":
        from factorio_rl.sim.factory_sim import FactorySim

        table = None
        if spec.builder_jobs:  # the simulator's jobs take the time of a duration table (docs/SIM.md section 14), as in train_macro
            from factorio_rl.sim.durations import DurationTable

            try:
                table = DurationTable.load(a.duration_table)  # None: the shipped prior
            except (OSError, ValueError) as e:  # a missing file, bad JSON, a DurationError
                raise SystemExit(f"--duration-table {a.duration_table or '(the shipped prior)'}: {e}") from e
        return FactorySim(spec, 1, codec.device, None, seed=a.seed, **({"duration_table": table} if table is not None else {}))
    if kind == "real":
        from factorio_rl.envs.real_backend import RealBackend, RealConfig
        from factorio_rl.exec_builder import BuilderConfig

        executor = {"disable_pollution": not a.enemies}
        if a.ore_radius:
            executor["ore_radius"] = a.ore_radius
        if a.min_wells:
            executor["min_wells"] = a.min_wells
        if a.hand_window:
            executor["hand_window"] = a.hand_window
        if a.fair_share:
            executor["fair_share"] = True
        return RealBackend(spec, 1, instance_ids=[a.instance], seed=a.seed,
                           cfg=RealConfig(map_gen={"enemies": a.enemies}, map_preset=getattr(a, "map_preset", None), executor=executor, measure_logistics=bool(spec.logistics), record_log=not getattr(a, "no_record_log", False),  # record_log: the mod's evidence and its own chained log, for the audit
                                          builder=(BuilderConfig(place_ticks=getattr(a, "place_ticks", None)) if getattr(a, "real_builder", False) else None)))
    raise ValueError(kind)


def trained_with(ckpt: str) -> str:
    """The spec options of the run a checkpoint belongs to, from the ``run.json`` beside it ('' when there is none): what to say when the
    checkpoint's fingerprint is not the one of the options given (issue 46: a run with job settings named nothing but two hashes)."""
    import json

    try:
        st = json.loads((Path(ckpt).parent / "run.json").read_text()).get("settings") or {}
    except (OSError, ValueError):
        return ""
    flags = ("defence", "research_switch", "force_research", "craft_cap", "force_launch", *JOB_SETTINGS)
    opts = ["--" + n.replace("_", "-") for n in flags if st.get(n)]
    if st.get("logistics") not in (None, "none"):
        opts.append(f"--logistics {st['logistics']}")
    if st.get("craft_ticks") is not None:
        opts.append(f"--craft-ticks {st['craft_ticks']}")
    said = f"its run.json names the spec options {' '.join(opts)}" if opts else "its run.json names no spec option (the default MDP)"
    if any(st.get(n) for n in JOB_SETTINGS if n != "landfill"):
        said += "; job settings play with --backend sim only (the real backend does not run them yet)"
    return f"\n{said}"


def make_policy(name: str, spec: MacroSpec, env: MacroVecEnv, a: argparse.Namespace):
    """-> callable(raw, mask, obs) -> actions [B]"""
    if name == "random":
        g = torch.Generator(device=env.device).manual_seed(a.seed)
        return lambda raw, mask, obs: torch.multinomial(mask.float(), 1, generator=g)[:, 0]
    if name == "scripted":
        from factorio_rl.baselines.scripted import ScriptedStrategist

        from factorio_rl.baselines.scripted import ScriptedConfig

        strat = ScriptedStrategist(spec, ScriptedConfig(job_materials=bool(getattr(a, "job_materials", False)),
                                                        bill_idle_patience=bool(getattr(a, "bill_idle_patience", False))))
        return lambda raw, mask, obs: strat.act(raw, mask)
    if name.startswith("ckpt:"):
        from factorio_rl.agent.model import Policy

        try:
            pol = Policy.load(name[5:], device=env.device, spec=spec, seed=a.seed)
        except ValueError as e:
            if "was trained for spec" not in str(e):
                raise
            raise SystemExit(f"{name[5:]}: {e}{trained_with(name[5:])}") from e
        if pol.obs_dim is not None and pol.obs_dim != env.obs_dim:
            hint = {1: "it was trained with --env-cfg step_limit_terminal=True: add --step-limit-terminal",
                    -1: "it was trained without step_limit_terminal: drop --step-limit-terminal"}.get(pol.obs_dim - env.obs_dim, "")
            raise SystemExit(f"{name[5:]} expects observations of {pol.obs_dim} features, this environment gives {env.obs_dim}"
                             + (f" ({hint})" if hint else ""))
        # Trained policies are stochastic and must be sampled: the arg-max of the same network
        # gets stuck repeating a quick no-op-like action (measured: 2/256 launches vs 237/256).
        return lambda raw, mask, obs: pol.act(obs, mask, deterministic=a.greedy)
    raise ValueError(f"unknown policy {name!r} (random | scripted | ckpt:<path>)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("sim", "real"), default="sim")
    ap.add_argument("--policy", default="scripted")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--instance", type=int, default=1, help="Factorio instance id for the real backend")
    ap.add_argument("--max-hours", type=float, default=12.0, help="game-time limit")
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--greedy", action="store_true", help="arg-max instead of sampling a checkpoint policy (not recommended)")
    ap.add_argument("--sample", action="store_true", help=argparse.SUPPRESS)  # kept for compatibility: sampling is the default
    ap.add_argument("--name", default=None)
    ap.add_argument("--min-wells", type=int, default=0,
                    help="real backend: the executor widens its oil search until it knows this many wells (0: its default, 8; "
                         "docs/PPO.md section 13)")
    ap.add_argument("--ore-radius", type=int, default=0, help="real backend: override the executor's ore survey radius (0: its default, which widens by itself)")
    ap.add_argument("--hand-window", type=float, default=0.0, metavar="SECONDS",
                    help="real backend: products that came into the stockpile within the last SECONDS are not fed to machines yet, so hand crafts can take "
                         "them first, as in the simulator (5: its sub-step; 0, the default: the logistics daemon hands them on at once; docs/EXECUTOR.md section 4)")
    ap.add_argument("--fair-share", action="store_true",
                    help="real backend: an ingredient the stock cannot give every machine is shared in proportion to what each draws at full speed, as in the "
                         "simulator (default: whole crafts in rotating order, first come first served; docs/EXECUTOR.md section 4)")
    ap.add_argument("--defence", action="store_true", help="use the defence MDP, MacroSpec(defence=True) (needed for policies trained with --defence)")
    ap.add_argument("--research-switch", action="store_true",
                    help="use the MDP with research switching, MacroSpec(research_switch=True) (needed for policies trained with "
                         "--research-switch; not for --policy scripted, which does not know it)")
    ap.add_argument("--logistics", choices=LOGISTICS_SELECTABLE, default=None,
                    help="use the logistics MDP, MacroSpec(logistics=...) (needed for policies trained with --logistics; "
                         "docs/MACRO_SPEC.md section 10: which of the measured features are filled depends on the backend and on "
                         "RealConfig.measure_logistics (this script sets it with the real backend); the others read zero, which means 'not measured')")
    ap.add_argument("--force-research", action="store_true",
                    help="use the MDP in which idle laboratories must start a research that can run, MacroSpec("
                         "force_research=True) (needed for policies trained with --force-research)")
    ap.add_argument("--craft-cap", action="store_true",
                    help="MacroSpec(craft_cap=True): no hand craft of an item at its stock cap (policies trained with --craft-cap)")
    ap.add_argument("--force-launch", action="store_true",
                    help="MacroSpec(force_launch=True): a ready rocket is launched (policies trained with --force-launch)")
    ap.add_argument("--craft-ticks", type=int, default=None, metavar="TICKS",
                    help="MacroSpec(craft_ticks=TICKS): game ticks a CRAFT decision lasts (policies trained with "
                         "--craft-ticks; default 30)")
    ap.add_argument("--builder-jobs", action="store_true",
                    help="simulator: MacroSpec(builder_jobs=True), BUILD, REMOVE and CONNECT are jobs of one builder (policies trained with "
                         "--builder-jobs; docs/MACRO_SPEC.md section 10).  The real backend does not run the job settings yet")
    ap.add_argument("--remove", action="store_true", help="simulator, with --builder-jobs: MacroSpec(remove=True), the REMOVE actions")
    ap.add_argument("--bill", action="store_true", help="simulator, with --builder-jobs: MacroSpec(bill=True), a BUILD is charged the bill of its cell")
    ap.add_argument("--cliffs", action="store_true", help="simulator: MacroSpec(cliffs=True), cliff explosives join the vocabulary")
    ap.add_argument("--caps-off", action="store_true", help="simulator: MacroSpec(caps_off=True), no stock caps")
    ap.add_argument("--landfill", action="store_true",
                    help="MacroSpec(landfill=True): a BUILD is charged the landfill its pole line takes to cross water (policies trained with --landfill; "
                         "both backends; docs/MACRO_SPEC.md section 10.10)")
    ap.add_argument("--duration-table", default=None, metavar="PATH",
                    help="simulator, with --builder-jobs: the duration table (JSON, factorio_rl/sim/durations.py) of the jobs; default: the shipped "
                         "prior.  The table is not part of the spec: a policy may be played on another table than it was trained on, and the "
                         "trace header records which (job_meta)")
    ap.add_argument("--step-limit-terminal", action="store_true",
                    help="EnvConfig(step_limit_terminal=True): the decision budget used is part of the observation (policies "
                         "trained with --env-cfg step_limit_terminal=True; play them with the --max-steps of their training)")
    ap.add_argument("--enemies", action="store_true", help="real backend: generate the map with biters and leave pollution on")
    ap.add_argument("--map-preset", default=None, metavar="NAME",
                    help="real backend: one of the game's map presets (e.g. death-world, rail-world; the dump's map-gen-presets), applied "
                         "over this project's map generator (factorio_rl/map_presets.py); the trace header records it")
    ap.add_argument("--no-record-log", action="store_true", help="real backend: do not record the mod's evidence and chained log (the trace is then of snapshot version 2; the header says record_log false)")
    ap.add_argument("--render", action="store_true", help="real backend: save a picture of the final factory")
    ap.add_argument("--render-radius", type=int, default=600)
    ap.add_argument("--job-materials", action="store_true",
                    help="real backend, --logistics inserters, --policy scripted: the strategist crafts a furnace cell's bill and waits for the builder, so that furnace "
                         "BUILDs run as jobs (docs/SCRIPTED_EXECUTOR.md 8, O).  Off by default: not yet shown to launch in 20 h games (docs/EXECUTOR.md 14.4)")
    ap.add_argument("--bill-idle-patience", action="store_true",
                    help="with --job-materials: the strategist's patience for a job's bill counts from the builder's last busy decision, not while the builder "
                         "works (ScriptedConfig.bill_idle_patience, bill_wait_cap; docs/SCRIPTED_EXECUTOR.md section 8).  Off by default")
    ap.add_argument("--real-builder", action="store_true",
                    help="real backend, with --job-materials: a furnace cell's BUILD is built by the character walking, mining and placing it, from a plan of the "
                         "cell and trip solvers on the map around the site (docs/EXECUTOR.md 15, slice E3).  Off by default: the R1 job")
    ap.add_argument("--place-ticks", type=int, default=None, metavar="TICKS",
                    help="with --real-builder: game ticks a placement is charged (a header parameter; default: the data file's designed value, 30)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    if a.hand_window and a.backend != "real":
        ap.error("--hand-window is a setting of the real backend's executor")
    if a.fair_share and a.backend != "real":
        ap.error("--fair-share is a setting of the real backend's executor")
    if a.place_ticks is not None and not a.real_builder:
        ap.error("--place-ticks needs --real-builder")
    if a.bill_idle_patience and not a.job_materials:
        ap.error("--bill-idle-patience needs --job-materials (it changes how long the strategist waits for a job's bill)")
    if a.real_builder and not a.job_materials:
        ap.error("--real-builder needs --job-materials (the jobs it builds are the furnace cells' BUILDs)")
    if a.craft_ticks is not None and a.craft_ticks < 1:  # as train_macro.py: 0 is not a way to say "the default"
        ap.error(f"--craft-ticks must be at least 1, got {a.craft_ticks} (leave the option out for the default)")
    if a.name is not None and (not a.name or a.name in (".", "..") or any(c in a.name for c in "/\\:") or ".." in a.name):  # the name builds the trace path and the sidecar names that are deleted before the run
        ap.error(f"--name {a.name!r} must be a plain file name: no path separator, no '..'")
    if a.job_materials and not (a.backend == "real" and a.logistics == "inserters" and a.policy == "scripted"):
        ap.error("--job-materials needs --backend real --logistics inserters --policy scripted (the simulator's jobs are the spec's builder_jobs)")
    jobs = {n: bool(getattr(a, n)) for n in JOB_SETTINGS}
    jobs_set = ", ".join("--" + n.replace("_", "-") for n in JOB_SETTINGS if jobs[n])
    real_no = ", ".join("--" + n.replace("_", "-") for n in JOB_SETTINGS if jobs[n] and n != "landfill")  # (the executor runs the landfill setting)
    if real_no and a.backend == "real":
        # docs/MACRO_SPEC.md section 10 ("what waits for the real backend"): the mod does not decode REMOVE or CONNECT, the executor does not take the
        # spec's bill from the stock, has no use for cliff explosives and keeps its stock caps, and the backend reports no pending job.  A game
        # recorded under such a spec would carry the settings in its header and have played none of them.
        ap.error(f"{real_no}: the real backend does not run the job settings yet (docs/MACRO_SPEC.md section 10).  Play the policy with "
                 f"--backend sim, or evaluate it with python -m factorio_rl.train_macro --resume <run> --eval-only")
    if a.duration_table is not None and not a.builder_jobs:
        ap.error("--duration-table is the duration table of --builder-jobs: without --builder-jobs the simulator has none")
    if a.research_switch and a.policy == "scripted":
        # ScriptedStrategist._research takes the best technology the mask offers and counts on a mask that offers
        # none while a research runs.  With research switching it offers one at nearly every decision.
        ap.error("--policy scripted cannot be played with --research-switch: the scripted strategist would replace the "
                 "running research at almost every decision.  Its baseline is the game without --research-switch (it "
                 "never switches a research).")

    try:
        spec = MacroSpec(defence=a.defence, research_switch=a.research_switch, logistics=a.logistics,
                         force_research=a.force_research, craft_cap=a.craft_cap, force_launch=a.force_launch, **jobs,
                         **({"craft_ticks": a.craft_ticks} if a.craft_ticks is not None else {}))
    except ValueError as e:  # --remove or --bill without --builder-jobs
        if not jobs_set:
            raise
        ap.error(f"invalid combination of {jobs_set}: {e}")
    if a.map_preset is not None:
        if a.backend != "real":
            ap.error("--map-preset is a real-backend option (the simulator has no map presets)")
        from factorio_rl.map_presets import preset_names

        if a.map_preset not in preset_names(spec.gd):
            ap.error(f"--map-preset {a.map_preset!r}: the game has {preset_names(spec.gd)}")
    device = "cpu"
    codec = MacroCodec(spec, device)
    backend = make_backend(a.backend, spec, codec, a)
    env = MacroVecEnv(backend, codec, EnvConfig(max_game_seconds=a.max_hours * 3600.0, max_steps=a.max_steps,
                                                step_limit_terminal=a.step_limit_terminal))
    policy = make_policy(a.policy, spec, env, a)
    name = a.name or f"{a.backend}_{a.policy.split(':')[0]}_s{a.seed}"
    out = Path("runs/play") / f"{name}.jsonl"
    # a game of this name that ran before left its trace and these files: nothing of it may be read with the new trace (a leftover X.jobs.jsonl: issue 13), and its
    # TRACE must not stay either (it would audit as a game without counters: fourth review A9).  All of them move, together, to runs/play/replaced/<name>.<UTC time>/.
    try:
        stale = move_aside(out, skip=(".log",) if __import__("os").environ.get("FRL_LOG_HELD") else ())  # (logi_eval holds X.log open as this process's stdout, and says so: a rename of an open file fails on Windows; play.py writes no .log)
    except OSError as e:  # a file of the earlier game is held open by another process: nothing was moved, and no game starts over it
        raise SystemExit(f"play.py: {e}")
    if stale:
        print(f"removed the files of an earlier game of this name (moved together to {out.parent / 'replaced'}): {', '.join(p.name for p in stale)}", flush=True)

    t0 = time.time()
    last = [t0]
    ground: dict = {}

    def ground_ore(mark: bool = False) -> dict:
        """Ore really lying in the ground (the game's own resource entities) - an executor-independent
        number for scripts/audit_trace.py.

        Counted over the chunks that existed at the first call (``mark``): with pollution on, the
        cloud and the biters make the game generate new chunks during the episode, and ore patches in
        those would otherwise show up as ore that "appeared"."""
        # the mod's read-only op (a /sc here would be a console command in the game, which the mod's log records and the audit refuses)
        return backend.instances[0].call("macro_ground_ore", timeout=300, mark=mark)

    def on_step(i: int, step: dict) -> None:
        if step["action"].startswith("build("):
            step["refused"] = backend.last_refused[0] if a.backend == "real" else None  # null, or why the executor refused this BUILD: "blocked: ..." (builder busy, enemies on the site) or its fail() reason
        if a.quiet:
            return
        now = time.time()
        if now - last[0] > 20 or step["after"].get("launched"):
            last[0] = now
            s = step["after"]
            print(f"  step {i:5d}  game {s['t'] / 3600:5.2f} h  techs {len(s['techs']):2d}  machines {int(sum(s['machines'].values())):4d}  "
                  f"power {s['power_demand_mw']:.1f}/{s['power_cap_mw']:.1f} MW  parts {s['rocket_parts']:.0f}  "
                  f"[{step['action']}]  ({now - t0:.0f}s wall)", flush=True)

    try:
        if a.backend == "real":
            def at_end(ids, episodes, _prev=None) -> None:
                ground["end"] = ground_ore()

            env.on_episode_end = at_end
        if a.backend == "real" and a.render:
            # render the factory when the episode ends, before the backend resets the server
            from factorio_rl.render import dump_world, render_world

            def render(ids, episodes) -> None:
                ground["end"] = ground_ore()
                inst = backend.instances[0]
                path = render_world(dump_world(inst, radius=a.render_radius), out.with_suffix(".png"))
                print(f"factory picture: {path}")

            env.on_episode_end = render
        if a.backend == "real":
            inner_policy = policy

            def policy(raw, mask, obs, _inner=inner_policy):  # first decision: the map is fresh
                if "start" not in ground:
                    ground["start"] = ground_ore(mark=True)
                return _inner(raw, mask, obs)

        tr = record_episode(env, policy, backend_name=a.backend, max_steps=a.max_steps,
                            meta={"policy": a.policy, "seed": a.seed, "max_hours": a.max_hours, "enemies": bool(a.enemies),
                                 "defence": bool(getattr(a, "defence", False)), "logistics": a.logistics,
                                 **({"map_preset": a.map_preset, "map_gen": backend._map_gen, "map_settings": backend._map_settings}
                                    if a.backend == "real" else {})}, on_step=on_step)
        sidecars: dict = {}
        if a.backend == "real":  # the counters (and jobs) of the game, beside the trace: docs/LOGI_EVAL.md section 5, scripts/audit_trace.py.  FIRST: this ends a job still
            # running with its record, so that job's skill_hash and statistics are in the meta below (read before, the piece table and job_stats missed it)
            out.parent.mkdir(parents=True, exist_ok=True)
            sidecars = backend.write_sidecars(out)
        if ground:
            tr.meta["ground_ore"] = ground
        if a.backend == "sim" and spec.builder_jobs:  # the job model the game was played under (table hash and label, the ranges): not part of the fingerprint
            tr.meta["job_meta"] = backend.job_meta()
        if a.hand_window:  # a setting of the real executor's logistics daemon (cfg hand_window), off by default
            tr.meta["hand_window"] = a.hand_window
        if a.fair_share:  # the same daemon's cfg fair_share, off by default
            tr.meta["fair_share"] = True
        if a.logistics:  # the executor step and its pieces (docs/SCRIPTED_EXECUTOR.md 7.2: R1, slice E); nothing for the default game
            from factorio_rl.trace import scripted_pieces

            if a.job_materials:
                tr.meta["job_materials"] = True
            if getattr(a, "bill_idle_patience", False):  # docs/SCRIPTED_EXECUTOR.md section 8: written only when set, so a default trace's bytes do not change
                from factorio_rl.baselines.scripted import ScriptedConfig as _SC
                tr.meta["bill_idle_patience"] = {"patience": _SC().bill_patience, "cap": _SC().bill_wait_cap}
            if getattr(a, "real_builder", False):
                # slice E3: still executor_step R1 below (no virtual scope is dropped), the furnace cells' jobs are physical.  The settings of the builder and what its
                # planning did (prepared, planned, refused by reason, errors apart) for the tools that read the trace
                tr.meta["real_builder"] = {**backend._builder.settings(), "planning": backend._builder.summary()}
            if a.backend == "real":  # the simulator has no executor: nothing there is a step of it, and no piece table (its jobs are the spec's builder_jobs)
                tr.meta["executor_step"] = "R1"
                tr.meta["min_wells"] = backend.info()["min_wells"]  # the executor's effective value (the mod's default when --min-wells is not given), issue 44 E6
                # every piece is scripted, and the cell skill is the oracle stub (oracle_skill_stub), unless a job of the game recorded another ``skill_hash``
                game_jobs = backend.job_archive[0][-1] if backend.job_archive[0] else backend.job_records[0]
                tr.meta["pieces"] = scripted_pieces(game_jobs)
        if a.backend == "real":  # the backend takes a last counters report when the game ends (RealBackend._close_game_records / episode_counters): the audit may demand it within 1 s
            tr.meta["final_report_forced"] = True
        if getattr(a, "no_record_log", False):
            tr.meta["record_log"] = False  # written only when the log is off: a default trace's bytes do not change
        if a.backend == "real" and a.logistics:  # how many furnace BUILDs ran as jobs and how many fell back to the flat build
            tr.meta["job_stats"] = dict(backend.job_stats_archive[0][-1] if backend.job_stats_archive[0] else backend.job_stats[0])
        tr.save(out)
        for kind, p in sidecars.items():
            if p:
                print(f"{kind}: {p}")
    finally:
        env.close()

    print(f"\n=== {a.policy} on {a.backend} (seed {a.seed}) ===")
    print(tr.timeline())
    ep = tr.episode or {}
    end = tr.steps[-1]["after"]
    print(f"\nresult: launched={end['launched']}  game time {end['t'] / 3600:.2f} h  decisions {len(tr.steps)}  "
          f"techs {len(end['techs'])}/{spec.n_techs}  return {tr.total_reward():.1f}  wall {time.time() - t0:.0f}s")
    print("reward terms:", {k: round(v, 2) for k, v in sorted(tr.reward_terms().items(), key=lambda kv: -abs(kv[1]))})
    if ep:
        print("episode summary:", ep)
    print(f"trace: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
