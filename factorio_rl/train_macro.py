"""Train / resume / evaluate the strategist-level PPO policy.

    python -m factorio_rl.train_macro --backend sim --num-envs 4096 --total-steps 5e7 --run-name sim_v1
    python -m factorio_rl.train_macro --resume runs/sim_v1 --total-steps 1e8          # continue a run
    python -m factorio_rl.train_macro --resume runs/sim_v1 --eval-only --eval-episodes 256

Backends: ``sim`` (the surrogate simulator ``factorio_rl.sim.factory_sim.FactorySim`` wrapped
in ``MacroVecEnv``) and the toy environments of ``factorio_rl.agent.toy_envs``
(``toy-techtree``, ``toy-sometimes``, ``toy-rate``, ``dummy``) for testing the algorithm.
Every field of :class:`factorio_rl.agent.PPOConfig` is a command-line option
(``--rollout-len``, ``--gamma``, ``--no-duration-discount``, ...); see ``docs/PPO.md``.
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import inspect
import json
import sys
import time
from pathlib import Path

import torch

from . import paths
from .spec import JOB_SETTINGS, LOGISTICS_SELECTABLE
from .agent import PPO, Policy, PPOConfig, evaluate, summarize_episodes
from .agent.ppo import SNAPSHOT_DIR

TOY_BACKENDS = ("toy-techtree", "toy-sometimes", "toy-rate", "dummy")
# added to the run's seed: the maps of the anchor's evaluations (PPOConfig.anchor_eval_steps), the same maps every time.  The final and
# periodic evaluations use seed + 10 000, scripts/select_checkpoint.py + 10 000 and + 20 000.
ANCHOR_SEED = 30_000


# ---------------------------------------------------------------------------- arguments
def _int(s: str) -> int:
    return int(float(s))  # accepts 5e6


def _kv(pairs: list[str] | None) -> dict:
    """['a=1', 'b=None', 'c=x'] -> {'a': 1, 'b': None, 'c': 'x'} (values parsed as Python literals)."""
    out = {}
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"expected key=value, got {p!r}")
        k, v = p.split("=", 1)
        try:
            out[k.strip().replace("-", "_")] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k.strip().replace("-", "_")] = {"true": True, "false": False, "none": None}.get(v.lower(), v)
    return out


def build_parser() -> argparse.ArgumentParser:
    S = argparse.SUPPRESS  # options that were not given stay absent, so a resumed run keeps its settings
    p = argparse.ArgumentParser(prog="python -m factorio_rl.train_macro", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("run")
    g.add_argument("--backend", choices=("sim",) + TOY_BACKENDS, default=S, help="environment backend (default: sim)")
    g.add_argument("--num-envs", type=_int, default=S, help="parallel environments (default: 4096)")
    g.add_argument("--device", default=S, help="torch device of env and model (default: cuda if available)")
    g.add_argument("--run-name", default=None, help="directory under --runs-dir (default: <backend>_<time>, or the resumed run)")
    g.add_argument("--runs-dir", default=str(paths.RUNS_DIR), help="parent directory of all runs")
    g.add_argument("--resume", default=None, help="checkpoint file or run directory (uses ckpt_latest.pt) to continue from")
    g.add_argument("--eval-only", action="store_true", help="evaluate the --resume checkpoint, do not train")
    g.add_argument("--eval-episodes", type=_int, default=64, help="episodes for --eval-only / the final evaluation")
    g.add_argument("--eval-envs", type=_int, default=0, help="envs of the evaluation env (default: min(num_envs, eval_episodes))")
    g.add_argument("--eval-interval", type=_int, default=0, help="evaluate every N updates during training (0 = never)")
    g.add_argument("--eval-mode", choices=("deterministic", "stochastic", "both"), default="both",
                   help="evaluate with the arg-max action, with sampled actions, or both")
    g.add_argument("--final-eval", action="store_true", help="evaluate once when training ends")
    g.add_argument("--no-tensorboard", action="store_true")
    g.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = leave the default)")
    g.add_argument("--resume-warmup", type=_int, default=0, metavar="DECISIONS",
                   help="after --resume, play this many decisions per env without learning, so that the envs are "
                        "spread over the phases of a game before the first update (0 = off)")
    g = p.add_argument_group("environment")
    g.add_argument("--max-game-hours", type=float, default=S, help="truncate episodes after this much game time (EnvConfig default)")
    g.add_argument("--max-steps", type=_int, default=S, help="truncate episodes after this many decisions (EnvConfig default)")
    g.add_argument("--stall-minutes", type=float, default=S, help="truncate episodes without progress for this long (off by default)")
    g.add_argument("--defence", action=argparse.BooleanOptionalAction, default=S,
                   help="train the defence MDP (MacroSpec(defence=True): turrets, ammunition, enemies in the simulator)")
    g.add_argument("--research-switch", action=argparse.BooleanOptionalAction, default=S,
                   help="train the MDP with research switching (MacroSpec(research_switch=True): RESEARCH may replace a running "
                        "research, which keeps its progress)")
    g.add_argument("--logistics", choices=("none",) + LOGISTICS_SELECTABLE, default=S,
                   help="train the logistics MDP (MacroSpec(logistics=...), docs/MACRO_SPEC.md section 10): the vocabulary of the "
                        "stage and the measured features; the simulator does not model them yet (wave 1: all zero).  'none' "
                        "is the default MDP; it does NOT turn a resumed logistics run into a default one (the observation size and the "
                        "fingerprint differ, so that checkpoint is refused)")
    g.add_argument("--force-research", action=argparse.BooleanOptionalAction, default=S,
                   help="train the MDP in which idle laboratories must start a research when one can run (MacroSpec("
                        "force_research=True): while no research runs and a technology has all its packs in stock, only "
                        "RESEARCH actions are valid); stored in run.json and inherited on resume")
    g.add_argument("--craft-cap", action=argparse.BooleanOptionalAction, default=S,
                   help="MacroSpec(craft_cap=True): a hand craft is valid only while its product is below the stock cap "
                        "at which machines stop producing it; stored in run.json and inherited on resume")
    g.add_argument("--force-launch", action=argparse.BooleanOptionalAction, default=S,
                   help="MacroSpec(force_launch=True): while a rocket is ready, LAUNCH is the only valid action")
    g.add_argument("--craft-ticks", type=int, default=S, metavar="TICKS",
                   help="MacroSpec(craft_ticks=TICKS): game ticks a CRAFT decision lasts (default 30; 120 = as long as a "
                        "BUILD, so that no decision is a half-second filler); stored in run.json and inherited on resume")
    g.add_argument("--builder-jobs", action=argparse.BooleanOptionalAction, default=S,
                   help="MacroSpec(builder_jobs=True) (docs/MACRO_SPEC.md section 10.4): BUILD returns after a duration drawn from a "
                        "duration table and the job runs on beside the strategist.  Results are simulator results with virtual "
                        "logistics and the shipped PRIOR table (a designed guess) unless --duration-table names a measured one; "
                        "stored in run.json and inherited on resume; changes the MDP (fingerprint)")
    g.add_argument("--duration-table", default=S, metavar="PATH",
                   help="duration table (JSON, factorio_rl/sim/durations.py) of --builder-jobs; default: the shipped prior; an error "
                        "without --builder-jobs; its hash is stored in run.json, and a resume or an --eval-only with another table warns and "
                        "goes on (the table is simulator data, not part of the fingerprint)")
    g.add_argument("--remove", action=argparse.BooleanOptionalAction, default=S,
                   help="MacroSpec(remove=True) (docs/MACRO_SPEC.md section 10.2): REMOVE(kind) actions; needs --builder-jobs; "
                        "stored in run.json and inherited on resume; changes the MDP (fingerprint)")
    g.add_argument("--bill", action=argparse.BooleanOptionalAction, default=S,
                   help="MacroSpec(bill=True) (docs/MACRO_SPEC.md section 10.3): a BUILD takes the bill of materials of its kind; needs "
                        "--builder-jobs; stored in run.json and inherited on resume; changes the MDP (fingerprint)")
    g.add_argument("--cliffs", action=argparse.BooleanOptionalAction, default=S,
                   help="MacroSpec(cliffs=True) (docs/MACRO_SPEC.md section 10.6); stored in run.json and inherited on resume; "
                        "changes the MDP (fingerprint)")
    g.add_argument("--caps-off", action=argparse.BooleanOptionalAction, default=S,
                   help="MacroSpec(caps_off=True) (docs/MACRO_SPEC.md section 10.7); stored in run.json and inherited on resume; "
                        "changes the MDP (fingerprint)")
    g.add_argument("--landfill", action=argparse.BooleanOptionalAction, default=S,
                   help="MacroSpec(landfill=True): landfill joins the vocabulary and a BUILD is charged the landfill its pole line takes to cross "
                        "water (docs/MACRO_SPEC.md section 10.10; in the simulator only with --sim-cfg oil_fields=... oil_fill_share=...; not with "
                        "--builder-jobs or --logistics)")
    g.add_argument("--env-cfg", nargs="*", metavar="KEY=VALUE", default=S, help="further EnvConfig fields, e.g. mask_in_obs=False")
    g.add_argument("--sim-cfg", nargs="*", metavar="KEY=VALUE", default=S, help="fields of the simulator's config dataclass")
    g.add_argument("--reward-cfg", nargs="*", metavar="KEY=VALUE", default=S, help="fields of RewardConfig, e.g. decision=0.002")
    g = p.add_argument_group("PPO hyper-parameters (defaults: PPOConfig, or the resumed run's values)")
    defaults = PPOConfig()
    for f in dataclasses.fields(PPOConfig):
        name, d = "--" + f.name.replace("_", "-"), getattr(defaults, f.name)
        if isinstance(d, bool):
            g.add_argument(name, action=argparse.BooleanOptionalAction, default=S, help=f"(default: {d})")
        else:
            g.add_argument(name, type=_int if isinstance(d, int) else type(d), default=S, help=f"(default: {d})")
    return p


# ---------------------------------------------------------------------------- environments
def _dataclass_from(cls, values: dict, what: str):
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(values) - names)
    if unknown:
        raise SystemExit(f"unknown {what} field(s) {unknown}; available: {sorted(names)}")
    return cls(**values)


def _duration_table(settings: dict):
    """The duration table of a builder_jobs run (the shipped prior unless ``--duration-table`` names a file); None without builder_jobs."""
    if not settings.get("builder_jobs"):
        return None
    from .sim.durations import DurationTable

    path = settings.get("duration_table")
    try:
        return DurationTable.load(path)
    except (OSError, ValueError) as e:  # a missing file, bad JSON, a DurationError
        raise SystemExit(f"--duration-table {path or '(the shipped prior)'}: {e}") from e


def build_env(settings: dict, num_envs: int, device: torch.device, seed: int, *, evaluation: bool = False, duration_table=None):
    """Create the vector env described by ``settings`` (the resolved run settings).  ``duration_table``: the table of a builder_jobs run
    (``main`` loads it once for all its envs; loaded here from the settings when not given)."""
    backend = settings["backend"]
    if backend in TOY_BACKENDS:
        from .agent import toy_envs

        cls = {"toy-techtree": toy_envs.TechTreeEnv, "toy-sometimes": toy_envs.SometimesValidEnv,
               "toy-rate": toy_envs.RateEnv, "dummy": toy_envs.DummyVecEnv}[backend]
        kw = dict(settings.get("env_cfg") or {})
        if "max_steps" in settings and "max_steps" in inspect.signature(cls.__init__).parameters:
            kw["max_steps"] = settings["max_steps"]
        return cls(num_envs, device, seed, **kw)

    from .envs.macro_vec import EnvConfig, MacroVecEnv
    from .spec import MacroCodec, MacroSpec

    try:
        from .sim import factory_sim
    except ImportError as e:
        raise SystemExit(f"--backend sim needs factorio_rl/sim/factory_sim.py, which cannot be imported: {e}") from e
    env_kw = dict(settings.get("env_cfg") or {})
    if "max_game_hours" in settings:
        env_kw["max_game_seconds"] = float(settings["max_game_hours"]) * 3600.0
    if "max_steps" in settings:
        env_kw["max_steps"] = int(settings["max_steps"])
    if settings.get("stall_minutes"):
        env_kw["stall_seconds"] = float(settings["stall_minutes"]) * 60.0
    if evaluation and "stall_seconds" in {f.name for f in dataclasses.fields(EnvConfig)}:
        env_kw["stall_seconds"] = None  # evaluation episodes always run to the goal or the time limit
    env_cfg = _dataclass_from(EnvConfig, env_kw, "EnvConfig")
    sim_cfg = None
    sim_kw = dict(settings.get("sim_cfg") or {})
    if sim_kw:
        ann = inspect.signature(factory_sim.FactorySim.__init__).parameters.get("cfg")
        cfg_cls = next((c for c in vars(factory_sim).values() if dataclasses.is_dataclass(c) and isinstance(c, type)
                        and (ann is None or c.__name__ in str(ann.annotation))), None)
        if cfg_cls is None:
            raise SystemExit("--sim-cfg given, but factory_sim defines no config dataclass")
        sim_cfg = _dataclass_from(cfg_cls, sim_kw, cfg_cls.__name__)
    logistics = settings.get("logistics")
    jobs = {n: bool(settings.get(n, False)) for n in JOB_SETTINGS}
    try:
        spec = MacroSpec(defence=bool(settings.get("defence", False)), research_switch=bool(settings.get("research_switch", False)),
                         logistics=None if logistics in (None, "none") else logistics,
                         force_research=bool(settings.get("force_research", False)), craft_cap=bool(settings.get("craft_cap", False)),
                         force_launch=bool(settings.get("force_launch", False)), **jobs,
                         **({"craft_ticks": int(settings["craft_ticks"])} if settings.get("craft_ticks") is not None else {}))
    except ValueError as e:
        if not any(jobs.values()):
            raise
        raise SystemExit(f"invalid combination of {', '.join('--' + n.replace('_', '-') for n in jobs if jobs[n])}: {e}") from e
    table = duration_table if duration_table is not None else _duration_table(settings)
    reward_kw = dict(settings.get("reward_cfg") or {})
    if evaluation:
        reward_kw.pop("decision", None)  # evaluation returns stay comparable between runs: the documented reward
        for k in ("action_cost", "action_cost_final", "action_cost_ramp_start", "action_cost_ramp_end"):
            reward_kw.pop(k, None)
    from .spec import RewardConfig

    codec = MacroCodec(spec, device, _dataclass_from(RewardConfig, reward_kw, "RewardConfig") if reward_kw else None)
    sim = factory_sim.FactorySim(spec, num_envs, device, sim_cfg, seed, **({"duration_table": table} if table is not None else {}))
    return MacroVecEnv(sim, codec, env_cfg)


def _check_job_meta(saved: dict | None, env, table, where: str) -> dict | None:
    """The job model of ``env`` (``FactorySim.job_meta()``: duration table, its prior-successes marker, the job ranges) or None without a
    table; a resumed or evaluated run is compared with the one in its run.json.  A difference is a warning, not an error (the table is
    simulator data, not part of the spec fingerprint: durations.mismatch_warnings), so that a policy can be evaluated on another table."""
    if table is None:
        return None
    from .sim.durations import warn_on_mismatch

    meta = env.backend.job_meta()
    if saved is None:
        print(f"note: {where}: no job model recorded in its run.json (a run from before it was stored, or from another driver); "
              f"the duration table cannot be compared", flush=True)
    else:
        for m in warn_on_mismatch(saved, meta, where):
            print(f"warning: {where}: {m}", flush=True)
    return meta


MASK_ONLY_FLAGS = ("force_research", "craft_cap", "force_launch")  # MacroSpec flags that change nothing but the mask


def _base_of_forced(env, ckpt_path: Path, doing: str = "training on") -> bool:
    """True if the checkpoint was trained on the env's MDP with fewer of the mask-only rules (force_research,
    craft_cap, force_launch).  Those change nothing but the mask (same vocabularies, observation and actions), so
    such a policy can be trained on with more of them; its new checkpoints carry the env's fingerprint.  ``doing`` words the note."""
    spec = getattr(env, "spec", None)
    on = [f for f in MASK_ONLY_FLAGS if getattr(spec, f, False)] if spec is not None else []
    if not on:
        return False
    import itertools

    from .spec import JOB_SETTINGS, MacroSpec

    fp = torch.load(ckpt_path, map_location="cpu", weights_only=True).get("spec_fingerprint")
    for keep in itertools.product((False, True), repeat=len(on)):
        if all(keep):
            continue  # that is the env's own spec
        kw = {f: k for f, k in zip(on, keep)}
        base = MacroSpec(spec.gd, defence=spec.defence, research_switch=spec.research_switch,
                         logistics=spec.logistics, craft_ticks=spec.craft_ticks, **kw, **{n: getattr(spec, n) for n in JOB_SETTINGS})  # logistics changes the observation: never mask-only; the job settings change the MDP
        if fp == base.fingerprint:
            print(f"note: {ckpt_path} was trained without {', '.join(f for f in on if not kw[f])} (spec {fp}); {doing} "
                  f"in {spec.fingerprint}", flush=True)
            return True
    return False


def macro_action_groups(env) -> dict[str, tuple[int, int]] | None:
    spec = getattr(env, "spec", None)
    if spec is None or not hasattr(spec, "build_slice"):
        return None
    sl = lambda s: (s.start, s.stop)
    return {"wait": (0, 2), "mine": sl(spec.mine_slice), "craft": sl(spec.craft_slice), "build": sl(spec.build_slice),
            "research": sl(spec.research_slice), "launch": (spec.A_LAUNCH, spec.A_LAUNCH + 1)}


def macro_live_stats(trainer: PPO) -> dict[str, float]:
    """State of the episodes that are currently running (useful while episodes are too long to finish often)."""
    raw = getattr(trainer.env, "raw", None)
    if raw is None or not hasattr(raw, "tech_done"):
        return {}
    techs = raw.tech_done.sum(-1).float()
    codec = getattr(trainer.env, "codec", None)
    extra = {"reward/action_cost": codec.cur_action_cost} if codec is not None and codec.rw.action_cost_final > 0 else {}
    return {**extra, "live/techs_mean": float(techs.mean()), "live/techs_max": float(techs.max()),
            "live/machines_mean": float(raw.machines.sum(-1).float().mean()),
            "live/rocket_parts_max": float(raw.rocket_parts.max()), "live/game_hours_mean": float(raw.t.mean()) / 3600.0}


# ---------------------------------------------------------------------------- main
def _resolve_checkpoint(path: str) -> Path:
    p = Path(path)
    if p.is_dir():
        p = p / "ckpt_latest.pt"
    if not p.exists():
        raise SystemExit(f"checkpoint not found: {p}")
    return p


def run_dir_of(ckpt_path: Path) -> Path:
    """The run directory a checkpoint belongs to: its own directory, or the one above for a snapshot (``<run>/snapshots/``)."""
    parent = ckpt_path.parent
    if parent.name == SNAPSHOT_DIR and not (parent / "run.json").exists() and (parent.parent / "run.json").exists():
        return parent.parent
    return parent


def run_evaluation(env, policy, episodes: int, mode: str, tag: str = "eval") -> dict[str, dict]:
    """Evaluate in the requested mode(s) -> {"deterministic" | "stochastic": {"summary": ..., "episodes": [...]}}."""
    out = {}
    for m in ("deterministic", "stochastic") if mode == "both" else (mode,):
        t0 = time.perf_counter()
        eps = evaluate(env, policy, episodes, deterministic=(m == "deterministic"))
        s = summarize_episodes(eps)
        s["episodes"] = len(eps)
        s["seconds"] = time.perf_counter() - t0
        print(f"{tag} [{m}]: " + " ".join(f"{k}={v:.4g}" for k, v in s.items()), flush=True)
        out[m] = {"summary": s, "episodes": eps}
    return out


def main(argv: list[str] | None = None) -> dict:
    """Entry point; returns a summary dict (also usable from Python: ``main(["--backend", "toy-techtree", ...])``)."""
    given = vars(build_parser().parse_args(argv))
    ppo_fields = {f.name for f in dataclasses.fields(PPOConfig)}
    run_keys = ("backend", "num_envs", "max_game_hours", "max_steps", "stall_minutes", "defence", "research_switch", "logistics",
                "force_research", "craft_cap", "force_launch", "craft_ticks",
                "remove", "bill", "builder_jobs", "cliffs", "caps_off", "landfill", "duration_table")

    ckpt_path, saved = None, {}
    if given["resume"]:
        ckpt_path = _resolve_checkpoint(given["resume"])
        saved_file = run_dir_of(ckpt_path) / "run.json"
        if saved_file.exists():
            saved = json.loads(saved_file.read_text())
    elif given["eval_only"]:
        raise SystemExit("--eval-only needs --resume <checkpoint or run directory>")

    # settings: built-in defaults < settings of the resumed run < options given on the command line
    settings: dict = {"backend": "sim", "num_envs": 4096}
    settings.update({k: v for k, v in saved.get("settings", {}).items()})
    settings.update({k: given[k] for k in run_keys if k in given})
    for k in ("env_cfg", "sim_cfg", "reward_cfg"):
        if k in given:
            settings[k] = {**(settings.get(k) or {}), **_kv(given[k])}
    if settings["backend"] in TOY_BACKENDS:
        jobs_set = [n for n in (*JOB_SETTINGS, "duration_table") if settings.get(n)]
        if jobs_set:  # they are settings of MacroSpec and of the simulator, which a toy env does not have
            raise SystemExit(f"{', '.join('--' + n.replace('_', '-') for n in jobs_set)}: a job setting of the simulator's MDP, "
                             f"which the backend {settings['backend']} does not have")
    if "duration_table" in given:
        settings["duration_table"] = str(Path(given["duration_table"]).resolve())  # absolute: a resume may start in another directory
    if "duration_table" in given and not settings.get("builder_jobs"):
        raise SystemExit("--duration-table is the duration table of --builder-jobs: without --builder-jobs the simulator has none")
    if not settings.get("builder_jobs"):
        settings.pop("duration_table", None)  # the table of a resumed builder_jobs run does not outlive that setting
    table = _duration_table(settings)
    cfg_dict = dataclasses.asdict(PPOConfig())
    cfg_dict.update(saved.get("ppo", {}))
    if ckpt_path is not None and not saved:
        cfg_dict.update(torch.load(ckpt_path, map_location="cpu", weights_only=True)["config"])
    cfg_dict.update({k: v for k, v in given.items() if k in ppo_fields})
    cfg = PPOConfig.from_dict(cfg_dict)

    device = torch.device(given.get("device") or saved.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    if given["threads"] > 0:
        torch.set_num_threads(given["threads"])
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")  # TF32 matmuls: faster, accurate enough for PPO

    # ---- evaluation only
    if given["eval_only"]:
        n_eval = given["eval_episodes"]
        env = build_env(settings, given["eval_envs"] or min(settings["num_envs"], n_eval), device, cfg.seed + 10_000, evaluation=True,
                         duration_table=table)
        policy = Policy.load(ckpt_path, device, spec=getattr(env, "spec", None), seed=cfg.seed)
        meta = _check_job_meta(saved.get("job_meta"), env, table, f"eval {ckpt_path}")
        results = run_evaluation(env, policy, n_eval, given["eval_mode"], tag=f"eval {ckpt_path}")
        out = {"checkpoint": str(ckpt_path), "global_step": policy.meta.get("global_step"), **results,
               **({"job_meta": meta} if meta is not None else {})}  # the abstraction the result was measured under
        (run_dir_of(ckpt_path) / "eval.json").write_text(json.dumps(out, indent=1))  # a snapshot's too: in the run, not in snapshots/
        env.close()
        return {"eval": {m: r["summary"] for m, r in results.items()}, "episodes": {m: r["episodes"] for m, r in results.items()}}

    # ---- training
    if given["run_name"]:
        run_dir = Path(given["runs_dir"]) / given["run_name"]
    elif ckpt_path is not None:
        run_dir = run_dir_of(ckpt_path)
    else:
        run_dir = Path(given["runs_dir"]) / f"{settings['backend']}_{time.strftime('%Y%m%d_%H%M%S')}"
    if ckpt_path is not None and run_dir.resolve() == run_dir_of(ckpt_path).resolve():  # named or not: the checkpoint's own run
        latest = run_dir / "ckpt_latest.pt"
        if latest.exists() and ckpt_path.resolve() != latest.resolve():
            mine, last = (int(torch.load(p, map_location="cpu", weights_only=True)["global_step"]) for p in (ckpt_path, latest))
            if mine < last:  # a snapshot, ckpt_best.pt, ckpt_selected.pt: an earlier point of the run
                raise SystemExit(f"{ckpt_path} is from step {mine}, before the run's {latest} (step {last}): training on from it in "
                                 f"{run_dir} would overwrite that checkpoint, append to its progress.csv and leave the later snapshots "
                                 f"in place; give another --run-name for the continuation")
    env = build_env(settings, settings["num_envs"], device, cfg.seed, duration_table=table)
    job_meta, idle = None, False
    trainer = PPO(env, cfg, run_dir=run_dir, action_groups=macro_action_groups(env), stats_hook=macro_live_stats,
                  tensorboard=not given["no_tensorboard"])
    if ckpt_path is not None:
        trainer.load(ckpt_path, strict_spec=not _base_of_forced(env, ckpt_path))
        job_meta = _check_job_meta(saved.get("job_meta"), env, table, f"resume {ckpt_path}")
        print(f"resumed {ckpt_path} at step {trainer.global_step} (update {trainer.update_idx})", flush=True)
        if trainer.anchor_model is not None:
            print(f"anchor: the checkpoint's reference (from step {trainer.anchor_info.get('step')})", flush=True)
        if trainer.global_step >= cfg.total_steps:
            idle = (run_dir / "run.json").exists()  # nothing is trained, so what the run says it was trained under stays
            print(f"nothing to do: --total-steps {cfg.total_steps} is not beyond the checkpoint's {trainer.global_step} steps"
                  + ("; its run.json is left as it is" if idle else ""), flush=True)
        elif given["resume_warmup"] > 0:
            t0 = time.time()
            n = trainer.warm_up(given["resume_warmup"])
            print(f"warm-up: {n} rollouts of {cfg.rollout_len} decisions per env without learning ({time.time() - t0:.0f} s)", flush=True)
    if trainer.anchor_model is None and cfg.anchor_ref:  # (a checkpoint's own reference comes first: the evaluations may have moved it)
        trainer.load_anchor(_resolve_checkpoint(cfg.anchor_ref))
        print(f"anchor: reference {cfg.anchor_ref} (step {trainer.anchor_info['step']}), coefficient {cfg.anchor_coef}", flush=True)
    if cfg.anchor_coef > 0 and trainer.anchor_model is None and cfg.anchor_eval_steps <= 0:
        print("warning: --anchor-coef without --anchor-ref or --anchor-eval-steps: no reference, the anchor never acts", flush=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    run_json = {"settings": settings, "ppo": dataclasses.asdict(cfg), "device": str(device), "argv": list(sys.argv if argv is None else argv)}
    if table is not None:  # only then: a default run.json has no new key.  The table is simulator data, not in the fingerprint
        run_json["job_meta"] = job_meta or env.backend.job_meta()  # FactorySim.job_meta(): table hash, label, job ranges
    history = saved.get("job_meta_history") if ckpt_path is not None else None  # carried over by every later resume
    if table is not None and ckpt_path is not None and saved.get("job_meta") is not None:
        from .sim.durations import mismatch_warnings

        if mismatch_warnings(saved["job_meta"], run_json["job_meta"]):  # a swapped table: the run is a result of both
            history = (history or [{"from_step": 0, "job_meta": saved["job_meta"]}]) + \
                      [{"from_step": trainer.global_step, "job_meta": run_json["job_meta"]}]
    if history:
        run_json["job_meta_history"] = history
    if not idle:  # (an idle resume with other settings or another duration table would record what no step was trained under)
        (run_dir / "run.json").write_text(json.dumps(run_json, indent=1, sort_keys=True))
    info = trainer.describe()
    print(f"run {run_dir} | env {info['env']} x{info['num_envs']} obs {info['obs_dim']} actions {info['n_actions']} "
          f"device {device} | params {info['parameters']:,} | batch {trainer.buffer.size:,} "
          f"(buffer {trainer.buffer.nbytes() / 2 ** 20:.0f} MiB) | spec {info['spec_fingerprint']}", flush=True)

    eval_env, eval_log = None, []

    def run_eval(tag: str) -> dict:
        nonlocal eval_env
        n_eval = given["eval_episodes"]
        if eval_env is None:
            eval_env = build_env(settings, given["eval_envs"] or min(settings["num_envs"], n_eval), device,
                                 cfg.seed + 10_000, evaluation=True, duration_table=table)
        results = run_evaluation(eval_env, trainer.policy, n_eval, given["eval_mode"], tag=tag)
        entry = {"steps": trainer.global_step, "update": trainer.update_idx, **{m: r["summary"] for m, r in results.items()}}
        eval_log.append(entry)
        for m, r in results.items():
            trainer.logger.scalars(trainer.global_step, {f"eval_{m}/{k}": v for k, v in r["summary"].items()})
        (run_dir / "eval_log.json").write_text(json.dumps(eval_log, indent=1))
        return entry

    anchor_log_path = run_dir / "anchor_log.json"
    anchor_log: list[dict] = json.loads(anchor_log_path.read_text()) if ckpt_path is not None and anchor_log_path.exists() else []
    anchor_log = [e for e in anchor_log if e["steps"] <= trainer.global_step]

    def anchor_evaluate(policy: Policy) -> dict:
        """``anchor_eval_episodes`` sampled games on the anchor's maps (a fresh env each time: the same maps every time)."""
        n = cfg.anchor_eval_episodes
        aenv = build_env(settings, n, device, cfg.seed + ANCHOR_SEED, evaluation=True, duration_table=table)
        t0 = time.perf_counter()
        try:
            s = summarize_episodes(evaluate(aenv, policy.seed(cfg.seed + ANCHOR_SEED), n))
        finally:
            aenv.close()
        s["seconds"] = time.perf_counter() - t0
        return s

    def anchor_step(tr: PPO, row: dict) -> None:
        """Every anchor_eval_steps decisions: evaluate the policy; it becomes the reference if it launches in anchor_start of the
        games and, once there is a reference, in anchor_margin more than the reference did (PPOConfig, docs/PPO.md section 14)."""
        n = cfg.anchor_eval_steps
        if n <= 0 or tr.global_step // n <= (tr.global_step - tr.buffer.size) // n:
            return
        train_rate = row.get("episode/launched_rate", float("nan"))
        if tr.anchor_model is None and cfg.anchor_eval_gate > 0 and not train_rate >= cfg.anchor_eval_gate:  # (NaN: no game ended yet)
            return
        if tr.anchor_model is not None and "launched_rate" not in tr.anchor_info:  # a reference from --anchor-ref: score it once
            ref_policy = Policy(tr.anchor_model, value_denorm=tr.value_denorm, spec_fingerprint=tr.spec_fingerprint)
            tr.anchor_info.update({k: v for k, v in anchor_evaluate(ref_policy).items() if k != "seconds"})
        s = anchor_evaluate(tr.policy)
        ref = dict(tr.anchor_info) if tr.anchor_model is not None else None
        take = s["launched_rate"] >= cfg.anchor_start and (ref is None or s["launched_rate"] >= ref["launched_rate"] + cfg.anchor_margin)
        if take:
            tr.set_anchor(tr.model, {"step": tr.global_step, **{k: s[k] for k in ("launched_rate", "return_mean", "game_hours_mean",
                                                                                    "length_mean")}})
        entry = {"steps": tr.global_step, "update": tr.update_idx, "train_launched_rate": train_rate, **s,
                 "ref_step": ref.get("step") if ref else None, "ref_launched_rate": ref.get("launched_rate") if ref else None,
                 "taken": bool(take)}
        anchor_log.append(entry)
        anchor_log_path.write_text(json.dumps(anchor_log, indent=1))
        tr.logger.scalars(tr.global_step, {f"anchor_eval/{k}": v for k, v in s.items()} | {"anchor_eval/taken": float(take)})
        print(f"anchor eval @ {tr.global_step}: launched {s['launched_rate']:.3f} return {s['return_mean']:.2f} decisions "
              f"{s['length_mean']:.0f} hours {s['game_hours_mean']:.2f} ({s['seconds']:.0f} s) | reference "
              + (f"step {ref.get('step')} launched {ref['launched_rate']:.3f}" if ref else "none")
              + (" -> the policy is the new reference" if take else ""), flush=True)

    codec = getattr(env, "codec", None)
    ramp = codec is not None and codec.rw.action_cost_final > 0

    def set_cost(tr: PPO) -> None:  # RewardConfig's action-cost schedule follows the training progress
        if ramp:
            codec.set_progress(tr.global_step / max(1, tr.cfg.total_steps))

    set_cost(trainer)

    def callback(tr: PPO, row: dict):
        set_cost(tr)
        anchor_step(tr, row)
        if given["eval_interval"] > 0 and tr.update_idx % given["eval_interval"] == 0:
            run_eval(f"eval @ {tr.global_step}")

    t0 = time.perf_counter()
    try:
        row = trainer.learn(callback=callback)
    except KeyboardInterrupt:
        print("interrupted: saving checkpoint", flush=True)
        trainer.save(run_dir / "ckpt_latest.pt")
        row = trainer.history[-1] if trainer.history else {}
    result = {"run_dir": str(run_dir), "global_step": trainer.global_step, "updates": trainer.update_idx,
              "train_seconds": time.perf_counter() - t0, "last": row, "checkpoint": str(run_dir / "ckpt_latest.pt")}
    if given["final_eval"]:
        result["eval"] = run_eval("final eval")
    trainer.close()
    env.close()
    if eval_env is not None:
        eval_env.close()
    return result


if __name__ == "__main__":
    main()
