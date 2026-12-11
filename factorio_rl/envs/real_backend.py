"""The real game as a backend of the macro MDP.

``RealBackend`` drives N headless Factorio servers (one per environment) through the bridge
mod's *macro executor* (``mod/factorio_rl_bridge/scripts/macro*.lua``, ``docs/EXECUTOR.md``):

* ``reset``  - generate a fresh freeplay map (a new seed every episode), start the server on
  it and let the executor survey the map and create the agent's character,
* ``step``   - one RCON call applies the macro action and asks the engine for exactly the
  action's duration in ticks; all environments advance in parallel threads,
* ``raw``    - the executor's observation string parsed into a :class:`~factorio_rl.spec.RawObs`.

Everything the agent sees is produced by :class:`~factorio_rl.spec.MacroCodec` from that
``RawObs`` - the same code as for the surrogate simulator - so
``MacroVecEnv(RealBackend(spec, 4), codec)`` is a drop-in replacement for
``MacroVecEnv(FactorySim(spec, 4, device), codec)``.
"""
from __future__ import annotations

import json
import logging
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import torch

from ..instance import BridgeError, FactorioError, FactorioInstance, map_gen_settings
from ..spec import IDLE_CAUSES, MINE_TARGETS, RESOURCES, SKILL_RECORD, TICKS_PER_SECOND, MacroSpec, RawObs
from ..spec import PENDING_HOUSEKEEPING, PENDING_NONE  # MacroSpec(builder_jobs=True): RawObs.pending_job (docs/EXECUTOR.md 15.12)

_LOG = logging.getLogger(__name__)

# ids 10-29 are reserved for the macro backend (tests use 90+, the micro env 30-49)
DEFAULT_INSTANCE_BASE = 10

# order of the leading scalar section of the executor's observation string
_SCALARS = ("t", "research_cur", "research_frac", "queue_len", "queue_time", "power_cap", "power_demand",
            "power_sat", "rocket_parts", "rocket_ready", "launched", "tick", "rejects", "pending", "poles", "runs",
            "evolution", "kills", "losses")


@dataclass
class RealConfig:
    """Settings of the real-game backend."""
    # keyword arguments of ``factorio_rl.instance.map_gen_settings`` (default: the vanilla
    # freeplay generator without enemies and cliffs), or a complete map-gen-settings dict
    map_gen: dict = field(default_factory=dict)
    # overrides of the executor's settings (DEFAULT_CFG in scripts/macro.lua), e.g.
    # {"period": 30, "oil_radius_chunks": [12, 20, 32]}
    executor: dict = field(default_factory=dict)
    # a new map for every episode (map seeds step by 2: seeds 2n and 2n+1 give the same map);
    # False replays the same map in every episode of an environment
    reseed: bool = True
    # play with enemies: the map is generated with enemy bases (map_gen enemies=True) and pollution
    # stays on, so nests are fed, evolve and attack (docs/EXECUTOR.md, "Defence").  Use it with
    # MacroSpec(defence=True), which has the turret kinds.  Default: a peaceful map without pollution.
    enemies: bool = False
    launch_max_ticks: int = 3600  # LAUNCH lasts until the rocket has left, at most this long
    step_timeout: float = 900.0  # wall-clock seconds one step may take
    reset_timeout: float = 600.0
    # Passed to FactorioInstance.  ``game_speed``: speed cap while ticks run (x60 ticks/s).
    # ``idle_speed``: speed of the paused server between steps (None: keep game_speed).  A paused
    # server spins its main loop 60 x speed times per second: measured 100 % of a core at speed
    # 100 000, 55 % at 1000, 10 % at 100, at the price of up to 1/(60 x speed) s of latency for
    # the first command of a step (0.06 ms on average at 100).  ``update_threads``: Factorio's
    # update threads (None: the game's default, one per core); 1 is several times faster for
    # every factory size measured (docs/EXECUTOR.md section 8).
    game_speed: float = 100000.0
    idle_speed: float | None = 100.0
    update_threads: int | None = 1
    # Counters (docs/LOGI_EVAL.md section 5.1): one logi-counters/3 report at the start, then one whenever this many game seconds
    # have passed since the last one (the format asks for at most 600), and one at the end of every game.
    counters_every: float = 300.0
    # the logistics variant's flow_eta feature is recomputed (a linear program per item) once per this many game seconds
    flow_eta_every: float = 600.0
    # Fill the measured RawObs fields of the logistics variant (idle_cause, flow_eta, site_dist, ore_dist, water_dist, base_extent,
    # entities_per_pack).  Off by default ONLY because tests/test_real_macro.py::test_the_logistics_variant_plays_in_the_real_game_
    # with_unmeasured_features (slice F's, left unedited) asserts that they read zero; scripts/play.py switches it on under
    # --logistics.  It costs one more bridge call per step.
    measure_logistics: bool = False
    # Record the game for the audit (scripts/play.py sets it): every ``raw()`` also asks the mod for its evidence report (snapshot version 3,
    # docs/LOGI_EVAL.md 5.6) and the mod keeps its own chained log of the actions it ran and of those reports (``X.modlog.jsonl`` beside the
    # trace).  Off by default: training and other untraced use pay for neither (the report is one more bridge call per decision).
    record_log: bool = False
    # Test-only ops of the mod (``macro_test_kill_cell``) work only in a game reset with this on; scripts/play.py never sets it.  A game that used one is
    # refused by the audit whatever this says (the mod logs the op: docs/LOGI_EVAL.md 5.6).
    test_ops: bool = False
    # The job skill of the logistics variant (docs/EXECUTOR.md 14.3): the arena level whose TaskSpec the jobs follow, and a factory
    # ``jt -> skill`` (default: the stub oracle, declared oracle_skill_stub; ``CheckpointSkill.load`` wraps an arena checkpoint).
    job_level: str = "level-4"
    skill: object = None
    # The real builder (docs/EXECUTOR.md section 15, docs/SCRIPTED_EXECUTOR.md slice E3): ``None`` keeps the R1 job (the stub oracle, charged walk, free
    # clearing); a ``factorio_rl.exec_builder.BuilderConfig`` (or True for the defaults) makes a BUILD of a job kind a job the character walks, mines and
    # places in the game, from a plan of the cell and trip solvers on the map around the site.  Needs ``spec.logistics``.
    builder: object = None


class RealBackend:
    """N real Factorio games behind the :class:`~factorio_rl.envs.macro_vec.MacroBackend` protocol.

    Parameters
    ----------
    spec : the macro spec (sent to the mod on every reset; the mod holds no game knowledge
        of its own beyond the prototypes of the running game).
    num_envs : number of parallel games.
    instance_ids : Factorio instance ids to use (default ``10 .. 10 + num_envs - 1``).
    seed : base map seed.  Environment ``e`` plays its ``k``-th episode on map seed
        ``seed + 2 * (e + num_envs * k)``.
    """

    def __init__(self, spec: MacroSpec, num_envs: int = 1, instance_ids: list[int] | None = None, seed: int = 0,
                 device: torch.device | str = "cpu", cfg: RealConfig | None = None):
        self.spec = spec
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.cfg = cfg or RealConfig()
        self.seed = int(seed)
        ids = list(instance_ids) if instance_ids is not None else list(range(DEFAULT_INSTANCE_BASE, DEFAULT_INSTANCE_BASE + self.num_envs))
        if len(ids) != self.num_envs or len(set(ids)) != len(ids):
            raise ValueError(f"need {self.num_envs} distinct instance ids, got {ids}")
        self.instances: list[FactorioInstance] = []
        try:
            for i in ids:
                self.instances.append(FactorioInstance(instance_id=i, game_speed=self.cfg.game_speed,
                                                       idle_speed=self.cfg.idle_speed, update_threads=self.cfg.update_threads))
        except Exception:
            for inst in self.instances:
                inst.close()
            raise
        mg = dict(self.cfg.map_gen)
        if self.cfg.enemies and "autoplace_controls" not in mg:
            mg.setdefault("enemies", True)
        self._map_gen = mg if "autoplace_controls" in mg else map_gen_settings(**mg)
        # the executor switches pollution off unless told otherwise (it only costs time on a peaceful map)
        self._executor_cfg = {**({"disable_pollution": False} if self.cfg.enemies else {}), **self.cfg.executor}
        self._spec_json = spec.to_json()
        self._drivers: list = [None] * self.num_envs
        if spec.logistics:  # the job task (vocabulary, bill, window, budget) comes from the arena level: no game knowledge of the mod's
            from ..skills import OracleSkillStub, SkillDriver, load_task, task_request

            self._jt = load_task(self.cfg.job_level)
            self._executor_cfg = {**self._executor_cfg, "job_task": task_request(self._jt)}
            make = self.cfg.skill or OracleSkillStub
            self._drivers = [SkillDriver(self._jt, make(self._jt)) for _ in range(self.num_envs)]
        self._builder = None
        self._builder_log: list = [[] for _ in range(self.num_envs)]
        if self.cfg.builder:
            from ..exec_builder import BuilderConfig, RealBuilder

            if not spec.logistics:
                raise ValueError("the real builder runs the jobs of the logistics variant: use a MacroSpec with logistics")
            self._builder = RealBuilder(spec, self.cfg.builder if isinstance(self.cfg.builder, BuilderConfig) else BuilderConfig())
            self._executor_cfg = {**self._executor_cfg, "builder": self._builder.cfg_for_lua()}
        self._pool = ThreadPoolExecutor(max_workers=self.num_envs, thread_name_prefix="factorio-env")
        self._obs: list[dict | None] = [None] * self.num_envs
        self._ups = [20000.0] * self.num_envs
        self.episodes = [0] * self.num_envs  # episodes started per env
        self.map_seeds = [self.seed] * self.num_envs
        self.reset_info: list[dict] = [{} for _ in range(self.num_envs)]  # the executor's map survey
        self.last_reject: list[str | None] = [None] * self.num_envs
        self.rejected_actions = [0] * self.num_envs  # actions the executor refused (should stay 0)
        self.blocked_actions = [0] * self.num_envs  # builds that enemy units on the site prevented (enemy mode)
        self.busy_refusals = [0] * self.num_envs  # BUILDs refused because the builder was busy with a job (kept apart from blocked_actions)
        self.last_refused: list[str | None] = [None] * self.num_envs  # why the last BUILD step was refused (None: it was not)
        self.env_ticks = [0] * self.num_envs  # game ticks run by step(), per env
        self.env_step_seconds = [0.0] * self.num_envs  # wall-clock time spent in step(), per env
        # sections of the observation string (see _parse); the per-technology progress is the last one
        # counters and measured features of the logistics variant (docs/EXECUTOR.md section 14): see _after_obs
        self._counters: list[list[dict]] = [[] for _ in range(self.num_envs)]  # logi-counters/3 lines of the game in progress
        self.counter_archive: list[list[list[dict]]] = [[] for _ in range(self.num_envs)]  # the finished games' lines, oldest first
        self.job_records: list[list[dict]] = [[] for _ in range(self.num_envs)]  # logi-job/2 lines of the game in progress
        self.job_archive: list[list[list[dict]]] = [[] for _ in range(self.num_envs)]
        # per finished game, aligned with counter_archive: None, or the marker of a final report that could not be taken (see _close_game_records)
        self.final_report_archive: list[list[dict | None]] = [[] for _ in range(self.num_envs)]
        self.modlog_archive: list[list[str | None]] = [[] for _ in range(self.num_envs)]  # the mod's log of each finished game (aligned with counter_archive)
        self._job_running = [False] * self.num_envs  # a job was running at the last poll
        self._pending = [PENDING_NONE] * self.num_envs  # MacroSpec(builder_jobs=True): the BUILD the builder works on (RawObs.pending_job)
        self.job_stats_archive: list[list[dict]] = [[] for _ in range(self.num_envs)]  # the same, of the finished games
        self.job_stats: list[dict] = [{} for _ in range(self.num_envs)]  # jobs started, BUILDs refused for a busy builder, flat fallbacks (last poll)
        self._jobs_seen = [0] * self.num_envs  # records of the mod's job log already taken
        self._builder_busy = [0.0] * self.num_envs  # seconds until the builder is free, as the mod last said
        self._flow_hist = [deque(maxlen=64) for _ in range(self.num_envs)]
        self._flow_cache: list[tuple[float, np.ndarray] | None] = [None] * self.num_envs
        self._sizes = (len(_SCALARS), spec.n_items, spec.n_items, spec.n_items, spec.n_kinds, spec.n_kinds, spec.n_techs,
                       len(RESOURCES), len(RESOURCES), len(MINE_TARGETS), spec.n_kinds, spec.n_kinds, spec.n_techs)
        self._closed = False

    # ------------------------------------------------------------------ protocol
    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Start a fresh episode (new map, new server process) in the given envs (all when None)."""
        ids = list(range(self.num_envs)) if env_ids is None else [int(i) for i in torch.as_tensor(env_ids).flatten().tolist()]
        self._run(self._reset_one, [(i,) for i in ids])

    def raw(self) -> RawObs:
        """State of every env after its last step / reset (envs never reset before are reset now), with what the machines hold, measured (``evidence``: the mod's
        ``macro_evidence``, snapshot version 3; ``trace.snapshot`` writes it into the snapshot).  Read-only in the game; ``None`` for an env whose mod has no such call."""
        r = self._raw_obs()
        if getattr(self, "cfg", None) is not None and self.cfg.record_log:  # (a backend built without __init__, as some tests do, keeps no log)
            r.evidence = [self._evidence(i) for i in range(len(self.instances))]
        return r

    def _evidence(self, i: int) -> dict | None:
        try:
            return self.instances[i].call("macro_evidence")
        except BridgeError:  # a mod from before snapshot version 3
            return None

    def _raw_obs(self) -> RawObs:
        """State of every env after its last step / reset (envs never reset before are reset now)."""
        missing = [i for i, o in enumerate(self._obs) if o is None]
        if missing:
            self.reset(torch.tensor(missing))
        obs = self._obs
        d = self.device

        def col(key: str, dtype) -> torch.Tensor:
            return torch.as_tensor(np.stack([o[key] for o in obs]), dtype=dtype, device=d)

        f32, b = torch.float32, torch.bool
        sp = self.spec
        # (RawObs field, shape without the batch dimension) of the measured logistics features
        logistics_fields = (("idle_cause", (sp.n_kinds, len(IDLE_CAUSES))), ("flow_eta", (sp.n_items,)), ("site_dist", (sp.n_kinds,)),
                            ("ore_dist", (len(RESOURCES),)), ("water_dist", ()), ("base_extent", (2,)),
                            ("skill_record", (sp.n_kinds, len(SKILL_RECORD))), ("builder_busy", ()), ("link_tiles", ()),
                            ("entities_per_pack", ()))

        def measured(name: str, shape: tuple[int, ...]) -> torch.Tensor:
            rows = []
            for o in obs:
                v = o.get(name) if isinstance(o, dict) else None
                if v is None:
                    rows.append(np.zeros(shape, np.float32))
                    continue
                v = np.asarray(v, np.float32)
                if v.size != int(np.prod(shape)):
                    raise BridgeError(f"observation field {name} has {v.size} values, expected {int(np.prod(shape))} (shape {shape})")
                rows.append(v.reshape(shape))
            return torch.as_tensor(np.stack(rows), dtype=f32, device=d)

        return RawObs(
            t=col("t", f32), stock=col("stock", f32), produced=col("produced", f32), consumed=col("consumed", f32),
            machines=col("machines", f32), working=col("working", f32), tech_done=col("tech_done", b),
            research_cur=col("research_cur", torch.long), research_frac=col("research_frac", f32),
            tech_progress=col("tech_progress", f32),
            queue_len=col("queue_len", torch.long), queue_time=col("queue_time", f32),
            power_cap=col("power_cap", f32), power_demand=col("power_demand", f32), power_sat=col("power_sat", f32),
            ore=col("ore", f32), spots_free=col("spots_free", f32), mine_ok=col("mine_ok", b),
            site_ok=col("site_ok", b), pole_need=col("pole_need", f32),
            rocket_parts=col("rocket_parts", f32), rocket_ready=col("rocket_ready", b), launched=col("launched", b),
            # threat fields: filled by the executor's defence layer when the map has enemies
            evolution=self._threat("evolution"), kills=self._threat("kills"), losses=self._threat("losses"),
            # measured features of MacroSpec(logistics=...): the executor reports none of them yet (slice E), so each reads
            # "not measured" (zero) in every spec; a value the executor does send under the field's name is taken as it is
            **{name: measured(name, shape) for name, shape in logistics_fields},
            # MacroSpec(builder_jobs=True): the action on the builder (docs/MACRO_SPEC.md section 10; the real builder, docs/EXECUTOR.md 15.12)
            **({"pending_job": self._pending_jobs(d)} if self.spec.builder_jobs else {}),
        )

    def _pending_list(self) -> list:
        """The state behind RawObs.pending_job, one entry per env, made on first use (a stub backend of a test is built without __init__)."""
        p = getattr(self, "_pending", None)
        if p is None:
            p = self._pending = [PENDING_NONE] * len(self._builder_busy)
        return p

    def _pending_jobs(self, d) -> torch.Tensor:
        """[B] long, RawObs.pending_job: the BUILD the builder works on while it is busy, PENDING_HOUSEKEEPING for a job the executor started
        itself, PENDING_NONE when it is free (``builder_busy`` 0: with the release, from the job's last placement on)."""
        pend = getattr(self, "_pending", None) or [PENDING_NONE] * len(self._obs)
        busy = getattr(self, "_builder_busy", None) or [0.0] * len(self._obs)
        return torch.tensor([p if b > 0 else PENDING_NONE for p, b in zip(pend, busy)], dtype=torch.long, device=d)

    def _threat(self, key: str) -> torch.Tensor:
        vals = [float((o or {}).get(key, 0.0) or 0.0) if isinstance(o, dict) else 0.0 for o in self._obs]
        return torch.tensor(vals, dtype=torch.float32, device=self.device)

    def step(self, actions: torch.Tensor) -> None:
        """Apply one action per env and advance every game by that action's duration."""
        acts = [int(a) for a in torch.as_tensor(actions).flatten().tolist()]
        if len(acts) != self.num_envs:
            raise ValueError(f"expected {self.num_envs} actions, got {len(acts)}")
        if any(o is None for o in self._obs):
            raise FactorioError("step() before reset()")
        self._run(self._step_one, list(enumerate(acts)))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._pool.shutdown(wait=True)
        for inst in self.instances:
            inst.close()

    def __enter__(self) -> "RealBackend":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ extras (not part of the protocol)
    def map_seed(self, env: int, episode: int) -> int:
        return self.seed + 2 * (env + self.num_envs * episode) if self.cfg.reseed else self.seed + 2 * env

    def info(self, env: int = 0, **flags) -> dict:
        """Executor diagnostics (``sites=True``, ``caps=True``, ``entities=True`` add detail)."""
        return self.instances[env].call("macro_info", **flags)

    def threat(self, env: int = 0, **args) -> dict:
        """The enemy side of the game: pollution, evolution, nests, attack groups, hits and losses
        (``radius``, ``since_group``, ``since_lost``; the lists need executor cfg ``threat_log``)."""
        return self.instances[env].call("macro_threat", timeout=120, **args)

    def cheat(self, env: int = 0, *, items: dict[str, float] | None = None, techs: list[str] | None = None,
              all_techs: bool = False) -> None:
        """Testing aid, NOT an action: put items/fluids into the stockpile, finish technologies.
        The cached observation of the env is refreshed."""
        self.instances[env].call("macro_cheat", items=items or {}, techs=techs or [], all_techs=all_techs)
        self._obs[env] = self._read_obs(env, 0)

    def do(self, env: int, verb: str, arg: str | None = None) -> None:
        """Convenience for scripts and tests: step one env with a named action, WAIT in the others."""
        actions = torch.full((self.num_envs,), self.spec.A_WAIT, dtype=torch.long)
        actions[env] = self.spec.encode_action(verb, arg)
        self.step(actions)

    @property
    def ups(self) -> list[float]:
        """Recent game ticks per wall-clock second of every env."""
        return list(self._ups)

    @property
    def total_ticks(self) -> int:
        return sum(self.env_ticks)

    @property
    def total_step_seconds(self) -> float:
        """Wall-clock seconds spent stepping, summed over envs (they run in parallel)."""
        return sum(self.env_step_seconds)

    # ------------------------------------------------------------------ internals
    def _run(self, fn, arg_list: list[tuple]) -> None:
        if len(arg_list) == 1:
            fn(*arg_list[0])
            return
        futures = [self._pool.submit(fn, *args) for args in arg_list]
        errors = []
        for f in futures:
            try:
                f.result()
            except Exception as e:  # collect, so that every env finishes its step first
                errors.append(e)
        if errors:
            raise errors[0]

    def _reset_one(self, i: int) -> None:
        inst = self.instances[i]
        self._close_game_records(i)
        seed = self.map_seed(i, self.episodes[i])
        self.episodes[i] += 1
        self.map_seeds[i] = seed
        inst.stop()
        save = inst.create_map("macro", seed=seed, map_gen_settings=self._map_gen)
        inst.start(save)
        info = inst.call("macro_reset", timeout=self.cfg.reset_timeout, spec=self._spec_json, cfg=self._executor_cfg, record=self.cfg.record_log, test_ops=self.cfg.test_ops)
        info["map_seed"] = seed
        self.reset_info[i] = info
        self._obs[i] = self._read_obs(i, 0)

    def _step_one(self, i: int, action: int) -> None:
        inst = self.instances[i]
        verb, arg = self.spec.decode_action(action)
        self.last_refused[i] = None
        ticks = self.spec.action_duration(action)
        req = {"v": verb, "arg": arg, "ticks": ticks}
        if verb == "launch":
            req["ticks"] = self.cfg.launch_max_ticks  # the executor stops the clock when the rocket has left
            req["fail_ticks"] = ticks
        if inst.idle_speed:
            req["speed"] = inst.game_speed  # full speed while the ticks run; macro_obs drops it again
        if verb == "build" and self._builder is not None:
            rec = self._builder.prepare(inst, arg, i)  # plans the BUILD on the map around the site and sends the plan (or why there is none) to the mod
            if not rec.get("skipped"):
                self._builder_log[i].append(rec)
        t0 = time.perf_counter()
        res = inst.call("macro_step", **req)
        if res.get("ok") and verb == "build":
            self._pending_list()[i] = action  # the builder's job, while the builder is busy (RawObs.pending_job, read after the poll)
        if not res.get("ok"):
            err = str(res.get("err", ""))
            if err.startswith("blocked: builder_busy"):
                self.busy_refusals[i] += 1  # the one builder is busy with a job: the BUILD did not happen
                self.last_refused[i] = err
            elif err.startswith("blocked:"):
                self.blocked_actions[i] += 1  # enemy units stood where the machine was to go: nothing happened
                self.last_refused[i] = err
            else:
                self.rejected_actions[i] += 1
                self.last_reject[i] = f"{self.spec.describe_action(action)}: {res.get('err')}"
        before = self._obs[i]["tick"]
        obs = self._read_obs(i, req["ticks"])
        dt = time.perf_counter() - t0
        ran = int(obs["tick"] - before)
        self.env_ticks[i] += ran
        self.env_step_seconds[i] += dt
        if ran >= 60 and dt > 0:
            self._ups[i] = 0.5 * self._ups[i] + 0.5 * ran / dt
        self._obs[i] = obs

    def _read_obs(self, i: int, ticks: int) -> dict:
        """Wait until the env's game has run its ticks, then fetch and parse the observation."""
        inst = self.instances[i]
        idle = inst.idle_speed or None
        t0 = time.perf_counter()
        if ticks > 0:
            # first look early: at most a fifth of what the previous step's speed predicts
            time.sleep(min(0.2 * ticks / self._ups[i], 0.02))
        while True:
            s = inst.call("macro_obs", idle=idle)
            if not s.startswith("busy"):
                if self.spec.logistics and self._drive_jobs(i):
                    s = inst.call("macro_obs", idle=idle)  # the skill acted: the observation is of the world after its actions
                return self._after_obs(i, self._parse(s))
            left = int(s.split(",")[1])
            elapsed = time.perf_counter() - t0
            if elapsed > self.cfg.step_timeout:
                raise FactorioError(f"env {i}: step timed out with {left} ticks left\n{inst.log_tail(20)}")
            # every poll tells how fast this run is going: sleep through most of what is left
            done = ticks - left
            rate = max(done / elapsed if done > 0 else 0.0, 0.5 * self._ups[i])
            time.sleep(min(max(0.9 * left / rate, 0.0001), 0.5))

    # ------------------------------------------------------------------ counters and measured features (slice E)
    def _final_marker(self, i: int, failed: list[tuple[str, Exception]], last_t: float | None) -> dict:
        """The marker ``{"what", "error", "last_report_t", "game_t"}`` of a game whose final counters report or job abort failed, and a WARNING in the log for
        each failure (used by ``_close_game_records`` and by ``write_sidecars`` of a game that is still running)."""
        for what, e in failed:
            _LOG.warning("env %d: the %s of the game failed (%s: %s); the game's counters end at t=%s, so the audit cannot see its last "
                         "stretch", i, what, type(e).__name__, e, last_t, exc_info=e)
        return {"what": ", ".join(w for w, _ in failed), "error": "; ".join(f"{type(e).__name__}: {e}" for _, e in failed),
                "last_report_t": last_t, "game_t": float(self._obs[i]["t"]) if self._obs[i] is not None and "t" in self._obs[i] else None}

    def _close_game_records(self, i: int) -> None:
        """Before a game's server is stopped: take its last counters report and archive its records.

        A final report or a job abort that fails (the server is gone, the virtual scope changed, ``t`` went back) is NEVER dropped silently:
        it is logged at WARNING and written down as a marker, ``{"what", "error", "last_report_t", "game_t"}``, in ``final_report_archive``
        (aligned with ``counter_archive``), in the game's ``job_stats`` (``final_report_missing``, which ``scripts/play.py`` copies into the
        trace's meta) and, by ``write_sidecars``, in ``X.final_report_missing.json``.  It is not re-raised: this runs in the middle of a reset
        or a close, where the server may legitimately be dead and an exception would also skip the archiving below (the lines already taken
        stay, and the other envs' resets must still run); the marker is what tells the audit that the file ends early.  The two steps are tried
        independently, so a failed report does not cost the running job its record."""
        failed: list[tuple[str, Exception]] = []
        last_t = float(self._counters[i][-1]["t"]) if self._counters[i] else None
        if self._obs[i] is not None and self._counters[i]:
            try:
                self.counters_report(i, force=True)
            except Exception as e:
                failed.append(("final counters report", e))
            if self.spec.logistics:
                try:
                    self._poll_jobs(i, abort=self._job_running[i])  # a job still running when the game ends gets its record (status timeout)
                except Exception as e:
                    failed.append(("job abort", e))
        marker = None
        if failed:
            marker = self._final_marker(i, failed, last_t)
            self.job_stats[i] = {**self.job_stats[i], "final_report_missing": marker["error"]}
        drv = self._drivers[i]
        if self.job_stats[i] and drv is not None:
            self.job_stats[i].update(actions=drv.actions, rejected=drv.rejected, masked=drv.masked, driver_calls=drv.calls, why=list(drv.why), **({"evidence": drv.evidence} if drv.evidence else {}))
            drv.actions = drv.rejected = drv.calls = drv.masked = 0
            drv.why, drv.evidence = [], None
        if self.job_stats[i]:
            self.job_stats_archive[i].append(self.job_stats[i])
            self.job_stats[i] = {}
        if self._counters[i] or self.job_records[i]:
            self.counter_archive[i].append(self._counters[i])
            self.job_archive[i].append(self.job_records[i])
            self.final_report_archive[i].append(marker)
            if hasattr(self, "modlog_archive"):
                self.modlog_archive[i].append(self._read_modlog(i, final=True))
        self._counters[i], self.job_records[i] = [], []
        self._jobs_seen[i], self._builder_busy[i], self._job_running[i] = 0, 0.0, False
        self._pending_list()[i] = PENDING_NONE
        if getattr(self, "_builder", None) is not None:   # (a stub backend of a test has none)
            self._builder.reset(i)
        if self._drivers[i] is not None:
            self._drivers[i].job_id = None
        self._flow_hist[i].clear()
        self._flow_cache[i] = None

    def _after_obs(self, i: int, obs: dict) -> dict:
        """Called with every parsed observation of env ``i``: takes a counters report when one is due and, under a logistics spec,
        adds the measured features (RawObs fields that ``raw()`` takes from the observation dict under their own names)."""
        self.counters_report(i, force=False, obs=obs)
        if self.spec.logistics:
            self._poll_jobs(i)
            self._builder_fields(i, obs)
            if self.cfg.measure_logistics:
                self._measured_features(i, obs)
        return obs

    def _drive_jobs(self, i: int) -> int:
        """Run the job skill's loop (macro_job_obs -> policy -> macro_job_step) for as long as the job's clock allows: the actions
        the game time of the step that has just ended has paid for.  -> actions issued (docs/EXECUTOR.md 14.3)."""
        drv = self._drivers[i]
        if drv is None or not self._job_running[i]:
            return 0
        inst = self.instances[i]
        return drv.advance(inst, inst.call("macro_jobs", since=self._jobs_seen[i]))

    def _job_geometry(self) -> tuple[int, int]:
        """(window, level) of the job task the skill works on: the side of its window and its micro level number."""
        import re

        jt = self._jt
        m = re.search(r"(\d+)$", jt.name)
        return int(jt.task.size), int(m.group(1)) if m else 0

    def _poll_jobs(self, i: int, abort: bool = False) -> None:
        """Take the jobs the mod has finished since the last call (``macro_jobs``) as logi-job/2 lines, and note how long the builder
        is busy (what ``RawObs.builder_busy`` reports)."""
        from ..exec_builder import BUILDER_HASH
        from ..skills import ORACLE_SKILL_HASH, job_record

        inst = self.instances[i]
        drv = self._drivers[i]
        res = inst.call("macro_jobs", since=self._jobs_seen[i], **({"abort": True} if abort else {}))
        self._job_running[i] = bool(res.get("running"))
        self.job_stats[i] = {k: int(res.get(k) or 0) for k in ("started", "blocked", "flat", "depots")}
        if self._builder is not None:  # the real builder: jobs it ran, and why a BUILD of a job kind was the flat build instead (counts per reason)
            fw = res.get("flat_why")
            self.job_stats[i]["builder"] = int(res.get("builder") or 0)
            self.job_stats[i]["flat_why"] = {str(k): int(v) for k, v in fw.items()} if isinstance(fw, dict) else {}
        self._jobs_seen[i] = int(res["n"])
        self._builder_busy[i] = float(res.get("busy") or 0.0)
        pend = self._pending_list()
        if self._builder_busy[i] <= 0:
            pend[i] = PENDING_NONE
        elif pend[i] == PENDING_NONE:
            pend[i] = PENDING_HOUSEKEEPING  # busy with a job no BUILD of this game started (the executor's own)
        told: list[dict] = []
        for raw in res["new"] if isinstance(res.get("new"), list) else []:
            # a real-builder job keeps the skill hash of the scripted skill ("oracle": scripted, not learned: trace.scripted_pieces); the record's own
            # ``executor: "e3"`` says that the character walked, mined and placed it
            hash_ = BUILDER_HASH if raw.get("executor") == "e3" else (drv.skill_hash if drv is not None else ORACLE_SKILL_HASH)
            self.job_records[i].append(job_record(self.spec, raw, hash_, *self._job_geometry()))
            told.append({"job": int(raw["job"]), "hash": hash_, "window": self._job_geometry()[0], "level": self._job_geometry()[1]})
        if told:  # the mod logs the identity each finished job carries (a "job_skill" line): the job log's skill_hash is then witnessed too
            inst.call("macro_job_skills", skills=told)

    def counters_report(self, i: int = 0, force: bool = False, obs: dict | None = None) -> dict | None:
        """Ask the game for its counters and append one logi-counters/3 line to the env's list (always when the list is empty or
        ``force``; otherwise when ``cfg.counters_every`` game seconds have passed since the last line).  -> the line or None."""
        log = self._counters[i]
        o = obs if obs is not None else self._obs[i]
        if o is None:
            return None
        if log and not force and float(o["t"]) - log[-1]["t"] < self.cfg.counters_every:
            return None
        res = self.instances[i].call("macro_counters")
        rec = self._counters_record(res, log[0]["virtual_scope"] if log else None)
        if log and rec["t"] < log[-1]["t"]:
            raise FactorioError(f"env {i}: the counters report goes back in time ({rec['t']} < {log[-1]['t']})")
        log.append(rec)
        return rec

    def _counters_record(self, res: dict, first_scope: list[str] | None) -> dict:
        from ..trace import COUNTERS_FORMAT, ENTITY_CLASSES, FLOW_SCOPES, OTHER_MOVES

        known = self.spec.gd.items  # every name of the game data: fluids such as steam are names of `moved` and `path` (logi-counters/3)
        def tab(d):  # an empty Lua table arrives as []; a name the game data does not know is a bug, not something to drop
            if not isinstance(d, dict):
                return {}
            bad = sorted(k for k in d if k not in known)
            if bad:
                raise FactorioError(f"the counters name {bad[:3]}, which is not in the game data")
            return {k: float(v) for k, v in d.items()}
        moved, ins_tot, rem_tot = {}, {}, {}
        mv = res.get("moved") if isinstance(res.get("moved"), dict) else {}
        for scope in FLOW_SCOPES:
            d = mv.get(scope) if isinstance(mv.get(scope), dict) else {}
            ins, rem = tab(d.get("inserted")), tab(d.get("removed"))
            moved[scope] = {"inserted": ins, "removed": rem}
            for it, v in ins.items():
                ins_tot[it] = ins_tot.get(it, 0.0) + v
            for it, v in rem.items():
                rem_tot[it] = rem_tot.get(it, 0.0) + v
        produced, consumed = tab(res.get("produced")), tab(res.get("consumed"))
        path = {}
        for it in sorted(set(produced) | set(consumed) | set(ins_tot) | set(rem_tot)):
            path[it] = {"consumed": consumed.get(it, 0.0), "daemon_inserted": ins_tot.get(it, 0.0),
                        "produced": produced.get(it, 0.0), "daemon_removed": rem_tot.get(it, 0.0)}
        ent = {}
        for side in ("lost", "rebuilt"):
            d = res.get(side) if isinstance(res.get(side), dict) else {}
            ent[side] = {c: float(d.get(c, 0)) for c in ENTITY_CLASSES}
        scope = [str(x) for x in res.get("virtual_scope") or []]
        if first_scope is not None and sorted(scope) != sorted(first_scope):
            raise FactorioError(f"the game's virtual_scope changed during the game: {first_scope} -> {scope}")
        rec = {"format": COUNTERS_FORMAT, "t": float(res["t"]), "virtual_scope": scope, "moved": moved, "path": path, "entities": ent}
        # script moves that belong to no flow scope (the keys of trace.OTHER_MOVES, all cumulative gross counts), and what was placed and
        # cleared (docs/EXECUTOR.md section 14).  `real_moves` (optional) is emitted only once a cell has stood
        # (the furnace's ends, exact: docs/EXECUTOR.md 14.3).
        om = res.get("other") if isinstance(res.get("other"), dict) else {}
        rec["other_moves"] = {k: tab(om.get(k)) for k in OTHER_MOVES}
        rr = res.get("real")  # the cells' endpoint moves, exact from their furnaces (mod: skill.real_moves); only when a cell ever stood
        if isinstance(rr, dict) and rr:
            rec["real_moves"] = tab(rr)
        rec["placed"] = float(res.get("placed") or 0)
        cl = res.get("cleared") if isinstance(res.get("cleared"), dict) else {}
        rec["cleared"] = {"trees": float(cl.get("trees", 0)), "rocks": float(cl.get("rocks", 0))}
        return rec

    def episode_counters(self, env: int = 0, episode: int = 0) -> list[dict]:
        """The counters lines of game number ``episode`` of the env (a finished game's, or the one in progress after a final report)."""
        if episode < len(self.counter_archive[env]):
            return list(self.counter_archive[env][episode])
        if episode == len(self.counter_archive[env]):
            if self._obs[env] is not None and self._counters[env]:
                self.counters_report(env, force=True)
            return list(self._counters[env])
        raise IndexError(f"env {env} has played {len(self.counter_archive[env])} finished games")

    def _read_modlog(self, i: int, final: bool = False) -> str | None:
        """The mod's chained log of the game in progress (``macro_log.jsonl`` in the instance's script-output, inside the repo's instance folder), when one is kept."""
        if not getattr(getattr(self, "cfg", None), "record_log", False):
            return None
        try:
            self.instances[i].call("macro_log_flush", final=final)  # the mod writes its log in blocks: the lines that wait go to the file first
        except Exception:  # the server is gone: what reached the file is all there is (the audit sees a log that ends early)
            pass
        p = self.instances[i].script_output / "macro_log.jsonl"
        return p.read_text(encoding="utf-8") if p.exists() else None

    def episode_modlog(self, env: int = 0, episode: int = 0) -> str | None:
        """The mod's log of game number ``episode`` of the env (a finished game's, or what the game in progress has written so far)."""
        arch = getattr(self, "modlog_archive", None)
        if arch is None:  # (a backend built without __init__, as some tests do, has archived no log)
            return None
        if episode < len(arch[env]):
            return arch[env][episode]
        return self._read_modlog(env) if episode == len(arch[env]) else None

    def episode_final_report(self, env: int = 0, episode: int = 0) -> dict | None:
        """The marker of game ``episode`` of the env if its final counters report (or job abort) failed (``_close_game_records``), else None.
        A game in progress has none."""
        if episode < len(self.final_report_archive[env]):
            return self.final_report_archive[env][episode]
        return None

    def episode_jobs(self, env: int = 0, episode: int = 0) -> list[dict]:
        if episode < len(self.job_archive[env]):
            return list(self.job_archive[env][episode])
        return list(self.job_records[env]) if episode == len(self.job_archive[env]) else []

    def write_sidecars(self, trace_path, env: int = 0, episode: int = 0) -> dict:
        """Write ``X.counters.jsonl`` (and ``X.jobs.jsonl`` when jobs were run) beside the trace ``X.jsonl`` (docs/LOGI_EVAL.md
        section 5).  -> {"counters": path, "jobs": path | None}.  The records of a finished game were closed when it ended: writing them
        leaves the game in progress alone (its running job is aborted only when it is that game's files that are asked for)."""
        from pathlib import Path

        from ..trace import sidecar_path

        out: dict = {"counters": None, "jobs": None}
        Path(trace_path).parent.mkdir(parents=True, exist_ok=True)
        running = episode == len(self.counter_archive[env])  # the game in progress: nothing has closed its records yet
        failed: list[tuple[str, Exception]] = []
        if running and self.spec.logistics and self._job_running[env]:  # the game is still on: a running job ends with its record
            try:
                self._poll_jobs(env, abort=True)
            except Exception as e:  # a game that cannot report is MARKED (below), never lost: play.py goes on to save the trace
                failed.append(("job abort", e))
        try:
            recs = self.episode_counters(env, episode)
        except Exception as e:  # (the same: the server may be gone; the lines already taken stay)
            if not running:
                raise
            failed.append(("final counters report", e))
            recs = list(self._counters[env])
        if recs:
            p = sidecar_path(trace_path, ".counters.jsonl")
            p.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
            out["counters"] = p
        jobs = self.episode_jobs(env, episode)
        if jobs:
            p = sidecar_path(trace_path, ".jobs.jsonl")
            p.write_text("".join(json.dumps(r) + "\n" for r in jobs), encoding="utf-8")
            out["jobs"] = p
        text = self.episode_modlog(env, episode)
        if text:  # the mod's unsigned log (docs/LOGI_EVAL.md 5.6): the audit compares the trace's decisions and evidence with it
            p = sidecar_path(trace_path, ".modlog.jsonl")
            p.write_text(text, encoding="utf-8")
            out["modlog"] = p
        miss = self.episode_final_report(env, episode)
        if failed:  # a running game whose report or job abort failed: the same marker as when a game is closed (the audit reads it: UNAUDITED, not a crash)
            miss = self._final_marker(env, failed, float(recs[-1]["t"]) if recs else None)
            self.job_stats[env] = {**self.job_stats[env], "final_report_missing": miss["error"]}
        if miss:  # the counters of this game end early: say so beside them (an absent key means the report was taken)
            p = sidecar_path(trace_path, ".final_report_missing.json")
            p.write_text(json.dumps(miss, indent=1) + "\n", encoding="utf-8")
            out["final_report_missing"] = p
        return out

    def _measured_features(self, i: int, obs: dict) -> None:
        """The measured RawObs fields of the logistics variant that the mod can read from the game (``macro_logi``: idle machines
        by cause, the planner's distances, the factory's extent, entities per pack) and the per-item ``flow_eta`` (flow.py)."""
        res = self.instances[i].call("macro_logi")
        for key in ("idle_cause", "site_dist", "ore_dist", "water_dist", "base_extent", "entities_per_pack"):
            obs[key] = np.asarray(res[key], np.float32).reshape(-1)
        obs["flow_eta"] = self._flow_eta(i, obs)

    def _builder_fields(self, i: int, obs: dict) -> None:
        """The builder and its record (docs/EXECUTOR.md section 14), filled whenever the variant is on: seconds until it is free;
        per kind over its last jobs."""
        from ..skills import skill_record_row

        obs["builder_busy"] = np.asarray([self._builder_busy[i]], np.float32)
        by_kind: dict[str, list[dict]] = {}
        for j in self.job_records[i]:
            by_kind.setdefault(j["kind"], []).append(j)
        rec = np.zeros((self.spec.n_kinds, len(SKILL_RECORD)), np.float32)
        for kind, jobs in by_kind.items():
            rec[self.spec.kind_index[kind]] = skill_record_row(jobs)
        obs["skill_record"] = rec.reshape(-1)

    def _flow_eta(self, i: int, obs: dict) -> np.ndarray:
        """Per item: the rate it was made at over the last window against the most the machine counts could make with perfect
        movement of items (``factorio_rl.flow.ideal_rates``, the reference ``factory_eta`` uses too).  Recomputed every
        ``cfg.flow_eta_every`` game seconds (one linear program per item); 0 where no machine kind that stands makes the item or
        no full window has passed (read: not measured)."""
        from .. import flow

        sp, t = self.spec, float(obs["t"])
        hist = self._flow_hist[i]
        if not hist or t - hist[-1][0] >= 60.0:
            hist.append((t, np.array(obs["produced"], np.float64), np.array(obs["stock"], np.float64)))
        cache = self._flow_cache[i]
        if cache is not None and t - cache[0] < self.cfg.flow_eta_every:
            return cache[1]
        eta = np.zeros(sp.n_items, np.float32)
        past = next((h for h in hist if t - h[0] >= 120.0 and t - h[0] <= 2 * self.cfg.flow_eta_every), None)
        if past is not None:
            dt = t - past[0]
            machines = np.asarray(obs["machines"], np.float64)
            made = ((sp.kind_out > 0) & (machines[:, None] > 0)).any(0)
            names = [sp.items[j] for j in np.nonzero(made)[0]]
            free = {sp.items[j]: max(0.0, (past[2][j] - float(obs["stock"][j])) / dt) for j in range(sp.n_items)}
            ideal = flow.ideal_rates(sp, machines, names, free)
            rate = (np.asarray(obs["produced"], np.float64) - past[1]) / dt
            for n, j in zip(names, np.nonzero(made)[0]):
                if ideal[n] > 1e-12:
                    eta[j] = float(np.clip(rate[j] / ideal[n], 0.0, 2.0))
        self._flow_cache[i] = (t, eta)
        return eta

    def _parse(self, s: str) -> dict:
        parts = s.split("|")
        if len(parts) != len(self._sizes):
            raise BridgeError(f"observation has {len(parts)} sections, expected {len(self._sizes)}")
        arrs = []
        for p, n in zip(parts, self._sizes):
            a = np.array(p.split(","), dtype=np.float64)
            if a.shape[0] != n:
                raise BridgeError(f"observation section has {a.shape[0]} values, expected {n}")
            arrs.append(a)
        sc, stock, produced, consumed, machines, working, tech, ore, spots, mine_ok, site_ok, pole_need, tech_progress = arrs
        out = {name: sc[j] for j, name in enumerate(_SCALARS)}
        out["t"] = out["t"] / TICKS_PER_SECOND  # sent as ticks since the episode started
        out.update(stock=stock, produced=produced, consumed=consumed, machines=machines, working=working,
                   tech_done=tech > 0.5, ore=ore, spots_free=spots, mine_ok=mine_ok > 0.5, site_ok=site_ok > 0.5,
                   pole_need=pole_need, tech_progress=tech_progress)
        for k in ("research_cur", "queue_len"):
            out[k] = np.int64(round(float(out[k])))
        for k in ("rocket_ready", "launched"):
            out[k] = np.bool_(out[k] > 0.5)
        return out
