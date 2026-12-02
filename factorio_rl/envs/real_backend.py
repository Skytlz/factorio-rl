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

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import torch

from ..instance import BridgeError, FactorioError, FactorioInstance, map_gen_settings
from ..spec import IDLE_CAUSES, MINE_TARGETS, RESOURCES, SKILL_RECORD, TICKS_PER_SECOND, MacroSpec, RawObs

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
        self._pool = ThreadPoolExecutor(max_workers=self.num_envs, thread_name_prefix="factorio-env")
        self._obs: list[dict | None] = [None] * self.num_envs
        self._ups = [20000.0] * self.num_envs
        self.episodes = [0] * self.num_envs  # episodes started per env
        self.map_seeds = [self.seed] * self.num_envs
        self.reset_info: list[dict] = [{} for _ in range(self.num_envs)]  # the executor's map survey
        self.last_reject: list[str | None] = [None] * self.num_envs
        self.rejected_actions = [0] * self.num_envs  # actions the executor refused (should stay 0)
        self.blocked_actions = [0] * self.num_envs  # builds that enemy units on the site prevented (enemy mode)
        self.env_ticks = [0] * self.num_envs  # game ticks run by step(), per env
        self.env_step_seconds = [0.0] * self.num_envs  # wall-clock time spent in step(), per env
        # sections of the observation string (see _parse); the per-technology progress is the last one
        self._sizes = (len(_SCALARS), spec.n_items, spec.n_items, spec.n_items, spec.n_kinds, spec.n_kinds, spec.n_techs,
                       len(RESOURCES), len(RESOURCES), len(MINE_TARGETS), spec.n_kinds, spec.n_kinds, spec.n_techs)
        self._closed = False

    # ------------------------------------------------------------------ protocol
    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Start a fresh episode (new map, new server process) in the given envs (all when None)."""
        ids = list(range(self.num_envs)) if env_ids is None else [int(i) for i in torch.as_tensor(env_ids).flatten().tolist()]
        self._run(self._reset_one, [(i,) for i in ids])

    def raw(self) -> RawObs:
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
        )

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
        seed = self.map_seed(i, self.episodes[i])
        self.episodes[i] += 1
        self.map_seeds[i] = seed
        inst.stop()
        save = inst.create_map("macro", seed=seed, map_gen_settings=self._map_gen)
        inst.start(save)
        info = inst.call("macro_reset", timeout=self.cfg.reset_timeout, spec=self._spec_json, cfg=self._executor_cfg)
        info["map_seed"] = seed
        self.reset_info[i] = info
        self._obs[i] = self._read_obs(i, 0)

    def _step_one(self, i: int, action: int) -> None:
        inst = self.instances[i]
        verb, arg = self.spec.decode_action(action)
        ticks = self.spec.action_duration(action)
        req = {"v": verb, "arg": arg, "ticks": ticks}
        if verb == "launch":
            req["ticks"] = self.cfg.launch_max_ticks  # the executor stops the clock when the rocket has left
            req["fail_ticks"] = ticks
        if inst.idle_speed:
            req["speed"] = inst.game_speed  # full speed while the ticks run; macro_obs drops it again
        t0 = time.perf_counter()
        res = inst.call("macro_step", **req)
        if not res.get("ok"):
            if str(res.get("err", "")).startswith("blocked:"):
                self.blocked_actions[i] += 1  # enemy units stood where the machine was to go: nothing happened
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
                return self._parse(s)
            left = int(s.split(",")[1])
            elapsed = time.perf_counter() - t0
            if elapsed > self.cfg.step_timeout:
                raise FactorioError(f"env {i}: step timed out with {left} ticks left\n{inst.log_tail(20)}")
            # every poll tells how fast this run is going: sleep through most of what is left
            done = ticks - left
            rate = max(done / elapsed if done > 0 else 0.0, 0.5 * self._ups[i])
            time.sleep(min(max(0.9 * left / rate, 0.0001), 0.5))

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
