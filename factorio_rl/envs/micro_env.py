"""Skill-level ("micro") real-game environment: the *smelting cell* placement task.

The strategist level abstracts spatial layout away.  This environment is the level below:
a policy places individual entities on a small grid in the **real** game and the real
mechanics decide what the layout is worth - a burner mining drill mines only if ore lies in
its mining area, hands the ore over only if its drop position lies on a furnace, and the
furnace smelts whatever really arrives.  No virtual logistics, nothing is simulated in
Python.

Task
    A ``size x size`` arena (default 12 x 12 tiles) holds a random iron-ore patch.  The agent
    owns a few entities (level 1: one burner mining drill and one stone furnace; level 2:
    two of each; level 3: drill, furnace, burner inserter and wooden chest).  Every step it
    places one entity, ``action = (entity type, direction, y, x)`` flattened to one index,
    or chooses ``done``.  After ``placement_steps`` steps the game runs for ``eval_ticks``
    ticks and the reward is the number of iron plates smelted in the arena (level 3: the
    plates that reached the chest) times ``reward_scale``.

Batching
    One Factorio server hosts ``arenas_per_instance`` arenas on one surface and several
    servers are driven from threads.  One RCON call applies the actions of all arenas of a
    server and returns their action masks (real ``surface.can_place_entity`` results) and
    what the game did; the evaluation window runs once for all arenas of a server; arenas
    are reset in place (no server restart).  All episodes of the vector env are synchronous.

Interface
    Same as :class:`factorio_rl.envs.macro_vec.MacroVecEnv`: ``num_envs``, ``obs_dim``,
    ``obs_shape``, ``n_actions``, ``device``; ``reset() -> (obs, mask)``;
    ``step(actions) -> (obs, mask, reward, done, info)`` with automatic resets;
    ``action_seconds(actions)``.

See docs/MICRO.md for the encodings and the measured numbers.
"""
from __future__ import annotations

import hashlib
import json
import math
import signal
import sys
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
import torch

from .. import paths
from ..gamedata.model import parse_energy
from ..instance import FactorioError, FactorioInstance, map_gen_settings

MOD_NAME = "factorio_rl_micro"
DIR_NAMES = ("north", "east", "south", "west")
ORE_LEVELS = 15  # an ore tile holds level * ore_unit ore, level in 1..15
_NONE, _OFFSET = 255, 8  # record encoding of the mod (scripts/micro.lua)
_REC_BYTES = 10
_LEVEL_CHARS = np.frombuffer(b"0123456789abcdef", dtype=np.uint8)

# Inventories of the built-in levels: (entity, count) in action / observation order.
LEVELS: dict[int, tuple[tuple[str, int], ...]] = {
    1: (("burner-mining-drill", 1), ("stone-furnace", 1)),
    2: (("burner-mining-drill", 2), ("stone-furnace", 2)),
    3: (("burner-mining-drill", 1), ("stone-furnace", 1), ("burner-inserter", 1), ("wooden-chest", 1)),
}

# Hand-over latencies of the real game in ticks, measured on Factorio 2.1.25 (they are checked
# against the game by tests/test_micro.py).  Everything else in :func:`expected_plates` comes
# from the prototype data.
FIRST_PLATE_LATENCY = 5  # first plate is finished at  mining + smelting + 5  ticks
NEXT_PLATE_LATENCY = 4  # plate k >= 2 is finished at  k * mining + smelting + 4  ticks
INSERTER_LATENCY = 39  # a burner inserter needs 39 more ticks to carry a finished plate into a chest

# ------------------------------------------------------------------------------ prototype data
_GEOMETRY_TYPES = ("mining-drill", "furnace", "assembling-machine", "inserter", "container")
_geometry_cache: dict[str, dict] = {}
_numbers_cache: dict[tuple, dict] = {}


def _raw_dump() -> dict:
    dump = paths.GAMEDATA_CACHE / "data-raw-dump.json"
    if not dump.exists():
        from ..gamedata import GameData

        GameData.load()  # creates the cache from the local install
    return json.loads(dump.read_text())


def entity_geometry(names) -> dict[str, dict]:
    """Footprint and hand-over vectors of entities, read from the installed game's prototypes
    (the cached ``factorio --dump-data`` output), never hand-written.

    ``{name: {kind, w, h, dirs, drop, pickup, radius, power_w}}``: ``drop`` / ``pickup`` are
    the vectors for the *north* orientation relative to the entity centre (mining drill:
    ``vector_to_place_result``; inserter: ``insert_position`` / ``pickup_position``);
    ``power_w`` is the burner power of drills and furnaces (0 for the others).
    """
    missing = [n for n in names if n not in _geometry_cache]
    if missing:
        raw = _raw_dump()
        for name in missing:
            for kind in _GEOMETRY_TYPES:
                p = raw.get(kind, {}).get(name)
                if p is not None:
                    break
            else:
                raise KeyError(f"no placeable prototype {name!r} among {_GEOMETRY_TYPES}")
            (x0, y0), (x1, y1) = p["collision_box"]
            drop = p.get("vector_to_place_result") if kind == "mining-drill" else p.get("insert_position") if kind == "inserter" else None
            _geometry_cache[name] = {
                "kind": kind,
                "w": max(1, math.ceil(x1 - x0 - 1e-6)),
                "h": max(1, math.ceil(y1 - y0 - 1e-6)),
                "dirs": 4 if drop is not None else 1,
                "drop": tuple(drop) if drop is not None else None,
                "pickup": tuple(p["pickup_position"]) if kind == "inserter" else None,
                "radius": float(p["resource_searching_radius"]) if kind == "mining-drill" else None,
                "power_w": parse_energy(p.get("energy_usage")) if kind in ("mining-drill", "furnace", "assembling-machine") else 0.0,
            }
        del raw
    return {n: _geometry_cache[n] for n in names}


def task_numbers(drill: str = "burner-mining-drill", furnace: str = "stone-furnace", ore: str = "iron-ore",
                 recipe: str = "iron-plate", fuel: str = "coal") -> dict:
    """Speeds of the smelting chain from the installed game's prototypes:
    ``mining_ticks`` per ore, ``smelting_ticks`` per plate, ``fuel_joules`` per fuel item."""
    key = (drill, furnace, ore, recipe, fuel)
    if key not in _numbers_cache:
        raw = _raw_dump()
        mining = 60.0 * float(raw["resource"][ore]["minable"]["mining_time"]) / float(raw["mining-drill"][drill]["mining_speed"])
        smelting = 60.0 * float(raw["recipe"][recipe]["energy_required"]) / float(raw["furnace"][furnace]["crafting_speed"])
        _numbers_cache[key] = {
            "mining_ticks": int(round(mining)), "smelting_ticks": int(round(smelting)),
            "fuel_joules": parse_energy(raw["item"][fuel]["fuel_value"]), "fuel_stack": int(raw["item"][fuel]["stack_size"]),
        }
    return _numbers_cache[key]


def expected_plates(eval_ticks: int, pairs: int = 1, *, via_inserter: bool = False) -> int:
    """Plates a correct layout yields in an evaluation window of ``eval_ticks`` ticks.

    Every drill -> furnace pair is an independent line: the drill delivers one ore per
    ``mining_ticks`` (burner drill on iron ore: 240) and the furnace needs ``smelting_ticks``
    (192) for it, which is less, so plate ``k`` is finished ``k * mining + smelting`` ticks
    after the start plus the measured hand-over latency (plates at ticks 437, 676, 916, ...).
    With ``via_inserter`` the plate counts when it has reached the chest (39 ticks later).
    Valid while no ore tile runs dry (``eval_ticks <= ore_unit * mining_ticks``)."""
    nums = task_numbers()
    m, s = nums["mining_ticks"], nums["smelting_ticks"]
    t = int(eval_ticks) - (INSERTER_LATENCY if via_inserter else 0)
    if t < m + s + FIRST_PLATE_LATENCY:
        return 0
    return pairs * max(1, (t - s - NEXT_PLATE_LATENCY) // m)


def rotate(vec, direction: int) -> tuple[float, float]:
    """Rotate a north-orientation vector to direction 0 N, 1 E, 2 S, 3 W (clockwise quarter turns)."""
    x, y = vec
    for _ in range(direction % 4):
        x, y = -y, x
    return x, y


class MicroSpec:
    """Action and observation encoding of the placement task (no running game needed).

    Actions: ``a = channel * H * W + y * W + x`` where a channel is an (entity type,
    direction) pair - directional entities (drill, inserter) have four channels, the others
    one - and ``(x, y)`` is the tile of the entity's top-left corner; the last index is
    ``A_DONE``.

    Observation: ``[C, H, W]`` float planes (flattened row-major to ``obs_dim``):

    ========================  ====================================================================
    ``C_ORE``                 ore amount of the tile / (15 * ore_unit), 0 = no ore
    ``C_OCC + k``             tile is occupied by an entity of type ``k``
    ``C_DIR + d``             tile is occupied by a directional entity facing ``d`` (N, E, S, W)
    ``C_DROP``                the game's drop position of a placed drill / inserter is on this tile
    ``C_PICK``                (only with inserters) an inserter's pickup position is on this tile
    ``C_INV + k``             constant plane: remaining entities of type ``k`` / initial count
    ``C_TIME``                constant plane: placement steps left / placement_steps
    ========================  ====================================================================
    """

    def __init__(self, level: int = 1, size: int = 12, inventory=None, placement_steps: int | None = None):
        inv = tuple((str(n), int(c)) for n, c in (inventory if inventory is not None else LEVELS[level]))
        self.level, self.size = level, int(size)
        self.W = self.H = self.size
        self.cells = self.W * self.H
        self.inventory = inv
        self.types = [n for n, _ in inv]
        self.counts = np.array([c for _, c in inv], np.int64)
        self.n_types = len(inv)
        self.geometry = entity_geometry(self.types)
        geo = [self.geometry[n] for n in self.types]
        self.kinds = [g["kind"] for g in geo]
        self.footprint = [(g["w"], g["h"]) for g in geo]
        self.n_dirs = [g["dirs"] for g in geo]
        self.channels: list[tuple[int, int]] = [(k, d) for k in range(self.n_types) for d in range(self.n_dirs[k])]
        self.chan_type = np.array([k for k, _ in self.channels], np.int64)
        self.chan_dir = np.array([d for _, d in self.channels], np.int64)
        self.chan_first = [self.channels.index((k, 0)) for k in range(self.n_types)]
        self.n_channels = len(self.channels)
        self.n_actions = self.n_channels * self.cells + 1
        self.A_DONE = self.n_actions - 1
        self.placement_steps = int(placement_steps) if placement_steps is not None else int(self.counts.sum())
        self.has_pickup = any(g["pickup"] is not None for g in geo)
        self.reward_source = "stored" if "container" in self.kinds else "smelted"
        self.C_ORE = 0
        self.C_OCC = 1
        self.C_DIR = self.C_OCC + self.n_types
        self.C_DROP = self.C_DIR + 4
        self.C_PICK = self.C_DROP + 1 if self.has_pickup else -1
        self.C_INV = self.C_DROP + (2 if self.has_pickup else 1)
        self.C_TIME = self.C_INV + self.n_types
        self.n_planes = self.C_TIME + 1
        self.obs_shape = (self.n_planes, self.H, self.W)
        self.obs_dim = self.n_planes * self.cells

    # ---------------------------------------------------------------- actions
    def type_index(self, t) -> int:
        return self.types.index(t) if isinstance(t, str) else int(t)

    def encode_action(self, entity, x: int, y: int, direction: int = 0) -> int:
        k = self.type_index(entity)
        if not (0 <= x < self.W and 0 <= y < self.H and 0 <= direction < self.n_dirs[k]):
            raise ValueError(f"bad placement {self.types[k]} x={x} y={y} direction={direction}")
        return (self.chan_first[k] + direction) * self.cells + y * self.W + x

    def decode_action(self, a: int):
        """-> ``(type index, x, y, direction)`` or ``None`` for the done action."""
        a = int(a)
        if a == self.A_DONE:
            return None
        if not 0 <= a < self.A_DONE:
            raise IndexError(a)
        c, cell = divmod(a, self.cells)
        return int(self.chan_type[c]), cell % self.W, cell // self.W, int(self.chan_dir[c])

    def describe_action(self, a: int) -> str:
        d = self.decode_action(a)
        if d is None:
            return "done"
        k, x, y, direction = d
        facing = f" facing {DIR_NAMES[direction]}" if self.n_dirs[k] > 1 else ""
        return f"place {self.types[k]} at ({x}, {y}){facing}"

    # ---------------------------------------------------------------- geometry
    def tiles(self, k: int, x: int, y: int) -> list[tuple[int, int]]:
        w, h = self.footprint[k]
        return [(x + i, y + j) for j in range(h) for i in range(w)]

    def _vec_tile(self, k: int, x: int, y: int, direction: int, key: str):
        vec = self.geometry[self.types[k]][key]
        if vec is None:
            return None
        w, h = self.footprint[k]
        vx, vy = rotate(vec, direction)
        return math.floor(x + w / 2 + vx), math.floor(y + h / 2 + vy)

    def drop_tile(self, k: int, x: int, y: int, direction: int):
        """Tile on which entity ``k`` anchored at ``(x, y)`` facing ``direction`` puts its items
        (may lie outside the arena), or ``None`` for entities that put nothing anywhere."""
        return self._vec_tile(k, x, y, direction, "drop")

    def pickup_tile(self, k: int, x: int, y: int, direction: int):
        return self._vec_tile(k, x, y, direction, "pickup")

    def unflatten(self, obs: torch.Tensor) -> torch.Tensor:
        return obs.reshape(*obs.shape[:-1], *self.obs_shape)

    @property
    def fingerprint(self) -> str:
        """Identifies the encoding (stored in PPO checkpoints, like ``MacroSpec.fingerprint``)."""
        blob = json.dumps({"inventory": self.inventory, "size": self.size, "steps": self.placement_steps,
                           "geometry": {n: [g["w"], g["h"], g["dirs"]] for n, g in self.geometry.items()},
                           "n_actions": self.n_actions, "obs_shape": self.obs_shape}, sort_keys=True)
        return "micro-" + hashlib.sha1(blob.encode()).hexdigest()[:12]

    def summary(self) -> str:
        inv = ", ".join(f"{c}x {n}" for n, c in self.inventory)
        return (f"MicroSpec[level {self.level}: {inv}] arena {self.W}x{self.H}, {self.n_actions} actions "
                f"({self.n_channels} channels), obs {self.obs_shape}, {self.placement_steps} placement steps")


def render(spec: MicroSpec, planes) -> str:
    """ASCII picture of one arena's ``[C, H, W]`` planes (debugging, docs): ``.`` empty, ``o`` ore,
    ``^ > v <`` a drill (or ``n e s w`` an inserter) facing that way, ``F`` furnace, ``C`` chest,
    ``*`` a still uncovered drop tile; upper case ``O`` marks ore under an entity-free drop tile."""
    planes = np.asarray(planes.detach().cpu() if torch.is_tensor(planes) else planes).reshape(spec.obs_shape)
    grid = [["o" if planes[spec.C_ORE, y, x] > 0 else "." for x in range(spec.W)] for y in range(spec.H)]
    occ = planes[spec.C_OCC:spec.C_OCC + spec.n_types] > 0.5
    facing = np.argmax(planes[spec.C_DIR:spec.C_DIR + 4], 0)
    for y in range(spec.H):
        for x in range(spec.W):
            if planes[spec.C_DROP, y, x] > 0.5 and not occ[:, y, x].any():
                grid[y][x] = "O" if grid[y][x] == "o" else "*"
            for k in range(spec.n_types):
                if occ[k, y, x]:
                    kind = spec.kinds[k]
                    grid[y][x] = ("^>v<"[facing[y, x]] if kind == "mining-drill" else "nesw"[facing[y, x]] if kind == "inserter"
                                  else "C" if kind == "container" else "F")
    return "\n".join(" ".join(row) for row in grid)


# ------------------------------------------------------------------------------ ore patches
def sample_patches(rng: np.random.Generator, n: int, size: int, radius: tuple[float, float] = (1.2, 2.6)) -> np.ndarray:
    """``[n, size, size]`` uint8 ore levels (0 = no ore): one noisy elliptical blob per arena
    at a random position, richer towards its centre."""
    lo, hi = radius
    c = rng.uniform(1.0, size - 1.0, (n, 2))
    r = rng.uniform(lo, hi, (n, 2))
    grid = np.arange(size) + 0.5
    dx = (grid[None, None, :] - c[:, 0, None, None]) / r[:, 0, None, None]
    dy = (grid[None, :, None] - c[:, 1, None, None]) / r[:, 1, None, None]
    d2 = dx * dx + dy * dy
    ore = d2 + rng.uniform(-0.3, 0.3, d2.shape) < 1.0
    idx = np.arange(n)
    ore[idx, np.floor(c[:, 1]).astype(int), np.floor(c[:, 0]).astype(int)] = True
    rich = rng.uniform(0.45, 1.0, (n, 1, 1))
    level = np.ceil(ORE_LEVELS * rich * (1.0 - 0.6 * np.clip(d2, 0.0, 1.0)))
    return np.where(ore, np.clip(level, 1, ORE_LEVELS), 0).astype(np.uint8)


# ------------------------------------------------------------------------------ configuration
@dataclass
class MicroConfig:
    level: int = 1  # 1: drill + furnace; 2: two of each; 3: drill, furnace, burner inserter, chest
    arena_size: int = 12  # tiles per side (<= 16)
    arenas_per_instance: int = 256  # arenas hosted by one server
    instance_ids: tuple[int, ...] = (30, 31, 32, 33)  # FactorioInstance ids, one server each
    eval_ticks: int = 3600  # length of the evaluation window (60 ticks = 1 game second)
    reward_scale: float = 0.1  # reward = reward_scale * plates
    shaping_ore: float = 0.0  # optional shaping: reward for placing a drill that reaches ore (0 = off)
    shaping_smelted: float = 0.0  # optional shaping for levels with a chest, where only stored plates count:
    #                               every plate that was smelted pays this fraction of a stored one (0 = off)
    placement_steps: int | None = None  # steps per episode (default: number of entities in the inventory)
    inventory: tuple[tuple[str, int], ...] | None = None  # custom (entity, count) list instead of `level`
    seed: int = 0
    device: str = "cpu"
    ore_unit: int = 40  # ore per level on a tile (levels 1..15 -> 40..600 ore)
    fuel_count: int = 5  # minimum coal pre-inserted into every burner entity (raised for long windows)
    patch_radius: tuple[float, float] = (1.2, 2.6)  # range of the ore blob's semi-axes in tiles
    # The three launcher settings below are passed on to FactorioInstance, which applies them.
    game_speed: float = 100000.0  # game.speed while ticks run: lifts the 60 x speed UPS cap out of the way
    idle_speed: float | None = 100.0  # game.speed while placing / waiting for the agent: a tick-paused server
    #                                   busy-waits at 60 x speed loops per second.  Measured with 4 x 256 arenas:
    #                                   100 -> 6 % of a core per waiting server, 1000 -> 43 %, None (stay at
    #                                   game_speed) -> 100 %, for 13.6k / 13.6k / 14.0k episodes/s
    single_thread_update: bool = True  # update-runner-threads-count=1 (14x faster ticks on these maps, measured)
    arena_gap: int = 4  # out-of-map tiles between arenas
    start_timeout: float = 120.0


def _tiny_map() -> dict:
    """The servers need a save; nauvis itself is unused, so make it small and empty."""
    mgs = map_gen_settings(water=0.0, trees=0.0)
    mgs["width"] = mgs["height"] = 64
    for name in ("coal", "stone", "copper-ore", "iron-ore", "uranium-ore", "crude-oil"):
        mgs["autoplace_controls"][name] = {"frequency": 1, "size": 0, "richness": 1}
    return mgs


def exit_on_sigterm() -> None:
    """Make SIGTERM (``timeout``, ``kill``) unwind the Python stack the way Ctrl-C does, so that
    ``with MicroVecEnv(...)`` stops its servers; the servers run in their own sessions and
    would otherwise survive their owner.  For scripts; call it from the main thread."""
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))


def _close_instances(instances: list, pool) -> None:
    for inst in instances:
        try:
            inst.close()
        except Exception:
            pass
    instances.clear()
    if pool is not None:
        pool.shutdown(wait=False)


class MicroVecEnv:
    """Vectorised smelting-cell environment on real Factorio servers (see the module docstring).

    ``MicroVecEnv(MicroConfig(level=2, instance_ids=(30, 31)))`` or ``MicroVecEnv(level=2, ...)``.
    Use as a context manager or call :meth:`close`; the servers are stopped either way when
    the object is garbage collected.
    """

    def __init__(self, cfg: MicroConfig | None = None, **overrides):
        cfg = replace(cfg or MicroConfig(), **overrides)
        cfg.instance_ids = tuple(int(i) for i in cfg.instance_ids)
        if not cfg.instance_ids or len(set(cfg.instance_ids)) != len(cfg.instance_ids):
            raise ValueError("instance_ids must be a non-empty tuple of distinct ids")
        if not 4 <= cfg.arena_size <= 16:
            raise ValueError("arena_size must be in 4..16")
        if cfg.arenas_per_instance < 1 or cfg.eval_ticks < 1:
            raise ValueError("arenas_per_instance and eval_ticks must be positive")
        self.cfg = cfg
        self.spec = spec = MicroSpec(cfg.level, cfg.arena_size, cfg.inventory, cfg.placement_steps)
        if spec.n_actions > 0xFFF:
            raise ValueError("too many actions for the 3-hex-digit wire format")
        nums = task_numbers()
        if cfg.eval_ticks > cfg.ore_unit * nums["mining_ticks"]:
            raise ValueError(f"eval_ticks={cfg.eval_ticks}: a drill on a poor tile would run dry; raise ore_unit "
                             f"to at least {math.ceil(cfg.eval_ticks / nums['mining_ticks'])}")
        # enough fuel for the whole window at the hungriest machine's burner power
        power = max(g["power_w"] for g in spec.geometry.values())
        self.fuel_count = max(int(cfg.fuel_count), math.ceil(cfg.eval_ticks / 60.0 * power / nums["fuel_joules"]) + 1)
        if self.fuel_count > nums["fuel_stack"]:
            raise ValueError(f"eval_ticks={cfg.eval_ticks} needs {self.fuel_count} fuel items, more than one stack")
        self._max_eval_ticks = min(int((self.fuel_count - 1) * nums["fuel_joules"] / power * 60.0), cfg.ore_unit * nums["mining_ticks"])
        self.device = torch.device(cfg.device)
        self.n_instances = len(cfg.instance_ids)
        self.arenas_per_instance = n = int(cfg.arenas_per_instance)
        self.num_envs = self.n_instances * n
        self.obs_shape, self.obs_dim, self.n_actions = spec.obs_shape, spec.obs_dim, spec.n_actions
        self.placement_steps = spec.placement_steps
        self.reward_source = spec.reward_source
        self.patch_fn = None  # optional hook: f(rng, n) -> [n, H, W] uint8 ore levels (benchmarks, curricula)
        self._rng = np.random.default_rng(cfg.seed)
        self._act_hex = np.array([f"{a:03x}".encode() for a in range(spec.n_actions)], dtype="S3")
        self._bits = np.arange(spec.W, dtype=np.uint16)
        self._slices = [slice(k * n, (k + 1) * n) for k in range(self.n_instances)]
        self._started = False
        self.timing = {"step_rcon": 0.0, "eval": 0.0, "collect": 0.0, "reset_rcon": 0.0, "wall": 0.0}
        self._timing = np.zeros((self.n_instances, 4))
        self.game_info: list[dict] = []
        self.episodes_done = 0
        self.steps_done = 0
        self._stats = np.zeros(8)  # running sums over finished episodes, see pop_stats()
        self.max_chains = int(spec.counts.min())  # complete production chains the inventory allows

        N, H, W = self.num_envs, spec.H, spec.W
        self._planes = np.zeros((N, spec.n_planes, H, W), np.float32)
        self._levels = np.zeros((N, H, W), np.uint8)
        self._free = np.zeros((N, spec.n_types, H, W), bool)
        self._inv = np.zeros((N, spec.n_types), np.int64)
        self._locked = np.zeros(N, bool)
        self._mask_np = np.zeros((N, spec.n_actions), bool)
        self._ones = torch.ones(spec.n_actions, dtype=torch.float32, device=self.device)
        self._t = 0
        self._ep_return = np.zeros(N)
        self._ep_placed = np.zeros(N, np.int64)
        self._ep_invalid = np.zeros(N, np.int64)
        self._ep_on_ore = np.zeros(N, np.int64)
        self._ep_shaping = np.zeros(N)
        self.last_records: np.ndarray | None = None  # [N, 10] what the game reported for the last step

        self._instances: list[FactorioInstance] = []
        self._pool = ThreadPoolExecutor(max_workers=self.n_instances, thread_name_prefix="micro") if self.n_instances > 1 else None
        self._finalizer = weakref.finalize(self, _close_instances, self._instances, self._pool)
        try:
            self._instances.extend(self._map(self._start_instance, list(cfg.instance_ids)))
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------ servers
    def _map(self, fn, *cols):
        """Run ``fn`` once per instance (threads; RCON and tick waiting release the GIL)."""
        if self._pool is None:
            return [fn(*args) for args in zip(*cols)]
        futures = [self._pool.submit(fn, *args) for args in zip(*cols)]
        results, error = [], None
        for f in futures:
            try:
                results.append(f.result())
            except BaseException as e:  # wait for the other threads before raising
                error = error or e
        if error is not None:
            raise error
        return results

    def _start_instance(self, iid: int) -> FactorioInstance:
        cfg, spec = self.cfg, self.spec
        # the launcher keeps the game at idle_speed and raises it to game_speed only while ticks run
        inst = FactorioInstance(instance_id=iid, mods=(MOD_NAME,), game_speed=cfg.game_speed, idle_speed=cfg.idle_speed,
                                update_threads=1 if cfg.single_thread_update else None)
        try:
            save = inst.create_map("micro", seed=1, map_gen_settings=_tiny_map())
            inst.start(save, timeout=cfg.start_timeout)
            n = self.arenas_per_instance
            info = inst.call(
                "setup", timeout=300.0, n=n, cols=math.ceil(math.sqrt(n)), size=spec.size, gap=cfg.arena_gap,
                ore="iron-ore", ore_unit=cfg.ore_unit, product="iron-plate", fuel_item="coal",
                types=[{"name": name, "dirs": spec.n_dirs[k], "count": int(spec.counts[k]),
                        "fuel": self.fuel_count if spec.kinds[k] != "container" else 0}
                       for k, name in enumerate(spec.types)],
            )
            if info["n_actions"] != spec.n_actions:
                raise FactorioError(f"mod and MicroSpec disagree on the action count: {info['n_actions']} vs {spec.n_actions}")
            for k, t in enumerate(info["types"]):
                if (t["w"], t["h"]) != spec.footprint[k] or t["kind"] != spec.kinds[k]:
                    raise FactorioError(f"prototype geometry of {t['name']} differs between the data dump and the game: {t}")
            self.game_info.append(info)
            return inst
        except BaseException:
            inst.close()
            raise

    def close(self) -> None:
        """Stop all servers (idempotent)."""
        self._finalizer()

    def __enter__(self) -> "MicroVecEnv":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------ wire format
    def _decode_free(self, hexmask: str, n: int) -> np.ndarray:
        """Row bitmasks (4 hex digits per row, bit x = anchor column x) -> ``[n, types, H, W]`` bool."""
        spec = self.spec
        rows = np.frombuffer(bytes.fromhex(hexmask), dtype=">u2").reshape(n, spec.n_types, spec.H)
        return ((rows[..., None] >> self._bits) & 1).astype(bool)

    def _inst_reset(self, k: int, levels: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        ore = _LEVEL_CHARS[levels].tobytes().decode("ascii")
        res = self._instances[k].call("reset", ore=ore)
        free = self._decode_free(res["m"], levels.shape[0])
        self._timing[k, 3] += time.perf_counter() - t0
        return free

    def _inst_step(self, k: int, actions: np.ndarray, final: bool, next_levels):
        inst, cfg, n = self._instances[k], self.cfg, actions.shape[0]
        t0 = time.perf_counter()
        res = inst.call("step", a=self._act_hex[actions].tobytes().decode("ascii"))
        rec = np.frombuffer(bytes.fromhex(res["r"]), dtype=np.uint8).reshape(n, _REC_BYTES)
        free = self._decode_free(res["m"], n)
        t1 = time.perf_counter()
        self._timing[k, 0] += t1 - t0
        if not final:
            return rec, free, None, None
        inst.run_ticks(cfg.eval_ticks)
        t2 = time.perf_counter()
        col = inst.call("collect")
        plates = np.frombuffer(bytes.fromhex(col["p"]), dtype=">u2").reshape(n, 2).astype(np.int64)
        t3 = time.perf_counter()
        self._timing[k, 1] += t2 - t1
        self._timing[k, 2] += t3 - t2
        return rec, free, plates, self._inst_reset(k, next_levels)

    # ------------------------------------------------------------------ episode state
    def _sample(self, n: int) -> np.ndarray:
        if self.patch_fn is not None:
            levels = np.asarray(self.patch_fn(self._rng, n), np.uint8)
            if levels.shape != (n, self.spec.H, self.spec.W) or levels.max(initial=0) > ORE_LEVELS:
                raise ValueError("patch_fn must return [n, H, W] ore levels in 0..15")
            return levels
        return sample_patches(self._rng, n, self.spec.size, self.cfg.patch_radius)

    def _begin_episode(self, levels: np.ndarray, free: np.ndarray) -> None:
        spec = self.spec
        self._levels[:] = levels
        self._free[:] = free
        self._inv[:] = spec.counts
        self._locked[:] = False
        self._t = 0
        self._planes[:] = 0.0
        self._planes[:, spec.C_ORE] = levels.astype(np.float32) / ORE_LEVELS
        for a in (self._ep_return, self._ep_placed, self._ep_invalid, self._ep_on_ore, self._ep_shaping):
            a[:] = 0

    def _apply_records(self, rec: np.ndarray) -> np.ndarray:
        """Draw what the game reported about this step's placements into the planes.
        -> ``[N]`` float: drills placed with at least one resource in their mining area."""
        spec, planes = self.spec, self._planes
        status = rec[:, 0]
        placed = status == 0
        self._locked |= ~placed
        on_ore = np.zeros(self.num_envs)
        if not placed.any():
            return on_ore
        typ, x, y, d = rec[:, 1], rec[:, 2].astype(np.int64), rec[:, 3].astype(np.int64), rec[:, 4]
        for k in range(spec.n_types):
            idx = np.nonzero(placed & (typ == k))[0]
            if idx.size == 0:
                continue
            w, h = spec.footprint[k]
            xi, yi = x[idx], y[idx]
            for j in range(h):
                for i in range(w):
                    planes[idx, spec.C_OCC + k, yi + j, xi + i] = 1.0
                    if spec.n_dirs[k] > 1:
                        planes[idx, spec.C_DIR + d[idx].astype(np.int64), yi + j, xi + i] = 1.0
            self._inv[idx, k] -= 1
            geo = spec.geometry[spec.types[k]]
            for col, plane, vec in ((5, spec.C_DROP, geo["drop"]), (7, spec.C_PICK, geo["pickup"])):
                if plane < 0 or vec is None:
                    continue
                tx = rec[idx, col].astype(np.int64) - _OFFSET
                ty = rec[idx, col + 1].astype(np.int64) - _OFFSET
                ok = (tx >= 0) & (tx < spec.W) & (ty >= 0) & (ty < spec.H)  # the tile may lie outside the arena
                planes[idx[ok], plane, ty[ok], tx[ok]] = 1.0
            if spec.kinds[k] == "mining-drill":
                on_ore[idx] = rec[idx, 9] > 0
        self._ep_placed += placed
        self._ep_on_ore += on_ore.astype(np.int64)
        return on_ore

    def _observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        spec, planes, N = self.spec, self._planes, self.num_envs
        planes[:, spec.C_INV:spec.C_INV + spec.n_types] = (self._inv / spec.counts).astype(np.float32)[:, :, None, None]
        planes[:, spec.C_TIME] = (self.placement_steps - self._t) / self.placement_steps
        usable = self._free & (self._inv > 0)[:, :, None, None] & ~self._locked[:, None, None, None]
        mask = self._mask_np
        mask[:, :-1] = usable[:, spec.chan_type].reshape(N, -1)
        mask[:, -1] = True
        obs = torch.from_numpy(planes.reshape(N, -1).copy()).to(self.device)
        return obs, torch.from_numpy(mask.copy()).to(self.device)

    # ------------------------------------------------------------------ API
    def reset(self, ore_levels: np.ndarray | None = None, seed: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Start a new episode in every arena.  ``ore_levels`` (``[N, H, W]`` or ``[H, W]``
        uint8, 0..15) overrides the random patches of this one episode; ``seed`` re-seeds the
        patch generator first (same seed -> same sequence of patches)."""
        spec, N = self.spec, self.num_envs
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if ore_levels is None:
            levels = self._sample(N)
        else:
            levels = np.broadcast_to(np.asarray(ore_levels, np.uint8), (N, spec.H, spec.W)).copy()
            if levels.max(initial=0) > ORE_LEVELS:
                raise ValueError("ore levels must be in 0..15")
        t0 = time.perf_counter()
        free = self._map(self._inst_reset, range(self.n_instances), [levels[s] for s in self._slices])
        self._begin_episode(levels, np.concatenate(free))
        self._started = True
        self._collect_timing(time.perf_counter() - t0)
        return self._observe()

    def step(self, actions: torch.Tensor):
        """-> ``obs, mask, reward, done, info``.

        Invalid actions never reach the game: they are counted (``invalid`` in the episode
        summary) and replaced by ``done``.  On the last placement step of the episode the
        game runs the evaluation window, the reward of that step carries the plates, every
        arena is reset and ``obs`` / ``mask`` belong to the next episode; ``info`` then has
        ``final_obs`` (the finished layout) and ``episodes`` (one summary dict per arena:
        env, return, length, plates, smelted, stored, placed, drills_on_ore, invalid).
        ``info["terminated"]`` is true on that step (fixed horizon, the observation carries
        the time left), ``info["truncated"]`` is never true.
        """
        if not self._started:
            raise RuntimeError("call reset() first")
        spec, cfg, N = self.spec, self.cfg, self.num_envs
        t0 = time.perf_counter()
        act = actions.detach().to("cpu").long().numpy().reshape(N).copy()
        out_of_range = (act < 0) | (act >= spec.n_actions)
        act[out_of_range] = spec.A_DONE
        invalid = out_of_range | ~self._mask_np[np.arange(N), act]
        act[invalid] = spec.A_DONE
        self._ep_invalid += invalid

        final = self._t + 1 >= self.placement_steps
        next_levels = self._sample(N) if final else None
        results = self._map(
            self._inst_step, range(self.n_instances), [act[s] for s in self._slices], [final] * self.n_instances,
            [next_levels[s] if final else None for s in self._slices])
        rec = np.concatenate([r[0] for r in results])
        self.last_records = rec
        if np.any((rec[:, 0] == 2) & ~invalid):
            bad = int(np.nonzero((rec[:, 0] == 2) & ~invalid)[0][0])
            raise FactorioError(f"the game rejected a masked-valid action in env {bad}: {spec.describe_action(act[bad])}")
        on_ore = self._apply_records(rec)
        self._free[:] = np.concatenate([r[1] for r in results])
        self._t += 1
        self.steps_done += N

        shaping = cfg.shaping_ore * on_ore
        reward = shaping.copy()
        self._ep_shaping += shaping
        zeros = torch.zeros(N, dtype=torch.bool, device=self.device)
        info: dict = {"terminated": zeros, "truncated": zeros, "episodes": []}
        plates_r = np.zeros(N)
        if final:
            counts = np.concatenate([r[2] for r in results])  # [N, 2]: smelted, stored
            plates = counts[:, 1 if self.reward_source == "stored" else 0].astype(np.float64)
            plates_r = cfg.reward_scale * plates
            reward += plates_r
            if cfg.shaping_smelted and self.reward_source == "stored":
                smelt_r = cfg.reward_scale * cfg.shaping_smelted * counts[:, 0]
                shaping = shaping + smelt_r
                reward += smelt_r
                self._ep_shaping += smelt_r
            self._ep_return += reward
            final_obs, _ = self._observe()
            info["final_obs"] = final_obs
            info["terminated"] = torch.ones(N, dtype=torch.bool, device=self.device)
            ret, placed, inv_n, ore_n = self._ep_return.tolist(), self._ep_placed.tolist(), self._ep_invalid.tolist(), self._ep_on_ore.tolist()
            smelted, stored, pl = counts[:, 0].tolist(), counts[:, 1].tolist(), plates.tolist()
            T = self.placement_steps
            info["episodes"] = [
                {"env": i, "return": ret[i], "length": T, "plates": pl[i], "smelted": smelted[i], "stored": stored[i],
                 "placed": placed[i], "drills_on_ore": ore_n[i], "invalid": inv_n[i]}
                for i in range(N)
            ]
            self.episodes_done += N
            full = expected_plates(cfg.eval_ticks, via_inserter=self.reward_source == "stored")
            full = max(full, 1)
            self._stats += (N, plates.sum(), (plates > 0).sum(), (plates >= full).sum(), (plates >= full * self.max_chains).sum(),
                            self._ep_on_ore.sum(), self._ep_placed.sum(), self._ep_invalid.sum())
            self._begin_episode(next_levels, np.concatenate([r[3] for r in results]))
        else:
            self._ep_return += reward
        obs, mask = self._observe()
        as_t = lambda a: torch.from_numpy(np.asarray(a, np.float32)).to(self.device)
        info["terms"] = {"plates": as_t(plates_r), "shaping": as_t(shaping)}
        self._collect_timing(time.perf_counter() - t0)
        done = info["terminated"].clone()
        return obs, mask, as_t(reward), done, info

    def pop_stats(self) -> dict[str, float]:
        """Means over the episodes finished since the last call (and reset the counters):
        ``plates`` per episode, ``any`` = share with at least one plate, ``full`` = share with at
        least the plates of one complete chain (``expected_plates``), ``all`` = share with the
        plates of ``max_chains`` chains, ``drills_on_ore``, ``placed`` and ``invalid`` per
        episode.  Meant for training logs (``PPO(..., stats_hook=lambda trainer: env.pop_stats())``)."""
        n, plates, any_, full, all_, on_ore, placed, invalid = self._stats
        self._stats[:] = 0.0
        if n == 0:
            return {}
        return {"micro/episodes": float(n), "micro/plates": plates / n, "micro/any": any_ / n, "micro/full": full / n,
                "micro/all": all_ / n, "micro/drills_on_ore": on_ore / n, "micro/placed": placed / n,
                "micro/invalid": invalid / n}

    def set_eval_ticks(self, ticks: int) -> None:
        """Change the length of the evaluation window for the episodes that finish from now on
        (curricula, tests).  It cannot exceed the window the servers were set up for, because
        the amount of fuel put into every machine was chosen for that one."""
        ticks = int(ticks)
        if not 1 <= ticks <= self._max_eval_ticks:
            raise ValueError(f"eval_ticks must be in 1..{self._max_eval_ticks} for this env (fuel was sized at start-up)")
        self.cfg.eval_ticks = ticks

    def action_seconds(self, actions: torch.Tensor) -> torch.Tensor:
        """Duration of each action for duration-aware discounting: every placement step counts
        as one second (the evaluation window is part of the terminal step, nothing follows it)."""
        return self._ones[actions.to(self.device).long()]

    def _collect_timing(self, wall: float) -> None:
        t = self._timing.max(axis=0)  # the slowest server determines the wall time of a phase
        for i, key in enumerate(("step_rcon", "eval", "collect", "reset_rcon")):
            self.timing[key] += float(t[i])
        self.timing["wall"] += wall
        self._timing[:] = 0.0

    # ------------------------------------------------------------------ views of the current state
    @property
    def mask(self) -> torch.Tensor:
        return torch.from_numpy(self._mask_np.copy()).to(self.device)

    @property
    def ore_levels(self) -> np.ndarray:
        """``[N, H, W]`` uint8 ore levels of the current episode (as sent to the game)."""
        return self._levels.copy()

    @property
    def steps_left(self) -> int:
        return self.placement_steps - self._t

    def _locate(self, env_ids):
        ids = list(range(self.num_envs)) if env_ids is None else [int(i) for i in env_ids]
        per: dict[int, list[int]] = {}
        for i in ids:
            per.setdefault(i // self.arenas_per_instance, []).append(i)
        return ids, per

    def ground_truth(self, env_ids=None) -> list[dict]:
        """What the game holds in the given arenas, read from the surface by the mod's
        ``dump`` op (entities with position, direction, status, inventories; ore amounts).
        Slow - for tests and debugging."""
        ids, per = self._locate(env_ids)
        out = {}
        for k, members in per.items():
            res = self._instances[k].call("dump", timeout=120.0, ids=[i % self.arenas_per_instance for i in members])
            for i, d in zip(members, res):
                d["env"] = i
                out[i] = d
        return [out[i] for i in ids]

    def brute_force_mask(self, env_ids=None) -> np.ndarray:
        """``[len(env_ids), n_actions]`` bool: the action mask recomputed from scratch - one
        fresh ``can_place_entity`` call per placement action (all types, directions and
        anchors), combined with the mod's own inventory / locked bookkeeping."""
        spec = self.spec
        ids, per = self._locate(env_ids)
        out = {}
        for k, members in per.items():
            res = self._instances[k].call("mask_check", timeout=300.0, ids=[i % self.arenas_per_instance for i in members])
            for i, d in zip(members, res):
                bits = np.frombuffer(d["bits"].encode("ascii"), np.uint8) == ord("1")
                inv = np.asarray(d["inv"], np.int64)
                m = np.ones(spec.n_actions, bool)
                m[:-1] = bits & np.repeat(inv[spec.chan_type] > 0, spec.cells) & (not d["locked"])
                out[i] = m
        return np.stack([out[i] for i in ids])

    def server_status(self) -> list[dict]:
        return [inst.call("status") for inst in self._instances]


# ------------------------------------------------------------------------------ baselines
def random_valid_actions(mask: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Uniformly random valid action per env (the random baseline)."""
    return torch.multinomial(mask.float(), 1, generator=generator).squeeze(1)


class _Layout:
    """What the oracle knows about one arena: ore, occupancy, placed entities, inventory left."""

    __slots__ = ("ore", "occ", "ents", "inv")

    def __init__(self, ore: np.ndarray, occ: np.ndarray, ents: list[list[tuple[int, int, int]]], inv: list[int]):
        self.ore, self.occ, self.ents, self.inv = ore, occ, ents, inv

    def place(self, k: int, x: int, y: int, d: int, w: int, h: int) -> "_Layout":
        occ = self.occ.copy()
        occ[y:y + h, x:x + w] = True
        ents = list(self.ents)
        ents[k] = ents[k] + [(x, y, d)]
        inv = list(self.inv)
        inv[k] -= 1
        return _Layout(self.ore, occ, ents, inv)


class ScriptedOracle:
    """Solves the task from the observation alone (no access to the game or the env state).

    Stateless: every call reads the current planes - ore, occupancy, directions, remaining
    inventory -, searches (depth first, with backtracking) for a sequence of placements that
    completes as many production chains as the inventory allows, and returns its first step:

    * a *chain* is a drill with ore under it, a furnace covering the drill's drop tile and -
      if the level has them - an inserter whose pickup tile lies on that furnace plus a
      chest on the inserter's drop tile;
    * chains that are already begun are continued first, then new drills are tried on the
      richest free ore; the search looks ahead to the end, so a furnace is never put where
      it would make the remaining chains impossible;
    * if not all chains fit (a tiny patch in a corner) it settles for fewer; if nothing can
      be completed it answers ``done``.

    All geometry (footprints, drop / pickup vectors) comes from the game's prototype data.
    """

    def __init__(self, spec: MicroSpec):
        self.spec = spec
        kinds = spec.kinds
        self.k_drill = kinds.index("mining-drill")
        self.k_furnace = kinds.index("furnace")
        self.k_inserter = kinds.index("inserter") if "inserter" in kinds else None
        self.k_chest = kinds.index("container") if "container" in kinds else None
        if (self.k_inserter is None) != (self.k_chest is None):
            raise ValueError("the oracle needs inserters and chests together (or neither)")

    # -- reading the observation --------------------------------------------------------
    def _anchors(self, occ_k: np.ndarray, k: int) -> list[tuple[int, int]]:
        """Top-left tiles of the placed entities of type ``k`` (from its occupancy plane)."""
        w, h = self.spec.footprint[k]
        seen = np.zeros_like(occ_k)
        out = []
        for y, x in zip(*np.nonzero(occ_k)):
            if not seen[y, x]:
                seen[y:y + h, x:x + w] = True
                out.append((int(x), int(y)))
        return out

    def parse(self, planes: np.ndarray) -> _Layout:
        spec = self.spec
        occ_t = planes[spec.C_OCC:spec.C_OCC + spec.n_types] > 0.5
        dirs = planes[spec.C_DIR:spec.C_DIR + 4]
        ents = []
        for k in range(spec.n_types):
            ents.append([(x, y, int(np.argmax(dirs[:, y, x])) if spec.n_dirs[k] > 1 else 0) for x, y in self._anchors(occ_t[k], k)])
        inv = [int(v) for v in np.rint(planes[spec.C_INV:spec.C_INV + spec.n_types, 0, 0] * spec.counts)]
        return _Layout(planes[spec.C_ORE], occ_t.any(0), ents, inv)

    # -- geometry -----------------------------------------------------------------------
    def _inside(self, tile) -> bool:
        return tile is not None and 0 <= tile[0] < self.spec.W and 0 <= tile[1] < self.spec.H

    def _free(self, L: _Layout, tile) -> bool:
        return self._inside(tile) and not L.occ[tile[1], tile[0]]

    def _fits(self, L: _Layout, k: int, x: int, y: int) -> bool:
        w, h = self.spec.footprint[k]
        return x >= 0 and y >= 0 and x + w <= self.spec.W and y + h <= self.spec.H and not L.occ[y:y + h, x:x + w].any()

    def _put(self, L: _Layout, k: int, x: int, y: int, d: int = 0) -> _Layout:
        return L.place(k, x, y, d, *self.spec.footprint[k])

    def _covers(self, k: int, ent, tile) -> bool:
        w, h = self.spec.footprint[k]
        return tile is not None and ent[0] <= tile[0] < ent[0] + w and ent[1] <= tile[1] < ent[1] + h

    def _on_ore(self, L: _Layout, x: int, y: int) -> bool:
        w, h = self.spec.footprint[self.k_drill]
        return bool((L.ore[y:y + h, x:x + w] > 0).any())

    def _fed(self, L: _Layout) -> list[int]:
        """Indices of the furnaces that receive ore: a drill on ore drops onto them."""
        spec, kd, kf = self.spec, self.k_drill, self.k_furnace
        tiles = [spec.drop_tile(kd, x, y, d) for x, y, d in L.ents[kd] if self._on_ore(L, x, y)]
        return [i for i, f in enumerate(L.ents[kf]) if any(self._covers(kf, f, t) for t in tiles)]

    def _outputs(self, L: _Layout, furnace) -> list[tuple]:
        """Drop tiles of the inserters that take items out of ``furnace``."""
        spec, ki = self.spec, self.k_inserter
        return [spec.drop_tile(ki, x, y, d) for x, y, d in L.ents[ki] if self._covers(self.k_furnace, furnace, spec.pickup_tile(ki, x, y, d))]

    def chains(self, L: _Layout) -> int:
        """Number of complete production chains in the layout."""
        fed = self._fed(L)
        if self.k_inserter is None:
            return len(fed)
        kc = self.k_chest
        return sum(any(any(self._covers(kc, c, t) for c in L.ents[kc]) for t in self._outputs(L, L.ents[self.k_furnace][i])) for i in fed)

    def _furnace_options(self, L: _Layout, tile) -> list[tuple[int, int]]:
        """Free furnace anchors covering ``tile``, those that hide the least ore first."""
        kf = self.k_furnace
        w, h = self.spec.footprint[kf]
        out = [(tile[0] - i, tile[1] - j) for j in range(h) for i in range(w)]
        out = [(x, y) for x, y in out if self._fits(L, kf, x, y)]
        out.sort(key=lambda p: int((L.ore[p[1]:p[1] + h, p[0]:p[0] + w] > 0).sum()))
        return out

    def _inserter_options(self, L: _Layout, furnace) -> list[tuple[int, int, int]]:
        """(x, y, direction) of inserters that would pick up from ``furnace`` and drop onto a free tile."""
        spec, ki, kf = self.spec, self.k_inserter, self.k_furnace
        w, h = spec.footprint[kf]
        out = []
        for ix in range(furnace[0] - 1, furnace[0] + w + 1):
            for iy in range(furnace[1] - 1, furnace[1] + h + 1):
                if not self._fits(L, ki, ix, iy):
                    continue
                for d in range(4):
                    chest = spec.drop_tile(ki, ix, iy, d)
                    if self._covers(kf, furnace, spec.pickup_tile(ki, ix, iy, d)) and chest != (ix, iy) and self._free(L, chest):
                        out.append((ix, iy, d))
        return out

    def _drill_sites(self, L: _Layout) -> list[tuple[int, int]]:
        """Free drill anchors with ore under them, richest first."""
        spec, kd = self.spec, self.k_drill
        w, h = spec.footprint[kd]
        out = []
        for y in range(spec.H - h + 1):
            for x in range(spec.W - w + 1):
                amount = float(L.ore[y:y + h, x:x + w].sum())
                if amount > 0 and not L.occ[y:y + h, x:x + w].any():
                    out.append((-amount, y, x))
        out.sort()
        return [(x, y) for _, y, x in out]

    def _disjoint_sites(self, sites: list[tuple[int, int]], n: int) -> bool:
        """Can ``n`` drills stand on ``sites`` without overlapping?  (cheap necessary condition)"""
        if n <= 0:
            return True
        w, h = self.spec.footprint[self.k_drill]
        for i, (x, y) in enumerate(sites):
            rest = [(a, b) for a, b in sites[i + 1:] if abs(a - x) >= w or abs(b - y) >= h]
            if len(rest) >= n - 1 and self._disjoint_sites(rest, n - 1):
                return True
        return False

    # -- the search ---------------------------------------------------------------------
    def _search(self, L: _Layout, need: int, mask: np.ndarray | None = None):
        """Actions after which ``need`` more chains are complete, or ``None``.  ``mask``
        (the env's action mask) restricts the first action only."""
        if need <= 0:
            return []
        spec, kd, kf, ki, kc = self.spec, self.k_drill, self.k_furnace, self.k_inserter, self.k_chest
        ok = (lambda a: True) if mask is None else (lambda a: bool(mask[a]))
        if ki is not None:
            fed = [L.ents[kf][i] for i in self._fed(L)]
            # a chest for an inserter that already takes plates out of a working furnace
            if L.inv[kc] > 0:
                for f in fed:
                    for tile in self._outputs(L, f):
                        if self._free(L, tile) and ok(a := spec.encode_action(kc, *tile)):
                            rest = self._search(self._put(L, kc, *tile), need - 1)
                            if rest is not None:
                                return [a] + rest
            # an inserter for a working furnace that has no usable output yet
            if L.inv[ki] > 0 and L.inv[kc] > 0:
                for f in fed:
                    if any(self._inside(t) and (self._free(L, t) or any(self._covers(kc, c, t) for c in L.ents[kc])) for t in self._outputs(L, f)):
                        continue
                    for ix, iy, d in self._inserter_options(L, f):
                        if ok(a := spec.encode_action(ki, ix, iy, d)):
                            rest = self._search(self._put(L, ki, ix, iy, d), need)
                            if rest is not None:
                                return [a] + rest
        # a furnace for a drill that stands on ore and still drops onto free ground
        if L.inv[kf] > 0:
            for x, y, d in L.ents[kd]:
                tile = spec.drop_tile(kd, x, y, d)
                if not self._on_ore(L, x, y) or not self._free(L, tile):
                    continue
                for fx, fy in self._furnace_options(L, tile):
                    if ok(a := spec.encode_action(kf, fx, fy)):
                        rest = self._search(self._put(L, kf, fx, fy), need - (0 if ki is not None else 1))
                        if rest is not None:
                            return [a] + rest
        # a new drill on ore, facing a tile that is still free
        if L.inv[kd] > 0 and L.inv[kf] > 0 and (ki is None or (L.inv[ki] > 0 and L.inv[kc] > 0)):
            sites = self._drill_sites(L)
            if self._disjoint_sites(sites, min(need, L.inv[kd])):
                for x, y in sites:
                    for d in range(4):  # the drop tile lies outside the drill's own footprint
                        if self._free(L, spec.drop_tile(kd, x, y, d)) and ok(a := spec.encode_action(kd, x, y, d)):
                            rest = self._search(self._put(L, kd, x, y, d), need)
                            if rest is not None:
                                return [a] + rest
        return None

    def plan(self, planes: np.ndarray, mask: np.ndarray | None = None) -> list[int]:
        """The remaining placements for one arena (``[C, H, W]`` planes), best plan first:
        as many additional chains as possible; empty if nothing useful can be done."""
        L = self.parse(planes)
        limit = L.inv[self.k_furnace] if self.k_chest is None else L.inv[self.k_chest]
        for need in range(limit, 0, -1):
            actions = self._search(L, need, mask)
            if actions is not None:
                return actions
        return []

    def act_one(self, planes: np.ndarray, mask: np.ndarray) -> int:
        actions = self.plan(planes, mask)
        return actions[0] if actions else self.spec.A_DONE

    def act(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        planes = self.spec.unflatten(obs).detach().to("cpu").numpy()
        m = mask.detach().to("cpu").numpy()
        acts = [self.act_one(planes[i], m[i]) for i in range(planes.shape[0])]
        return torch.as_tensor(acts, dtype=torch.long, device=obs.device)


def run_policy(env: MicroVecEnv, act, episodes: int, seed: int | None = None) -> list[dict]:
    """Run ``act(obs, mask) -> actions`` until at least ``episodes`` episodes have finished;
    returns their summary dicts (whole batches, so every arena contributes equally)."""
    obs, mask = env.reset(seed=seed)
    out: list[dict] = []
    while len(out) < episodes:
        obs, mask, _, _, info = env.step(act(obs, mask))
        out.extend(info["episodes"])
    return out


def summarize(episodes: list[dict], full: float | None = None) -> dict:
    """Mean / max plates, share of episodes with any plate and (with ``full``) with ``>= full`` plates."""
    plates = np.array([e["plates"] for e in episodes], np.float64)
    out = {"episodes": int(plates.size), "plates_mean": float(plates.mean()), "plates_max": float(plates.max()),
           "plates_min": float(plates.min()), "any_rate": float((plates > 0).mean()),
           "return_mean": float(np.mean([e["return"] for e in episodes])),
           "placed_mean": float(np.mean([e["placed"] for e in episodes])),
           "drills_on_ore_mean": float(np.mean([e["drills_on_ore"] for e in episodes]))}
    if full is not None:
        out["full_rate"] = float((plates >= full).mean())
    return out


# ====================================================================================================
# Arena engine v2 (docs/MICRO.md Part II): level-agnostic placement tasks on the real game.
# The code above (MicroSpec, MicroVecEnv, ScriptedOracle, ...) is the old interface for levels 1 to 3 and
# is not touched by anything below.
# ====================================================================================================
from typing import Callable, NamedTuple, Protocol  # noqa: E402

# plane codes of the wire format; the master is mod/factorio_rl_micro/scripts/planes.lua (CODE) and the
# mod echoes its table in arena_setup, which MicroSpec-v2 compares with this one
PLANE_CODE = {"OCC": 0, "DIR": 64, "DROP": 68, "PICK": 69, "OPEN_BELT": 70, "OPEN_PIPE": 71, "POWERED": 72, "ST": 73,
              "FIXED": 77, "BLOCKED": 78, "FILL": 79, "ITEM": 80, "FLUID": 96, "RECIPE": 112, "CLEAR": 255}
ARENA_OPS = ("arena_setup", "arena_reset", "arena_step", "arena_sense", "arena_mark", "arena_collect", "arena_dump",
             "arena_mask_check", "arena_status")
TICKS_PER_MINUTE = 3600
_INFO_KINDS = ("transport-belt", "underground-belt", "splitter", "loader", "inserter", "pipe", "pipe-to-ground", "storage-tank",
               "electric-pole", "container", "logistic-container", "furnace", "assembling-machine", "mining-drill", "lab",
               "boiler", "generator", "offshore-pump", "electric-energy-interface", "burner-generator", "solar-panel")
_BELT_KINDS = ("transport-belt", "underground-belt", "splitter", "loader", "loader-1x1", "linked-belt")
_info_cache: dict[str, "EntityInfo"] = {}
_reach_cache: dict[str, float] = {}
# Prototype fields by which an entity acts beyond its own footprint (tiles, measured from its centre).  Walked
# generically through the whole prototype (fluid boxes included), so later vocabularies (roboport, beacon, ...) are covered.
_REACH_KEYS = ("max_distance", "max_underground_distance", "maximum_wire_distance", "supply_area_distance",
               "resource_searching_radius", "logistics_radius", "construction_radius", "connection_distance")
_REACH_VECTORS = ("pickup_position", "insert_position", "vector_to_place_result")


def _walk_reach(node) -> float:
    best = 0.0
    if isinstance(node, dict):
        for k, v in node.items():
            if k in _REACH_KEYS and isinstance(v, (int, float)) and not isinstance(v, bool):
                best = max(best, float(v))
            elif k in _REACH_VECTORS and isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(c, (int, float)) for c in v):
                best = max(best, math.hypot(v[0], v[1]))
            elif isinstance(v, (dict, list)):
                best = max(best, _walk_reach(v))
    elif isinstance(node, list):
        for v in node:
            if isinstance(v, (dict, list)):
                best = max(best, _walk_reach(v))
    return best


def entity_reach(name: str) -> float:
    """How far (tiles from its centre) the prototype ``name`` connects, powers, picks up or drops beyond itself:
    the largest of the fields in ``_REACH_KEYS`` and the length of the hand-over vectors.  0 for a chest or a belt."""
    if name not in _reach_cache:
        raw = _raw_dump()
        best = None
        for kind, protos in raw.items():
            if isinstance(protos, dict) and isinstance(protos.get(name), dict) and "collision_box" in protos[name]:
                best = _walk_reach(protos[name])
                break
        del raw
        if best is None:
            raise KeyError(f"no prototype {name!r} in the data dump")
        _reach_cache[name] = best
    return _reach_cache[name]


@dataclass(frozen=True)
class EntityInfo:
    """What the arena needs to know about a placeable prototype, read from the data dump."""

    name: str
    kind: str
    w: int
    h: int
    dirs: int  # 1 or 4
    variants: tuple[str, ...]  # ("input", "output") for an underground belt
    drop: tuple | None  # north-orientation vector of a drill's / inserter's drop position
    pickup: tuple | None
    radius: float | None
    burner_w: float  # power of a burner energy source in W (0: none)
    fluid_volume: float | None
    supply: float | None  # supply area distance of a pole

    def footprint(self, direction: int = 0) -> tuple[int, int]:
        if self.dirs > 1 and direction % 2 == 1 and self.w != self.h:
            return self.h, self.w
        return self.w, self.h


def _fluid_dirs(p: dict) -> set[int]:
    """Directions (0, 4, 8, 12) of the pipe connections of every fluid box of a prototype."""
    out: set[int] = set()
    boxes = []
    for key in ("fluid_box", "input_fluid_box", "output_fluid_box"):
        if isinstance(p.get(key), dict):
            boxes.append(p[key])
    for key in ("fluid_boxes", "fluid_boxes_off_when_no_fluid_recipe"):
        if isinstance(p.get(key), list):
            boxes.extend(b for b in p[key] if isinstance(b, dict))
    for b in boxes:
        for c in b.get("pipe_connections") or []:
            if isinstance(c, dict) and "direction" in c:
                out.add(int(c["direction"]))
    return out


def entity_info(names) -> dict[str, EntityInfo]:
    """Registry of placeable entities from the installed game's data dump: footprint, number of
    directions, variants, hand-over vectors, burner power, pipe volume, pole supply distance."""
    missing = [n for n in names if n not in _info_cache]
    if missing:
        raw = _raw_dump()
        for name in missing:
            for kind in _INFO_KINDS:
                p = raw.get(kind, {}).get(name)
                if p is not None:
                    break
            else:
                raise KeyError(f"no placeable prototype {name!r} among {_INFO_KINDS}")
            (x0, y0), (x1, y1) = p["collision_box"]
            w, h = max(1, math.ceil(x1 - x0 - 1e-6)), max(1, math.ceil(y1 - y0 - 1e-6))
            if p.get("tile_width") and p.get("tile_height"):  # the prototype's own tile size (offshore pump: 1 x 1 though its box is larger)
                w, h = int(p["tile_width"]), int(p["tile_height"])
            drop = p.get("vector_to_place_result") if kind == "mining-drill" else p.get("insert_position") if kind == "inserter" else None
            fluid = _fluid_dirs(p)
            directional = (drop is not None or kind in _BELT_KINDS or w != h or (bool(fluid) and len(fluid) < 4))
            es = p.get("energy_source") or {}
            usage = p.get("energy_usage") or p.get("energy_consumption")
            burner = parse_energy(usage) if (es.get("type") == "burner" and usage) else 0.0
            if kind == "inserter" and es.get("type") == "burner":
                burner = 0.0  # a burner inserter lives on a few coal for hours; the fuel count is sized by the machines
            volume = (p.get("fluid_box") or {}).get("volume") if isinstance(p.get("fluid_box"), dict) else None
            _info_cache[name] = EntityInfo(
                name=name, kind=kind, w=w, h=h, dirs=4 if directional else 1,
                variants=("input", "output") if kind == "underground-belt" else (),
                drop=tuple(drop) if drop is not None else None,
                pickup=tuple(p["pickup_position"]) if kind == "inserter" else None,
                radius=float(p["resource_searching_radius"]) if kind == "mining-drill" else None,
                burner_w=float(burner), fluid_volume=float(volume) if volume else None,
                supply=float(p["supply_area_distance"]) if kind == "electric-pole" else None)
        del raw
    return {n: _info_cache[n] for n in names}


class Channel(NamedTuple):
    entity: int  # index into the vocabulary
    direction: int
    variant: str | None


@dataclass(frozen=True)
class Placement:
    """One entity of an episode's starting layout (docs/MICRO.md 12.1)."""

    entity: str
    x: int
    y: int
    direction: int = 0
    variant: str | None = None
    items: tuple[tuple[str, int], ...] = ()
    role: str | None = None  # "sink" | "feeder" | "drain" | "source"
    agent: bool = False
    params: tuple[tuple[str, float], ...] = ()
    recipe: str | None = None  # a crafting machine starts with this recipe (docs/MICRO.md 12.11); an agent-placed one gets TaskSpec.recipes'


@dataclass(frozen=True)
class RewardSpec:
    source: str = "stored"  # "stored" | "smelted" | "produced" | "flow" | "share" | "flow_min" (docs/MICRO.md 12.11)
    item: str | None = None
    scale: float = 0.1
    cost: tuple[tuple[str, float], ...] = ()
    cost_weight: float = 0.0
    share: tuple[tuple[str, str], ...] = ()  # source "share": (entity name, condition), condition "working" | "fuelled"


@dataclass(frozen=True)
class TaskSpec:
    name: str
    size: int = 24
    inventory: tuple[tuple[str, int], ...] = ()
    vocabulary: tuple[str, ...] | None = None
    placement_steps: int = 8
    runs: tuple[tuple[int, int], ...] = ()
    final_ticks: int = 3600
    reward: RewardSpec = RewardSpec()
    resource: str = "iron-ore"
    ore_unit: int = 40
    items: tuple[str, ...] = ()
    fluids: tuple[str, ...] = ()
    goal_planes: int = 0
    free_fuel: bool = True
    remove: bool = True
    fuel_entities: tuple[str, ...] = ()  # burner entities outside the vocabulary (layout) that need fuel sized
    fuel_count: int = 0  # at least this much fuel in every burner entity (raise it for long windows with burner inserters)
    layout_entities: tuple[str, ...] = ()  # scenery and rig entities the layout places outside the vocabulary (they set the arena gap)
    build_check: str = "manual"  # "manual": the player's build rules; "ghost_revive": collisions only, the check of the old levels 1 to 3
    # opt-in engine features (docs/MICRO.md 12.11); the defaults reproduce the behaviour without them
    recipes: tuple[tuple[str, str], ...] = ()  # (entity, recipe): every agent-placed entity of that name starts with that recipe
    recipe_planes: tuple[str, ...] = ()  # recipes that get an observation plane ``recipe:<name>`` (at most 16)
    margin: int = 0  # the arena is larger than the window by this many tiles on every side (scenery ground the agent cannot build on)
    n_sinks: int = 0  # per-sink counters: the layout holds exactly this many ``role="sink"`` chests; episodes report ``sinks``
    share_every: int = 10  # reward source "share": sampling interval in ticks

    def __post_init__(self):
        if not 4 <= self.size <= 32:
            raise ValueError("size (arena = window) must be in 4..32")
        if self.placement_steps < 1 or self.final_ticks < 1:
            raise ValueError("placement_steps and final_ticks must be positive")
        if self.build_check not in ("manual", "ghost_revive"):
            raise ValueError(f"build_check must be 'manual' or 'ghost_revive', not {self.build_check!r}")
        if self.build_check == "ghost_revive" and self.runs:
            raise ValueError("build_check='ghost_revive' cannot have scheduled runs: items that drills and inserters drop on the ground "
                             "block placement under that check and nothing re-asks the anchors, so the mask would go stale; "
                             "use build_check='manual' (only the old level 3 needs ghost_revive and it has no mid-runs)")
        if self.reward.source not in ("stored", "smelted", "produced", "flow", "share", "flow_min"):
            raise ValueError(f"unknown reward source {self.reward.source!r}")
        if (self.reward.source == "share") != bool(self.reward.share):
            raise ValueError("RewardSpec.share is given exactly when the source is 'share'")
        for _, cond in self.reward.share:
            if cond not in ("working", "fuelled"):
                raise ValueError(f"unknown share condition {cond!r}")
        if self.share_every < 1:
            raise ValueError("share_every must be positive")
        if not 0 <= self.margin <= 32:
            raise ValueError("margin must be in 0..32")
        if not 0 <= self.n_sinks <= 64 or (self.reward.source == "flow_min" and self.n_sinks < 1):
            raise ValueError("n_sinks must be in 0..64 and positive for the source 'flow_min'")
        if len(self.recipe_planes) > 16:
            raise ValueError("at most 16 recipe planes")
        if self.recipes or self.recipe_planes:
            known = _raw_dump()["recipe"]
            for r in tuple(r for _, r in self.recipes) + tuple(self.recipe_planes):
                if r not in known:
                    raise ValueError(f"unknown recipe {r!r}")
        for ent, rcp in self.recipes:
            if ent not in self.vocab:
                raise ValueError(f"recipe entity {ent!r} is not in the vocabulary")
            # what the data dump can tell before the game does: the machine must be able to craft the category, and the recipe must be
            # enabled at the start (the game refuses the first silently, and leaves the second unresearched)
            raw = _raw_dump()
            machine = raw.get("assembling-machine", {}).get(ent)
            if machine is None:
                raise ValueError(f"recipe entity {ent!r} is not an assembling machine in the data dump")
            r = raw["recipe"][rcp]
            cats = r.get("categories") or [r.get("category", "crafting")]
            if not set(cats) & set(machine.get("crafting_categories", ())):
                raise ValueError(f"{ent} cannot craft {rcp!r} (category {cats}, the machine makes {machine.get('crafting_categories')})")
            if r.get("enabled", True) is False:
                raise ValueError(f"recipe {rcp!r} is not enabled at the start of the game (it needs research)")
        vocab = self.vocab
        if len(set(vocab)) != len(vocab) or not vocab:
            raise ValueError("the vocabulary must be non-empty and without repeats")
        for n, c in self.inventory:
            if n not in vocab:
                raise ValueError(f"inventory entity {n!r} is not in the vocabulary")
            if c < 0:
                raise ValueError("negative inventory count")
        for s, t in self.runs:
            if not 1 <= s <= self.placement_steps or t < 1:
                raise ValueError(f"bad scheduled run {(s, t)}")

    @property
    def vocab(self) -> tuple[str, ...]:
        return tuple(self.vocabulary) if self.vocabulary is not None else tuple(n for n, _ in self.inventory)

    def counts(self) -> np.ndarray:
        d = dict(self.inventory)
        return np.array([d.get(n, 0) for n in self.vocab], np.int64)


@dataclass
class EpisodeBatch:
    """What a level's generator returns for ``n`` arenas."""

    ore: np.ndarray  # [n, H, W] uint8, 0..15
    layout: list  # one list of Placement per arena
    blocked: np.ndarray | None = None  # [n, H, W] bool
    goal: np.ndarray | None = None  # [n, G, H, W] float32
    ideal: np.ndarray | None = None  # [n]
    inventory: np.ndarray | None = None  # [n, n_types]


class Level(Protocol):
    task: TaskSpec

    def generate(self, rng: np.random.Generator, n: int) -> EpisodeBatch: ...


_LEVELS: dict[str, Callable[..., "Level"]] = {}


def register_level(name: str, factory: Callable[..., "Level"]) -> None:
    """Register a level factory under ``name`` (slice B registers the ladder this way)."""
    _LEVELS[name] = factory


def make_level(name: str, **kw) -> "Level":
    if name not in _LEVELS:
        raise KeyError(f"unknown level {name!r}; registered: {sorted(_LEVELS)}")
    return _LEVELS[name](**kw)


class ArenaSpec:
    """Action, channel and plane layout of a task (docs/MICRO.md 12.3, 12.4).  Needs no running game."""

    def __init__(self, task: TaskSpec):
        self.task = task
        self.W = self.H = task.size
        self.cells = self.W * self.H
        self.types = list(task.vocab)
        self.n_types = len(self.types)
        self.info = entity_info(self.types)
        self.channels: list[Channel] = []
        for k, name in enumerate(self.types):
            inf = self.info[name]
            for v in inf.variants or (None,):
                for d in range(inf.dirs):
                    self.channels.append(Channel(k, d, v))
        self.n_place_channels = len(self.channels)
        self.n_channels = self.n_place_channels + (1 if task.remove else 0)
        self.remove_channel = self.n_place_channels if task.remove else None
        self.n_actions = self.n_channels * self.cells + 1
        if self.n_actions > 0xFFFF:
            raise ValueError(f"{self.n_actions} actions: more than the 4 hex digits of the wire format allow")
        self.A_DONE = self.n_actions - 1
        self.chan_type = np.array([c.entity for c in self.channels], np.int64)
        self.chan_dir = np.array([c.direction for c in self.channels], np.int64)
        self.counts = task.counts()
        self.reach = {n: entity_reach(n) for n in dict.fromkeys(self.types + list(task.fuel_entities) + list(task.layout_entities))}
        # arenas must not reach into each other: the gap exceeds the longest reach (underground distance, wire distance, supply
        # area, inserter and drill reach, ...) of every entity that can stand in an arena, plus one tile
        self.min_gap = 1 + math.ceil(max(self.reach.values(), default=0.0))
        self.placement_steps = task.placement_steps
        self.runs = tuple(sorted(task.runs))
        # ---- planes
        names = ["ore"] + [f"occ:{n}" for n in self.types] + [f"dir:{d}" for d in range(4)]
        names += ["drop", "pick", "fixed", "blocked", "open_belt", "open_pipe", "powered", "st:working", "st:no_power",
                  "st:waiting", "st:blocked", "fill"]
        names += [f"item:{n}" for n in task.items] + [f"fluid:{n}" for n in task.fluids]
        names += [f"recipe:{n}" for n in task.recipe_planes]
        names += [f"goal:{i}" for i in range(task.goal_planes)] + [f"inv:{n}" for n in self.types] + ["time", "run"]
        if len(task.items) > 16 or len(task.fluids) > 8 or self.n_types > 64:
            raise ValueError("at most 64 entities, 16 items and 8 fluids per task")
        self.plane_names = names
        self._plane = {n: i for i, n in enumerate(names)}
        self.n_planes = len(names)
        self.obs_shape = (self.n_planes, self.H, self.W)
        self.obs_dim = self.n_planes * self.cells
        # wire code -> plane index (-1: no plane)
        c2p = np.full(256, -1, np.int64)
        for k in range(self.n_types):
            c2p[PLANE_CODE["OCC"] + k] = self._plane[f"occ:{self.types[k]}"]
        for d in range(4):
            c2p[PLANE_CODE["DIR"] + d] = self._plane[f"dir:{d}"]
        for code, nm in (("DROP", "drop"), ("PICK", "pick"), ("FIXED", "fixed"), ("BLOCKED", "blocked"), ("OPEN_BELT", "open_belt"),
                         ("OPEN_PIPE", "open_pipe"), ("POWERED", "powered"), ("FILL", "fill")):
            c2p[PLANE_CODE[code]] = self._plane[nm]
        for i, nm in enumerate(("working", "no_power", "waiting", "blocked")):
            c2p[PLANE_CODE["ST"] + i] = self._plane[f"st:{nm}"]
        for i, n in enumerate(task.items):
            c2p[PLANE_CODE["ITEM"] + i] = self._plane[f"item:{n}"]
        for i, n in enumerate(task.fluids):
            c2p[PLANE_CODE["FLUID"] + i] = self._plane[f"fluid:{n}"]
        for i, n in enumerate(task.recipe_planes):
            c2p[PLANE_CODE["RECIPE"] + i] = self._plane[f"recipe:{n}"]
        self.code_to_plane = c2p
        self.C_ORE = 0
        self.C_OCC = self._plane[f"occ:{self.types[0]}"]
        self.C_GOAL = self._plane["goal:0"] if task.goal_planes else -1
        self.C_INV = self._plane[f"inv:{self.types[0]}"]
        self.C_TIME, self.C_RUN = self._plane["time"], self._plane["run"]
        # entity-derived planes cleared when an entity is removed
        self.entity_planes = np.array([self._plane[n] for n in names if n.split(":")[0] in
                                       ("occ", "dir", "open_belt", "open_pipe", "st", "fill", "item", "fluid", "recipe")], np.int64)
        self.dynamic_codes = ([PLANE_CODE["ST"] + i for i in range(4)] + [PLANE_CODE["FILL"], PLANE_CODE["OPEN_BELT"],
                              PLANE_CODE["OPEN_PIPE"], PLANE_CODE["POWERED"]] + [PLANE_CODE["ITEM"] + i for i in range(len(task.items))]
                              + [PLANE_CODE["FLUID"] + i for i in range(len(task.fluids))])
        # mask classes: channels with the same entity and rotated footprint share their rows
        self.class_of: list[int] = []
        keys: dict = {}
        for ch in self.channels:
            inf = self.info[self.types[ch.entity]]
            w, h = inf.footprint(ch.direction)
            key = (ch.entity, w, h, ch.direction if inf.kind == "offshore-pump" else None)
            self.class_of.append(keys.setdefault(key, len(keys)))
        self.n_classes = len(keys)
        self.chan_class = np.array(self.class_of, np.int64)

    def check_layout(self, placements, gap: int) -> None:
        """Raise if a layout entity reaches as far as the gap between arenas (it would connect to the neighbour)."""
        for name in {p.entity for p in placements}:
            r = self.reach.get(name)
            if r is None:
                r = self.reach[name] = entity_reach(name)
            if math.ceil(r) >= gap:
                raise ValueError(f"layout entity {name!r} reaches {r} tiles, not below the arena gap of {gap}; "
                                 f"list it in TaskSpec.layout_entities so that the gap is sized for it")

    # ---------------------------------------------------------------- planes
    def plane(self, name: str) -> int:
        return self._plane[name]

    # ---------------------------------------------------------------- actions
    def type_index(self, t) -> int:
        return self.types.index(t) if isinstance(t, str) else int(t)

    def channel_index(self, entity, direction: int = 0, variant: str | None = None) -> int:
        k = self.type_index(entity)
        for i, ch in enumerate(self.channels):
            if ch.entity == k and ch.direction == direction and ch.variant == variant:
                return i
        raise ValueError(f"no channel for {self.types[k]} direction={direction} variant={variant}")

    def _entity_info(self, entity) -> EntityInfo:
        """Registry entry of a vocabulary index or of any placeable entity name (scenery, rigs)."""
        if isinstance(entity, str):
            if entity not in self.info:
                self.info[entity] = entity_info([entity])[entity]
            return self.info[entity]
        return self.info[self.types[int(entity)]]

    def footprint(self, entity, direction: int = 0) -> tuple[int, int]:
        return self._entity_info(entity).footprint(direction)

    def encode_action(self, entity, x: int, y: int, direction: int = 0, variant: str | None = None) -> int:
        c = self.channel_index(entity, direction, variant)
        w, h = self.footprint(entity, direction)
        if not (0 <= x <= self.W - w and 0 <= y <= self.H - h):
            raise ValueError(f"bad placement {entity} x={x} y={y} direction={direction}")
        return c * self.cells + y * self.W + x

    def encode_remove(self, x: int, y: int) -> int:
        if self.remove_channel is None:
            raise ValueError("this task has no remove channel")
        if not (0 <= x < self.W and 0 <= y < self.H):
            raise ValueError("bad tile")
        return self.remove_channel * self.cells + y * self.W + x

    def decode_action(self, a: int):
        """-> ``None`` (done), ``("remove", x, y)`` or ``(entity, x, y, direction, variant)``."""
        a = int(a)
        if a == self.A_DONE:
            return None
        if not 0 <= a < self.A_DONE:
            raise IndexError(a)
        c, cell = divmod(a, self.cells)
        x, y = cell % self.W, cell // self.W
        if c == self.remove_channel:
            return ("remove", x, y)
        ch = self.channels[c]
        return (self.types[ch.entity], x, y, ch.direction, ch.variant)

    def describe_action(self, a: int) -> str:
        d = self.decode_action(a)
        if d is None:
            return "done"
        if d[0] == "remove":
            return f"remove the entity on ({d[1]}, {d[2]})"
        name, x, y, direction, variant = d
        facing = f" facing {DIR_NAMES[direction]}" if self.info[name].dirs > 1 else ""
        return f"place {name}{' (' + variant + ')' if variant else ''} at ({x}, {y}){facing}"

    # ---------------------------------------------------------------- geometry
    def tiles(self, entity, x: int, y: int, direction: int = 0) -> list[tuple[int, int]]:
        w, h = self.footprint(entity, direction)
        return [(x + i, y + j) for j in range(h) for i in range(w)]

    def _vec_tile(self, entity, x, y, direction, key):
        inf = self._entity_info(entity)
        vec = getattr(inf, key)
        if vec is None:
            return None
        w, h = inf.footprint(direction)
        vx, vy = rotate(vec, direction)
        return math.floor(x + w / 2 + vx), math.floor(y + h / 2 + vy)

    def drop_tile(self, entity, x: int, y: int, direction: int = 0):
        return self._vec_tile(entity, x, y, direction, "drop")

    def pickup_tile(self, entity, x: int, y: int, direction: int = 0):
        return self._vec_tile(entity, x, y, direction, "pickup")

    def unflatten(self, obs: torch.Tensor) -> torch.Tensor:
        return obs.reshape(*obs.shape[:-1], *self.obs_shape)

    @property
    def fingerprint(self) -> str:
        d = {"task": self.task.name, "build_check": self.task.build_check, "types": self.types, "size": self.task.size, "steps": self.placement_steps,
             "channels": [list(c) for c in self.channels], "remove": self.remove_channel,
             "planes": self.plane_names, "geometry": {n: [i.w, i.h, i.dirs] for n, i in self.info.items()}}
        if self._extras():  # only a task that switches an opt-in feature on: every other task keeps its fingerprint
            d["extras"] = self._extras()
        blob = json.dumps(d, sort_keys=True)
        return "arena-" + hashlib.sha1(blob.encode()).hexdigest()[:12]

    def _extras(self) -> dict:
        """The opt-in engine features a task switches on (empty for every task that uses none)."""
        t, out = self.task, {}
        if t.recipes:
            out["recipes"] = [list(r) for r in t.recipes]
        if t.margin:
            out["margin"] = t.margin
        if t.n_sinks:
            out["n_sinks"] = t.n_sinks
        if t.reward.source in ("share", "flow_min"):
            out["reward"] = [t.reward.source, t.reward.item, [list(s) for s in t.reward.share], t.share_every]
        return out

    def summary(self) -> str:
        return (f"ArenaSpec[{self.task.name}] arena {self.W}x{self.H}, {self.n_actions} actions ({self.n_channels} channels, "
                f"{self.n_classes} mask classes), obs {self.obs_shape}, {self.placement_steps} steps, runs {self.runs}, "
                f"final window {self.task.final_ticks} ticks")


# ---------------------------------------------------------------------------------------- the environment
@dataclass
class ArenaConfig:
    instance_ids: tuple[int, ...] = (30, 31, 32, 33)
    arenas_per_instance: int = 256  # measured 25 to 45 % more episodes/s than 64 (docs/MICRO.md 13.2)
    arena_gap: int = 4  # at least this many out-of-map tiles between arenas; the real gap is max(this, ArenaSpec.min_gap)
    arena_gap_override: int | None = None  # test only: use exactly this gap and skip the reach checks
    final_obs: bool = True  # False: info has no final_obs and the end-of-episode sense is skipped
    rig_every: int = 1  # measurement rigs (feeder, drain) act every this many ticks
    fuse_calls: bool = True  # False: mark, collect and the end sense are separate calls (measurement of the saving only)
    seed: int = 0
    device: str = "cpu"
    game_speed: float = 100000.0
    idle_speed: float | None = 100.0
    single_thread_update: bool = True
    start_timeout: float = 120.0
    mask_deltas: bool = True  # False: every reply carries all mask rows (measurement only)
    lane_capacity: float | None = None  # items per belt lane and tile; None: the mod measures it on a fresh belt at setup
    reset_chunk_chars: int = 60000  # ore characters per arena_reset request


_DELTA = np.dtype([("a", ">u2"), ("c", "u1"), ("y", "u1"), ("r", ">u4")])
_SENSE = np.dtype([("a", ">u2"), ("k", "u1"), ("x", "u1"), ("y", "u1"), ("v", "u1")])
_ARECORD = np.dtype([("s", "u1"), ("t", "u1"), ("x", "u1"), ("y", "u1"), ("d", "u1"), ("o", "u1")])


class ArenaVecEnv:
    """Vectorised, level-agnostic placement environment on real Factorio servers (docs/MICRO.md Part II).

    ``ArenaVecEnv(level_or_name, ArenaConfig(...))``; use as a context manager or call :meth:`close`.
    """

    def __init__(self, level, cfg: ArenaConfig | None = None, **overrides):
        cfg = replace(cfg or ArenaConfig(), **overrides)
        cfg.instance_ids = tuple(int(i) for i in cfg.instance_ids)
        if not cfg.instance_ids or len(set(cfg.instance_ids)) != len(cfg.instance_ids):
            raise ValueError("instance_ids must be a non-empty tuple of distinct ids")
        if isinstance(level, str):
            level = make_level(level)
        self.level, self.cfg = level, cfg
        self.task: TaskSpec = level.task
        self.spec = spec = ArenaSpec(self.task)
        if not 1 <= cfg.arenas_per_instance <= 0xFFFF:
            raise ValueError("arenas_per_instance must be in 1..65535")
        task = self.task
        self.gap = int(cfg.arena_gap_override) if cfg.arena_gap_override is not None else max(int(cfg.arena_gap), spec.min_gap)
        nums = task_numbers()
        total_ticks = sum(t for _, t in task.runs) + task.final_ticks
        # burner machines outside the vocabulary are sized too, whether they are listed in ``fuel_entities`` or only in ``layout_entities``
        outside = [n for n in dict.fromkeys(task.fuel_entities + task.layout_entities) if n not in spec.types]
        burners = [spec.info[n].burner_w for n in spec.types] + [entity_info([n])[n].burner_w for n in outside]
        power = max(burners + [0.0])
        self.fuel_count = 0
        if task.free_fuel:
            self.fuel_count = max(5, task.fuel_count, math.ceil(total_ticks / 60.0 * power / nums["fuel_joules"]) + 1)
            if self.fuel_count > nums["fuel_stack"]:
                raise ValueError(f"{total_ticks} ticks need {self.fuel_count} fuel items, more than one stack")
        self.device = torch.device(cfg.device)
        self.n_instances = len(cfg.instance_ids)
        self.arenas_per_instance = n = int(cfg.arenas_per_instance)
        self.num_envs = self.n_instances * n
        self.obs_shape, self.obs_dim, self.n_actions = spec.obs_shape, spec.obs_dim, spec.n_actions
        self.placement_steps = spec.placement_steps
        self._rng = np.random.default_rng(cfg.seed)
        self._slices = [slice(k * n, (k + 1) * n) for k in range(self.n_instances)]
        self._started = False
        self.timing = {"step_rcon": 0.0, "run": 0.0, "collect": 0.0, "reset_rcon": 0.0, "wall": 0.0}
        self._timing = np.zeros((self.n_instances, 4))
        self.wire_bytes = {"mask": 0, "sense": 0, "records": 0, "request": 0}
        self.game_info: list[dict] = []
        self.episodes_done = 0
        self.steps_done = 0
        self._stats = np.zeros(8)
        N, H, W, nt = self.num_envs, spec.H, spec.W, spec.n_types
        self._planes = np.zeros((N, spec.n_planes, H, W), np.float32)
        self._counts = np.zeros((N, 2, H, W), np.int16)  # drop / pick tiles claimed by entities
        self._free = np.zeros((N, spec.n_classes, H, W), bool)
        self._base_free = np.zeros((spec.n_classes, H, W), bool)
        self._inv = np.zeros((N, nt), np.int64)
        self._inv0 = np.ones((N, nt), np.int64)
        self._own = np.zeros((N, H, W), bool)
        self._prefix_n = np.zeros(N, np.int64)  # per arena: entities of the layout placed as the agent's (the reverse-curriculum prefix)
        self._prefix = np.zeros((N, H, W), bool)  # tiles of pre-placed (reverse-curriculum) entities still standing: never charged
        self._locked = np.zeros(N, bool)
        self._mask_np = np.zeros((N, spec.n_actions), bool)
        self._ideal = np.ones(N)
        self._ones = torch.ones(spec.n_actions, dtype=torch.float32, device=self.device)
        self._t = 0
        self._arange_w = np.arange(W, dtype=np.uint32)
        z = lambda dt=np.float64: np.zeros(N, dt)  # noqa: E731
        self._ep_return, self._ep_spent = z(), z()
        self._ep_placed, self._ep_removed, self._ep_invalid, self._ep_steps = z(np.int64), z(np.int64), z(np.int64), z(np.int64)
        self._cost = np.array([dict(task.reward.cost).get(n, 0.0) for n in spec.types])
        self.last_records: np.ndarray | None = None
        self._instances: list[FactorioInstance] = []
        self.n_counters = 5 + task.n_sinks + (2 if task.reward.source == "share" else 0)
        self._pool = ThreadPoolExecutor(max_workers=self.n_instances, thread_name_prefix="arena") if self.n_instances > 1 else None
        self._finalizer = weakref.finalize(self, _close_instances, self._instances, self._pool)
        try:
            self._instances.extend(self._map(self._start_instance, list(cfg.instance_ids)))
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------ servers
    _map = MicroVecEnv._map

    def _types_request(self) -> list[dict]:
        spec = self.spec
        out = []
        for k, n in enumerate(spec.types):
            t = {"name": n, "dirs": spec.info[n].dirs, "count": int(spec.counts[k])}
            if spec.info[n].variants:
                t["variants"] = list(spec.info[n].variants)
            out.append(t)
        return out

    def _start_instance(self, iid: int) -> FactorioInstance:
        cfg, spec, task = self.cfg, self.spec, self.task
        inst = FactorioInstance(instance_id=iid, mods=(MOD_NAME,), game_speed=cfg.game_speed, idle_speed=cfg.idle_speed,
                                update_threads=1 if cfg.single_thread_update else None)
        try:
            save = inst.create_map("micro", seed=1, map_gen_settings=_tiny_map())
            inst.start(save, timeout=cfg.start_timeout)
            n = self.arenas_per_instance
            volumes = {nm: i.fluid_volume for nm, i in spec.info.items() if i.fluid_volume}
            req = {"n": n, "cols": math.ceil(math.sqrt(n)), "size": spec.W, "gap": self.gap, "ore": task.resource,
                   "ore_unit": task.ore_unit, "fuel_item": "coal", "fuel_count": self.fuel_count, "free_fuel": task.free_fuel,
                   "remove": task.remove, "build_check": task.build_check, "types": [], "items": list(task.items), "fluids": list(task.fluids),
                   "fluid_volume": volumes, "rig_every": cfg.rig_every}
            if task.margin:
                req["margin"] = task.margin
            if task.recipes:
                req["recipes"] = dict(task.recipes)
            if task.recipe_planes:
                req["recipe_names"] = list(task.recipe_planes)
            if task.n_sinks:
                req["n_sinks"] = task.n_sinks
            if task.reward.source == "share":
                req["share"] = [list(s) for s in task.reward.share]
                req["share_every"] = task.share_every
            if cfg.lane_capacity is not None:
                req["lane_capacity"] = cfg.lane_capacity
            req["types"] = self._types_request()
            info = inst.call("arena_setup", timeout=900.0, **req)
            if info["n_actions"] != spec.n_actions or info["n_classes"] != spec.n_classes:
                raise FactorioError(f"mod and ArenaSpec disagree: {info['n_actions']} actions / {info['n_classes']} classes "
                                    f"vs {spec.n_actions} / {spec.n_classes}")
            if info["code"] != PLANE_CODE:
                raise FactorioError(f"plane codes differ between planes.lua and micro_env.py: {info['code']}")
            if list(info["chan_cls"]) != [c + 1 for c in spec.class_of]:
                raise FactorioError("mask classes differ between the mod and ArenaSpec")
            for k, t in enumerate(info["types"]):
                inf = spec.info[spec.types[k]]
                if (t["w"], t["h"]) != (inf.w, inf.h) or t["kind"] != inf.kind:
                    raise FactorioError(f"prototype geometry of {t['name']} differs between the data dump and the game: {t}")
                if inf.dirs > 1 and not t["supports"]:
                    raise FactorioError(f"{t['name']}: the data dump gives {inf.dirs} directions but the game says supports_direction=false")
            if info["build_check"] != task.build_check:
                raise FactorioError(f"the mod uses build check {info['build_check']!r}, the task asks for {task.build_check!r}")
            if info.get("margin", 0) != task.margin:
                raise FactorioError(f"the mod built a margin of {info.get('margin', 0)}, expected {task.margin}")
            if info["gap"] != self.gap:
                raise FactorioError(f"the mod built a gap of {info['gap']}, expected {self.gap}")
            self.game_info.append(info)
            return inst
        except BaseException:
            inst.close()
            raise

    def close(self) -> None:
        self._finalizer()

    def __enter__(self) -> "ArenaVecEnv":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------ wire decoding
    def _decode_rows(self, hexs: str) -> np.ndarray:
        self.wire_bytes["mask"] += len(hexs)
        return np.frombuffer(bytes.fromhex(hexs), _DELTA) if hexs else np.zeros(0, _DELTA)

    def _decode_sense(self, hexs: str) -> np.ndarray:
        self.wire_bytes["sense"] += len(hexs)
        return np.frombuffer(bytes.fromhex(hexs), _SENSE) if hexs else np.zeros(0, _SENSE)

    def _apply_rows(self, rows: np.ndarray, offset: int) -> None:
        if rows.size:
            bits = ((rows["r"][:, None] >> self._arange_w) & 1).astype(bool)
            self._free[rows["a"].astype(np.int64) + offset, rows["c"].astype(np.int64), rows["y"].astype(np.int64)] = bits

    def _apply_sense(self, rec: np.ndarray, offset: int) -> None:
        if not rec.size:
            return
        spec, planes = self.spec, self._planes
        a = rec["a"].astype(np.int64) + offset
        k, x, y, v = rec["k"].astype(np.int64), rec["x"].astype(np.int64), rec["y"].astype(np.int64), rec["v"]
        clear = k == PLANE_CODE["CLEAR"]
        if clear.any():
            for ai, code in zip(a[clear], v[clear]):
                p = spec.code_to_plane[int(code)]
                if p >= 0:
                    planes[ai, p] = 0.0
        keep = ~clear
        a, k, x, y, v = a[keep], k[keep], x[keep], y[keep], v[keep]
        pl = spec.code_to_plane[k]
        for code, slot, name in ((PLANE_CODE["DROP"], 0, "drop"), (PLANE_CODE["PICK"], 1, "pick")):
            m = k == code
            if m.any():
                np.add.at(self._counts, (a[m], slot, y[m], x[m]), np.where(v[m] > 0, 1, -1).astype(np.int16))
                touched = np.unique(np.stack([a[m], y[m], x[m]], 1), axis=0)
                planes[touched[:, 0], spec.plane(name), touched[:, 1], touched[:, 2]] = (
                    self._counts[touched[:, 0], slot, touched[:, 1], touched[:, 2]] > 0)
        m = (pl >= 0) & (k != PLANE_CODE["DROP"]) & (k != PLANE_CODE["PICK"])
        planes[a[m], pl[m], y[m], x[m]] = v[m].astype(np.float32) / 255.0

    # ------------------------------------------------------------------ one instance
    def _layout_request(self, placements: list) -> list:
        out = []
        for p in placements:
            prm = dict(p.params)
            out.append([p.entity, int(p.x), int(p.y), int(p.direction), p.variant or "", p.role or "", 1 if p.agent else 0,
                        [[n, int(c)] for n, c in p.items], float(prm.get("watts", 1e8)), int(prm.get("lanes", 2)), p.recipe or ""])
        return out

    def _inst_reset(self, k: int, batch: EpisodeBatch, sl: slice) -> tuple[np.ndarray, np.ndarray]:
        """Reset the arenas ``sl`` of the batch (global indices) on server ``k``; -> mask rows, plane writes."""
        t0 = time.perf_counter()
        spec, cfg = self.spec, self.cfg
        lo, hi = sl.start, sl.stop
        chunk = max(1, cfg.reset_chunk_chars // spec.cells)
        rows, sense = [], []
        for a0 in range(lo, hi, chunk):
            a1 = min(hi, a0 + chunk)
            req = {"ore": _LEVEL_CHARS[batch.ore[a0:a1]].tobytes().decode("ascii"),
                   "lay": [self._layout_request(batch.layout[i]) for i in range(a0, a1)],
                   "ids": list(range(a0 - lo, a1 - lo)), "full": not cfg.mask_deltas}
            if batch.blocked is not None and batch.blocked[a0:a1].any():
                req["blocked"] = "".join("1" if b else "0" for b in batch.blocked[a0:a1].reshape(-1))
            if batch.inventory is not None:
                req["inv"] = [[int(c) for c in row] for row in batch.inventory[a0:a1]]
            res = self._instances[k].call("arena_reset", timeout=600.0, **req)
            r, s = self._decode_rows(res["m"]), self._decode_sense(res["s"])
            self.wire_bytes["request"] += len(json.dumps(req))
            rows.append(r)
            sense.append(s)
        self._timing[k, 3] += time.perf_counter() - t0
        return np.concatenate(rows), np.concatenate(sense)

    def _mark_args(self) -> dict:
        item = self.task.reward.item
        return {"mark": True, **({"item": item} if item else {})}

    def _inst_step(self, k: int, actions: np.ndarray, mark: bool = False):
        t0 = time.perf_counter()
        spec = self.spec
        extra = self._mark_args() if mark else {}
        res = self._instances[k].call("arena_step", a="".join(f"{int(a):04x}" for a in actions), full=not self.cfg.mask_deltas, **extra)
        n = actions.shape[0]
        self.wire_bytes["records"] += len(res["r"])
        rec = np.frombuffer(bytes.fromhex(res["r"]), _ARECORD).reshape(n)
        out = (rec, self._decode_rows(res["m"]), self._decode_sense(res["s"]))
        self._timing[k, 0] += time.perf_counter() - t0
        return out

    def _inst_runs(self, k: int, ticks: list[int], final: bool, marked: bool = False):
        """Scheduled runs for server ``k``, then (``final``) the reward window.  -> counters or None.
        ``marked``: the counters were snapshotted by the last ``arena_step`` already (no run came between)."""
        inst, cfg = self._instances[k], self.cfg
        t0 = time.perf_counter()
        for t in ticks:
            inst.run_ticks(t)
        need_mark = final and not marked
        if ticks:
            res = inst.call("arena_sense", timeout=300.0, full=not cfg.mask_deltas, **(self._mark_args() if need_mark else {}))
            need_mark = False
            self.wire_bytes["sense"] += len(res["s"])
            mid = self._decode_sense(res["s"])
            mid_rows = self._decode_rows(res.get("m", ""))
        else:
            mid = np.zeros(0, _SENSE)
            mid_rows = np.zeros(0, _DELTA)
        t1 = time.perf_counter()
        self._timing[k, 1] += t1 - t0
        if not final:
            return mid, None, np.zeros(0, _SENSE), mid_rows
        if need_mark:
            inst.call("arena_mark", item=self.task.reward.item)
        t2 = time.perf_counter()
        inst.run_ticks(self.task.final_ticks)
        t3 = time.perf_counter()
        col = inst.call("arena_collect", timeout=300.0, sense=bool(cfg.final_obs and cfg.fuse_calls))
        if cfg.final_obs and not cfg.fuse_calls:
            col["s"] = inst.call("arena_sense", timeout=300.0)["s"]
        w = 6 * self.n_counters  # smelted, produced, stored, sink, drained, then one per sink chest, then share hits and samples
        counters = np.array([[int(col["p"][i:i + 6], 16) for i in range(j, j + w, 6)] for j in range(0, len(col["p"]), w)], np.int64)
        if cfg.final_obs:
            self.wire_bytes["sense"] += len(col["s"])
            end = self._decode_sense(col["s"])
        else:
            end = np.zeros(0, _SENSE)
        self._timing[k, 1] += t3 - t2 + t2 - t1
        self._timing[k, 2] += time.perf_counter() - t3
        return mid, counters, end, mid_rows

    # ------------------------------------------------------------------ episode state
    def _generate(self) -> EpisodeBatch:
        return self._validate(self.level.generate(self._rng, self.num_envs))

    def _validate(self, b: EpisodeBatch) -> EpisodeBatch:
        """Checks every batch, generated by the level or passed to ``reset(batch=...)``."""
        spec = self.spec
        N, H, W = self.num_envs, spec.H, spec.W
        if b.ore.shape != (N, H, W) or int(np.max(b.ore, initial=0)) > ORE_LEVELS:
            raise ValueError("EpisodeBatch.ore must be [N, H, W] with levels 0..15")
        if len(b.layout) != N:
            raise ValueError("EpisodeBatch.layout needs one list per arena")
        for lay in b.layout:  # the game records every agent entity as the agent's, so Python must be able to name each one
            for p in lay:
                if p.agent and p.entity not in spec.types:
                    raise ValueError(f"a layout entity placed as the agent's ({p.entity!r}) is not in the vocabulary of {self.task.name!r}")
        task = self.task
        for lay in b.layout:
            for p in lay:
                m = 0 if p.agent else task.margin  # an agent-placed entity must stand in the window; scenery anywhere in the arena
                if p.agent or task.margin:
                    if any(not (-m <= tx < spec.W + m and -m <= ty < spec.H + m) for tx, ty in spec.tiles(p.entity, p.x, p.y, p.direction)):
                        raise ValueError(f"layout entity {p.entity!r} at ({p.x}, {p.y}) lies outside "
                                         f"{'the window' if p.agent else 'the arena (window plus margin)'} of {task.name!r}")
            if task.n_sinks and sum(p.role == "sink" for p in lay) != task.n_sinks:
                raise ValueError(f"{task.name!r} counts {task.n_sinks} sinks per arena, the layout has {sum(p.role == 'sink' for p in lay)}")
        if self.cfg.arena_gap_override is None:
            spec.check_layout([p for lay in b.layout for p in lay], self.gap)
        if b.blocked is not None and np.shape(b.blocked) != (N, H, W):
            raise ValueError("EpisodeBatch.blocked must be [N, H, W]")
        if b.inventory is not None and np.shape(b.inventory) != (N, spec.n_types):
            raise ValueError("EpisodeBatch.inventory must be [N, n_types]")
        if b.ideal is not None and np.shape(b.ideal) != (N,):
            raise ValueError("EpisodeBatch.ideal must be [N]")
        if self.task.goal_planes and (b.goal is None or b.goal.shape != (N, self.task.goal_planes, H, W)):
            raise ValueError("EpisodeBatch.goal must be [N, goal_planes, H, W]")
        return b

    def _begin_episode(self, batch: EpisodeBatch, rows: list, sense: list) -> None:
        spec, task = self.spec, self.task
        self._planes[:] = 0.0
        self._counts[:] = 0
        self._free[:] = self._base_free
        self._planes[:, 0] = batch.ore.astype(np.float32) / ORE_LEVELS
        if batch.blocked is not None:
            self._planes[:, spec.plane("blocked")] = batch.blocked
        if task.goal_planes:
            self._planes[:, spec.C_GOAL:spec.C_GOAL + task.goal_planes] = batch.goal
        for k, (r, s) in enumerate(zip(rows, sense)):
            off = k * self.arenas_per_instance
            self._apply_rows(r, off)
            self._apply_sense(s, off)
        inv = (batch.inventory if batch.inventory is not None else np.broadcast_to(spec.counts, (self.num_envs, spec.n_types))).copy()
        own = np.zeros_like(self._own)
        prefix = np.zeros_like(self._prefix)  # per tile: a policy entity of the same type elsewhere is still charged and refunded
        for i, lay in enumerate(batch.layout):
            for p in lay:
                if p.agent and p.entity in spec.types:  # (_validate refuses agent entities outside the vocabulary)
                    for (x, y) in spec.tiles(p.entity, p.x, p.y, p.direction):
                        own[i, y, x] = True
                        prefix[i, y, x] = True
        self._own[:] = own
        self._prefix[:] = prefix
        self._prefix_n[:] = [sum(1 for p in lay if p.agent) for lay in batch.layout]
        # layout entities "placed by the agent" already left the inventory in the mod; mirror it here
        for i, lay in enumerate(batch.layout):
            for p in lay:
                if p.agent and p.entity in spec.types:
                    inv[i, spec.type_index(p.entity)] -= 1
        self._inv0[:] = np.maximum(np.broadcast_to(batch.inventory if batch.inventory is not None else spec.counts,
                                                  (self.num_envs, spec.n_types)), 1)
        self._inv[:] = inv
        self._locked[:] = False
        self._ideal[:] = batch.ideal if batch.ideal is not None else 1.0
        self._t = 0
        for a in (self._ep_return, self._ep_placed, self._ep_removed, self._ep_invalid, self._ep_steps):
            a[:] = 0
        self._ep_spent[:] = 0.0  # only what the policy places is charged; the pre-placed prefix is free (no effect at cost_weight 0)

    def _build_mask(self) -> None:
        spec, N = self.spec, self.num_envs
        m = self._mask_np
        npc, cells = spec.n_place_channels, spec.cells
        live = ~self._locked
        ok = (self._inv > 0)[:, spec.chan_type] & live[:, None]  # [N, channels]
        m[:, :npc * cells] = (self._free[:, spec.chan_class].reshape(N, npc, cells) & ok[:, :, None]).reshape(N, -1)
        if spec.remove_channel is not None:
            m[:, npc * cells:-1] = (self._own & live[:, None, None]).reshape(N, -1)
        m[:, -1] = True

    def _observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        spec, planes, N = self.spec, self._planes, self.num_envs
        planes[:, spec.C_INV:spec.C_INV + spec.n_types] = (self._inv / self._inv0).astype(np.float32)[:, :, None, None]
        planes[:, spec.C_TIME] = (self.placement_steps - self._t) / self.placement_steps
        runs = spec.runs
        planes[:, spec.C_RUN] = (sum(1 for s, _ in runs if s > self._t) / len(runs)) if runs else 0.0
        self._build_mask()
        return torch.from_numpy(planes.reshape(N, -1).copy()).to(self.device), torch.from_numpy(self._mask_np.copy()).to(self.device)

    # ------------------------------------------------------------------ API
    def reset(self, seed: int | None = None, batch: EpisodeBatch | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Start a new episode in every arena (a fresh batch from the level, or ``batch``)."""
        t0 = time.perf_counter()
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if not self._started:
            self._base_free[:] = self._read_base()
        batch = self._generate() if batch is None else self._validate(batch)
        out = self._map(lambda k: self._inst_reset(k, batch, self._slices[k]), range(self.n_instances))
        self._begin_episode(batch, [o[0] for o in out], [o[1] for o in out])
        self._started = True
        self._collect_timing(time.perf_counter() - t0)
        return self._observe()

    def _read_base(self) -> np.ndarray:
        spec = self.spec
        hexs = self.game_info[0]["base"]
        rows = np.frombuffer(bytes.fromhex(hexs), ">u4").reshape(spec.n_classes, spec.H)
        return ((rows[..., None] >> self._arange_w) & 1).astype(bool)

    def step(self, actions: torch.Tensor):
        """-> ``obs, mask, reward, done, info`` (docs/MICRO.md 12.5)."""
        if not self._started:
            raise RuntimeError("call reset() first")
        spec, task, N = self.spec, self.task, self.num_envs
        t0 = time.perf_counter()
        act = actions.detach().to("cpu").long().numpy().reshape(N).copy()
        out_of_range = (act < 0) | (act >= spec.n_actions)
        act[out_of_range] = spec.A_DONE
        invalid = out_of_range | ~self._mask_np[np.arange(N), act]
        act[invalid] = spec.A_DONE
        self._ep_invalid += invalid
        s_idx = self._t + 1
        # the last placement step also snapshots the reward counters, when no scheduled run comes between it and the window
        fuse = self.cfg.fuse_calls and s_idx >= self.placement_steps and not any(s == s_idx for s, _ in spec.runs)
        results = self._map(lambda k: self._inst_step(k, act[self._slices[k]], fuse), range(self.n_instances))
        rec = np.concatenate([r[0] for r in results])
        self.last_records = rec
        if np.any((rec["s"] == 2) & ~invalid):
            bad = int(np.nonzero((rec["s"] == 2) & ~invalid)[0][0])
            raise FactorioError(f"the game rejected a masked-valid action in env {bad}: {spec.describe_action(act[bad])}")
        for k, r in enumerate(results):
            off = k * self.arenas_per_instance
            self._apply_rows(r[1], off)
        self._apply_records(rec)
        for k, r in enumerate(results):
            self._apply_sense(r[2], k * self.arenas_per_instance)
        was_locked = self._locked.copy()
        self._locked |= (rec["s"] == 1) | (rec["s"] == 2)
        self._ep_steps += (rec["s"] == 0) | (rec["s"] == 3) | ((rec["s"] == 1) & ~was_locked)
        self._t = s_idx
        self.steps_done += N
        finish = s_idx >= self.placement_steps or bool(self._locked.all())
        due: list[int] = []
        for s, ticks in spec.runs:
            if (s == s_idx) or (finish and s_idx <= s <= self.placement_steps):
                due.append(ticks)
        zeros = torch.zeros(N, dtype=torch.bool, device=self.device)
        info: dict = {"terminated": zeros, "truncated": zeros, "episodes": []}
        as_t = lambda a: torch.from_numpy(np.asarray(a, np.float32)).to(self.device)  # noqa: E731
        reward = np.zeros(N)
        if due or finish:
            res = self._map(lambda k: self._inst_runs(k, due, finish, fuse and finish), range(self.n_instances))
            for k, r in enumerate(res):
                self._apply_rows(r[3], k * self.arenas_per_instance)  # drill anchors whose ore ran out during the run
                self._apply_sense(r[0], k * self.arenas_per_instance)
        if not finish:
            obs, mask = self._observe()
            self._collect_timing(time.perf_counter() - t0)
            info["terms"] = {"value": as_t(np.zeros(N)), "cost": as_t(np.zeros(N))}
            return obs, mask, as_t(reward), zeros.clone(), info
        # ---- the end of the episode: reward window measured, summaries, next episode
        for k, r in enumerate(res):
            self._apply_sense(r[2], k * self.arenas_per_instance)
        counters = np.concatenate([r[1] for r in res])  # [N, 5]: smelted, produced, stored, sink, drained
        rw = task.reward
        ns = task.n_sinks
        if rw.source == "share":  # the share of the sampled window in which every tracked entity met its condition
            value = counters[:, 5 + ns] / np.maximum(counters[:, 6 + ns], 1)
        elif rw.source == "flow_min":  # the lowest per-sink flow, items per minute
            value = counters[:, 5:5 + ns].min(axis=1) * (TICKS_PER_MINUTE / task.final_ticks)
        else:
            value = {"stored": counters[:, 2], "smelted": counters[:, 0], "produced": counters[:, 1],
                     "flow": counters[:, 3] * (TICKS_PER_MINUTE / task.final_ticks)}[rw.source].astype(np.float64)
        cost = rw.cost_weight * self._ep_spent
        reward = rw.scale * value / self._ideal - cost
        self._ep_return += reward
        self._t = self.placement_steps
        if self.cfg.final_obs:
            final_obs, _ = self._observe()
            info["final_obs"] = final_obs
        info["terminated"] = torch.ones(N, dtype=torch.bool, device=self.device)
        ret, placed, removed, inv_n, steps, spent = (self._ep_return.tolist(), self._ep_placed.tolist(), self._ep_removed.tolist(),
                                                     self._ep_invalid.tolist(), self._ep_steps.tolist(), self._ep_spent.tolist())
        c = counters.tolist()
        info["episodes"] = [
            {"env": i, "return": ret[i], "length": self.placement_steps, "value": float(value[i]), "stored": c[i][2],
             "smelted": c[i][0], "produced": c[i][1], "drained": c[i][4], "sink": c[i][3], "flow": c[i][3] * (TICKS_PER_MINUTE / task.final_ticks),
             "placed": placed[i], "removed": removed[i], "invalid": inv_n[i], "steps": steps[i], "spent": spent[i],
             "assisted": bool(self._prefix_n[i] > 0), "prefix": int(self._prefix_n[i])}
            for i in range(N)]
        if task.n_sinks:
            for i, e in enumerate(info["episodes"]):
                e["sinks"] = c[i][5:5 + task.n_sinks]
        if rw.source == "share":
            for i, e in enumerate(info["episodes"]):
                e["share"], e["share_samples"] = float(value[i]), c[i][6 + task.n_sinks]
        self.episodes_done += N
        self._stats += (N, value.sum(), (value > 0).sum(), self._ep_placed.sum(), self._ep_removed.sum(), self._ep_invalid.sum(),
                        self._ep_steps.sum(), cost.sum())
        info["terms"] = {"value": as_t(value), "cost": as_t(cost)}
        reward_t = as_t(reward)
        nxt = self._generate()
        out = self._map(lambda k: self._inst_reset(k, nxt, self._slices[k]), range(self.n_instances))
        self._begin_episode(nxt, [o[0] for o in out], [o[1] for o in out])
        obs, mask = self._observe()
        self._collect_timing(time.perf_counter() - t0)
        return obs, mask, reward_t, info["terminated"].clone(), info

    def _apply_records(self, rec: np.ndarray) -> None:
        """Bookkeeping from the game's answers: inventory, ownership, planes of removed entities."""
        spec, planes = self.spec, self._planes
        for status in (0, 3):
            idx = np.nonzero(rec["s"] == status)[0]
            if idx.size == 0:
                continue
            for i in idx.tolist():
                k, x, y, d = int(rec["t"][i]), int(rec["x"][i]), int(rec["y"][i]), int(rec["d"][i])
                d = 0 if d == _NONE else d
                tiles = spec.tiles(k, x, y, d)
                if status == 0:
                    self._inv[i, k] -= 1
                    self._ep_placed[i] += 1
                    self._ep_spent[i] += self._cost[k]
                    for tx, ty in tiles:
                        self._own[i, ty, tx] = True
                else:
                    self._inv[i, k] += 1
                    self._ep_removed[i] += 1
                    if not any(self._prefix[i, ty, tx] for tx, ty in tiles):  # a pre-placed entity was never charged: nothing to refund
                        self._ep_spent[i] -= self._cost[k]
                    for tx, ty in tiles:
                        self._own[i, ty, tx] = False
                        self._prefix[i, ty, tx] = False
                        planes[i, spec.entity_planes, ty, tx] = 0.0

    def pop_stats(self) -> dict[str, float]:
        n, value, any_, placed, removed, invalid, steps, cost = self._stats
        self._stats[:] = 0.0
        if n == 0:
            return {}
        return {"arena/episodes": float(n), "arena/value": value / n, "arena/any": any_ / n, "arena/placed": placed / n,
                "arena/removed": removed / n, "arena/invalid": invalid / n, "arena/steps": steps / n, "arena/cost": cost / n}

    def action_seconds(self, actions: torch.Tensor) -> torch.Tensor:
        return self._ones[actions.to(self.device).long()]

    def _collect_timing(self, wall: float) -> None:
        t = self._timing.max(axis=0)
        for i, key in enumerate(("step_rcon", "run", "collect", "reset_rcon")):
            self.timing[key] += float(t[i])
        self.timing["wall"] += wall
        self._timing[:] = 0.0

    # ------------------------------------------------------------------ views, ground truth
    @property
    def mask(self) -> torch.Tensor:
        return torch.from_numpy(self._mask_np.copy()).to(self.device)

    @property
    def steps_left(self) -> int:
        return self.placement_steps - self._t

    def _locate(self, env_ids):
        ids = list(range(self.num_envs)) if env_ids is None else [int(i) for i in env_ids]
        per: dict[int, list[int]] = {}
        for i in ids:
            per.setdefault(i // self.arenas_per_instance, []).append(i)
        return ids, per

    def ground_truth(self, env_ids=None) -> list[dict]:
        """What the game holds in the given arenas (entities with position, direction, status, belt
        neighbours, contents; ore amounts), read from the surface.  Slow; for tests."""
        ids, per = self._locate(env_ids)
        out = {}
        for k, members in per.items():
            res = self._instances[k].call("arena_dump", timeout=300.0, ids=[i % self.arenas_per_instance for i in members])
            for i, d in zip(members, res):
                d["env"] = i
                out[i] = d
        return [out[i] for i in ids]

    def brute_force_mask(self, env_ids=None) -> np.ndarray:
        """``[len(env_ids), n_actions]`` bool: the mask recomputed from scratch with one fresh
        ``can_place_entity`` call per placement action, combined with the mod's inventory, lock and ownership."""
        spec = self.spec
        ids, per = self._locate(env_ids)
        out = {}
        for k, members in per.items():
            res = self._instances[k].call("arena_mask_check", timeout=900.0, ids=[i % self.arenas_per_instance for i in members])
            for i, d in zip(members, res):
                bits = np.frombuffer(d["bits"].encode("ascii"), np.uint8) == ord("1")
                inv = np.asarray(d["inv"], np.int64)
                m = np.ones(spec.n_actions, bool)
                npc = spec.n_place_channels * spec.cells
                m[:npc] = bits & np.repeat(inv[spec.chan_type] > 0, spec.cells) & (not d["locked"])
                if spec.remove_channel is not None:
                    own = np.frombuffer(d["own"].encode("ascii"), np.uint8) == ord("1")
                    m[npc:-1] = own & (not d["locked"])
                out[i] = m
        return np.stack([out[i] for i in ids])

    def server_status(self) -> list[dict]:
        return [inst.call("arena_status") for inst in self._instances]


# ---------------------------------------------------------------------------------------- demo levels
def _demo_ore(n: int, size: int) -> np.ndarray:
    return np.zeros((n, size, size), np.uint8)


class DemoChestChain:
    """Demo level for tests (not the ladder): a source chest full of plates at a random tile of a 12 x 12
    arena; the agent places a burner inserter and a wooden chest so that plates are carried out.
    Reward: plates stored in the agent's chest per window (``stored``)."""

    def __init__(self, size: int = 12, plates: int = 200, final_ticks: int = 1200):
        self.task = TaskSpec(name="demo-chest-chain", size=size, inventory=(("burner-inserter", 1), ("wooden-chest", 1)),
                             placement_steps=3, final_ticks=final_ticks, reward=RewardSpec("stored", "iron-plate", 0.1),
                             items=("iron-plate",))
        self.plates = plates

    def generate(self, rng: np.random.Generator, n: int) -> EpisodeBatch:
        size = self.task.size
        pos = rng.integers(2, size - 3, (n, 2))
        layout = [[Placement("wooden-chest", int(x), int(y), items=(("iron-plate", self.plates),))] for x, y in pos]
        return EpisodeBatch(ore=_demo_ore(n, size), layout=layout)


class DemoBelt:
    """Demo level for tests: a source chest with plates and a burner inserter put plates on the tile ``(2, y)``;
    a burner inserter and a sink chest wait at the far end (an inserter picks up on the side it faces and
    drops on the opposite side, so facing west it carries items eastward).  The agent lays transport belts from tile
    ``x = 2`` eastward for ``length`` tiles.  Reward: plates per minute in the sink chest (``flow``), against 60."""

    def __init__(self, size: int = 16, length: int = 6, final_ticks: int = 1800):
        self.task = TaskSpec(name="demo-belt", size=size, inventory=(("transport-belt", length + 2),),
                             vocabulary=("transport-belt", "underground-belt", "splitter"), placement_steps=length + 2,
                             runs=((length // 2, 300),), final_ticks=final_ticks,
                             reward=RewardSpec("flow", "iron-plate", 0.1), items=("iron-plate",), fuel_entities=("burner-inserter",))
        self.length = length

    def generate(self, rng: np.random.Generator, n: int) -> EpisodeBatch:
        size, L = self.task.size, self.length
        ys = rng.integers(1, size - 1, n)
        layout = []
        for y in ys:
            y = int(y)
            layout.append([
                Placement("wooden-chest", 0, y, items=(("iron-plate", 400),)),
                Placement("burner-inserter", 1, y, direction=3),
                Placement("burner-inserter", 2 + L, y, direction=3),
                Placement("wooden-chest", 3 + L, y, role="sink"),
            ])
        return EpisodeBatch(ore=_demo_ore(n, size), layout=layout, ideal=np.full(n, 60.0))


register_level("demo-chest-chain", DemoChestChain)
register_level("demo-belt", DemoBelt)
