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
