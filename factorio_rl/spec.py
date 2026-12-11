"""The macro-MDP contract ("strategist level") shared by the surrogate simulator and the real game.

Everything an environment must agree on lives here, derived automatically from the
installed game's prototype data (:class:`factorio_rl.gamedata.GameData`):

* **Vocabularies** - items/fluids, build *kinds* (machine x recipe-or-resource), hand
  recipes, technologies - obtained as the backward closure of the goal ("launch a
  rocket") over the recipe and technology graphs.
* **Action table** - WAIT / WAIT_LONG / MINE(resource) / CRAFT(recipe) / BUILD(kind) /
  RESEARCH(tech) / LAUNCH, each with a fixed duration in game ticks.
* **RawObs** - the environment-agnostic state summary both environments produce.
* :class:`MacroCodec` - the single implementation of action masking, observation
  encoding, reward shaping, stock caps and the hand-crafting planner, applied to
  ``RawObs`` regardless of where it came from.  Sim and real therefore cannot drift in
  how the agent sees and scores the world; only the *dynamics* differ.

See docs/MACRO_SPEC.md for the prose version of the semantics.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, fields
from functools import cached_property

import numpy as np
import torch

from .gamedata import GameData

# ----------------------------------------------------------------------------- constants
TICKS_PER_SECOND = 60

# Action durations in game ticks (the game advances this much after the action is applied).
DUR_WAIT = 600  # 10 s
DUR_WAIT_LONG = 3600  # 60 s
DUR_MINE = 600  # 10 s of manual mining
DUR_CRAFT = 30  # queueing a hand craft
DUR_BUILD = 120  # walk over and place one entity
DUR_RESEARCH = 30
DUR_LAUNCH = 60  # sim only; the real env runs until the rocket has left

CRAFT_QUEUE_MAX = 8  # pending (non-intermediate) hand crafts
CAP_SECONDS = 120.0  # dynamic stock cap = this many seconds of full-speed consumption
CAP_SOLID, CAP_RAW, CAP_PLACEABLE, CAP_FLUID = 200.0, 1000.0, 50.0, 10000.0
# Electric poles are placeable items, but ONE build can take a whole pole line of them: 6 to 84 for the first pumpjack of a map and up to
# 168 for the first of a further oil field (scripts/pole_survey.py, 48 real maps).  With the cap of a placeable item (50) the machines
# that make poles stop below what such a build needs, and the build stays masked until the strategist hand-crafts past the cap, which
# trained policies do for the first line and often not for a later one (docs/PPO.md section 13).
CAP_POLE = 200.0

MINE_TARGETS = ("iron-ore", "copper-ore", "coal", "stone", "wood")
RESOURCES = ("iron-ore", "copper-ore", "coal", "stone", "crude-oil")
FUEL_PRIORITY = ("coal", "solid-fuel", "wood")  # what burner devices are fed, in order
POLE_PRIORITY = ("small-electric-pole", "medium-electric-pole")
CHEST_PRIORITY = ("wooden-chest", "iron-chest")  # mining drills drop into a chest
# Freeplay's `created_items` (data/base/script/freeplay/freeplay.lua), minus combat gear.
START_ITEMS = {"iron-plate": 8, "wood": 1, "burner-mining-drill": 1, "stone-furnace": 1}
# Technologies outside the strict prerequisite closure of the goal that the agent may
# still choose to research (it has to discover that they pay off).
OPTIONAL_TECHS = ("electric-mining-drill", "research-speed-1", "research-speed-2")
_EXCLUDED_SUBGROUPS = ("fill-barrel", "empty-barrel")
_MACHINE_TYPES = ("assembling-machine", "furnace", "mining-drill", "lab", "rocket-silo", "boiler", "generator", "offshore-pump")

# ---- defence extension (MacroSpec(defence=True)): playing with enemies switched on -----------
# Technologies the agent may research for defence (their prerequisites are added automatically).
DEFENCE_TECHS = ("gun-turret", "military", "military-2", "repair-pack", "stone-wall", "military-science-pack",
                 "physical-projectile-damage-1", "physical-projectile-damage-2", "physical-projectile-damage-3",
                 "weapon-shooting-speed-1", "weapon-shooting-speed-2", "weapon-shooting-speed-3",
                 "flamethrower", "refined-flammables-1")
DEFENCE_ITEMS = ("gun-turret", "flamethrower-turret", "firearm-magazine", "piercing-rounds-magazine", "repair-pack")
_TURRET_TYPES = ("ammo-turret", "fluid-turret")
AMMO_PRIORITY = ("piercing-rounds-magazine", "firearm-magazine")  # what gun turrets are loaded with, best first
TURRET_FLUID_PRIORITY = ("light-oil", "heavy-oil", "crude-oil")  # what flamethrower turrets burn
REPAIR_ITEM = "repair-pack"

# ---- logistics extension (MacroSpec(logistics="inserters" | "belts" | "robots")): docs/LEARNED_LOGISTICS.md ----------
# The stages in order; a stage includes everything the earlier ones add.  Only what the rocket's closure does not reach is
# listed (the default vocabulary already holds the inserter, belt, pipe, chests and small pole): item NAMES chosen by the
# design, everything else (recipes, ingredients, assembler kinds, unlocking technologies) comes from GameData.
LOGISTICS_STAGES = ("inserters", "belts", "robots")
LOGISTICS_ITEMS = {
    "inserters": ("burner-inserter", "long-handed-inserter", "fast-inserter"),
    "belts": ("underground-belt", "splitter", "pipe-to-ground"),
    "robots": ("roboport", "construction-robot", "logistic-robot", "passive-provider-chest", "storage-chest",
               "requester-chest", "active-provider-chest", "buffer-chest"),
}
# The technologies of a stage are not listed: they are the technologies of the game's data that unlock its items (their
# prerequisites follow from the closure), so the list cannot drift from the game.
# What can be selected today.  "robots" has its vocabulary (above) but its wave has not landed (docs/LEARNED_LOGISTICS.md section
# 8): MacroSpec refuses it, except through the private ``_unlanded`` argument that keeps the nesting of the stages and their closure
# under test.  "belts" is selectable from slice N: it adds the CONNECT(item) actions (docs/MACRO_SPEC.md section 10.5).  The simulator
# reports a route and charges and completes the run (slice M2, a stub); the real backend reports no route, so a CONNECT is never legal there
# until the executor builds runs (slice E5).
LOGISTICS_SELECTABLE = ("inserters", "belts")
# Measured features of the variant (RawObs, appended to the observation): the causes an idle machine is idle for, and
# the numbers of a kind's skill record over its last jobs (the job count tells a success share of 0 from "no jobs yet").
IDLE_CAUSES = ("no-ingredients", "output-full", "no-power", "no-fuel")
SKILL_RECORD = ("success", "placements", "items", "ticks", "jobs")
# The RawObs fields of the variant, in the order of their features, and the version of this layout.  The fingerprint hashes
# "<stage>/<LOGISTICS_LAYOUT>": BUMP THE VERSION whenever a field is added, removed, reordered or reshaped, an entry of
# IDLE_CAUSES or SKILL_RECORD changes, or the encoding of a feature changes (_logistics_features) - also when the number of
# features stays the same, because a checkpoint trained on the old meaning would otherwise load silently.
# tests/test_spec.py pins the version together with these lists, so changing one without the other fails.
LOGISTICS_LAYOUT = 1
LOGISTICS_FIELDS = ("idle_cause", "flow_eta", "site_dist", "ore_dist", "water_dist", "base_extent", "skill_record",
                    "builder_busy", "link_tiles", "entities_per_pack")

# ---- job settings (slice N of docs/SCRIPTED_EXECUTOR.md section 8; docs/MACRO_SPEC.md sections 10.1 to 10.7) --------------------
# Opt-in keywords of MacroSpec, all off by default.  Each enters the fingerprint ONLY when set, as "v<version>" under its own key, so
# the specs without it hash exactly as before.  BUMP A VERSION whenever the meaning of its setting changes (a mask clause, an
# encoding, a duration, the bill table), also when no shape changes: a checkpoint trained on the old meaning must not load silently.
# tests/test_spec.py pins the versions.  ``logistics="belts"`` is a setting of its own (CONNECT, version CONNECT_LAYOUT, part of the
# "logistics" key of the fingerprint).
# bill 2 (second review bug 1): a bill part that cannot be obtained yet does not count, and a burner crafter has no fuel inserter
# (bill v1, retired: nothing was trained on it, its bill+builder_jobs fingerprint was 8821ecb15967).
# bill 3 (third review, issue 6): a cell that makes a raw material of its own ports (the six plate furnaces: stone, steel and electric, iron and copper)
# is built with what the stock and the hand planner can cover, and any container item fills the chest role (bill+builder_jobs 9d267b85af4b of bill v2 is retired too).
# bill 4 (fifth review, issue 43): that waiver ends while a standing cell makes the raw material the part lacks (it reads the standing machines), and the poles
# are part of the joint choice, so that more stock never makes a legal BUILD illegal (bill+builder_jobs 1c4b6e11abcc of bill v3 is retired too).
# bill 5 (seventh review, 7-B1): a standing ELECTRIC cell counts as supplying only while the network has power (RawObs.power_sat > 0): an unpowered electric
# furnace as the only iron cell left no plate furnace buildable (bill+builder_jobs 7d0531e1be5a of bill v4 is retired too).
# RETIRED_BILL_FINGERPRINTS names the bill+builder_jobs fingerprints of the retired versions, so that a checkpoint or a trace of one is refused with its reason.
# builder_kinds 1 (docs/EXECUTOR.md 15.9 step 2, slice 1 of docs/LOGISTICS_RECONCILIATION.md; real game only): the real builder walks the BUILD of more kinds than
# the R1 job kinds (exec_builder.builder_kind_names: furnaces of every tier, assemblers with solid recipes, the lab), so site_ok and pole_need of those kinds come
# from their cells while a job can run.  Needs logistics (the job kinds exist only there); the simulator has no real builder and ignores it.
# With builder_jobs as well (step 1 of the parallel work on issue 64; a combination nothing was played under before, so no version bump): the codec owns
# the legality of the new kinds' BUILDs.  Each new builder kind (builder_kind_flags: a builder kind outside the entry furnace tier) is a cell of the builder,
# so a steam engine must stand (the mod's use_cell; the entry-tier furnaces keep their flat build before power), and the mod reports the cell's site in
# site_ok and its poles in pole_need (no fall-back to the flat site).  The bill of the cell is not a clause: a BUILD short of it is the flat build.
JOB_SETTINGS = {"remove": 1, "bill": 5, "builder_jobs": 1, "cliffs": 1, "caps_off": 1, "builder_kinds": 1}
CONNECT_LAYOUT = 1
RETIRED_BILL_FINGERPRINTS = {"8821ecb15967": "bill v1", "9d267b85af4b": "bill v2", "1c4b6e11abcc": "bill v3", "7d0531e1be5a": "bill v4"}  # bill+builder_jobs


def retired_spec_reason(fingerprint: str) -> str:
    """'' for a fingerprint that is not a retired bill spec, else a sentence for the refusal of a checkpoint or a trace made under it (the REMOVE, belts,
    cliffs and caps_off variants of a retired bill version are not listed: their fingerprints differ, and a refusal there stays a plain mismatch)."""
    v = RETIRED_BILL_FINGERPRINTS.get(fingerprint)
    return f"{fingerprint} is the spec of {v}, which is retired (the bill rule changed, docs/MACRO_SPEC.md 10.3); nothing was trained on it; the current bill version is {JOB_SETTINGS['bill']}" if v else ""
# The RawObs fields that these settings read (all default to "not reported", see RawObs.__post_init__).
JOB_FIELDS = ("pending_job", "connect_ok", "connect_need")
PENDING_NONE, PENDING_HOUSEKEEPING = -1, -2  # RawObs.pending_job: no job on the builder / a job the executor made itself
# builder_jobs: BUILD, REMOVE and CONNECT return after this many ticks and the job runs on beside the strategist.  The value is the issue
# time "like CRAFT's" of docs/SCRIPTED_EXECUTOR.md section 5; it is NOT the game time of one placement (open owner question 2 there, place_ticks).
DUR_ISSUE = DUR_CRAFT
# MacroCodec.caps under caps_off: no stock cap.  1e20 is the simulator's own "no cap" (_BIG in sim/factory_sim.py): finite, and small enough
# that its room divisions stay finite in float32 (1e30 overflows to inf there before a clamp saves it).
CAPS_OFF = 1e20
# Item NAMES chosen by the design for the bill of a cell and for the pieces of a CONNECT run; everything else (recipes, who makes
# what, ports, burner or electric) comes from GameData.  One item per role: the clause counts no substitute (iron chest, medium pole).
BILL_ITEMS = {"inserter": "inserter", "chest": CHEST_PRIORITY[0], "pole": POLE_PRIORITY[0], "belt": "transport-belt", "pipe": "pipe"}
POWER_TARGET = "power"  # the last CONNECT target: a pole run (the others are items some machine consumes)
CONNECT_ALWAYS = ("water",)  # CONNECT targets that no recipe names: the boilers' water
CLIFF_ITEM = "cliff-explosives"  # the capsule of MacroSpec(cliffs=True); its recipe, ingredients and technologies come from GameData


_PROTO_NAMES: dict = {}


def _prototype_names(gd: GameData, typ: str) -> set[str] | None:
    """Names of the prototypes of data.raw type ``typ`` in the cached dump of this game version (read once per process, only the types the
    spec guards), or None when no dump of this version is at hand (a GameData built from a private dict): the guards then cannot check."""
    from . import paths
    dump = paths.GAMEDATA_CACHE / "data-raw-dump.json"
    if not dump.exists():
        return None
    ver = dump.parent / "version.txt"
    if ver.exists() and ver.read_text().strip() != gd.version:
        return None
    if "raw" not in _PROTO_NAMES:
        raw = json.loads(dump.read_text())
        _PROTO_NAMES["raw"] = {t: set(raw.get(t, {})) for t in ("inserter", "transport-belt", "pipe")}
    return _PROTO_NAMES["raw"].get(typ)


def _check_bill_items(gd: GameData) -> None:
    """The names of BILL_ITEMS and CONNECT_ALWAYS are the design's; refuse a game whose data does not hold them with the expected prototype type
    (an item that places an entity of that type: the chest a container, the pole an electric pole, the inserter, belt and pipe their own types)."""
    for role, name in BILL_ITEMS.items():
        it = gd.items.get(name)
        if it is None or it.place_result is None:
            raise ValueError(f"bill: {role} item {name!r} is not a placeable item of this game (data version {gd.version})")
        ent = it.place_result
        ok = {"chest": ent in gd.containers, "pole": ent in gd.poles}.get(role)
        if ok is None:
            names = _prototype_names(gd, {"inserter": "inserter", "belt": "transport-belt", "pipe": "pipe"}[role])
            ok = True if names is None else ent in names
        if not ok:
            raise ValueError(f"bill: {role} item {name!r} places {ent!r}, which is not a {role} prototype of this game (data version {gd.version})")
    for name in CONNECT_ALWAYS:
        if name not in gd.items or not gd.items[name].is_fluid:
            raise ValueError(f"connect: {name!r} is not a fluid of this game (data version {gd.version})")


@dataclass(frozen=True)
class Kind:
    """One BUILD option: a machine dedicated to a recipe (or a resource)."""
    index: int
    name: str  # "assembling-machine-1:iron-gear-wheel", "electric-mining-drill:iron-ore", "boiler", ...
    machine: str  # entity name == item name
    role: str  # crafter | miner | pumpjack | offshore | boiler | generator | lab | silo
    recipe: str | None = None
    resource: str | None = None


@dataclass
class RewardConfig:
    """Dense progress reward.  All terms except ``time`` are paid once per unit of progress, so
    nothing can be farmed.  The research term is weighted by the raw-material value of the
    science packs consumed (``MacroSpec.tech_value``): a unit of rocket-silo research is worth
    ~80x a unit of the first automation research, mirroring the real work it embodies.  The
    cost of time is deliberately small: with all other terms positive and a discount on game
    time, "sooner is better" already follows, and a large time cost would make stopping after
    the cheap milestones the best policy for an agent that has not yet seen a launch."""
    machine_lost: float = 0.1  # penalty per machine destroyed by enemies (defence extension)
    tech: float = 1.0  # per technology completed
    research_total: float = 60.0  # spread over all research, weighted by science-pack value
    first_item: float = 0.2  # first time an item of the vocabulary is produced
    first_recipe_built: float = 0.3  # first machine built for a recipe/resource (any tier)
    first_machine_type: float = 0.5  # first placement of each machine type
    rocket_part: float = 0.4  # per rocket part (x100)
    silo_built: float = 15.0
    launch: float = 100.0
    time_per_second: float = 1e-4
    # Cost per decision (0: none).  The time between two decisions is the agent's choice (30 ticks for
    # a hand craft, 600 or 3600 for a WAIT), and keeping the hands busy with one more craft is never
    # quite useless - so without a cost a trained policy decides every second of an eight-hour game
    # and never meets the end of it inside a training episode.  A small cost makes "wait" the
    # filler.  Used for the defence policies (docs/PPO.md).
    decision: float = 0.0
    # Cost per ACTIVE decision - every action but WAIT and WAIT_LONG (0: none).  A cost that every decision pays
    # alike is the same for crafting and for waiting at the moment of choice, and the per-batch normalisation of
    # the advantages removes it; a cost that only acting pays separates the two at every step, so that useless
    # busy work (hand crafts of items the stockpile is full of, machines nobody needs) costs more than waiting,
    # while useful work still pays far more than the cost (docs/PPO.md 12).
    action_cost: float = 0.0
    # A schedule of action_cost over training (0 = off: action_cost throughout).  With action_cost_final > 0 the
    # trainer moves the cost linearly from action_cost to action_cost_final between the training-progress fractions
    # action_cost_ramp_start and action_cost_ramp_end (MacroCodec.set_progress).  A cost that stops the late drift
    # into busy play (0.01) slows the early learning; a cheap cost first and the dear one once the launch is
    # learned gets both (docs/PPO.md section 12).
    action_cost_final: float = 0.0
    action_cost_ramp_start: float = 0.0
    action_cost_ramp_end: float = 0.0


@dataclass
class RawObs:
    """Environment-agnostic state summary. All tensors are batched (leading dim B)."""
    t: torch.Tensor  # [B] game seconds since episode start
    stock: torch.Tensor  # [B, I] stockpile (items and fluids)
    produced: torch.Tensor  # [B, I] cumulative production (game production statistics)
    consumed: torch.Tensor  # [B, I] cumulative consumption
    machines: torch.Tensor  # [B, K] number of machines of each kind
    working: torch.Tensor  # [B, K] how many of them are currently working (float)
    tech_done: torch.Tensor  # [B, T] bool
    research_cur: torch.Tensor  # [B] long, index into spec.techs or -1
    research_frac: torch.Tensor  # [B] progress of the current research, 0..1
    # [B, T] share of each unfinished technology that is researched already: research_frac for the current research,
    # what it was left with for an interrupted one (MacroSpec(research_switch=True)), else 0 (also for finished ones).
    # 0 <= f <= 1, and f < 1 but for one case: the real game reports six decimals, so a research within 5e-7 of its
    # completion reads 1.0 while tech_done is still False - for the tick or two that lasts or, when it is left for
    # another research just then, for as long as it waits.  (The simulator finishes a research before it gets there.)
    tech_progress: torch.Tensor
    queue_len: torch.Tensor  # [B] pending hand crafts (final products)
    queue_time: torch.Tensor  # [B] seconds of hand crafting left
    power_cap: torch.Tensor  # [B] W, maximum electric generation
    power_demand: torch.Tensor  # [B] W, current electric demand
    power_sat: torch.Tensor  # [B] 0..1 satisfaction
    ore: torch.Tensor  # [B, 5] remaining amount per RESOURCES (crude-oil: summed yield, 1.0 = 100%)
    spots_free: torch.Tensor  # [B, 5] free drill/pumpjack positions per RESOURCES
    mine_ok: torch.Tensor  # [B, 5] bool per MINE_TARGETS: something left to mine by hand
    site_ok: torch.Tensor  # [B, K] bool: a valid placement exists for this kind
    pole_need: torch.Tensor  # [B, K] electric poles the next placement of this kind consumes
    rocket_parts: torch.Tensor  # [B]
    rocket_ready: torch.Tensor  # [B] bool: silo holds a finished rocket
    launched: torch.Tensor  # [B] bool: a rocket has been launched (victory)
    # threat (all zero when the map has no enemies)
    evolution: torch.Tensor  # [B] enemy evolution factor, 0..1
    kills: torch.Tensor  # [B] cumulative enemy units and nests destroyed
    losses: torch.Tensor  # [B] cumulative machines (kinds) lost to enemies
    # Measured features of MacroSpec(logistics=...) (docs/LEARNED_LOGISTICS.md section 3.4).  Both backends carry them in
    # every variant; ALL ZERO means "not measured": the simulator of wave 1 has no model of them and the real backend has
    # no executor that reports them yet (docs/MACRO_SPEC.md section 10).  Zero is never a measured value of a field here,
    # except where said.
    idle_cause: torch.Tensor  # [B, K, 4] share of the kind's machines that are idle for each of IDLE_CAUSES (0..1)
    flow_eta: torch.Tensor  # [B, I] measured flow of the item / the flow the machine counts could make (0..1, may exceed 1 a little)
    site_dist: torch.Tensor  # [B, K] tiles from the centre of the factory to the nearest free window for the kind
    ore_dist: torch.Tensor  # [B, 5] tiles from the centre of the factory to the nearest ore of each RESOURCES entry
    water_dist: torch.Tensor  # [B] tiles from the centre of the factory to the nearest water
    base_extent: torch.Tensor  # [B, 2] bounding box of the factory, tiles (x, y)
    skill_record: torch.Tensor  # [B, K, 5] per kind over its last jobs: success share, mean placements, mean items spent, mean ticks, job count
    builder_busy: torch.Tensor  # [B] seconds until the builder (the character) is free again
    link_tiles: torch.Tensor  # [B] belt and pipe tiles per machine
    entities_per_pack: torch.Tensor  # [B] entities placed per science pack produced so far
    # Inputs of the job settings (JOB_FIELDS; MacroSpec(builder_jobs=True) reads pending_job, logistics="belts" the other two).
    # A backend that does not report them leaves the defaults and __post_init__ makes them "not reported": no job on the builder
    # and no CONNECT possible (shape [B, 0]; MacroCodec treats a field of size 0 as zeros and refuses any other wrong size).
    pending_job: torch.Tensor | None = None  # [B] long: the action id (BUILD, REMOVE or CONNECT) of the job on the builder, PENDING_NONE, or PENDING_HOUSEKEEPING
    connect_ok: torch.Tensor | None = None  # [B, C] bool: a source with measured flow and a starved target exist for the CONNECT target (a route exists)
    connect_need: torch.Tensor | None = None  # [B, C] pieces of the target's mover (belt, pipe, pole) the minimum run uses

    def __post_init__(self):
        shape, dev = tuple(self.t.shape), self.t.device
        if self.pending_job is None:
            self.pending_job = torch.full(shape, PENDING_NONE, dtype=torch.long, device=dev)
        if self.connect_ok is None:
            self.connect_ok = torch.zeros(*shape, 0, dtype=torch.bool, device=dev)
        if self.connect_need is None:
            self.connect_need = torch.zeros(*shape, 0, device=dev)

    def to(self, device) -> "RawObs":
        return RawObs(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    def index(self, idx) -> "RawObs":
        return RawObs(**{f.name: getattr(self, f.name)[idx] for f in fields(self)})

    @property
    def batch(self) -> int:
        return self.t.shape[0]


@dataclass
class ShapingState:
    """Per-env memory needed to turn RawObs sequences into rewards and rate features."""
    seen_item: torch.Tensor  # [B, I] bool
    seen_recipe: torch.Tensor  # [B, NR] bool (recipe/resource groups)
    seen_mtype: torch.Tensor  # [B, NM] bool (machine types)
    tech_done: torch.Tensor  # [B, T] bool
    research_units: torch.Tensor  # [B] research units completed (for statistics)
    research_value: torch.Tensor  # [B] the same, weighted by science-pack value (for the reward)
    rocket_parts: torch.Tensor  # [B]
    launched: torch.Tensor  # [B] bool
    t: torch.Tensor  # [B]
    produced: torch.Tensor  # [B, I]
    consumed: torch.Tensor  # [B, I]
    rate_prod: torch.Tensor  # [B, I] EMA items/s
    rate_cons: torch.Tensor  # [B, I]
    kills: torch.Tensor  # [B]
    losses: torch.Tensor  # [B]
    rate_kills: torch.Tensor  # [B] EMA enemy kills per second (how hard the base is being attacked)
    rate_losses: torch.Tensor  # [B] EMA machines lost per second


def builder_kind_flags(spec: "MacroSpec") -> tuple[np.ndarray, np.ndarray]:
    """[K] bool twice, read from the data (nothing by name): the kinds whose BUILD the real builder walks under ``MacroSpec(builder_kinds=True)``
    (docs/EXECUTOR.md 15.9 step 2, 15.11: the furnaces and assembling machines whose recipe moves solid items only, and the lab; not the drills, the
    chemical plant, the silo nor any kind with a fluid), and among them the entry furnace tier (the furnace machine of the lowest item value: the R1 job
    kinds, which the mod keeps as R1 kinds)."""
    gd, K = spec.gd, len(spec.kinds)
    walks, entry = np.zeros(K, bool), np.zeros(K, bool)
    fluid = lambda cols: any(gd.items[spec.items[int(i)]].is_fluid for i in cols)
    furn = []
    for k in spec.kinds:
        m = gd.machines.get(k.machine)
        if m is None:
            continue
        if k.role == "lab":
            walks[k.index] = True
            continue
        if k.role != "crafter" or m.proto_type not in ("furnace", "assembling-machine"):
            continue
        if fluid(np.nonzero((spec.kind_in[k.index] > 0) | (spec.kind_out[k.index] > 0))[0]):
            continue
        walks[k.index] = True
        if m.proto_type == "furnace":
            furn.append(k)
    if furn:
        low = min({k.machine for k in furn}, key=lambda name: float(spec.item_value[spec.item_index[name]]))
        for k in furn:
            entry[k.index] = k.machine == low
    return walks, entry


class MacroSpec:
    """Vocabularies + numeric tables of the macro MDP, derived from :class:`GameData`."""

    def __init__(self, gd: GameData | None = None, *, goal_tech: str = "rocket-silo",
                 optional_techs: tuple[str, ...] = OPTIONAL_TECHS, defence: bool = False, research_switch: bool = False,
                 logistics: str | None = None, force_research: bool = False, craft_cap: bool = False,
                 force_launch: bool = False, remove: bool = False, bill: bool = False, builder_jobs: bool = False,
                 cliffs: bool = False, caps_off: bool = False, builder_kinds: bool = False, craft_ticks: int = DUR_CRAFT, _unlanded: bool = False):
        self.gd = gd or GameData.load()
        gd = self.gd
        self.goal_tech = goal_tech
        # defence=True adds what playing with enemies needs: turret kinds, ammunition, repair
        # packs, the military technologies and science pack, and threat features.  The default
        # (False) is the peaceful MDP; its vocabulary and encoding are unchanged by this flag.
        self.defence = bool(defence)
        # research_switch=True lets RESEARCH replace a research that is running, as the game does at
        # any time: the interrupted technology keeps its progress and continues from it when it is
        # chosen again.  Vocabularies and actions are the same; the mask, the research reward and the
        # observation (+ RawObs.tech_progress) differ, so the variant has a fingerprint of its own.
        # The default (False) is the MDP in which a research holds the laboratories until it is done.
        self.research_switch = bool(research_switch)
        # logistics=None | "inserters" | "belts" | "robots": the MDP of docs/LEARNED_LOGISTICS.md.  It adds to the vocabulary
        # what the rocket's closure lacks (LOGISTICS_ITEMS up to the stage, with the technologies that unlock them) and the
        # measured features of RawObs to the observation.  The default (None) is the MDP in which items move by the
        # executor's daemon; its vocabulary, masks and encoding are unchanged by this argument.
        if logistics is not None and logistics not in LOGISTICS_STAGES:
            raise ValueError(f"logistics must be None or one of {LOGISTICS_STAGES}, not {logistics!r}")
        if logistics is not None and logistics not in LOGISTICS_SELECTABLE and not _unlanded:
            raise ValueError(f"logistics={logistics!r} is not available yet: its wave of docs/LEARNED_LOGISTICS.md has not "
                             f"landed (selectable today: {LOGISTICS_SELECTABLE})")
        self.logistics = logistics
        stages = LOGISTICS_STAGES[:LOGISTICS_STAGES.index(logistics) + 1] if logistics else ()
        # The job settings (docs/MACRO_SPEC.md section 10.1 - 10.7).  remove: REMOVE(kind) actions.  bill: the BUILD mask asks for
        # the bill of the cell.  builder_jobs: BUILD / REMOVE / CONNECT return at issue and the builder-busy mask.  cliffs: the
        # cliff capsule joins the vocabulary.  caps_off: no stock caps.  connect: CONNECT(target) actions, from stage "belts" on.
        # All off by default; the vocabularies, actions, masks and encoding of a spec without them are unchanged by these arguments.
        self.remove, self.bill, self.builder_jobs = bool(remove), bool(bill), bool(builder_jobs)
        # REMOVE and the bill are jobs of the builder (docs/MACRO_SPEC.md 10.1): without builder_jobs the simulator refuses both, so the spec
        # refuses them too and both backends see the same specs.  logistics="belts" is NOT refused: it is a selectable variant of its own whose CONNECT is
        # never legal while the backend reports no route (10.5).
        if (self.remove or self.bill) and not builder_jobs:
            raise ValueError("MacroSpec(remove=True) and MacroSpec(bill=True) are jobs of the builder and need builder_jobs=True "
                             "(docs/MACRO_SPEC.md section 10.1): REMOVE and the bill of a BUILD without the builder have no semantics")
        self.cliffs, self.caps_off = bool(cliffs), bool(caps_off)
        # builder_kinds: a setting of the real game's builder (JOB_SETTINGS); its job kinds exist only under logistics
        self.builder_kinds = bool(builder_kinds)
        if self.builder_kinds and logistics is None:
            raise ValueError("MacroSpec(builder_kinds=True) needs logistics: the real builder's job kinds exist only in the logistics MDP "
                             "(docs/EXECUTOR.md 15.9)")
        self.connect = "belts" in stages
        # force_research=True: while no research runs and an available technology has every science pack it
        # needs in stock, RESEARCH actions are the only valid ones - the laboratories are never left idle when a
        # research could run.  Which technology stays the policy's choice.  Without it a policy can learn to stop
        # starting research: the critic rates "research running" below "laboratories idle" (late technologies are
        # mostly seen running while they are stuck), so every start of a late research gets a negative advantage
        # and its probability erodes - in the default MDP until research ends at about 37 of 47 technologies
        # (docs/PPO.md 12).
        self.force_research = bool(force_research)
        # craft_cap=True: a hand craft is valid only while its product is below the stock cap at which machines stop
        # producing it (MacroCodec.caps).  Without it a policy can drift into crafting items the stockpile already
        # holds by the hundred or thousand - a half-second filler action that drains the stone, iron and copper the
        # rocket needs (docs/PPO.md 12).
        self.craft_cap = bool(craft_cap)
        # force_launch=True: while a rocket is ready, LAUNCH is the only valid action.  A launch ends the game, its
        # advantage is the reward minus the critic's value of the ready rocket, and a critic that is slightly too
        # high there teaches the policy to wait (docs/PPO.md 12).
        self.force_launch = bool(force_launch)
        # craft_ticks: game ticks a CRAFT decision lasts (default DUR_CRAFT, half a second).  The craft itself runs in
        # the queue as before; only the time until the next decision changes.  With the default a policy can decide
        # twenty times in the ten seconds of a WAIT or a MINE, and policies drift into doing so with crafts nobody
        # needs - 20 000 decisions are then gone after five game hours.  With DUR_BUILD (120) no decision but the few
        # RESEARCH starts is shorter than two seconds (docs/PPO.md 12).  Another timing is another MDP: the value is
        # part of the fingerprint unless it is the default.
        self.craft_ticks = int(craft_ticks)
        if self.craft_ticks < 1:
            raise ValueError(f"craft_ticks must be at least 1, got {craft_ticks}")
        if self.defence:
            optional_techs = tuple(optional_techs) + tuple(t for t in DEFENCE_TECHS if t in gd.techs)
        for stage in stages:  # the technologies that unlock the stage's items (any already in the default list add nothing)
            optional_techs = tuple(optional_techs) + tuple(
                t for item in LOGISTICS_ITEMS[stage] for t, tech in gd.techs.items() if item in tech.unlocks)
        if self.cliffs:  # the technologies that unlock the capsule's recipe; their prerequisites (and so what the capsule's recipe needs) follow
            optional_techs = tuple(optional_techs) + tuple(
                t for r in gd.recipes_producing(CLIFF_ITEM) for t, tech in gd.techs.items() if r.name in tech.unlocks)

        # ---- technologies -------------------------------------------------------------
        closure = gd.tech_closure(goal_tech)
        techs = list(closure)
        for opt in optional_techs:
            for t in gd.tech_closure(opt):
                if t not in techs:
                    techs.append(t)
        self.techs: list[str] = techs
        self.closure_techs = tuple(closure)
        tset = set(techs)

        def unlocked_by(recipe: str) -> list[str]:
            return [t for t in techs if recipe in gd.techs[t].unlocks]

        avail = {
            r.name for r in gd.recipes.values()
            if not r.hidden and r.subgroup not in _EXCLUDED_SUBGROUPS and (r.enabled or unlocked_by(r.name))
        }

        # ---- backward closure over recipes ---------------------------------------------
        science = sorted({p for t in techs for p in gd.techs[t].unit_ingredients})
        need_items: set[str] = set(science) | set(FUEL_PRIORITY) | set(START_ITEMS)
        need_items |= {i for i in POLE_PRIORITY + CHEST_PRIORITY if i in avail}
        need_items |= set(gd.recipes["rocket-part"].ingredients) | {"rocket-silo", "lab"}
        need_items |= {"boiler", "steam-engine", "offshore-pump"}
        if self.defence:
            need_items |= {i for i in DEFENCE_ITEMS if i in avail}
        self.logistics_items: tuple[str, ...] = tuple(i for stage in stages for i in LOGISTICS_ITEMS[stage])
        missing = [i for i in self.logistics_items if i not in avail]
        if missing:  # the game data has no such recipe or its technology is not in the list: say so instead of dropping it
            raise ValueError(f"logistics={logistics!r}: items {missing} cannot be made in this game (data version {gd.version})")
        need_items |= set(self.logistics_items)
        if self.cliffs:  # the capsule; the closure below adds its recipe, ingredients (explosives, grenade, barrel) and their makers
            if CLIFF_ITEM not in avail:
                raise ValueError(f"cliffs=True: {CLIFF_ITEM!r} cannot be made in this game (data version {gd.version})")
            need_items.add(CLIFF_ITEM)
        machine_types = _MACHINE_TYPES + (_TURRET_TYPES if self.defence else ())
        need_recipes: set[str] = {"rocket-part"}
        raw_names = {p for r in gd.resources.values() for p in r.products} | {"water", "wood"}
        changed = True
        while changed:
            changed = False
            for item in list(need_items):
                for r in gd.recipes_producing(item):
                    if r.name in avail and r.name not in need_recipes:
                        need_recipes.add(r.name)
                        changed = True
                        for ing in r.ingredients:
                            if ing not in need_items:
                                need_items.add(ing)
            # machines that can run the needed recipe categories / mine the needed resources
            cats = {c for r in need_recipes for c in gd.recipes[r].categories}
            for m in gd.machines.values():
                if m.proto_type not in machine_types or m.name not in avail or m.name in need_items:
                    continue
                useful = bool(set(m.crafting_categories) & cats) or m.proto_type == "mining-drill"
                if useful and m.energy_source in ("electric", "burner", "void"):
                    need_items.add(m.name)
                    changed = True
            # products of needed recipes join the vocabulary too (by-products such as heavy oil)
            for r in list(need_recipes):
                for p in gd.recipes[r].products:
                    if p not in need_items and p != "rocket-part":
                        need_items.add(p)
                        changed = True
        need_items |= {n for n in raw_names if n in gd.items and any(
            n in gd.recipes[r].ingredients for r in need_recipes) or n in MINE_TARGETS or n in RESOURCES}
        need_items.discard("rocket-part")
        need_items.discard("uranium-ore")

        def item_order(n: str):
            it = gd.items[n]
            return (it.is_fluid, n not in raw_names and n not in MINE_TARGETS, it.place_result is not None, n)

        self.items: list[str] = sorted(need_items, key=item_order)
        self.item_index = {n: i for i, n in enumerate(self.items)}
        self.science_packs = science
        self.recipes: list[str] = sorted(need_recipes)

        # ---- build kinds --------------------------------------------------------------
        kinds: list[Kind] = []

        def add(machine: str, role: str, recipe: str | None = None, resource: str | None = None):
            tag = recipe or resource
            kinds.append(Kind(len(kinds), f"{machine}:{tag}" if tag else machine, machine, role, recipe, resource))

        machines = [gd.machines[n] for n in self.items if n in gd.machines and gd.items[n].place_result == n]
        by_type = lambda t: sorted((m for m in machines if m.proto_type == t), key=lambda m: (m.crafting_speed or m.mining_speed, m.name))
        for m in by_type("mining-drill"):
            for res in RESOURCES:
                if gd.resources[res].category in m.resource_categories:
                    add(m.name, "pumpjack" if gd.resources[res].category == "basic-fluid" else "miner", resource=res)
        for m in by_type("offshore-pump"):
            add(m.name, "offshore")
        for m in by_type("boiler"):
            add(m.name, "boiler")
        for m in by_type("generator"):
            add(m.name, "generator")
        for m in by_type("lab"):
            add(m.name, "lab")
        for t in ("furnace", "assembling-machine"):
            for m in by_type(t):
                for r in self.recipes:
                    if set(gd.recipes[r].categories) & set(m.crafting_categories):
                        add(m.name, "crafter", recipe=r)
        for m in by_type("rocket-silo"):
            add(m.name, "silo", recipe=m.extra.get("fixed_recipe") or "rocket-part")
        for t in _TURRET_TYPES:  # empty unless defence (turret items are not in the vocabulary otherwise)
            for m in by_type(t):
                add(m.name, "turret")
        self.kinds: list[Kind] = kinds
        self.kind_index = {k.name: k.index for k in kinds}

        # ---- hand recipes --------------------------------------------------------------
        ccats = set(gd.character["crafting_categories"])
        self.hand: list[str] = [
            r for r in self.recipes
            if set(gd.recipes[r].categories) & ccats
            and not any(gd.items[i].is_fluid for i in list(gd.recipes[r].ingredients) + list(gd.recipes[r].products))
        ]
        self.hand_index = {r: i for i, r in enumerate(self.hand)}

        # ---- actions -------------------------------------------------------------------
        self.research_techs: list[int] = [i for i, t in enumerate(techs) if gd.techs[t].trigger is None]
        n = 0
        self.A_WAIT, self.A_WAIT_LONG = 0, 1
        n = 2
        self.mine_slice = slice(n, n + len(MINE_TARGETS)); n = self.mine_slice.stop
        self.craft_slice = slice(n, n + len(self.hand)); n = self.craft_slice.stop
        self.build_slice = slice(n, n + len(kinds)); n = self.build_slice.stop
        self.research_slice = slice(n, n + len(self.research_techs)); n = self.research_slice.stop
        self.A_LAUNCH = n
        n += 1
        # Extra actions of the job settings come AFTER launch, so that every id of the default table is the same in every variant.
        self.remove_slice = slice(n, n + (len(kinds) if self.remove else 0)); n = self.remove_slice.stop
        # CONNECT targets: every item some machine consumes (recipe ingredients, the packs of labs, fuel of burner machines, the
        # ammunition and fluids of turrets), the boilers' water, and the power network.  Order: the items' order, then POWER_TARGET.
        consumed: set[str] = set(CONNECT_ALWAYS)
        for k in kinds:
            if k.role in ("crafter", "silo"):
                consumed |= set(gd.recipes[k.recipe].ingredients)
            elif k.role == "lab":
                consumed |= set(gd.lab_inputs)
            elif k.role == "turret":
                consumed |= set(AMMO_PRIORITY) | set(TURRET_FLUID_PRIORITY)
            if gd.machines[k.machine].energy_source == "burner" or k.role == "boiler":
                consumed |= set(FUEL_PRIORITY)
        self.connect_items: tuple[str, ...] = (tuple(i for i in self.items if i in consumed) + (POWER_TARGET,)) if self.connect else ()
        self.connect_slice = slice(n, n + len(self.connect_items)); n = self.connect_slice.stop
        self.n_actions = n

        self._build_tables()

    # ------------------------------------------------------------------ numeric tables
    def _build_tables(self) -> None:
        gd, I, K, T, H = self.gd, len(self.items), len(self.kinds), len(self.techs), len(self.hand)
        ix = self.item_index
        f32 = np.float32

        self.is_fluid = np.array([gd.items[n].is_fluid for n in self.items])
        self.fuel_value = np.array([gd.items[n].fuel_value_j for n in self.items], f32)
        self.fuel_idx = np.array([ix[f] for f in FUEL_PRIORITY if f in ix], np.int64)
        self.pole_idx = np.array([ix[p] for p in POLE_PRIORITY if p in ix], np.int64)
        self.chest_idx = np.array([ix[c] for c in CHEST_PRIORITY if c in ix], np.int64)
        self.science_idx = np.array([ix[s] for s in self.science_packs], np.int64)
        self.res_item_idx = np.array([ix[r] for r in RESOURCES], np.int64)
        self.mine_item_idx = np.array([ix[r] for r in MINE_TARGETS], np.int64)
        ms, tm = gd.character["mining_speed"], gd.tree_mining_time
        secs = DUR_MINE / TICKS_PER_SECOND
        self.mine_yield = np.array(
            [math.floor(secs * ms / tm) * gd.tree_wood if r == "wood" else math.floor(secs * ms / gd.resources[r].mining_time)
             for r in MINE_TARGETS], f32)
        self.start_stock = np.zeros(I, f32)
        for n, c in START_ITEMS.items():
            self.start_stock[ix[n]] = c

        # kinds
        self.kind_in = np.zeros((K, I), f32)  # consumed per cycle
        self.kind_out = np.zeros((K, I), f32)  # produced per cycle
        self.kind_rate = np.zeros(K, f32)  # cycles per second per machine at full power
        self.kind_elec_w = np.zeros(K, f32)  # electric draw while working
        self.kind_drain_w = np.zeros(K, f32)  # electric draw while idle
        self.kind_fuel_w = np.zeros(K, f32)  # burner power while working (J/s of fuel)
        self.kind_item = np.zeros(K, np.int64)  # item consumed by BUILD
        self.kind_res = np.full(K, -1, np.int64)  # index into RESOURCES for miners/pumpjacks
        self.kind_recipe_group = np.zeros(K, np.int64)
        self.kind_mtype = np.zeros(K, np.int64)
        self.kind_is_electric = np.zeros(K, bool)
        self.kind_needs_chest = np.zeros(K, bool)
        self.kind_role: list[str] = [k.role for k in self.kinds]
        groups: dict[str, int] = {}
        mtypes: dict[str, int] = {}
        for k in self.kinds:
            m = gd.machines[k.machine]
            self.kind_item[k.index] = ix[k.machine]
            self.kind_mtype[k.index] = mtypes.setdefault(k.machine, len(mtypes))
            self.kind_recipe_group[k.index] = groups.setdefault(k.recipe or k.resource or k.machine, len(groups))
            if m.energy_source == "electric" and k.role != "generator":
                self.kind_is_electric[k.index] = True
                self.kind_elec_w[k.index] = m.energy_w
                self.kind_drain_w[k.index] = m.drain_w
            elif m.energy_source == "burner" and k.role != "boiler":
                self.kind_fuel_w[k.index] = m.energy_w
            if k.role == "crafter" or k.role == "silo":
                r = gd.recipes[k.recipe]
                self.kind_rate[k.index] = m.crafting_speed / r.time
                for n, a in r.ingredients.items():
                    self.kind_in[k.index, ix[n]] = a
                for n, a in r.products.items():
                    if n in ix:
                        self.kind_out[k.index, ix[n]] = a
            elif k.role in ("miner", "pumpjack"):
                res = gd.resources[k.resource]
                self.kind_res[k.index] = RESOURCES.index(k.resource)
                self.kind_rate[k.index] = m.mining_speed / res.mining_time
                for n, a in res.products.items():
                    self.kind_out[k.index, ix[n]] = a
                self.kind_needs_chest[k.index] = k.role == "miner"
            elif k.role == "offshore":
                self.kind_rate[k.index] = 1.0
                self.kind_out[k.index, ix["water"]] = m.extra["pumping_speed_per_s"]
        self.n_recipe_groups, self.n_mtypes = len(groups), len(mtypes)
        self.recipe_group_names = list(groups)
        self.mtype_names = list(mtypes)
        role_idx = lambda role: np.array([k.index for k in self.kinds if k.role == role], np.int64)
        self.boiler_kinds, self.generator_kinds = role_idx("boiler"), role_idx("generator")
        self.lab_kinds, self.silo_kinds, self.offshore_kinds = role_idx("lab"), role_idx("silo"), role_idx("offshore")
        self.turret_kinds = role_idx("turret")
        # pollution a machine of each kind emits per minute at full work (boilers: at full load)
        self.kind_pollution = np.array([gd.machines[k.machine].extra.get("pollution_per_min", 0.0) for k in self.kinds], f32)
        self.ammo_idx = np.array([ix[a] for a in AMMO_PRIORITY if a in ix], np.int64)
        self.repair_idx = ix.get(REPAIR_ITEM, -1)
        self.boiler_w = np.array([gd.machines[self.kinds[k].machine].energy_w for k in self.boiler_kinds], f32)
        self.generator_w = np.array([gd.machines[self.kinds[k].machine].energy_w for k in self.generator_kinds], f32)
        self.lab_speed = np.array([gd.machines[self.kinds[k].machine].crafting_speed for k in self.lab_kinds], f32)
        self.rocket_parts_required = gd.rocket_parts_required

        # recipe unlocks: a recipe is usable once ANY of its unlocking techs is done
        self.kind_enabled0 = np.ones(K, bool)
        self.kind_unlock = np.zeros((T, K), bool)
        for k in self.kinds:
            if k.recipe is not None:
                r = gd.recipes[k.recipe]
                self.kind_enabled0[k.index] = r.enabled
                for ti, t in enumerate(self.techs):
                    if k.recipe in gd.techs[t].unlocks:
                        self.kind_unlock[ti, k.index] = True
                if not r.enabled and not self.kind_unlock[:, k.index].any():
                    raise ValueError(f"kind {k.name}: recipe is never unlocked by the tech set")
        self.hand_enabled0 = np.array([gd.recipes[r].enabled for r in self.hand])
        self.hand_unlock = np.zeros((T, H), bool)
        for hi, r in enumerate(self.hand):
            for ti, t in enumerate(self.techs):
                if r in gd.techs[t].unlocks:
                    self.hand_unlock[ti, hi] = True

        # technologies
        self.tech_cost = np.array([gd.techs[t].unit_count for t in self.techs], f32)
        self.tech_time = np.array([gd.techs[t].unit_time for t in self.techs], f32)
        self.tech_packs = np.zeros((T, I), f32)
        self.tech_prereq = np.zeros((T, T), bool)  # [t, p]: p is a prerequisite of t
        self.tech_trigger_item = np.full(T, -1, np.int64)
        self.tech_trigger_count = np.zeros(T, f32)
        self.tech_lab_speed = np.zeros(T, f32)  # laboratory-speed modifier granted
        # weapon upgrades granted (defence extension); the game multiplies (1 + sum) factors:
        # gun turret damage = bullet * (1 + bullet_damage) * (1 + gun_turret_damage), rate * (1 + bullet_speed)
        self.tech_bullet_damage, self.tech_gun_turret_damage = np.zeros(T, f32), np.zeros(T, f32)
        self.tech_bullet_speed, self.tech_flame_turret_damage = np.zeros(T, f32), np.zeros(T, f32)
        self.tech_in_closure = np.array([t in self.closure_techs for t in self.techs])
        for ti, t in enumerate(self.techs):
            tech = gd.techs[t]
            for p, a in tech.unit_ingredients.items():
                self.tech_packs[ti, ix[p]] = a
            for p in tech.prerequisites:
                self.tech_prereq[ti, self.techs.index(p)] = True
            if tech.trigger is not None:
                trig = tech.trigger
                if trig["type"] == "craft-item":
                    self.tech_trigger_item[ti] = ix[trig["item"]]
                    self.tech_trigger_count[ti] = float(trig.get("count", 1))
                elif trig["type"] == "mine-entity":
                    prod = next(iter(gd.resources[trig["entities"][0] if "entities" in trig else trig["entity"]].products))
                    self.tech_trigger_item[ti] = ix[prod]
                    self.tech_trigger_count[ti] = 1.0
                else:
                    raise ValueError(f"unsupported research trigger {trig} for {t}")
            for e in tech.other_effects:
                if e["type"] == "laboratory-speed":
                    self.tech_lab_speed[ti] += float(e["modifier"])
                elif e["type"] == "turret-attack" and e.get("turret_id") == "gun-turret":
                    self.tech_gun_turret_damage[ti] += float(e["modifier"])
                elif e["type"] == "ammo-damage" and e.get("ammo_category") == "bullet":
                    self.tech_bullet_damage[ti] += float(e["modifier"])
                elif e["type"] == "gun-speed" and e.get("ammo_category") == "bullet":
                    self.tech_bullet_speed[ti] += float(e["modifier"])
                elif e["type"] == "turret-attack" and e.get("turret_id") == "flamethrower-turret":
                    self.tech_flame_turret_damage[ti] += float(e["modifier"])
        self.total_research_units = float(self.tech_cost.sum())
        self.item_value = self._item_values()
        # value of one research unit / of a whole technology, in raw-material units
        self.tech_unit_value = (self.tech_packs @ self.item_value).astype(f32)
        self.tech_value = (self.tech_cost * self.tech_unit_value).astype(f32)
        self.total_research_value = float(self.tech_value.sum())

        # hand crafting: per-item hand recipe (unique in vanilla) and DAG depth levels
        self.hand_in = np.zeros((H, I), f32)
        self.hand_out = np.zeros((H, I), f32)
        self.hand_time = np.array([gd.recipes[r].time for r in self.hand], f32)
        self.item_hand = np.full(I, -1, np.int64)  # hand recipe that makes item i (or -1)
        for hi, r in enumerate(self.hand):
            rec = gd.recipes[r]
            for n, a in rec.ingredients.items():
                self.hand_in[hi, ix[n]] = a
            for n, a in rec.products.items():
                self.hand_out[hi, ix[n]] = a
            main = ix[rec.main_product]
            if self.item_hand[main] == -1:
                self.item_hand[main] = hi
        depth = np.zeros(I, np.int64)  # longest chain from any hand product down to the item
        for _ in range(I):
            new = depth.copy()
            for hi in range(H):
                prods = np.nonzero(self.hand_out[hi])[0]
                d = depth[prods].max() + 1
                for i in np.nonzero(self.hand_in[hi])[0]:
                    new[i] = max(new[i], d)
            if (new == depth).all():
                break
            depth = new
        else:
            raise ValueError("cycle in hand-crafting graph")
        hand_items = np.nonzero((self.hand_in.sum(0) > 0) | (self.hand_out.sum(0) > 0))[0]
        self.hand_levels: list[np.ndarray] = [
            hand_items[depth[hand_items] == d] for d in range(1, int(depth.max()) + 1)
        ]
        self.hand_levels = [lv for lv in self.hand_levels if len(lv)]

        # stock caps
        placeable = np.array([gd.items[n].place_result is not None for n in self.items])
        raw = np.array([(n in MINE_TARGETS) or (n in RESOURCES) for n in self.items])
        pole = np.array([n in POLE_PRIORITY for n in self.items])
        base = np.where(self.is_fluid, CAP_FLUID, np.where(raw, CAP_RAW, np.where(pole, CAP_POLE, np.where(placeable, CAP_PLACEABLE, CAP_SOLID))))
        static = 2.0 * np.maximum(self.kind_in.max(0), self.hand_in.max(0) if H else 0)
        self.cap_base = np.maximum(base, static).astype(f32)
        self.kind_cons_rate = (self.kind_rate[:, None] * self.kind_in).astype(f32)  # [K, I] per machine per second

        # The bill of a cell (docs/MACRO_SPEC.md section 10.3): what one BUILD of the kind puts into the world, without the electric
        # poles (RawObs.pole_need, a state of the map).  Static, always built (the simulator returns it on a REMOVE); the BUILD mask reads it
        # only under ``bill``.  A MINIMUM bill, one piece per port (the cell solvers may use more): the machine; for crafters and the silo one
        # inserter per solid ingredient and one per solid product (the fuel of a burner crafter rides in the ingredient chest and on the
        # ingredient inserter: a mixed chest, bill v2); one depot chest for the ingredients (and fuel) and one for the products; for a lab and a
        # turret one inserter and one chest; for a miner the chest it drops into.  Fluid ports (pipes) belong to the fluid solvers and are not in it.
        # The default spec does not depend on the bill's items (review 2, "should fix"): a game whose data lacks one of them only refuses the settings that
        # use the table (bill, remove, CONNECT); the other specs get a table of the machine items alone and no waivable part.
        bill_ok = True
        try:
            _check_bill_items(gd)
            for role, name in BILL_ITEMS.items():
                if name not in ix:
                    raise ValueError(f"bill: item {name!r} ({role}) is not in the vocabulary of this game (data version {gd.version})")
        except ValueError:
            if self.bill or self.remove or self.connect:
                raise
            bill_ok = False
        self.hand_final_items = hand_items[depth[hand_items] == 0]  # hand-craftable and used in no hand recipe: the first level of a bill plan
        self.kind_bill = np.zeros((K, I), f32)
        for k in self.kinds:
            n_in = int(((self.kind_in[k.index] > 0) & ~self.is_fluid).sum())
            n_out = int(((self.kind_out[k.index] > 0) & ~self.is_fluid).sum())
            ins = chests = 0
            if k.role in ("crafter", "silo"):
                ins = n_in + n_out
                chests = int(n_in > 0) + int(n_out > 0)
            elif k.role in ("lab", "turret"):
                ins, chests = 1, 1
            elif self.kind_needs_chest[k.index]:
                chests = 1
            self.kind_bill[k.index, self.kind_item[k.index]] += 1.0
            if bill_ok:
                self.kind_bill[k.index, ix[BILL_ITEMS["inserter"]]] += ins
                self.kind_bill[k.index, ix[BILL_ITEMS["chest"]]] += chests
        self.kind_removable = np.array([k.role != "silo" for k in self.kinds], bool)  # a REMOVE of the rocket silo is never offered
        # bill v2: the parts of a bill that are not required while nothing can make them (MacroCodec.bill_need): the inserter and the chest, the two
        # roles the design names for a cell's ports.  The machine and the poles stay required: the kind's own unlock and the site decide those.
        self.bill_waivable = np.zeros(I, bool)
        if bill_ok:
            self.bill_waivable[[ix[BILL_ITEMS["inserter"]], ix[BILL_ITEMS["chest"]]]] = True
        self.bill_covered = np.zeros(I, bool)  # the items a bill plan can see: the levels of the hand planner and the final-product level
        for lv in [self.hand_final_items] + self.hand_levels:
            self.bill_covered[lv] = True
        # bill v3 (docs/MACRO_SPEC.md 10.3), all read from the data.  (1) The chest role: any item that places a container prototype (and that the
        # hand planner sees) fills it, cheapest first (the raw units of its hand recipe); the design's wooden chest stays the item that is crafted
        # for it and the one a REMOVE returns.  (2) The bootstrap table [K, W]: W = the waivable items in item order; a kind is a bootstrap kind of a
        # part when it makes (``kind_out``) a raw material of the part, an item of its hand-recipe closure that no hand recipe makes (the iron and
        # copper plates of the inserter; for the chest role the closures of every container item count, and the iron chest is made of iron plates): such a cell is how that supply starts, so it is built with what the stock and the planner can cover.
        self.bill_wcols = np.nonzero(self.bill_waivable)[0]
        self.bill_w_chest = np.array([self.items[i] == BILL_ITEMS["chest"] for i in self.bill_wcols], bool)
        cost: dict[int, float] = {}

        def hand_cost(i: int) -> float:
            if i not in cost:
                h = self.item_hand[i]
                cost[i] = 1.0 if h < 0 else float((self.hand_in[h] * np.array([hand_cost(j) if self.hand_in[h, j] > 0 else 0.0 for j in range(I)])).sum()
                                                  / max(float(self.hand_out[h, i]), 1.0))
            return cost[i]

        def leaves(i: int, seen: set) -> set:
            h = self.item_hand[i]
            if h < 0:
                return {i}
            return set().union(*(leaves(j, seen) for j in np.nonzero(self.hand_in[h])[0])) if self.hand_in[h].any() else {i}

        cont = [i for i in range(I) if bill_ok and self.bill_covered[i] and gd.items[self.items[i]].place_result in gd.containers]
        self.bill_containers = np.array(sorted(cont, key=lambda i: (hand_cost(i), i)), np.int64)
        self.bill_bootstrap = np.zeros((K, len(self.bill_wcols)), bool)
        # bill v4: bill_supply[k, w, j]: a standing cell of kind j makes (kind_out) a raw material that the bootstrap part w of kind k lacks.  While one
        # stands, the part is charged in full: the cell is no longer how that supply starts (MacroCodec.bill_counts)
        self.bill_supply = np.zeros((K, len(self.bill_wcols), K), bool)
        # bill v5: the kinds that run on the electric network (the game data's energy source), whose standing cell supplies only while the network has power
        self.bill_electric = np.array([gd.machines[k.machine].energy_source == "electric" for k in self.kinds], bool)
        for w, i in enumerate(self.bill_wcols):
            roots = set().union(*(leaves(int(j), set()) for j in ([i] if not self.bill_w_chest[w] else self.bill_containers)))  # (the chest role: every container item)
            for k in self.kinds:
                lacked = roots & set(np.nonzero(self.kind_out[k.index] > 0)[0].tolist())
                self.bill_bootstrap[k.index, w] = bool(lacked) and self.kind_bill[k.index, i] > 0
                if self.bill_bootstrap[k.index, w]:
                    for j in self.kinds:
                        self.bill_supply[k.index, w, j.index] = bool(lacked & set(np.nonzero(self.kind_out[j.index] > 0)[0].tolist()))
        # the mover item of a CONNECT target: belts for solids, pipes for fluids, poles for the power network
        self.connect_mover = np.array([ix[BILL_ITEMS["pole"]] if n == POWER_TARGET else ix[BILL_ITEMS["pipe"] if self.is_fluid[ix[n]] else BILL_ITEMS["belt"]]
                                       for n in self.connect_items], np.int64)
        # the planner of a bill only sees the items of its levels: everything a bill or a CONNECT run takes must be one of them
        seen_by_plan = np.nonzero(self.kind_bill.sum(0) > 0)[0].tolist() + self.connect_mover.tolist()
        blind = [self.items[i] for i in seen_by_plan if not self.bill_covered[i]]
        if blind and bill_ok:
            raise ValueError(f"bill: items {blind} appear in no hand recipe, so the hand planner cannot plan a bill that holds them")

    def _item_values(self, time_cost: float = 0.05) -> np.ndarray:
        """Raw-material value of every item: ore, coal, stone and wood count 1, crude oil 0.1 per
        unit, water 0; a product costs its ingredients plus ``time_cost`` per second of crafting,
        split evenly over the products of the recipe; the cheapest recipe wins.  (The same idea as
        the game's own lualib/production-score.lua.)  Used to weight research progress."""
        gd = self.gd
        value = {n: 1.0 for n in ("iron-ore", "copper-ore", "coal", "stone", "wood")}
        value["crude-oil"], value["water"] = 0.1, 0.0
        recipes = [gd.recipes[r] for r in self.recipes if r != "rocket-part"]
        for _ in range(len(recipes) + 2):
            changed = False
            for r in recipes:
                if not all(i in value for i in r.ingredients):
                    continue
                cost = sum(value[i] * a for i, a in r.ingredients.items()) + time_cost * r.time
                for prod, amount in r.products.items():
                    cand = cost / len(r.products) / amount
                    if cand < value.get(prod, float("inf")) - 1e-9:
                        value[prod] = cand
                        changed = True
            if not changed:
                break
        missing = [n for n in self.items if n not in value]
        if missing:
            raise ValueError(f"no value could be derived for {missing}")
        return np.array([value[n] for n in self.items], np.float32)

    # ------------------------------------------------------------------ helpers
    @property
    def n_items(self) -> int:
        return len(self.items)

    @property
    def n_kinds(self) -> int:
        return len(self.kinds)

    @property
    def n_techs(self) -> int:
        return len(self.techs)

    @property
    def n_hand(self) -> int:
        return len(self.hand)

    def action_duration(self, a: int) -> int:
        if a == self.A_WAIT:
            return DUR_WAIT
        if a == self.A_WAIT_LONG:
            return DUR_WAIT_LONG
        if self.mine_slice.start <= a < self.mine_slice.stop:
            return DUR_MINE
        if self.craft_slice.start <= a < self.craft_slice.stop:
            return self.craft_ticks
        if self.build_slice.start <= a < self.build_slice.stop:
            return DUR_ISSUE if self.builder_jobs else DUR_BUILD
        if self.research_slice.start <= a < self.research_slice.stop:
            return DUR_RESEARCH
        if self.remove_slice.start <= a < self.remove_slice.stop or self.connect_slice.start <= a < self.connect_slice.stop:
            return DUR_ISSUE if self.builder_jobs else DUR_BUILD  # empty slices when the settings are off (never reached then)
        return DUR_LAUNCH

    @cached_property
    def action_durations(self) -> np.ndarray:
        return np.array([self.action_duration(a) for a in range(self.n_actions)], np.int64)

    def decode_action(self, a: int) -> tuple[str, str | None]:
        """-> (verb, argument name)."""
        a = int(a)
        if a == self.A_WAIT:
            return "wait", None
        if a == self.A_WAIT_LONG:
            return "wait_long", None
        if self.mine_slice.start <= a < self.mine_slice.stop:
            return "mine", MINE_TARGETS[a - self.mine_slice.start]
        if self.craft_slice.start <= a < self.craft_slice.stop:
            return "craft", self.hand[a - self.craft_slice.start]
        if self.build_slice.start <= a < self.build_slice.stop:
            return "build", self.kinds[a - self.build_slice.start].name
        if self.research_slice.start <= a < self.research_slice.stop:
            return "research", self.techs[self.research_techs[a - self.research_slice.start]]
        if a == self.A_LAUNCH:
            return "launch", None
        if self.remove_slice.start <= a < self.remove_slice.stop:
            return "remove", self.kinds[a - self.remove_slice.start].name
        if self.connect_slice.start <= a < self.connect_slice.stop:
            return "connect", self.connect_items[a - self.connect_slice.start]
        raise IndexError(a)

    def encode_action(self, verb: str, arg: str | None = None) -> int:
        if verb == "wait":
            return self.A_WAIT
        if verb == "wait_long":
            return self.A_WAIT_LONG
        if verb == "mine":
            return self.mine_slice.start + MINE_TARGETS.index(arg)
        if verb == "craft":
            return self.craft_slice.start + self.hand_index[arg]
        if verb == "build":
            return self.build_slice.start + self.kind_index[arg]
        if verb == "research":
            return self.research_slice.start + self.research_techs.index(self.techs.index(arg))
        if verb == "launch":
            return self.A_LAUNCH
        if verb == "remove" and self.remove:
            return self.remove_slice.start + self.kind_index[arg]
        if verb == "connect" and self.connect:
            return self.connect_slice.start + self.connect_items.index(arg)
        raise ValueError(verb)

    def describe_action(self, a: int) -> str:
        verb, arg = self.decode_action(a)
        return verb if arg is None else f"{verb}({arg})"

    def to_json(self) -> dict:
        """Everything the bridge mod needs to act as the executor (sent on reset)."""
        gd = self.gd
        sparse = lambda row: {self.items[i]: float(row[i]) for i in np.nonzero(row)[0]}
        out = {
            "version": gd.version,
            "items": [{"name": n, "fluid": bool(self.is_fluid[i]), "cap_base": float(self.cap_base[i])} for i, n in enumerate(self.items)],
            "kinds": [
                {"name": k.name, "machine": k.machine, "role": k.role, "recipe": k.recipe, "resource": k.resource,
                 "rate": float(self.kind_rate[k.index]), "in": sparse(self.kind_in[k.index]),
                 "electric": bool(self.kind_is_electric[k.index]), "needs_chest": bool(self.kind_needs_chest[k.index])}
                for k in self.kinds
            ],
            "hand": list(self.hand),
            "techs": list(self.techs),
            "mine_targets": list(MINE_TARGETS),
            "mine_yield": [float(x) for x in self.mine_yield],
            "resources": list(RESOURCES),
            "fuel_priority": [f for f in FUEL_PRIORITY if f in self.item_index],
            "pole_priority": [p for p in POLE_PRIORITY if p in self.item_index],
            "chest_priority": [c for c in CHEST_PRIORITY if c in self.item_index],
            "science_packs": list(self.science_packs),
            "start_items": dict(START_ITEMS),
            "cap_seconds": CAP_SECONDS,
            "craft_queue_max": CRAFT_QUEUE_MAX,
            "rocket_parts_required": self.rocket_parts_required,
            "defence": self.defence,
            "research_switch": self.research_switch,
            "logistics": self.logistics,
            "force_research": self.force_research,
            "craft_cap": self.craft_cap,
            "force_launch": self.force_launch,
            "ammo_priority": [a for a in AMMO_PRIORITY if a in self.item_index],
            "turret_fluid_priority": [f for f in TURRET_FLUID_PRIORITY if f in self.item_index],
            "repair_item": REPAIR_ITEM if REPAIR_ITEM in self.item_index else None,
        }
        if self.craft_ticks != DUR_CRAFT:  # likewise (the mod does not read it; the record of the timing)
            out["craft_ticks"] = self.craft_ticks
        # the keys of the job settings only when set, so that the JSON of every spec without them is byte-identical to what it was
        for name in JOB_SETTINGS:
            if getattr(self, name):
                out[name] = True
        if self.connect:
            out["connect_items"] = list(self.connect_items)
        if self.bill:
            out["bill_items"] = dict(BILL_ITEMS)
            out["kind_bill"] = [sparse(self.kind_bill[k.index]) for k in self.kinds]
        return out

    @cached_property
    def fingerprint(self) -> str:
        parts = {"items": self.items, "kinds": [k.name for k in self.kinds], "hand": self.hand,
                 "techs": self.techs, "n_actions": self.n_actions, "version": self.gd.version}
        if self.research_switch:  # same vocabularies, another MDP (only then: the other fingerprints stay what they were)
            parts["research_switch"] = True
        if self.logistics:  # likewise; the stage's own vocabulary is in the lists above, the variant's semantics only here
            parts["logistics"] = f"{self.logistics}/{LOGISTICS_LAYOUT}"  # the layout version: see LOGISTICS_LAYOUT
            if self.connect:  # CONNECT(target) actions (their number is in n_actions; the semantics only here)
                parts["logistics"] += f"+connect/{CONNECT_LAYOUT}"
        for name, version in JOB_SETTINGS.items():  # each job setting under its own key, only when set (versions: see JOB_SETTINGS)
            if getattr(self, name):
                parts[name] = f"v{version}"
        if self.force_research:  # likewise: another mask
            parts["force_research"] = True
        if self.craft_cap:
            parts["craft_cap"] = True
        if self.force_launch:
            parts["force_launch"] = True
        if self.craft_ticks != DUR_CRAFT:  # another timing of the same actions
            parts["craft_ticks"] = self.craft_ticks
        blob = json.dumps(parts, sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()[:12]

    def summary(self) -> str:
        variant = (" +defence" if self.defence else "") + (" +research-switch" if self.research_switch else "") \
            + (f" +logistics-{self.logistics}" if self.logistics else "") \
            + "".join(f" +{name.replace('_', '-')}" for name in JOB_SETTINGS if getattr(self, name)) \
            + (" +force-research" if self.force_research else "") + (" +craft-cap" if self.craft_cap else "") \
            + (" +force-launch" if self.force_launch else "") \
            + (f" craft-ticks={self.craft_ticks}" if self.craft_ticks != DUR_CRAFT else "")
        return (f"MacroSpec[{self.gd.version}{variant}] items={self.n_items} kinds={self.n_kinds} hand={self.n_hand} "
                f"techs={self.n_techs} (researchable {len(self.research_techs)}) actions={self.n_actions} "
                f"fingerprint={self.fingerprint}")


class MacroCodec:
    """Masking, observation encoding, reward shaping and shared mechanics on torch tensors."""

    RATE_TAU = 60.0  # seconds, EMA time constant of the production-rate features

    def __init__(self, spec: MacroSpec, device: torch.device | str = "cpu", reward: RewardConfig | None = None):
        self.spec, self.device, self.rw = spec, torch.device(device), reward or RewardConfig()
        self.cur_action_cost = float(self.rw.action_cost)  # action_cost now (moved by set_progress)
        t = lambda a, dtype=None: torch.as_tensor(np.asarray(a), device=self.device, dtype=dtype)
        s = spec
        self.kind_in, self.kind_out, self.kind_rate = t(s.kind_in), t(s.kind_out), t(s.kind_rate)
        self.kind_cons_rate = t(s.kind_cons_rate)
        self.kind_item = t(s.kind_item)
        self.kind_is_electric, self.kind_needs_chest = t(s.kind_is_electric), t(s.kind_needs_chest)
        self.kind_enabled0, self.kind_unlock = t(s.kind_enabled0), t(s.kind_unlock, torch.float32)
        self.hand_enabled0, self.hand_unlock = t(s.hand_enabled0), t(s.hand_unlock, torch.float32)
        self.hand_in, self.hand_out, self.hand_time = t(s.hand_in), t(s.hand_out), t(s.hand_time)
        self.item_hand = t(s.item_hand)
        self.hand_levels = [t(lv) for lv in s.hand_levels]
        self.tech_cost, self.tech_prereq = t(s.tech_cost), t(s.tech_prereq, torch.float32)
        self.tech_packs = t(s.tech_packs)
        self.tech_value = t(s.tech_value)
        self.tech_in_closure = t(s.tech_in_closure)
        self.research_techs = t(np.array(s.research_techs, np.int64))
        self.pole_idx, self.chest_idx = t(s.pole_idx), t(s.chest_idx)
        self.cap_base = t(s.cap_base)
        self.kind_recipe_group, self.kind_mtype = t(s.kind_recipe_group), t(s.kind_mtype)
        self.silo_kinds, self.lab_kinds = t(s.silo_kinds), t(s.lab_kinds)
        # MacroSpec(builder_jobs=True, builder_kinds=True): the new builder kinds (cells of the builder outside the entry furnace tier) and the steam engines
        walks, entry = builder_kind_flags(s) if (s.builder_jobs and s.builder_kinds) else (np.zeros(s.n_kinds, bool), np.zeros(s.n_kinds, bool))
        self.builder_new = t(np.nonzero(walks & ~entry)[0].astype(np.int64))
        self.engine_kinds = t(np.asarray(s.generator_kinds, np.int64))
        self.mine_item_idx = t(s.mine_item_idx)
        self.action_ticks = t(s.action_durations)
        # per-item: hand yield of its own recipe, and that recipe's ingredient row
        H, I = s.n_hand, s.n_items
        ih = s.item_hand
        self.item_yield = t(np.array([s.hand_out[ih[i], i] if ih[i] >= 0 else 1.0 for i in range(I)], np.float32))
        self.item_time = t(np.array([s.hand_time[ih[i]] if ih[i] >= 0 else 0.0 for i in range(I)], np.float32))
        self.item_ing = t(np.stack([s.hand_in[ih[i]] if ih[i] >= 0 else np.zeros(I, np.float32) for i in range(I)]))
        self.obs_dim = 3 * I + 4 * s.n_kinds + 3 * s.n_techs + 22 + (4 if s.defence else 0) + (s.n_techs if s.research_switch else 0)
        self.logistics_dim = (len(IDLE_CAUSES) * s.n_kinds + s.n_items + s.n_kinds + len(RESOURCES) + 1 + 2 + len(SKILL_RECORD) * s.n_kinds + 3) if s.logistics else 0
        self.obs_dim += self.logistics_dim
        # job settings (docs/MACRO_SPEC.md section 10): the bill table, the levels of its plan, CONNECT's movers, the removable kinds
        self.kind_bill, self.kind_removable = t(s.kind_bill), t(s.kind_removable)
        self.bill_levels = ([t(s.hand_final_items)] if len(s.hand_final_items) else []) + self.hand_levels
        self.connect_mover = t(s.connect_mover, torch.long)
        self.bill_pole = int(s.item_index.get(BILL_ITEMS["pole"], 0))  # (a game without the item has no bill that uses it: see MacroSpec)
        self.bill_waivable = t(s.bill_waivable, torch.bool)
        self.bill_wcols, self.bill_containers = t(s.bill_wcols, torch.long), t(s.bill_containers, torch.long)  # (bill v3)
        self.bill_w_chest, self.bill_bootstrap = t(s.bill_w_chest, torch.bool), t(s.bill_bootstrap, torch.bool)
        self.bill_supply = t(s.bill_supply, torch.bool)
        self.bill_electric = t(s.bill_electric, torch.bool)
        self.bill_boot_kinds = t(np.nonzero(s.bill_bootstrap.any(1))[0], torch.long)
        self._counts_memo = None  # bill_counts of the last inputs (a pure function of them), so that one step plans the waiver once
        W = len(s.bill_wcols)
        top = [int(s.kind_bill[s.bill_bootstrap[:, w], s.bill_wcols[w]].max()) if s.bill_bootstrap[:, w].any() else 0 for w in range(W)]
        self.bill_grid = (torch.cartesian_prod(*[torch.arange(n + 1) for n in top]).reshape(-1, W).to(self.device) if W else torch.zeros(1, 0, dtype=torch.long, device=self.device))
        base = max(top, default=0) + 1  # a candidate's rank: the larger count of the earlier part first (the inserter), packed into one integer
        self.bill_rank = (self.bill_grid.long() * (base ** torch.arange(W - 1, -1, -1, device=self.device))).sum(1)
        self.pending_slices = (s.build_slice, s.remove_slice, s.connect_slice)
        self.jobs_dim = (2 + sum(sl.stop - sl.start for sl in self.pending_slices) + 1) if s.builder_jobs else 0
        self.obs_dim += self.jobs_dim

    def blank_raw(self, batch: int = 1) -> RawObs:
        """A RawObs for the very first tick of an episode (freeplay start inventory, nothing built)."""
        s, d = self.spec, self.device
        z = lambda *shape: torch.zeros(batch, *shape, device=d)
        zb = lambda *shape: torch.zeros(batch, *shape, dtype=torch.bool, device=d)
        stock = torch.as_tensor(s.start_stock, device=d).repeat(batch, 1)
        return RawObs(
            t=z(), stock=stock, produced=z(s.n_items), consumed=z(s.n_items), machines=z(s.n_kinds), working=z(s.n_kinds),
            tech_done=zb(s.n_techs), research_cur=torch.full((batch,), -1, dtype=torch.long, device=d), research_frac=z(),
            tech_progress=z(s.n_techs),
            queue_len=torch.zeros(batch, dtype=torch.long, device=d), queue_time=z(), power_cap=z(), power_demand=z(),
            power_sat=torch.ones(batch, device=d), ore=z(len(RESOURCES)), spots_free=z(len(RESOURCES)),
            mine_ok=torch.ones(batch, len(MINE_TARGETS), dtype=torch.bool, device=d),
            site_ok=torch.ones(batch, s.n_kinds, dtype=torch.bool, device=d), pole_need=z(s.n_kinds),
            rocket_parts=z(), rocket_ready=zb(), launched=zb(),
            evolution=z(), kills=z(), losses=z(),
            idle_cause=z(s.n_kinds, len(IDLE_CAUSES)), flow_eta=z(s.n_items), site_dist=z(s.n_kinds), ore_dist=z(len(RESOURCES)),
            water_dist=z(), base_extent=z(2), skill_record=z(s.n_kinds, len(SKILL_RECORD)), builder_busy=z(), link_tiles=z(),
            entities_per_pack=z(),
            pending_job=torch.full((batch,), PENDING_NONE, dtype=torch.long, device=d),
            connect_ok=zb(len(s.connect_items)), connect_need=z(len(s.connect_items)),
        )

    # ------------------------------------------------------------------ unlock state
    def kinds_unlocked(self, tech_done: torch.Tensor) -> torch.Tensor:
        return self.kind_enabled0 | ((tech_done.float() @ self.kind_unlock) > 0)

    def hand_unlocked(self, tech_done: torch.Tensor) -> torch.Tensor:
        return self.hand_enabled0 | ((tech_done.float() @ self.hand_unlock) > 0)

    def tech_available(self, tech_done: torch.Tensor) -> torch.Tensor:
        """[B, T] bool: not done and all prerequisites done."""
        missing = (~tech_done).float() @ self.tech_prereq.T  # number of unmet prerequisites
        return (~tech_done) & (missing == 0)

    # ------------------------------------------------------------------ stock caps
    def caps(self, machines: torch.Tensor) -> torch.Tensor:
        """[B, I] stock level above which machine output of an item stays in the machine."""
        dyn = CAP_SECONDS * (machines.float() @ self.kind_cons_rate)
        if self.spec.caps_off:  # MacroSpec(caps_off=True): output never stays in a machine for want of room (docs/MACRO_SPEC.md 10.7)
            return torch.full_like(dyn, CAPS_OFF)
        return torch.maximum(self.cap_base.expand_as(dyn), dyn)

    # ------------------------------------------------------------------ hand crafting
    def hand_plan(self, stock: torch.Tensor, need: torch.Tensor, hand_ok: torch.Tensor, want_flows: bool = True, levels=None):
        """Resolve hand crafts the way the game does: use what is in the inventory first,
        craft missing intermediates (recursively) from what is left.

        stock [B, I]; need [B, X, I] direct ingredient needs of X candidate crafts per env
        (candidates are evaluated independently); hand_ok [B, H] unlocked hand recipes.
        ``levels`` (default: the hand-recipe levels) lets a caller prepend a level for items that no hand recipe uses (the bill plan).
        Returns (feasible [B, X], consume [B, X, I], extra [B, X, I], seconds [B, X]) where
        ``consume`` is what leaves the stockpile immediately, ``extra`` are surplus
        intermediates that come back when the craft completes (e.g. the 4th copper cable).
        """
        B, X, I = need.shape
        need = need.clone()
        avail = stock.unsqueeze(1).expand(B, X, I)
        item_ok = torch.zeros(B, I, dtype=torch.bool, device=stock.device)
        has = self.item_hand >= 0
        item_ok[:, has] = hand_ok[:, self.item_hand[has]]
        feasible = torch.ones(B, X, dtype=torch.bool, device=stock.device)
        seconds = torch.zeros(B, X, device=stock.device)
        consume = torch.zeros(B, X, I, device=stock.device) if want_flows else None
        extra = torch.zeros(B, X, I, device=stock.device) if want_flows else None
        # depth-0 items are final products only; walk down the DAG level by level
        for lv in (self.hand_levels if levels is None else levels):
            n = need[:, :, lv]
            use = torch.minimum(n, avail[:, :, lv])
            deficit = n - use
            can = item_ok[:, lv].unsqueeze(1)
            crafts = torch.where(can, torch.ceil(deficit / self.item_yield[lv] - 1e-6), torch.zeros_like(deficit))
            feasible &= ((deficit <= 1e-6) | can).all(-1)
            need = need + crafts @ self.item_ing[lv]
            seconds = seconds + (crafts * self.item_time[lv]).sum(-1)
            if want_flows:
                consume[:, :, lv] = use
                extra[:, :, lv] = crafts * self.item_yield[lv] - torch.where(can, deficit, torch.zeros_like(deficit))
        return feasible, consume, extra, seconds

    def craft_feasible(self, stock: torch.Tensor, tech_done: torch.Tensor) -> torch.Tensor:
        """[B, H] bool: can each hand recipe be queued right now (exactly as the game decides)."""
        hand_ok = self.hand_unlocked(tech_done)
        B = stock.shape[0]
        need = self.hand_in.unsqueeze(0).expand(B, -1, -1)
        feasible, _, _, _ = self.hand_plan(stock, need, hand_ok, want_flows=False)
        return feasible & hand_ok

    def craft_execute(self, stock: torch.Tensor, tech_done: torch.Tensor, h: torch.Tensor):
        """Plan one craft of hand recipe ``h`` [B]. -> (ok [B], consume [B, I], gain [B, I], seconds [B]).
        ``gain`` = product of the recipe plus surplus intermediates, delivered on completion."""
        hand_ok = self.hand_unlocked(tech_done)
        need = self.hand_in[h].unsqueeze(1)
        ok, consume, extra, seconds = self.hand_plan(stock, need, hand_ok)
        ok = ok[:, 0] & hand_ok.gather(1, h.unsqueeze(1))[:, 0]
        gain = extra[:, 0] + self.hand_out[h]
        return ok, consume[:, 0], gain, seconds[:, 0] + self.hand_time[h]

    # ------------------------------------------------------------------ bill of a cell (MacroSpec(bill=True), docs/MACRO_SPEC.md 10.3)
    def _bill_plan(self, stock: torch.Tensor, tech_done: torch.Tensor, need: torch.Tensor, want_flows: bool):
        """The hand planner on a bill: ``need`` [B, X, I] is what each of X candidate builds takes (only items of ``MacroSpec.bill_covered``, a
        table that is checked at construction).  -> (feasible [B, X], consume, extra, seconds) as :meth:`hand_plan`."""
        return self.hand_plan(stock, need, self.hand_unlocked(tech_done), want_flows, levels=self.bill_levels)

    def bill_unobtainable(self, tech_done: torch.Tensor) -> torch.Tensor:
        """[B, I] bool: the parts of a bill that cannot be obtained yet (bill v2): the inserter and the chest (``MacroSpec.bill_waivable``) while no
        unlocked hand recipe makes them.  Rule (1) of :meth:`bill_counts` reads it: such a part is required only up to what the stock holds."""
        makes = (self.hand_unlocked(tech_done).float() @ (self.hand_out > 0).float()) > 0  # [B, I]: an unlocked hand recipe makes the item
        return self.bill_waivable.unsqueeze(0) & ~makes

    def _counts_need(self, stock: torch.Tensor, kinds: torch.Tensor, counts: torch.Tensor, pole: torch.Tensor | None = None) -> torch.Tensor:
        """[B, X, I]: what X candidate builds take, candidate x being a build of ``kinds[x]`` that is charged ``counts[:, x]`` [B, W] of the waivable
        parts and ``pole[:, x]`` [B] electric poles (never waived).  The machine and the other items of the bill in full; the chest role from the
        containers the stock holds, cheapest first, and the rest as the design's chest item (the one the planner crafts)."""
        B, X = counts.shape[0], kinds.shape[0]
        need = self.kind_bill[kinds].unsqueeze(0).repeat(B, 1, 1)
        if pole is not None:
            need[:, :, self.bill_pole] += pole.clamp(min=0)
        if self.bill_wcols.numel() == 0:
            return need
        need[:, :, self.bill_wcols] = counts
        n = (counts * self.bill_w_chest).sum(-1)  # [B, X] the chests of the candidate (only one waivable part is the chest role)
        need[:, :, self.bill_wcols[self.bill_w_chest]] = 0.0
        held = stock.floor().clamp(min=0)[:, self.bill_containers]  # [B, Cn], cheapest first
        take = torch.minimum(held.unsqueeze(1), (n.unsqueeze(2) - (held.cumsum(1) - held).unsqueeze(1)).clamp(min=0))  # [B, X, Cn]
        need[:, :, self.bill_containers] += take
        need[:, :, self.bill_wcols[self.bill_w_chest]] += (n - take.sum(2)).unsqueeze(2)
        return need

    def bill_counts(self, stock: torch.Tensor, tech_done: torch.Tensor, *, machines: torch.Tensor, pole_need: torch.Tensor, power_sat: torch.Tensor) -> torch.Tensor:
        """[B, K, W]: how many of each waivable part (``MacroSpec.bill_wcols``: the inserter and the chest) a BUILD of every kind is charged: THE
        waiver rule (bill v4) that the mask, :meth:`build_execute` and :meth:`bill_waived` (hence a REMOVE's refund) all read, on the same four
        inputs: the stock, the technologies, the standing machines [B, K] (``RawObs.machines``) and the poles the next placement takes
        (``RawObs.pole_need``, which the bill adds and never waives).  The bill, less (1) a part that no unlocked hand recipe makes
        (:meth:`bill_unobtainable`): at most what the stock holds, for the chest role what the containers in it hold; (2) a bootstrap part of a bootstrap
        kind (``MacroSpec.bill_bootstrap``: a cell that makes a raw material of the part's own recipe, the plate furnaces), ONLY WHILE NO STANDING CELL
        MAKES THAT RAW MATERIAL (``MacroSpec.bill_supply``): the largest counts of its bootstrap parts, up to (1), that the hand planner covers together
        with the rest of the bill INCLUDING the poles, chosen jointly (every combination in one planner call), the larger count of the earlier part
        first (so a BUILD is legal exactly when some choice is covered, and more stock never makes a legal BUILD illegal); (3) everything else is charged
        in full.  A pure function of its inputs; the last result is kept (the simulator asks twice in a step, for the plan and for the waiver)."""
        key = (stock, tech_done, machines, pole_need, power_sat)
        memo = self._counts_memo  # (torch.equal below is a host sync on CUDA; the compare is cheap next to the planner it saves)
        if memo is not None and all(x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y) for x, y in zip(memo[0], key)):
            return memo[1].clone()
        out = self._bill_counts(*key)
        self._counts_memo = (tuple(x.detach().clone() for x in key), out)
        return out.clone()

    def _bill_counts(self, stock: torch.Tensor, tech_done: torch.Tensor, machines: torch.Tensor, pole_need: torch.Tensor, power_sat: torch.Tensor) -> torch.Tensor:
        full = self.kind_bill[:, self.bill_wcols]  # [K, W]
        B, K, W = stock.shape[0], full.shape[0], full.shape[1]
        if W == 0:
            return torch.zeros(B, K, 0, device=stock.device)
        unob = self.bill_unobtainable(tech_done)[:, self.bill_wcols]  # [B, W]
        held = stock.floor().clamp(min=0)
        have = held[:, self.bill_wcols].clone()
        if self.bill_containers.numel():
            have[:, self.bill_w_chest] = held[:, self.bill_containers].sum(1, keepdim=True)  # any container item fills the chest role
        counts = torch.minimum(full.unsqueeze(0), torch.where(unob, have, torch.full_like(have, float("inf"))).unsqueeze(1))  # [B, K, W]
        kb = self.bill_boot_kinds
        if kb.numel():  # the bootstrap parts of a kind are chosen JOINTLY (a part's count depends on the others and on the poles)
            Ks, G = kb.shape[0], self.bill_grid.shape[0]
            supply = self.bill_supply[kb].reshape(Ks * W, K).float()  # [Ks*W, K]
            works = (machines.clamp(min=0) > 0) & (~self.bill_electric.unsqueeze(0) | (power_sat > 0).unsqueeze(1))  # [B, K] a cell that can work: an electric one needs power
            supplied = (works.float() @ supply.T > 0).reshape(B, Ks, W)  # a working cell makes the part's raw material
            dark = (power_sat <= 0).unsqueeze(1) & self.bill_electric[kb].unsqueeze(0)  # [B, Ks] no power: an electric kind cannot restart the supply (a pole and an engine need plates), only a burner one can: it is not waived
            boot = self.bill_bootstrap[kb].unsqueeze(0) & ~supplied & ~dark.unsqueeze(2)  # [B, Ks, W] the parts that may be waived now
            cap = counts[:, kb]  # [B, Ks, W] the most each part may be charged (rule 1)
            cand = torch.where(boot.unsqueeze(2), self.bill_grid.to(stock.dtype).view(1, 1, G, W), cap.unsqueeze(2))  # [B, Ks, G, W]
            valid = (cand <= cap.unsqueeze(2)).all(-1)
            pole = pole_need[:, kb].repeat_interleave(G, dim=1)  # [B, Ks*G]
            ok = self._bill_plan(stock, tech_done, self._counts_need(stock, kb.repeat_interleave(G), cand.reshape(B, -1, W), pole), False)[0]
            ok = ok.reshape(B, -1, G) & valid
            best = torch.where(ok, self.bill_rank.view(1, 1, G), torch.full_like(ok, -1, dtype=torch.long)).argmax(-1)  # [B, Ks]
            pick = cand.gather(2, best.view(B, -1, 1, 1).expand(-1, -1, 1, W))[:, :, 0]  # [B, Ks, W]
            counts[:, kb] = torch.where(ok.any(-1, keepdim=True), pick, torch.where(boot, torch.zeros_like(cap), cap))
        return counts

    def bill_need(self, stock: torch.Tensor, tech_done: torch.Tensor, *, machines: torch.Tensor, pole_need: torch.Tensor, power_sat: torch.Tensor) -> torch.Tensor:
        """[B, K, I]: what a BUILD of every kind takes: the bill with the waiver of :meth:`bill_counts` (bill v4), plus the electric poles its next
        placement takes (``RawObs.pole_need``: small poles; never waived: the kind's own unlock and the site decide those)."""
        K = self.kind_bill.shape[0]
        return self._counts_need(stock, torch.arange(K, device=stock.device), self.bill_counts(stock, tech_done, machines=machines, pole_need=pole_need, power_sat=power_sat), pole_need)

    def bill_waived(self, stock: torch.Tensor, tech_done: torch.Tensor, kind: torch.Tensor, *, pole_need: torch.Tensor, machines: torch.Tensor, power_sat: torch.Tensor):
        """[B, I]: the parts of the bill of ``kind`` [B] that a BUILD on this stock is NOT charged (bill v4): the bill less :meth:`bill_counts`, in the
        item of the part (a chest that a container of another kind filled is not waived).  Called with the arguments of the :meth:`build_execute` of
        that BUILD, it is the charge's other half.  A backend that returns parts on a REMOVE keeps this per standing cell, so that it returns what was
        charged and no more."""
        out = torch.zeros(stock.shape[0], self.kind_bill.shape[1], device=stock.device)
        if self.bill_wcols.numel():
            rows = torch.arange(stock.shape[0], device=stock.device)
            out[:, self.bill_wcols] = self.kind_bill[kind][:, self.bill_wcols] - self.bill_counts(stock, tech_done, machines=machines, pole_need=pole_need, power_sat=power_sat)[rows, kind]
        return out

    def bill_feasible(self, stock: torch.Tensor, tech_done: torch.Tensor, *, machines: torch.Tensor, pole_need: torch.Tensor, power_sat: torch.Tensor) -> torch.Tensor:
        """[B, K] bool: the bill of the kind (machine, inserters, chests, poles) is in stock or hand-craftable, planned by :meth:`hand_plan`."""
        return self._bill_plan(stock, tech_done, self.bill_need(stock, tech_done, machines=machines, pole_need=pole_need, power_sat=power_sat), False)[0]

    def connect_execute(self, stock: torch.Tensor, tech_done: torch.Tensor, target: torch.Tensor, need: torch.Tensor):
        """Plan the minimum run of one CONNECT to ``target`` [B] (``need`` [B, C]: the pieces of each target's mover, as ``RawObs.connect_need``)
        as a bill of the mover.  -> (ok [B], consume [B, I], gain [B, I], seconds [B]) exactly as :meth:`build_execute`; route existence
        (``connect_ok``) is the backend's and is not part of it.  A negative report is no charge (``clamp(min=0)``; kept from issue 15,
        docs/MACRO_SPEC.md 10.3)."""
        tgt = target.unsqueeze(1)
        full = torch.zeros(target.shape[0], 1, self.spec.n_items, device=stock.device)
        full.scatter_(2, self.connect_mover[tgt].unsqueeze(2), need.gather(1, tgt).clamp(min=0).unsqueeze(2))  # (a negative report is no charge)
        ok, consume, extra, seconds = self._bill_plan(stock, tech_done, full, True)
        return ok[:, 0], consume[:, 0], extra[:, 0], seconds[:, 0]

    def build_execute(self, stock: torch.Tensor, tech_done: torch.Tensor, kind: torch.Tensor, *, pole_need: torch.Tensor, machines: torch.Tensor, power_sat: torch.Tensor):
        """Plan the bill of one BUILD of ``kind`` [B] under ``bill``.  -> (ok [B], consume [B, I], gain [B, I], seconds [B]): what leaves
        the stockpile now, the surplus intermediates that return when the hand crafts finish, and the hand-craft seconds (the executor
        crafts what is missing from stock while it walks).  The same planner as the mask, so mask and execution cannot disagree; ``machines``
        [B, K] is the standing machines at the moment of the BUILD (the waiver of the charge, :meth:`bill_counts`)."""
        need = self.bill_need(stock, tech_done, machines=machines, pole_need=pole_need, power_sat=power_sat)[torch.arange(kind.shape[0], device=kind.device), kind].unsqueeze(1)
        ok, consume, extra, seconds = self._bill_plan(stock, tech_done, need, True)
        return ok[:, 0], consume[:, 0], extra[:, 0], seconds[:, 0]

    def _reported(self, x: torch.Tensor, n: int, name: str) -> torch.Tensor | None:
        """The [B, n] field ``name`` of RawObs, or None when the backend does not report it (size 0); another size is an error."""
        if x.shape[-1] == 0:
            return None
        if x.shape[-1] != n:
            raise ValueError(f"RawObs.{name} has {x.shape[-1]} entries per env, the spec has {n}")
        return x

    def connect_feasible(self, raw: RawObs) -> torch.Tensor:
        """[B, C] bool: a CONNECT target can be started: a route exists (``connect_ok``) and the pieces of its minimum run (``connect_need`` of
        the target's mover) are in stock or hand-craftable."""
        s, B = self.spec, raw.batch
        C = len(s.connect_items)
        ok, need_n = self._reported(raw.connect_ok, C, "connect_ok"), self._reported(raw.connect_need, C, "connect_need")
        if ok is None or need_n is None or C == 0:
            return torch.zeros(B, C, dtype=torch.bool, device=raw.stock.device)
        need = torch.zeros(B, C, s.n_items, device=raw.stock.device)
        need[:, torch.arange(C, device=need.device), self.connect_mover] = need_n.float().clamp(min=0)
        return ok.bool() & self._bill_plan(raw.stock, raw.tech_done, need, False)[0]

    # ------------------------------------------------------------------ action mask
    def action_mask(self, raw: RawObs) -> torch.Tensor:
        s, B = self.spec, raw.batch
        mask = torch.zeros(B, s.n_actions, dtype=torch.bool, device=raw.stock.device)
        mask[:, s.A_WAIT] = True
        mask[:, s.A_WAIT_LONG] = True
        mask[:, s.mine_slice] = raw.mine_ok
        mask[:, s.craft_slice] = self.craft_feasible(raw.stock, raw.tech_done) & (raw.queue_len < CRAFT_QUEUE_MAX).unsqueeze(1)
        if s.craft_cap:  # no hand craft of an item the stockpile already holds up to its cap
            below = raw.stock < self.caps(raw.machines)  # [B, I]
            makes = self.hand_out > 0  # [H, I]
            mask[:, s.craft_slice] &= ~(makes.unsqueeze(0) & ~below.unsqueeze(1)).any(-1)
        if s.bill:  # the bill of the cell (machine, inserters, chests, poles) in stock or hand-craftable replaces the three stock clauses
            build = self.kinds_unlocked(raw.tech_done) & raw.site_ok & self.bill_feasible(raw.stock, raw.tech_done, machines=raw.machines, pole_need=raw.pole_need, power_sat=raw.power_sat)
        else:
            have_item = raw.stock[:, self.kind_item] >= 1.0
            poles = raw.stock[:, self.pole_idx]  # [B, n_pole_types]
            pole_ok = (raw.pole_need <= 0) | (poles.unsqueeze(1) >= raw.pole_need.unsqueeze(2)).any(-1)
            chest_ok = (~self.kind_needs_chest) | (raw.stock[:, self.chest_idx] >= 1.0).any(-1, keepdim=True)
            build = self.kinds_unlocked(raw.tech_done) & have_item & raw.site_ok & pole_ok & chest_ok
        if len(self.builder_new):  # builder_jobs + builder_kinds: a new builder kind is a cell, and a cell's inserters need a steam engine (the mod's use_cell)
            engine = raw.machines[:, self.engine_kinds].sum(-1, keepdim=True) > 0
            build[:, self.builder_new] &= engine
        if len(self.silo_kinds):
            one_silo = raw.machines[:, self.silo_kinds].sum(-1, keepdim=True) < 1
            build[:, self.silo_kinds] &= one_silo
        mask[:, s.build_slice] = build
        labs = raw.machines[:, self.lab_kinds].sum(-1) > 0
        can_research = self.tech_available(raw.tech_done)[:, self.research_techs]
        if s.research_switch:  # any available technology but the one that is being researched
            free = raw.research_cur.unsqueeze(1) != self.research_techs
        else:  # one research at a time: only while none is running
            free = (raw.research_cur < 0).unsqueeze(1)
        mask[:, s.research_slice] = can_research & free & labs.unsqueeze(1)
        mask[:, s.A_LAUNCH] = raw.rocket_ready & ~raw.launched
        if s.remove:  # a machine of the kind stands (the rocket silo is never offered)
            mask[:, s.remove_slice] = (raw.machines >= 1) & self.kind_removable
        if s.connect:
            mask[:, s.connect_slice] = self.connect_feasible(raw)
        if s.builder_jobs:  # one builder: while it is busy no job starts and no hand mining (WAIT, CRAFT, RESEARCH, LAUNCH go on)
            idle = (raw.builder_busy <= 0).unsqueeze(1)
            for sl in (s.mine_slice, s.build_slice, s.remove_slice, s.connect_slice):
                mask[:, sl] &= idle
        ready = mask[:, s.A_LAUNCH].clone() if s.force_launch else None  # (before forced research may clear it)
        if s.force_research:
            # labs idle and a technology could run with every pack it needs in stock: research it (one of these)
            needs = self.tech_packs[self.research_techs] > 0  # [R, I]
            supplied = ~(needs.unsqueeze(0) & (raw.stock < 1.0).unsqueeze(1)).any(-1)  # [B, R]
            runnable = can_research & labs.unsqueeze(1) & supplied & (raw.research_cur < 0).unsqueeze(1)
            force = runnable.any(-1)
            if ready is not None:
                force &= ~ready  # a ready rocket is launched first (force_launch)
            if force.any():
                mask[force] = False
                mask[force, s.research_slice.start:s.research_slice.stop] = runnable[force]
        if ready is not None and ready.any():  # force_launch: a ready rocket is launched
            mask[ready] = False
            mask[ready, s.A_LAUNCH] = True
        return mask

    # ------------------------------------------------------------------ shaping state
    def _research_sum(self, raw: RawObs, weight: torch.Tensor) -> torch.Tensor:
        if self.spec.research_switch:
            # Every technology counts with the share of it that is done, whether it is the current research
            # or was left for another one.  A switch then changes nothing, and a technology that is left and
            # resumed is not paid twice - which "finished + the current one's progress" would do.
            share = torch.where(raw.tech_done, torch.ones_like(raw.tech_progress), raw.tech_progress)
            return (share * weight).sum(-1)
        done = (raw.tech_done.float() * weight).sum(-1)
        cur = raw.research_cur.clamp(min=0)
        return done + torch.where(raw.research_cur >= 0, raw.research_frac * weight[cur], torch.zeros_like(raw.research_frac))

    def research_units(self, raw: RawObs) -> torch.Tensor:
        """[B] research units completed so far (finished technologies + the current one's progress; with
        ``spec.research_switch`` also the progress that interrupted technologies were left with)."""
        return self._research_sum(raw, self.tech_cost)

    def research_value(self, raw: RawObs) -> torch.Tensor:
        """[B] the same progress weighted by the raw-material value of the science packs consumed."""
        return self._research_sum(raw, self.tech_value)

    def _seen_groups(self, machines: torch.Tensor, group: torch.Tensor, n: int) -> torch.Tensor:
        out = torch.zeros(machines.shape[0], n, device=machines.device)
        out.index_add_(1, group, (machines > 0).float())
        return out > 0

    def init_state(self, raw: RawObs) -> ShapingState:
        s = self.spec
        return ShapingState(
            seen_item=(raw.produced > 0) | (raw.stock > 0),
            seen_recipe=self._seen_groups(raw.machines, self.kind_recipe_group, s.n_recipe_groups),
            seen_mtype=self._seen_groups(raw.machines, self.kind_mtype, s.n_mtypes),
            tech_done=raw.tech_done.clone(), research_units=self.research_units(raw),
            research_value=self.research_value(raw),
            rocket_parts=raw.rocket_parts.clone().float(), launched=raw.launched.clone(), t=raw.t.clone(),
            produced=raw.produced.clone(), consumed=raw.consumed.clone(),
            rate_prod=torch.zeros_like(raw.stock), rate_cons=torch.zeros_like(raw.stock),
            kills=raw.kills.clone().float(), losses=raw.losses.clone().float(),
            rate_kills=torch.zeros_like(raw.t), rate_losses=torch.zeros_like(raw.t),
        )

    def set_progress(self, frac: float) -> float:
        """Move the action cost along RewardConfig's schedule to training progress ``frac`` in [0, 1]; returns it."""
        rw = self.rw
        if rw.action_cost_final > 0:
            a, b = float(rw.action_cost_ramp_start), float(rw.action_cost_ramp_end)
            x = 1.0 if frac >= b else 0.0 if frac <= a else (frac - a) / (b - a)
            self.cur_action_cost = float(rw.action_cost) + x * (float(rw.action_cost_final) - float(rw.action_cost))
        return self.cur_action_cost

    def action_cost(self, actions: torch.Tensor) -> torch.Tensor | None:
        """[B] reward term of RewardConfig.action_cost for the actions just taken (None when it is off)."""
        if not self.cur_action_cost:
            return None
        s = self.spec
        active = (actions != s.A_WAIT) & (actions != s.A_WAIT_LONG)
        return active.float() * -self.cur_action_cost

    def step_state(self, st: ShapingState, raw: RawObs) -> tuple[torch.Tensor, ShapingState, dict]:
        """Reward for the transition ``st -> raw`` plus the updated shaping state."""
        s, rw = self.spec, self.rw
        dt = (raw.t - st.t).clamp(min=0.0)
        seen_item = st.seen_item | (raw.produced > 0) | (raw.stock > 0)
        seen_recipe = st.seen_recipe | self._seen_groups(raw.machines, self.kind_recipe_group, s.n_recipe_groups)
        seen_mtype = st.seen_mtype | self._seen_groups(raw.machines, self.kind_mtype, s.n_mtypes)
        units = self.research_units(raw)
        value = self.research_value(raw)
        new_tech = (raw.tech_done & ~st.tech_done).float().sum(-1)
        parts = raw.rocket_parts.float()
        silo_now = seen_mtype[:, self.kind_mtype[self.silo_kinds[0]]] if len(self.silo_kinds) else torch.zeros_like(raw.launched)
        silo_before = st.seen_mtype[:, self.kind_mtype[self.silo_kinds[0]]] if len(self.silo_kinds) else silo_now
        launch = raw.launched & ~st.launched
        terms = {
            "tech": rw.tech * new_tech,
            "research": rw.research_total * (value - st.research_value).clamp(min=0) / s.total_research_value,
            "first_item": rw.first_item * (seen_item & ~st.seen_item).float().sum(-1),
            "first_recipe": rw.first_recipe_built * (seen_recipe & ~st.seen_recipe).float().sum(-1),
            "first_machine": rw.first_machine_type * (seen_mtype & ~st.seen_mtype).float().sum(-1),
            "rocket_part": rw.rocket_part * (parts - st.rocket_parts).clamp(min=0),
            "silo": rw.silo_built * (silo_now & ~silo_before).float(),
            "launch": rw.launch * launch.float(),
            "time": -rw.time_per_second * dt,
        }
        lost = (raw.losses.float() - st.losses).clamp(min=0)
        if s.defence:
            terms["lost"] = -rw.machine_lost * lost
        if rw.decision:
            terms["decision"] = torch.full_like(dt, -rw.decision)
        reward = sum(terms.values())
        alpha = (1.0 - torch.exp(-dt / self.RATE_TAU)).unsqueeze(1)
        safe_dt = dt.clamp(min=1e-6).unsqueeze(1)
        inst_p = (raw.produced - st.produced).clamp(min=0) / safe_dt
        inst_c = (raw.consumed - st.consumed).clamp(min=0) / safe_dt
        new = ShapingState(
            seen_item=seen_item, seen_recipe=seen_recipe, seen_mtype=seen_mtype, tech_done=raw.tech_done.clone(),
            research_units=units, research_value=value, rocket_parts=parts.clone(), launched=raw.launched.clone(), t=raw.t.clone(),
            produced=raw.produced.clone(), consumed=raw.consumed.clone(),
            rate_prod=st.rate_prod + alpha * (inst_p - st.rate_prod),
            rate_cons=st.rate_cons + alpha * (inst_c - st.rate_cons),
            kills=raw.kills.clone().float(), losses=raw.losses.clone().float(),
            rate_kills=st.rate_kills + alpha[:, 0] * ((raw.kills.float() - st.kills).clamp(min=0) / safe_dt[:, 0] - st.rate_kills),
            rate_losses=st.rate_losses + alpha[:, 0] * (lost / safe_dt[:, 0] - st.rate_losses),
        )
        return reward, new, terms

    # ------------------------------------------------------------------ observation
    def _logistics_features(self, raw: RawObs) -> torch.Tensor:
        """[B, logistics_dim]: idle shares by cause (4K) | flow eta (I) | free-window distance per kind (K) | ore distances (5) |
        water distance (1) | base extent (2) | skill record per kind (5K) | builder busy, link tiles, entities per pack (3).
        Shares enter as measured (clamped to 0..1, the eta to 0..2), distances and counts as log1p(x) / c so that one tile and a hundred are both seen."""
        f = lambda x: x.float()
        B = raw.t.shape[0]
        rec = f(raw.skill_record)  # SKILL_RECORD: success | placements | items | ticks | jobs
        skill = torch.stack([rec[..., 0].clamp(0.0, 1.0), torch.log1p(rec[..., 1]) / 4.0, torch.log1p(rec[..., 2]) / 6.0,
                             torch.log1p(rec[..., 3]) / 10.0, torch.log1p(rec[..., 4]) / 4.0], -1)
        return torch.cat([
            f(raw.idle_cause).clamp(0.0, 1.0).reshape(B, -1),
            f(raw.flow_eta).clamp(0.0, 2.0),
            torch.log1p(f(raw.site_dist)) / 6.0,
            torch.log1p(f(raw.ore_dist)) / 6.0,
            torch.log1p(f(raw.water_dist)).unsqueeze(-1) / 6.0,
            torch.log1p(f(raw.base_extent)) / 6.0,
            skill.reshape(B, -1),
            torch.stack([torch.log1p(f(raw.builder_busy)) / 6.0, torch.log1p(f(raw.link_tiles)) / 4.0,
                         torch.log1p(f(raw.entities_per_pack)) / 6.0], -1),
        ], -1)

    def _jobs_features(self, raw: RawObs) -> torch.Tensor:
        """[B, jobs_dim] (``builder_jobs``): seconds until the builder is free (log1p(x) / 6) | busy flag | one-hot of the action on the
        builder over (BUILD kinds | REMOVE kinds | CONNECT targets) | one-hot of a housekeeping job."""
        s, B = self.spec, raw.batch
        busy = raw.builder_busy.float()
        pj = raw.pending_job.long()
        width = sum(sl.stop - sl.start for sl in self.pending_slices)
        onehot = torch.zeros(B, width, device=busy.device)
        off = 0
        for sl in self.pending_slices:
            m = (pj >= sl.start) & (pj < sl.stop)
            if m.any():
                onehot[m.nonzero(as_tuple=True)[0], off + pj[m] - sl.start] = 1.0
            off += sl.stop - sl.start
        return torch.cat([torch.stack([torch.log1p(busy.clamp(min=0)) / 6.0, (busy > 0).float()], -1), onehot,
                          (pj == PENDING_HOUSEKEEPING).float().unsqueeze(-1)], -1)

    def encode(self, raw: RawObs, st: ShapingState, max_seconds: float = 36000.0) -> torch.Tensor:
        """[B, obs_dim] float32 observation. Layout: items(3I) | kinds(4K) | techs(3T) | globals(22), then
        threat(4) with ``spec.defence``, tech_progress(T) with ``spec.research_switch`` and, last, the measured features of
        ``spec.logistics`` (:meth:`_logistics_features`)."""
        f = lambda x: x.float()
        n_mach = f(raw.machines)
        cur = torch.zeros_like(f(raw.tech_done))
        has_cur = raw.research_cur >= 0
        if has_cur.any():
            cur[has_cur, raw.research_cur[has_cur]] = 1.0
        items = torch.cat([
            torch.log1p(raw.stock.clamp(min=0)) / 10.0,
            torch.log1p(st.rate_prod * 60.0) / 8.0,
            torch.log1p(st.rate_cons * 60.0) / 8.0,
        ], -1)
        kinds = torch.cat([
            torch.log1p(n_mach) / 5.0,
            f(raw.working) / n_mach.clamp(min=1.0),
            (f(raw.pole_need) / 20.0).clamp(max=2.0),
            f(raw.site_ok),
        ], -1)
        techs = torch.cat([f(raw.tech_done), cur, f(self.tech_available(raw.tech_done))], -1)
        fuel_j = (raw.stock[:, self.spec.fuel_idx] * torch.as_tensor(self.spec.fuel_value[self.spec.fuel_idx], device=raw.stock.device)).sum(-1)
        glob = torch.stack([
            raw.t / max_seconds,
            raw.research_frac,
            f(has_cur),
            f(raw.queue_len) / CRAFT_QUEUE_MAX,
            (raw.queue_time / 60.0).clamp(max=5.0),
            torch.log1p(raw.power_cap / 1e6) / 5.0,
            torch.log1p(raw.power_demand / 1e6) / 5.0,
            raw.power_sat,
            torch.log1p(fuel_j / 1e6) / 10.0,
            f(raw.rocket_parts) / max(1.0, float(self.spec.rocket_parts_required)),
            f(raw.rocket_ready),
            f(raw.launched),
        ], -1)
        res = torch.cat([torch.log1p(raw.ore.clamp(min=0)) / 15.0, (f(raw.spots_free) / 50.0).clamp(max=2.0)], -1)
        parts = [items, kinds, techs, glob, res]
        if self.spec.defence:  # threat: evolution, attack intensity (kills / lost machines per minute), total losses
            parts.append(torch.stack([
                f(raw.evolution),
                torch.log1p(st.rate_kills * 60.0) / 5.0,
                torch.log1p(st.rate_losses * 60.0) / 3.0,
                torch.log1p(f(raw.losses)) / 6.0,
            ], -1))
        if self.spec.research_switch:  # where every technology was left (appended: the features before it are the default layout)
            parts.append(f(raw.tech_progress))
        if self.spec.logistics:  # measured logistics, appended last for the same reason
            parts.append(self._logistics_features(raw))
        if self.spec.builder_jobs:  # the builder and its job, appended after everything else
            parts.append(self._jobs_features(raw))
        out = torch.cat(parts, -1)
        assert out.shape[-1] == self.obs_dim, (out.shape, self.obs_dim)
        return out
