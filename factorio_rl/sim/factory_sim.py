"""FactorySim - fast vectorised surrogate of the macro MDP (docs/MACRO_SPEC.md, sections 2-6).

A *fluid-flow* model of the factory economy, batched over ``num_envs`` and running on cpu or
cuda in float32.  There is no per-env Python loop in :meth:`FactorySim.step` or
:meth:`FactorySim.raw`.  The model equations are documented in docs/SIM.md; in short:

* Time advances by each env's own action duration in sub-steps of at most
  ``cfg.substep_seconds``; sub-step ``i`` of an env lasts ``dt = clip(duration - i*h, 0, h)``.
* Every machine *kind* is a row of two matrices (inputs / outputs per machine-second).  Per
  sub-step a kind asks for ``machines x dt`` machine-seconds and is throttled, in this order, by
  (1) the room left under the stock cap of every product (a multi-product recipe is limited by
  its most blocked product), (2) a fair proportional share of every ingredient, (3) the electric
  satisfaction (electric machines) or the fuel available (burner machines).
* Ore in the ground, the ore the drills of every miner kind can still reach, research progress
  and rocket parts are *pseudo items* on an extended item axis, and the laboratories are
  *virtual kinds* (one per researchable technology), so that depletion, "research is finished",
  "the rocket is complete" and science-pack rationing all come out of the same three rules.
* The progress column belongs to the current research.  With ``MacroSpec(research_switch=True)`` a
  RESEARCH given while another one runs replaces it: what the interrupted technology has reached is
  kept (``research_left``, per technology) and put back when that technology is chosen again.
* Ore is *not* pooled per resource: a patch offers a number of drill slots, every drill adds the
  ore under its own slot to the pool of its kind (a burner drill only reaches about a third of
  it) and a kind whose pool is empty stands idle, whatever is left in the ground elsewhere.
* Burner fuel is taken, in energy terms and in ``FUEL_PRIORITY`` order, for exactly the heat the
  burner machines used and the electricity the steam engines delivered in the sub-step.

Everything the shared :class:`~factorio_rl.spec.MacroCodec` already implements is taken from it
(stock caps, the hand-crafting plan, unlock / availability rules), so the simulator and the real
game cannot drift apart in those rules.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import torch

from ..spec import (AMMO_PRIORITY, CONNECT_ALWAYS, CRAFT_QUEUE_MAX, FUEL_PRIORITY, IDLE_CAUSES, LANDFILL_ITEM, MINE_TARGETS, PENDING_HOUSEKEEPING,
                    PENDING_NONE, POWER_TARGET, RESOURCES, SKILL_RECORD, TICKS_PER_SECOND, TURRET_FLUID_PRIORITY, MacroCodec,
                    MacroSpec, RawObs)
from .durations import BoundDurations, DurationTable, quantile_at
from .threat import ThreatModel

_F32 = torch.float32
_BIG = 1e20  # "no cap"; finite so that BIG / TINY stays finite in float32
_TINY = 1e-9  # floor of denominators
_SENT = 1 << 62  # completion tick of an empty hand-crafting slot
_MW = 1e-6  # powers are kept in MW and energies in MJ internally (float32 friendly)
_WHOLE = 1e-4  # a stock within this of a whole number counts as that whole number


# --------------------------------------------------------------------------- configuration
def _default_slots() -> dict:
    # p10 - p90 of 48 real maps at the executor's own ore radius (runs/slot_survey_r384.json, 2026-12-10); until then (50, 120), (35, 120),
    # (25, 80), (15, 45), surveyed at 256 tiles, which the executor never uses
    return {"iron-ore": (240, 650), "copper-ore": (205, 470), "coal": (145, 490), "stone": (95, 310)}


def _default_slot_ore() -> dict:
    # total ore / slots of the same 48 maps (no overlap of the drills' areas counted); until then about 10k (the ore near the spawn is poorer)
    return {"iron-ore": (2.9e4, 4.8e4), "copper-ore": (2.9e4, 4.7e4), "coal": (3.4e4, 5.2e4), "stone": (2.4e4, 4.1e4)}


# The map ranges before the survey at the executor's radius (2026-12-10).  The recorded reference games and every policy trained until
# then were played on them; ``SimConfig(**PRE_SURVEY_MAPS)`` gives them back.
PRE_SURVEY_MAPS = dict(slots={"iron-ore": (50, 120), "copper-ore": (35, 120), "coal": (25, 80), "stone": (15, 45)},
                       slot_ore={"iron-ore": (6.0e3, 1.6e4), "copper-ore": (6.0e3, 1.6e4), "coal": (8.0e3, 1.8e4), "stone": (5.0e3, 1.0e4)},
                       oil_yield=(1.3, 1.7), wood=(3.5e3, 9.0e3))


# 1 / 2 / 3 / 4 oil fields: their share of 48 real maps with the executor's ``min_wells`` 8 (scripts/pole_survey.py: 4 / 20 / 17 / 6 maps, and
# one map with 6 fields, counted as 4).  Until issue 37 it was (0.35, 0.46, 0.17, 0.02), measured with ``min_wells`` 3 (17 / 22 / 8 / 1 maps);
# the runs trained with that mix (``runs/sim_oilf_s*``) keep it in their ``run.json``.
SURVEYED_OIL_FIELDS = (0.08, 0.42, 0.35, 0.15)
SURVEYED_OIL_FILL = 0.06  # share of the further oil fields whose pole line crosses water (SimConfig.oil_fill_share under MacroSpec(landfill=True); issue 36)


def _default_pole_line() -> dict:
    return {"default": (3, 13), "crude-oil": (26, 75)}


@dataclass
class SimConfig:
    """Numerics and per-episode domain randomisation (uniform in ``[lo, hi]``, sampled at reset).

    The defaults are what the real executor finds on default maps of Factorio 2.1
    (scripts/slot_survey.py, 48 seeds from 2000, the executor's own ore radius: 384 tiles, widened to 640 on 41 maps and to 1024
    on 5; p10 / median / p90 over maps): drill slots iron 242/384/651, copper 206/305/470, coal 147/251/492, stone 94/216/310;
    ore per slot (total ore / slots) iron 28.8k/39.1k/47.8k, copper 29.0k/37.3k/47.0k, coal 33.6k/42.8k/51.6k, stone
    24k/34k/41k; under a burner drill's own 2x2 tiles 0.33 of that; 9/14/24 oil wells with a mean yield of 134/154/188 %
    (scripts/pole_survey.py, 48 seeds, the executor's min_wells 8: 9/16.5/24 wells, 133/151/181 %), the first pumpjack 26-75
    poles away, a patch 24-89 tiles (poles stand on a 7-tile lattice); 882/1828/3485 trees of 4 wood within reach.  Until
    2026-12-10 the slots and the ore per slot came from a survey at 256 tiles (12 seeds: slots iron 55/74/110, about 10k ore per
    slot), a radius the executor never uses; the simulator ran out of slots in 31 of 32 scripted games, the real game in none.
    Dict tables are keyed by resource name; a missing key falls back to the ``"default"`` entry.
    """

    substep_seconds: float = 5.0  # longest integration step
    randomize: bool = True  # False: every episode gets the midpoint of every range
    slots: dict = field(default_factory=_default_slots)  # drill slots per solid resource (burner and electric drills share them)
    slot_ore: dict = field(default_factory=_default_slot_ore)  # ore one slot gives an electric drill; total ore = slots x slot_ore
    burner_share: tuple = (0.30, 0.36)  # share of its slot's ore that a burner drill (2x2 tiles) reaches
    oil_wells: tuple = (8, 24)  # number of crude-oil wells (= pumpjack positions); (5, 18) until issue 31, measured with min_wells 3
    oil_yield: tuple = (1.3, 1.9)  # mean yield per well, 1.0 = 100 % = 10 crude oil per pumpjack cycle; (1.3, 1.7) until 2026-12-10
    # Wells lose yield as they are pumped, as in the game (measured, docs/SIM.md section 6): every second a pumpjack works takes
    # 0.12 x min(yield, 1) from its well (0.12 = infinite_depletion_amount x cycles per second / normal), down to 20 % of the well's
    # starting yield or 20 %, whichever is higher.  The pumpjacks stand on the first wells, and their output is the yield of those.
    # True (the default since issue 60, agreed 2026-12-11; landed with the surveyed maps of issue 63).  False: every well keeps its yield,
    # the model of the games recorded before (the pinned reference games keep it) and of the policies trained before.
    oil_depletion: bool = True
    pole_line: dict = field(default_factory=_default_pole_line)  # poles to electrify each resource patch
    # Oil fields.  On real maps the wells lie in one to four fields (six on one map of 48), and the first pumpjack of every field needs a
    # pole line of its own (scripts/pole_survey.py, 48 maps, the executor's min_wells 8, 30 electric drills per ore placed first: 1 / 2 /
    # 3 / 4 or more fields on 8 / 42 / 35 / 15 % of the maps; the first field has 1 / 4 / 11 wells (p10 / median / p90), its line 6 / 28 /
    # 70 poles, the line to a later field 29 / 57 / 103; a pumpjack inside a field 1.6 on average).  ``oil_fields`` are the probabilities
    # of 1, 2, ... fields: the wells of an episode are split among its fields at random, the first field's line is
    # ``pole_line["crude-oil"]`` and every further one is drawn from ``oil_field_line``.  The default (1.0,) is one field, every pumpjack
    # after the first costing one pole: the model before the survey, in which a policy never meets a second pole line (docs/PPO.md
    # section 13); the surveyed mix is ``SURVEYED_OIL_FIELDS``.
    oil_fields: tuple = (1.0,)
    oil_field_line: tuple = (25, 110)
    # MacroSpec(landfill=True) only (docs/SIM.md section 5): a further oil field lies across water with probability ``oil_fill_share``,
    # and the pole line to it then takes a number of landfill tiles drawn from ``oil_fill_tiles`` as well, charged with the field's first
    # pumpjack (RawObs.landfill_need).  Surveyed on 48 maps (seeds 3000 to 3094, the executor's own lines under the setting): five lines
    # across water on four maps, of 1, 2, 6, 15 and 15 tiles, among about 80 further fields (``SURVEYED_OIL_FILL``, 0.06).  The default
    # 0.0 is the simulator as it was: no field needs landfill.  Without the spec's setting such wells are not known to the executor
    # (issue 36), so the share does nothing then.
    oil_fill_share: float = 0.0
    oil_fill_tiles: tuple = (1, 15)
    wood: tuple = (3.5e3, 1.4e4)  # wood that can be mined by hand (trees within reach x 4); (3.5e3, 9.0e3) until 2026-12-10
    # Long actions: when at most this share of the batch is still running, only those envs are
    # integrated (gathered, advanced, scattered back).  None = automatic (0.5 on cpu, where the
    # cost of a sub-step grows with the batch; 0.25 on cuda, where it is mostly launch overhead).
    compact_fraction: float | None = None

    # ---- builder jobs (only with MacroSpec(builder_jobs=True) and FactorySim(duration_table=...), docs/SIM.md section 14).  A number or a (lo, hi) range, sampled per
    # episode; 1.0 is the neutral element (the table as it is).  Their limits are to come from the spread between maps and
    # executors in the job logs, not from a typed number (docs/SCRIPTED_EXECUTOR.md section 6).
    job_time_scale: float | tuple = 1.0  # multiplies every drawn job duration
    job_success_scale: float | tuple = 1.0  # multiplies the success probability of a job (clipped to 1)
    skill_alpha: float = 0.25  # [designed] weight of the newest job in the per-kind skill record (exponential average)

    # ---- CONNECT's run (only with MacroSpec(logistics="belts", builder_jobs=True), docs/SIM.md section 14.12).  The simulator has no map;
    # the pieces of the minimum run of a target come from the table's connect row (items_mean of the mover) or, where it has none (the
    # prior), from a route length drawn per env and target at reset.  Both ranges are [designed] (no job log of a CONNECT exists yet).
    connect_tiles: float | tuple = (8.0, 89.0)  # tiles of a belt / pipe run, log-uniform; 8 = two 3x3 machines and a gap [designed], 89 = the
    #                                              farthest ore patch of scripts/slot_survey.py (12 maps) [measured], as an upper bound of a run
    connect_spread: float | tuple = (0.5, 2.0)  # factor on the table's mean pieces of the mover, log-uniform per env and target [designed]
    # (power targets: the run is a count of poles, drawn from ``pole_line["default"]``, the survey's poles to a patch)

    # ---- enemies (only with MacroSpec(defence=True); factorio_rl/sim/threat.py, docs/SIM.md section 12).
    # Every parameter below is a number or a (lo, hi) range sampled per episode.  Where the defaults
    # come from (game data, the measured games of docs/EXECUTOR.md section 11.3, or a guess) and how
    # to refit them is tabulated in docs/SIM.md.
    enemies: bool = True  # False: no pollution, evolution or attacks; the dynamics are those of the peaceful factory
    pollution_scale: float | tuple = 1.0  # multiplier on the pollution the machines emit
    cloud_seconds: float | tuple = (300.0, 800.0)  # s pollution stays in the air (pollution on the map / absorption per s)
    map_absorb: float | tuple = (120.0, 420.0)  # pollution per minute the ground and trees absorb before a nest gets any
    nest_approach: float | tuple = (0.03, 0.4)  # per hour after the first enemy expansion: decrease of map_absorb (nests come closer)
    nest_share: float | tuple = (0.08, 0.25)  # share of the pollution beyond map_absorb that the nests absorb
    wave_seconds: float | tuple = (300.0, 540.0)  # s between attack groups
    wave_min: float | tuple = (4.0, 16.0)  # absorbed pollution a group needs before it sets off (a small biter costs 4)
    spitter_share: float | tuple = (0.2, 0.4)  # share of the nests that are spitter spawners
    turret_cover: float | tuple = (3.0, 6.0)  # armed turrets that put half of an attack under fire (factory of 100 machines)
    cover_exponent: float | tuple = 1.0  # turret_cover grows with (machines / 100) ** cover_exponent
    # steepness n of the cover law, cover = a^n / (a^n + h^n) for a armed turrets and h = turret_cover x (machines / 100) ^ cover_exponent
    # (one number, not drawn per episode).  1 (the default): the share law of 27 Nov, under which a constant share of every attack is
    # loose however many turrets are armed.  Above 1 the cover saturates: enough armed turrets put the whole attack under fire, too few
    # let most of it through, with the same half point (opt-in; docs/SIM.md 12.5)
    cover_hill: float = 1.0
    # a factor on nest_share per episode: attack intensity per emission is a property of the map (5-8 times apart between real maps,
    # docs/SIM.md 12.5), which the threat ranges alone do not give.  None (the default): nothing is drawn, the default game bit
    # for bit.  (lo, hi): drawn log-uniform per episode from a random stream of its own (the threat draws keep their layout), and
    # multiplied into nest_share; onsets (map_absorb) are unchanged.  Refused with SimConfig.nests on, whose nest model owns the intake
    # (opt-in; docs/SIM.md 12.5)
    intake_scale: tuple | None = None
    engage_seconds: float | tuple = (20.0, 60.0)  # s until a loose attacker comes under fire where turrets cover
    turret_duty: float | tuple = (0.15, 0.4)  # share of the armed turrets firing at the attackers under fire at any moment
    ammo_overkill: float | tuple = (1.0, 1.8)  # bullets fired per bullet needed
    turret_magazines: float | tuple = 10.0  # magazines the executor keeps in every gun turret (its cfg.turret_magazines)
    flame_dps: float | tuple = (200.0, 600.0)  # damage per second of one firing flamethrower turret
    raid_dps: float | tuple = (1.5, 2.5)  # structural damage per second per pollution worth of loose attackers (small biter = 4) ...
    raid_cap: float | tuple = (20.0, 65.0)  # ... up to this many health points per second and attack group, however many they are
    raid_group: float | tuple = (80.0, 160.0)  # pollution worth of one attack group (20 - 40 small biters); more: several groups at work
    raid_seconds: float | tuple = (1800.0, 3600.0)  # s a loose attacker keeps destroying if nothing shoots it (it does not leave: real games)
    fight_dps: float | tuple = (0.4, 0.8)  # structural damage per second per pollution worth of attackers under fire
    turret_target: float | tuple = (0.4, 0.7)  # share of that damage that hits the turrets (the rest: machines)
    machine_hp: float | tuple = (220.0, 300.0)  # health of a machine (turrets: game data)
    repair_hp: float | tuple = 600.0  # health one repair pack restores (prototype: durability 300 x speed 2)
    repair_share: float | tuple = (0.6, 0.95)  # share of the damage that repairs undo while packs are in stock, at most:
    repair_rate: float | tuple = 120.0  # health per second restored to one damaged building (the executor's repair_hp_per_s) ...
    chew_dps: float | tuple = (2.0, 5.0)  # ... against this much per second and pollution worth from the group at it (small biter: 5)
    victim_outpost: float | tuple = (0.1, 0.3)  # weight of a drill / pumpjack as a victim relative to a district machine
    victim_idle: float | tuple = (0.05, 0.25)  # weight of an idle machine relative to one at work: attackers follow the pollution

    @classmethod
    def deterministic(cls, **overrides) -> "SimConfig":
        """No randomisation: every episode is played on the same, median map."""
        return replace(cls(randomize=False), **overrides)


def _pair(v, name: str) -> tuple[float, float]:
    lo, hi = (float(v), float(v)) if not isinstance(v, (tuple, list)) else (float(v[0]), float(v[1]))
    if not 0.0 < lo <= hi:
        raise ValueError(f"SimConfig.{name} must be a positive number or a (lo, hi) range with lo <= hi, not {v!r}")
    return lo, hi


def _range(table: dict, key: str) -> tuple[float, float]:
    if key in table:
        lo, hi = table[key]
    elif "default" in table:
        lo, hi = table["default"]
    else:
        raise KeyError(f"SimConfig table has neither {key!r} nor 'default': {table}")
    if hi < lo:
        raise ValueError(f"empty randomisation range for {key!r}: {(lo, hi)}")
    return float(lo), float(hi)


# --------------------------------------------------------------------------- the simulator
class FactorySim:
    """Surrogate dynamics implementing :class:`factorio_rl.envs.macro_vec.MacroBackend`."""

    def __init__(self, spec: MacroSpec, num_envs: int, device: torch.device | str = "cpu",
                 cfg: SimConfig | None = None, seed: int = 0, codec: MacroCodec | None = None,
                 duration_table: DurationTable | None = None):
        self.spec, self.num_envs, self.device = spec, int(num_envs), torch.device(device)
        self.cfg = cfg or SimConfig()
        if not self.cfg.substep_seconds > 0:
            raise ValueError("substep_seconds must be positive")
        if codec is not None and codec.spec.fingerprint != spec.fingerprint:  # (e.g. a codec with research switching)
            raise ValueError(f"the codec is built from another spec ({codec.spec.fingerprint}) than the simulator ({spec.fingerprint})")
        same = codec is not None and torch.device(codec.device) == self.device
        self.codec = codec if same else MacroCodec(spec, self.device)
        self.seed = int(seed)
        self._gen = torch.Generator(device="cpu")  # device-independent random stream
        self._gen.manual_seed(self.seed)
        cf = self.cfg.compact_fraction
        self._compact = float(cf) if cf is not None else (0.25 if self.device.type == "cuda" else 0.5)
        # builder jobs: only with MacroSpec(builder_jobs=True) and a duration table, one the other's condition; without them nothing
        # below exists and the simulator is the one of the default spec bit for bit (docs/SIM.md section 14)
        self.duration_table = duration_table
        self._jobs = bool(spec.builder_jobs)
        if duration_table is not None and not spec.builder_jobs:
            raise ValueError("a duration table needs MacroSpec(builder_jobs=True): without it BUILD is the flat guess and the mask does not "
                             "know the builder is busy (docs/SIM.md section 14)")
        if spec.builder_jobs and duration_table is None:
            raise ValueError("MacroSpec(builder_jobs=True) needs a duration table (FactorySim(duration_table=DurationTable.load())): the "
                             "builder's jobs have no other duration (docs/SIM.md section 14)")
        if (spec.remove or spec.bill) and not spec.builder_jobs:
            raise ValueError("the simulator plays REMOVE and the bill of a BUILD as jobs of the builder: MacroSpec(remove=True) and "
                             "MacroSpec(bill=True) need builder_jobs=True and a duration table (docs/SIM.md section 14)")
        assert not spec.remove or spec.remove_slice.stop > spec.remove_slice.start, "MacroSpec(remove=True) without REMOVE actions"
        assert not spec.connect or spec.connect_slice.stop > spec.connect_slice.start, "MacroSpec(logistics='belts') without CONNECT actions"
        self._rc = bool(spec.remove or spec.connect)  # the spec has REMOVE / CONNECT actions
        self._jgen = torch.Generator(device="cpu")  # its own stream: the draws of the maps (self._gen) are not shifted by the jobs
        self._jgen.manual_seed(self.seed ^ 0x6A6F62)
        self._fgen = torch.Generator(device="cpu")  # the fields across water of MacroSpec(landfill=True): the maps do not shift with them either
        self._fgen.manual_seed(self.seed ^ 0x66696C)
        self._cgen = torch.Generator(device="cpu")  # and the run lengths of CONNECT have theirs: the job draws do not shift with them
        self._cgen.manual_seed(self.seed ^ 0x636F6E)
        self._build_tables()
        self._build_jobs()
        self._alloc()
        # the enemy side: pollution, evolution, attacks (None: a peaceful map)
        self.threat: ThreatModel | None = ThreatModel(self) if (spec.defence and self.cfg.enemies) else None
        self.reset(None)

    # ================================================================== static tables
    def _build_tables(self) -> None:
        s, dev = self.spec, self.device
        I, K, T = s.n_items, s.n_kinds, s.n_techs
        NR, NF, NRES = len(s.research_techs), len(s.fuel_idx), len(RESOURCES)
        t = lambda a, dtype=_F32: torch.as_tensor(np.asarray(a), device=dev, dtype=dtype)

        # ---- extended item axis: real items | research progress | rocket parts | ground | hand pools |
        #      ore within reach of the drills of every miner kind | pad
        self.I, self.K, self.T, self.NR, self.NF, self.NRES = I, K, T, NR, NF, NRES
        self.RES, self.RKT, self.G0 = I, I + 1, I + 2
        self.pool_targets = [m for m in MINE_TARGETS if m not in RESOURCES]  # hand-mined only (wood)
        self.POOL0 = self.G0 + NRES
        self.KP0 = self.POOL0 + len(self.pool_targets)
        self.miner_kinds = [k.index for k in s.kinds if k.role == "miner"]
        self.kind_pool_col = {s.kinds[k].name: self.KP0 + n for n, k in enumerate(self.miner_kinds)}
        self.PAD = self.KP0 + len(self.miner_kinds)
        self.J = J = self.PAD + 1
        # a drill with the largest mining area gets all the ore of its slot, a smaller one (burner) a share
        radius = {k: float(s.gd.machines[s.kinds[k].machine].extra.get("radius") or 0.0) for k in self.miner_kinds}
        self.full_slot = {k: radius[k] >= max(radius.values()) - 1e-9 for k in self.miner_kinds}
        # ---- extended kind axis: real kinds | one virtual lab kind per researchable technology
        self.LAB0 = K
        self.KX = KX = K + NR
        self.sl_lab = slice(self.LAB0, KX)

        rate = s.kind_rate.astype(np.float64)
        a_in, a_out = np.zeros((KX, J)), np.zeros((KX, J))
        a_in[:K, :I] = rate[:, None] * s.kind_in  # per machine-second at full speed
        a_out[:K, :I] = rate[:, None] * s.kind_out
        self.res_solid = np.zeros(NRES, bool)
        ymask = np.zeros(K)  # kinds whose output scales with the well yield
        for k, kind in enumerate(s.kinds):
            if kind.role == "miner":  # one unit of ore per mining operation: from the ground and from the kind's reach
                a_in[k, self.G0 + s.kind_res[k]] = rate[k]
                a_in[k, self.kind_pool_col[kind.name]] = rate[k]
                self.res_solid[s.kind_res[k]] = True
            elif kind.role == "pumpjack":
                ymask[k] = 1.0
            elif kind.role == "silo":
                a_out[k, self.RKT] = rate[k]
        for j, ti in enumerate(s.research_techs):  # virtual lab kinds; a "machine-second" is a lab-speed second
            a_in[self.LAB0 + j, :I] = s.tech_packs[ti] / s.tech_time[ti]
            a_out[self.LAB0 + j, self.RES] = 1.0 / s.tech_time[ti]
        self.A_in, self.A_out = t(a_in), t(a_out)
        self.A_net = t(a_out - a_in)
        self.A_io = t(np.concatenate([a_in[:, :I], a_out[:, :I]], 1))  # statistics of the real items

        def pad_index(mat: np.ndarray) -> np.ndarray:
            width = max(1, int((mat > 0).sum(1).max()))
            idx = np.full((mat.shape[0], width), self.PAD, np.int64)
            for r in range(mat.shape[0]):
                nz = np.nonzero(mat[r])[0]
                idx[r, : len(nz)] = nz
            return idx

        in_idx, out_idx = pad_index(a_in), pad_index(a_out)
        self.M_in, self.M_out = in_idx.shape[1], out_idx.shape[1]
        self.in_idx, self.out_idx = t(in_idx.reshape(-1), torch.long), t(out_idx.reshape(-1), torch.long)

        # ---- per real kind
        lab = np.isin(np.arange(K), s.lab_kinds)
        elec_mw = np.where(lab, 0.0, s.kind_elec_w) * _MW  # labs draw through their virtual kinds
        fuel_mw = s.kind_fuel_w * _MW
        self.elec_mw, self.fuel_mw = t(elec_mw), t(fuel_mw)
        elec_x, burn_x = np.zeros(KX, bool), np.zeros(KX, bool)
        elec_x[:K] = elec_mw > 0
        elec_x[self.sl_lab] = True
        burn_x[:K] = fuel_mw > 0
        self.elec_mask, self.burn_mask = t(elec_x, torch.bool), t(burn_x, torch.bool)
        col = lambda idx, val: np.bincount(np.asarray(idx), weights=np.asarray(val, np.float64), minlength=K)
        ones = lambda idx: np.ones(len(idx))
        # one matmul gives every machine-count statistic a step needs
        self.kstat = t(np.stack([
            col(s.lab_kinds, s.lab_speed),  # 0 lab speed
            col(s.lab_kinds, s.kind_elec_w[s.lab_kinds] * _MW),  # 1 lab draw (MW)
            s.kind_drain_w * _MW,  # 2 idle drain (MW)
            col(s.boiler_kinds, s.boiler_w * _MW),  # 3 boiler capacity (MW)
            col(s.generator_kinds, s.generator_w * _MW),  # 4 generator capacity (MW)
            col(s.offshore_kinds, ones(s.offshore_kinds)),  # 5 offshore pumps
            fuel_mw,  # 6 burner fuel power (MW) if every burner machine works
            col(s.silo_kinds, ones(s.silo_kinds)),  # 7 silos
            elec_mw,  # 8 electric draw (MW) if every electric machine except the labs works
        ], 1))
        self.lab_kinds, self.boiler_kinds = t(s.lab_kinds, torch.long), t(s.boiler_kinds, torch.long)
        self.gen_kinds = t(s.generator_kinds, torch.long)
        res = s.kind_res
        self.kind_is_res = t(res >= 0, torch.bool)
        self.kind_res = t(np.maximum(res, 0), torch.long)
        onehot = np.zeros((K, NRES))
        onehot[res >= 0, res[res >= 0]] = 1.0
        self.kind_res_onehot = t(onehot)
        self.kind_is_electric = t(s.kind_is_electric, torch.bool)
        self.yield_mask = t(ymask)
        self.is_fluid = t(s.is_fluid, torch.bool)

        # ---- technologies
        self.tech_cost, self.tech_lab_speed = t(s.tech_cost), t(s.tech_lab_speed)
        self.research_ids = t(np.asarray(s.research_techs, np.int64), torch.long)
        self.tech_ids = torch.arange(T, device=dev)
        self.is_trigger = t(s.tech_trigger_item >= 0, torch.bool)
        self.trig_item = t(np.maximum(s.tech_trigger_item, 0), torch.long)
        self.trig_count = t(s.tech_trigger_count)
        depth = np.zeros(T, np.int64)  # longest chain of trigger technologies (passes needed per step)
        for _ in range(T):
            for ti in range(T):
                if s.tech_trigger_item[ti] >= 0:
                    pre = np.nonzero(s.tech_prereq[ti])[0]
                    depth[ti] = 1 + max([depth[p] for p in pre if s.tech_trigger_item[p] >= 0], default=0)
        self.trigger_passes = int(depth.max()) if T else 0

        # ---- fuel, chests, poles, hand mining
        self.fuel_cols = t(s.fuel_idx, torch.long)
        self.fuel_mj = t(s.fuel_value[s.fuel_idx] * _MW)
        if NF and not (s.fuel_value[s.fuel_idx] > 0).all():
            raise ValueError("every FUEL_PRIORITY item needs a fuel value")
        # burners are served before the crafters that use a fuel item as an ingredient (plastic, ...)
        self.reserve_fuel = bool(NF) and bool((a_in[:, s.fuel_idx] > 0).any())
        self.chest_cols, self.pole_cols = t(s.chest_idx, torch.long), t(s.pole_idx, torch.long)
        mine_col = [self.G0 + RESOURCES.index(m) if m in RESOURCES else self.POOL0 + self.pool_targets.index(m)
                    for m in MINE_TARGETS]
        self.mine_cols = t(mine_col, torch.long)
        self.mine_yield = t(s.mine_yield)

        # ---- per action
        A = s.n_actions
        ticks = np.asarray(s.action_durations, np.int64)
        h = self.h_ticks = max(1, int(round(self.cfg.substep_seconds * TICKS_PER_SECOND)))
        nsub = np.ceil(ticks / h).astype(np.int64)
        self.n_max = int(nsub.max())
        levels = sorted(set(int(n) for n in nsub))
        self._stages = list(zip([0] + levels[:-1], levels))  # sub-step index ranges between duration levels
        sub = np.arange(self.n_max)
        dts = np.clip(ticks[:, None] - sub[None, :] * h, 0, h)  # [A, n_max] ticks of every sub-step
        ends = np.minimum(ticks[:, None], (sub[None, :] + 1) * h)  # [A, n_max] ticks elapsed after it
        self.act_ticks, self.act_nsub = t(ticks, torch.long), t(nsub, torch.long)
        self.act_dt = t(dts / TICKS_PER_SECOND)
        self.act_end = t(ends, torch.long)
        typ = np.zeros(A, np.int64)
        typ[s.mine_slice], typ[s.craft_slice], typ[s.build_slice], typ[s.research_slice], typ[s.A_LAUNCH] = 1, 2, 3, 4, 5
        typ[s.remove_slice], typ[s.connect_slice] = 6, 7  # REMOVE and CONNECT: empty slices unless the spec has them
        a_cn = np.zeros(A, np.int64)
        self.build_a0 = s.build_slice.start
        xdelta, pdelta, mdelta = np.zeros((A, J)), np.zeros((A, I)), np.zeros((A, K))
        need_col, need_amt = np.full(A, self.PAD, np.int64), np.zeros(A)
        a_kind, a_hand, a_tech = np.zeros(A, np.int64), np.zeros(A, np.int64), np.zeros(A, np.int64)
        a_chest, a_elec, a_isres, a_silo = np.zeros(A, bool), np.zeros(A, bool), np.zeros(A, bool), np.zeros(A, bool)
        a_res = np.zeros(A, np.int64)
        a_electrify = np.zeros((A, NRES), bool)
        a_pool, a_miner, a_full = np.full(A, self.PAD, np.int64), np.zeros(A, bool), np.zeros(A, bool)
        silo_set = set(s.silo_kinds.tolist())
        for a in range(A):
            if typ[a] == 1:
                m = a - s.mine_slice.start
                xdelta[a, s.mine_item_idx[m]] += s.mine_yield[m]
                xdelta[a, mine_col[m]] -= s.mine_yield[m]
                pdelta[a, s.mine_item_idx[m]] = s.mine_yield[m]
                need_col[a], need_amt[a] = mine_col[m], s.mine_yield[m]
            elif typ[a] == 2:
                a_hand[a] = a - s.craft_slice.start
            elif typ[a] == 3:
                k = a - s.build_slice.start
                a_kind[a] = k
                xdelta[a, s.kind_item[k]] -= 1.0
                mdelta[a, k] = 1.0
                need_col[a], need_amt[a] = s.kind_item[k], 1.0
                a_chest[a], a_elec[a] = s.kind_needs_chest[k], s.kind_is_electric[k]
                a_silo[a] = k in silo_set
                if res[k] >= 0:
                    a_isres[a], a_res[a] = True, res[k]
                    a_electrify[a, res[k]] = s.kind_is_electric[k]
                if k in self.full_slot:
                    a_pool[a], a_miner[a], a_full[a] = self.kind_pool_col[s.kinds[k].name], True, self.full_slot[k]
            elif typ[a] == 4:
                a_tech[a] = s.research_techs[a - s.research_slice.start]
            elif typ[a] == 6:
                a_kind[a] = s.kind_index[s.decode_action(a)[1]]
            elif typ[a] == 7:
                a_cn[a] = s.connect_items.index(s.decode_action(a)[1])
        self.act_type = t(typ, torch.long)
        self.act_xdelta, self.act_pdelta, self.act_mdelta = t(xdelta), t(pdelta), t(mdelta)
        self.act_need_col, self.act_need_amt = t(need_col, torch.long), t(need_amt)
        self.act_kind, self.act_hand, self.act_tech = t(a_kind, torch.long), t(a_hand, torch.long), t(a_tech, torch.long)
        self.act_cn = t(a_cn, torch.long)
        self.act_chest, self.act_elec = t(a_chest, torch.bool), t(a_elec, torch.bool)
        self.act_isres, self.act_res, self.act_silo = t(a_isres, torch.bool), t(a_res, torch.long), t(a_silo, torch.bool)
        self.act_electrify = t(a_electrify, torch.bool)
        self.act_pool, self.act_miner, self.act_full = t(a_pool, torch.long), t(a_miner, torch.bool), t(a_full, torch.bool)

        # ---- domain randomisation layout: slots (wells) | ore per slot | pole line | well yield | burner share | hand pools
        cfg = self.cfg
        lo, hi, integer = [], [], []
        for r, name in enumerate(RESOURCES):
            a, b = _range(cfg.slots, name) if self.res_solid[r] else cfg.oil_wells
            lo.append(a); hi.append(b); integer.append(True)
        for r, name in enumerate(RESOURCES):
            a, b = _range(cfg.slot_ore, name) if self.res_solid[r] else (0.0, 0.0)
            lo.append(a); hi.append(b); integer.append(False)
        for name in RESOURCES:
            a, b = _range(cfg.pole_line, name)
            lo.append(a); hi.append(b); integer.append(True)
        lo.append(cfg.oil_yield[0]); hi.append(cfg.oil_yield[1]); integer.append(False)
        lo.append(cfg.burner_share[0]); hi.append(cfg.burner_share[1]); integer.append(False)
        for _name in self.pool_targets:
            lo.append(cfg.wood[0]); hi.append(cfg.wood[1]); integer.append(True)
        if any(b < a for a, b in zip(lo, hi)):
            raise ValueError("SimConfig: a randomisation range has hi < lo")
        if not 0.0 < cfg.burner_share[0] <= cfg.burner_share[1] <= 1.0:
            raise ValueError("SimConfig.burner_share must lie in (0, 1]")
        self.dr_lo, self.dr_hi = t(lo), t(hi)
        self.dr_int = t(integer, torch.bool)
        self.OIL = [r for r in range(self.NRES) if not self.res_solid[r]][0]  # the one fluid resource
        # well depletion (SimConfig.oil_depletion): yield one second of a pumpjack's work takes at 100 % or more, the floor as a share of
        # 100 %, and the most wells an env can have
        self.deplete = bool(cfg.oil_depletion)
        self.pump_kinds = t(np.flatnonzero(ymask), torch.long)
        if self.deplete:
            res = s.gd.resources[RESOURCES[self.OIL]]
            cycles = rate[np.flatnonzero(ymask)]  # pumpjack cycles per machine-second (mining speed / mining time)
            if not res.infinite or len(cycles) == 0 or np.ptp(cycles) > 0:
                raise ValueError(f"SimConfig.oil_depletion: {res.name} is not an infinite resource, or its pumpjack kinds differ in speed")
            self.well_k = res.infinite_depletion_amount * float(cycles[0]) / res.normal
            self.well_fmin = res.minimum / res.normal
            self.W = int(max(cfg.oil_wells))
        self.oil_F = len(cfg.oil_fields)
        if self.oil_F < 1 or min(cfg.oil_fields) < 0 or abs(sum(cfg.oil_fields) - 1.0) > 1e-6:
            raise ValueError("SimConfig.oil_fields must be the probabilities of 1, 2, ... oil fields (they sum to 1)")
        if not 1 <= cfg.oil_field_line[0] <= cfg.oil_field_line[1]:
            raise ValueError("SimConfig.oil_field_line must be a range of pole counts")
        if not 0.0 <= cfg.oil_fill_share <= 1.0 or not 1 <= cfg.oil_fill_tiles[0] <= cfg.oil_fill_tiles[1]:
            raise ValueError("SimConfig.oil_fill_share must be a probability and SimConfig.oil_fill_tiles a range of landfill tiles")
        self._fill = bool(s.landfill)  # MacroSpec(landfill=True): the landfill of a pole line across water is modelled
        self.FILL = s.item_index[LANDFILL_ITEM] if self._fill else -1  # its stock column
        self.res_solid_t = t(self.res_solid, torch.bool)
        self.start_stock = t(s.start_stock)

        # ---- layout of the packed tensors used by the sub-step loop
        # S (mutated by sub-steps): extended stock X | machine-seconds worked in this step | fuel burnt | hand deliveries
        self.sX, self.sXI = slice(0, J), slice(0, I)
        self.sCYC = slice(J, J + KX)
        self.sFB = slice(J + KX, J + KX + NF)
        self.sHP = slice(J + KX + NF, J + KX + NF + I)
        self.WS = J + KX + NF + I
        # C (constant during a step): flow machine counts | caps | electric draw, burner fuel power (MW) | scalars
        self.cMF, self.cCAP = slice(0, KX), slice(KX, KX + J)
        self.cPW = slice(KX + J, 3 * KX + J)
        self.cDRAIN, self.cPCAP, self.cERES = 3 * KX + J, 3 * KX + J + 1, 3 * KX + J + 2
        self.WC = 3 * KX + J + 3
        self.WCT = self.WC
        if self._jobs:  # the job that completes inside a step (_plan_completion): when | stock effects | ore effect | constants after it
            p = self.WC
            self.cJB, self.cPKS = p, slice(p + 1, p + 1 + I)
            self.cPKA, self.cPKC, self.cPKR = p + 1 + I, p + 2 + I, p + 3 + I
            self.cC2 = slice(p + 4 + I, p + 4 + I + self.WC)
            self.WCT = p + 4 + I + self.WC
        # REC (observables of each env's last sub-step): activity of every kind | demand, delivered (MW)
        self.WR = KX + 2

    def _alloc(self) -> None:
        B, dev = self.num_envs, self.device
        z = lambda *shape, dtype=_F32: torch.zeros(B, *shape, device=dev, dtype=dtype)
        self.S, self.C, self.REC = z(self.WS), z(self.WCT), z(self.WR)
        for block in ((self.C,) if not self._jobs else (self.C, self.C[:, self.cC2])):  # (the block of C2: the same static columns)
            cap = block[:, self.cCAP]
            cap[:] = _BIG
            cap[:, self.RKT] = float(self.spec.rocket_parts_required)
        self.QF = torch.full((B, CRAFT_QUEUE_MAX), _SENT, device=dev, dtype=torch.long)  # completion ticks
        self.QG = z(CRAFT_QUEUE_MAX, self.I)  # what each queue entry delivers
        self.machines = z(self.K)
        self.produced, self.consumed = z(self.I), z(self.I)
        self.tech_done = z(self.T, dtype=torch.bool)
        self.research_cur = torch.full((B,), -1, device=dev, dtype=torch.long)
        # research units an interrupted technology was left with (spec.research_switch; all zero without it: the
        # progress of the current research is the pseudo item RES, and a research that cannot be left has no other)
        self.research_left = z(self.T)
        self.tick = z(dtype=torch.long)
        self.launched, self.launching = z(dtype=torch.bool), z(dtype=torch.bool)
        self.electrified = z(self.NRES, dtype=torch.bool)  # an electric machine already stands on the patch
        self.slots, self.slot_ore, self.pole_len = z(self.NRES), z(self.NRES), z(self.NRES)  # per RESOURCES (wells for crude oil)
        # oil fields (SimConfig.oil_fields): wells up to and including each field | pole line of each field | fields whose line is paid
        self.oil_cum, self.oil_line, self.oil_paid = z(self.oil_F), z(self.oil_F), z()
        self.oil_fill = z(self.oil_F)  # landfill tiles of each field's line (0: the field is not across water; always 0 for the first)
        self.oil_yield, self.burner_share = z(), z()
        self.ratemod = torch.ones(B, self.K, device=dev)  # per-env output multiplier (well yield)
        if self.deplete:  # yield of every well (the pumpjacks stand on the first ones) and the floor it cannot go below
            self.well_y, self.well_floor = z(self.W), z(self.W)
            self.well_idx = torch.arange(self.W, device=dev, dtype=_F32)
        self.working = z(self.K)
        self.p_demand, self.p_sat = z(), torch.ones(B, device=dev)
        self.last_valid = torch.ones(B, device=dev, dtype=torch.bool)  # did the last action pass the sim's own checks
        self.invalid_count = z(dtype=torch.long)  # actions ignored since the episode started
        if self._jobs:  # the one pending job of the one builder (docs/SIM.md section 14); no tensor of it exists without a table
            self.pend_active = z(dtype=torch.bool)
            self.pend_cls = z(dtype=torch.long)  # 0 build | 1 connect | 2 remove | 3 housekeeping
            self.pend_aid = z(dtype=torch.long)  # the action id that started it (RawObs.pending_job)
            self.pend_row = z(dtype=torch.long)  # row of the bound table the job was drawn from
            self.pend_k = z(dtype=torch.long)  # kind of a build or a remove
            self.pend_start, self.pend_due = z(dtype=torch.long), z(dtype=torch.long)  # absolute ticks
            self.pend_ok = z(dtype=torch.bool)  # the success draw, made at the start
            self.pend_plc = z()  # mean placements of the bucket drawn from (for the skill record)
            self.pend_items = z(self.I)  # build, connect: the bill (back to the stock on a failure); remove: what comes back on success
            self.pend_gain = z(self.I)  # build, connect: the surplus of the hand crafts of the plan (to the stock on a success)
            # bill v2: the parts a BUILD was not charged (MacroCodec.bill_waived) stay with the standing cells of its kind, and a REMOVE
            # returns the bill less them: what was charged comes back, whatever the technologies are by then
            # (kept for the W items a bill can waive, MacroSpec.bill_waivable: the inserter and the chest)
            W = int(self.spec.bill_waivable.sum())  # (their columns: self.waiv_cols)
            self.pend_waived = z(W)  # build: the parts this job is not charged; remove: the uncharged parts this job leaves out
            self.unpaid = z(self.K, W) if self.spec.bill else None  # [B, K, W] uncharged parts in the standing cells of each kind
            self._mid = z(dtype=torch.bool)  # the pending job completes inside this step (its effects are applied at a sub-step boundary)
            if self.spec.connect:
                self.cn_u = z(len(self.spec.connect_items))  # per target: the uniform draw of the run length of CONNECT, fixed at reset
            self.skill_rec = z(self.K, len(SKILL_RECORD))
            self.occ_ticks, self.hk_ticks = z(dtype=torch.long), z(dtype=torch.long)  # builder time committed to jobs / of it housekeeping
            self.hk_backlog_ticks = z(dtype=torch.long)  # housekeeping that has arrived and not yet been done (docs/SIM.md section 14.3)
            self.connected = z(dtype=torch.long)  # successful CONNECT jobs
            self.borrowed_draws = z(dtype=torch.long)  # draws that used a borrowed bucket (too few jobs behind their own)
            self.job_time_scale, self.job_p_scale = torch.ones(B, device=dev), torch.ones(B, device=dev)
            self._job_started = z(dtype=torch.bool)
            self._u = z(6)  # this step's uniform draws: column 0 the duration, 1 the success; 2 to 5 are unused (housekeeping draws its own)

    def _build_jobs(self) -> None:
        self.dur = None
        if not self._jobs:
            return
        s, dev = self.spec, self.device
        self.dur = BoundDurations(self.duration_table, s, dev)
        self._tscale = _pair(self.cfg.job_time_scale, "job_time_scale")
        self._pscale = _pair(self.cfg.job_success_scale, "job_success_scale")
        if not 0.0 < self.cfg.skill_alpha <= 1.0:
            raise ValueError("SimConfig.skill_alpha must lie in (0, 1]")
        t = lambda a, dtype=_F32: torch.as_tensor(np.asarray(a), device=dev, dtype=dtype)
        self.kind_removable = t(s.kind_removable, torch.bool)
        # what a REMOVE returns a share of: the bill of the kind under ``bill`` (MacroSpec.kind_bill), else the machine's item alone,
        # which is all a BUILD without ``bill`` takes (the chest and poles it takes are not part of the cell)
        rm_bill = s.kind_bill.copy() if s.bill else np.zeros_like(s.kind_bill)
        if not s.bill:
            rm_bill[np.arange(s.n_kinds), s.kind_item] = 1.0
        self.rm_bill = t(rm_bill)
        self.waiv_cols = t(np.nonzero(s.bill_waivable)[0], torch.long)  # the items a bill can waive (bill v2)
        self.rm_bill_w = self.rm_bill.index_select(1, self.waiv_cols)  # [K, W]
        if s.connect:
            self._build_connect()

    def _build_connect(self) -> None:
        """The static tables of CONNECT's route and run (``_connect_view``), derived from the spec's tables and GameData: per target the
        kinds that make it and the kinds that use it (recipe ingredients, lab packs, turret ammunition and fluids, fuel of burner machines
        and boilers, the boilers' water, the electric machines for power), the table's mean pieces of its mover per machine-count bucket,
        and the ranges of the draws."""
        s, dev, gd = self.spec, self.device, self.spec.gd
        K, C = s.n_kinds, len(s.connect_items)
        src, dst = np.zeros((K, C), np.float32), np.zeros((K, C), np.float32)
        for c, name in enumerate(s.connect_items):
            if name == POWER_TARGET:
                src[s.generator_kinds, c] = 1.0
                dst[:, c] = s.kind_is_electric
                continue
            i = s.item_index[name]
            src[:, c] = s.kind_out[:, i] > 0
            dst[:, c] = s.kind_in[:, i] > 0
            for kind in s.kinds:
                uses = ((kind.role == "lab" and name in gd.lab_inputs) or (kind.role == "turret" and name in set(AMMO_PRIORITY) | set(TURRET_FLUID_PRIORITY))
                        or ((gd.machines[kind.machine].energy_source == "burner" or kind.role == "boiler") and name in FUEL_PRIORITY)
                        or (kind.role == "boiler" and name in CONNECT_ALWAYS))
                dst[kind.index, c] = max(dst[kind.index, c], float(uses))
        t = lambda a, dtype=_F32: torch.as_tensor(np.asarray(a), device=dev, dtype=dtype)
        self.cn_src, self.cn_dst = t(src), t(dst)
        self.cn_tab = self.dur.items[self.dur.row_connect][:, t(s.connect_mover, torch.long)]  # [buckets, C] the table's mean pieces
        self.cn_is_power = t([n == POWER_TARGET for n in s.connect_items], torch.bool)
        lg = lambda pair: tuple(float(np.log(x)) for x in pair)
        self.cn_lti, self.cn_lsp = lg(_pair(self.cfg.connect_tiles, "connect_tiles")), lg(_pair(self.cfg.connect_spread, "connect_spread"))
        self.cn_pole = _range(self.cfg.pole_line, "default")

    def job_meta(self) -> dict:
        """What a checkpoint or a result header records of the job model (docs/SIM.md section 14): the table's hash and label, the
        SimConfig ranges, and whether a variant spec plays the flat build time.  The table is not part of the spec fingerprint;
        ``durations.warn_on_mismatch`` compares two of these."""
        ranges = None
        if self._jobs:
            ranges = {"job_time_scale": list(self._tscale), "job_success_scale": list(self._pscale), "skill_alpha": self.cfg.skill_alpha}
            if self.spec.connect:  # the run of CONNECT is part of the job model
                ranges.update(connect_tiles=list(_pair(self.cfg.connect_tiles, "connect_tiles")),
                              connect_spread=list(_pair(self.cfg.connect_spread, "connect_spread")), connect_poles=list(self.cn_pole))
        return {"duration_table": self.duration_table.meta() if self._jobs else None,
                "flat_build_time": bool(self.spec.logistics) and not self._jobs, "ranges": ranges}

    def builder_busy_share(self) -> torch.Tensor:
        """[B] share of the elapsed game time the builder was committed to jobs (the courier's busy share of the job log); the part of
        it that was housekeeping is ``hk_ticks / tick``.  A job's ticks are counted when it starts, so near the end of an episode
        the share can run ahead of the clock; it is clipped to 1."""
        return (self.occ_ticks.float() / self.tick.clamp(min=1).float()).clamp_(max=1.0)

    # ================================================================== views
    @property
    def X(self) -> torch.Tensor:
        """[B, J] extended stock (a view): items | research progress | rocket parts | ground | pools | pad."""
        return self.S[:, self.sX]

    @property
    def stock(self) -> torch.Tensor:
        """[B, I] the stockpile with its fractional amounts (a view)."""
        return self.S[:, self.sXI]

    @property
    def ground(self) -> torch.Tensor:
        """[B, 5] ore left per RESOURCES (crude-oil: summed well yield) (a view)."""
        return self.S[:, self.G0:self.G0 + self.NRES]

    def whole_stock(self) -> torch.Tensor:
        """[B, I] what the agent sees and can spend: whole items, exact fluid amounts."""
        st = self.S[:, self.sXI]
        return torch.where(self.is_fluid, st, torch.floor(st + _WHOLE))

    # ------------------------------------------------------------------ oil wells (SimConfig.oil_depletion)
    def _set_wells(self, ids, wells: torch.Tensor, y: torch.Tensor) -> None:
        """Fresh wells: ``wells`` [n] of them with the yields ``y`` [n, W] (the rest of the row is zero); each gets its floor."""
        on = self.well_idx < wells.unsqueeze(-1)  # (ids may be one env: then wells is a scalar and y is [W])
        self.well_y[ids] = torch.where(on, y, torch.zeros_like(y))
        self.well_floor[ids] = self.well_fmin * y.clamp(min=1.0)

    def _pumped_yield(self, n: torch.Tensor) -> torch.Tensor:
        """[B] summed yield of the first ``n`` [B] wells: those the pumpjacks stand on."""
        return (self.well_y * (self.well_idx < n.unsqueeze(1))).sum(1)

    def _deplete_wells(self, CYC: torch.Tensor) -> None:
        """The step's pumping takes from the wells under the pumpjacks.  ``CYC`` [B, KX] holds the machine-seconds the kinds worked, the
        pumpjacks' weighted by the summed yield (``_fill_constants``): divided by it, the seconds every pumpjack worked.  A second of
        work takes ``well_k`` x min(yield, 1): above 100 % a cycle gives more oil for the same depletion, below it the cycles slow
        down (measured in the game, docs/SIM.md section 6)."""
        n = self.machines.index_select(1, self.pump_kinds).sum(1)
        on = self.well_idx < n.unsqueeze(1)
        ysum = (self.well_y * on).sum(1)
        sec = CYC.index_select(1, self.pump_kinds).sum(1) / ysum.clamp(min=_TINY) * (ysum > 0)
        y = self.well_y
        down = torch.maximum(self.well_floor, y - self.well_k * sec.unsqueeze(1) * y.clamp(max=1.0))
        self.well_y = torch.where(on, torch.minimum(y, down), y)
        self.S[:, self.G0 + self.OIL] = self.well_y.sum(1)  # what the agent sees: the summed yield of all wells, as the real backend reports it

    # ================================================================== reset
    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        dev = self.device
        if env_ids is None:
            ids, n = slice(None), self.num_envs
        else:
            ids = torch.as_tensor(env_ids, device=dev).long().flatten()
            n = ids.numel()
            if n == 0:
                return
        NRES = self.NRES
        if self.cfg.randomize:
            u = torch.rand(n, self.dr_lo.numel(), generator=self._gen).to(dev)
        else:
            u = torch.full((n, self.dr_lo.numel()), 0.5, device=dev)
        span = self.dr_hi - self.dr_lo
        val = torch.where(self.dr_int, torch.minimum(torch.floor(self.dr_lo + u * (span + 1.0)), self.dr_hi),
                          self.dr_lo + u * span)
        slots, slot_ore, poles = val[:, :NRES], val[:, NRES:2 * NRES], val[:, 2 * NRES:3 * NRES]
        yld, share = val[:, 3 * NRES], val[:, 3 * NRES + 1]
        pools = val[:, 3 * NRES + 2:]
        solid = self.res_solid_t
        rows = torch.zeros(n, self.WS, device=dev)
        rows[:, self.sXI] = self.start_stock
        # solid resources: ore in the ground = slots x ore per slot; fluid ones: summed yield of the wells (constant unless oil_depletion)
        rows[:, self.G0:self.G0 + NRES] = torch.where(solid, slots * slot_ore, slots * yld.unsqueeze(1))
        rows[:, self.POOL0:self.KP0] = pools  # (no drill yet: the kinds' reach columns start at 0)
        rows[:, self.PAD] = 1.0
        self.S[ids] = rows
        self.slots[ids] = slots
        self.slot_ore[ids] = slot_ore
        self.pole_len[ids] = poles
        if self.oil_F > 1:
            self._sample_oil_fields(ids, n, slots[:, self.OIL], poles[:, self.OIL])
        self.oil_yield[ids] = yld
        self.burner_share[ids] = share
        self.ratemod[ids] = 1.0 + self.yield_mask * (yld.unsqueeze(1) - 1.0)
        if self.deplete:
            self._set_wells(ids, slots[:, self.OIL], yld.unsqueeze(1).expand(-1, self.W))
        self.machines[ids] = 0.0
        self.produced[ids] = 0.0
        self.consumed[ids] = 0.0
        self.tech_done[ids] = False
        self.research_cur[ids] = -1
        self.research_left[ids] = 0.0
        self.tick[ids] = 0
        self.QF[ids] = _SENT
        self.launched[ids] = False
        self.launching[ids] = False
        self.electrified[ids] = False
        self.working[ids] = 0.0
        self.p_demand[ids] = 0.0
        self.p_sat[ids] = 1.0
        self.last_valid[ids] = True
        self.invalid_count[ids] = 0
        if self._jobs:
            self.pend_active[ids] = False
            self.pend_items[ids] = 0.0
            self.pend_gain[ids] = 0.0
            self.pend_waived[ids] = 0.0
            if self.unpaid is not None:
                self.unpaid[ids] = 0.0
            if self.spec.connect:  # the run lengths of this episode's CONNECT targets (the seeded state the mask and the charge both read)
                nc = len(self.spec.connect_items)
                self.cn_u[ids] = torch.rand(n, nc, generator=self._cgen).to(dev) if self.cfg.randomize else torch.full((n, nc), 0.5, device=dev)
            self.skill_rec[ids] = 0.0
            self.occ_ticks[ids] = 0
            self.hk_ticks[ids] = 0
            self.hk_backlog_ticks[ids] = 0
            self.connected[ids] = 0
            self.borrowed_draws[ids] = 0
            uu = torch.rand(n, 2, generator=self._jgen).to(dev) if self.cfg.randomize else torch.full((n, 2), 0.5, device=dev)
            self.job_time_scale[ids] = self._tscale[0] + uu[:, 0] * (self._tscale[1] - self._tscale[0])
            self.job_p_scale[ids] = self._pscale[0] + uu[:, 1] * (self._pscale[1] - self._pscale[0])
        if self.threat is not None:
            self.threat.reset(ids, n)

    def close(self) -> None:
        pass

    # ================================================================== observation
    def _spots_free(self) -> torch.Tensor:
        """[B, 5] drill slots (wells) without a machine: burner and electric drills share the slots."""
        return self.slots - self.machines @ self.kind_res_onehot

    def _unclaimed_ore(self) -> torch.Tensor:
        """[B, 5] ore in the ground that is within reach of no standing drill (the reach is pooled per miner kind).  Hand mining and
        the drills take from the ground, the drills from their reach as well, so this only falls by hand mining and by a new drill."""
        reach = self.S[:, self.KP0:self.PAD] @ self.kind_res_onehot[self.miner_kinds]
        return (self.S[:, self.G0:self.G0 + len(RESOURCES)] - reach).clamp_(min=0.0)

    def _pole_need(self) -> torch.Tensor:
        """[B, K] poles the next placement of each kind consumes (MACRO_SPEC section 6)."""
        line = self._res_line()
        need = torch.where(self.kind_is_res, line.index_select(1, self.kind_res), torch.ones_like(self.machines))
        return need * self.kind_is_electric

    def _res_line(self) -> torch.Tensor:
        """[B, NRES] poles the next electric machine on each resource takes: the patch's pole line for the first, one pole after it.
        With several oil fields (``SimConfig.oil_fields``) the first pumpjack of EVERY field takes that field's line."""
        line = torch.where(self.electrified, torch.ones_like(self.pole_len), self.pole_len)
        if self.oil_F > 1:
            n = self.machines @ self.kind_res_onehot[:, self.OIL]  # pumpjacks standing; the fields are filled in order
            # the field of the pumpjack placed last has its line (kept when the enemy destroys pumpjacks)
            last = (self.oil_cum <= (n - 1.0).unsqueeze(1)).sum(1).to(_F32) + 1.0
            self.oil_paid = torch.maximum(self.oil_paid, torch.where(n >= 1.0, last, torch.zeros_like(n)))
            j = (self.oil_cum <= n.unsqueeze(1)).sum(1).clamp(max=self.oil_F - 1)  # field of the next pumpjack
            own = self.oil_line.gather(1, j.unsqueeze(1))[:, 0]
            line = line.clone()
            line[:, self.OIL] = torch.where(j.to(_F32) < self.oil_paid, torch.ones_like(own), own)
        return line

    def _oil_fill_next(self) -> torch.Tensor:
        """[B] landfill tiles the next pumpjack takes (``MacroSpec(landfill=True)``): those of its field's line while that line is not
        paid, as the poles of the line are; zeros with one oil field."""
        if not self._fill or self.oil_F == 1:
            return torch.zeros_like(self.oil_yield)
        self._res_line()  # (brings oil_paid up to date)
        n = self.machines @ self.kind_res_onehot[:, self.OIL]
        j = (self.oil_cum <= n.unsqueeze(1)).sum(1).clamp(max=self.oil_F - 1)
        own = self.oil_fill.gather(1, j.unsqueeze(1))[:, 0]
        return torch.where(j.to(_F32) < self.oil_paid, torch.zeros_like(own), own)

    def _fill_need(self) -> torch.Tensor:
        """[B, K] landfill tiles the next placement of each kind consumes: the pumpjack kinds', see ``_oil_fill_next``."""
        jack = (self.kind_is_res & (self.kind_res == self.OIL) & self.kind_is_electric).to(_F32)
        return self._oil_fill_next().unsqueeze(1) * jack.unsqueeze(0)

    def _sample_oil_fields(self, ids, n: int, wells: torch.Tensor, first_line: torch.Tensor) -> None:
        """Split the ``wells`` [n] of the envs ``ids`` among 1 .. F fields and draw the pole lines of the further fields."""
        F, dev = self.oil_F, self.device
        lo, hi = self.cfg.oil_field_line
        probs = torch.as_tensor(self.cfg.oil_fields, device=dev, dtype=_F32)
        if self.cfg.randomize:
            r = torch.rand(n, 2 * F, generator=self._gen).to(dev)
            nf = 1 + torch.searchsorted(probs.cumsum(0)[:-1].contiguous(), r[:, 0].contiguous(), right=True)
            share, lines = r[:, 1:F + 1] + 0.25, torch.minimum(torch.floor(lo + r[:, F + 1:] * (hi - lo + 1.0)), torch.full_like(r[:, F + 1:], hi))
        else:
            nf = torch.full((n,), int(probs.argmax()) + 1, device=dev)
            share, lines = torch.ones(n, F, device=dev), torch.full((n, F - 1), float(round((lo + hi) / 2)), device=dev)
        nf = torch.minimum(nf.to(_F32), wells.clamp(min=1.0))  # a field has at least one well
        j = torch.arange(F, device=dev, dtype=_F32).unsqueeze(0)
        active = j < nf.unsqueeze(1)
        share = share * active
        cum = torch.round(wells.unsqueeze(1) * share.cumsum(1) / share.sum(1, keepdim=True))
        cum = torch.minimum(torch.maximum(cum, j + 1.0), wells.unsqueeze(1) - (nf.unsqueeze(1) - 1.0 - j))  # one well each, in order
        cum = torch.where(j >= nf.unsqueeze(1) - 1.0, wells.unsqueeze(1), cum)  # the last field ends with the last well
        self.oil_cum[ids] = cum
        self.oil_line[ids] = torch.cat([first_line.unsqueeze(1), lines], 1)
        self.oil_paid[ids] = 0.0
        if self._fill:  # which further fields lie across water, and the landfill their lines take (a stream of its own: the maps above are not shifted)
            lo, hi = self.cfg.oil_fill_tiles
            if self.cfg.randomize:
                u = torch.rand(n, 2 * (F - 1), generator=self._fgen).to(dev)
                across = u[:, :F - 1] < self.cfg.oil_fill_share
                tiles = torch.minimum(torch.floor(lo + u[:, F - 1:] * (hi - lo + 1.0)), torch.full_like(u[:, F - 1:], hi))
            else:
                across = torch.full((n, F - 1), self.cfg.oil_fill_share >= 0.5, device=dev)
                tiles = torch.full((n, F - 1), float(round((lo + hi) / 2)), device=dev)
            self.oil_fill[ids] = torch.cat([torch.zeros(n, 1, device=dev), tiles * (across & active[:, 1:])], 1)

    def _rocket_ready(self, parts: torch.Tensor) -> torch.Tensor:
        return (parts >= float(self.spec.rocket_parts_required) - 1e-3) & ~self.launched

    @staticmethod
    def _seconds(ticks: torch.Tensor) -> torch.Tensor:
        """Ticks -> float32 seconds, bit-identical on cpu and cuda (float32 division by a constant is not)."""
        return (ticks.to(torch.float64) / TICKS_PER_SECOND).to(_F32)

    def raw(self) -> RawObs:
        """A snapshot (fresh tensors) of the state of every env."""
        X = self.S[:, self.sX]
        ground = X[:, self.G0:self.G0 + self.NRES].clone()
        spots_free = self._spots_free()
        site_res = (spots_free >= 1.0) & (ground > 0)  # [B, NRES]
        site_ok = ~self.kind_is_res | site_res.index_select(1, self.kind_res)
        cur = self.research_cur
        cost = self.tech_cost[cur.clamp(min=0)]
        frac = torch.where(cur >= 0, X[:, self.RES] / cost.clamp(min=1.0), torch.zeros_like(cost)).clamp_(max=1.0)
        # per technology: what an interrupted one was left with, and the current one's progress (its own entry is 0)
        progress = self.research_left / self.tech_cost.clamp(min=1.0) + (cur.unsqueeze(1) == self.tech_ids) * frac.unsqueeze(1)
        active = self.QF < _SENT
        last = torch.where(active, self.QF, self.tick.unsqueeze(1)).amax(1)
        st = self.machines @ self.kstat
        fuel_ok = (X.index_select(1, self.fuel_cols) > 0).any(1)
        pcap = torch.minimum(st[:, 3], st[:, 4]) * ((st[:, 5] > 0) & fuel_ok)
        parts = X[:, self.RKT].clone()
        th = self.threat
        spec = self.spec
        zeros = lambda *shape: parts.new_zeros(parts.shape[0], *shape)  # (fields of MacroSpec(logistics=...): see below)
        cn_ok, cn_need = self._connect_view() if (self._jobs and spec.connect) else (None, None)  # (None: not reported)
        return RawObs(
            t=self._seconds(self.tick),
            stock=self.whole_stock(), produced=self.produced.clone(), consumed=self.consumed.clone(),
            machines=self.machines.clone(), working=self.working.clone(),
            tech_done=self.tech_done.clone(), research_cur=cur.clone(), research_frac=frac, tech_progress=progress,
            queue_len=active.sum(1), queue_time=self._seconds((last - self.tick).clamp_(min=0)),
            power_cap=pcap / _MW, power_demand=self.p_demand / _MW, power_sat=self.p_sat.clone(),
            ore=ground, spots_free=spots_free,
            mine_ok=X.index_select(1, self.mine_cols) >= self.mine_yield - _WHOLE,
            site_ok=site_ok, pole_need=self._pole_need(), **({"landfill_need": self._fill_need()} if self._fill else {}),
            rocket_parts=parts, rocket_ready=self._rocket_ready(parts),
            launched=self.launched.clone(),
            evolution=th.evolution() if th is not None else torch.zeros_like(parts),
            kills=th.kills.clone() if th is not None else torch.zeros_like(parts),
            losses=th.losses.clone() if th is not None else torch.zeros_like(parts),
            # The measured features of the logistics variant: the simulator has no model of them yet (wave 1 is the variant's
            # plumbing; the skill-outcome overlay is fitted from job logs in wave 2, docs/LEARNED_LOGISTICS.md section 5), so
            # they read "not measured" (zero) in every spec, the variants included.
            idle_cause=zeros(spec.n_kinds, len(IDLE_CAUSES)), flow_eta=zeros(spec.n_items), site_dist=zeros(spec.n_kinds),
            ore_dist=zeros(len(RESOURCES)), water_dist=zeros(), base_extent=zeros(2),
            # with a duration table (slice M) these two are the simulator's own: the skill record of the jobs it drew, and the
            # seconds until the builder is free; without one "not measured" (zero), as in wave 1
            skill_record=self.skill_rec.clone() if self._jobs else zeros(spec.n_kinds, len(SKILL_RECORD)),
            builder_busy=(self._seconds((self.pend_due - self.tick).clamp(min=0)) * self.pend_active) if self._jobs else zeros(),
            link_tiles=zeros(), entities_per_pack=zeros(),
            # the job fields of the spec's settings (docs/MACRO_SPEC.md 10.8): the action on the builder, CONNECT's route and run
            pending_job=self._pending_job() if self._jobs else None, connect_ok=cn_ok, connect_need=cn_need,
        )

    # ================================================================== step
    def step(self, actions: torch.Tensor) -> None:
        a = torch.as_tensor(actions, device=self.device).long()
        # every env draws every step, whoever builds.  The housekeeping draw takes from the same generator, and torch.poisson uses a number of
        # values that depends on the rates of the whole batch: with housekeeping rates above zero, a draw of one env therefore depends on
        # what the other envs have built (reproducible for a seed and a batch, not env by env)
        if self._jobs:
            self._u = torch.rand(self.num_envs, 6, generator=self._jgen).to(self.device)
        self._apply_actions(a)
        self._prepare(a)
        self._advance(a)
        self._finish(a)

    # ------------------------------------------------------------------ instantaneous part of the actions
    def _apply_actions(self, a: torch.Tensor) -> None:
        """Effects at the moment of the action.  The preconditions of ``MacroCodec.action_mask`` are
        checked again on the simulator's own state; an action that fails them changes nothing
        (time still passes) and is counted in ``invalid_count``."""
        I, codec = self.I, self.codec
        X = self.S[:, self.sX]
        typ = self.act_type[a]
        is_mine, is_craft, is_build, is_res, is_launch = typ == 1, typ == 2, typ == 3, typ == 4, typ == 5
        # ---- MINE and BUILD share the test "enough of one stock column" (pool for MINE, machine item for BUILD)
        have = X.gather(1, self.act_need_col[a].unsqueeze(1))[:, 0] >= self.act_need_amt[a] - _WHOLE
        k = self.act_kind[a]
        # chest for mining drills: first available type of CHEST_PRIORITY
        chest_have = X.index_select(1, self.chest_cols) >= 1.0 - _WHOLE
        chest_first = chest_have & (chest_have.cumsum(1) == 1)
        needs_chest = self.act_chest[a]
        # poles: `pole_need` of the first type of POLE_PRIORITY with enough in stock
        res = self.act_res[a].unsqueeze(1)
        one = torch.ones_like(self.oil_yield)
        line = self._res_line().gather(1, res)[:, 0]
        isres = self.act_isres[a]
        npole = torch.where(isres, line, one) * self.act_elec[a]
        pole_have = X.index_select(1, self.pole_cols) >= npole.unsqueeze(1) - _WHOLE
        pole_first = pole_have & (pole_have.cumsum(1) == 1)
        if self._fill:  # landfill under the poles of a line across water: the next pumpjack's, in stock
            nfill = self._oil_fill_next() * (isres & (res[:, 0] == self.OIL)) * self.act_elec[a]
            fill_have = X[:, self.FILL] >= nfill - _WHOLE
        site = (self._spots_free().gather(1, res)[:, 0] >= 1.0) & (X.gather(1, self.G0 + res)[:, 0] > 0)
        st = self.machines @ self.kstat
        mine = is_mine & have
        if self._jobs:  # hand mining is the builder's work too: the codec masks MINE while it is busy, so the simulator refuses it
            mine = mine & ~self.pend_active
        plan = None
        if self.spec.bill:  # the bill of the cell (docs/MACRO_SPEC.md 10.3), planned by the codec as its mask does, replaces the three stock clauses
            whole = self.whole_stock()
            plan = codec.build_execute(whole, self.tech_done, k, pole_need=self._pole_need(), machines=self.machines, power_sat=self.p_sat)
            waived = codec.bill_waived(whole, self.tech_done, k, pole_need=self._pole_need(), machines=self.machines, power_sat=self.p_sat)  # (on the stock and the machines the plan saw)
            clause = plan[0]
        else:
            clause = have & (~needs_chest | chest_have.any(1)) & ((npole <= 0) | pole_have.any(1))
            if self._fill:
                clause = clause & fill_have
        build = (is_build & clause
                 & (~isres | site) & (~self.act_silo[a] | (st[:, 7] < 1))
                 & codec.kinds_unlocked(self.tech_done).gather(1, k.unsqueeze(1))[:, 0])
        if self._jobs:  # one builder: a job in flight refuses another (slice N's mask clause makes this unreachable from the codec)
            build = build & ~self.pend_active
        okf = (mine if self.spec.bill else (mine | build)).to(_F32).unsqueeze(1)  # (under ``bill`` the plan takes the BUILD's items)
        bf = build.to(_F32).unsqueeze(1)
        X += self.act_xdelta[a] * okf
        self.produced += self.act_pdelta[a] * okf
        if not self._jobs:
            self.machines += self.act_mdelta[a] * bf
        if not self.spec.bill:
            X.index_add_(1, self.chest_cols, -(chest_first & (needs_chest & build).unsqueeze(1)).to(_F32))
            X.index_add_(1, self.pole_cols, -(pole_first.to(_F32) * (npole * bf[:, 0]).unsqueeze(1)))
            if self._fill:
                X[:, self.FILL] -= nfill * bf[:, 0]
        else:  # the plan's consumption leaves the stockpile now (a failed job returns exactly this)
            X[:, :I] -= plan[1] * bf
        if self._jobs:  # the bill is spent now; the machine appears when the job is done (_complete_jobs / _job_edge)
            job_valid = self._start_jobs(a, typ, build, chest_first & (needs_chest & build).unsqueeze(1),
                                         pole_first.to(_F32) * (npole * bf[:, 0]).unsqueeze(1), X, plan[1:] if plan is not None else None,
                                         waived if plan is not None else None)
        else:
            self.electrified |= self.act_electrify[a] & build.unsqueeze(1)
            # a new drill adds the ore under its slot to what the drills of its kind can reach
            reach = self.slot_ore.gather(1, res)[:, 0] * torch.where(self.act_full[a], one, self.burner_share) * (build & self.act_miner[a])
            X.scatter_add_(1, self.act_pool[a].unsqueeze(1), reach.unsqueeze(1))
        # ---- RESEARCH
        tech = self.act_tech[a]
        cur = self.research_cur
        switch = self.spec.research_switch
        free = (cur != tech) if switch else (cur < 0)  # research switching: any technology but the current one; else: none is running
        start = (is_res & free & (st[:, 0] > 0)
                 & codec.tech_available(self.tech_done).gather(1, tech.unsqueeze(1))[:, 0])
        self.research_cur = torch.where(start, tech, cur)
        if switch:
            # the interrupted technology keeps its progress (the pseudo item RES belongs to the current research),
            # the new one continues from what it was left with
            left, new, old = self.research_left, tech.unsqueeze(1), cur.clamp(min=0).unsqueeze(1)
            left.scatter_(1, old, torch.where(start & (cur >= 0), X[:, self.RES], left.gather(1, old)[:, 0]).unsqueeze(1))
            resume = left.gather(1, new)[:, 0]
            X[:, self.RES] = torch.where(start, resume, X[:, self.RES])
            left.scatter_(1, new, torch.where(start, torch.zeros_like(resume), resume).unsqueeze(1))
        else:
            X[:, self.RES] *= (~start).to(_F32)
        # ---- LAUNCH (takes effect after the action's duration)
        self.launching = is_launch & self._rocket_ready(X[:, self.RKT])
        valid = ~(is_mine | is_build | is_res | is_launch | is_craft) | mine | build | start | self.launching
        if self._jobs:  # REMOVE and CONNECT are valid only when they started a job
            valid = (valid & ~((typ == 6) | (typ == 7))) | job_valid
        elif self._rc:  # no job model: REMOVE and CONNECT have no effect here and are refused, not played as no-ops
            valid = valid & ~((typ == 6) | (typ == 7))
        # ---- CRAFT: only the envs that craft go through the hand-crafting planner
        ids = torch.nonzero(is_craft).flatten()
        if ids.numel():
            whole = self.whole_stock().index_select(0, ids)  # plans are made on whole items
            ok, consume, gain, seconds = codec.craft_execute(whole, self.tech_done.index_select(0, ids), self.act_hand[a[ids]])
            qf = self.QF.index_select(0, ids)
            free = qf == _SENT
            ok = ok & free.any(1)
            slot = free.to(torch.int8).argmax(1)  # first free slot
            now = self.tick.index_select(0, ids)
            last = torch.where(free, now.unsqueeze(1), qf).amax(1)  # FIFO: start when the queue has drained
            fin = last + torch.round(seconds * TICKS_PER_SECOND).long().clamp_(min=1)
            consume = consume * ok.to(_F32).unsqueeze(1)
            self.S[ids, :I] = (self.S[ids, :I] - consume).clamp_(min=0.0)
            self.consumed.index_add_(0, ids, consume)
            sel = torch.nonzero(ok).flatten()
            self.QF[ids[sel], slot[sel]] = fin[sel]
            self.QG[ids[sel], slot[sel]] = gain[sel]
            valid[ids] = ok
        self.last_valid = valid
        self.invalid_count += (~valid).long()

    # ------------------------------------------------------------------ per-step constants
    def _prepare(self, a: torch.Tensor) -> None:
        self._fill_constants(self.C, self.machines)
        if self.deplete:  # ratemod is the yield the step's pumpjacks work at, per machine: threat.py divides the machine-seconds by it
            mp = self.machines.index_select(1, self.pump_kinds)  # (a job completing inside the step changes it for the rest: not followed)
            n = mp.sum(1)
            per = torch.where(n > 0, self._pumped_yield(n) / n.clamp(min=1.0), self.well_y[:, 0]).clamp_(min=_TINY)
            self.ratemod[:, self.pump_kinds] = per.unsqueeze(1)
        self.S[:, self.sCYC.start:] = 0.0  # accumulators of this step: machine-seconds, fuel burnt, hand deliveries
        self._DT = self.act_dt[a]  # [B, n_max] seconds of every sub-step
        self._QE = self.tick.unsqueeze(1) + self.act_end[a]  # [B, n_max] tick at the end of every sub-step
        if self._jobs:  # the job that completes inside the step, and the constants after it
            self._plan_completion(a)

    def _fill_constants(self, C: torch.Tensor, m: torch.Tensor) -> None:
        """The step's constants [B, WC] for the machine counts ``m`` (the research, the technologies and the caps' inputs are those of the
        state): into ``C`` (the machines now) or into the block of ``C2`` (the machines after the job that completes inside the step)."""
        K = self.K
        KX = self.KX
        Mf, CAP = C[:, self.cMF], C[:, self.cCAP]
        PW = C[:, self.cPW]
        st = m @ self.kstat  # [B, 9]
        cur = self.research_cur
        onehot = (cur.unsqueeze(1) == self.research_ids).to(_F32)  # [B, NR]
        bonus = self.tech_done.to(_F32) @ self.tech_lab_speed
        Mf[:, :K] = m * self.ratemod
        if self.deplete:  # the pumpjacks stand on the first wells: they work at the summed yield of those
            mp = m.index_select(1, self.pump_kinds)
            n = mp.sum(1)
            Mf[:, self.pump_kinds] = mp * (self._pumped_yield(n) / n.clamp(min=1.0)).unsqueeze(1)
        Mf[:, self.sl_lab] = onehot * (st[:, 0] * (1.0 + bonus)).unsqueeze(1)
        PW[:, :K] = m * self.elec_mw  # MW drawn by every kind when all its machines work
        PW[:, K:KX] = onehot * st[:, 1].unsqueeze(1)
        PW[:, KX:KX + K] = m * self.fuel_mw  # MW of fuel burnt by every burner kind when all its machines work
        drain = st[:, 2]
        has_cur = (cur >= 0).to(_F32)
        full = st[:, 8] + st[:, 1] * has_cur + drain  # MW if every electric machine works
        pcap = torch.minimum(st[:, 3], st[:, 4]) * (st[:, 5] > 0)  # needs an offshore pump
        CAP[:, :self.I] = self.codec.caps(m)
        CAP[:, self.RES] = self.tech_cost[cur.clamp(min=0)] * has_cur
        C[:, self.cDRAIN] = drain
        C[:, self.cPCAP] = pcap
        C[:, self.cERES] = st[:, 6] + torch.minimum(pcap, full)  # the most fuel power that can be burnt

    # ------------------------------------------------------------------ time
    def _advance(self, a: torch.Tensor) -> None:
        S, C, QF, QG, DT, QE, REC = self.S, self.C, self.QF, self.QG, self._DT, self._QE, self.REC
        B = self.num_envs
        nsub = self.act_nsub[a]
        for i0, i1 in self._stages:
            ids = None
            if i0 > 0:  # only the envs whose action lasts longer than i0 sub-steps are still running
                running = nsub > i0
                run = torch.nonzero(running).flatten()
                n = run.numel()
                if n == 0:
                    break
                if n <= self._compact * B:
                    ids = run
            if ids is None:  # masked scheme: finished envs get dt = 0
                for i in range(i0, i1):
                    rec = self._substep(S, C, QF, QG, DT, QE, i, i == i1 - 1)
                if i0 == 0:
                    REC.copy_(rec)
                else:
                    REC.copy_(torch.where(running.unsqueeze(1), rec, REC))
            else:  # gather the running envs, integrate them alone, scatter back
                S_, C_, QF_, QG_, DT_, QE_ = (x.index_select(0, ids) for x in (S, C, QF, QG, DT, QE))
                for i in range(i0, i1):
                    rec = self._substep(S_, C_, QF_, QG_, DT_, QE_, i, i == i1 - 1)
                S.index_copy_(0, ids, S_)
                QF.index_copy_(0, ids, QF_)
                REC.index_copy_(0, ids, rec)

    def _substep(self, S: torch.Tensor, C: torch.Tensor, QF: torch.Tensor, QG: torch.Tensor,
                 DT: torch.Tensor, QE: torch.Tensor, i: int, observe: bool = True) -> torch.Tensor | None:
        """Advance every env of the (sub-)batch by its ``dt`` of sub-step ``i``.  With ``observe`` returns
        [n, KX+2]: the activity of every kind (0..1) and the electric demand / delivery (MW) of this sub-step."""
        n, KX = S.shape[0], self.KX
        X, CYC, FB, HP = S[:, self.sX], S[:, self.sCYC], S[:, self.sFB], S[:, self.sHP]
        dt = DT[:, i:i + 1]  # [n, 1] seconds
        if self._jobs:  # a job that completes at this boundary changes the stock and the constants from here on
            C = self._job_edge(S, C, i)
        want = C[:, self.cMF] * dt  # [n, KX] machine-seconds asked for
        # (1) output room: a product only leaves the machine while stock < cap; several products -> most blocked
        room = (C[:, self.cCAP] - X).clamp_(min=0.0)
        P = want @ self.A_out
        q = room.div_(P.clamp_(min=_TINY)).clamp_(max=1.0)
        g = q.index_select(1, self.out_idx).view(n, KX, self.M_out).amin(2)
        want.mul_(g)
        # fuel in stock (MJ per fuel, in priority order) and the energy of the fuels before each one
        fe = X.index_select(1, self.fuel_cols) * self.fuel_mj
        cum = fe.cumsum(1).sub_(fe)
        if self.reserve_fuel:  # burners first: set aside what they could burn at most in this sub-step
            held = torch.minimum((C[:, self.cERES:self.cERES + 1] * dt).sub(cum).clamp_(min=0.0), fe).div_(self.fuel_mj)
            X.index_add_(1, self.fuel_cols, held.neg())
        # (2) ingredients: fair proportional rationing of every item among the kinds that ask for it
        D = want @ self.A_in
        r = (X / D.clamp_(min=_TINY)).clamp_(0.0, 1.0)
        f = r.index_select(1, self.in_idx).view(n, KX, self.M_in).amin(2)
        u = g * f  # [n, KX] share of the machines that would work at full power
        # (3) electricity and fuel
        pw = torch.bmm(C[:, self.cPW].view(n, 2, KX), u.unsqueeze(2)).squeeze(2)  # MW: electric work | burner fuel
        dem = pw[:, 0] + C[:, self.cDRAIN]
        gen = torch.minimum(dem, C[:, self.cPCAP])  # what the steam engines can deliver
        need = (pw[:, 1] + gen) * dt[:, 0]  # MJ of fuel: burner machines + boilers
        used = torch.minimum(need, fe.sum(1))
        phi = used / need.clamp(min=_TINY)  # share of the fuel demand that is covered
        deliv = phi * gen
        sat = deliv / dem.clamp(min=_TINY)
        scale = torch.where(self.elec_mask, sat.unsqueeze(1), torch.where(self.burn_mask, phi.unsqueeze(1), 1.0))
        ms = want.mul_(f).mul_(scale)  # machine-seconds really worked
        burnt = torch.minimum((used.unsqueeze(1) - cum).clamp_(min=0.0), fe).div_(self.fuel_mj)  # items per fuel
        X.index_add_(1, self.fuel_cols, (held - burnt) if self.reserve_fuel else burnt.neg())
        FB += burnt
        # apply the flows
        X += ms @ self.A_net
        X.clamp_(min=0.0)
        CYC += ms
        # hand-crafting queue: deliver everything that completes by the end of this sub-step
        due = QF <= QE[:, i:i + 1]
        gain = torch.bmm(due.unsqueeze(1).to(_F32), QG).squeeze(1)
        S[:, self.sXI] += gain
        HP += gain
        QF.masked_fill_(due, _SENT)
        if not observe:
            return None
        return torch.cat((u * scale, dem.unsqueeze(1), deliv.unsqueeze(1)), 1)

    # ------------------------------------------------------------------ bookkeeping after the time advance
    def _finish(self, a: torch.Tensor) -> None:
        I, K, KX = self.I, self.K, self.KX
        S, m = self.S, self.machines
        X, CYC = S[:, self.sX], S[:, self.sCYC]
        if self._jobs:
            self._housekeeping_draw(a)  # arrivals of this step's window go to the backlog, whatever the builder is doing
        self.tick = self.tick + self.act_ticks[a]
        if self._jobs:
            self._complete_jobs()
            self._housekeeping_take()
        # statistics of the real items
        F = CYC @ self.A_io
        self.consumed += F[:, :I]
        self.produced += F[:, I:]
        self.consumed.index_add_(1, self.fuel_cols, S[:, self.sFB])
        self.produced += S[:, self.sHP]
        if self.deplete:
            self._deplete_wells(CYC)
        # what the machines were doing in the last sub-step of the action
        act, dem, deliv = self.REC[:, :KX], self.REC[:, KX], self.REC[:, KX + 1]
        st = m @ self.kstat
        work = m * act[:, :K]
        lab_mf = self.C[:, self.cMF]
        if self._jobs:  # a job that completed inside the step (a first lab, say) set the constants of the last sub-step in the block of C2
            lab_mf = torch.where(self._mid.unsqueeze(1), self.C[:, self.cC2][:, self.cMF], lab_mf)
        lab_act = (act[:, self.sl_lab] * (lab_mf[:, self.sl_lab] > 0)).sum(1, keepdim=True)
        work[:, self.lab_kinds] = m[:, self.lab_kinds] * lab_act
        work[:, self.boiler_kinds] = m[:, self.boiler_kinds] * (deliv / st[:, 3].clamp(min=_TINY)).clamp_(max=1.0).unsqueeze(1)
        work[:, self.gen_kinds] = m[:, self.gen_kinds] * (deliv / st[:, 4].clamp(min=_TINY)).clamp_(max=1.0).unsqueeze(1)
        self.working = work
        self.p_demand = dem.clone()
        self.p_sat = torch.where(dem > _TINY, deliv / dem.clamp(min=_TINY), torch.ones_like(dem)).clamp_(max=1.0)
        # research: the current technology completes when its unit count is reached
        cur = self.research_cur
        cost = self.tech_cost[cur.clamp(min=0)]
        fin = (cur >= 0) & (X[:, self.RES] >= cost - 1e-3)
        self.tech_done |= fin.unsqueeze(1) & (cur.unsqueeze(1) == self.tech_ids)
        self.research_cur = torch.where(fin, torch.full_like(cur, -1), cur)
        X[:, self.RES] *= (~fin).to(_F32)
        # trigger technologies complete by themselves
        for _ in range(self.trigger_passes):
            avail = self.codec.tech_available(self.tech_done)
            hit = self.produced.index_select(1, self.trig_item) >= self.trig_count - 1e-3
            self.tech_done |= avail & self.is_trigger & hit
        # rocket
        self.launched |= self.launching
        self.launching = torch.zeros_like(self.launching)
        # enemies: pollution of this step, evolution, attacks, turret fire, losses
        if self.threat is not None:
            self.threat.step(self.act_ticks[a])

    # ------------------------------------------------------------------ builder jobs (docs/SIM.md section 14); only with builder_jobs
    def _connect_view(self) -> tuple[torch.Tensor, torch.Tensor]:
        """CONNECT's two inputs, as the codec's mask reads them (``RawObs.connect_ok`` [B, C] bool, ``connect_need`` [B, C] pieces of the
        target's mover).  The simulator has no map, so both come from DATA and the env's seeded state (docs/SIM.md section 14.12):
        a route exists when a machine that makes the target and a machine that uses it both stand; the pieces of the minimum run are
        the connect row's mean of the mover in the machine count's bucket (table) times a per-env, per-target spread, or, where the
        table has no figure (the prior), the tiles of a route drawn per env and target (a pole count for power); ``cn_u`` is drawn at
        reset, so the mask and the charge of every step read the same number."""
        m = self.machines
        ok = ((m @ self.cn_src) > 0) & ((m @ self.cn_dst) > 0)
        base = self.cn_tab[self.dur.bucket(m.sum(1))]  # [B, C] mean pieces of the table
        u = self.cn_u
        spread = torch.exp(self.cn_lsp[0] + u * (self.cn_lsp[1] - self.cn_lsp[0]))
        tiles = torch.ceil(torch.exp(self.cn_lti[0] + u * (self.cn_lti[1] - self.cn_lti[0])))
        poles = torch.round(self.cn_pole[0] + u * (self.cn_pole[1] - self.cn_pole[0]))
        run = torch.where(self.cn_is_power, poles, tiles)
        need = torch.where(base > 0, torch.round(base * spread), run).clamp_(min=1.0)
        return ok, need

    def _pending_job(self) -> torch.Tensor:
        """[B] ``RawObs.pending_job``: the action id of the job on the builder (BUILD, REMOVE, CONNECT with its target), PENDING_HOUSEKEEPING
        for the executor's own work, PENDING_NONE when idle."""
        aid = torch.where(self.pend_cls == 3, torch.full_like(self.pend_aid, PENDING_HOUSEKEEPING), self.pend_aid)
        return torch.where(self.pend_active, aid, torch.full_like(aid, PENDING_NONE))

    def _start_jobs(self, a: torch.Tensor, typ: torch.Tensor, build: torch.Tensor, chest_taken: torch.Tensor,
                    pole_taken: torch.Tensor, X: torch.Tensor, plan=None, waived=None) -> torch.Tensor:
        """Draw the job of every env that starts a BUILD, a REMOVE or a CONNECT this step and put it in the pending slot.  The bill of
        a build is already out of the stock: without ``bill`` the machine's item, ``chest_taken`` and ``pole_taken`` (the old clauses),
        under ``bill`` what the codec's plan ``plan = (consume, gain, seconds)`` took (``consume`` back on a failure, ``gain`` on a
        success, ``seconds`` of hand crafting added to the job) and ``waived`` [B, I] is what the bill did not charge (bill v2).  A CONNECT
        takes the pieces of its run from the same planner.  Returns [B]
        valid for the REMOVE and CONNECT actions.  One ``torch.rand`` draw per env and step (``self._u``), gathers and interpolation over
        the bound table, no loop over envs."""
        I, dur, u = self.I, self.dur, self._u
        k = self.act_kind[a]
        free = ~self.pend_active
        bucket = dur.bucket(self.machines.sum(1))
        standing = self.machines.gather(1, k.unsqueeze(1))[:, 0] >= 1.0 - _WHOLE
        rm_ok = (typ == 6) & free & standing & self.kind_removable[k]
        cn_ok = torch.zeros_like(rm_ok)
        cn_cons = torch.zeros_like(self.pend_items)
        cn_gain = torch.zeros_like(self.pend_items)
        cn_sec = torch.zeros_like(self.oil_yield)
        if self.spec.connect:  # the run of the target: the pieces of its mover, planned by the codec like a bill
            tgt = self.act_cn[a].unsqueeze(1)
            route, run = self._connect_view()
            p_ok, p_cons, p_gain, p_sec = self.codec.connect_execute(self.whole_stock(), self.tech_done, self.act_cn[a], run)
            cn_ok = (typ == 7) & free & route.gather(1, tgt)[:, 0] & p_ok
            gate = cn_ok.to(_F32).unsqueeze(1)
            cn_cons, cn_gain, cn_sec = p_cons * gate, p_gain * gate, p_sec * cn_ok
        start = build | rm_ok | cn_ok
        row = torch.where(build, k, torch.where(rm_ok, torch.full_like(k, dur.row_remove), torch.full_like(k, dur.row_connect)))
        ok = u[:, 1] < (dur.pok[row, bucket] * self.job_p_scale).clamp_(max=1.0)
        ticks = torch.round(dur.ticks(row, bucket, u[:, 0], ok) * self.job_time_scale).long().clamp_(min=1)
        # what the job holds: a build's bill, a connect's pieces, a remove's refund (paid on success)
        if plan is None:
            bill = -self.act_xdelta[a][:, :I] * build.to(_F32).unsqueeze(1)
            bill.index_add_(1, self.chest_cols, chest_taken.to(_F32))
            bill.index_add_(1, self.pole_cols, pole_taken)
            gain, sec = torch.zeros_like(bill), torch.zeros_like(cn_sec)
        else:
            bill = plan[0] * build.to(_F32).unsqueeze(1)
            gain, sec = plan[1] * build.to(_F32).unsqueeze(1), plan[2] * build
        X[:, :I] -= cn_cons
        ticks = ticks + torch.round((sec + cn_sec) * TICKS_PER_SECOND).long()
        back = self.rm_bill[k]
        held = torch.zeros_like(self.pend_waived)
        if self.spec.bill:  # bill v2: the parts the cells of this kind were not charged do not come back; the uncharged ones go first
            cells = self.machines.gather(1, k.unsqueeze(1))  # (a cell the enemy destroyed took its parts with it)
            full = self.rm_bill_w[k]  # [B, W]
            unpaid = torch.minimum(self.unpaid[torch.arange(k.shape[0], device=k.device), k], cells * full)
            skip = torch.minimum(full, unpaid) * rm_ok.to(_F32).unsqueeze(1)
            back = back.index_add(1, self.waiv_cols, -skip)
            held = skip + waived.index_select(1, self.waiv_cols) * build.to(_F32).unsqueeze(1)  # a job is a build or a remove, never both
        refund = torch.floor(dur.ret[dur.row_remove] * back + _WHOLE) * rm_ok.to(_F32).unsqueeze(1)  # whole items
        cls = torch.where(build, 0, torch.where(cn_ok, 1, 2))
        self.pend_active |= start
        self.pend_cls = torch.where(start, cls, self.pend_cls)
        self.pend_aid = torch.where(start, a, self.pend_aid)
        self.pend_row = torch.where(start, row, self.pend_row)
        self.pend_k = torch.where(start, k, self.pend_k)
        self.pend_start = torch.where(start, self.tick, self.pend_start)
        self.pend_due = torch.where(start, self.tick + ticks, self.pend_due)
        self.pend_ok = torch.where(start, ok, self.pend_ok)
        self.pend_plc = torch.where(start, dur.plc[row, bucket], self.pend_plc)
        self.pend_items = torch.where(start.unsqueeze(1), bill + cn_cons + refund, self.pend_items)
        self.pend_gain = torch.where(start.unsqueeze(1), gain + cn_gain, self.pend_gain)
        self.pend_waived = torch.where(start.unsqueeze(1), held, self.pend_waived)
        self.occ_ticks += ticks * start
        self.borrowed_draws += (dur.borrowed[row, bucket] & start).long()
        self._job_started = start
        return rm_ok | cn_ok

    def _job_resolve(self, done: torch.Tensor):
        """What the jobs of ``done`` [B] do when they finish, read from the state fixed at the start of the step (the pending slot, the
        machine counts, the map): -> (build ok, connect ok, remove ok, BUILD action of the kind, bill goes back, the ore that a drill
        changes: the ore of one slot that a new drill BRINGS into its kind's reach, or the SHARE (1 / the drills of the kind) of the reach
        that a removed one TAKES, see below).  A remove of a machine that no longer stands (the enemy model destroys it) pays nothing."""
        ok = done & self.pend_ok
        standing = self.machines.gather(1, self.pend_k.unsqueeze(1))[:, 0] >= 1.0 - _WHOLE
        b_ok, c_ok, r_ok = ok & (self.pend_cls == 0), ok & (self.pend_cls == 1), ok & (self.pend_cls == 2) & standing
        ab = self.build_a0 + self.pend_k
        back = (done & ~self.pend_ok & (self.pend_cls <= 1)) | r_ok  # the bill of a job that did not succeed; a remove's refund
        one = torch.ones_like(self.oil_yield)
        # a new drill brings one slot's ore into its kind's reach; a removed one takes its share of what is left in it (the reach is
        # pooled per kind, so 1 / the drills of the kind: threat.py's destroyed drill does the same), whatever the others have mined
        brings = self.slot_ore.gather(1, self.act_res[ab].unsqueeze(1))[:, 0] * torch.where(self.act_full[ab], one, self.burner_share) \
            * (self.act_miner[ab] & b_ok)
        if self.spec.remove:  # a slot that a removed drill had emptied is not fresh ore: no more than the ore no standing drill reaches
            brings = torch.minimum(brings, self._unclaimed_ore().gather(1, self.act_res[ab].unsqueeze(1))[:, 0])
        n_before = self.machines.gather(1, self.pend_k.unsqueeze(1))[:, 0].clamp(min=1.0)
        takes = (one / n_before) * (self.act_miner[ab] & r_ok)
        per = brings + takes  # (a build and a remove exclude each other): ore of a slot for the one, the share of the reach for the other
        return b_ok, c_ok, r_ok, ab, back, per

    def _plan_completion(self, a: torch.Tensor) -> None:
        """Mid-step completion (docs/SIM.md 14.1).  The one pending job of an env that comes due before the last sub-step boundary of the
        step completes at the first boundary at or after its due tick (at most ``substep_seconds`` late): from there the machine counts
        of the step's constants are those of ``C2`` and the stock / ore effects of the job are applied at that boundary
        (``_job_edge``).  Everything is planned here, at the start of the step, on the full batch (the pending slot, the machine counts
        and the map cannot change inside a step), as columns of ``C`` so that the sub-batch gather of long actions carries them."""
        h = self.h_ticks
        cb = (self.pend_due - self.tick + (h - 1)).div(h, rounding_mode="floor")  # boundary after which the job is done
        mid = self.pend_active & (cb < self.act_nsub[a])
        self._mid = mid
        b_ok, c_ok, r_ok, ab, back, per = self._job_resolve(mid)
        m2 = (self.machines + self.act_mdelta[ab] * (b_ok.to(_F32) - r_ok.to(_F32)).unsqueeze(1)).clamp_(min=0.0)
        C = self.C
        self._fill_constants(C[:, self.cC2], m2)
        gate = mid.to(_F32)
        C[:, self.cJB] = torch.where(mid, cb, torch.full_like(cb, self.n_max)).to(_F32)
        C[:, self.cPKS] = (self.pend_items * back.unsqueeze(1) + self.pend_gain * (b_ok | c_ok).unsqueeze(1)) * gate.unsqueeze(1)
        C[:, self.cPKA] = per * gate
        C[:, self.cPKC] = self.act_pool[ab].to(_F32)
        C[:, self.cPKR] = r_ok.to(_F32)

    def _job_edge(self, S: torch.Tensor, C: torch.Tensor, i: int) -> torch.Tensor:
        """At the start of sub-step ``i``: the envs whose job completes at this boundary get its stock and ore effects, and every env
        whose job has completed by now reads the constants of ``C2``.  Returns the constants of this sub-step [n, WC]."""
        X = S[:, self.sX]
        jb = C[:, self.cJB]
        fire = (jb == i).to(_F32)
        X[:, :self.I] += C[:, self.cPKS] * fire.unsqueeze(1)
        col = C[:, self.cPKC].long().unsqueeze(1)
        amt, rm = C[:, self.cPKA] * fire, C[:, self.cPKR]
        take = amt * X.gather(1, col)[:, 0] * rm  # a removed drill takes its share of the ore left in its kind's reach (amt: the share)
        X.scatter_add_(1, col, (amt * (1.0 - rm) - take).unsqueeze(1))
        return torch.where((jb <= i).unsqueeze(1), C[:, self.cC2], C[:, :self.WC])

    def _complete_jobs(self) -> None:
        """Finish the pending jobs that are due at the (new) tick: a successful build puts its machine in, a failed build or connect
        gives the bill back, a successful remove takes the machine out and pays the refund.  A job that came due inside the step already
        had its stock and ore effects at a sub-step boundary (``_job_edge``, and its constants switched there); this does the rest for
        every finished job (machine counts, electrified patches, counters, skill record) and the whole of it for a job that completes
        at the end of the step."""
        K = self.K
        done = self.pend_active & (self.pend_due <= self.tick)
        b_ok, c_ok, r_ok, ab, back, per = self._job_resolve(done)
        late = (~self._mid).to(_F32).unsqueeze(1)  # effects not yet applied
        X, stock = self.S[:, self.sX], self.S[:, self.sXI]
        stock += (self.pend_items * back.unsqueeze(1) + self.pend_gain * (b_ok | c_ok).unsqueeze(1)) * late
        one = torch.ones_like(self.oil_yield)
        sign = torch.where(r_ok, -one, one)
        pool = self.act_pool[ab].unsqueeze(1)
        X.scatter_add_(1, pool, (sign * torch.where(r_ok, per * X.gather(1, pool)[:, 0], per) * late[:, 0]).unsqueeze(1))
        self.machines += self.act_mdelta[ab] * (b_ok.to(_F32) - r_ok.to(_F32)).unsqueeze(1)
        self.machines.clamp_(min=0.0)
        self.electrified |= self.act_electrify[ab] & b_ok.unsqueeze(1)
        self.connected += c_ok.long()
        if self.unpaid is not None:  # the uncharged parts of a finished build join its kind's cells, those a finished remove left out leave them
            sign_k = torch.nn.functional.one_hot(self.pend_k, K).to(_F32) * (b_ok.to(_F32) - r_ok.to(_F32)).unsqueeze(1)  # [B, K]
            self.unpaid += sign_k.unsqueeze(2) * self.pend_waived.unsqueeze(1)
            # never more uncharged parts than the standing cells of the kind can hold (the enemy model destroys cells too)
            self.unpaid = torch.minimum(self.unpaid, self.machines.unsqueeze(2) * self.rm_bill_w.unsqueeze(0)).clamp_(min=0.0)
        # skill record of the kind: exponential average of what the finished builds did (the first job sets it)
        b_done = (done & (self.pend_cls == 0)).to(_F32)
        oh = torch.nn.functional.one_hot(self.pend_k, K).to(_F32) * b_done.unsqueeze(1)  # [B, K]
        new = torch.stack([self.pend_ok.to(_F32), self.pend_plc, self.pend_items.sum(1),
                           (self.pend_due - self.pend_start).to(_F32)], 1)  # [B, 4]
        rec = self.skill_rec
        w = torch.where(rec[:, :, 4] > 0, torch.full_like(oh, self.cfg.skill_alpha), torch.ones_like(oh)) * oh
        rec[:, :, :4] += w.unsqueeze(2) * (new.unsqueeze(1) - rec[:, :, :4])
        rec[:, :, 4] += oh
        self.pend_active &= ~done

    HK_SLOTS = 8  # arrivals of one step whose durations are drawn one by one; any beyond them add the table's mean each

    def _housekeeping_draw(self, a: torch.Tensor) -> None:
        """Housekeeping that arrives in the window of this step (haul, refuel, rebuild) goes to the backlog ``hk_backlog_ticks``, whether
        or not the builder is busy and whatever the strategist did: the number of arrivals is ``Poisson(sum of the rows' rates x machines
        x window)`` (``torch.poisson`` on the job generator), each is one of the three classes (the rates' shares) with a duration drawn
        from its row and the machine count's bucket; the first ``HK_SLOTS`` are drawn one by one, the others (rare unless the window is
        long and the base large) add the shares' mean duration.  No arrival is lost and none is dropped for a busy builder."""
        dur, B, J = self.dur, self.num_envs, self.HK_SLOTS
        m_tot = self.machines.sum(1)
        lam = dur.rate[dur.hk_rows].unsqueeze(0) * (m_tot * self.act_ticks[a].to(_F32) / (TICKS_PER_SECOND * 3600.0)).unsqueeze(1)  # [B, 3]
        tot = lam.sum(1)
        n = torch.poisson(tot.cpu(), generator=self._jgen).to(self.device)  # [B] arrivals
        w = torch.rand(B, 2 * J, generator=self._jgen).to(self.device)  # per slot: which class, how long
        share = lam / tot.clamp(min=_TINY).unsqueeze(1)
        cls = (w[:, :J].unsqueeze(2) >= share.cumsum(1).unsqueeze(1)).sum(2).clamp_(max=lam.shape[1] - 1)  # [B, J]
        bucket = dur.bucket(m_tot)
        q = dur.tq[dur.hk_rows[cls], bucket.unsqueeze(1)]  # [B, J, NQ]
        d = quantile_at(q.reshape(B * J, -1), w[:, J:].reshape(-1)).reshape(B, J)
        used = torch.arange(J, device=self.device).unsqueeze(0) < n.unsqueeze(1)
        mean = (share * dur.mean_ticks[dur.hk_rows][:, bucket].t()).sum(1)  # [B] mean duration of an arrival
        total = (d * used).sum(1) + (n - J).clamp(min=0) * mean
        self.hk_backlog_ticks += torch.round(total * self.job_time_scale).long()

    def _housekeeping_take(self) -> None:
        """When the builder is idle and the strategist started no job in this step, the whole backlog becomes one housekeeping job
        (class 3) from the end of the step; a job never preempts, so a builder kept busy by the strategist leaves the backlog standing."""
        take = ~self.pend_active & ~self._job_started & (self.hk_backlog_ticks > 0)
        d = self.hk_backlog_ticks * take
        self.occ_ticks += d
        self.hk_ticks += d
        self.pend_active |= take
        for name, val in (("pend_cls", torch.full_like(d, 3)), ("pend_row", torch.zeros_like(d)), ("pend_k", torch.zeros_like(d)),
                          ("pend_start", self.tick), ("pend_due", self.tick + d)):
            setattr(self, name, torch.where(take, val, getattr(self, name)))
        self.pend_ok = torch.where(take, torch.ones_like(self.pend_ok), self.pend_ok)
        self.pend_items = torch.where(take.unsqueeze(1), torch.zeros_like(self.pend_items), self.pend_items)
        self.hk_backlog_ticks = self.hk_backlog_ticks - d

    # ================================================================== test / calibration hooks
    def drill_reach(self) -> torch.Tensor:
        """[B, K] ore that one new drill of each miner kind adds to its kind's reach (0 for other kinds)."""
        out = torch.zeros_like(self.machines)
        for k in self.miner_kinds:
            per_slot = self.slot_ore[:, int(self.spec.kind_res[k])]
            out[:, k] = per_slot if self.full_slot[k] else per_slot * self.burner_share
        return out

    def reach(self) -> torch.Tensor:
        """[B, K] ore still within reach of the drills of each miner kind (0 for other kinds)."""
        out = torch.zeros_like(self.machines)
        cols = [self.kind_pool_col[self.spec.kinds[k].name] for k in self.miner_kinds]
        out[:, self.miner_kinds] = self.S[:, cols]
        return out

    def refill_reach(self, env=slice(None)) -> None:
        """Give every drill that stands a fresh slot: reach of a kind = its machines x one slot's worth.
        For states that are written into ``machines`` directly instead of being built."""
        fresh = (self.machines * self.drill_reach())[env]
        for k in self.miner_kinds:
            self.S[env, self.kind_pool_col[self.spec.kinds[k].name]] = fresh[..., k]

    def set_state(self, env=slice(None), *, stock: dict | None = None, machines: dict | None = None,
                  techs: list | None = None, ore: dict | None = None, produced: dict | None = None,
                  research: str | None = None, rocket_parts: float | None = None,
                  slots: dict | None = None, slot_ore: dict | None = None, burner_share: float | None = None,
                  reach: dict | None = None, pools: dict | None = None, pole_line: dict | None = None,
                  oil_yield: float | None = None, threat: dict | None = None, evolution: float | None = None,
                  cloud: float | None = None, nest_bank: float | None = None, next_wave: float | None = None,
                  attack: float | None = None, kills: float | None = None, losses: float | None = None,
                  wells: list | None = None) -> None:
        """Overwrite parts of the state by name (tests, calibration against the real game).

        ``slots`` / ``slot_ore`` (per resource name) describe a fresh patch: unless ``ore`` names the
        resource too, its ore in the ground becomes slots x slot_ore.  ``ore`` sets the ore left in the
        ground (or the hand-minable wood) directly.  Machines of a miner kind named in ``machines`` get
        the reach of fresh slots (count x one slot's worth); ``reach`` (per miner kind name; ``pools`` is
        an alias) sets the ore within reach of a kind explicitly and is applied last.

        Enemies (defence spec with ``SimConfig.enemies``): ``threat`` sets calibration parameters by name
        (``threat.THREAT_PARAMS``); ``evolution`` the evolution factor; ``cloud`` the pollution in the air;
        ``nest_bank`` the pollution the nests have absorbed and not yet spent; ``next_wave`` the seconds
        until the next attack group sets off; ``attack`` sends attackers of that pollution worth, arriving
        with the next step; ``kills`` / ``losses`` the counters.

        ``wells`` gives the crude-oil wells one by one (their yields, 1.0 = 100 %): their number becomes the slots and their mean the
        ``oil_yield``; with ``SimConfig.oil_depletion`` each keeps its own yield and floor.  Setting the slots or ``oil_yield`` of crude
        oil makes every well fresh again.
        """
        s = self.spec
        for name, v in (stock or {}).items():
            self.S[env, s.item_index[name]] = float(v)
        for name in techs or []:
            self.tech_done[env, s.techs.index(name)] = True
            self.research_left[env, s.techs.index(name)] = 0.0  # (a finished technology has no progress left over)
        for name, v in (slots or {}).items():
            self.slots[env, RESOURCES.index(name)] = float(v)
        for name, v in (slot_ore or {}).items():
            self.slot_ore[env, RESOURCES.index(name)] = float(v)
        if burner_share is not None:
            self.burner_share[env] = float(burner_share)
        for name in set(slots or {}) | set(slot_ore or {}):
            r = RESOURCES.index(name)
            if self.res_solid[r] and name not in (ore or {}):
                self.S[env, self.G0 + r] = self.slots[env, r] * self.slot_ore[env, r]
        for name, v in (ore or {}).items():
            col = self.G0 + RESOURCES.index(name) if name in RESOURCES else self.POOL0 + self.pool_targets.index(name)
            self.S[env, col] = float(v)
        for name, v in (machines or {}).items():
            k = s.kind_index[name]
            self.machines[env, k] = float(v)
            if name in self.kind_pool_col:
                self.S[env, self.kind_pool_col[name]] = float(v) * self.drill_reach()[env, k]
        for name, v in {**(pools or {}), **(reach or {})}.items():
            self.S[env, self.kind_pool_col[name]] = float(v)
        for name, v in (produced or {}).items():
            self.produced[env, s.item_index[name]] = float(v)
        for name, v in (pole_line or {}).items():
            self.pole_len[env, RESOURCES.index(name)] = float(v)
        oil = RESOURCES.index("crude-oil") if "crude-oil" in RESOURCES else -1
        if wells is not None:
            yw = torch.as_tensor([float(w) for w in wells], dtype=_F32, device=self.device)
            self.slots[env, oil] = float(len(wells))
            self.oil_yield[env] = float(yw.mean()) if len(wells) else 0.0
        if oil_yield is not None or wells is not None or (oil >= 0 and "crude-oil" in (slots or {})):
            if oil_yield is not None:
                self.oil_yield[env] = float(oil_yield)
            self.ratemod[env] = 1.0 + self.yield_mask * (self.oil_yield[env].unsqueeze(-1) - 1.0)
            self.S[env, self.G0 + oil] = self.slots[env, oil] * self.oil_yield[env]
            if self.deplete:
                n = self.slots[env, oil]
                if float(n.max()) > self.W:
                    raise ValueError(f"set_state: {float(n.max()):.0f} wells, the simulator holds at most {self.W} (SimConfig.oil_wells)")
                if wells is not None and oil_yield is None:
                    y = torch.zeros(self.W, device=self.device)
                    y[:len(wells)] = yw
                    y = y.expand_as(self.well_y[env])
                else:
                    y = self.oil_yield[env].unsqueeze(-1).expand_as(self.well_y[env])
                self._set_wells(env, n, y)
                self.S[env, self.G0 + oil] = self.well_y[env].sum(-1)
        if research is not None:
            self.research_cur[env] = s.techs.index(research)
            self.S[env, self.RES] = 0.0
            self.research_left[env, s.techs.index(research)] = 0.0
        if rocket_parts is not None:
            self.S[env, self.RKT] = float(rocket_parts)
        given = {"threat": threat, "evolution": evolution, "cloud": cloud, "nest_bank": nest_bank, "next_wave": next_wave,
                 "attack": attack, "kills": kills, "losses": losses}
        if any(v is not None for v in given.values()):
            th = self.threat
            if th is None:
                raise ValueError(f"set_state({', '.join(k for k, v in given.items() if v is not None)}): this simulator has no "
                                 "enemies (they need MacroSpec(defence=True) and SimConfig.enemies)")
            if threat:
                th.set_params(env, **threat)
            if evolution is not None:
                th.set_evolution(env, evolution)
            for value, target in ((cloud, th.cloud), (nest_bank, th.bank), (attack, th.pending), (kills, th.kills), (losses, th.losses)):
                if value is not None:
                    target[env] = float(value)
            if next_wave is not None:
                th.wave_tick[env] = self.tick[env] + int(round(float(next_wave) * TICKS_PER_SECOND))
