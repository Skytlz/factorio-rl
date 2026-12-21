"""A scripted strategist: a competent, table-driven baseline for the macro MDP.

``ScriptedStrategist.act(raw, mask)`` picks one macro action per env from ``RawObs`` and the
action mask only, so the same object drives the surrogate simulator and (later) the real game.
Nothing about the tech tree is written down here; every decision is derived from the
``MacroSpec`` tables:

* **What to make** - a *pull planner*.  The final goods of the moment (the science packs the
  remaining research needs, the silo's ingredients, the rocket-part ingredients, the materials
  of the machines about to be built, the items of pending trigger technologies) are given
  target rates and pulled through the recipe graph: every item is made by its cheapest unlocked
  recipe (raw-material value, as in ``MacroSpec.item_value``), joint products (oil refining)
  are balanced by sending every by-product surplus down its conversion chain (cracking), items
  that can be made from the end of that chain are (solid fuel from petroleum gas, so that the
  gas always has an outlet), and the result is a number of machines per kind, of miners per
  resource, of pumpjacks, and the coal that the burners and boilers will need.  If the map
  cannot sustain the plan (oil yield, drill positions) the rocket's share is scaled down first,
  then the science packs that depend on the scarce raw material; nothing else.
* **Which machine** - the tier with the lowest cost of ownership (machine value + an hour of
  fuel/electricity per unit of speed) among those whose item can really be made now (the first
  steel is smelted in a stone furnace).  Machines can never be removed, so recipes and tiers
  that a later technology replaces are only bridged (one basic refinery, six burner drills per
  resource) and, where they compete for a scarce raw material, out-built.
* **In which order** - *bottleneck first*: the planned kind with the lowest ratio
  capacity / requirement is built next, upstream kinds first among equals.  Electric machines
  are only placed when the steam plant can carry them (boilers : engines = 1 : 2 are added on
  demand); poles and chests are made when a placement needs them.
* **Research** - always running when a lab and the packs are there: among the technologies the
  mask offers, the one with the best (immediate use + dependants) / lab-seconds.
* **Bootstrap by hand** - machine items are hand-crafted (the game's queue resolves the
  intermediates); science packs are hand-crafted while no machine can make them; whenever the
  next step waits for a raw material whose drills are still weak, the strategist mines it by
  hand instead of waiting; fuel is hand-mined before the burners run dry.
* **Jobs** (slice O; only under ``MacroSpec(builder_jobs=True)`` or ``MacroSpec(logistics=...)``, the default game never reads them) - the bill of a cell is
  crafted before its BUILD (``spec.kind_bill``; in the real game, whose job takes less, the spec's bill is a superset), no BUILD or REMOVE starts while
  ``RawObs.builder_busy`` / ``pending_job`` say the builder works, a kind whose ``skill_record`` keeps failing is tried once per cooldown, and the stock caps are
  ``MacroCodec.caps``.  See docs/SCRIPTED_EXECUTOR.md section 8, O.

Per-env memory is tiny (which hand crafts are in flight, what the last plan wanted to build)
and is reset automatically when an env starts a new episode.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from ..spec import CRAFT_QUEUE_MAX, MINE_TARGETS, PENDING_NONE, RESOURCES, MacroCodec, MacroSpec, RawObs


@dataclass
class ScriptedConfig:
    science_rate: float = 0.6  # design rate of every science pack type, packs/s
    science_horizon: float = 3600.0  # ... but never faster than "all remaining packs of a type within this time"
    labs: int = 24  # laboratories once every science pack is in production
    labs_per_pack: int = 8  # ... ramped up with the number of pack types that can be produced
    rocket_seconds: float = 2400.0  # time in which the 100 rocket parts' ingredients are to be produced
    silo_seconds: float = 1800.0  # time in which the silo's own ingredients are to be accumulated
    utilisation: float = 0.9  # machines are sized to run at this share of their full speed
    power_margin: float = 1.05  # generation capacity / full electric draw before another machine is placed
    load_factor: float = 0.8  # share of the full draw assumed when sizing the coal supply
    fuel_margin: float = 1.3  # coal supply / coal burnt by the planned factory
    fuel_reserve_seconds: float = 90.0  # hand-mine fuel when the stock covers less than this
    tco_seconds: float = 3600.0  # horizon of the machine-tier choice (machine value + energy over this time)
    max_burner_miners: int = 3  # burner drills per resource: a bootstrap tier (each strands most of the ore of its slot)
    income_first: float = 0.5  # drills come before everything else while they cover less than this share of the plan's ore
    burner_share: float = 0.33  # share of a slot's ore assumed to be within reach of a drill with a small mining area
    ore_horizon: float = 1800.0  # the standing drills must be able to sustain the plan for this long, else more are built
    ore_guard: float = 1200.0  # ... and when they cannot even do it for this long, a new drill comes before everything else
    max_transitional: int = 1  # machines of a recipe that a later technology replaces (basic oil processing)
    joint_margin: float = 1.5  # over-provision of joint recipes (refineries) relative to the plan
    legacy_dilution: float = 6.0  # capacity relative to abandoned machines that compete for a scarce raw material
    hand_mine_below: float = 1.0  # mine a raw material by hand while its drills deliver less than this per s
    hand_science_max: float = 80.0  # largest pack deficit that is covered by hand crafting
    max_queue_seconds: float = 15.0  # do not queue hand crafts further ahead than this
    mall_seconds: float = 300.0  # the materials of the next machines are to be supplied within this time
    mall_candidates: int = 12  # ... looking this many build candidates ahead
    reserve_limit: float = 60.0  # materials a blocked top candidate waits for are kept from later ones up to this deficit
    idle_before_long: int = 4  # consecutive 10 s waits before waiting 60 s at a time
    # ---- defence (only with MacroSpec(defence=True); docs/SIM.md section 13)
    defend: bool = True  # False: the peaceful policy on the defence spec (builds no turret, researches like the rest)
    turrets_after: int = 12  # machines standing before the first turret is wanted
    turrets_min: int = 6  # ... then at least this many
    turrets_per_machine: float = 0.15  # + turrets per machine of the factory (the simulator's cover grows with turrets / machines)
    turrets_per_attack: float = 1.0  # + turrets per enemy killed or machine lost per minute, recently
    turrets_max: int = 160
    turrets_by_hand: int = 4  # the first turrets are crafted by hand; the rest come from an assembling machine
    turret_seconds: float = 240.0  # time in which missing turrets are to be produced
    magazines_by_hand: int = 12  # magazines kept in stock by hand until a machine makes them
    ammo_stock: float = 150.0  # magazines wanted in the stockpile (the turrets take theirs out of it)
    ammo_seconds: float = 120.0  # time in which missing magazines are to be produced
    repair_stock: float = 40.0  # repair packs wanted in the stockpile
    upgrade_evolution: float = 0.05  # evolution from which military 2 and the first weapon upgrades are researched
    upgrade2_evolution: float = 0.10  # ... and the second ones
    piercing_evolution: float = 0.12  # evolution from which piercing rounds are made instead of firearm magazines
    attack_tau: float = 600.0  # s: memory of the observed attack rate
    # ---- jobs (docs/SCRIPTED_EXECUTOR.md section 8, slice O).  Under MacroSpec(builder_jobs=True) (simulator) every BUILD is a job of the one builder;
    # under MacroSpec(logistics=...) without it (the real game, step R1) a furnace BUILD is one when its materials are in stock.  Neither is read
    # by the default game, whose decisions this block does not touch.
    job_materials: bool = False  # real game only (scripts/play.py --job-materials): craft a furnace cell's bill before its BUILD.  Under spec.bill (simulator) the bill is always crafted
    bill_patience: float = 90.0  # real game: seconds a BUILD waits for bill items that hand crafting is still to deliver, then it is built flat
    # docs/SCRIPTED_EXECUTOR.md section 8 (opt-in, scripts/play.py --bill-idle-patience): the patience counts from the later of the bill's first short decision and the
    # builder's last busy decision, since a job kind's BUILD is not issued while the builder is busy; a bill short for longer than bill_wait_cap is built flat as before
    bill_idle_patience: bool = False
    bill_wait_cap: float = 600.0
    fail_jobs: int = 3  # a kind with at least this many jobs on its record (RawObs.skill_record) ...
    fail_success: float = 0.5  # ... and a success share below this is tried again at most once per
    fail_cooldown: float = 900.0  # seconds
    remove_reach: float = 0.5  # REMOVE a drill when every slot of its resource is taken, ore is left and the drills reach less than this many slots' worth
    bill_skip: float = 300.0  # under bill: a candidate whose bill stayed incomplete for bill_patience is left alone this long, so that other work goes on
    wait_long_busy: float = 90.0  # a long wait (60 s) only while the builder will be busy at least this long (else look again after 10 s)


# ----------------------------------------------------------------------------- static tables
class _Tables:
    """Views of the spec used by the planner (numpy, per recipe instead of per kind)."""

    def __init__(self, spec: MacroSpec):
        s = spec
        I, K = s.n_items, s.n_kinds
        ix = s.item_index
        self.names: list[str] = []
        for k in s.kinds:
            if k.role == "crafter" and k.recipe not in self.names:
                self.names.append(k.recipe)
        R = self.R = len(self.names)
        self.rin, self.rout, self.rtime = np.zeros((R, I)), np.zeros((R, I)), np.zeros(R)
        self.rkinds: list[list[int]] = [[] for _ in range(R)]
        self.kind_rec = np.full(K, -1)
        for k in s.kinds:
            if k.role != "crafter":
                continue
            r = self.names.index(k.recipe)
            self.kind_rec[k.index] = r
            self.rkinds[r].append(k.index)
            self.rin[r], self.rout[r] = s.kind_in[k.index], s.kind_out[k.index]
            self.rtime[r] = s.gd.recipes[k.recipe].time
        self.nprod = (self.rout > 0).sum(1)
        self.rate = s.kind_rate.astype(float)
        self.draw_w = (s.kind_elec_w + s.kind_drain_w).astype(float)  # a working electric machine
        self.fuel_w = s.kind_fuel_w.astype(float)
        nres = len(RESOURCES)
        self.miners = [[k.index for k in s.kinds if k.role in ("miner", "pumpjack") and s.kind_res[k.index] == r] for r in range(nres)]
        self.res_solid = [any(s.kinds[k].role == "miner" for k in self.miners[r]) for r in range(nres)]
        self.res_item = [int(i) for i in s.res_item_idx]
        self.water = ix["water"]
        # a drill with the largest mining area gets the ore of its whole slot, a smaller one (burner) a share
        solid = [k for r in range(nres) if self.res_solid[r] for k in self.miners[r]]
        radius = {k: float(s.gd.machines[s.kinds[k].machine].extra.get("radius") or 0.0) for k in solid}
        self.full_slot = {k: radius[k] >= max(radius.values()) - 1e-9 for k in solid}
        # (the stock cap is the codec's: MacroCodec.caps, read through ScriptedStrategist._cap; no copy of CAP_SECONDS here)
        # the kinds whose BUILD the real backend runs as a job (macro_skill.lua: a furnace whose recipe takes solid ingredients), from GameData
        # (and only the entry tier: the job's bill names one machine, the level's stone furnace; a steel or electric furnace is always a flat build.
        #  The entry tier is the furnace machine of the lowest item value, read from the spec.)
        furn = [k for k in s.kinds if k.role == "crafter" and s.gd.machines[k.machine].proto_type == "furnace"
                and not any(s.gd.items[s.items[int(i)]].is_fluid for i in np.nonzero(s.kind_in[k.index] > 0)[0])]
        self.job_kind = np.zeros(K, bool)
        if furn:
            entry = min({k.machine for k in furn}, key=lambda m: float(s.item_value[s.item_index[m]]))
            for k in furn:
                self.job_kind[k.index] = k.machine == entry
        # raw items and their base value (the convention of MacroSpec._item_values)
        self.raw = np.zeros(I, bool)
        self.raw_value = np.full(I, np.inf)
        for n in MINE_TARGETS:
            self.raw[ix[n]], self.raw_value[ix[n]] = True, 1.0
        for r, n in enumerate(RESOURCES):
            self.raw[ix[n]], self.raw_value[ix[n]] = True, (1.0 if self.res_solid[r] else 0.1)
        self.raw[self.water], self.raw_value[self.water] = True, 0.0
        self.mine_action = {int(s.mine_item_idx[m]): s.mine_slice.start + m for m in range(len(MINE_TARGETS))}
        self.mine_res = {int(s.mine_item_idx[m]): (RESOURCES.index(n) if n in RESOURCES else -1) for m, n in enumerate(MINE_TARGETS)}
        self.is_machine_item = np.zeros(I, bool)
        self.is_machine_item[s.kind_item] = True
        self.placeable = np.array([s.gd.items[n].place_result is not None for n in s.items])
        # the hand planner's per-item tables (as in MacroCodec)
        ih = s.item_hand
        self.item_yield = np.array([s.hand_out[ih[i], i] if ih[i] >= 0 else 1.0 for i in range(I)])
        self.item_ing = np.stack([s.hand_in[ih[i]] if ih[i] >= 0 else np.zeros(I) for i in range(I)]).astype(float)
        # what a machine item is made of when crafted by hand (placeable sub-items expanded)
        self.mall = np.zeros((I, I))
        for i in range(I):
            if ih[i] < 0:
                continue
            vec = s.hand_in[ih[i]].astype(float).copy()
            for _ in range(4):
                sub = np.nonzero((vec > 0) & self.placeable & (ih >= 0))[0]
                if not len(sub):
                    break
                for j in sub:
                    amount, vec[j] = vec[j], 0.0
                    vec += amount / self.item_yield[j] * s.hand_in[ih[j]]
            self.mall[i] = vec
        # technologies
        T = s.n_techs
        anc = s.tech_prereq.astype(bool).copy()
        for _ in range(T):
            anc = anc | ((anc.astype(int) @ anc.astype(int)) > 0)
        self.descendants = anc.sum(0).astype(float)  # technologies that (transitively) need this one
        self.lab_seconds = np.maximum(s.tech_cost * s.tech_time, 1.0).astype(float)
        science = set(int(i) for i in s.science_idx)
        self.immediate = np.zeros(T, bool)  # unlocks a machine, a science pack or laboratory speed
        for t in range(T):
            hands = np.nonzero(s.hand_unlock[t])[0]
            prods = set(int(i) for h in hands for i in np.nonzero(s.hand_out[h])[0])
            kinds_out = set(int(i) for k in np.nonzero(s.kind_unlock[t])[0] for i in np.nonzero(s.kind_out[k])[0])
            self.immediate[t] = bool(s.tech_lab_speed[t] > 0 or any(self.is_machine_item[i] for i in prods) or (kinds_out & science))
        self.lab_kind = int(s.lab_kinds[0])
        self.silo_kind = int(s.silo_kinds[0])
        self.boiler_kind, self.gen_kind, self.pump_kind = int(s.boiler_kinds[0]), int(s.generator_kinds[0]), int(s.offshore_kinds[0])
        self.boiler_w, self.gen_w = float(s.boiler_w[0]), float(s.generator_w[0])
        self.pump_rate = float(s.kind_rate[self.pump_kind] * s.kind_out[self.pump_kind, self.water])
        self.fuel_items = [int(i) for i in s.fuel_idx]
        self.fuel_value = s.fuel_value.astype(float)
        # defence: the gun turret, what it is loaded with (best first), repairs, and the military research
        self.gun_kind, self.ammo, self.repair = -1, [int(i) for i in getattr(s, "ammo_idx", [])], int(getattr(s, "repair_idx", -1))
        self.defence_skip = np.zeros(s.n_techs, bool)  # never researched by the defending strategist
        self.defence_order: list[tuple[int, str]] = []  # (technology, config field with the evolution it waits for | "")
        if getattr(s, "defence", False):
            turrets = s.gd.threat["turrets"]
            guns = [int(k) for k in s.turret_kinds if turrets[s.kinds[int(k)].machine]["type"] == "ammo-turret"]
            self.gun_kind = guns[0] if guns else -1
            military = s.item_index.get("military-science-pack", -1)
            for t, name in enumerate(s.techs):
                if (military >= 0 and s.tech_packs[t, military] > 0) or name in ("military-science-pack", "stone-wall"):
                    self.defence_skip[t] = True
            for name, gate in (("gun-turret", ""), ("military", ""), ("repair-pack", ""), ("military-2", "upgrade_evolution"),
                               ("physical-projectile-damage-1", "upgrade_evolution"), ("weapon-shooting-speed-1", "upgrade_evolution"),
                               ("physical-projectile-damage-2", "upgrade2_evolution"), ("weapon-shooting-speed-2", "upgrade2_evolution")):
                if name in s.techs and s.techs.index(name) in s.research_techs:
                    self.defence_order.append((s.techs.index(name), gate))
        self.defence_gate = {t: gate for t, gate in self.defence_order}


class _TechState:
    """Everything that only depends on which technologies are done (cached)."""


@dataclass
class _Cand:
    kind: int
    fulfil: float  # capacity / requirement, 0..1
    depth: int  # distance from the raw materials (upstream first among equals)
    missing: int  # machines still wanted


@dataclass
class _Memory:
    t: float = -1.0
    queue: list = field(default_factory=list)  # (item, amount) of the hand crafts in flight, FIFO
    idle: int = 0  # consecutive waits
    mall_rate: np.ndarray | None = None  # items/s the next builds need (from the previous plan)
    reason: str = ""
    ore0: np.ndarray | None = None  # ore in the ground and free drill slots when the episode started
    slots0: np.ndarray | None = None
    hand: np.ndarray | None = None  # ore mined by hand per resource (not from a drill's slot)
    threat_t: float = 0.0  # defence: when the attack rate was last updated, the counters then, the rate
    threat_n: float = 0.0
    attack_rate: float = 0.0  # enemies killed + machines lost per minute, recently
    bill_t0: dict = field(default_factory=dict)  # jobs: kind -> time since which its BUILD waits for the bill
    last_busy_t: float = -math.inf  # ScriptedConfig.bill_idle_patience: the last decision at which the builder was busy (never written without it)
    next_try: dict = field(default_factory=dict)  # jobs: kind -> time before which a kind with a failing record is not tried again
    bill_skip: dict = field(default_factory=dict)  # bill: kind -> time before which a candidate whose bill stayed incomplete is left alone


class _View:
    """One env's RawObs as numpy."""

    __slots__ = ("t", "stock", "produced", "consumed", "machines", "working", "tech_done", "research_cur", "research_frac",
                 "queue_len", "queue_time", "power_cap", "power_demand", "power_sat", "ore", "spots_free", "mine_ok",
                 "site_ok", "pole_need", "rocket_parts", "rocket_ready", "launched", "evolution", "kills", "losses",
                 "builder_busy", "pending_job", "skill_record", "landfill_need", "caps")


# ----------------------------------------------------------------------------- the strategist
class ScriptedStrategist:
    def __init__(self, spec: MacroSpec, cfg: ScriptedConfig | None = None, codec: MacroCodec | None = None):
        self.spec, self.cfg = spec, cfg or ScriptedConfig()
        self.tb = _Tables(spec)
        self.codec = codec or MacroCodec(spec)  # the stock caps and the bill's pole item are the codec's knowledge, read, not repeated
        self.jobs = bool(spec.builder_jobs)  # simulator (or a backend that reports the builder): every BUILD is a job of the one builder
        self.real_jobs = bool(spec.logistics) and not spec.builder_jobs and self.cfg.job_materials  # real game step R1: furnace BUILDs run as jobs
        self.job_aware = self.jobs or self.real_jobs
        self.defend = bool(getattr(spec, "defence", False)) and self.cfg.defend and self.tb.gun_kind >= 0
        self._tech_cache: dict[bytes, _TechState] = {}
        self._mem: dict[int, _Memory] = {}

    # ------------------------------------------------------------------ public API
    def reset(self, env_ids=None) -> None:
        """Forget the per-env memory (all envs when None).  Optional: a new episode is also
        recognised by its clock jumping back."""
        if env_ids is None:
            self._mem.clear()
        else:
            for e in (env_ids.tolist() if hasattr(env_ids, "tolist") else env_ids):
                self._mem.pop(int(e), None)

    def act(self, raw: RawObs, mask: torch.Tensor) -> torch.Tensor:
        """-> LongTensor[B] of mask-valid actions."""
        device = mask.device
        mk = mask.detach().cpu().numpy()
        out = np.zeros(mk.shape[0], np.int64)
        for e, v in enumerate(self._views(raw)):
            a = self._act_one(e, v, mk[e])
            if not mk[e, a]:  # never return an invalid action: WAIT, or (when the mask forces research) a valid one
                a = self.spec.A_WAIT if mk[e, self.spec.A_WAIT] else int(np.flatnonzero(mk[e])[0])
            out[e] = a
        return torch.as_tensor(out, device=device)

    @staticmethod
    def _views(raw: RawObs) -> list[_View]:
        arrays = {name: getattr(raw, name).detach().cpu().numpy() for name in _View.__slots__ if name != "caps"}
        views = []
        for e in range(raw.batch):
            v = _View()
            for name, arr in arrays.items():
                setattr(v, name, arr[e])
            views.append(v)
        return views

    def reason(self, env: int = 0) -> str:
        """Why the last action of this env was chosen (for timelines and debugging)."""
        m = self._mem.get(env)
        return m.reason if m else ""

    # ------------------------------------------------------------------ technology-dependent tables
    def _tech_state(self, tech_done: np.ndarray) -> _TechState:
        key = tech_done.tobytes()
        ts = self._tech_cache.get(key)
        if ts is not None:
            return ts
        s, tb, cfg = self.spec, self.tb, self.cfg
        I = s.n_items
        ts = _TechState()
        done = tech_done.astype(bool)
        ts.kind_ok = s.kind_enabled0 | (done.astype(int) @ s.kind_unlock.astype(int) > 0)
        ts.hand_ok = s.hand_enabled0 | (done.astype(int) @ s.hand_unlock.astype(int) > 0)
        ts.lab_bonus = float(done @ s.tech_lab_speed)
        # plan as if the trigger technologies that are within reach were done (their items are part of the plan)
        ahead = done.copy()
        while True:
            avail = ~ahead & ~(s.tech_prereq.astype(int) @ (~ahead).astype(int) > 0)
            add = avail & (s.tech_trigger_item >= 0)
            if not add.any():
                break
            ahead |= add
        kind_plan = s.kind_enabled0 | (ahead.astype(int) @ s.kind_unlock.astype(int) > 0)
        ts.rec_ok = np.array([bool(kind_plan[tb.rkinds[r]].any()) for r in range(tb.R)])
        ts.avail_trigger = [int(t) for t in np.nonzero(~done & ~(s.tech_prereq.astype(int) @ (~done).astype(int) > 0)
                                                        & (s.tech_trigger_item >= 0))[0]]
        # item values and the cheapest recipe of every item
        value = tb.raw_value.copy()
        primary = np.full(I, -1)
        for _ in range(tb.R + 2):
            changed = False
            for r in np.nonzero(ts.rec_ok)[0]:
                ing = tb.rin[r] > 0
                if not np.isfinite(value[ing]).all():
                    continue
                cost = float(tb.rin[r][ing] @ value[ing]) + 0.05 * tb.rtime[r]
                for i in np.nonzero(tb.rout[r])[0]:
                    cand = cost / tb.nprod[r] / tb.rout[r, i]
                    if cand < value[i] - 1e-9 and not tb.raw[i]:
                        value[i], primary[i] = cand, r
                        changed = True
            if not changed:
                break
        ts.value = value
        ts.producible = np.isfinite(value)
        # joint products: every by-product is sent down its conversion chain (cracking)
        ts.group_of = {}
        used = set(int(r) for r in primary if r >= 0)
        free = tb.raw & (tb.raw_value == 0)  # water
        terminal: set[int] = set()  # by-products at the end of a chain: nothing converts them further
        for r in sorted(used):
            items = [int(i) for i in np.nonzero(primary == r)[0]]
            if len(items) < 2:
                continue
            conv = {}
            for i in items:
                for c in np.nonzero(ts.rec_ok)[0]:
                    others = (tb.rin[c] > 0) & ~((np.arange(I) == i) | free)
                    prods = np.nonzero(tb.rout[c])[0]
                    if tb.rin[c, i] > 0 and not others.any() and len(prods) == 1 and int(prods[0]) in items and int(prods[0]) != i:
                        conv[i] = (int(c), int(prods[0]))
                        break
            order, left = [], list(items)
            while left:  # sources of the conversion chain first
                head = [i for i in left if not any(conv.get(j, (0, -1))[1] == i for j in left)]
                head = head or left[:1]
                order += head
                left = [i for i in left if i not in head]
            group = (int(r), order, conv)
            for i in items:
                ts.group_of[i] = group
            used |= {c for c, _ in conv.values()}
            terminal |= {i for i in items if i not in conv}
        # An item with several recipes is made from a terminal by-product whenever possible (solid fuel
        # from petroleum gas): that by-product has no other outlet, and a joint recipe stalls on whichever
        # of its products is not taken away.  It costs more crude oil than the cheapest mix, but the oil
        # chain can then never block itself.
        for i in np.nonzero(primary >= 0)[0]:
            if int(i) in ts.group_of:
                continue
            for c in np.nonzero(ts.rec_ok)[0]:
                ing = np.nonzero(tb.rin[c])[0]
                if tb.rout[c, i] > 0 and tb.nprod[c] == 1 and any(int(j) in terminal for j in ing) and all(int(j) in terminal or free[j] for j in ing):
                    primary[i] = int(c)
                    used.add(int(c))
                    break
        ts.primary = primary
        ts.used = set(int(x) for x in primary if x >= 0) | {c for g in ts.group_of.values() for c, _ in g[2].values()}
        ts.joint = {g[0] for g in ts.group_of.values()}
        # recipes the plan does not use (any more); their machines cannot be removed and keep competing
        ts.legacy = [int(r) for r in np.nonzero(ts.rec_ok)[0] if int(r) not in ts.used]
        # depth above the raw materials, and the order in which demand is pulled (final goods first)
        depth = np.zeros(I, int)
        for _ in range(I):
            new = depth.copy()
            for i in np.nonzero(primary >= 0)[0]:
                new[i] = 1 + depth[tb.rin[primary[i]] > 0].max()
            if (new == depth).all():
                break
            depth = new
        ts.depth = depth
        ts.order = [int(i) for i in np.argsort(-depth, kind="stable") if primary[i] >= 0]
        ts.depends = np.zeros((I, I), bool)  # [item, raw item]: the item's recipe chain reaches that raw material
        for i in np.argsort(depth, kind="stable"):
            if primary[i] < 0:
                continue
            for j in np.nonzero(tb.rin[primary[i]])[0]:
                ts.depends[i] |= ts.depends[j]
                if tb.raw[j]:
                    ts.depends[i, j] = True
        ts.rdepth = np.array([int(depth[tb.rout[r] > 0].max()) if (tb.rout[r] > 0).any() else 0 for r in range(tb.R)])
        # machine tiers: lowest cost of ownership per unit of speed among the machines that can be made now
        ih = s.item_hand
        ts.obtain = np.array([ih[i] >= 0 and bool(ts.hand_ok[ih[i]]) for i in range(I)])
        fuel0 = tb.fuel_items[0]
        joule_value = value[fuel0] / tb.fuel_value[fuel0] if np.isfinite(value[fuel0]) else 1.0 / tb.fuel_value[fuel0]

        def tco(k: int) -> float:
            item = s.kind_item[k]
            if not (ts.kind_ok[k] and ts.obtain[item] and np.isfinite(value[item]) and tb.rate[k] > 0):
                return math.inf
            return (value[item] + (tb.draw_w[k] + tb.fuel_w[k]) * cfg.tco_seconds * joule_value) / tb.rate[k]

        def ranked(kinds: list[int]) -> list[int]:
            costs = sorted((tco(k), k) for k in kinds)
            return [k for c, k in costs if c < math.inf]

        ts.tiers = [ranked(tb.rkinds[r]) for r in range(tb.R)]  # best first
        ts.miner_tiers = [ranked(tb.miners[r]) for r in range(len(RESOURCES))]
        self._tech_cache[key] = ts
        return ts

    def _final_used(self) -> set:
        """The recipes the plan uses once every technology is done."""
        if not hasattr(self, "_final"):
            self._final = self._tech_state(np.ones(self.spec.n_techs, bool)).used
        return self._final

    def _tier(self, v: _View, ts: _TechState, kinds: list[int], pending: dict, cache: dict, mask: np.ndarray | None = None) -> int:
        """The best tier whose machine can really be made: everything its hand craft still lacks is a raw
        material or comes out of a machine that exists (the first steel cannot come from a steel furnace).
        With ``mask`` a tier whose item is at hand or can be crafted *right now* wins over a better one
        that cannot: machines draw scarce intermediates continuously, so a hand craft that waits for a
        whole set of them (six steel plates for a steel furnace) may wait for ever while the factory is
        short of exactly that item.  If no tier qualifies the best one is kept: as a build candidate it
        puts its missing materials on the plan."""
        s = self.spec
        if not kinds:
            return -1
        makeable = -1
        for k in kinds:
            item = int(s.kind_item[k])
            state = cache.get(item)
            if state is None:
                h = int(s.item_hand[item])
                if v.stock[item] + pending.get(item, 0.0) >= 1 or (mask is not None and h >= 0 and mask[s.craft_slice.start + h]):
                    state = 2
                else:
                    state = 1 if self._hand_makeable(v, ts, item) else 0
                cache[item] = state
            if state == 2 or (state == 1 and mask is None):
                return k
            if state == 1 and makeable < 0:
                makeable = k
        return makeable if makeable >= 0 else kinds[0]

    # ------------------------------------------------------------------ the pull planner
    def _expand(self, ts: _TechState, demand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pull ``demand`` [items/s] through the recipe graph.  -> (cycles/s per recipe, what is left:
        the raw materials to extract (> 0) and unavoidable surpluses (< 0))."""
        tb = self.tb
        d = demand.astype(float).copy()
        y = np.zeros(tb.R)
        solved = set()
        for i in ts.order:
            group = ts.group_of.get(i)
            if group is not None:
                if group[0] in solved:
                    continue
                solved.add(group[0])
                joint, items, conv = group
                alpha = {j: float(tb.rout[joint, j]) for j in items}
                beta = {j: -float(d[j]) for j in items}
                x = 0.0
                for j in items:  # the surplus of j, alpha x + beta, must not be negative; all of it is converted
                    if alpha[j] > 1e-12:
                        x = max(x, -beta[j] / alpha[j])
                    if j in conv:
                        c, to = conv[j]
                        ratio = tb.rout[c, to] / tb.rin[c, j]
                        alpha[to] += ratio * alpha[j]
                        beta[to] += ratio * beta[j]
                y[joint] += x
                d += x * (tb.rin[joint] - tb.rout[joint])
                for j in items:
                    if j in conv and d[j] < -1e-12:
                        c, _ = conv[j]
                        cyc = -d[j] / tb.rin[c, j]
                        y[c] += cyc
                        d += cyc * (tb.rin[c] - tb.rout[c])
                continue
            if d[i] <= 1e-12:
                continue
            r = ts.primary[i]
            cyc = d[i] / tb.rout[r, i]
            y[r] += cyc
            d += cyc * (tb.rin[r] - tb.rout[r])
        return y, d

    def _final_demand(self, v: _View, ts: _TechState, mem: _Memory, pending: dict):
        """-> (fixed, science, rocket) demand vectors in items/s and the number of labs wanted.  ``fixed`` are
        one-off needs that are never scaled down: trigger items, the silo's ingredients, machine materials."""
        s, tb, cfg = self.spec, self.tb, self.cfg
        I = s.n_items
        base, science, rocket = np.zeros(I), np.zeros(I), np.zeros(I)
        # science packs for the research that is left
        open_ = ~v.tech_done.astype(bool)
        if self.defend:
            open_ &= ~tb.defence_skip
        left = (s.tech_cost[open_, None] * s.tech_packs[open_]).sum(0).astype(float)
        if v.research_cur >= 0:
            left -= float(v.research_frac) * s.tech_cost[v.research_cur] * s.tech_packs[v.research_cur]
        left -= v.stock
        types = [int(p) for p in s.science_idx if ts.producible[p]]
        labs = min(cfg.labs, cfg.labs_per_pack * len(types)) if ts.obtain[s.kind_item[tb.lab_kind]] or v.machines[tb.lab_kind] > 0 else 0
        for p in types:
            if left[p] > 0 and labs > 0:
                science[p] = min(cfg.science_rate, left[p] / cfg.science_horizon)
        # trigger technologies within reach: their item has to be produced
        for t in ts.avail_trigger:
            i = int(s.tech_trigger_item[t])
            missing = float(s.tech_trigger_count[t] - v.produced[i])
            if missing > 0 and ts.producible[i] and not tb.is_machine_item[i]:
                base[i] += missing / 120.0
        # the silo's own ingredients, as soon as all of them can be made
        silo_item = int(s.kind_item[tb.silo_kind])
        h = int(s.item_hand[silo_item])
        have_silo = v.machines[tb.silo_kind] + v.stock[silo_item] + pending.get(silo_item, 0) >= 1
        if h >= 0 and not have_silo and ts.producible[s.hand_in[h] > 0].all():
            base += np.maximum(s.hand_in[h] - v.stock, 0.0) / cfg.silo_seconds
        # the rocket: ingredients of the remaining rocket parts
        ing = s.kind_in[tb.silo_kind].astype(float)
        if not v.launched and ts.producible[ing > 0].all():
            need = np.maximum((s.rocket_parts_required - float(v.rocket_parts)) * ing - v.stock * (ing > 0), 0.0)
            rocket = np.minimum(ing * s.rocket_parts_required / cfg.rocket_seconds, need / 300.0)
        if mem.mall_rate is not None:
            base += np.where(ts.producible, mem.mall_rate, 0.0)
        if self.defend:
            self._defence_demand(v, ts, mem, pending, base)
        return base, science, rocket, labs

    # ---- defence
    def _turrets_wanted(self, v: _View, mem: _Memory) -> float:
        """Gun turrets the factory should have: a few early, then in proportion to its size (the share of
        an attack that turrets engage falls with machines per turret) and to the attacks it observes."""
        cfg, g = self.cfg, self.tb.gun_kind
        n = float(v.machines.sum() - v.machines[g])
        if n < cfg.turrets_after:
            return 0.0
        return float(min(cfg.turrets_max, cfg.turrets_min + cfg.turrets_per_machine * n + cfg.turrets_per_attack * mem.attack_rate))

    def _ammo_item(self, v: _View, ts: _TechState) -> int:
        """The magazine to produce: the best one that is unlocked once evolution makes it worth its steel."""
        tb = self.tb
        if float(v.evolution) >= self.cfg.piercing_evolution:
            for i in tb.ammo:
                if ts.producible[i]:
                    return i
        return tb.ammo[-1]

    def _defence_demand(self, v: _View, ts: _TechState, mem: _Memory, pending: dict, base: np.ndarray) -> None:
        """Turrets, magazines and repair packs enter the production plan as fixed demands (never scaled down)."""
        s, tb, cfg = self.spec, self.tb, self.cfg
        g = tb.gun_kind
        item = int(s.kind_item[g])
        have = float(v.machines[g] + v.stock[item] + pending.get(item, 0.0))
        want = self._turrets_wanted(v, mem)
        if ts.producible[item] and want > have:
            base[item] += (want - have) / cfg.turret_seconds
        if tb.ammo and (have > 0 or want > 0):
            ammo = self._ammo_item(v, ts)
            lack = cfg.ammo_stock - float(v.stock[ammo])
            if ts.producible[ammo] and lack > 0:
                base[ammo] += lack / cfg.ammo_seconds
        if tb.repair >= 0 and ts.producible[tb.repair] and want > 0:
            lack = cfg.repair_stock - float(v.stock[tb.repair])
            if lack > 0:
                base[tb.repair] += lack / 300.0

    def _defence(self, v: _View, ts: _TechState, mask: np.ndarray, mem: _Memory, pending: dict, queue_ok: bool):
        """Place every turret in stock; craft the first turrets and magazines by hand until machines make them."""
        s, tb, cfg = self.spec, self.tb, self.cfg
        dt = float(v.t) - mem.threat_t
        if dt >= 30.0:  # the observed attack rate: kills and losses per minute, with a memory of attack_tau
            n = float(v.kills + v.losses)
            w = math.exp(-dt / cfg.attack_tau)
            mem.attack_rate = w * mem.attack_rate + (1.0 - w) * max(n - mem.threat_n, 0.0) / dt * 60.0
            mem.threat_t, mem.threat_n = float(v.t), n
        g = tb.gun_kind
        item = int(s.kind_item[g])
        want, have = self._turrets_wanted(v, mem), float(v.machines[g])
        a = s.build_slice.start + g
        if mask[a] and have < want:
            return a
        h = int(s.item_hand[item])
        if h < 0 or not ts.hand_ok[h] or want <= 0:
            return None  # the turret technology is not there yet
        total = have + float(v.stock[item]) + pending.get(item, 0.0)
        if queue_ok and total < min(want, cfg.turrets_by_hand) and mask[s.craft_slice.start + h]:
            return s.craft_slice.start + h
        if tb.ammo and queue_ok and total > 0:
            ammo = tb.ammo[-1]
            ha = int(s.item_hand[ammo])
            if (ha >= 0 and mask[s.craft_slice.start + ha] and self._capacity(v, ammo) <= 0
                    and float(v.stock[ammo]) + pending.get(ammo, 0.0) < cfg.magazines_by_hand):
                return s.craft_slice.start + ha
        return None

    def _raw_limits(self, v: _View, ts: _TechState) -> dict[int, float]:
        """Largest extraction rate per raw item that the map allows (existing machines + free positions)."""
        s, tb = self.spec, self.tb
        lim = {}
        for r in range(len(RESOURCES)):
            kinds = tb.miners[r]
            if not kinds:
                continue
            out = lambda k: tb.rate[k] * float(s.kind_out[k, tb.res_item[r]])
            if tb.res_solid[r]:
                have = sum(v.machines[k] * out(k) for k in kinds)
                tier = ts.miner_tiers[r][0] if ts.miner_tiers[r] else kinds[-1]
                lim[tb.res_item[r]] = have + max(float(v.spots_free[r]), 0.0) * out(tier) if v.ore[r] > 0 else 0.0
            else:  # wells: the summed yield is all there is
                lim[tb.res_item[r]] = float(v.ore[r]) * out(kinds[0])
        # Machines of abandoned recipes (basic oil processing) cannot be removed and take their fair
        # share of a scarce raw material: what they would get when the plan asks for everything.
        for rec in ts.legacy:
            cap = float(sum(v.machines[k] * tb.rate[k] for k in tb.rkinds[rec]))
            if cap <= 0:
                continue
            for i in lim:
                take = cap * tb.rin[rec, i]
                if take > 0 and lim[i] > 0:
                    lim[i] -= lim[i] * take / (take + lim[i])
        return lim

    def _plan(self, v: _View, ts: _TechState, mem: _Memory, pending: dict, mask: np.ndarray | None = None) -> tuple[list[_Cand], int]:
        s, tb, cfg = self.spec, self.tb, self.cfg
        fixed, science, rocket, labs = self._final_demand(v, ts, mem, pending)
        m = v.machines
        y, d = self._expand(ts, fixed + science + rocket)
        lim = self._raw_limits(v, ts)
        for _ in range(3):
            # The map cannot sustain the plan (oil yield, drill positions).  Give up, in this order: the
            # rocket's share, then the science packs that need the scarce raw material.  Nothing else
            # shrinks: a factory that is short of oil still needs all of its steel.
            over = [(d[i] / max(cap, 1e-9), i) for i, cap in lim.items() if d[i] > 0.95 * cap + 1e-9]
            if not over:
                break
            i = max(over)[1]
            room = 0.95 * lim[i]
            _, d_sci = self._expand(ts, fixed + science)
            if d_sci[i] <= room:
                rocket = rocket * min(1.0, max(0.0, (room - d_sci[i]) / max(d[i] - d_sci[i], 1e-9)))
            else:
                rocket = rocket * 0.0
                uses = ts.depends[:, i]
                _, d_fix = self._expand(ts, fixed + np.where(uses, 0.0, science))
                share = min(1.0, max(0.02, (room - d_fix[i]) / max(d_sci[i] - d_fix[i], 1e-9)))
                science = np.where(uses, share * science, science)
            y, d = self._expand(ts, fixed + science + rocket)
        cands: list[_Cand] = []
        target = m.astype(float).copy()
        makeable: dict[int, int] = {}
        at_hand: dict[int, int] = {}

        def want(kind: int, cap: float, need: float, per: float, depth: int, limit: float = math.inf) -> None:
            if kind < 0 or per <= 0 or cap >= need - 1e-9:
                return
            n = int(min(math.ceil((need - cap) / per - 1e-9), limit))
            if n >= 1:
                cands.append(_Cand(kind, cap / need, depth, n))
                target[kind] += n

        # Abandoned machines take a share of a scarce raw material in proportion to what they ask for (basic
        # oil refineries: half the yield per barrel).  They cannot be removed, only out-competed.
        crowd = {}
        for i, cap_i in lim.items():
            if d[i] > 0.9 * cap_i:
                take = float(sum(v.machines[k] * tb.rate[k] * tb.rin[rec, i] for rec in ts.legacy for k in tb.rkinds[rec]))
                if take > 0:
                    crowd[i] = take
        final_used = self._final_used()
        for r in np.nonzero(y > 1e-9)[0]:
            k = self._tier(v, ts, ts.tiers[r], pending, at_hand, mask)
            have = float(sum(m[kk] for kk in tb.rkinds[r]))
            cap = float(sum(m[kk] * tb.rate[kk] for kk in tb.rkinds[r]))
            need = y[r] / cfg.utilisation
            if int(r) in ts.joint:  # a joint recipe shares the room of its products with the converters: keep it dominant
                need *= cfg.joint_margin
            for i, take in crowd.items():
                if tb.rin[r, i] > 0:
                    need = max(need, cfg.legacy_dilution * take / tb.rin[r, i])
            # a recipe that a later technology replaces is only bridged: its machines can never be removed
            limit = math.inf if int(r) in final_used else cfg.max_transitional - have
            want(k, cap, need, tb.rate[k] if k >= 0 else 0.0, int(ts.rdepth[r]), limit)

        def miners(r: int) -> None:
            item = tb.res_item[r]
            if d[item] <= 1e-9:
                return
            k = self._tier(v, ts, ts.miner_tiers[r], pending, makeable)
            if k < 0:
                return
            per_cycle = float(s.kind_out[k, item])
            need = d[item] / cfg.utilisation
            urgent = False
            if tb.res_solid[r]:  # drills: what the standing ones can still deliver, not how many there are
                nominal, cap, left = self._ore_state(v, mem, r)
                # the slots under the standing drills are nearly empty: a new drill before anything else,
                # while there are still plates to make one from (a factory without ore cannot make drills)
                urgent = nominal > 0 and left < cfg.ore_guard * min(nominal, need)
            else:  # pumpjacks: 10 x yield per cycle; all wells share the mean yield here
                wells = float(v.spots_free[r] + sum(m[kk] for kk in tb.miners[r]))
                per_cycle *= float(v.ore[r]) / max(wells, 1.0)
                cap = float(sum(m[kk] * tb.rate[kk] for kk in tb.miners[r])) * per_cycle
            limit = float(v.spots_free[r])
            if tb.fuel_w[k] > 0:
                limit = min(limit, cfg.max_burner_miners - float(m[k]))
            before = len(cands)
            want(k, cap, need, tb.rate[k] * per_cycle, 0, limit)
            if len(cands) > before and tb.res_solid[r]:
                # Ore income is the root of everything: every machine built downstream turns plates into
                # stock that a hand craft cannot wait for (machines take fractions all the time, a craft
                # needs a whole set at one instant), so drills go first while the supply is thin.
                if urgent:
                    cands[-1].fulfil = -1.0
                elif cands[-1].fulfil < cfg.income_first:
                    cands[-1].fulfil = -0.5

        fuel0 = tb.fuel_items[0]
        fuel_res = [r for r in range(len(RESOURCES)) if tb.res_item[r] == fuel0]
        for r in range(len(RESOURCES)):
            if r not in fuel_res:
                miners(r)
        if labs > m[tb.lab_kind]:
            want(tb.lab_kind, float(m[tb.lab_kind]), float(labs), 1.0, 50)
        if ts.obtain[s.kind_item[tb.silo_kind]] and ts.kind_ok[tb.silo_kind] and m[tb.silo_kind] < 1:
            want(tb.silo_kind, 0.0, 1.0, 1.0, 60)
        if d[tb.water] > 1e-9:
            want(tb.pump_kind, float(m[tb.pump_kind]) * tb.pump_rate, d[tb.water], tb.pump_rate, 0)
        # the first fuel of the priority list feeds the burners and boilers of the planned factory
        load_w = float(target @ tb.draw_w) + float(target @ tb.fuel_w)
        d[fuel0] += cfg.fuel_margin * cfg.load_factor * load_w / tb.fuel_value[fuel0]
        for r in fuel_res:
            miners(r)
        cands.sort(key=lambda c: (int(c.fulfil * 10), c.depth, -c.missing))
        # what the next builds are made of becomes demand of the next plan
        need = np.zeros(s.n_items)
        for c in cands[:cfg.mall_candidates]:
            need += min(c.missing, 4) * tb.mall[s.kind_item[c.kind]]
        mem.mall_rate = np.maximum(need - v.stock, 0.0) / cfg.mall_seconds
        return cands, labs

    # ------------------------------------------------------------------ hand crafting helpers
    def _hand_plan(self, stock: np.ndarray, hand_ok: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray]:
        """What one craft of hand recipe ``h`` would take from the stock, and what it lacks (items that
        cannot be hand-crafted).  Mirrors ``MacroCodec.hand_plan``."""
        s, tb = self.spec, self.tb
        need = s.hand_in[h].astype(float).copy()
        consume, short = np.zeros(s.n_items), np.zeros(s.n_items)
        for lv in s.hand_levels:
            n = need[lv]
            use = np.minimum(n, stock[lv])
            deficit = n - use
            hi = s.item_hand[lv]
            can = (hi >= 0) & hand_ok[np.maximum(hi, 0)]
            crafts = np.where(can, np.ceil(deficit / tb.item_yield[lv] - 1e-6), 0.0)
            short[lv] = np.where(can, 0.0, deficit)
            consume[lv] = use
            need = need + crafts @ tb.item_ing[lv]
        return consume, short

    def _bill_held(self, avail: np.ndarray, item: int) -> float:
        """What the strategist holds of a part of a bill (bill v3): for the chest role every container item together (``MacroSpec.bill_containers``), for any
        other item its own count.  Under the patience of ``claim_bill`` a bill short of this is waited for, then left alone for a while."""
        s = self.spec
        if s.bill and len(s.bill_containers) and item in {int(i) for i in s.bill_wcols[s.bill_w_chest]}:
            return float(sum(math.floor(avail[int(c)] + 1e-9) for c in s.bill_containers))
        return float(avail[item])

    def _craft(self, v: _View, ts: _TechState, mask: np.ndarray, item: int, reserved: np.ndarray, queue_ok: bool,
               keep: bool = False):
        """Try to hand-craft ``item``.  -> (action | None, shortage vector | None).  With ``keep`` a craft
        that cannot be done yet reserves everything it will take, so that later candidates leave it alone."""
        s = self.spec
        h = int(s.item_hand[item])
        if h < 0 or not ts.hand_ok[h]:
            return None, None
        consume, short = self._hand_plan(v.stock, ts.hand_ok, h)
        a = s.craft_slice.start + h
        if not mask[a]:
            if keep:
                reserved |= (consume > 0) | (short > 0)
            return None, (short if short.sum() > 1e-6 else None)
        if not queue_ok or (reserved & (consume > 0)).any():
            return None, None
        return a, None

    # ------------------------------------------------------------------ decisions
    def _memory(self, e: int, v: _View) -> _Memory:
        mem = self._mem.get(e)
        if mem is None or float(v.t) < mem.t - 1e-6:  # first call, or the env started a new episode
            mem = self._mem[e] = _Memory()
            mem.ore0, mem.slots0 = v.ore.astype(float).copy(), (v.spots_free + self._drills(v)).astype(float)
            mem.hand = np.zeros(len(RESOURCES))
        mem.t = float(v.t)
        done = len(mem.queue) - int(v.queue_len)  # FIFO: the oldest crafts have been delivered
        if done > 0:
            del mem.queue[:done]
        return mem

    def _drills(self, v: _View) -> np.ndarray:
        """[5] machines standing on each resource."""
        return np.array([float(sum(v.machines[k] for k in self.tb.miners[r])) for r in range(len(RESOURCES))])

    def _ore_state(self, v: _View, mem: _Memory, r: int) -> tuple[float, float, float]:
        """Drills on solid resource ``r``: (ore/s at full speed, ore/s they can deliver for the next
        ``ore_horizon`` seconds, ore they can still reach).

        Every drill mines only the ore under its own slot, so a drill count says little about the future:
        the ore the standing drills were given (slots x ore per slot, a share of it for burner drills) minus
        what the drills have mined so far is all they will ever deliver.  Both are estimated from RawObs alone:
        ore per slot = ore in the ground / drill slots at the start of the episode, mined = produced - mined
        by hand.  Drills that visibly stand idle while their ore is wanted count as empty whatever the estimate."""
        s, tb, cfg = self.spec, self.tb, self.cfg
        item = tb.res_item[r]
        kinds = tb.miners[r]
        nominal = float(sum(v.machines[k] * tb.rate[k] * s.kind_out[k, item] for k in kinds))
        if nominal <= 0:
            return 0.0, 0.0, 0.0
        per_slot = mem.ore0[r] / max(mem.slots0[r], 1.0)
        given = float(sum(v.machines[k] * (1.0 if tb.full_slot.get(k, True) else cfg.burner_share) for k in kinds)) * per_slot
        left = max(0.0, given - max(0.0, float(v.produced[item]) - mem.hand[r]))
        rate = min(nominal, left / cfg.ore_horizon)
        cap = float(self._cap(v)[item])
        if v.stock[item] < 0.5 * cap and v.power_sat > 0.9:  # the ore is wanted and there is power: what do the drills do?
            seen = float(sum(v.working[k] * tb.rate[k] * s.kind_out[k, item] for k in kinds))
            if seen < 0.5 * nominal:
                rate, left = min(rate, seen), min(left, seen * cfg.ore_horizon)
        return nominal, rate, left

    def _cap(self, v: _View) -> np.ndarray:
        """[I] the stock level above which machine output stays in the machine: ``MacroCodec.caps`` of this env's machines (so ``caps_off`` is honoured)."""
        c = getattr(v, "caps", None)
        if c is None:
            c = v.caps = self.codec.caps(torch.as_tensor(np.asarray(v.machines, np.float32)).unsqueeze(0))[0].numpy().astype(float)
        return c

    def _busy(self, v: _View) -> float:
        """Seconds until the builder is free, when this strategist plays jobs and the backend reports it (else 0): a job on the builder ends the
        issue of BUILD, REMOVE and CONNECT, and a job that is pending (``pending_job``, -2 for housekeeping) is never issued again."""
        if not self.job_aware:
            return 0.0
        busy = float(v.builder_busy)
        if busy <= 0 and int(v.pending_job) != PENDING_NONE:
            busy = 1.0
        return max(busy, 0.0)

    def _bill_list(self, kind: int) -> list[tuple[int, float]]:
        """The items besides the machine and the poles that a BUILD of ``kind`` takes from the stock as a job: the codec's bill (``spec.kind_bill``) under
        ``bill``, and in the real game for the kinds its backend runs as jobs (a superset of what that job takes, see docs/SCRIPTED_EXECUTOR.md O)."""
        if not (self.spec.bill or (self.real_jobs and self.tb.job_kind[kind])):
            return []
        row, item = self.spec.kind_bill[kind], int(self.spec.kind_item[kind])
        return [(int(i), float(row[i])) for i in np.nonzero(row > 0)[0] if i != item and i != self.codec.bill_pole]

    def _failing(self, v: _View, mem: _Memory, kind: int) -> bool:
        """Is this kind's job record bad (``skill_record``: success share, jobs) and was it tried within the cooldown?  A failing kind is retried once per
        cooldown, not at every decision.  True: do not issue it now."""
        rec = np.asarray(v.skill_record)
        if rec.ndim != 2 or float(rec[kind, 4]) < self.cfg.fail_jobs or float(rec[kind, 0]) >= self.cfg.fail_success:
            return False
        if float(v.t) < mem.next_try.get(kind, -math.inf):
            return True
        mem.next_try[kind] = float(v.t) + self.cfg.fail_cooldown
        return False

    def _remove(self, v: _View, ts: _TechState, mask: np.ndarray, mem: _Memory):
        """REMOVE the weakest drill of a resource whose every slot is taken while ore is left and the standing drills can reach little of it (a burner
        drill reaches a third of its slot): its slot is then free for a drill that reaches all of it.  Only for kinds the spec says are removable."""
        s, tb, cfg = self.spec, self.tb, self.cfg
        if not s.remove or self._busy(v) > 0:
            return None
        for r in range(len(RESOURCES)):
            if not tb.res_solid[r] or v.spots_free[r] >= 1 or v.ore[r] <= 0:
                continue
            kinds = [k for k in tb.miners[r] if v.machines[k] >= 1 and s.kind_removable[k] and mask[s.remove_slice.start + k]]
            if not kinds:
                continue
            per_slot = float(mem.ore0[r]) / max(float(mem.slots0[r]), 1.0)
            if self._ore_state(v, mem, r)[2] >= cfg.remove_reach * per_slot:
                continue
            return s.remove_slice.start + min(kinds, key=lambda k: tb.rate[k])
        return None

    def _sustained(self, v: _View, mem: _Memory, r: int) -> float:
        return self._ore_state(v, mem, r)[1]

    def _act_one(self, e: int, v: _View, mask: np.ndarray) -> int:
        s = self.spec
        mem = self._memory(e, v)
        if self.cfg.bill_idle_patience and self._busy(v) > 0:  # docs/SCRIPTED_EXECUTOR.md section 8: every decision, whichever candidate it reaches
            mem.last_busy_t = float(v.t)
        pending: dict[int, float] = {}
        for item, amount in mem.queue:
            pending[item] = pending.get(item, 0.0) + amount
        a, why = self._decide(v, mask, mem, pending)
        mem.reason = why
        if a in (s.A_WAIT, s.A_WAIT_LONG) or s.mine_slice.start <= a < s.mine_slice.stop:
            mem.idle += 1
        else:
            mem.idle = 0
        if s.mine_slice.start <= a < s.mine_slice.stop:
            r = self.tb.mine_res[int(s.mine_item_idx[a - s.mine_slice.start])]
            if r >= 0:
                mem.hand[r] += float(s.mine_yield[a - s.mine_slice.start])
        if s.craft_slice.start <= a < s.craft_slice.stop:
            h = a - s.craft_slice.start
            for i in np.nonzero(s.hand_out[h])[0]:
                mem.queue.append((int(i), float(s.hand_out[h, i])))
                break
        return int(a)

    def _decide(self, v: _View, mask: np.ndarray, mem: _Memory, pending: dict) -> tuple[int, str]:
        s, cfg = self.spec, self.cfg
        if mask[s.A_LAUNCH]:
            return s.A_LAUNCH, "launch"
        ts = self._tech_state(v.tech_done)
        a = self._research(v, ts, mask)
        if a is not None:
            return a, "research"
        a = self._fuel(v, ts, mask, last_resort=False)
        if a is not None:
            return a, "fuel"
        queue_ok = int(v.queue_len) < CRAFT_QUEUE_MAX and float(v.queue_time) < cfg.max_queue_seconds
        if self.defend:
            a = self._defence(v, ts, mask, mem, pending, queue_ok)
            if a is not None:
                return a, "defence"
        cands, _labs = self._plan(v, ts, mem, pending, mask)
        a = self._hand_science(v, ts, mask, pending, queue_ok)
        if a is not None:
            return a, "science by hand"
        a = self._remove(v, ts, mask, mem)
        if a is not None:
            return a, "remove"
        a, why, shortage = self._build(v, ts, mask, cands, pending, queue_ok, mem)
        if a is not None:
            return a, why
        a = self._hand_mine(v, ts, mask, shortage, mem)
        if a is not None:
            return a, "mine by hand"
        a = self._fuel(v, ts, mask, last_resort=True)
        if a is not None:
            return a, "fuel"
        busy = self._busy(v)
        if busy > 0 and busy < cfg.wait_long_busy:  # a job on the builder ends soon: look again after 10 s, not after a minute
            return s.A_WAIT, "wait for the builder"
        if mem.idle >= cfg.idle_before_long and int(v.queue_len) == 0:
            return s.A_WAIT_LONG, "wait"
        return s.A_WAIT, "wait"

    # ---- research
    def _capacity(self, v: _View, item: int) -> float:
        """Items/s of ``item`` the existing crafting machines make at full speed."""
        s, tb = self.spec, self.tb
        return float(sum(v.machines[k] * tb.rate[k] * s.kind_out[k, item] for r in np.nonzero(tb.rout[:, item])[0] for k in tb.rkinds[r]))

    def _hand_makeable(self, v: _View, ts: _TechState, item: int) -> bool:
        """Can ``item`` be hand-crafted from what the factory has or makes?  (Everything the craft lacks
        is a raw material or the product of a machine that exists.)"""
        s, tb = self.spec, self.tb
        h = int(s.item_hand[item])
        if h < 0 or not ts.hand_ok[h]:
            return False
        _, short = self._hand_plan(v.stock, ts.hand_ok, h)
        return all(tb.raw[i] or self._capacity(v, int(i)) > 0 for i in np.nonzero(short > 1e-9)[0])

    def _research(self, v: _View, ts: _TechState, mask: np.ndarray):
        """The best technology the mask offers whose packs are in stock, in production or few enough to
        be crafted by hand (research cannot be switched, so nothing is started that would stall the labs)."""
        s, tb, cfg = self.spec, self.tb, self.cfg
        sl = s.research_slice
        if not mask[sl].any():
            return None
        best, best_score = None, -1.0
        first = {}
        if self.defend:  # military technologies: in their own order, each from the evolution it waits for
            evo = float(v.evolution)
            first = {t: n for n, (t, gate) in enumerate(tb.defence_order) if not gate or evo >= getattr(cfg, gate)}
        for j, t in enumerate(s.research_techs):
            if not mask[sl.start + j]:
                continue
            if self.defend and (tb.defence_skip[t] or (t in tb.defence_gate and t not in first)):
                continue
            supplied = True
            for p in np.nonzero(s.tech_packs[t])[0]:
                lack = float(s.tech_cost[t] * s.tech_packs[t, p] - v.stock[p])
                if lack <= 0 or self._capacity(v, int(p)) > 0:
                    continue
                if lack <= cfg.hand_science_max and self._hand_makeable(v, ts, int(p)):
                    continue  # few enough to be crafted by hand
                supplied = False
                break
            if not supplied:  # never start what the labs cannot finish: research cannot be switched
                continue
            score = (100.0 * tb.immediate[t] + 1.0 + tb.descendants[t]) / tb.lab_seconds[t]
            if t in first:
                score = 1e9 - first[t]
            if score > best_score:
                best, best_score = sl.start + j, score
        return best

    def _hand_science(self, v: _View, ts: _TechState, mask: np.ndarray, pending: dict, queue_ok: bool):
        """Science packs of the running research that no machine makes yet are crafted by hand."""
        s, tb = self.spec, self.tb
        t = int(v.research_cur)
        if t < 0 or v.machines[tb.lab_kind] <= 0 or not queue_ok:
            return None
        left = (1.0 - float(v.research_frac)) * s.tech_cost[t]
        for p in np.nonzero(s.tech_packs[t])[0]:
            p = int(p)
            lack = left * s.tech_packs[t, p] - v.stock[p] - pending.get(p, 0.0)
            if lack <= 0 or self._capacity(v, p) > 0 or pending.get(p, 0.0) >= 2:
                continue
            h = int(s.item_hand[p])
            if h >= 0 and mask[s.craft_slice.start + h]:
                return s.craft_slice.start + h
        return None

    # ---- fuel
    def _fuel(self, v: _View, ts: _TechState, mask: np.ndarray, last_resort: bool):
        """Hand-mine fuel before the burners and boilers run dry.  While the shortfall is something a
        pair of hands can cover this comes before everything else; in a big factory it is only done
        instead of waiting (there the plan's coal drills are the answer, and a dead plant restarts on
        whatever is mined)."""
        s, tb, cfg = self.spec, self.tb, self.cfg
        m = v.machines
        plant = min(m[tb.boiler_kind] * tb.boiler_w, m[tb.gen_kind] * tb.gen_w) if m[tb.pump_kind] >= 1 else 0.0
        burn_w = float(m @ tb.fuel_w) + min(float(v.power_demand), float(plant))
        if burn_w <= 0:
            return None
        energy = float(sum(v.stock[f] * tb.fuel_value[f] for f in tb.fuel_items))
        if energy >= burn_w * cfg.fuel_reserve_seconds:
            return None
        supply_w = 0.0
        for r in range(len(RESOURCES)):
            item = tb.res_item[r]
            if tb.fuel_value[item] > 0:
                supply_w += float(sum(m[k] * tb.rate[k] * s.kind_out[k, item] for k in tb.miners[r])) * tb.fuel_value[item]
        if supply_w >= burn_w and energy > burn_w * 10.0:
            return None  # the drills keep up; the stock is just low
        options = [(float(s.mine_yield[i]) * tb.fuel_value[int(item)], tb.mine_action[int(item)])
                   for i, item in enumerate(s.mine_item_idx) if tb.fuel_value[int(item)] > 0 and mask[tb.mine_action[int(item)]]]
        if not options:
            return None
        joules, action = max(options)
        hand_w = joules / (float(s.action_durations[action]) / 60.0)
        if not last_resort and burn_w - supply_w > hand_w:
            return None
        return action

    # ---- building
    def _power_unit(self, v: _View, ts: _TechState, extra_w: float) -> int:
        """-> the kind to add so that the steam plant can carry ``extra_w`` more (or -1 if it already can)."""
        tb, cfg = self.tb, self.cfg
        m = v.machines
        boilers, engines, pumps = m[tb.boiler_kind] * tb.boiler_w, m[tb.gen_kind] * tb.gen_w, m[tb.pump_kind]
        cap = min(boilers, engines) if pumps >= 1 else 0.0
        if cap >= (float(m @ tb.draw_w) + extra_w) * cfg.power_margin:
            return -1
        if pumps < 1:
            return tb.pump_kind
        return tb.boiler_kind if boilers <= engines else tb.gen_kind

    def _build(self, v: _View, ts: _TechState, mask: np.ndarray, cands: list[_Cand], pending: dict, queue_ok: bool, mem: _Memory | None = None):
        """Work through the candidates in priority order.  -> (action | None, reason, shortage of the first blocked one)."""
        s, tb, cfg = self.spec, self.tb, self.cfg
        mem = mem if mem is not None else _Memory()
        busy = self._busy(v)
        if cfg.bill_idle_patience and busy > 0:
            mem.last_busy_t = float(v.t)
        avail = v.stock.astype(float).copy()  # what earlier (more important) candidates have not claimed
        pend = dict(pending)  # hand crafts in flight, likewise
        reserved = np.zeros(s.n_items, bool)
        first_short = None
        poles_claimed = 0.0
        fill_claimed = 0.0
        fill_item = int(self.codec.fill_idx)  # MacroSpec(landfill=True): the landfill under a pole line across water (-1 without the setting)
        pole_items, chest_items = [int(i) for i in s.pole_idx], [int(i) for i in s.chest_idx]
        # bill v3: the chest role of a bill is filled by any container item (MacroSpec.bill_containers, cheapest first), so its claim reads the containers
        # together (the stock of every one of them, and the cheapest one that can be hand-made when none is in stock): with the wood gone the strategist
        # then crafts iron chests instead of waiting for wood for ever
        # Job play in the real game (--job-materials, issue 61): the chest role is the one container the bill itself names (the design's chest, the item a job
        # takes from the stock; the level's vocabulary gives it as ``bill_wcols[bill_w_chest]``), so that a wood shortfall for the chests is mined at once
        # as under bill v3, instead of being left to ``_hand_mine`` (the first blocked shortfall of the decision only; nothing mined during the 90 s patience).
        # Without job play both stay empty.
        chest_roles = {int(i) for i in s.bill_wcols[s.bill_w_chest]} if (s.bill or self.real_jobs) else set()
        containers = [int(i) for i in s.bill_containers] if s.bill else ([int(i) for i in s.bill_wcols[s.bill_w_chest]] if self.real_jobs else [])
        pole_queue_ok = int(v.queue_len) < CRAFT_QUEUE_MAX

        def blocked(short) -> None:
            nonlocal first_short
            if short is not None and first_short is None:
                first_short = short
                if short.sum() <= cfg.reserve_limit:  # keep what it waits for away from the later candidates
                    reserved[short > 0] = True

        def mine_now(short: np.ndarray):
            """The MINE action of a raw material of ``short`` that only the hand gives (no drill mines it: wood) and the mask allows now, else None.
            Job play mines such a shortfall at once (issue 61 fix (b) for the chests, PR #70's checks for the poles) instead of blocking on it: a blocked
            shortfall is mined only when it is the first of the decision (``_hand_mine``), and an earlier candidate may lack something else."""
            for i in np.nonzero(short > 0)[0]:
                m = tb.mine_action.get(int(i))
                if m is not None and tb.mine_res[int(i)] < 0 and mask[m]:
                    return m
            return None

        def obtain(items: list[int], enough: float, q_ok: bool, mine: bool = False):
            """Hand-craft towards ``enough`` of the first makeable item type.  -> action | None (wait).  With ``mine``, a shortfall that only the
            hand gives is mined at once (``mine_now``)."""
            for it in items:
                h = int(s.item_hand[it])
                if h < 0 or not ts.hand_ok[h]:
                    continue
                if avail[it] + pend.get(it, 0.0) >= enough:
                    return None  # already on its way
                a, short = self._craft(v, ts, mask, it, reserved, q_ok or urgent, keep=urgent)
                if a is not None:
                    return a
                if short is not None and it != items[-1] and not self._minable(v, short):
                    continue  # this type is out of reach (no wood left): try the next one
                if mine and short is not None:
                    m = mine_now(short)
                    if m is not None:
                        return m
                blocked(short)
                return None
            return None

        def claim_bill(kind: int, bill: list[tuple[int, float]]):
            """Take the bill of the cell from what is in stock, hand-craft what is missing.  -> (state, action): ``"ready"`` (all of it claimed),
            ``"wait"`` (a craft is on its way, or the action is one), ``"flat"`` (real game: something cannot be hand-made yet, or the patience is
            used up: the backend then builds the machine flat, as it does without a bill)."""
            if s.bill:  # bill v2 (MacroCodec.bill_need): a part that nothing can make yet is claimed only as far as the stock holds it.  ``avail`` is the stock less what
                # earlier candidates of this decision claimed, the codec clips by the whole stock: the strategist is the stricter of the two on purpose (it reserves per
                # candidate) and it cannot matter for validity, since the BUILD it issues is still checked by the mask
                bill = [(it, min(n, math.floor(float(avail[it]) + 1e-9)) if s.bill_waivable[it] and not ts.obtain[it] else n) for it, n in bill]
                bill = [(it, n) for it, n in bill if n > 0]
            waiting = False
            claimed: list[tuple[int, float]] = []
            if any(self._bill_held(avail, it) < n - 1e-9 for it, n in bill):
                t0 = mem.bill_t0.setdefault(kind, float(v.t))
                if cfg.bill_idle_patience and not s.bill:  # docs/SCRIPTED_EXECUTOR.md section 8: the patience runs while the BUILD could be issued; the cap bounds it
                    spent = float(v.t) - max(t0, mem.last_busy_t) > cfg.bill_patience or float(v.t) - t0 > cfg.bill_wait_cap
                else:
                    spent = float(v.t) - t0 > cfg.bill_patience
                if spent:
                    if not s.bill:  # the real backend never refuses a BUILD for a bill: it waits a while, then builds flat
                        return "flat", None
                    # under bill the mask would refuse the BUILD for ever (an item that hand crafting cannot make): leave the candidate, other work goes on
                    mem.bill_t0.pop(kind, None)
                    mem.bill_skip[kind] = float(v.t) + cfg.bill_skip
                    return "skip", None
            else:
                mem.bill_t0.pop(kind, None)
            for it, n in bill:
                if it in chest_roles and containers:  # the chest role: the containers in stock first (cheapest first), the rest from the crafts in flight, then craft
                    left = n
                    for c in containers:
                        take = min(left, float(math.floor(avail[c] + 1e-9)))
                        avail[c] -= take
                        left -= take
                    for c in containers:
                        take = min(left, pend.get(c, 0.0))
                        pend[c] = pend.get(c, 0.0) - take
                        left -= take
                        waiting = waiting or take > 0
                    if left > 1e-9 and not s.bill and not any(int(s.item_hand[c]) >= 0 and ts.hand_ok[int(s.item_hand[c])] for c in containers):
                        return "flat", None  # real game: what hand crafting cannot make yet is not waited for
                    if left > 1e-9:  # craft the cheapest container the mask allows now.  A dearer one only when what the cheaper one lacks cannot be mined
                        # (no wood left: the stall of the first v3, where nothing mined the wood); while it can, block on that shortfall so that it is mined
                        first = None
                        for c in containers:
                            h = int(s.item_hand[c])
                            if h < 0 or not ts.hand_ok[h]:
                                continue
                            a, short = self._craft(v, ts, mask, c, reserved, queue_ok, keep=False)
                            if a is not None:
                                return "wait", a
                            if short is not None and self._minable(v, short):
                                # the cheaper container will do once its raw material is mined: mine it now (blocking on the shortfall alone leaves
                                # it to the first blocked candidate of the decision, which may lack something else: the stall of seed 1 env 7)
                                m = mine_now(short)
                                if m is not None:
                                    return "wait", m
                                first = short
                                break
                            if first is None:
                                first = short
                        blocked(first)
                        waiting = True
                    else:
                        claimed.append((it, n))
                    continue
                have = float(avail[it])
                if have >= n - 1e-9:
                    avail[it] -= n
                    claimed.append((it, n))
                    continue
                if not s.bill:  # the real backend never refuses a BUILD for a bill: only what hand crafting can deliver is waited for
                    h = int(s.item_hand[it])
                    if h < 0 or not ts.hand_ok[h]:
                        return "flat", None
                deficit = n - have
                if pend.get(it, 0.0) >= deficit - 1e-9:
                    pend[it] -= deficit
                    avail[it] = 0.0
                    waiting = True
                    continue
                a = obtain([it], n, queue_ok)
                if a is not None:
                    return "wait", a
                waiting = True
            return ("wait", None) if waiting else ("ready", None)

        def place(kind: int):
            """-> (action | None, is it the BUILD itself?) for one machine of ``kind``."""
            nonlocal poles_claimed, fill_claimed
            item = int(s.kind_item[kind])
            if avail[item] < 1:
                if pend.get(item, 0.0) >= 1:
                    pend[item] -= 1  # the one in the crafting queue is for this candidate
                    return None, False
                return obtain([item], 1.0, queue_ok), False
            avail[item] -= 1
            if s.kind_needs_chest[kind] and not s.bill:  # (under the bill the chest is one of its items)
                chest = next((c for c in chest_items if avail[c] >= 1), None)
                if chest is None:
                    waiting = next((c for c in chest_items if pend.get(c, 0.0) >= 1), None)
                    if waiting is not None:
                        pend[waiting] -= 1
                        return None, False
                    return obtain(chest_items, 1.0, pole_queue_ok), False
                avail[chest] -= 1
            need = float(v.pole_need[kind])
            if need > 0:
                total = poles_claimed + need
                poles_claimed = total
                if not any(avail[p] >= total for p in pole_items):
                    # job play: the wood of a pole is mined at once, like the chests' wood (fix (b)).  Left to ``_hand_mine`` it was never mined while an
                    # earlier candidate was short of something else: in PR #70's checks a pumpjack short of steel held the steel furnace short of a pole
                    # short of wood for 13 h (inserters, job materials, real builder, seeds 700 and 800)
                    return obtain(pole_items, total, pole_queue_ok, mine=self.real_jobs), False
            fill = float(v.landfill_need[kind]) if fill_item >= 0 and len(v.landfill_need) else 0.0  # (size 0: a backend that does not report it)
            if fill > 0:  # the line crosses water: the landfill is made by hand like the poles (its technology first: nothing to craft until then)
                fill_claimed += fill
                if avail[fill_item] < fill_claimed:
                    return obtain([fill_item], fill_claimed, pole_queue_ok), False
            # every BUILD is a job of the builder (simulator); in the real game a furnace BUILD may be one whenever its backend finds the bill in stock,
            # which this strategist cannot see exactly (its bill is the spec's superset), so a job kind never starts while the builder is busy
            as_job = self.jobs or bool(self.real_jobs and tb.job_kind[kind])
            bill = self._bill_list(kind)
            if bill:
                state, a = claim_bill(kind, bill)
                if a is not None:
                    return a, False
                if state == "skip":
                    avail[item] += 1  # the machine item goes back to the later candidates
                    return None, False
                if state == "wait":
                    return None, False
            if as_job:
                if busy > 0 or self._failing(v, mem, kind):  # one builder: not while it works; and not a kind that keeps failing
                    return None, False
            a = s.build_slice.start + kind
            if mask[a]:
                mem.bill_t0.pop(kind, None)
                return a, True
            return None, False

        urgent = False
        for c in cands:
            k = c.kind
            if not v.site_ok[k] or not ts.kind_ok[k]:
                continue
            if s.bill and mem.bill_skip.get(k, -math.inf) > float(v.t):  # its bill has been out of reach for a while: other work first
                continue
            urgent = c.fulfil < 0  # a drill for a patch whose standing drills are about to run dry
            if tb.draw_w[k] > 0 and avail[s.kind_item[k]] >= 1:  # electricity first
                unit = self._power_unit(v, ts, tb.draw_w[k])
                if unit >= 0:
                    if not ts.kind_ok[unit] or not ts.obtain[s.kind_item[unit]]:
                        continue  # no steam power yet
                    a, _ = place(unit)
                    if a is not None:
                        return a, f"power for {s.kinds[k].name}", first_short
                    avail[s.kind_item[k]] -= 1
                    continue
            a, done = place(k)
            if a is not None:
                return a, (f"build {s.kinds[k].name}" if done else f"for {s.kinds[k].name}"), first_short
        return None, "", first_short

    def _minable(self, v: _View, short: np.ndarray) -> bool:
        """Can everything in ``short`` that is a raw material still be mined by hand?  It is True vacuously for a shortfall item with no mine action at all,
        and ``obtain`` relies on that today: making it False changed every one of 16 scripted games checked (seeds 1 and 2, 8 envs each), so such a change needs its own measurement."""
        tb = self.tb
        for i in np.nonzero(short > 0)[0]:
            a = tb.mine_action.get(int(i))
            if a is not None and tb.mine_res[int(i)] < 0 and not v.mine_ok[a - self.spec.mine_slice.start]:
                return False
        return True

    # ---- hand mining
    def _hand_mine(self, v: _View, ts: _TechState, mask: np.ndarray, shortage, mem: _Memory):
        """Instead of waiting: mine the raw material the next step is waiting for, while its drills are weak."""
        s, tb, cfg = self.spec, self.tb, self.cfg
        if shortage is None:
            return None
        _, raw_need = self._expand(ts, shortage)  # raw materials behind the shortage
        best, best_score = None, 0.0
        for item, a in tb.mine_action.items():
            # (a raw material that the craft itself lacks is short by that much; one that is only needed
            #  to make something else is short by what the stock does not cover)
            lack = float(raw_need[item] - (0.0 if shortage[item] > 0 else v.stock[item]))
            if lack <= 0 or not mask[a]:
                continue
            r = tb.mine_res[item]
            supply = self._sustained(v, mem, r) if r >= 0 else 0.0  # (what the drills deliver, not how many there are)
            if supply >= cfg.hand_mine_below:
                continue
            score = lack / (supply + 0.05)
            if score > best_score:
                best, best_score = a, score
        return best
