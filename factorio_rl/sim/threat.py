"""Enemies for :class:`~factorio_rl.sim.factory_sim.FactorySim`: pollution, evolution, attacks, turrets, losses.

Active for ``MacroSpec(defence=True)`` with ``SimConfig.enemies``.  Batched like the rest of the
simulator; it runs once per macro step, after the factory has advanced (docs/SIM.md, section 12):

1. **Pollution** emitted = machine-seconds really worked x ``spec.kind_pollution`` (boilers: the
   fuel burnt for electricity).
2. **Evolution** = 1 - 1 / (1 + time_factor t + pollution_factor emitted): the game's rule
   ``d evo = (time_factor dt + pollution_factor d emitted) (1 - evo)^2`` in closed form.
3. **Cloud**: ``d cloud / dt = emission - cloud / cloud_seconds``.  What leaves the cloud is absorbed
   by the map up to ``map_absorb`` per minute (ground and trees between the factory and the
   nests; from the first enemy expansion on the nests come closer with ``nest_approach``);
   ``nest_share`` of the rest feeds the nests.
4. **Waves**: every ``wave_seconds`` the pollution the nests have absorbed sets off as an attack
   group; units cost their ``pollution_cost`` and come in the spawners' mix at the current evolution.
5. **Fight**: armed turrets put a share of the attackers under fire (at once on arrival, the
   others while they roam) and kill them at their rate of fire; bullets per kill follow from the
   magazine's damage, the technologies' bonuses and the units' resistances; magazines come out of
   the turrets, which are topped up from the stockpile.  Attackers under fire damage turrets and
   machines; the loose ones destroy machines at a rate that saturates with their number (a handful
   wrecks a district as fast as a whole attack group) until they leave; repair packs undo a share of it.
6. **Losses**: destroyed machines leave ``machines`` (their slots are free again) and count in
   ``losses``; a drill takes the ore under it out of its kind's reach, the silo its rocket.

Attack strength is measured in *pollution worth*: the pollution the nests spent on the units
(``pollution_cost``, 4 for a small biter).  Every constant is read from ``spec`` /
``spec.gd.threat`` or is a calibration parameter of :class:`SimConfig` (``THREAT_PARAMS``).
"""
from __future__ import annotations

import numpy as np
import torch

from ..spec import TICKS_PER_SECOND, TURRET_FLUID_PRIORITY

_F32 = torch.float32
_TINY = 1e-9
_MW = 1e-6
_WHOLE = 1e-4
_GONE = 0.25  # when less than this share of one attacker is left at the factory, it leaves

# Calibration parameters: SimConfig fields of the same name (a number, or a (lo, hi) range that is
# sampled per episode); per-env values in ThreatModel.P, settable with FactorySim.set_state(threat={...}).
THREAT_PARAMS = (
    # pollution -> nests
    "pollution_scale",  # multiplier on the pollution the machines emit
    "cloud_seconds",  # mean time pollution stays in the air (pollution on the map / absorption per second)
    "map_absorb",  # pollution per minute the map absorbs before any of it reaches a nest
    "nest_approach",  # per hour, from the first enemy expansion on: relative decrease of map_absorb (nests come closer)
    "nest_share",  # share of the pollution beyond map_absorb that nests absorb
    # attack groups
    "wave_seconds",  # time between attack groups
    "wave_min",  # absorbed pollution a group needs before it sets off
    "spitter_share",  # share of the nests that are spitter spawners (unit mix)
    # turrets
    "turret_cover",  # armed turrets that put half of an attack under fire, for a factory of 100 machines
    "cover_exponent",  # turret_cover grows with (machines / 100) ** cover_exponent
    "engage_seconds",  # time constant with which loose attackers come under fire where turrets cover
    "turret_duty",  # share of the armed turrets that fire at the attackers under fire at any moment
    "ammo_overkill",  # bullets fired per bullet needed
    "turret_magazines",  # magazines the executor keeps in every gun turret
    "flame_dps",  # damage per second of one firing flamethrower turret (all units it burns together)
    # damage
    "raid_dps",  # structural damage per second and pollution worth of loose attackers ...
    "raid_cap",  # ... up to this much per second and attack group, however many they are
    "raid_group",  # pollution worth of one attack group (more attackers than that: several groups at work)
    "raid_seconds",  # mean time a loose attacker keeps destroying before it leaves
    "fight_dps",  # structural damage per second and pollution worth of attackers under fire
    "turret_target",  # share of that damage that hits the turrets (the rest: machines)
    "machine_hp",  # health of a machine (turrets: game data)
    "repair_hp",  # health one repair pack restores
    "repair_share",  # share of the damage that repairs undo while packs are in stock, at most (see repair_rate)
    "repair_rate",  # health per second the executor restores to one damaged building
    "chew_dps",  # damage per second and pollution worth that a group deals to the building it is at
    "victim_outpost",  # weight of a drill / pumpjack as a victim relative to a machine of the district
    "victim_idle",  # weight of a machine that stands idle relative to one at work (attackers follow the pollution)
)
_POSITIVE = ("cloud_seconds", "wave_seconds", "turret_cover", "engage_seconds", "turret_duty", "ammo_overkill",
             "turret_magazines", "flame_dps", "raid_seconds", "raid_group", "machine_hp", "repair_hp", "repair_rate", "chew_dps")


def _span(value, name: str) -> tuple[float, float]:
    """A threat parameter of SimConfig: a number (fixed) or a (lo, hi) range."""
    if isinstance(value, (int, float)):
        lo = hi = float(value)
    else:
        lo, hi = (float(v) for v in value)
    if hi < lo:
        raise ValueError(f"SimConfig.{name}: empty range {(lo, hi)}")
    if lo < 0 or (name in _POSITIVE and lo <= 0):
        raise ValueError(f"SimConfig.{name} must be {'positive' if name in _POSITIVE else 'non-negative'}: {(lo, hi)}")
    return lo, hi


class ThreatModel:
    """State and dynamics of the enemy side of ``sim`` (a :class:`FactorySim` on a defence spec)."""

    def __init__(self, sim):
        self.sim = sim
        s, cfg, dev = sim.spec, sim.cfg, sim.device
        th = s.gd.threat
        t = lambda a, dtype=_F32: torch.as_tensor(np.asarray(a), device=dev, dtype=dtype)
        K, B = s.n_kinds, sim.num_envs

        # ---- calibration parameters (their own random stream: the maps do not depend on `enemies`)
        spans = [_span(getattr(cfg, n), n) for n in THREAT_PARAMS]
        self.p_lo, self.p_hi = t([a for a, _ in spans]), t([b for _, b in spans])
        self.ix = {n: i for i, n in enumerate(THREAT_PARAMS)}
        self.P = torch.zeros(B, len(THREAT_PARAMS), device=dev)
        self.cover_hill = float(cfg.cover_hill)
        if not self.cover_hill > 0:
            raise ValueError(f"SimConfig.cover_hill must be positive (1 = the share law): {cfg.cover_hill!r}")
        self._gen = torch.Generator(device="cpu")
        self._gen.manual_seed(sim.seed * 1_000_003 + 0x7EA7)
        # opt-in factor on nest_share per episode (SimConfig.intake_scale), from a stream of its own so the draws above keep their layout
        self.intake_scale = None
        self.intake = torch.ones(B, device=dev)  # the factor each env drew (1 without intake_scale)
        if cfg.intake_scale is not None:
            v = cfg.intake_scale
            lo, hi = (float(v), float(v)) if not isinstance(v, (tuple, list)) else (float(v[0]), float(v[1]))
            if not 0.0 < lo <= hi:
                raise ValueError(f"SimConfig.intake_scale must be None, a positive number or a (lo, hi) range with 0 < lo <= hi: {v!r}")
            if getattr(cfg, "nests", False):
                raise ValueError("SimConfig.intake_scale is refused with SimConfig.nests on: the nest model owns the intake "
                                 "(docs/SIM.md 12.5)")
            self.intake_scale = (lo, hi)
            self._intake_gen = torch.Generator(device="cpu")
            self._intake_gen.manual_seed(sim.seed * 1_000_003 + 0x1A7E)

        # ---- pollution: per machine-second of every kind; boilers through the heat they deliver
        boiler = np.isin(np.arange(K), s.boiler_kinds)
        self.poll_ms = t(np.where(boiler, 0.0, s.kind_pollution) / 60.0)
        role = np.array(s.kind_role)
        turret = role == "turret"
        outpost = (role == "miner") | (role == "pumpjack")
        gun, flame, rate, thp = np.zeros(K), np.zeros(K), np.zeros(K), np.ones(K)
        flame_data = None
        for k in s.turret_kinds:
            tt = th["turrets"][s.kinds[k].machine]
            thp[k] = tt["hp"]
            if tt["type"] == "ammo-turret":
                gun[k], rate[k] = 1.0, TICKS_PER_SECOND / tt["cooldown_ticks"]
            else:
                flame[k] = 1.0
                flame_data = flame_data or tt
        boil_poll, boil_mw = np.zeros(K), np.zeros(K)
        boil_poll[s.boiler_kinds] = s.kind_pollution[s.boiler_kinds] / 60.0
        boil_mw[s.boiler_kinds] = s.boiler_w * _MW
        # one matmul per step: boiler pollution per second at full load | boiler capacity (MW) | gun turrets |
        # their shots per second | flamethrower turrets | machines that are not turrets
        self.kind_mat = t(np.stack([boil_poll, boil_mw, gun, rate, flame, (~turret).astype(np.float64)], 1))
        self.is_turret = t(turret, torch.bool)
        self.turret_w = t(turret.astype(np.float64))
        self.outpost_w, self.district_w = t(outpost.astype(np.float64)), t((~turret & ~outpost).astype(np.float64))
        # attack groups head for what pollutes: a machine at work weighs 1 + its pollution per minute / 6
        # as a victim (the executor's turrets use the same weights), an idle one `victim_idle` of that
        self.attract_w = t(1.0 + np.asarray(s.kind_pollution, np.float64) / 6.0)
        self.turret_hp = t(thp)
        self.gun_w = t(gun)
        self.silo_kinds = t(s.silo_kinds, torch.long)
        self.reach_kinds = t(np.asarray(sim.miner_kinds, np.int64), torch.long)
        self.reach_cols = t([sim.kind_pool_col[s.kinds[k].name] for k in sim.miner_kinds], torch.long)

        # ---- evolution (the game's map settings)
        ev = th["evolution"]
        on = bool(ev.get("enabled", True))
        self.time_factor = float(ev.get("time_factor", 0.0)) if on else 0.0
        self.pollution_factor = float(ev.get("pollution_factor", 0.0)) if on else 0.0
        # enemy expansion: the first settler party sets off after the longest cooldown of the map settings
        ex = th.get("expansion") or {}
        self.expansion = bool(ex.get("enabled")) and ex.get("max_expansion_cooldown") is not None
        self.expansion_hours = float(ex.get("max_expansion_cooldown") or 0.0) / TICKS_PER_SECOND / 3600.0

        # ---- enemy units and the spawners' unit mix as a function of evolution (piecewise linear)
        spawners = th["spawners"]
        sp_names = list(spawners)
        units: list[str] = []
        for sp in sp_names:
            for e in spawners[sp]["mix"]:
                if e["unit"] not in units:
                    units.append(e["unit"])
        self.unit_names, self.spawner_names = units, sp_names
        U, NSP = len(units), len(sp_names)
        self.U, self.NSP = U, NSP
        udata = [th["units"][u] for u in units]
        modifier = float((th.get("pollution") or {}).get("enemy_attack_pollution_consumption_modifier") or 1.0)
        self.unit_hp = t([u["hp"] for u in udata])
        self.unit_cost = t([max(u["pollution_cost"] * modifier, _TINY) for u in udata])
        resist = lambda typ: (np.array([u["resist"].get(typ, (0.0, 0.0))[0] for u in udata]),
                              np.array([u["resist"].get(typ, (0.0, 0.0))[1] / 100.0 for u in udata]))
        base, segs = np.zeros(NSP * U), []
        for si, sp in enumerate(sp_names):
            for e in spawners[sp]["mix"]:
                col = si * U + units.index(e["unit"])
                pts = sorted((float(a), float(b)) for a, b in e["points"])
                base[col] += pts[0][1]  # the weight is constant outside the points
                for (e0, w0), (e1, w1) in zip(pts, pts[1:]):
                    if e1 > e0:
                        segs.append((e0, e1 - e0, (w1 - w0) / (e1 - e0), col))
        to = np.zeros((max(1, len(segs)), NSP * U))
        for i, sg in enumerate(segs):
            to[i, sg[3]] = 1.0
        self.mix_base = t(base)
        self.seg_start = t([sg[0] for sg in segs] or [0.0])
        self.seg_len = t([sg[1] for sg in segs] or [0.0])
        self.seg_slope = t([sg[2] for sg in segs] or [0.0])
        self.seg_to = t(to)
        sb, ss = np.full(NSP, 1.0 / NSP), np.zeros(NSP)  # share of every spawner type = sb + spitter_share * ss
        if "spitter-spawner" in sp_names and NSP > 1:
            j = sp_names.index("spitter-spawner")
            sb[:], ss[:] = 1.0 / (NSP - 1), -1.0 / (NSP - 1)
            sb[j], ss[j] = 0.0, 1.0
        self.sp_base, self.sp_slope = t(sb), t(ss)

        # ---- weapons
        self.tech_mat = t(np.stack([s.tech_bullet_damage, s.tech_gun_turret_damage, s.tech_bullet_speed,
                                    s.tech_flame_turret_damage], 1))
        self.ammo_names = [s.items[i] for i in s.ammo_idx]
        self.NA = NA = len(self.ammo_names)
        self.mag_size = [float(th["ammo"][a]["magazine_size"]) for a in self.ammo_names]
        self.ammo_parts = []  # per magazine type: [(damage, flat resistance [U], percentage resistance [U]), ...]
        for a in self.ammo_names:
            self.ammo_parts.append([(float(amount), t(resist(typ)[0]), t(resist(typ)[1])) for amount, typ in th["ammo"][a]["damage"]])
        fluids, mods = [], []
        if flame_data is not None:
            known = {f["type"]: float(f.get("damage_modifier", 1.0)) for f in flame_data.get("fluids") or []}
            for f in TURRET_FLUID_PRIORITY:
                if f in s.item_index and f in known:
                    fluids.append(f)
                    mods.append(known[f])
            # fluid per second of fire: the prototype's consumption is per shot (cooldown ticks)
            self.fluid_rate = float(flame_data["fluid_consumption"]) * TICKS_PER_SECOND / max(1.0, float(flame_data["cooldown_ticks"]))
            fire = (flame_data.get("stream_damage") or [[0.0, "fire"]])[0][1]
            self.unit_hp_fire = t(np.array([u["hp"] for u in udata]) / np.maximum(1.0 - resist(fire)[1], 1e-3))
        self.fluid_names = fluids
        self.NFL = NFL = len(fluids)
        self.fluid_mod = t(mods or [1.0])
        self.has_repair = s.repair_idx >= 0
        # stock columns the fight draws on: magazines | turret fluids | repair packs
        cols = list(s.ammo_idx) + [s.item_index[f] for f in fluids] + ([s.repair_idx] if self.has_repair else [])
        self.cols = t(cols or [0], torch.long)
        self.ammo_cols = t(list(s.ammo_idx), torch.long)

        # ---- state
        z = lambda *shape, dtype=_F32: torch.zeros(B, *shape, device=dev, dtype=dtype)
        self.emitted, self.cloud, self.bank = z(), z(), z()  # pollution: emitted so far | in the air | absorbed by nests, unspent
        self.evo_extra = z()  # evolution from other sources than time and pollution, in 1 / (1 - evo) units
        self.kills, self.losses = z(), z()
        self.engaged, self.loose = z(), z()  # attackers at the factory (pollution worth): under fire | destroying machines
        self.pending = z()  # an attack that arrives with the next step (set_state)
        self.held = z(max(1, NA))  # magazines inside the gun turrets, per magazine type
        self.wound = z(K)  # damage carried by the machines of every kind, in machines
        self.period = torch.ones(B, device=dev, dtype=torch.long)  # ticks between attack groups
        self.wave_tick = torch.zeros(B, device=dev, dtype=torch.long)  # when the next group sets off
        # statistics (cumulative; pollution worth unless noted)
        self.absorbed, self.sent, self.waves, self.last_wave = z(), z(), z(), z()
        self.damage, self.repaired = z(), z()  # health destroyed by attackers | restored by repair packs
        self.emit_rate = z()  # pollution per minute during the last step

    # ================================================================== parameters and state
    def reset(self, ids, n: int) -> None:
        dev = self.sim.device
        if self.sim.cfg.randomize:
            u = torch.rand(n, self.p_lo.numel(), generator=self._gen).to(dev)
        else:
            u = torch.full((n, self.p_lo.numel()), 0.5, device=dev)
        self.P[ids] = self.p_lo + u * (self.p_hi - self.p_lo)
        if self.intake_scale is not None:  # log-uniform in [lo, hi]; the geometric midpoint without randomisation
            lo, hi = self.intake_scale
            v = torch.rand(n, generator=self._intake_gen).to(dev) if self.sim.cfg.randomize else torch.full((n,), 0.5, device=dev)
            f = torch.exp(np.log(lo) + v * (np.log(hi) - np.log(lo)))
            self.intake[ids] = f
            self.P[ids, self.ix["nest_share"]] *= f
        for x in (self.emitted, self.cloud, self.bank, self.evo_extra, self.kills, self.losses, self.engaged, self.loose,
                  self.pending, self.held, self.wound, self.absorbed, self.sent, self.waves, self.last_wave, self.damage,
                  self.repaired, self.emit_rate):
            x[ids] = 0.0
        self._set_period(ids)
        self.wave_tick[ids] = self.period[ids]

    def _set_period(self, ids) -> None:
        self.period[ids] = torch.round(self.P[ids, self.ix["wave_seconds"]] * TICKS_PER_SECOND).long().clamp_(min=1)

    def params(self, env=slice(None)) -> dict:
        """The calibration parameters of the envs ``env`` by name."""
        return {n: self.P[env, i].clone() for n, i in self.ix.items()}

    def set_params(self, env=slice(None), **values) -> None:
        """Overwrite calibration parameters by name (see ``THREAT_PARAMS``)."""
        for name, v in values.items():
            if name not in self.ix:
                raise KeyError(f"unknown threat parameter {name!r}; available: {list(self.ix)}")
            _span(v, name)
            self.P[env, self.ix[name]] = float(v)
        if "wave_seconds" in values:
            self._set_period(env)

    def evolution(self) -> torch.Tensor:
        """[B] the enemy evolution factor."""
        sim = self.sim
        u = 1.0 + self.evo_extra + self.time_factor * sim._seconds(sim.tick) + self.pollution_factor * self.emitted
        return 1.0 - 1.0 / u

    def set_evolution(self, env, value: float) -> None:
        sim = self.sim
        rest = self.time_factor * sim._seconds(sim.tick) + self.pollution_factor * self.emitted
        self.evo_extra[env] = 1.0 / (1.0 - min(float(value), 1.0 - 1e-6)) - 1.0 - rest[env]

    def attackers(self) -> torch.Tensor:
        """[B] attackers at the factory right now, in pollution worth."""
        return self.engaged + self.loose

    def stats(self) -> dict:
        """Snapshot of the threat side (fresh tensors, [B] unless noted)."""
        return {
            "evolution": self.evolution(), "emitted": self.emitted.clone(), "pollution_per_min": self.emit_rate.clone(),
            "cloud": self.cloud.clone(), "nest_bank": self.bank.clone(), "nest_absorbed": self.absorbed.clone(),
            "sent": self.sent.clone(), "waves": self.waves.clone(), "last_wave": self.last_wave.clone(),
            "attackers": self.attackers(), "kills": self.kills.clone(), "losses": self.losses.clone(),
            "damage": self.damage.clone(), "repaired": self.repaired.clone(),
            "held": self.held[:, :self.NA].clone(),  # [B, magazine types] magazines inside the turrets
            "next_wave": self.sim._seconds(self.wave_tick),
        }

    # ================================================================== tables as functions of the state
    def unit_mix(self, evolution: torch.Tensor, spitter_share: torch.Tensor) -> torch.Tensor:
        """[n, U] share of every unit type (``unit_names``) among the attackers the nests send."""
        x = torch.minimum((evolution.unsqueeze(1) - self.seg_start).clamp(min=0.0), self.seg_len)
        w = (self.mix_base + (x * self.seg_slope) @ self.seg_to).clamp_(min=0.0).view(-1, self.NSP, self.U)
        w = w / w.sum(2, keepdim=True).clamp(min=_TINY)
        share = self.sp_base + spitter_share.unsqueeze(1) * self.sp_slope
        return (w * share.unsqueeze(2)).sum(1)

    def bullet_damage(self, j: int, mult: torch.Tensor) -> torch.Tensor:
        """[n, U] health one bullet of magazine type ``j`` takes off every unit type; ``mult`` [n] is the
        damage multiplier of the technologies.  Resistances as in the game: the flat part is subtracted
        (a hit that would fall below 1 does 1 / (flat - damage + 2) instead), then the percentage."""
        out = 0.0
        for amount, flat, pct in self.ammo_parts[j]:
            d = (amount * mult).unsqueeze(1)
            x = d - flat
            out = out + torch.where((flat > 0) & (x < 1.0), 1.0 / (flat - d + 2.0).clamp(min=1.0), x) * (1.0 - pct)
        return out

    def bullets_per_kill(self, j: int, mult: torch.Tensor) -> torch.Tensor:
        """[n, U] bullets of magazine type ``j`` that kill one unit of every type."""
        return torch.ceil(self.unit_hp / self.bullet_damage(j, mult).clamp(min=_TINY) - _WHOLE)

    def gun_multiplier(self, tech_done: torch.Tensor) -> torch.Tensor:
        """[n] damage multiplier of a gun turret's bullets: (1 + bullet damage) x (1 + gun-turret damage)."""
        tm = tech_done.to(_F32) @ self.tech_mat[:, :2]
        return (1.0 + tm[:, 0]) * (1.0 + tm[:, 1])

    # ================================================================== one macro step
    def step(self, ticks: torch.Tensor) -> None:
        """After the factory has advanced by ``ticks`` [B]: emit, absorb, attack, defend, destroy."""
        sim = self.sim
        K = sim.K
        ms = sim.S[:, sim.sCYC.start:sim.sCYC.start + K]  # machine-seconds worked by every real kind
        ks = sim.machines @ self.kind_mat
        heat = (sim.S[:, sim.sFB] @ sim.fuel_mj - ms @ sim.fuel_mw).clamp_(min=0.0)  # MJ burnt in the boilers
        emit = (ms / sim.ratemod) @ self.poll_ms + heat * ks[:, 0] / ks[:, 1].clamp(min=_TINY)
        self.advance(emit * self.P[:, self.ix["pollution_scale"]], ticks, ks)

    def advance(self, emit: torch.Tensor, ticks: torch.Tensor, ks: torch.Tensor | None = None) -> None:
        """The enemy side of a step of ``ticks`` [B] in which the factory emitted ``emit`` [B] pollution.
        (Also the hook for replaying a real pollution trace: the simulator's clock must already be advanced.)"""
        sim, P, ix = self.sim, self.P, self.ix
        if ks is None:
            ks = sim.machines @ self.kind_mat
        dt = ticks.to(_F32) / TICKS_PER_SECOND
        self.emitted += emit
        self.emit_rate = emit * (60.0 / dt)
        # the cloud: a linear reservoir, integrated exactly for a constant emission during the step
        x = dt / P[:, ix["cloud_seconds"]]
        gone = -torch.expm1(-x)
        cloud = self.cloud * (1.0 - gone) + emit * (gone / x)
        out = (self.cloud + emit - cloud).clamp_(min=0.0)  # what left the air in this step
        self.cloud = cloud
        absorb = P[:, ix["map_absorb"]] * (dt / 60.0)
        if self.expansion:  # nests founded by settler parties are nearer: less ground and fewer trees in between
            hours = (sim._seconds(sim.tick) / 3600.0 - self.expansion_hours).clamp_(min=0.0)
            absorb = absorb * torch.exp(-P[:, ix["nest_approach"]] * hours)
        inflow = P[:, ix["nest_share"]] * (out - absorb).clamp_(min=0.0)
        self.bank += inflow
        self.absorbed += inflow
        # attack groups
        late = sim.tick - self.wave_tick
        due = late >= 0
        go = due & (self.bank >= P[:, ix["wave_min"]])
        W = torch.where(go, self.bank, torch.zeros_like(self.bank))
        self.bank -= W
        self.wave_tick = torch.where(due, self.wave_tick + self.period * (torch.div(late, self.period, rounding_mode="floor") + 1),
                                     self.wave_tick)
        self.sent += W
        self.waves += go.to(_F32)
        self.last_wave = torch.where(go, W, self.last_wave)
        W = W + self.pending
        self.pending = torch.zeros_like(W)
        if self.NA:
            self._supply(ks)
        busy = (W + self.engaged + self.loose) > 0
        if bool(busy.any()):
            self._fight(torch.nonzero(busy).flatten(), dt, W, ks)

    def _supply(self, ks: torch.Tensor) -> None:
        """Magazines move from the stockpile into the gun turrets (``turret_magazines`` each, the best
        type first); when a better type is in stock, the worse magazines in the turrets go back."""
        sim, NA = self.sim, self.NA
        S = sim.S
        stock = S[:, self.ammo_cols]
        held = self.held
        if NA > 1:
            have = (stock >= 1.0 - _WHOLE).to(_F32)
            back = held * ((have.cumsum(1) - have) > 0)
            held = held - back
            stock = stock + back
        room = (ks[:, 2] * self.P[:, self.ix["turret_magazines"]] - held.sum(1)).clamp_(min=0.0)
        move = torch.zeros_like(held)
        for j in range(NA):
            mv = torch.minimum(room, torch.floor(stock[:, j] + _WHOLE))
            move[:, j] = mv
            room = room - mv
        self.held = held + move
        S[:, self.ammo_cols] = stock - move

    def cover(self, armed: torch.Tensor, machines: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """The share of an attack that ``armed`` turrets put under fire at once, in a factory of ``machines``
        (not turrets), for the parameter rows ``p``: ``a^n / (a^n + h^n)`` with ``h = turret_cover x (machines / 100) ^
        cover_exponent`` and ``n = SimConfig.cover_hill`` (1: ``a / (a + h)``)."""
        ix = self.ix
        half = p[:, ix["turret_cover"]] * (machines.clamp(min=1.0) / 100.0).pow(p[:, ix["cover_exponent"]])
        if self.cover_hill == 1.0:
            return armed / (armed + half)
        # in log space, so that neither power overflows; no armed turret: log 0 = -inf, cover 0
        return torch.sigmoid(self.cover_hill * (torch.log(armed) - torch.log(half)))

    def _fight(self, ids: torch.Tensor, dt: torch.Tensor, W: torch.Tensor, ks: torch.Tensor) -> None:
        """Attackers present or arriving in the envs ``ids``: turret fire, damage, repairs, losses."""
        sim, ix, NA, NFL = self.sim, self.ix, self.NA, self.NFL
        col = ids.unsqueeze(1)
        p, dt, W, ks = self.P[ids], dt[ids], W[ids], ks[ids]
        mach = sim.machines[ids]
        tm = sim.tech_done[ids].to(_F32) @ self.tech_mat  # bullet damage | gun-turret damage | shooting speed | flame damage
        mix = self.unit_mix(self.evolution()[ids], p[:, ix["spitter_share"]])
        cost = (mix @ self.unit_cost).clamp(min=_TINY)  # pollution per attacker
        stock = sim.S[col, self.cols]  # [n, NC] magazines | turret fluids | repair packs
        spent = torch.zeros_like(stock)  # what leaves the game (statistics)
        held = self.held[ids]
        duty = p[:, ix["turret_duty"]]
        zero = torch.zeros_like(W)

        # ---- armed turrets, and the share of an attack they put under fire
        guns = ks[:, 2]
        gun_ok = (held[:, :NA].sum(1) / (guns * p[:, ix["turret_magazines"]]).clamp(min=_TINY)).clamp(max=1.0) if NA else zero
        armed = guns * gun_ok
        if NFL:
            fl = stock[:, NA:NA + NFL]
            has = fl > 0
            first = has & (has.cumsum(1) == 1)  # the best fluid in stock
            flames = ks[:, 4] * has.any(1)
            armed = armed + flames
        cover = self.cover(armed, ks[:, 5], p)

        # ---- loose attackers: they come under fire where turrets cover, or leave after a while
        F = self.engaged[ids] + cover * W
        L = self.loose[ids] + (1.0 - cover) * W
        unarmed = armed <= 0
        L = L + F * unarmed  # nobody shoots: the attackers under fire are loose again
        F = F * ~unarmed
        ke = cover / p[:, ix["engage_seconds"]]
        mu = ke + 1.0 / p[:, ix["raid_seconds"]]
        gone = -torch.expm1(-mu * dt)
        loose_s = L * gone / mu  # attacker-seconds of the loose ones in this step
        F = F + L * gone * ke / mu
        L = L * (1.0 - gone)

        # ---- turret fire on the attackers under fire
        alive = F
        fired_s = zero  # seconds of fire it took
        if NFL:
            dps = flames * duty * p[:, ix["flame_dps"]] * (first * self.fluid_mod).sum(1) * (1.0 + tm[:, 3])
            hp = (mix @ self.unit_hp_fire) / cost  # health per pollution worth
            burn = flames * duty * self.fluid_rate  # fluid per second of fire
            secs = torch.minimum(torch.minimum(dt, (first * fl).sum(1) / burn.clamp(min=_TINY)), alive * hp / dps.clamp(min=_TINY))
            # no flamethrower turret fires: no time of flame fire (until 2026-12-13 this was the whole step whenever a turret fluid
            # was in stock, since neither bound above acts without a turret, and the attackers under fire dealt damage all that time)
            secs = torch.where(flames > 0, secs, torch.zeros_like(secs))
            alive = (alive - dps * secs / hp).clamp_(min=0.0)
            spent[:, NA:NA + NFL] = first * (burn * secs).unsqueeze(1)
            stock[:, NA:NA + NFL] -= spent[:, NA:NA + NFL]
            fired_s = secs
        if NA:
            mult = (1.0 + tm[:, 0]) * (1.0 + tm[:, 1])
            shots = ks[:, 3] * gun_ok * duty * (1.0 + tm[:, 2])  # bullets per second
            left = dt
            for j in range(NA):
                per = (mix * self.bullets_per_kill(j, mult)).sum(1) / cost * p[:, ix["ammo_overkill"]]  # bullets per pollution worth
                have = (held[:, j] + stock[:, j]) * self.mag_size[j]
                fire = torch.minimum(torch.minimum(left * shots, have), alive * per)
                alive = (alive - fire / per.clamp(min=_TINY)).clamp_(min=0.0)
                left = left - fire / shots.clamp(min=_TINY)
                mags = fire / self.mag_size[j]
                own = torch.minimum(mags, held[:, j])  # from the turrets first, then straight from the stockpile
                held[:, j] -= own
                stock[:, j] -= mags - own
                spent[:, j] = mags
            fired_s = torch.maximum(fired_s, dt - left)
        fired_s = fired_s.clamp(min=0.0)
        killed = F - alive
        engaged_s = 0.5 * (F + alive) * fired_s + alive * (dt - fired_s).clamp(min=0.0)  # attacker-seconds under fire

        # ---- damage: attackers under fire hit turrets and machines, loose ones machines; repairs undo a share
        dmg_f = p[:, ix["fight_dps"]] * engaged_s
        dmg_t = p[:, ix["turret_target"]] * dmg_f
        groups = (loose_s / (dt * p[:, ix["raid_group"]])).clamp(min=1.0)  # groups at work, from the mean number of loose attackers
        dmg_m = (dmg_f - dmg_t) + torch.minimum(p[:, ix["raid_dps"]] * loose_s, p[:, ix["raid_cap"]] * groups * dt)
        self.damage[ids] += dmg_t + dmg_m
        if self.has_repair:
            rhp, share = p[:, ix["repair_hp"]], p[:, ix["repair_share"]]
            # The executor restores `repair_rate` health per second to a damaged building; the group that
            # is at it deals `chew_dps` per pollution worth.  Repairs keep up with a handful of biters
            # (the share is then `repair_share`), not with a whole group: against 30 small biters a
            # building is gone in a second whatever is in stock.  (Without this bound a policy held
            # its factory with repair packs and empty turrets - in the simulator only.)
            rate, chew, gmax = p[:, ix["repair_rate"]], p[:, ix["chew_dps"]], p[:, ix["raid_group"]]
            per_s = 1.0 / dt.clamp(min=_TINY)
            share_l = torch.minimum(share, rate / (chew * (loose_s * per_s).clamp(max=gmax)).clamp(min=_TINY))
            share_f = torch.minimum(share, rate / (chew * (engaged_s * per_s).clamp(max=gmax)).clamp(min=_TINY))
            dmg_fm = dmg_f - dmg_t  # machines hit by the attackers under fire
            budget = stock[:, -1] * rhp
            heal_t = torch.minimum(share_f * dmg_t, budget)
            heal_m = torch.minimum(share_f * dmg_fm + share_l * (dmg_m - dmg_fm), budget - heal_t)
            packs = (heal_t + heal_m) / rhp
            stock[:, -1] -= packs
            spent[:, -1] = packs
            dmg_t, dmg_m = dmg_t - heal_t, dmg_m - heal_m
            self.repaired[ids] += heal_t + heal_m
        wt = mach * self.turret_w
        # where turrets cover, the machines of the district are the last to be reached
        idle = p[:, ix["victim_idle"]].unsqueeze(1)
        busy = torch.minimum(sim.working[ids], mach)  # machines at work, per kind
        wm = (idle * mach + (1.0 - idle) * busy) * self.attract_w
        wm = wm * ((1.0 - cover).unsqueeze(1) * self.district_w + p[:, ix["victim_outpost"]].unsqueeze(1) * self.outpost_w)
        wound = self.wound[ids]
        wound = wound + (dmg_t / wt.sum(1).clamp(min=_TINY)).unsqueeze(1) * wt / self.turret_hp
        wound = wound + (dmg_m / (wm.sum(1).clamp(min=_TINY) * p[:, ix["machine_hp"]])).unsqueeze(1) * wm
        dead = torch.minimum(torch.floor(wound + _WHOLE), mach)
        after = mach - dead
        self.wound[ids] = (wound - dead).clamp_(min=0.0) * (after > 0)
        sim.machines[ids] = after
        self.losses[ids] += dead.sum(1)
        self.kills[ids] += killed / cost
        # the magazines of a destroyed turret are lost with it
        if NA:
            lost = held[:, :NA] * ((dead @ self.gun_w) / guns.clamp(min=1.0)).unsqueeze(1)
            held[:, :NA] -= lost
            spent[:, :NA] += lost
            self.held[ids] = held
        sim.S[col, self.cols] = stock.clamp_(min=0.0)
        sim.consumed[col, self.cols] += spent
        # a destroyed drill takes the ore under it out of its kind's reach; a destroyed silo its rocket
        if self.reach_cols.numel():
            keep = after[:, self.reach_kinds] / mach[:, self.reach_kinds].clamp(min=1.0)
            sim.S[col, self.reach_cols] *= keep
        if self.silo_kinds.numel():
            sim.S[ids, sim.RKT] *= (dead[:, self.silo_kinds].sum(1) <= 0)
        sim.working[ids] = torch.minimum(sim.working[ids], after)
        end = (alive + L) < _GONE * cost  # the last fraction of an attacker leaves
        self.engaged[ids] = alive * ~end
        self.loose[ids] = L * ~end
