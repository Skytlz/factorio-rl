"""Typed view of the game's prototype data (``data.raw``), extracted from the installed game.

Nothing in here is hand-written game knowledge: recipes, technologies, machine speeds,
power draws, fuel values etc. all come from ``factorio --dump-data`` of the local
install, so the agent's model of the game tracks whatever version/mod set is installed.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .. import paths

_SI = {"": 1.0, "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}

# data.raw categories that hold item prototypes.
ITEM_TYPES = (
    "item", "tool", "module", "ammo", "capsule", "armor", "gun", "repair-tool", "rail-planner",
    "item-with-entity-data", "item-with-label", "item-with-inventory", "item-with-tags",
    "selection-tool", "blueprint", "blueprint-book", "deconstruction-item", "upgrade-item",
    "copy-paste-tool", "spidertron-remote", "space-platform-starter-pack",
)


def parse_energy(s: str | float | int | None) -> float:
    """'90kW' -> 90000.0 (W), '4MJ' -> 4e6 (J). Numbers pass through."""
    if s is None:
        return 0.0
    if isinstance(s, (int, float)):
        return float(s)
    m = re.fullmatch(r"\s*([0-9.eE+-]+)\s*([kKMGT]?)([WJ])\s*", s)
    if not m:
        raise ValueError(f"cannot parse energy {s!r}")
    return float(m.group(1)) * _SI[m.group(2)]


@dataclass(frozen=True)
class Recipe:
    name: str
    categories: tuple[str, ...]
    time: float  # seconds at crafting speed 1
    ingredients: dict[str, float]  # item/fluid name -> amount per craft
    products: dict[str, float]  # item/fluid name -> expected amount per craft
    enabled: bool  # available without research
    hidden: bool
    subgroup: str | None
    allow_productivity: bool

    @property
    def main_product(self) -> str:
        return self.name if self.name in self.products else next(iter(self.products), self.name)


@dataclass(frozen=True)
class Technology:
    name: str
    prerequisites: tuple[str, ...]
    unlocks: tuple[str, ...]  # recipe names
    unit_count: int  # 0 for trigger technologies
    unit_time: float  # seconds per unit at lab speed 1
    unit_ingredients: dict[str, int]  # science pack -> amount per unit
    trigger: dict | None  # research_trigger for trigger techs (craft-item / mine-entity / ...)
    other_effects: tuple[dict, ...]


@dataclass(frozen=True)
class Machine:
    """Anything the agent can place that takes part in production."""
    name: str
    proto_type: str  # data.raw type: assembling-machine, furnace, mining-drill, lab, ...
    energy_w: float  # active power draw (W); for boilers: fuel power; generators: max output
    energy_source: str  # 'electric' | 'burner' | 'void' | 'fluid' | 'heat'
    drain_w: float  # idle electric drain
    tile_width: int
    tile_height: int
    crafting_categories: tuple[str, ...] = ()
    crafting_speed: float = 0.0
    mining_speed: float = 0.0
    resource_categories: tuple[str, ...] = ()
    module_slots: int = 0
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Resource:
    name: str
    category: str  # 'basic-solid' | 'basic-fluid'
    mining_time: float
    products: dict[str, float]
    required_fluid: str | None
    infinite: bool


@dataclass(frozen=True)
class Item:
    name: str
    is_fluid: bool
    stack_size: int
    fuel_value_j: float
    place_result: str | None


def _amount(entry: dict) -> float:
    if "amount" in entry:
        a = float(entry["amount"])
    else:
        a = 0.5 * (float(entry.get("amount_min", 0)) + float(entry.get("amount_max", 0)))
    a += float(entry.get("extra_count_fraction", 0.0))
    return a * float(entry.get("probability", 1.0))


def _tile_size(box) -> tuple[int, int]:
    (x0, y0), (x1, y1) = box
    import math
    return max(1, math.ceil(x1 - x0 - 1e-6)), max(1, math.ceil(y1 - y0 - 1e-6))


class GameData:
    """Parsed prototype data. Build with :meth:`load` (cached dump of the local install)."""

    def __init__(self, raw: dict):
        self.version: str = "unknown"
        self.recipes: dict[str, Recipe] = {}
        self.techs: dict[str, Technology] = {}
        self.machines: dict[str, Machine] = {}
        self.resources: dict[str, Resource] = {}
        self.items: dict[str, Item] = {}
        self.character: dict = {}
        self.rocket_parts_required: int = 0
        self.lab_inputs: tuple[str, ...] = ()
        self.poles: dict[str, dict] = {}
        self.containers: dict[str, int] = {}
        self.tree_mining_time: float = 0.5
        self.tree_wood: float = 4.0
        # logistics prototypes read by the router (factorio_rl/solvers); additive, nothing above reads them
        self.undergrounds: dict[str, dict] = {}   # name -> {"kind": "belt" | "pipe", "reach": int}
        self.clearables: dict[str, dict] = {}     # name -> {"kind": "tree" | "rock", "mining_time": s, "yields": {item: n}}
        self.cliff: dict | None = None            # {"explosive": item, "radius": tiles, "range": tiles, "cooldown_ticks": ticks}
        self.footprints: dict[str, tuple[int, int]] = {}  # belts, pipes, undergrounds, poles: (w, h) tiles
        self._parse(raw)

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, dump: Path | None = None, *, refresh: bool = False) -> "GameData":
        """Load from a ``data-raw-dump.json``; by default from the project cache, creating it
        (``factorio --dump-data`` with only the base mod enabled) when missing."""
        if dump is None:
            dump = paths.GAMEDATA_CACHE / "data-raw-dump.json"
            if refresh or not dump.exists():
                from ..instance import FactorioInstance

                with FactorioInstance(instance_id=99, mods=()) as inst:
                    src = inst.dump_data()
                    dump.parent.mkdir(parents=True, exist_ok=True)
                    dump.write_bytes(src.read_bytes())
                    info = json.loads((inst.home / "data" / "base" / "info.json").read_text())
                    (dump.parent / "version.txt").write_text(info["version"])
        gd = cls(json.loads(Path(dump).read_text()))
        v = Path(dump).parent / "version.txt"
        if v.exists():
            gd.version = v.read_text().strip()
        return gd

    # ------------------------------------------------------------------ parsing
    def _parse(self, raw: dict) -> None:
        # items + fluids
        for typ in ITEM_TYPES:
            for name, p in raw.get(typ, {}).items():
                if name.startswith("parameter-") or name.endswith("-unknown"):
                    continue
                self.items[name] = Item(
                    name=name, is_fluid=False, stack_size=int(p.get("stack_size", 1)),
                    fuel_value_j=parse_energy(p.get("fuel_value")) if "chemical" in (p.get("fuel_categories") or (["chemical"] if p.get("fuel_value") else [])) else 0.0,
                    place_result=p.get("place_result"),
                )
        for name, p in raw.get("fluid", {}).items():
            if name.startswith("parameter-") or name.endswith("-unknown"):
                continue
            self.items[name] = Item(name=name, is_fluid=True, stack_size=0, fuel_value_j=0.0, place_result=None)

        # recipes
        for name, r in raw["recipe"].items():
            if name.startswith("parameter-") or name.endswith("-unknown"):
                continue
            cats = tuple(r.get("categories") or [r.get("category", "crafting")])
            ing = {}
            for e in r.get("ingredients") or []:
                ing[e["name"]] = ing.get(e["name"], 0.0) + _amount(e)
            prod = {}
            for e in r.get("results") or []:
                prod[e["name"]] = prod.get(e["name"], 0.0) + _amount(e)
            self.recipes[name] = Recipe(
                name=name, categories=cats, time=float(r.get("energy_required", 0.5)),
                ingredients=ing, products=prod, enabled=bool(r.get("enabled", True)),
                hidden=bool(r.get("hidden", False)), subgroup=r.get("subgroup"),
                allow_productivity=bool(r.get("allow_productivity", False)),
            )

        # technologies
        for name, t in raw["technology"].items():
            unit = t.get("unit") or {}
            effects = t.get("effects") or []
            self.techs[name] = Technology(
                name=name,
                prerequisites=tuple(t.get("prerequisites") or ()),
                unlocks=tuple(e["recipe"] for e in effects if e["type"] == "unlock-recipe"),
                unit_count=int(unit.get("count", 0)) if "count" in unit else 0,
                unit_time=float(unit.get("time", 0.0)),
                unit_ingredients={i[0]: int(i[1]) for i in unit.get("ingredients", [])},
                trigger=t.get("research_trigger"),
                other_effects=tuple(e for e in effects if e["type"] != "unlock-recipe"),
            )

        # machines
        def add_machine(typ: str, name: str, p: dict, **kw) -> None:
            es = p.get("energy_source") or {}
            energy = parse_energy(p.get("energy_usage") or p.get("energy_consumption") or p.get("max_power_output") or p.get("production"))
            # Idle drain defaults to 1/30 of the energy usage for crafting machines only; drills,
            # pumpjacks and labs draw nothing while idle (checked against the runtime prototypes
            # in tests/test_spec_vs_game.py).
            crafting = typ in ("assembling-machine", "furnace", "rocket-silo")
            drain = parse_energy(es.get("drain")) if es.get("drain") else (
                energy / 30.0 if es.get("type") == "electric" and crafting else 0.0)
            w, h = _tile_size(p["collision_box"])
            extra = dict(kw.pop("extra", {}) or {})
            extra["pollution_per_min"] = float((es.get("emissions_per_minute") or {}).get("pollution", 0.0))
            self.machines[name] = Machine(
                name=name, proto_type=typ, energy_w=energy, energy_source=es.get("type", "void"),
                drain_w=drain, tile_width=w, tile_height=h, module_slots=int(p.get("module_slots") or 0), extra=extra, **kw,
            )

        for typ in ("assembling-machine", "furnace", "rocket-silo"):
            for name, p in raw.get(typ, {}).items():
                add_machine(typ, name, p, crafting_categories=tuple(p.get("crafting_categories") or ()),
                            crafting_speed=float(p.get("crafting_speed", 1.0)),
                            extra={"fixed_recipe": p.get("fixed_recipe"),
                                   "active_energy_w": parse_energy(p.get("active_energy_usage")),
                                   "rocket_parts_required": p.get("rocket_parts_required")})
        for name, p in raw.get("mining-drill", {}).items():
            add_machine("mining-drill", name, p, mining_speed=float(p["mining_speed"]),
                        resource_categories=tuple(p.get("resource_categories") or ()),
                        extra={"radius": p.get("resource_searching_radius"),
                               "vector_to_place_result": p.get("vector_to_place_result")})
        for name, p in raw.get("lab", {}).items():
            add_machine("lab", name, p, crafting_speed=float(p.get("researching_speed", 1.0)),
                        extra={"inputs": tuple(p.get("inputs") or ())})
        for name, p in raw.get("boiler", {}).items():
            add_machine("boiler", name, p, extra={"target_temperature": p.get("target_temperature"),
                                                  "effectivity": float((p.get("energy_source") or {}).get("effectivity", 1.0))})
        for name, p in raw.get("generator", {}).items():
            # max output = fluid_usage_per_tick * 60 * (max_temp - 15) * heat_capacity(steam 0.2kJ) * effectivity
            fl = float(p.get("fluid_usage_per_tick", 0.0)) * 60.0
            out = parse_energy(p.get("max_power_output")) or fl * (float(p.get("maximum_temperature", 165)) - 15.0) * 200.0 * float(p.get("effectivity", 1.0))
            es = p.get("energy_source") or {}
            w, h = _tile_size(p["collision_box"])
            self.machines[name] = Machine(name=name, proto_type="generator", energy_w=out, energy_source=es.get("type", "electric"),
                                          drain_w=0.0, tile_width=w, tile_height=h,
                                          extra={"fluid_per_s": fl, "maximum_temperature": p.get("maximum_temperature")})
        for name, p in raw.get("offshore-pump", {}).items():
            add_machine("offshore-pump", name, p, extra={"pumping_speed_per_s": float(p.get("pumping_speed", 0.0)) * 60.0})
        for name, p in raw.get("solar-panel", {}).items():
            add_machine("solar-panel", name, p)
        # defensive structures (only used by the defence extension of the macro spec)
        for typ in ("ammo-turret", "fluid-turret", "electric-turret"):
            for name, p in raw.get(typ, {}).items():
                ap = p.get("attack_parameters") or {}
                add_machine(typ, name, p, extra={"max_health": float(p.get("max_health", 0.0)), "range": float(ap.get("range", 0.0)),
                                                 "cooldown_ticks": float(ap.get("cooldown", 0.0))})

        # resources
        for name, p in raw.get("resource", {}).items():
            m = p.get("minable") or {}
            if "results" in m:
                prod = {e["name"]: _amount(e) for e in m["results"]}
            elif "result" in m:
                prod = {m["result"]: float(m.get("count", 1))}
            else:
                prod = {}
            self.resources[name] = Resource(
                name=name, category=p.get("category") or "basic-solid", mining_time=float(m.get("mining_time", 1.0)),
                products=prod, required_fluid=m.get("required_fluid"), infinite=bool(p.get("infinite", False)),
            )

        # misc
        ch = raw["character"]["character"]
        self.character = {
            "crafting_categories": tuple(ch.get("crafting_categories") or ()),
            "mining_categories": tuple(ch.get("mining_categories") or ()),
            "mining_speed": float(ch.get("mining_speed", 0.5)),
            "running_speed": float(ch.get("running_speed", 0.15)),
            "inventory_size": int(ch.get("inventory_size", 80)),
            "build_distance": float(ch.get("build_distance", 10)),
            "reach_distance": float(ch.get("reach_distance", 10)),
            "reach_resource_distance": float(ch.get("reach_resource_distance", 2.7)),
        }
        silo = next(iter(raw.get("rocket-silo", {}).values()), None)
        if silo:
            self.rocket_parts_required = int(silo.get("rocket_parts_required", 100))
        lab = next(iter(raw.get("lab", {}).values()), None)
        if lab:
            self.lab_inputs = tuple(lab.get("inputs") or ())
        for name, p in raw.get("electric-pole", {}).items():
            self.poles[name] = {"wire": float(p["maximum_wire_distance"]), "supply": float(p["supply_area_distance"])}
        for name, p in raw.get("container", {}).items():
            if "inventory_size" in p:
                self.containers[name] = int(p["inventory_size"])
        self._parse_logistics(raw)
        self.threat = self._parse_threat(raw)
        trees = [p for p in raw.get("tree", {}).values() if (p.get("minable") or {}).get("result") == "wood" or any(
            r.get("name") == "wood" for r in (p.get("minable") or {}).get("results", []))]
        if trees:
            times = sorted(float(p["minable"].get("mining_time", 0.5)) for p in trees)
            self.tree_mining_time = times[len(times) // 2]
            counts = []
            for p in trees:
                m = p["minable"]
                counts.append(float(m.get("count", 1)) if "result" in m else sum(_amount(r) for r in m["results"] if r["name"] == "wood"))
            self.tree_wood = sorted(counts)[len(counts) // 2]

    def _parse_logistics(self, raw: dict) -> None:
        """Underground reach, clearable obstacles (trees, rocks), the cliff and its explosive, footprints of the movers."""
        for name, p in raw.get("underground-belt", {}).items():
            if "max_distance" in p:
                self.undergrounds[name] = {"kind": "belt", "reach": int(p["max_distance"])}
        for name, p in raw.get("pipe-to-ground", {}).items():
            reach = 0
            for c in (p.get("fluid_box") or {}).get("pipe_connections", []):
                if c.get("connection_type") == "underground":
                    reach = max(reach, int(c.get("max_underground_distance", 0)))
            self.undergrounds[name] = {"kind": "pipe", "reach": reach}
        for typ in ("transport-belt", "underground-belt", "pipe", "pipe-to-ground", "electric-pole"):
            for name, p in raw.get(typ, {}).items():
                if "collision_box" in p:
                    self.footprints[name] = _tile_size(p["collision_box"][:2])

        def yields(m: dict) -> dict:
            if "results" in m:
                return {e["name"]: _amount(e) for e in m["results"]}
            if "result" in m:
                return {m["result"]: float(m.get("count", 1))}
            return {}
        for name, p in raw.get("tree", {}).items():
            m = p.get("minable")
            if m:
                self.clearables[name] = {"kind": "tree", "mining_time": float(m.get("mining_time", 1.0)), "yields": yields(m)}
        for name, p in raw.get("simple-entity", {}).items():
            m = p.get("minable")
            if m and p.get("count_as_rock_for_filtered_deconstruction"):
                self.clearables[name] = {"kind": "rock", "mining_time": float(m.get("mining_time", 1.0)), "yields": yields(m)}
        cl = (raw.get("cliff") or {}).get("cliff")
        if cl and cl.get("cliff_explosive"):
            ex = cl["cliff_explosive"]
            act = ((raw.get("capsule") or {}).get(ex) or {}).get("capsule_action") or {}
            atk = act.get("attack_parameters") or {}
            self.cliff = {"explosive": ex, "radius": float(act.get("radius", 0.0)), "range": float(atk.get("range", 0.0)),
                          "cooldown_ticks": float(atk.get("cooldown", 0.0))}

    @staticmethod
    def _parse_threat(raw: dict) -> dict:
        """Enemy and weapon numbers of the installed game (for the simulator's attack model)."""
        def damage_of(ammo_type) -> list[tuple[float, str]]:
            return [(float(a), t) for a, t in re.findall(r'"damage": \{"amount": ([0-9.]+), "type": "([a-z]+)"\}', json.dumps(ammo_type))]

        units = {}
        for name, e in raw.get("unit", {}).items():
            res = {r["type"]: (float(r.get("decrease", 0.0)), float(r.get("percent", 0.0))) for r in e.get("resistances", []) or []}
            units[name] = {"hp": float(e.get("max_health", 0.0)), "resist": res,
                           "pollution_cost": float((e.get("absorptions_to_join_attack") or {}).get("pollution", 0.0)),
                           "speed": float(e.get("movement_speed", 0.0))}
        spawners = {}
        for name, sp in raw.get("unit-spawner", {}).items():
            mix = []
            for u in sp.get("result_units", []):
                unit, points = (u.get("unit"), u.get("spawn_points")) if isinstance(u, dict) else (u[0], u[1])
                mix.append({"unit": unit, "points": [[float(a), float(b)] for a, b in points]})
            spawners[name] = {"hp": float(sp.get("max_health", 0.0)), "mix": mix,
                              "absorb_per_s": (sp.get("absorptions_per_second") or {}).get("pollution")}
        ms = next(iter(raw.get("map-settings", {}).values()), {})
        ammo = {}
        for name, a in raw.get("ammo", {}).items():
            if a.get("ammo_category") == "bullet":
                ammo[name] = {"magazine_size": float(a.get("magazine_size", 1)), "damage": damage_of(a.get("ammo_type"))}
        turrets = {}
        for typ in ("ammo-turret", "fluid-turret"):
            for name, t in raw.get(typ, {}).items():
                ap = t.get("attack_parameters") or {}
                turrets[name] = {"type": typ, "hp": float(t.get("max_health", 0.0)), "range": float(ap.get("range", 0.0)),
                                 "min_range": float(ap.get("min_range", 0.0)), "cooldown_ticks": float(ap.get("cooldown", 0.0)),
                                 "fluid_consumption": float(ap.get("fluid_consumption", 0.0)),
                                 "fluids": ap.get("fluids"), "stream_damage": damage_of(raw.get("stream", {}).get("flamethrower-fire-stream", {}))}
        fire = raw.get("fire", {}).get("fire-flame", {})
        return {
            "units": units, "spawners": spawners, "ammo": ammo, "turrets": turrets,
            "fire_flame": {"damage_per_tick": damage_of(fire.get("damage_per_tick")), "max_multiplier": fire.get("maximum_damage_multiplier")},
            "evolution": dict(ms.get("enemy_evolution") or {}),  # time_factor is per second, pollution_factor per unit emitted
            "pollution": {k: (ms.get("pollution") or {}).get(k) for k in ("diffusion_ratio", "min_to_diffuse", "ageing", "enemy_attack_pollution_consumption_modifier")},
            "unit_group": {k: (ms.get("unit_group") or {}).get(k) for k in ("min_group_gathering_time", "max_group_gathering_time", "max_unit_group_size")},
            "expansion": {k: (ms.get("enemy_expansion") or {}).get(k) for k in ("enabled", "min_expansion_cooldown", "max_expansion_cooldown")},
        }

    # ------------------------------------------------------------------ queries
    def tech_closure(self, goal: str) -> list[str]:
        """All technologies required for ``goal`` (inclusive), in a valid research order."""
        order: list[str] = []
        seen: set[str] = set()

        def visit(n: str) -> None:
            if n in seen:
                return
            seen.add(n)
            for p in sorted(self.techs[n].prerequisites):
                visit(p)
            order.append(n)

        visit(goal)
        return order

    def recipes_producing(self, item: str) -> list[Recipe]:
        return [r for r in self.recipes.values() if item in r.products and not r.hidden]

    def unlocking_tech(self, recipe: str) -> str | None:
        for t in self.techs.values():
            if recipe in t.unlocks:
                return t.name
        return None

    def machine_for_item(self, item: str) -> Machine | None:
        it = self.items.get(item)
        if it and it.place_result:
            return self.machines.get(it.place_result)
        return None
