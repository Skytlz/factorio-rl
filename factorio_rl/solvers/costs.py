"""Movers and the cost model of the router (docs/SCRIPTED_EXECUTOR.md section 4.3, slice H).

A ``Mover`` is a profile read from the prototypes through ``GameData``: belt (with its underground pair), pipe (with pipe-to-ground),
electric pole (wire reach and supply area).  A ``CostModel`` prices what the router places and what it has to clear:

    price of a step = material value of the piece (raw-material units, the recipe closure of the piece in ``GameData``)
                      + clearing price of the tile (``lam`` * mining seconds - ``credit_yield`` * value of the yield, never below 0)
                      + ``ore_penalty`` on ore (it blocks future drills)

``lam`` (raw-material units per builder second) is a **[guess]** of the design document and is reported at several values, never at
one hidden value.  Cliffs are priced by the router, not here: a cliff tile is impassable while the stock of the cliff explosive is 0
and costs one capsule (``capsule_price``) per ``tiles_per_capsule`` tiles of the run otherwise (the radius of the capsule from the dump;
capsules per crossing are **[unverified]** until a game test, slice E3).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from ..gamedata.model import GameData
from .grid import Own, Terrain, WorldGrid

INF = float("inf")
RAW_BASE = ("iron-ore", "copper-ore", "coal", "stone", "wood", "uranium-ore")


def raw_values(gd: GameData, time_cost: float = 0.05) -> dict:
    """Raw-material value of every item and fluid that a recipe chain reaches: ore, coal, stone and wood 1, crude oil 0.1, water 0; a product
    costs its ingredients plus ``time_cost`` per second of crafting, split evenly over the products; the cheapest recipe wins.  The same idea
    as ``MacroSpec._item_values`` (and the game's production score), over all of ``GameData``'s recipes: barrel filling, recycling and
    recipes that consume their own product are left out."""
    value = {n: 1.0 for n in RAW_BASE}
    value["crude-oil"], value["water"] = 0.1, 0.0
    recipes = [r for r in gd.recipes.values()
               if not r.hidden and r.name != "rocket-part" and r.subgroup not in ("fill-barrel", "empty-barrel")
               and not any("recycl" in c for c in r.categories) and not (set(r.ingredients) & set(r.products))]
    for _ in range(80):
        changed = False
        for r in recipes:
            if not all(i in value for i in r.ingredients):
                continue
            cost = sum(value[i] * a for i, a in r.ingredients.items()) + time_cost * r.time
            for prod, amount in r.products.items():
                cand = cost / len(r.products) / amount
                if cand < value.get(prod, INF) - 1e-9:
                    value[prod] = cand
                    changed = True
        if not changed:
            break
    return value


@dataclass(frozen=True)
class Mover:
    """What the router moves.  ``kind`` is ``belt``, ``pipe`` or ``pole``.

    * belt, pipe: ``entity`` is the piece, ``hop_entity`` its underground partner (None: no hops), ``hop_reach`` the largest displacement in
      tiles between the two ends of a pair (belt: ``max_distance`` of the prototype, 5, so a gap of 4 tiles; pipe-to-ground:
      ``max_underground_distance``, 10, a gap of 9; both **[measured]**, docs/MICRO.md section 13.1).
    * pole: ``wire`` is the largest centre-to-centre distance to the next pole, ``supply`` the half side of the supply area in tiles.
    """
    kind: str
    entity: str
    hop_entity: str | None = None
    hop_reach: int = 0
    wire: float = 0.0
    supply: float = 0.0

    @property
    def cover(self) -> int:
        """Chebyshev radius in tiles of the tiles that a pole's supply area reaches into (a tile is supplied when the area overlaps it)."""
        return max(0, math.ceil(self.supply + 0.5) - 1)

    @classmethod
    def belt(cls, gd: GameData, belt: str = "transport-belt", underground: str | None = "") -> "Mover":
        """``underground=""`` derives the partner from the name (``fast-transport-belt`` -> ``fast-underground-belt``), None means no hops."""
        if underground == "":
            underground = belt.replace("transport-belt", "underground-belt")
        info = gd.undergrounds.get(underground) if underground else None
        if info is not None and info["kind"] != "belt":
            raise ValueError(f"{underground!r} is not an underground belt")
        return cls("belt", belt, underground if info else None, int(info["reach"]) if info else 0)

    @classmethod
    def pipe(cls, gd: GameData, pipe: str = "pipe", underground: str | None = "pipe-to-ground") -> "Mover":
        info = gd.undergrounds.get(underground) if underground else None
        if info is not None and info["kind"] != "pipe":
            raise ValueError(f"{underground!r} is not a pipe-to-ground")
        return cls("pipe", pipe, underground if info else None, int(info["reach"]) if info else 0)

    @classmethod
    def pole(cls, gd: GameData, pole: str = "small-electric-pole") -> "Mover":
        if pole not in gd.poles:
            raise KeyError(f"no electric pole {pole!r} in the data")
        if gd.footprints.get(pole, (1, 1)) != (1, 1):
            raise NotImplementedError(f"{pole}: poles larger than one tile are not routed yet (section 8, slice H 'out of scope')")
        return cls("pole", pole, None, 0, float(gd.poles[pole]["wire"]), float(gd.poles[pole]["supply"]))


class Stock:
    """What the builder holds, by item.  Listed items have their count; items not listed are unlimited (the executor crafts materials on
    demand) except the cliff explosive, which counts 0 unless listed: it sits behind oil and is the cost switch of section 4.3."""

    def __init__(self, counts: Mapping | None = None, explosive: str | None = None):
        self.counts = dict(counts or {})
        self.explosive = explosive

    @classmethod
    def of(cls, stock, explosive: str | None) -> "Stock":
        if isinstance(stock, Stock):
            return cls(stock.counts, explosive or stock.explosive)
        return cls(stock, explosive)

    def __getitem__(self, name: str):
        if name in self.counts:
            return self.counts[name]
        return 0 if name == self.explosive else INF


@dataclass
class CostModel:
    """See the module docstring.  Build with :meth:`from_gamedata` (prices from the recipes) or :meth:`unit` (every piece costs 1, trees and
    rocks are walls, ore is ordinary ground: the model of the arena's ``BeltOracle`` at ``hop_cost=1``, for equivalence tests)."""
    gd: GameData | None
    values: dict = field(default_factory=dict)
    lam: float = 1.0
    credit_yield: float = 0.0
    ore_penalty: float = 3.0
    tie_eps: float = 1e-3        # per builder second of clearing: between equal routes prefer the one that clears less
    unit_prices: bool = False
    allow_clearing: bool = True

    @classmethod
    def from_gamedata(cls, gd: GameData, *, lam: float = 1.0, credit_yield: float = 0.0, ore_penalty: float = 3.0,
                      time_cost: float = 0.05, value_overrides: Mapping | None = None) -> "CostModel":
        values = raw_values(gd, time_cost)
        for k, v in (value_overrides or {}).items():
            if not v > 0:
                raise ValueError(f"value override {k!r} = {v}: prices must be positive")
        values.update(value_overrides or {})
        return cls(gd, values, lam, credit_yield, ore_penalty)

    @classmethod
    def unit(cls, gd: GameData | None = None) -> "CostModel":
        return cls(gd, {}, 0.0, 0.0, 0.0, 0.0, unit_prices=True, allow_clearing=False)

    # ------------------------------------------------------------------ prices
    def piece_price(self, entity: str) -> float:
        if self.unit_prices:
            return 1.0
        if entity not in self.values:
            raise KeyError(f"no raw-material value for {entity!r}: the recipe chain of it does not reach raw materials in GameData")
        v = float(self.values[entity])
        if not v > 0:
            raise ValueError(f"the raw-material value of {entity!r} is {v}: prices must be positive")
        return v

    @property
    def explosive(self) -> str | None:
        return (self.gd.cliff or {}).get("explosive") if self.gd is not None else None

    @property
    def tiles_per_capsule(self) -> int:
        """Tiles of a run that one capsule clears: the diameter of its blast, ``floor(2 * radius)`` (3 for the dump's radius 1.5), **[designed]**."""
        r = float((self.gd.cliff or {}).get("radius", 0.0)) if self.gd is not None else 0.0
        return max(1, int(2 * r + 1e-9))

    @property
    def throw_seconds(self) -> float:
        return float((self.gd.cliff or {}).get("cooldown_ticks", 0.0)) / 60.0 if self.gd is not None else 0.0

    def capsule_price(self) -> float:
        """The raw value of the capsule's recipe closure plus the throw (``lam`` * seconds); 1 in unit mode."""
        if self.unit_prices:
            return 1.0
        return self.piece_price(self.explosive) + self.lam * self.throw_seconds

    def clearing(self, proto: str):
        """(builder seconds, price, yields) of mining the tree or rock ``proto``, or None when it is not clearable."""
        info = self.gd.clearables.get(proto) if self.gd is not None else None
        if info is None or not self.allow_clearing:
            return None
        speed = float(self.gd.character.get("mining_speed", 0.5))
        secs = float(info["mining_time"]) / speed
        credit = sum(self.values.get(i, 0.0) * a for i, a in info["yields"].items()) if not self.unit_prices else 0.0
        price = max(0.0, self.lam * secs - self.credit_yield * credit) + self.tie_eps * secs
        return secs, price, tuple(sorted(info["yields"].items()))

    # ------------------------------------------------------------------ per-tile arrays
    def tile_arrays(self, grid: WorldGrid):
        """(surcharge [H, W] float64, seconds [H, W] float64, cliff [H, W] bool) for placing one piece on each tile.  Surcharge is INF where
        nothing can be placed (water, foreign, enemy, unexplored, own entities, and trees or rocks that cannot be cleared).  Cliff tiles
        are not blocked here: the router decides by the stock of explosives.  A multi-tile rock charges each of its tiles an equal share."""
        t = grid.terrain
        surch = np.zeros(t.shape, np.float64)
        secs = np.zeros(t.shape, np.float64)
        blocked = ((t == int(Terrain.WATER)) | (t == int(Terrain.FOREIGN)) | (t == int(Terrain.ENEMY)) | (t == int(Terrain.UNEXPLORED))
                   | (grid.own != int(Own.NONE)))
        obstacle = (t == int(Terrain.TREE)) | (t == int(Terrain.ROCK))
        if obstacle.any():
            share = grid.entity_tiles()
            for i, name in enumerate(grid.names):
                m = obstacle & (grid.proto == i)
                if not m.any():
                    continue
                c = self.clearing(name)
                if c is None:
                    blocked |= m
                else:
                    surch[m] = c[1] / share[m]
                    secs[m] = c[0] / share[m]
            blocked |= obstacle & (grid.proto < 0)
        if not self.unit_prices:
            surch[t == int(Terrain.ORE)] += self.ore_penalty
        surch[blocked] = INF
        return surch, secs, (t == int(Terrain.CLIFF)) & ~((grid.own != int(Own.NONE)))