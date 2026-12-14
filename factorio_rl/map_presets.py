"""The game's map presets on the real backend (opt-in; runs a real map such as Death World or Rail World).

A preset is read from the data dump (``GameData.map_presets``, the game's ``map-gen-presets``); no value is typed in here.  It is
applied over this project's own map generator (``instance.map_gen_settings``: cliffs off, enemies on or off), so a preset changes
only what it sets:

* its ``basic_settings`` (autoplace controls, starting area, property expressions) are merged onto the map-gen-settings;
* its ``advanced_settings`` are merged onto the game's default map settings (``GameData.map_settings``), and the result is passed
  whole: the game refuses a partial ``--map-settings`` file ('Key "pollution" not found in property tree at ROOT', 2.1.25).

Named sizes ("very-high", "small") are passed as the dump has them; the game converts them (``MapGenSize``) and reads them back as
numbers.  A preset that changes the difficulty settings (technology prices: "marathon") is refused, since the spec and the simulator
read the prices from the same dump.  On a peaceful map (``enemies=False``) the preset's enemy bases are left out.
"""
from __future__ import annotations

import copy

from .gamedata.model import GameData
from .instance import map_gen_settings

BASIC_KEYS = ("autoplace_controls", "starting_area", "property_expression_names")


def merge(base: dict, over: dict) -> dict:
    """``over`` merged into a copy of ``base``, dicts recursively."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def preset_names(gd: GameData) -> list[str]:
    return sorted(gd.map_presets)


def apply_preset(gd: GameData, name: str | None, map_gen: dict, *, enemies: bool) -> tuple[dict, dict | None]:
    """The map-gen-settings and the map settings of preset ``name`` over ``map_gen`` (a complete map-gen-settings dict).

    ``None`` or ``"default"``: ``map_gen`` unchanged and no map settings (the game's own defaults, as without a preset)."""
    if name is None or name == "default":
        return map_gen, None
    if name not in gd.map_presets:
        raise ValueError(f"unknown map preset {name!r}; the game has {preset_names(gd)}")
    p = gd.map_presets[name]
    basic, adv = p.get("basic_settings") or {}, p.get("advanced_settings") or {}
    extra = sorted(set(basic) - set(BASIC_KEYS))
    if extra:
        raise ValueError(f"map preset {name!r} sets {extra} in basic_settings, which apply_preset does not handle")
    if "difficulty_settings" in adv:
        raise ValueError(f"map preset {name!r} changes the difficulty settings {sorted(adv['difficulty_settings'])}: the spec and the "
                         "simulator read technology prices from the dump, so the game would no longer be the one they model")
    mg = copy.deepcopy(map_gen)
    for k, v in (basic.get("autoplace_controls") or {}).items():
        if k == "enemy-base" and not enemies:
            continue
        mg.setdefault("autoplace_controls", {})[k] = merge(mg.get("autoplace_controls", {}).get(k, {}), v)
    if "starting_area" in basic:
        mg["starting_area"] = basic["starting_area"]
    if basic.get("property_expression_names"):
        mg["property_expression_names"] = merge(mg.get("property_expression_names", {}), basic["property_expression_names"])
    return mg, merge(gd.map_settings, adv)


def resolve(gd: GameData, map_gen: dict, *, enemies: bool, preset: str | None = None,
            map_settings: dict | None = None) -> tuple[dict, dict | None]:
    """What a real game is created with: (map-gen-settings, map settings or None).  Without a preset and ``map_settings`` this is
    exactly what ``RealBackend`` created before presets existed.

    ``enemies``: ``RealConfig.enemies``.  ``map_gen``: keyword arguments of ``instance.map_gen_settings`` or a complete dict (``RealConfig.map_gen``).  ``map_settings``:
    fields merged over the preset's (or the default) map settings; None: only the preset's."""
    mg = dict(map_gen)
    if enemies and "autoplace_controls" not in mg:
        mg.setdefault("enemies", True)
    base = mg if "autoplace_controls" in mg else map_gen_settings(**mg)
    # enemies as the map has them (play.py asks for them through map_gen={"enemies": ...}, not RealConfig.enemies)
    mg_out, ms_out = apply_preset(gd, preset, base, enemies=not base.get("peaceful_mode", False))
    if map_settings is not None:
        ms_out = merge(ms_out if ms_out is not None else gd.map_settings, map_settings)
    return mg_out, ms_out
