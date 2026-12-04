"""Render a top-down picture of what the agent built (the headless server cannot screenshot).

``dump_world`` asks a live server for every entity of the player force plus a coarse map of
ore, oil, water and trees; ``render_world`` draws it with matplotlib.  Works with any save
(it only uses plain ``/sc`` Lua, not the bridge mod).
"""
from __future__ import annotations

import json
from pathlib import Path

from .instance import FactorioInstance

_DUMP = r"""
local R = %d
local s = game.surfaces.nauvis
local f = game.forces.player
local c = f.get_spawn_position(s)
local area = {{c.x - R, c.y - R}, {c.x + R, c.y + R}}
local out = {center = {c.x, c.y}, radius = R, tick = game.tick, entities = {}, res = {}, wells = {}, water = {}, trees = {}}
for _, e in ipairs(s.find_entities_filtered{area = area, force = f}) do
  if e.type ~= "character" then
    local b = e.bounding_box
    out.entities[#out.entities + 1] = {e.name, e.type, b.left_top.x, b.left_top.y, b.right_bottom.x, b.right_bottom.y}
  end
end
local CELL = 4
for _, name in ipairs({"iron-ore", "copper-ore", "coal", "stone"}) do
  local cells, list = {}, {}
  for _, e in ipairs(s.find_entities_filtered{area = area, type = "resource", name = name}) do
    local k = math.floor(e.position.x / CELL) .. "," .. math.floor(e.position.y / CELL)
    if not cells[k] then cells[k] = true; list[#list + 1] = {math.floor(e.position.x / CELL) * CELL, math.floor(e.position.y / CELL) * CELL} end
  end
  out.res[name] = list
end
for _, e in ipairs(s.find_entities_filtered{area = area, type = "resource", name = "crude-oil"}) do
  out.wells[#out.wells + 1] = {e.position.x, e.position.y}
end
local seen = {}
for _, t in ipairs(s.find_tiles_filtered{area = area, collision_mask = "water_tile"}) do
  local k = math.floor(t.position.x / CELL) .. "," .. math.floor(t.position.y / CELL)
  if not seen[k] then seen[k] = true; out.water[#out.water + 1] = {math.floor(t.position.x / CELL) * CELL, math.floor(t.position.y / CELL) * CELL} end
end
out.cell = CELL
out.nests = {}
for _, e in ipairs(s.find_entities_filtered{area = area, force = "enemy", type = {"unit-spawner", "turret"}}) do
  out.nests[#out.nests + 1] = {e.position.x, e.position.y}
end
out.enemy_units = s.count_entities_filtered{area = area, force = "enemy", type = "unit"}
rcon.print(helpers.table_to_json(out))
"""

# colour by prototype type (falls back to grey)
_COLORS = {
    "mining-drill": "#b5651d", "furnace": "#d9480f", "assembling-machine": "#1c7ed6", "lab": "#ae3ec9",
    "boiler": "#495057", "generator": "#868e96", "offshore-pump": "#0b7285", "electric-pole": "#f08c00",
    "container": "#5c940d", "rocket-silo": "#e03131", "pipe": "#74c0fc",
    "ammo-turret": "#ffe066", "fluid-turret": "#ff922b",
}
_TURRETS = ("ammo-turret", "fluid-turret")
_NAME_COLORS = {"oil-refinery": "#364fc7", "chemical-plant": "#0ca678", "pumpjack": "#343a40"}
_RES_COLORS = {"iron-ore": "#a5bfd6", "copper-ore": "#e8b08a", "coal": "#555555", "stone": "#d2c9a5"}


def dump_world(inst: FactorioInstance, radius: int = 300) -> dict:
    return inst.call("macro_world_dump", timeout=300, radius=radius)  # the mod's read-only op (a /sc here is a console line in the mod's log and refuses the game)


def render_world(world: dict, path: str | Path, title: str | None = None, pad: float = 12.0) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    ents = world["entities"]
    cell = world.get("cell", 4)
    fig, ax = plt.subplots(figsize=(11, 11), dpi=140)
    ax.set_facecolor("#3b3a32")
    for x, y in world["water"]:
        ax.add_patch(Rectangle((x, y), cell, cell, color="#2b5d7d", lw=0))
    for name, cells in world["res"].items():
        for x, y in cells:
            ax.add_patch(Rectangle((x, y), cell, cell, color=_RES_COLORS[name], alpha=0.55, lw=0))
    for x, y in world["wells"]:
        ax.plot(x, y, marker="o", ms=4, color="#111111", mec="#c084fc", mew=0.8)
    for name, typ, x0, y0, x1, y1 in ents:
        col = _NAME_COLORS.get(name) or _COLORS.get(typ, "#adb5bd")
        w, h = max(x1 - x0, 0.6), max(y1 - y0, 0.6)
        ax.add_patch(Rectangle((x0, y0), w, h, color=col, lw=0))
    for name, typ, x0, y0, x1, y1 in ents:  # turrets are two tiles wide: mark them so that they show at any scale
        if typ in _TURRETS:
            ax.plot((x0 + x1) / 2, (y0 + y1) / 2, marker="o", ms=2.2, color=_COLORS[typ], mew=0)
    nests = world.get("nests") or []
    if nests:
        ax.plot([n[0] for n in nests], [n[1] for n in nests], linestyle="none", marker="x", ms=4, color="#ff6b6b", mew=1.0)
    if ents:
        xs = [e[2] for e in ents] + [e[4] for e in ents]
        ys = [e[3] for e in ents] + [e[5] for e in ents]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 + pad
    else:
        (cx, cy), half = world["center"], 60.0
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy + half, cy - half)  # game y grows downwards
    ax.set_aspect("equal")
    counts: dict[str, int] = {}
    for e in ents:
        counts[e[0]] = counts.get(e[0], 0) + 1
    legend = [Patch(color=c, label=t) for t, c in list(_COLORS.items()) + list(_NAME_COLORS.items())
              if any(e[1] == t or e[0] == t for e in ents)]
    legend += [Patch(color=c, alpha=0.55, label=n) for n, c in _RES_COLORS.items() if world["res"].get(n)]
    if world["water"]:
        legend.append(Patch(color="#2b5d7d", label="water"))
    if nests:
        legend.append(Patch(color="#ff6b6b", label=f"enemy nests and worms ({len(nests)} in view radius)"))
    ax.legend(handles=legend, loc="upper right", fontsize=7, framealpha=0.85)
    hours = world["tick"] / 216000.0
    enemy = f"; {world['enemy_units']} enemy units around" if world.get("enemy_units") else ""
    ax.set_title(title or f"{len(ents)} entities placed by the agent at game time {hours:.2f} h{enemy}", fontsize=11)
    ax.tick_params(labelsize=7)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    (path.with_suffix(".counts.json")).write_text(json.dumps(dict(sorted(counts.items(), key=lambda kv: -kv[1])), indent=1))
    return path
