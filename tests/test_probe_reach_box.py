"""Game probe of how the character's mining reach is measured (issue 21, docs/SOLVER_TRIPS.md section 10): to the entity's centre, or to the nearest point
of its collision box.  Marked ``factorio``; hold the game lock (``.factorio_game.lock`` beside the repository), instance id 92.

For every tree and every minable simple entity (rock) prototype, one entity is created on open ground and the character is teleported to points on eight
compass rays around it, in steps of 0.05 of a tile; ``can_reach_entity`` is asked at each.  Per ray: the farthest centre distance at which the answer is yes
and the nearest at which it is no.  The hypothesis under test (the E3 reviewer's): the character reaches iff the distance from its position to the
entity's collision box is at most ``reach_resource_distance``, i.e. along a ray with direction D the threshold centre distance is
``reach_resource_distance + h(D)`` with h the support function of the box in direction D (the distance from the centre to the box's far edge along D
for an axis ray).  The test asserts only that rows were measured; the numbers are the result (printed as PROBE lines and a JSON block)."""
import json
import math

import pytest

from test_probes_real import SEED, _start, say  # noqa: F401  (the fixtures' helper and the printer of the E0 probes)

pytestmark = pytest.mark.factorio

DIRS = {"east": (1, 0), "southeast": (1, 1), "south": (0, 1), "southwest": (-1, 1), "west": (-1, 0), "northwest": (-1, -1), "north": (0, -1),
        "northeast": (1, -1)}


@pytest.fixture(scope="module")
def game():
    yield from _start(92, SEED, "probe_reach_box")


def _support(box, d):
    """Support function of the box [[x0, y0], [x1, y1]] in the unit direction d: the largest d.p over the box's corners."""
    (x0, y0), (x1, y1) = box
    n = math.hypot(*d)
    ux, uy = d[0] / n, d[1] / n
    return max(ux * x + uy * y for x in (x0, x1) for y in (y0, y1))


def test_probe_mining_reach_to_box(game):
    names = game.J("""
        local t = {}
        for n, p in pairs(prototypes.get_entity_filtered{{filter = 'type', type = 'tree'}}) do t[#t + 1] = n end
        for n, p in pairs(prototypes.get_entity_filtered{{filter = 'type', type = 'simple-entity'}}) do
          if p.mineable_properties.minable and not p.hidden then t[#t + 1] = n end
        end
        table.sort(t) R.names = t""")["names"]
    info = game.J("""
        local p = s.find_non_colliding_position(CH, {0, 0}, 10, 0.1)
        local c = s.create_entity{name = CH, position = p, force = FP} storage.ch.pr = c
        R.rr = c.resource_reach_distance R.rd = c.reach_distance""")
    rows = []
    for k, name in enumerate(names):
        made = game.J(f"""
            local c = storage.ch.pr
            local p = s.find_non_colliding_position('{name}', {{{30 + 12 * (k % 8)}, {-60 + 14 * (k // 8)}}}, 30, 1)
            local e = p and s.create_entity{{name = '{name}', position = p, force = 'neutral'}}
            storage.targets.pr = e
            if e then R.x = e.position.x R.y = e.position.y R.box = prototypes.entity['{name}'].collision_box
              R.sel = prototypes.entity['{name}'].selection_box end
            R.made = e ~= nil""")
        if not made.get("made"):
            rows.append({"name": name, "made": False})
            continue
        box = [[made["box"]["left_top"]["x"], made["box"]["left_top"]["y"]], [made["box"]["right_bottom"]["x"], made["box"]["right_bottom"]["y"]]] \
            if isinstance(made["box"], dict) and "left_top" in made["box"] else made["box"]
        per = {}
        for dname, (dx, dy) in DIRS.items():
            n = math.hypot(dx, dy)
            r = game.J(f"""
                local c = storage.ch.pr local e = storage.targets.pr
                local yes, no, bad = -1, 1e9, 0
                local d = 0.3
                while d <= 8 do
                  local ok = c.teleport({{e.position.x + {dx / n} * d, e.position.y + {dy / n} * d}})
                  local dd = math.sqrt((c.position.x - e.position.x) ^ 2 + (c.position.y - e.position.y) ^ 2)
                  if ok and math.abs(dd - d) < 0.02 then
                    if c.can_reach_entity(e) then yes = math.max(yes, dd) else no = math.min(no, dd) end
                  else bad = bad + 1 end
                  d = d + 0.05
                end
                R.yes = yes R.no = no R.bad = bad""")
            per[dname] = {"yes": r["yes"], "no": r["no"], "bad": r["bad"], "h": round(_support(box, (dx, dy)), 4)}
        game.lua("local e = storage.targets.pr if e and e.valid then e.destroy() end")
        rows.append({"name": name, "made": True, "box": box, "rays": per})
    out = {"resource_reach_distance": info["rr"], "reach_distance": info["rd"], "rows": rows}
    for r in rows:
        if r.get("made"):
            worst = max((abs(v["yes"] - (info["rr"] + v["h"])) for v in r["rays"].values() if v["yes"] > 0), default=None)
            say("reach_box_" + r["name"], box=r["box"], rays=r["rays"], worst_abs_yes_minus_rr_plus_h=worst)
    print("PROBE_RESULTS_JSON_BEGIN\n" + json.dumps(out) + "\nPROBE_RESULTS_JSON_END")
    assert any(r.get("made") for r in rows)
