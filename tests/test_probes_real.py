"""Probes of the game facts that the scripted executor depends on (docs/SCRIPTED_EXECUTOR.md section 8, slice E0).

Every test in this file is a probe: it asks the running game one question, prints what it found
(lines that start with ``PROBE``; run with ``-s`` to see them) and passes either way.  The only
assertions say that the probe ran and returned data.  A probe never decides what the executor
should do; the result table is written by slice E3 into docs/EXECUTOR.md.

What every result here was measured under: the installed Factorio (the version is printed by
``test_probe_environment``), the headless server of ``FactorioInstance`` with the bridge mod, one
map (seed 1234, enemies and cliffs off; two probes also run on a second seed), characters created
by ``LuaSurface.create_entity`` and so WITHOUT a player (``LuaEntity.player`` is nil), and the game
stepped the way the bridge steps it: ``game.tick_paused`` is true and ``FactorioInstance.run_ticks(n)``
sets ``game.ticks_to_run = n``.  Every probe prints its number of trials.

Lua goes through ``FactorioInstance.lua`` (the RCON ``/sc`` command, as ``tests/test_real_macro.py``
does for its own checks); the mod is not touched.  The event handlers that some probes need
(``on_tick``, ``on_script_path_request_finished``) are registered from ``/sc`` once per game; they
prove how the events behave, they are not the mod's handlers.

Instance ids 90 and 91.  Prototype names come from ``GameData`` (the data dump) or are read from the
running game by property (a container that is not hidden, minable and buildable; guns and ammo that
are not hidden).  What this file declares and does not read from the dump: the three constants
CHARACTER, FORCE_PLAYER and FORCE_ENEMY below (``test_probe_environment`` checks that the game has
them) and the API entity-type strings (tree, simple-entity, resource, container, character-corpse),
which are Lua API vocabulary and not prototype names.  API calls looked up with ``tools/apidoc.py``:
LuaControl.walking_state, mining_state, mine_entity, can_reach_entity, repair_state, begin_crafting,
crafting_queue_size, character_mining_progress, teleport, cursor_stack, reach_distance,
build_distance, resource_reach_distance; LuaSurface.request_path, find_non_colliding_position,
find_entities_filtered, count_entities_filtered, find_tiles_filtered, can_place_entity, get_tile,
request_to_generate_chunks; LuaTile.collides_with; LuaEntity.die, damage, player, associated_player,
character_corpse_*; LuaGameScript.players, get_player, connected_players; LuaPlayer.create_character;
LuaPrototypes.get_item_filtered, get_entity_filtered (filters type, hidden, minable, buildable);
events on_script_path_request_finished and on_entity_died.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

from factorio_rl.gamedata.model import GameData
from factorio_rl.instance import FactorioInstance, map_gen_settings

pytestmark = pytest.mark.factorio

CHARACTER = "character"  # the prototype of type character (checked in test_probe_environment)
FORCE_PLAYER = "player"  # built-in forces (checked in test_probe_environment)
FORCE_ENEMY = "enemy"
SEED = 1234
SEED2 = 4321
RESULTS: dict[str, dict] = {}
COMPASS = ("east", "southeast", "south", "southwest", "west", "northwest", "north", "northeast")
CARDINAL = {"east": (1, 0), "west": (-1, 0), "south": (0, 1), "north": (0, -1)}

LUA_PRELUDE = f"local s = game.surfaces[1] local R = {{}} local CH, FP, FE = '{CHARACTER}', '{FORCE_PLAYER}', '{FORCE_ENEMY}' "
LUA_CONTENTS = ("local function contents(inv) local t = {} for _, it in pairs(inv.get_contents()) do "
                "t[it.name] = (t[it.name] or 0) + it.count end return t end ")
LUA_POS = ("local function pos(e) return {x = e.position.x, y = e.position.y} end "
           "local function first(t) local best for n in pairs(t) do if not best or n < best then best = n end end return best end "
           "local function amt(e) if e.valid and e.type == 'resource' then return e.amount end return nil end ")

# One-time setup: shared state in ``storage``, the event handlers, a tick job table.
# Jobs: 'steer' walks a character along waypoints by setting walking_state every tick;
# 'track' records the progress of a character that walks in a fixed direction;
# 'watch' records inventory changes, the tick an entity became invalid, the mining progress
# and the tick a crafting queue ran empty.
SETUP = """
storage.ch = {} storage.paths = {} storage.req = {} storage.jobs = {} storage.died = {} storage.targets = {}
local names = {'east','southeast','south','southwest','west','northwest','north','northeast'}
local function dirof(dx, dy)
  local k = math.floor(math.atan2(dy, dx) / (math.pi / 4) + 0.5) % 8
  return defines.direction[names[k + 1]]
end
script.on_event(defines.events.on_script_path_request_finished, function(e)
  local wp, nd = {}, 0
  if e.path then
    for i, w in ipairs(e.path) do wp[i] = {w.position.x, w.position.y} if w.needs_destroy_to_reach then nd = nd + 1 end end
  end
  storage.paths[e.id] = {ev_tick = e.tick, h_tick = game.tick, n = e.path and #e.path or -1, retry = e.try_again_later, wp = wp, destroy = nd}
end)
script.on_event(defines.events.on_entity_died, function(e)
  storage.died[#storage.died + 1] = {name = e.entity.name, tick = e.tick, gtick = game.tick}
end)
script.on_event(defines.events.on_tick, function(e)
  for _, j in pairs(storage.jobs) do
    if not j.done then
      local c = storage.ch[j.ch]
      local alive = c and c.valid
      if j.kind == 'steer' then
        if not alive then
          j.done = true j.why = 'invalid'
        else
          local p = c.position
          local d = math.sqrt((p.x - j.lx) ^ 2 + (p.y - j.ly) ^ 2)
          j.walked = j.walked + d
          if d < 0.01 then j.run = j.run + 1 if j.run > j.maxstall then j.maxstall = j.run end else j.run = 0 end
          j.lx, j.ly = p.x, p.y
          local w = j.wps[j.i]
          local tol = (j.i == #j.wps) and j.tol or j.tol2
          if (w[1] - p.x) ^ 2 + (w[2] - p.y) ^ 2 < tol * tol then j.i = j.i + 1 end
          if j.i > #j.wps then
            c.walking_state = {walking = false, direction = c.walking_state.direction}
            j.done = true j.ticks = e.tick - j.t0 j.endpos = {p.x, p.y}
          else
            w = j.wps[j.i]
            c.walking_state = {walking = true, direction = dirof(w[1] - p.x, w[2] - p.y)}
            if e.tick - j.t0 >= j.max then
              c.walking_state = {walking = false, direction = c.walking_state.direction}
              j.done = true j.why = 'timeout' j.ticks = e.tick - j.t0 j.endpos = {p.x, p.y}
            end
          end
        end
      elseif j.kind == 'track' then
        if alive then
          local p = c.position
          local d = math.sqrt((p.x - j.lx) ^ 2 + (p.y - j.ly) ^ 2)
          j.total = j.total + d j.lx, j.ly = p.x, p.y
          if d < 0.01 then j.run = j.run + 1 if j.run > j.maxstall then j.maxstall = j.run end else j.run = 0 end
          if j.run == 1 then j.run_start = e.tick - j.t0 end
        end
        if e.tick - j.t0 >= j.max then j.done = true end
      elseif j.kind == 'watch' then
        local dt = e.tick - j.t0
        if alive and j.item then
          local n = c.get_item_count(j.item)
          if n ~= j.last then j.log[#j.log + 1] = {dt, n} j.last = n end
        end
        if j.ent and not j.gone and not j.ent.valid then j.gone = dt end
        if alive and dt % 15 == 0 and #j.prog < 60 then j.prog[#j.prog + 1] = {dt, c.character_mining_progress} end
        if alive and j.craft and not j.crafted and c.crafting_queue_size == 0 then j.crafted = dt end
        if dt >= j.max then j.done = true end
      end
    end
  end
end)
"""


class Game:
    """The running instance and a few helpers around ``FactorioInstance.lua``."""

    def __init__(self, inst: FactorioInstance):
        self.inst = inst
        self.jobs = 0
        self.speed: float | None = None  # measured walking speed, tiles per tick (see _walk_speed)
        self.chest: str | None = None

    def lua(self, code: str) -> str:
        lines = [ln.strip() for ln in code.strip().splitlines()]
        assert not any("--" in ln for ln in lines), "no Lua comments in one-line commands"
        return self.inst.lua(" ".join(lines))

    def J(self, code: str) -> dict:
        """Run Lua that fills the table ``R`` and return it as a dict."""
        out = self.lua(LUA_PRELUDE + LUA_CONTENTS + LUA_POS + code + " rcon.print(helpers.table_to_json(R))")
        res = json.loads(out)
        return {} if res == [] else res

    def step(self, n: int) -> None:
        self.inst.run_ticks(n)

    def tick(self) -> int:
        return self.inst.tick()

    def spawn(self, name: str, x: float, y: float, radius: float = 20) -> dict:
        """(Re)create a character without a player near (x, y); returns its position and ``player`` flag."""
        return self.J(f"""
            local old = storage.ch['{name}']
            if old and old.valid then old.destroy() end
            local p = s.find_non_colliding_position(CH, {{{x}, {y}}}, {radius}, 0.1) or {{{x}, {y}}}
            local c = s.create_entity{{name = CH, position = p, force = FP}}
            storage.ch['{name}'] = c
            R.pos = pos(c) R.has_player = (c.player ~= nil)
            """)

    def kill(self, name: str) -> None:
        self.lua(f"local c = storage.ch['{name}'] if c and c.valid then c.destroy() end storage.ch['{name}'] = nil")

    def pos(self, name: str) -> tuple[float, float]:
        r = self.J(f"local c = storage.ch['{name}'] R.x = c.position.x R.y = c.position.y")
        return r["x"], r["y"]

    def steer_job(self, name: str, waypoints: list[tuple[float, float]], max_ticks: int = 900) -> int:
        """Start a per-tick steering job (a handler that sets walking_state each tick); returns its id."""
        self.jobs += 1
        jid = self.jobs
        wps = ",".join(f"{{{x:.4f},{y:.4f}}}" for x, y in waypoints)
        self.lua(f"""
            local c = storage.ch['{name}']
            storage.jobs[{jid}] = {{kind = 'steer', ch = '{name}', wps = {{{wps}}}, i = 1, tol = 0.4, tol2 = 0.6,
              t0 = game.tick, max = {max_ticks}, walked = 0, lx = c.position.x, ly = c.position.y, run = 0, maxstall = 0}}
            """)
        return jid

    def watch_job(self, name: str, *, item: str | None = None, ent: str | None = None, craft: bool = False,
                  max_ticks: int = 1200) -> int:
        self.jobs += 1
        jid = self.jobs
        item_l = f"'{item}'" if item else "nil"
        ent_l = f"storage.targets['{ent}']" if ent else "nil"
        last = f"c.get_item_count('{item}')" if item else "0"
        self.lua(f"""
            local c = storage.ch['{name}']
            storage.jobs[{jid}] = {{kind = 'watch', ch = '{name}', item = {item_l}, ent = {ent_l}, craft = {str(craft).lower()},
              t0 = game.tick, max = {max_ticks}, log = {{}}, prog = {{}}, last = {last}}}
            """)
        return jid

    def job(self, jid: int) -> dict:
        return self.J(f"local j = storage.jobs[{jid}] for k, v in pairs(j) do if type(v) ~= 'userdata' then R[k] = v end end R.ent = nil")


def say(name: str, **kv) -> None:
    RESULTS.setdefault(name, {}).update(kv)
    print("PROBE " + name + " " + json.dumps(kv, sort_keys=True, default=str))


def dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


@pytest.fixture(scope="module")
def gd() -> GameData:
    return GameData.load()


def _start(instance_id: int, seed: int, name: str):
    with FactorioInstance(instance_id=instance_id) as inst:
        save = inst.create_map(name, seed=seed, map_gen_settings=map_gen_settings())
        inst.start(save)
        g = Game(inst)
        g.lua(SETUP)
        g.lua("local s = game.surfaces[1] s.request_to_generate_chunks({0, 0}, 6) s.force_generate_chunk_requests() "
              "game.forces.player.chart(s, {{-192, -192}, {192, 192}})")
        g.step(120)
        g.chest = g.J("R.chest = first(prototypes.get_entity_filtered{{filter = 'type', type = 'container'}, "
                      "{filter = 'hidden', invert = true, mode = 'and'}, {filter = 'minable', mode = 'and'}, "
                      "{filter = 'buildable', mode = 'and'}})")["chest"]
        yield g


@pytest.fixture(scope="module")
def game(gd):
    yield from _start(90, SEED, "probes")


@pytest.fixture(scope="module")
def game2(gd):
    yield from _start(91, SEED2, "probes2")


def _walk_speed(game: Game) -> float:
    """Tiles per tick of a walking character, measured here (60 ticks in one call), not typed."""
    if game.speed is None:
        game.spawn("ws", 0, 0)
        p0 = game.pos("ws")
        game.lua("storage.ch.ws.walking_state = {walking = true, direction = defines.direction.east}")
        game.step(60)
        game.speed = dist(p0, game.pos("ws")) / 60
        game.kill("ws")
    return game.speed


def _goal_info(game: Game, x: float, y: float) -> dict:
    return game.J(f"""
        local t = s.get_tile({x}, {y}) R.tile = t.name R.tile_blocks_character = t.collides_with('player')
        R.can_place_character = s.can_place_entity{{name = CH, position = {{{x}, {y}}}}}""")


# ------------------------------------------------------------------------------ environment
def test_probe_environment(game, gd):
    r = game.J("""
        R.base = script.active_mods['base'] R.mods = script.active_mods R.tick_paused = game.tick_paused
        R.players = #game.players R.connected = #game.connected_players R.multiplayer = game.is_multiplayer()
        R.surfaces = #game.surfaces
        local chars = {} for n in pairs(prototypes.get_entity_filtered{{filter = 'type', type = 'character'}}) do chars[#chars + 1] = n end
        R.character_prototypes = chars
        R.forces = {player = game.forces[FP] ~= nil, enemy = game.forces[FE] ~= nil}
        """)
    say("environment", factorio=r["base"], dump_version=gd.version, tick_paused=r["tick_paused"],
        players=r["players"], connected_players=r["connected"], multiplayer=r["multiplayer"],
        character_prototypes=r["character_prototypes"], forces_exist=r["forces"], chest_prototype_used=game.chest,
        character_proto=gd.character, mods=sorted(r["mods"]))
    assert r["base"]
    assert r["character_prototypes"] == [CHARACTER] and all(r["forces"].values())


# ------------------------------------------------------------------------------ 1. walking_state
def test_probe_walking_state(game, gd):
    speed = gd.character["running_speed"]
    # (a) open loop: set the state once, run 60 ticks in one ticks_to_run call
    rows = []
    for d in COMPASS:
        game.spawn("w", 0, 0)
        r0 = game.J(f"""local c = storage.ch.w R.p0 = pos(c)
            c.walking_state = {{walking = true, direction = defines.direction.{d}}}
            R.read_back = c.walking_state.walking R.speed_prop = c.character_running_speed""")
        game.step(60)
        r1 = game.J("local c = storage.ch.w R.p1 = pos(c) R.walking = c.walking_state.walking R.dir = c.walking_state.direction")
        game.lua("storage.ch.w.walking_state = {walking = false, direction = defines.direction.east}")
        game.step(30)
        r2 = game.J("local c = storage.ch.w R.p2 = pos(c)")
        moved = dist((r0["p0"]["x"], r0["p0"]["y"]), (r1["p1"]["x"], r1["p1"]["y"]))
        after_stop = dist((r1["p1"]["x"], r1["p1"]["y"]), (r2["p2"]["x"], r2["p2"]["y"]))
        rows.append({"dir": d, "moved_60": round(moved, 5), "per_tick": round(moved / 60, 7), "read_back_same_tick": r0["read_back"],
                     "walking_after_60": r1["walking"], "moved_in_30_after_stop": round(after_stop, 3), "speed_prop": r0["speed_prop"]})
    say("walking_open_loop", trials=len(rows), expected_per_tick_from_dump=speed, rows=rows,
        note="0.1484375 tiles/tick (38/256) straight and 0.1492 diagonal, from the very first tick (see walking_first_tick); "
             "the difference from the dump's 0.15 is the game's 1/256 tile position rounding, not a start-up tick")
    # (a2) the first tick alone
    first = []
    for d in ("east", "southeast"):
        game.spawn("w", 0, 0)
        p0 = game.pos("w")
        game.lua(f"storage.ch.w.walking_state = {{walking = true, direction = defines.direction.{d}}}")
        game.step(1)
        first.append({"dir": d, "moved_in_first_tick": round(dist(p0, game.pos("w")), 7)})
    say("walking_first_tick", trials=len(first), rows=first)
    # (b) one tick per ticks_to_run call (the finest stepping the bridge can do)
    game.spawn("w", 0, 0)
    game.lua("storage.ch.w.walking_state = {walking = true, direction = defines.direction.east}")
    p0 = game.pos("w")
    for _ in range(60):
        game.step(1)
    p1 = game.pos("w")
    say("walking_one_tick_calls", trials=1, ticks=60, moved=round(dist(p0, p1), 5), per_tick=round(dist(p0, p1) / 60, 7))
    # (c) closed loop from Python: every 5 ticks read the position, pick one of 8 directions, write walking_state
    goals = [(25, 18), (-20, 15), (10, -25), (-22, -12), (30, 0), (0, 30)]
    closed = []
    for gx, gy in goals:
        game.spawn("w", 0, 0)
        p0 = game.pos("w")
        t = 0
        while t < 900:
            p = game.pos("w")
            if dist(p, (gx, gy)) < 0.5:
                break
            d = COMPASS[int(math.floor(math.atan2(gy - p[1], gx - p[0]) / (math.pi / 4) + 0.5)) % 8]
            game.lua(f"storage.ch.w.walking_state = {{walking = true, direction = defines.direction.{d}}}")
            game.step(5)
            t += 5
        game.lua("storage.ch.w.walking_state = {walking = false, direction = defines.direction.east}")
        p = game.pos("w")
        straight = dist(p0, (gx, gy))
        closed.append({"goal": [gx, gy], "ticks": t, "end_error": round(dist(p, (gx, gy)), 2), "straight": round(straight, 1),
                       "ticks_over_ideal_at_dump_speed": round(t / (straight / speed), 3)})
    say("walking_closed_loop_python_every_5_ticks", trials=len(closed), rows=closed)
    # (d) closed loop inside an on_tick handler (steering every tick, run in 60 tick calls)
    handler = []
    for gx, gy in goals:
        game.spawn("w", 0, 0)
        jid = game.steer_job("w", [(gx, gy)])
        for _ in range(20):
            game.step(60)
            if game.job(jid).get("done"):
                break
        j = game.job(jid)
        straight = math.hypot(gx, gy)
        handler.append({"goal": [gx, gy], "ticks": j.get("ticks"), "why": j.get("why"), "walked": round(j.get("walked", 0), 2),
                        "straight": round(straight, 1),
                        "ticks_over_ideal_at_dump_speed": round(j["ticks"] / (straight / speed), 3) if j.get("ticks") else None})
    say("walking_closed_loop_on_tick_handler", trials=len(handler), rows=handler)
    game.kill("w")
    assert rows and closed and handler


# ------------------------------------------------------------------------------ 2. request_path
def _request(game, name, goal, *, ignore=True, extra="") -> dict:
    ig = "entity_to_ignore = c," if ignore else ""
    return game.J(f"""
        local c = storage.ch['{name}']
        local id = s.request_path{{bounding_box = c.prototype.collision_box, collision_mask = c.prototype.collision_mask,
          start = c.position, goal = {{{goal[0]}, {goal[1]}}}, force = c.force, {ig} {extra}}}
        storage.req[id] = {{tick = game.tick, goal = {{{goal[0]}, {goal[1]}}}}}
        R.id = id R.tick = game.tick R.arrived_before_any_tick = (storage.paths[id] ~= nil)
        """)


def _await(game, ids: list[int], limit: int = 600) -> dict[int, dict]:
    got: dict[int, dict] = {}
    for _ in range(limit):
        arrived = game.J("for _, id in ipairs({" + ",".join(map(str, ids)) + "}) do R[tostring(id)] = storage.paths[id] end")
        got = {int(k): v for k, v in arrived.items()}
        if len(got) == len(ids):
            break
        game.step(1)
    return got


def _path_len(wp) -> float:
    return sum(dist(wp[i], wp[i + 1]) for i in range(len(wp) - 1)) if len(wp) > 1 else 0.0


def test_probe_request_path(game, gd):
    speed = _walk_speed(game)
    game.spawn("p", 0, 0)
    start = game.pos("p")
    # control: without entity_to_ignore the character's own collision box may block the start
    ctrl = []
    for goal in [(20.5, 0.5), (5.5, 0.5), (-15.5, 8.5)]:
        rq = _request(game, "p", goal, ignore=False)
        got = _await(game, [rq["id"]], 5)
        ctrl.append({"goal": goal, "n": got.get(rq["id"], {}).get("n"), "arrived_before_any_tick": rq["arrived_before_any_tick"]})
    say("request_path_without_entity_to_ignore", trials=len(ctrl), rows=ctrl)
    # one request at a time, stepped one tick at a time while the server is paused otherwise
    goals = [(5, 0), (20, 0), (0, -35), (-50, 20), (100, 0), (0, 120), (-150, -60), (150, 100)]
    single = []
    for dx, dy in goals:
        g = (start[0] + dx, start[1] + dy)
        rq = _request(game, "p", g)
        t0 = rq["tick"]
        got = _await(game, [rq["id"]], 600)
        res = got.get(rq["id"])
        row = {"goal_offset": [dx, dy], "goal_tile": _goal_info(game, *g), "arrived_before_any_tick": rq["arrived_before_any_tick"],
               "answered": res is not None}
        if res:
            wp = res["wp"]
            row.update(n_waypoints=res["n"], event_tick_minus_request_tick=res["ev_tick"] - t0, handler_tick_minus_request_tick=res["h_tick"] - t0,
                       try_again_later=res["retry"], needs_destroy=res["destroy"], path_length=round(_path_len(wp), 1),
                       straight=round(math.hypot(dx, dy), 1))
        single.append(row)
    say("request_path_single", trials=len(single), rows=single)
    # a burst of 12 requests in one tick; every answer is keyed by the goal that was asked
    burst_goals = [(10, 10), (-10, 10), (30, -20), (-30, -20), (60, 5), (-60, 5), (5, 60), (5, -60), (80, 40), (-80, -40), (40, 90), (-40, 90)]
    by_id, t0 = {}, None
    for dx, dy in burst_goals:
        g = (start[0] + dx, start[1] + dy)
        rq = _request(game, "p", g)
        by_id[rq["id"]] = {"goal_offset": [dx, dy], "goal_tile": _goal_info(game, *g)}
        t0 = rq["tick"]
    got = _await(game, list(by_id), 600)
    burst = []
    for i, info in by_id.items():
        v = got.get(i)
        burst.append({**info, "answered": v is not None, "n": v["n"] if v else None, "arrival_offset": (v["h_tick"] - t0) if v else None,
                      "try_again_later": v["retry"] if v else None})
    burst.sort(key=lambda r: (r["arrival_offset"] is None, r["arrival_offset"]))
    nil_rows = [r for r in burst if r["n"] == -1]
    say("request_path_burst_of_12", trials=1, answered=sum(r["answered"] for r in burst), nil_answers=len(nil_rows),
        nil_answers_goal_tiles=[[r["goal_offset"], r["goal_tile"]["tile"], r["goal_tile"]["tile_blocks_character"]] for r in nil_rows], rows=burst)
    # follow a returned path by steering, compare the walked time with path length / measured speed
    follow = []
    for dx, dy in [(20, 0), (0, -35), (-50, 20), (100, 0)]:
        game.spawn("p", 0, 0)
        p0 = game.pos("p")
        rq = _request(game, "p", (p0[0] + dx, p0[1] + dy))
        res = _await(game, [rq["id"]], 600).get(rq["id"])
        if not res or res["n"] <= 0:
            follow.append({"goal_offset": [dx, dy], "path": None})
            continue
        wp = [tuple(w) for w in res["wp"]]
        length = _path_len(wp)
        jid = game.steer_job("p", wp[1:] or wp, max_ticks=3000)
        for _ in range(60):
            game.step(60)
            if game.job(jid).get("done"):
                break
        j = game.job(jid)
        follow.append({"goal_offset": [dx, dy], "n_waypoints": len(wp), "path_length": round(length, 1), "ticks": j.get("ticks"),
                       "why": j.get("why"), "walked": round(j.get("walked", 0), 1),
                       "ticks_over_path_length_over_measured_speed": round(j["ticks"] / (length / speed), 3) if j.get("ticks") else None})
    say("request_path_follow_by_steering", trials=len(follow), measured_speed=speed, rows=follow)
    game.kill("p")
    assert single and follow


# ------------------------------------------------------------------------------ 3. hand crafting while walking
def _pick_hand_recipe(gd: GameData):
    smelted = {p for r in gd.recipes.values() if "smelting" in r.categories for p in r.products}
    cands = [r for r in gd.recipes.values()
             if r.enabled and not r.hidden and r.categories == ("crafting",) and len(r.ingredients) == 1
             and next(iter(r.ingredients)) in smelted and not any(gd.items[i].is_fluid for i in list(r.ingredients) + list(r.products))]
    cands.sort(key=lambda r: (-r.time, r.name))
    return cands[0]


def test_probe_hand_craft_while_walking(game, gd):
    rec = _pick_hand_recipe(gd)
    ing, ing_n = next(iter(rec.ingredients.items()))
    prod, prod_n = next(iter(rec.products.items()))
    n = max(2, int(math.ceil(300 / (rec.time * 60))))
    rows = []
    for mode in ("still", "walking", "still", "walking", "still", "walking"):
        game.spawn("k", -30, 0)
        p0 = game.pos("k")
        r = game.J(f"""
            local c = storage.ch.k
            R.inserted = c.insert{{name = '{ing}', count = {int(ing_n * n)}}}
            R.started = c.begin_crafting{{count = {n}, recipe = '{rec.name}'}}
            R.queue = c.crafting_queue_size""")
        wj = game.watch_job("k", item=prod, craft=True, max_ticks=900)
        sj = game.steer_job("k", [(30.0, p0[1])], max_ticks=900) if mode == "walking" else None
        game.step(600)
        w = game.job(wj)
        p1 = game.pos("k")
        got = game.J(f"local c = storage.ch.k R.have = c.get_item_count('{prod}') R.queue = c.crafting_queue_size")
        rows.append({"mode": mode, "inserted": r["inserted"], "started": r["started"], "ticks_until_queue_empty": w.get("crafted"),
                     "expected_ticks": round(n * rec.time * 60), "product_count": got["have"], "expected_product": n * prod_n,
                     "queue_left": got["queue"], "moved": round(dist(p0, p1), 1), "steer_ticks": game.job(sj).get("ticks") if sj else None})
    say("hand_craft_while_walking", trials=len(rows), recipe=rec.name, crafts=n, seconds_per_craft=rec.time, rows=rows)
    game.kill("k")
    assert rows


# ------------------------------------------------------------------------------ 4. corpse
def test_probe_corpse_of_playerless_character(game, gd):
    rec = _pick_hand_recipe(gd)
    item_a = next(iter(rec.ingredients))
    item_b = next(iter(rec.products))
    loads = [("main + armor item", f"c.insert{{name='{item_a}', count=37}} c.insert{{name='{item_b}', count=11}}"),
             ("empty", "local _ = 0"),
             ("main + gun + ammo (not hidden, ammo that the gun takes)",
              "local g = first(prototypes.get_item_filtered{{filter='type', type='gun'}, {filter='hidden', invert=true, mode='and'}}) "
              "R.gun = c.insert{name = g, count = 1} R.gun_name = g "
              "local names = {} for n in pairs(prototypes.get_item_filtered{{filter='type', type='ammo'}, {filter='hidden', invert=true, mode='and'}}) do names[#names + 1] = n end "
              "table.sort(names) local ai = c.get_inventory(defines.inventory.character_ammo) "
              "for _, a in ipairs(names) do c.insert{name = a, count = 10} if not ai.is_empty() then R.ammo_name = a break else c.remove_item{name = a, count = 10} end end "
              f"c.insert{{name='{item_a}', count=5}}")]
    inv_code = ("R.main = contents(c.get_main_inventory()) R.armor = contents(c.get_inventory(defines.inventory.character_armor)) "
                "R.guns = contents(c.get_inventory(defines.inventory.character_guns)) R.ammo_inv = contents(c.get_inventory(defines.inventory.character_ammo))")
    rows = []
    for label, load in loads:
        game.spawn("d", 0, -20)
        game.lua("storage.died = {}")
        before = game.J(f"local c = storage.ch.d {load} {inv_code} R.p = pos(c) R.hp = c.health")
        died = game.J("local c = storage.ch.d R.result = c.die() R.valid_after = c.valid R.died_events = storage.died")
        corpse = game.J("""
            local list = s.find_entities_filtered{type = 'character-corpse', position = {0, -20}, radius = 6}
            R.n = #list
            if list[1] then
              local k = list[1] storage.targets.corpse = k
              R.name = k.name R.p = pos(k) R.tod = k.character_corpse_tick_of_death
              R.player_index = k.character_corpse_player_index
              local inv = k.get_inventory(defines.inventory.character_corpse)
              R.inv_size = inv and #inv or -1 R.contents = inv and contents(inv) or {}
            end""")
        game.step(60)
        still = game.J("local k = storage.targets.corpse R.still_valid = k and k.valid or false")
        game.spawn("d2", 1.5, -20)
        rec_res = game.J(f"""
            local c = storage.ch.d2 local k = storage.targets.corpse
            R.before_main = contents(c.get_main_inventory()) R.before_armor = contents(c.get_inventory(defines.inventory.character_armor))
            local ok, res = pcall(function() return c.mine_entity(k, true) end)
            R.ok = ok R.mine_result = ok and res or tostring(res)
            {inv_code} R.corpse_valid = k.valid""")
        rows.append({"load": label, "before_death": before, "die_returned": died["result"], "character_valid_after_die": died["valid_after"],
                     "on_entity_died_events": died["died_events"], "corpses_found": corpse["n"], "corpse": corpse,
                     "corpse_valid_60_ticks_later": still["still_valid"], "pickup_by_second_character_mine_entity": rec_res})
        game.kill("d2")
    say("corpse_of_playerless_character", trials=len(rows), rows=rows)
    assert rows


# ------------------------------------------------------------------------------ 5. mining
def _collect_targets(game, gd: GameData) -> dict:
    solid = sorted(n for n, r in gd.resources.items()
                   if r.category in gd.character["mining_categories"] and not r.infinite and r.required_fluid is None)
    names = ",".join(f"'{n}'" for n in solid)
    return game.J(f"""
        local solid = {{{names}}}
        local function near(list, n)
          table.sort(list, function(a, b) return a.position.x ^ 2 + a.position.y ^ 2 < b.position.x ^ 2 + b.position.y ^ 2 end)
          local out = {{}} for i = 1, math.min(n, #list) do out[#out + 1] = list[i] end return out
        end
        local trees = s.find_entities_filtered{{type = 'tree', position = {{0, 0}}, radius = 190}}
        local rocks = {{}}
        for _, e in pairs(s.find_entities_filtered{{type = 'simple-entity', position = {{0, 0}}, radius = 190}}) do
          if prototypes.entity[e.name].mineable_properties.minable then rocks[#rocks + 1] = e end
        end
        local ores = s.find_entities_filtered{{type = 'resource', name = solid, position = {{0, 0}}, radius = 60}}
        local rich = {{}} for _, e in pairs(ores) do if e.amount >= 300 then rich[#rich + 1] = e end end
        storage.targets.trees = near(trees, 40) storage.targets.rocks = near(rocks, 40) storage.targets.ores = near(rich, 40)
        R.counts = {{trees = #trees, rocks = #rocks, ores = #ores, rich_ores = #rich}}
        local function desc(list)
          local t = {{}}
          for i, e in ipairs(list) do
            local mp = prototypes.entity[e.name].mineable_properties
            local prods = {{}} for _, p in ipairs(mp.products or {{}}) do prods[#prods + 1] = {{p.name, p.amount, p.amount_min, p.amount_max, p.probability}} end
            t[i] = {{name = e.name, x = e.position.x, y = e.position.y, mining_time = mp.mining_time, products = prods, amount = amt(e)}}
          end
          return t
        end
        R.trees = desc(storage.targets.trees) R.rocks = desc(storage.targets.rocks) R.ores = desc(storage.targets.ores)
        """)


def _next_target(game, kind: str, i: int, near: bool) -> dict:
    """Put a character ('m') next to (near) or about 25 tiles from (far) target i of the list; return facts."""
    off = "1.6" if near else "25"
    return game.J(f"""
        local e = storage.targets.{kind}[{i + 1}]
        storage.targets.cur = e
        local old = storage.ch.m
        if old and old.valid then old.destroy() end
        local p = s.find_non_colliding_position(CH, {{e.position.x + {off}, e.position.y}}, 10, 0.1)
        local c = s.create_entity{{name = CH, position = p, force = FP}}
        storage.ch.m = c
        R.valid = e.valid R.name = e.name R.dist = math.sqrt((c.position.x - e.position.x) ^ 2 + (c.position.y - e.position.y) ^ 2)
        R.mining_time = prototypes.entity[e.name].mineable_properties.mining_time R.amount = amt(e)
        R.reach = c.can_reach_entity(e) R.main = contents(c.get_main_inventory())
        """)


def _first_product(entry: dict) -> str | None:
    p = (entry.get("products") or [None])[0]
    if p is None:
        return None
    return p[0] if isinstance(p, list) else p.get("1")


def _diff(a: dict, b: dict) -> dict:
    out = {}
    for k in set(a) | set(b):
        d = b.get(k, 0) - a.get(k, 0)
        if d:
            out[k] = d
    return out


def test_probe_mine_entity_and_mining_state(game, gd):
    tg = _collect_targets(game, gd)
    say("mining_targets_on_map", counts=tg["counts"], first_trees=tg["trees"][:3], first_rocks=tg["rocks"][:6], first_ores=tg["ores"][:2],
        character_mining_speed_dump=gd.character["mining_speed"])
    speed = gd.character["mining_speed"]
    # (a) mine_entity: instant? yield? reach?
    inst_rows = []
    plan = [("trees", 0, True), ("trees", 1, True), ("trees", 2, True), ("trees", 3, False), ("trees", 4, False),
            ("rocks", 0, True), ("rocks", 1, True), ("rocks", 2, True), ("rocks", 3, False),
            ("ores", 0, True), ("ores", 1, True), ("ores", 2, False)]
    for kind, i, near in plan:
        if i >= len(tg[kind]):
            continue
        f = _next_target(game, kind, i, near)
        t0 = game.tick()
        r = game.J("""
            local c = storage.ch.m local e = storage.targets.cur
            local tick0 = game.tick
            local ok, res = pcall(function() return c.mine_entity(e) end)
            R.ok = ok R.result = ok and res or tostring(res) R.tick_during_call = game.tick - tick0
            R.entity_valid_after = e.valid R.amount_after = amt(e)
            R.after = contents(c.get_main_inventory())""")
        inst_rows.append({"kind": kind, "name": f["name"], "near": near, "distance": round(f["dist"], 2), "can_reach_before": f["reach"],
                          "mining_time_proto": f["mining_time"], "mine_entity_returned": r["result"], "error": None if r["ok"] else r["result"],
                          "game_ticks_consumed_by_call": r["tick_during_call"], "entity_valid_after": r["entity_valid_after"],
                          "amount_before": f.get("amount"), "amount_after": r.get("amount_after"), "gained": _diff(f["main"], r["after"])})
        assert game.tick() == t0
    say("mine_entity", trials=len(inst_rows), rows=inst_rows)
    # (b) mining_state: three ways to select the target, per kind; time until the entity is gone
    ms_rows = []
    variants = [("no_selection", ""), ("selected=entity", "c.selected = e"), ("update_selected_entity", "c.update_selected_entity(e.position)"),
                ("selected=entity, state position far away", "c.selected = e")]
    base = {"trees": 10, "rocks": 5, "ores": 5}
    for kind in ("trees", "rocks", "ores"):
        for vi, (vname, vcode) in enumerate(variants):
            for rep in range(2 if kind != "rocks" else 1):
                i = base[kind] + vi * 2 + rep
                if i >= len(tg[kind]):
                    continue
                f = _next_target(game, kind, i, True)
                expected_ticks = f["mining_time"] / speed * 60
                cap = int(max(3 * expected_ticks, 240))
                wj = game.watch_job("m", ent="cur", item=_first_product(tg[kind][i]), max_ticks=cap)
                where = "e.position" if "far away" not in vname else "{x = e.position.x + 30, y = e.position.y + 30}"
                start = game.J(f"""
                    local c = storage.ch.m local e = storage.targets.cur
                    local ok1, err1 = pcall(function() {vcode or 'local _ = 0'} end)
                    local ok2, err2 = pcall(function() c.mining_state = {{mining = true, position = {where}}} end)
                    R.select_err = (not ok1) and tostring(err1) or nil R.state_err = (not ok2) and tostring(err2) or nil
                    R.state = c.mining_state R.selected = c.selected and c.selected.name or nil""")
                inv_before = game.J("local c = storage.ch.m R.main = contents(c.get_main_inventory())")["main"]
                game.step(cap)
                w = game.job(wj)
                end = game.J("""
                    local c = storage.ch.m local e = storage.targets.cur
                    R.main = contents(c.get_main_inventory()) R.valid = e.valid R.amount = amt(e)
                    R.progress = c.character_mining_progress R.state = c.mining_state
                    c.mining_state = {mining = false} c.selected = nil""")
                ms_rows.append({"kind": kind, "name": f["name"], "variant": vname, "expected_ticks": round(expected_ticks, 1),
                                "ticks_until_entity_gone": w.get("gone"), "ran_ticks": cap, "write_errors": [start.get("select_err"), start.get("state_err")],
                                "state_read_back": start.get("state"), "selected": start.get("selected"), "gained": _diff(inv_before, end.get("main", {})),
                                "amount_before": f.get("amount"), "amount_after": end.get("amount"), "progress_samples": w.get("prog", [])[:6],
                                "yield_log_tick_total": w.get("log")})
    say("mining_state", trials=len(ms_rows), rows=ms_rows,
        note="mining_state mines only the SELECTED entity and ignores its own position field (see the far-away variant)")
    # (c) selecting an entity that is out of reach: does anything get mined, what does the state do?
    far_rows = []
    for kind, i in (("trees", 20), ("trees", 21), ("trees", 22), ("rocks", 8), ("ores", 12)):
        if i >= len(tg[kind]):
            continue
        f = _next_target(game, kind, i, False)
        expected_ticks = f["mining_time"] / speed * 60
        cap = int(max(3 * expected_ticks, 240))
        wj = game.watch_job("m", ent="cur", item=_first_product(tg[kind][i]), max_ticks=cap)
        start = game.J("""
            local c = storage.ch.m local e = storage.targets.cur
            c.selected = e c.mining_state = {mining = true, position = e.position}
            R.selected_after_write = c.selected and c.selected.name or nil R.state_after_write = c.mining_state""")
        game.step(1)
        one = game.J("local c = storage.ch.m R.state = c.mining_state R.selected = c.selected and c.selected.name or nil")
        inv_before = game.J("local c = storage.ch.m R.main = contents(c.get_main_inventory())")["main"]
        game.step(cap)
        w = game.job(wj)
        end = game.J("local c = storage.ch.m local e = storage.targets.cur R.main = contents(c.get_main_inventory()) R.valid = e.valid "
                     "R.state = c.mining_state R.selected = c.selected and c.selected.name or nil c.mining_state = {mining = false} c.selected = nil")
        far_rows.append({"kind": kind, "name": f["name"], "distance": round(f["dist"], 1), "can_reach": f["reach"], "after_write": start,
                         "after_1_tick": one, "after_run": {"state": end.get("state"), "selected": end.get("selected")},
                         "entity_gone_at": w.get("gone"), "gained": _diff(inv_before, end.get("main", {}))})
    say("mining_state_selected_out_of_reach", trials=len(far_rows), rows=far_rows)
    game.kill("m")
    assert inst_rows or ms_rows


# ------------------------------------------------------------------------------ 6. can_reach_entity
def test_probe_can_reach_entity(game, gd):
    chest = game.chest
    scan = [0.5, 1.5, 2.5, 2.8, 3.5, 5, 8, 9.5, 10, 10.25, 10.5, 12, 20, 40]
    info = game.J(f"""
        local e = s.create_entity{{name = '{chest}', position = s.find_non_colliding_position('{chest}', {{0, 12}}, 10, 1), force = FP}}
        storage.targets.chest = e
        local p = s.find_non_colliding_position(CH, {{0, 0}}, 10, 0.1)
        local c = s.create_entity{{name = CH, position = p, force = FP}} storage.ch.r = c
        R.chest = e.name R.chest_pos = pos(e)
        R.reach_distance = c.reach_distance R.build_distance = c.build_distance R.resource_reach_distance = c.resource_reach_distance
        R.item_pickup_distance = c.item_pickup_distance R.loot_pickup_distance = c.loot_pickup_distance""")
    cx, cy = info["chest_pos"]["x"], info["chest_pos"]["y"]
    rows = []
    for d in scan:
        r = game.J(f"""
            local c = storage.ch.r local e = storage.targets.chest
            local moved = c.teleport({{{cx + d}, {cy}}})
            R.teleported = moved R.dist = math.sqrt((c.position.x - e.position.x) ^ 2 + (c.position.y - e.position.y) ^ 2)
            R.reach = c.can_reach_entity(e)""")
        rows.append({"asked_distance": d, "actual_distance": round(r["dist"], 3), "teleported": r["teleported"], "can_reach": r["reach"]})
    say("can_reach_entity_chest", trials=len(rows), chest_prototype=chest, reach_properties=info, dump_reach=gd.character["reach_distance"],
        dump_resource_reach=gd.character["reach_resource_distance"], rows=rows)
    tg = _collect_targets(game, gd)
    picks = []
    for kind in ("trees", "rocks", "ores"):
        seen: set[str] = set()
        for i, e in enumerate(tg[kind]):
            if e["name"] not in seen and len(seen) < 3:
                seen.add(e["name"])
                picks.append((kind, i))
    res_rows = []
    for kind, i in picks:
        for d in (1.0, 2.0, 2.5, 2.6, 2.7, 2.8, 3.0, 3.2, 3.5, 4.0, 5.0, 9.0, 11.0):
            r = game.J(f"""
                local c = storage.ch.r local e = storage.targets.{kind}[{i + 1}]
                local want = {{e.position.x + {d}, e.position.y}}
                local moved = c.teleport(want)
                if not moved then
                  local p = s.find_non_colliding_position(CH, want, 1.0, 0.05)
                  moved = p and c.teleport(p) or false
                end
                R.name = e.name R.teleported = moved R.dist = math.sqrt((c.position.x - e.position.x) ^ 2 + (c.position.y - e.position.y) ^ 2)
                R.reach = c.can_reach_entity(e)""")
            res_rows.append({"kind": kind, "name": r["name"], "asked_distance": d, "actual_distance": round(r["dist"], 3),
                             "usable": bool(r["teleported"]) and abs(r["dist"] - d) < 0.05, "can_reach": r["reach"]})
    bounds = {}
    for name in sorted({r["name"] for r in res_rows}):
        ok = [r for r in res_rows if r["name"] == name and r["usable"]]
        yes = [r["actual_distance"] for r in ok if r["can_reach"]]
        no = [r["actual_distance"] for r in ok if not r["can_reach"]]
        bounds[name] = {"farthest_reachable": max(yes) if yes else None, "nearest_not_reachable": min(no) if no else None,
                        "usable_rows": len(ok), "dropped_rows": sum(1 for r in res_rows if r["name"] == name) - len(ok)}
    say("can_reach_entity_resources", trials=len(res_rows), bounds=bounds, rows=[r for r in res_rows if r["usable"]],
        dropped_rows=[r for r in res_rows if not r["usable"]])
    game.lua("local e = storage.targets.chest if e and e.valid then e.destroy() end")
    game.kill("r")
    assert rows


# ------------------------------------------------------------------------------ 7. a character with a player?
def test_probe_character_with_player(game, gd):
    r = game.J("""
        R.players = #game.players R.connected = #game.connected_players R.get_player_1 = (game.get_player(1) ~= nil)
        R.create_player_member = pcall(function() local f = game.create_player end)
        local c = s.create_entity{name = CH, position = s.find_non_colliding_position(CH, {0, 0}, 20, 0.1), force = FP}
        R.char_player = (c.player ~= nil) R.char_associated_player = (c.associated_player ~= nil)
        local ok, err = pcall(function() c.associated_player = 1 end)
        R.assign_player_1_ok = ok R.assign_player_1_err = (not ok) and tostring(err) or nil
        local ok2, err2 = pcall(function() return game.players[1].create_character() end)
        R.create_character_via_players_1_ok = ok2 R.create_character_err = tostring(err2)
        c.destroy()""")
    say("character_with_player", trials=1,
        note="not closed: a script cannot make a player; a save that already contains an offline player, or a connecting client, was not probed", **r)
    assert r


# ------------------------------------------------------------------------------ 8. repair_state as a control
def test_probe_repair_state(game, gd):
    chest = game.chest
    rows = []
    for variant in ("repair_state only", "repair_state + selected", "repair_state only", "repair_state + selected",
                    "repair_state + pack in cursor_stack", "repair_state + pack in cursor_stack + selected"):
        sel = "local _ = 0"
        if "cursor_stack" in variant:
            sel = ("local okc, rc = pcall(function() return c.cursor_stack.set_stack{name = pack, count = 1} end) "
                   "R.cursor_set = okc and rc or tostring(rc) R.cursor_valid_for_read = c.cursor_stack.valid_for_read ")
        if "selected" in variant:
            sel += " c.selected = e"
        r = game.J(f"""
            local old = storage.ch.f
            if old and old.valid then old.destroy() end
            local c = s.create_entity{{name = CH, position = s.find_non_colliding_position(CH, {{0, -40}}, 20, 0.1), force = FP}}
            storage.ch.f = c
            local e = s.create_entity{{name = '{chest}', position = s.find_non_colliding_position('{chest}', {{c.position.x + 2, c.position.y}}, 10, 1), force = FP}}
            storage.targets.dmg = e
            local pack = first(prototypes.get_item_filtered{{{{filter = 'type', type = 'repair-tool'}}}})
            R.pack = pack R.inserted = c.insert{{name = pack, count = 2}}
            R.hp0 = e.health R.max_hp = e.max_health
            R.damage_done = e.damage(e.max_health * 0.5, FE) R.hp_damaged = e.health
            R.cursor_stack_is_nil = (c.cursor_stack == nil)
            {sel}
            local ok, err = pcall(function() c.repair_state = {{position = e.position, repairing = true}} end)
            R.write_ok = ok R.write_err = (not ok) and tostring(err) or nil R.state = c.repair_state
            R.packs_before = c.get_item_count(pack)""")
        game.step(300)
        a = game.J("local c = storage.ch.f local e = storage.targets.dmg R.hp = e.health "
                   "R.packs = c.get_item_count(first(prototypes.get_item_filtered{{filter = 'type', type = 'repair-tool'}}))")
        rows.append({"variant": variant, "pack": r["pack"], "chest_prototype": chest, "cursor_stack_is_nil": r["cursor_stack_is_nil"],
                     "max_hp": r["max_hp"], "hp_after_damage": r["hp_damaged"], "write_error": r.get("write_err"),
                     "state_read_back": r["state"], "hp_after_300_ticks": a["hp"], "health_gained": round(a["hp"] - r["hp_damaged"], 3),
                     "packs_before": r["packs_before"], "packs_after": a["packs"], "cursor_set": r.get("cursor_set"),
                     "cursor_valid_for_read": r.get("cursor_valid_for_read")})
        game.lua("local e = storage.targets.dmg if e and e.valid then e.destroy() end")
    say("repair_state_control", trials=len(rows), rows=rows)
    game.kill("f")
    assert rows


# ------------------------------------------------------------------------------ A. walking into obstacles
def _obstacle_catalogue(game) -> dict:
    return game.J("""
        local function isolated(e)
          return s.count_entities_filtered{position = e.position, radius = 7, type = {'tree', 'simple-entity'}} == 1
        end
        local function gather(types, minable_only)
          local all = s.find_entities_filtered{position = {0, 0}, radius = 190, type = types}
          table.sort(all, function(a, b) return a.position.x ^ 2 + a.position.y ^ 2 < b.position.x ^ 2 + b.position.y ^ 2 end)
          local by, seen = {}, 0
          for _, e in ipairs(all) do
            seen = seen + 1
            if seen > 2500 then break end
            local ok = (not minable_only) or prototypes.entity[e.name].mineable_properties.minable
            if ok and e.position.x ^ 2 + e.position.y ^ 2 > 100 and isolated(e) then
              local t = by[e.name] or {box = prototypes.entity[e.name].collision_box, list = {}}
              by[e.name] = t
              if #t.list < 8 then t.list[#t.list + 1] = {e.position.x, e.position.y} end
            end
          end
          return by
        end
        R.trees = gather('tree', false) R.rocks = gather('simple-entity', true)
        local water = s.find_tiles_filtered{area = {{-190, -190}, {190, 190}}, collision_mask = 'player', limit = 6000}
        table.sort(water, function(a, b) return a.position.x ^ 2 + a.position.y ^ 2 < b.position.x ^ 2 + b.position.y ^ 2 end)
        local picked = {}
        for _, t in ipairs(water) do
          local ok = true
          for _, q in ipairs(picked) do if (q[1] - t.position.x) ^ 2 + (q[2] - t.position.y) ^ 2 < 36 then ok = false break end end
          if ok then picked[#picked + 1] = {t.position.x, t.position.y} end
          if #picked >= 80 then break end
        end
        R.water = picked R.n_water_tiles = #water
        """)


def _walk_trial(game: Game, ox: float, oy: float, d: str, run_ticks: int = 100, start_dist: float = 6.0, check_water_corridor: bool = True,
                lateral_start: float = 0.0) -> dict | None:
    dx, dy = CARDINAL[d]
    game.jobs += 1
    jid = game.jobs
    r = game.J(f"""
        local old = storage.ch.o
        if old and old.valid then old.destroy() end
        local want = {{{ox - dx * start_dist - dy * lateral_start}, {oy - dy * start_dist + dx * lateral_start}}}
        local water_in_corridor = false
        for k = 1, {int(start_dist)} do
          if s.get_tile({ox} - ({dx}) * k, {oy} - ({dy}) * k).collides_with('player') then water_in_corridor = true end
        end
        local p = s.find_non_colliding_position(CH, want, 0.6, 0.05)
        if (not p) or ({str(check_water_corridor).lower()} and water_in_corridor) then
          R.skipped = true
        else
          local c = s.create_entity{{name = CH, position = p, force = FP}}
          storage.ch.o = c
          c.walking_state = {{walking = true, direction = defines.direction.{d}}}
          storage.jobs[{jid}] = {{kind = 'track', ch = 'o', t0 = game.tick, max = {run_ticks}, lx = p.x, ly = p.y, run = 0, maxstall = 0, total = 0}}
          R.start = {{x = p.x, y = p.y}}
        end""")
    if r.get("skipped"):
        return None
    game.step(run_ticks)
    j = game.job(jid)
    end = game.J("local c = storage.ch.o R.x = c.position.x R.y = c.position.y R.walking = c.walking_state.walking")
    fx, fy = end["x"], end["y"]
    along = (fx - ox) * dx + (fy - oy) * dy
    lateral = abs(-(fx - ox) * dy + (fy - oy) * dx)
    final_run = j.get("run", 0)
    passed = along > 0.5
    return {"dir": d, "start": [round(r["start"]["x"], 2), round(r["start"]["y"], 2)], "final": [round(fx, 2), round(fy, 2)],
            "along_axis_past_center": round(along, 2), "lateral_offset": round(lateral, 2), "walked_total": round(j.get("total", 0), 2),
            "walking_state_still_true": end["walking"], "max_stall_ticks": j.get("maxstall"), "final_stall_run_ticks": final_run,
            "stall_run_started_at_tick": j.get("run_start"),
            "start_lateral_offset": lateral_start,
            "outcome": "blocked" if final_run >= 20 else ("passed" if passed else "other")}


def test_probe_walking_into_obstacles(game, gd):
    cat = _obstacle_catalogue(game)
    types: list[tuple[str, list[tuple[float, float]]]] = []
    for group in ("trees", "rocks"):
        catg = cat.get(group) if isinstance(cat.get(group), dict) else {}
        ranked = sorted(catg.items(), key=lambda kv: -len(kv[1]["list"]))[:3]
        for name, t in ranked:
            box = t["box"]
            types.append((f"{group[:-1]}:{name}", [tuple(p) for p in t["list"]]))
    # a placed container, in the open start area
    chest_pos = game.J(f"""
        local out = {{}}
        for i, w in ipairs{{{{22.5, 25.5}}, {{-27.5, 20.5}}, {{25.5, -22.5}}}} do
          local e = s.create_entity{{name = '{game.chest}', position = w, force = FP}}
          if e then out[#out + 1] = {{e.position.x, e.position.y}} end
        end
        R.p = out""")["p"]
    types.append((f"entity:{game.chest}", [tuple(p) for p in chest_pos]))
    water = [tuple(p) for p in cat["water"]]
    types.append(("water edge", [(x + 0.5, y + 0.5) for x, y in water]))
    types.append(("no obstacle (control)", [(12.5, 0.5), (-12.5, 5.5), (5.5, 12.5), (5.5, -12.5)]))
    dirs = ["east", "south", "west", "north"]
    rows, summary = [], {}
    for label, points in types:
        done: list[dict] = []
        attempt = 0
        lateral_cycle = [0.0, 0.15, -0.15, 0.3, -0.3, 0.45, -0.45, 0.6, -0.6, 0.8, -0.8]
        while len(done) < 12 and attempt < 150 and points:
            ox, oy = points[attempt % len(points)]
            d = dirs[(attempt + attempt // len(points)) % 4]
            lat = lateral_cycle[(attempt * 5 + attempt // len(points)) % len(lateral_cycle)]
            attempt += 1
            res = _walk_trial(game, ox, oy, d, check_water_corridor=(label != "no obstacle (control)"), lateral_start=lat)
            if res:
                res.update(type=label, obstacle=[ox, oy])
                done.append(res)
        rows += done
        outcomes = [r["outcome"] for r in done]
        non_blocked = [r["max_stall_ticks"] for r in done if r["outcome"] != "blocked"]
        blocked = [r for r in done if r["outcome"] == "blocked"]
        summary[label] = {"trials": len(done), "passed_or_slid_around": outcomes.count("passed"), "blocked": outcomes.count("blocked"),
                          "other": outcomes.count("other"), "blocked_but_walking_state_true": sum(1 for r in blocked if r["walking_state_still_true"]),
                          "max_stall_among_not_blocked": max(non_blocked) if non_blocked else None,
                          "blocked_stall_run_starts_at_ticks": sorted(r["stall_run_started_at_tick"] for r in blocked if r["stall_run_started_at_tick"] is not None)}
    say("walking_into_obstacles", run_ticks=100, start_distance=6.0, summary=summary, rows=rows,
        note="stuck detector: position change under 0.01 tile for N consecutive ticks while walking_state is true; "
             "N must exceed max_stall_among_not_blocked and is reached at stall_run_started_at_tick + N")
    game.lua("local old = storage.ch.o if old and old.valid then old.destroy() end "
             f"for _, e in pairs(s.find_entities_filtered{{name = '{game.chest}', force = FP}}) do e.destroy() end")
    assert rows


# ------------------------------------------------------------------------------ B. dense forest along a request_path path
def _forest(game: Game, label: str, n_pairs: int = 6) -> None:
    speed = _walk_speed(game)
    samples = game.J("""
        local out = {}
        for x = -180, 180, 12 do for y = -180, 180, 12 do
          local n = s.count_entities_filtered{position = {x, y}, radius = 9, type = 'tree'}
          if n >= 15 then out[#out + 1] = {x, y, n} end
        end end
        table.sort(out, function(a, b) return a[3] > b[3] end)
        R.s = out""").get("s", [])[:60]
    pairs_: list[tuple[list, list]] = []
    used: list[list] = []
    for a in samples:
        if len(pairs_) >= n_pairs:
            break
        if any(dist(a, u) < 40 for u in used):
            continue
        goal = next((b for b in samples if 40 <= dist(a, b) <= 110), None)
        if goal:
            pairs_.append((a, goal))
            used.append(a)
            used.append(goal)
    rows = []
    for a, b in pairs_:
        s0 = game.J(f"local p = s.find_non_colliding_position(CH, {{{a[0]}, {a[1]}}}, 8, 0.1) R.x = p and p.x R.y = p and p.y")
        g0 = game.J(f"local p = s.find_non_colliding_position(CH, {{{b[0]}, {b[1]}}}, 8, 0.1) R.x = p and p.x R.y = p and p.y")
        if "x" not in s0 or "x" not in g0:
            rows.append({"start_sample": a, "goal_sample": b, "skipped": "no free start or goal"})
            continue
        game.spawn("f", s0["x"], s0["y"], 1)
        rq = _request(game, "f", (g0["x"], g0["y"]))
        res = _await(game, [rq["id"]], 900).get(rq["id"])
        row = {"start_sample_trees_within_9": a[2], "goal_sample_trees_within_9": b[2], "straight": round(dist((s0["x"], s0["y"]), (g0["x"], g0["y"])), 1)}
        if not res or res["n"] <= 0:
            row.update(path=None, answered=res is not None, try_again_later=res["retry"] if res else None)
            rows.append(row)
            continue
        wp = [tuple(w) for w in res["wp"]]
        length = _path_len(wp)
        near = game.J(f"local wp = storage.paths[{rq['id']}].wp local n = 0 "
                      "for _, w in ipairs(wp) do if s.count_entities_filtered{position = {w[1], w[2]}, radius = 0.5, type = 'tree'} > 0 then n = n + 1 end end R.n = n")["n"]
        jid = game.steer_job("f", wp[1:] or wp, max_ticks=int(3 * length / speed) + 300)
        for _ in range(80):
            game.step(60)
            if game.job(jid).get("done"):
                break
        j = game.job(jid)
        final = game.pos("f")
        row.update(n_waypoints=len(wp), path_length=round(length, 1), waypoints_with_a_tree_within_0_5=near, needs_destroy=res["destroy"],
                   follow_ticks=j.get("ticks"), follow_outcome=j.get("why") or "arrived", walked=round(j.get("walked", 0), 1),
                   max_stall_ticks=j.get("maxstall"), end_distance_to_goal=round(dist(final, (g0["x"], g0["y"])), 2),
                   ticks_over_path_length_over_measured_speed=round(j["ticks"] / (length / speed), 3) if j.get("ticks") else None)
        rows.append(row)
    say(f"forest_path_{label}", trials=len(rows), forest_samples_found=len(samples), measured_speed=speed, rows=rows)
    game.kill("f")
    assert rows or not samples


def test_probe_forest_path_seed_a(game, gd):
    _forest(game, f"seed{SEED}")


def test_probe_forest_path_seed_b(game2, gd):
    _forest(game2, f"seed{SEED2}")


# ------------------------------------------------------------------------------ C. goals on water
def _water_goals(game: Game, label: str, n_goals: int = 12) -> None:
    water = game.J("""
        local w = s.find_tiles_filtered{area = {{-150, -150}, {150, 150}}, collision_mask = 'player', limit = 8000}
        table.sort(w, function(a, b) return a.position.x ^ 2 + a.position.y ^ 2 < b.position.x ^ 2 + b.position.y ^ 2 end)
        local out = {}
        for _, t in ipairs(w) do
          local ok = true
          for _, q in ipairs(out) do if (q[1] - t.position.x) ^ 2 + (q[2] - t.position.y) ^ 2 < 100 then ok = false break end end
          if ok then out[#out + 1] = {t.position.x + 0.5, t.position.y + 0.5} end
          if #out >= 40 then break end
        end
        R.w = out R.n = #w""")
    goals = water.get("w", [])
    picked = goals[::max(1, len(goals) // n_goals)][:n_goals]
    rows = []
    game.spawn("c", 0, 0)
    for gx, gy in picked:
        info = _goal_info(game, gx, gy)
        rq = _request(game, "c", (gx, gy))
        direct = _await(game, [rq["id"]], 900).get(rq["id"])
        row = {"goal": [gx, gy], "goal_tile": info, "direct_n": direct["n"] if direct else None,
               "direct_try_again_later": direct["retry"] if direct else None}
        radii = {}
        needed = None
        for r in (1, 2, 4, 8, 16, 32, 64):
            snap = game.J(f"local p = s.find_non_colliding_position(CH, {{{gx}, {gy}}}, {r}, 0.5) R.x = p and p.x R.y = p and p.y")
            if "x" in snap:
                rq2 = _request(game, "c", (snap["x"], snap["y"]))
                got = _await(game, [rq2["id"]], 900).get(rq2["id"])
                radii[r] = {"snapped_distance": round(dist((gx, gy), (snap["x"], snap["y"])), 2), "n": got["n"] if got else None,
                            "try_again_later": got["retry"] if got else None}
                needed = r
                break
            radii[r] = None
        row.update(smallest_snap_radius_with_a_position=needed, snap_by_radius=radii)
        param = {}
        for rad in (2, 5, 10):
            rq3 = _request(game, "c", (gx, gy), extra=f"radius = {rad},")
            got = _await(game, [rq3["id"]], 900).get(rq3["id"])
            param[rad] = got["n"] if got else None
        row["direct_with_request_path_radius_param_n"] = param
        rows.append(row)
    snapped_ok = [r for r in rows if any(v and v["n"] and v["n"] > 0 for v in r["snap_by_radius"].values())]
    say(f"water_goal_{label}", trials=len(rows), water_tiles_in_area=water.get("n", 0), direct_nil=sum(1 for r in rows if r["direct_n"] == -1),
        snapped_goal_gave_a_path=len(snapped_ok), radii_needed=sorted({r["smallest_snap_radius_with_a_position"] for r in rows if r["smallest_snap_radius_with_a_position"]}),
        rows=rows)
    game.kill("c")
    assert rows or not goals


def test_probe_water_goal_seed_a(game, gd):
    _water_goals(game, f"seed{SEED}")


def test_probe_water_goal_seed_b(game2, gd):
    _water_goals(game2, f"seed{SEED2}")


# ------------------------------------------------------------------------------ the table
def test_probe_zz_results_written(game):
    """Print every result once more as one JSON block, and write it to $FACTORIO_RL_PROBE_OUT when that is set."""
    assert RESULTS, "no probe ran"
    text = json.dumps(RESULTS, indent=1, sort_keys=True, default=str)
    print("PROBE_RESULTS_JSON_BEGIN\n" + text + "\nPROBE_RESULTS_JSON_END")
    out = os.environ.get("FACTORIO_RL_PROBE_OUT")
    if out:
        Path(out).write_text(text, encoding="utf-8")
