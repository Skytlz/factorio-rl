-- The real builder (docs/SCRIPTED_EXECUTOR.md slice E3, docs/EXECUTOR.md section 15): a furnace-cell job that the character really walks, mines,
-- and places, from a plan that Python made with the solvers (factorio_rl/exec_builder.py: the cell solver on a grid read by `macro_world`,
-- the trip solver on the same grid).  Opt-in: `cfg.builder` (a table) turns it on; with it off none of this runs and the R1 job of
-- macro_skill.lua is the job.
--
--   macro_builder_prepare {kind, items}   what Python needs before it plans: the planner's cell site (the hint), the character's position,
--                                          the stock of the bill's items, the stockpile's home.
--   macro_builder_plan    {kind, plan | fail}   the plan of the next BUILD of `kind` (valid for the tick it was made in)
--   BUILD of the kind (macro.lua do_build) -> builder.begin: takes the plan's bill from the stockpile, commits the planner's block, starts the job.
--
-- The job's timeline is the plan's steps, run one at a time by an on_tick handler that is registered only while a job is in its `exec` phase:
--   walk   the character follows the plan's polyline by setting `walking_state` every tick (8 compass directions: the game's own movement; E0
--          probe, docs/EXECUTOR.md), no teleport; a character that does not move for `stall_ticks` is stuck and the job fails with the place,
--   mine   `selected` + `mining_state` on the tree or rock until the game removes it (its mining time at the character's mining speed, its
--          yield into the character's inventory: the game's own mining; E0 probe),
--   place  a placement is checked when its step begins (build reach from the character's position, `can_place_entity`) and made when the
--          step's `place_ticks` have passed; the game refusing it, or the character being out of reach, ends the job `failed` with the reason,
--   take / give / wait   time only: the stockpile is the character's own inventory (inventory_bonus), so nothing moves.
-- Every step records its planned and its actual ticks; the job record carries them per phase (walk, clear, place, other).
-- What stays virtual: the stockpile (the 20 000 slot inventory is the store; a `take` and a `give` only cost their ticks), the daemon that
-- fills the cell's input chest and empties its output chest (depot_hauling) and fuels the furnace (fuel), the planner's lattice (the cell's
-- block and the other sites), the flat builds of every other kind, the character's invulnerability.
local plan = require("scripts.macro_plan")
local bridge = require("scripts.bridge")
local skill = require("scripts.macro_skill")
local world = require("scripts.macro_world")

local builder = { hooks = {} }

local floor, ceil, max, min, sqrt, atan2 = math.floor, math.ceil, math.max, math.min, math.sqrt, math.atan2
local D = defines.direction
local DIRS = { D.north, D.east, D.south, D.west }
local COMPASS = { "east", "southeast", "south", "southwest", "west", "northwest", "north", "northeast" }
local PHASES = { "walk", "clear", "place", "other" }
local DEFAULTS = {
  tol_mid = 0.45,      -- a waypoint of the path is reached within this many tiles
  tol_end = 0.2,       -- the end of a walk
  stall_ticks = 90,    -- ticks without moving that make the character "stuck"
  walk_slack = 3.0, walk_slack_ticks = 240,   -- a walk may take this many times its planned ticks plus this many
  mine_slack = 4.0, mine_slack_ticks = 300,
  displaced = 0.5,     -- a move of the character by more than this many tiles in one tick, in ANY phase, is a teleport (it runs 0.15 tiles per tick)
  fault_tick = 0,      -- a test hook: when > 0 the job raises a Lua error this many ticks after it began (on_tick's xpcall must end the job, not the server)
  side_tries = 2,      -- steps aside when the character stands where a placement goes
  unstick_tries = 4, unstick_max = 12, unstick_radius = 2.5,  -- a stalled walk mines the tree or rock in its way (per walk, per job, how near)
  reactive_max = 12,   -- trees and rocks mined because the game said they stand where an entity goes (not in the plan), per job
  adjust_ticks = 60,   -- an adjust walk (a step of under two tiles) is given up after this many ticks
  adjust_max = 3.0,    -- a placement this far beyond the reach gets a short walk of its own instead of failing the job
}

local function dist(ax, ay, bx, by) return sqrt((ax - bx) ^ 2 + (ay - by) ^ 2) end

local function state()
  local S = storage.macro
  if not S then error("macro: no episode - call the 'macro_reset' op first") end
  return S
end

--- Called by macro.reset after skill.setup: is the real builder armed for this game?
function builder.setup(S)
  S.builder, S.builder_plan, S.builder_kinds, S.measuring = nil, nil, nil, nil
  local B = S.cfg.builder
  if type(B) ~= "table" or not next(S.job_kinds) then return end
  local b = {}
  for k, v in pairs(DEFAULTS) do b[k] = v end
  for k, v in pairs(B) do
    if DEFAULTS[k] ~= nil then b[k] = v end
  end
  b.bills = B.bills or {} -- the spec's bill of each job kind (factorio_rl/spec.py kind_bill): the machine, its inserters and chests
  -- release (BuilderConfig.release, docs/EXECUTOR.md 15.11): the builder is free at the job's last placement and the cell's first crafts are measured
  -- while it works on (S.measuring); off, the builder waits through the window as before
  b.release = B.release == true
  b.masked = B.masked == true -- MacroSpec(builder_jobs=True, builder_kinds=True): the observation reports the builder kinds' cell sites
  local cp = S.char.position
  b.home = { cp.x, cp.y } -- the stockpile's place: where the character stands at the start of the game
  b.reach = prototypes.entity["character"].build_distance
  S.builder = b
  S.job_stats.flat_why = {}
  S.measuring = {}
  -- MacroSpec(builder_kinds=True) (docs/EXECUTOR.md 15.9 step 2): the kinds beyond the R1 job kinds whose BUILD the builder walks.  Python decides
  -- them (factorio_rl/exec_builder.py builder_kind_names: the kinds the cell solver lays out with solid items only) and sends them here; each gets a
  -- lattice class of its own per machine footprint (K.builder_cell_cls / K.builder_cell_key), so K.cell_key and the R1 classes stay what they were
  if type(B.kinds) == "table" and #B.kinds > 0 then
    S.builder_kinds = {}
    for _, name in ipairs(B.kinds) do
      local k = S.kind_index[name]
      local K = k and S.kinds[k]
      if K and not S.job_kinds[name] then
        local pr = prototypes.entity[K.machine]
        local cls = plan.cell_class(S.P, "cell:" .. pr.tile_width .. "x" .. pr.tile_height)
        K.builder_cell_cls, K.builder_cell_key = cls, cls.key .. ":cell"
        S.builder_kinds[name] = true
      end
    end
  end
end

--- Is `K` a kind whose BUILD the real builder walks (an R1 job kind, or a builder kind)?
local function builder_job(S, K)
  return K ~= nil and (S.job_kinds[K.name] or (S.builder_kinds ~= nil and S.builder_kinds[K.name] == true))
end

--- Is a builder job in its exec phase (the character is walking, mining or placing for it)?  Nothing else may move the character then.
function builder.walking(S)
  local J = S.job
  return S.builder ~= nil and J ~= nil and J.ex ~= nil and J.phase == "exec"
end

--- Is the spec's bill of kind `K` (the machine, the inserters, the chests) in stock?  (the plan may need more: poles)
function builder.bill_in_stock(S, K)
  local bill = S.builder and S.builder.bills[K.name]
  if not bill then return false end
  for name, n in pairs(bill) do
    if S.inv.get_item_count(name) < n then return false end
  end
  return true
end

-- ------------------------------------------------------------------ walking and mining primitives
local function stop_all(c)
  if c and c.valid then
    c.walking_state = { walking = false, direction = c.walking_state.direction }
    c.mining_state = { mining = false }
    c.selected = nil
  end
end

local function steer(c, dx, dy)
  local k = floor(atan2(dy, dx) / (math.pi / 4) + 0.5) % 8
  c.walking_state = { walking = true, direction = defines.direction[COMPASS[k + 1]] }
end

-- ------------------------------------------------------------------ ending the job
local function account(J, st)
  if st.acct then return 0 end
  st.acct = true
  local n = game.tick - st.t0
  local ph = st.ph or "other"
  J.actual[ph] = (J.actual[ph] or 0) + n
  if st.k == "walk" then
    J.walk_ticks = J.walk_ticks + n
    if st.home then J.home_ticks = (J.home_ticks or 0) + n end
  end
  return n
end

local function fail(S, J, reason)
  local c = S.char
  stop_all(c)
  J.t_builder_end = game.tick
  if J.ex and J.ex.cur then account(J, J.ex.cur) end
  skill.finish(S, J, "failed", reason)
end

--- Called by skill.finish for every job: the walker stops, the blocks that only this job reserved are free again unless the cell stands.
skill.hooks.cleanup = function(S, J)
  if not J.ex then return end
  if S.job == J or S.job == nil then stop_all(S.char) end -- a released job's window can end while the next job walks
  if J.m == nil then
    local P = S.P
    for _, key in ipairs(J.reserved or {}) do
      local blk = P.blocks[key]
      if blk and blk.t == "e3" then P.blocks[key] = nil end
    end
    P.version = P.version + 1
  end
end

--- Called by skill.finish: what the job record carries beyond the format (planned against actual ticks per phase).
skill.hooks.record = function(S, J)
  if not J.ex then return nil end
  local out = { executor = "e3", planned = J.planned, actual = J.actual, counts = J.nsteps, steplog = J.steplog,
                builder_ticks = (J.t_builder_end or game.tick) - J.t0, return_walk_ticks = J.home_ticks or 0,
                lab_samples = J.lab_n,
                walk_straight_tiles = J.planned and J.planned.walk_straight_tiles or 0, stuck = J.stuck, steps_done = J.ex.i - (J.ex.cur and 1 or 0),
                steps_planned = #J.ex.steps, side_steps = J.side_steps or 0, adjust_steps = J.adjust_steps or 0, unstuck = J.unstuck or 0, unstuck_log = J.unstuck_log, stuck_near = J.stuck_near, reactive = J.reactive or 0, adjust_timeouts = J.adjust_timeouts or 0 }
  if S.builder and S.builder.release then -- (only with BuilderConfig.release: the records of every other game stay what they were)
    out.released = J.released == true
    out.window_ticks = J.t_measure and (game.tick - J.t_measure) or 0
  end
  return out
end

--- Called by skill.busy_seconds for a builder job: ticks until the builder is free (exact at the begin: the plan's ticks plus the window).
skill.hooks.busy = function(S, J)
  if not J.ex then return nil end
  if J.phase == "exec" then
    local ex = J.ex
    local credit = 0
    if ex.cur then credit = min(ex.cur.ticks or 0, game.tick - (ex.cur.t0 or game.tick)) end
    return max(0, ex.left - credit) + ((S.builder and S.builder.release) and 0 or S.cfg.measure_ticks)
  end
  return max(0, J.due - game.tick)
end

-- ------------------------------------------------------------------ the steps
local init_step, step_tick

local function pole_registered(S, e)
  -- a pole of the job joins the planner's network: a lattice node when it stands on one, else an off-lattice pole (healed like the others)
  local P = S.P
  local x, y = floor(e.position.x), floor(e.position.y)
  local rx, ry = x - P.ox, y - P.oy - 3
  if rx % plan.PITCH == 0 and ry % plan.PITCH == 0 then
    local i, j = floor(rx / plan.PITCH), floor(ry / plan.PITCH)
    local key = plan.nkey(i, j)
    if not P.poles[key] then
      P.poles[key] = e
      P.pole_list[#P.pole_list + 1] = { i, j }
      P.n_poles = P.n_poles + 1
      P.unit_node[e.unit_number] = { i = i, j = j }
      P.node_ok[key] = false
    end
  else
    P.extra[#P.extra + 1] = { x = x, y = y, e = e }
    P.unit_node[e.unit_number] = { x = x, y = y }
  end
  if not (P.any_pole and P.any_pole.valid) then P.any_pole = e end
  P.version = P.version + 1
end

--- A part of the cell stands: it joins the machine's record (or waits for the machine).
local function attach(S, J, e, role)
  J.role = J.role or {}
  J.role[e.unit_number] = role
  local m = J.m
  if not m then
    J.pending[#J.pending + 1] = e
    return
  end
  local c = m.cell
  c.parts[#c.parts + 1] = e
  S.units[e.unit_number] = m
  if role == "chest-in" then
    c.depot, c.in_inv = e, e.get_inventory(defines.inventory.chest) -- the input chest: the daemon fills it (depot_hauling)
    -- every input chest: a cell that carries its machine's full rate has one per input inserter (6 for an electronic circuit), and the daemon fills
    -- them all (serve_cell); with c.in_inv alone it filled the last one, and one inserter fed the machine (circuit cells at 0.22 of their rate)
    c.ins = c.ins or {}
    c.ins[#c.ins + 1] = c.in_inv
  elseif e.type == "container" or e.type == "logistic-container" then
    c.outs[#c.outs + 1] = e.get_inventory(defines.inventory.chest) -- an output chest: the daemon empties it
  end
end

local function make_entity(S, J, st)
  local pos = { st.x, st.y }
  local dir = (st.d and st.d >= 0) and DIRS[st.d + 1] or D.north
  local K = J.K
  local asm = st.role == "machine" and K.ptype == "assembling-machine"
  local e = S.surface.create_entity{ name = st.name, position = pos, direction = dir, force = S.force, recipe = asm and K.recipe or nil }
  if not e then return nil end
  if asm then -- the machine of an assembler cell crafts the kind's recipe (as the flat build sets it, macro.lua do_build)
    local r = e.get_recipe()
    if not r or r.name ~= K.recipe then
      e.set_recipe(K.recipe)
      r = e.get_recipe()
    end
    if not r or r.name ~= K.recipe then
      e.destroy()
      return nil
    end
  end
  J.hold[st.item] = (J.hold[st.item] or 0) - 1
  J.placements = J.placements + 1
  J.used = J.used + 1
  S.placed = S.placed + 1
  S.all_entities[#S.all_entities + 1] = e
  local role = st.role
  if role == "pole" then
    pole_registered(S, e)
  elseif role == "machine" then
    local m = skill.hooks.register(S, J.K, J.k, e, nil)
    m.site = J.site
    S.real_cells = S.real_cells + 1
    m.cell = { job = J, parts = { e }, outs = {}, depot = nil, in_inv = nil }
    S.units[e.unit_number] = m
    J.m = m
    local waiting = J.pending
    J.pending = {}
    for _, p in ipairs(waiting) do
      if p.valid then attach(S, J, p, J.role[p.unit_number]) end
    end
  else
    attach(S, J, e, role)
  end
  return e
end

local function half_extent(name, d)
  local p = prototypes.entity[name]
  local w, h = p.tile_width, p.tile_height
  if p.supports_direction and w ~= h and d and d % 2 == 1 then w, h = h, w end
  return w / 2, h / 2
end

-- ------------------------------------------------------------------ where the character may stand and walk
-- Everything here is the game's own data (the character's collision box and mask, the prototypes' boxes and masks, the entities and tiles
-- that are there), nothing hand-coded.  The planner's `step_off` (factorio_rl/solvers/trips.py) uses the same rule: the character is cut off
-- by an entity when its point lies inside the entity's collision box enlarged by the character's half width.
local function char_box(S)
  local cb = S.char.prototype.collision_box
  return cb.left_top.x, cb.left_top.y, cb.right_bottom.x, cb.right_bottom.y
end

local function char_layers(S)
  local ok, l = pcall(function() return S.char.prototype.collision_mask.layers end)
  return ok and l or { player = true }
end

--- Does a thing with this collision mask stop the character?  (an unreadable mask counts as solid)
local function stops_char(S, mask)
  local ok, layers = pcall(function() return mask.layers end)
  if not ok or not layers then return true end
  for l in pairs(char_layers(S)) do
    if layers[l] then return true end
  end
  return false
end

--- The boxes (world coordinates, enlarged by the character's box) of the placements the job still has to make, from the current step on.
--- The entity is not there yet, so the game does not show it: the plan does.  `i` is the step's index.
local function own_boxes(S, J)
  local x0, y0, x1, y1 = char_box(S)
  local out = {}
  local ex = J.ex
  for i = max(ex.i, 1), #ex.steps do
    local st = ex.steps[i]
    if st.k == "place" then
      local p = prototypes.entity[st.name]
      if p and stops_char(S, p.collision_mask) then
        local cb = p.collision_box
        local a, b, c, d = cb.left_top.x, cb.left_top.y, cb.right_bottom.x, cb.right_bottom.y
        if p.supports_direction and st.d and st.d >= 0 then -- st.d quarter turns clockwise, each (x, y) -> (-y, x): a box that is off centre moves, not only swaps its sides
          for _ = 1, st.d % 4 do a, b, c, d = -d, a, -b, c end
        end
        out[#out + 1] = { st.x + a + x0, st.y + b + y0, st.x + c + x1, st.y + d + y1, i = i }
      end
    end
  end
  return out
end

--- Inclusive: the game refuses a placement whose box only TOUCHES the character's box (measured on the 1/256 lattice: a chest at centre distance 0.546875 is
--- refused, at 0.55078125 allowed), so a point on the enlarged box's edge is inside it.
local function in_box(b, x, y) return x >= b[1] - 1e-6 and x <= b[3] + 1e-6 and y >= b[2] - 1e-6 and y <= b[4] + 1e-6 end

--- Can the character stand at (x, y)?  Not inside a box of `boxes` (but those of the set `skip`), not overlapping a standing entity or a tile that stops it.
local function can_stand(S, boxes, x, y, skip)
  for _, b in ipairs(boxes) do
    if not (skip and skip[b]) and in_box(b, x, y) then return false end
  end
  local x0, y0, x1, y1 = char_box(S)
  local area = { { x + x0, y + y0 }, { x + x1, y + y1 } }
  for _, f in ipairs(S.surface.find_entities_filtered{ area = area }) do
    if f ~= S.char and f.valid and f.type ~= "character" and f.type ~= "resource" and stops_char(S, f.prototype.collision_mask) then
      local bb = f.bounding_box
      if bb.left_top.x < x + x1 - 1e-6 and bb.right_bottom.x > x + x0 + 1e-6 and bb.left_top.y < y + y1 - 1e-6 and bb.right_bottom.y > y + y0 + 1e-6 then
        return false
      end
    end
  end
  for _, q in ipairs({ { x + x0, y + y0 }, { x + x1, y + y0 }, { x + x0, y + y1 }, { x + x1, y + y1 } }) do
    local t = S.surface.get_tile(floor(q[1]), floor(q[2]))
    if t.valid and stops_char(S, t.prototype.collision_mask) then return false end
  end
  return true
end

--- The whole straight segment a to b, not its end only: every point 0.15 tiles along it (a clear end alone says nothing about what lies between).
local function can_walk(S, boxes, a, b, skip)
  local n = max(1, ceil(dist(a[1], a[2], b[1], b[2]) / 0.15))
  for k = 1, n do
    local t = k / n
    if not can_stand(S, boxes, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, skip) then return false end
  end
  return true
end

--- The nearest of `cands` (points) to `p` that the character can walk to along a clear straight segment.  The boxes of the job's placements that
--- contain `p` itself (the character stands inside them already: a later placement's box, or the one it is about to make) may be crossed on the way
--- out, never at the end point.
local function nearest_clear(S, J, p, cands)
  local boxes = own_boxes(S, J)
  local skip = {}
  for _, b in ipairs(boxes) do
    if in_box(b, p.x, p.y) then skip[b] = true end
  end
  table.sort(cands, function(u, v) return dist(u[1], u[2], p.x, p.y) < dist(v[1], v[2], p.x, p.y) end)
  for _, q in ipairs(cands) do
    if can_stand(S, boxes, q[1], q[2]) and can_walk(S, boxes, { p.x, p.y }, q, skip) then return q end
  end
  return nil
end

--- Points on rings round (cx, cy), 24 to a ring.
local function ring(cx, cy, radii)
  local out = {}
  for _, r in ipairs(radii) do
    for k = 0, 23 do
      local a = k * math.pi / 12
      out[#out + 1] = { cx + r * math.cos(a), cy + r * math.sin(a) }
    end
  end
  return out
end

init_step = function(S, J, st)
  local c, B, ex = S.char, S.builder, J.ex
  local p = c.position
  if st.k == "walk" then
    st.wp, st.stall, st.walked, st.still, st.noprog, st.bestd, st.bestwp = 1, 0, 0, 0, 0, 1e9, 0
    st.last = { p.x, p.y }
    st.limit = ceil((st.ticks or 0) * B.walk_slack + B.walk_slack_ticks)
    if not st.via or #st.via == 0 then return fail(S, J, "walk step " .. ex.i .. " has no path") end
    if not st.side and not st.adjust and dist(p.x, p.y, st.via[1][1], st.via[1][2]) > B.tol_mid then
      -- a planned walk that starts away from its path's first point: the character is not where the plan thinks it is (it was put off the plan by a side step, an
      -- adjust, an arrival that missed its stand: a walk ends within tol_end of its end, never exactly).  The straight line to that first point may cross what was
      -- placed since (the chest it stood beside): the walk heads for the first point of its path that a clear straight segment from where the character stands
      -- reaches (the same test as the other walks of the mod: the own placements still to come, the standing entities); none: as before.
      local boxes = own_boxes(S, J)
      local skip = {}
      for _, b in ipairs(boxes) do
        if in_box(b, p.x, p.y) then skip[b] = true end
      end
      local joined = false
      for k, w in ipairs(st.via) do
        if can_stand(S, boxes, w[1], w[2]) and can_walk(S, boxes, { p.x, p.y }, w, skip) then
          st.wp, joined = k, true
          break
        end
      end
      if not joined then
        -- no straight line: one bend, at the nearest point (by the length of the two legs) from which both legs are clear
        local w1 = st.via[1]
        local ms = ring(p.x, p.y, { 0.8, 1.6, 2.4, 3.2, 4.0 })
        table.sort(ms, function(u, v) return dist(u[1], u[2], p.x, p.y) + dist(u[1], u[2], w1[1], w1[2]) < dist(v[1], v[2], p.x, p.y) + dist(v[1], v[2], w1[1], w1[2]) end)
        for _, m in ipairs(ms) do
          if can_stand(S, boxes, m[1], m[2]) and can_walk(S, boxes, { p.x, p.y }, m, skip) and can_walk(S, boxes, m, w1, nil) then
            table.insert(st.via, 1, m)
            st.wp = 1
            break
          end
        end
      end
    end
  elseif st.k == "mine" then
    local box = { { st.x - 0.6, st.y - 0.6 }, { st.x + 0.6, st.y + 0.6 } }
    local found = S.surface.find_entities_filtered{ area = box, name = st.name }
    if #found == 0 then found = S.surface.find_entities_filtered{ position = { st.x, st.y }, radius = 2.5, name = st.name } end
    local e, best = nil, 1e9
    for _, f in ipairs(found) do
      local d = dist(f.position.x, f.position.y, st.x, st.y)
      if d < best then e, best = f, d end
    end
    if not e then
      st.gone = true -- the tree or rock is not there any more: what the step is for has happened
      return
    end
    if not c.can_reach_entity(e) and (st.appr or 0) < 2 then
      -- the plan's walk ended where the solver's reach says (tile centres, a margin), the game's reach to this entity is not met: walk up to it
      st.appr = (st.appr or 0) + 1
      -- to a point 1.8 tiles or nearer to it where the character's box clears every own placement and standing entity, along a segment that is
      -- clear all the way (never straight through the cell's own placements)
      local to = nearest_clear(S, J, p, ring(e.position.x, e.position.y, { 1.8, 1.4, 1.0 }))
      if not to then
        return fail(S, J, string.format("the character cannot reach the %s at (%.1f, %.1f) from (%.2f, %.2f) and no clear point near it is open", st.name, e.position.x, e.position.y, p.x, p.y))
      end
      table.insert(ex.steps, ex.i, { k = "walk", ph = "walk", ticks = 0, via = { { p.x, p.y }, to }, adjust = true })
      ex.i = ex.i - 1
      ex.cur = nil
      J.adjust_steps = (J.adjust_steps or 0) + 1
      return "again"
    end
    if not c.can_reach_entity(e) then
      return fail(S, J, string.format("the character cannot reach the %s at (%.1f, %.1f) from (%.2f, %.2f): %.2f tiles", st.name, e.position.x,
                                      e.position.y, p.x, p.y, dist(p.x, p.y, e.position.x, e.position.y)))
    end
    st.e, st.etype = e, e.type
    st.limit = ceil((st.ticks or 0) * B.mine_slack + B.mine_slack_ticks)
    c.selected = e
    c.mining_state = { mining = true, position = e.position }
  elseif st.k == "place" then
    local hw, hh = half_extent(st.name, st.d)
    -- the character standing where the entity goes: step aside first (a walk of its own, recorded as a side step).  The same rule as the planner's
    -- `step_off`: cut off when the point lies inside the entity's collision box enlarged by the character's box (from the game's data).
    local me
    for _, bx in ipairs(own_boxes(S, J)) do if bx.i == ex.i then me = bx end end
    if me and in_box(me, p.x, p.y) then
      st.side = (st.side or 0) + 1
      if st.side > B.side_tries then return fail(S, J, "the character stands where the " .. st.name .. " goes and cannot step aside") end
      local cands = {}
      -- the first ring lies beyond the arrival tolerance: a walk ends within tol_end of its end, so one that stops short is still outside the box
      for _, extra in ipairs({ 1.5 * B.tol_end, 0.5, 1.0, 1.6 }) do
        for _, x in ipairs({ me[1] - extra, (me[1] + me[3]) / 2, me[3] + extra }) do
          for _, y in ipairs({ me[2] - extra, (me[2] + me[4]) / 2, me[4] + extra }) do
            if not in_box(me, x, y) then cands[#cands + 1] = { x, y } end
          end
        end
      end
      local to = nearest_clear(S, J, p, cands)
      if not to then return fail(S, J, "the character stands where the " .. st.name .. " goes and no clear point beside it is open") end
      table.insert(ex.steps, ex.i, { k = "walk", ph = "walk", ticks = 0, via = { { p.x, p.y }, to }, side = true })
      ex.i = ex.i - 1
      ex.cur = nil
      J.side_steps = (J.side_steps or 0) + 1
      return "again"
    end
    local d = dist(p.x, p.y, st.x, st.y)
    local dir0 = (st.d and st.d >= 0) and DIRS[st.d + 1] or D.north
    -- the game's own rule: the build reach is measured to the nearest point of the entity's collision box (probed by the review of E3), and
    -- LuaControl.can_place_entity applies reach and collision together.  When it refuses a placement that the world allows (skill.legal), it is the reach.
    local reach_ok = c.can_place_entity{ name = st.name, position = { st.x, st.y }, direction = dir0 }
    if not reach_ok and skill.legal(S, st.name, { st.x, st.y }, dir0) then
      -- a short walk of its own (recorded as an adjust step, J.adjust_steps) only when the game itself refuses, a far one fails the job
      if d <= B.reach + B.adjust_max and (st.adj or 0) < 2 then
        st.adj = (st.adj or 0) + 1
        local to = nearest_clear(S, J, p, ring(st.x, st.y, { B.reach - 0.8, B.reach - 1.6, B.reach - 2.4 }))
        if not to then
          return fail(S, J, string.format("out of the builder's reach: the %s at (%.1f, %.1f) is %.2f tiles from (%.2f, %.2f) and no clear point nearer is open", st.name, st.x, st.y, d, p.x, p.y))
        end
        table.insert(ex.steps, ex.i, { k = "walk", ph = "walk", ticks = 0, via = { { p.x, p.y }, to }, adjust = true })
        ex.i = ex.i - 1
        ex.cur = nil
        J.adjust_steps = (J.adjust_steps or 0) + 1
        return "again"
      end
      return fail(S, J, string.format("out of the builder's reach: the %s at (%.1f, %.1f) is %.2f tiles from (%.2f, %.2f), the reach is %.1f", st.name, st.x, st.y, d, p.x, p.y, B.reach))
    end
    if (J.hold[st.item] or 0) < 1 then return fail(S, J, "no " .. st.item .. " left in the job's hands") end
    local dir = (st.d and st.d >= 0) and DIRS[st.d + 1] or D.north
    if not skill.legal(S, st.name, { st.x, st.y }, dir) then
      -- a tree or rock whose collision box reaches into the tile (the grid knows tiles, the game boxes): mine what stands in the way, as a player would
      local blockers = {}
      for _, f in ipairs(S.surface.find_entities_filtered{ area = { { st.x - hw - 1, st.y - hh - 1 }, { st.x + hw + 1, st.y + hh + 1 } },
                                                           type = { "tree", "simple-entity" } }) do
        local bb = f.bounding_box
        if bb.left_top.x < st.x + hw and bb.right_bottom.x > st.x - hw and bb.left_top.y < st.y + hh and bb.right_bottom.y > st.y - hh then
          blockers[#blockers + 1] = f
        end
      end
      if #blockers > 0 and (J.reactive or 0) + #blockers <= B.reactive_max then
        table.sort(blockers, function(a, b) return dist(a.position.x, a.position.y, p.x, p.y) < dist(b.position.x, b.position.y, p.x, p.y) end)
        for n, f in ipairs(blockers) do
          table.insert(ex.steps, ex.i + n - 1, { k = "mine", ph = "clear", ticks = 0, x = f.position.x, y = f.position.y, name = f.name, note = "in the way", reactive = true })
        end
        J.reactive = (J.reactive or 0) + #blockers
        ex.i = ex.i - 1
        ex.cur = nil
        return "again"
      end
      J.invalid = J.invalid + 1
      return fail(S, J, string.format("the game refuses %s at (%.1f, %.1f)", st.name, st.x, st.y))
    end
  end
end

--- One tick of the current step.  -> "run" | "done" | nil (the job ended: failed)
step_tick = function(S, J, st)
  local c, B = S.char, S.builder
  local now = game.tick
  local p = c.position
  if st.k == "walk" then
    local moved = dist(p.x, p.y, st.last[1], st.last[2])
    if moved > B.displaced then
      return fail(S, J, string.format("the character was displaced by %.1f tiles (a flat build moved it) on the way to (%.1f, %.1f)", moved,
                                      st.via[#st.via][1], st.via[#st.via][2]))
    end
    st.walked = st.walked + moved
    J.walk_tiles = J.walk_tiles + moved
    st.last = { p.x, p.y }
    -- a stall is a character that does not move, or one that moves (slides along a tree) without getting nearer to its waypoint for as long
    if moved < 0.02 then st.still = st.still + 1 else st.still = 0 end
    local wnow = st.via[st.wp] or st.via[#st.via]
    local dw = dist(p.x, p.y, wnow[1], wnow[2])
    if st.bestwp ~= st.wp or dw < st.bestd - 0.05 then
      st.bestwp, st.bestd, st.noprog = st.wp, dw, 0
    else
      st.noprog = st.noprog + 1
    end
    st.stall = st.still > st.noprog and st.still or st.noprog
    if st.stall >= B.stall_ticks and (st.unstuck or 0) < B.unstick_tries and (J.unstuck or 0) < B.unstick_max then
      -- stuck on a tree or a rock that the grid's tile did not show (a collision box is not a tile): do what a player does, mine what is in the way
      local w = st.via[st.wp] or st.via[#st.via]
      local hx, hy = w[1] - p.x, w[2] - p.y
      local found = S.surface.find_entities_filtered{ position = { p.x, p.y }, radius = B.unstick_radius, type = { "tree", "simple-entity" } }
      local e, best = nil, 1e9
      for _, f in ipairs(found) do
        local dx, dy = f.position.x - p.x, f.position.y - p.y
        local d = sqrt(dx * dx + dy * dy)
        if d < best and (dx * hx + dy * hy) > -0.2 * d * sqrt(hx * hx + hy * hy) then e, best = f, d end -- not behind the character
      end
      if e then
        st.unstuck = (st.unstuck or 0) + 1
        J.unstuck = (J.unstuck or 0) + 1
        J.unstuck_log = J.unstuck_log or {}
        J.unstuck_log[#J.unstuck_log + 1] = { p.x, p.y, e.name, e.position.x, e.position.y }
        local rest = { { p.x, p.y } }
        for i = st.wp, #st.via do rest[#rest + 1] = st.via[i] end
        st.via = rest
        local ex = J.ex
        table.insert(ex.steps, ex.i, { k = "mine", ph = "clear", ticks = 0, x = e.position.x, y = e.position.y, name = e.name, note = "unstick", unstick = true })
        ex.i = ex.i - 1
        return "again"
      end
    end
    if st.stall >= B.stall_ticks then
      local w = st.via[st.wp] or st.via[#st.via]
      J.stuck = { p.x, p.y, w[1], w[2], now - st.t0 }
      J.stuck_near = {} -- what stands within 2 tiles of the character: the solver's grid and the game's boxes disagree somewhere here
      for _, f in ipairs(S.surface.find_entities_filtered{ position = { p.x, p.y }, radius = 2 }) do
        if f ~= c and #J.stuck_near < 8 then
          local bb = f.bounding_box
          J.stuck_near[#J.stuck_near + 1] = { f.name, f.type, floor(bb.left_top.x * 100) / 100, floor(bb.left_top.y * 100) / 100,
                                              floor(bb.right_bottom.x * 100) / 100, floor(bb.right_bottom.y * 100) / 100 }
        end
      end
      return fail(S, J, string.format("stuck at (%.2f, %.2f) for %d ticks, %d tiles into a walk to (%.1f, %.1f) (waypoint %d of %d at (%.2f, %.2f))",
                                      p.x, p.y, st.stall, floor(st.walked), st.via[#st.via][1], st.via[#st.via][2], st.wp, #st.via, w[1], w[2]))
    end
    if st.adjust and now - st.t0 > B.adjust_ticks then -- a short walk to get within reach: whether it did is the next step's check (reach), not this one's
      stop_all(c)
      J.adjust_timeouts = (J.adjust_timeouts or 0) + 1
      return "done"
    end
    if now - st.t0 > st.limit then
      J.stuck = { p.x, p.y, st.via[#st.via][1], st.via[#st.via][2], now - st.t0 }
      return fail(S, J, string.format("a walk planned for %d ticks was not done in %d (at (%.2f, %.2f), %.1f tiles from its end)", st.ticks, now - st.t0,
                                      p.x, p.y, dist(p.x, p.y, st.via[#st.via][1], st.via[#st.via][2])))
    end
    local w = st.via[st.wp]
    while w do
      local tol = (st.wp == #st.via) and B.tol_end or B.tol_mid
      if dist(p.x, p.y, w[1], w[2]) < tol then
        st.wp = st.wp + 1
        w = st.via[st.wp]
      else
        break
      end
    end
    if not w then
      stop_all(c)
      return "done"
    end
    steer(c, w[1] - p.x, w[2] - p.y)
    return "run"
  elseif st.k == "mine" then
    if st.gone then return "done" end
    if not st.e.valid then
      stop_all(c)
      if st.etype == "tree" then J.clearing.trees = J.clearing.trees + 1 else J.clearing.rocks = J.clearing.rocks + 1 end
      return "done"
    end
    if now - st.t0 > st.limit then
      stop_all(c)
      return fail(S, J, string.format("mining the %s took more than %d ticks (planned %d)", st.name, st.limit, st.ticks))
    end
    if (now - st.t0) % 20 == 0 then
      c.selected = st.e
      c.mining_state = { mining = true, position = st.e.position }
    end
    return "run"
  elseif st.k == "place" then
    if now - st.t0 < st.ticks then return "run" end
    local dir = (st.d and st.d >= 0) and DIRS[st.d + 1] or D.north
    if not skill.legal(S, st.name, { st.x, st.y }, dir) then
      J.invalid = J.invalid + 1
      return fail(S, J, string.format("the game refuses %s at (%.1f, %.1f) after %d ticks of placing", st.name, st.x, st.y, st.ticks))
    end
    -- the reach is asked again at the moment of placing (create_entity ignores it): the character may stand elsewhere than when the step began
    if not c.can_place_entity{ name = st.name, position = { st.x, st.y }, direction = dir } then
      return fail(S, J, string.format("out of the builder's reach at the moment of placing: the %s at (%.1f, %.1f) from (%.2f, %.2f), the reach is %.1f",
                                      st.name, st.x, st.y, p.x, p.y, B.reach))
    end
    local e = make_entity(S, J, st)
    if not e then return fail(S, J, "create_entity refused " .. st.name) end
    return "done"
  else -- take, give, wait: time only
    if now - st.t0 < (st.ticks or 0) then return "run" end
    return "done"
  end
end

local function complete(S, J, st)
  local ex = J.ex
  local ph = st.ph or "other"
  local actual = account(J, st)
  J.nsteps[ph] = (J.nsteps[ph] or 0) + 1
  ex.left = ex.left - (st.ticks or 0)
  if #J.steplog < 60 then
    J.steplog[#J.steplog + 1] = { ex.i, st.k, st.ticks or 0, actual, st.note or (st.adjust and "adjust") or (st.side and "side") or st.k,
                                  st.k == "walk" and floor(st.walked * 100) / 100 or nil }
  end
end

local on_tick
local registered = false
local function register()
  if not registered then
    script.on_event(defines.events.on_tick, on_tick)
    registered = true
  end
end
local function unregister()
  if registered then
    script.on_event(defines.events.on_tick, nil)
    registered = false
  end
end

local function tick_body()
  local S = storage.macro
  local J = S and S.active and S.job
  if not (J and J.ex and J.phase == "exec") then return unregister() end
  local c = S.char
  if not (c and c.valid) then return end -- skill.advance ends the job: character_died
  local ex = J.ex
  local B = S.builder
  if (B.fault_tick or 0) > 0 and game.tick - J.t0 >= B.fault_tick then error("injected fault (builder.fault_tick)") end
  -- no other code path may move the character while a job walks it: a move of more than `displaced` tiles in one tick, in any phase, ends the job
  local p0 = c.position
  local lp = J.lastpos
  J.lastpos = { p0.x, p0.y }
  if lp and dist(p0.x, p0.y, lp[1], lp[2]) > B.displaced then
    return fail(S, J, string.format("the character was displaced by %.2f tiles in one tick (not by walking: some other code moved it) during %s",
                                    dist(p0.x, p0.y, lp[1], lp[2]), ex.cur and ex.cur.k or "a step"))
  end
  for _ = 1, 64 do -- zero-tick steps run through in one tick
    local st = ex.cur
    if not st then
      ex.i = ex.i + 1
      st = ex.steps[ex.i]
      if not st then
        stop_all(c)
        J.t_builder_end = game.tick
        if not J.m then return fail(S, J, "the plan ended without the machine standing") end
        skill.to_measure(S, J)
        if B.release and S.job == J then -- the builder is free now; the window runs on without it (skill.advance_measuring ends it)
          J.released = true
          S.measuring[#S.measuring + 1] = J
          S.job = nil
        end
        return unregister()
      end
      if not ex.started then -- the ticks between the job's begin and its first step belong to a phase too
        ex.started = true
        if game.tick > J.t0 then J.actual.other = (J.actual.other or 0) + (game.tick - J.t0) end
      end
      ex.cur = st
      st.t0, st.acct = game.tick, nil
      local r = init_step(S, J, st)
      if S.job ~= J or J.phase ~= "exec" then return end
      if r == "again" then account(J, st) st = nil end
    end
    if st and ex.cur == st then
      local r = step_tick(S, J, st)
      if S.job ~= J or J.phase ~= "exec" then return end
      if r == "done" then
        complete(S, J, st)
        ex.cur = nil
      elseif r == "again" then
        account(J, st) -- the ticks of a stalled walk (unstick) or an adjust are counted, not dropped
        ex.cur = nil
      else
        return
      end
    end
  end
end

--- on_tick runs outside the bridge's xpcall: a Lua error here would stop the server.  It ends the job with the error text and the game goes on.
on_tick = function()
  local ok, err = xpcall(tick_body, debug.traceback)
  if ok then return end
  local S = storage.macro
  local J = S and S.job
  local text = "lua error in the builder: " .. string.sub(tostring(err), 1, 400)
  if J and J.ex and J.phase == "exec" then pcall(fail, S, J, text) end
  pcall(unregister)
end

function builder.on_load()
  local S = storage.macro
  if S and S.active and S.job and S.job.ex and S.job.phase == "exec" then register() end
end

-- ------------------------------------------------------------------ begin
local flat_reason = function(S, why)
  local st = S.job_stats
  st.flat_why = st.flat_why or {}
  local key = string.sub(tostring(why), 1, 90) -- counts per reason (a planning error of the Python side starts "planning error")
  st.flat_why[key] = (st.flat_why[key] or 0) + 1
  return nil, why
end

--- Count a flat build that did not come through `begin` (the cell cannot be built yet: macro.lua do_build asks use_cell first); every flat build of a job
--- kind under the real builder has a reason in job_stats.flat_why, so that the reasons sum to job_stats.flat.
function builder.count_flat(S, why)
  flat_reason(S, why)
end

--- BUILD of job kind `K` under the real builder (macro.lua do_build, after the builder was found idle).  -> true | nil, why (nil: no job
--- starts and the BUILD is the flat build of the default game, which flat_build_time declares; `why` is counted in job_stats.flat_why).
local STEP_KINDS = { walk = true, mine = true, place = true, take = true, give = true, wait = true }
local function isnum(v) return type(v) == "number" end
local function ispoint(v) return type(v) == "table" and isnum(v[1]) and isnum(v[2]) end

--- The shape of a plan from Python, checked BEFORE anything is taken or committed: a malformed one is a flat build with a counted reason, never a Lua error
--- in the middle of begin (after the bill was taken) or on a tick.  -> nil, or the text of what is wrong.
local function check_plan(pl)
  if type(pl) ~= "table" then return "the plan is not a table" end
  if type(pl.bill) ~= "table" then return "the bill is not a table" end
  for name, n in pairs(pl.bill) do
    if type(name) ~= "string" or not isnum(n) then return "a bill entry is not an item name and a number" end
  end
  for _, key in ipairs{ "hint", "rect" } do
    local v = pl[key]
    if type(v) ~= "table" then return key .. " is not a table" end
    for i = 1, 4 do
      if not isnum(v[i]) then return key .. " does not hold four numbers" end
    end
  end
  if pl.store_dist ~= nil and not isnum(pl.store_dist) then return "store_dist is not a number" end
  if type(pl.steps) ~= "table" then return "the steps are not a list" end
  local n = 0
  for i, st in ipairs(pl.steps) do
    n = i
    if type(st) ~= "table" then return "step " .. i .. " is not a table" end
    if not STEP_KINDS[st.k] then return "step " .. i .. " has an unknown kind" end
    if st.ticks ~= nil and not isnum(st.ticks) then return "step " .. i .. " has ticks that are not a number" end
    if st.k == "walk" then
      if type(st.via) ~= "table" or #st.via < 1 then return "walk step " .. i .. " has no waypoints" end
      for _, w in ipairs(st.via) do
        if not ispoint(w) then return "walk step " .. i .. " has a waypoint that is not a point" end
      end
    elseif st.k == "mine" or st.k == "place" then
      if not (isnum(st.x) and isnum(st.y)) then return st.k .. " step " .. i .. " has no numeric position" end
      if type(st.name) ~= "string" then return st.k .. " step " .. i .. " has no entity name" end
      if st.d ~= nil and not isnum(st.d) then return "step " .. i .. " has a direction that is not a number" end
    end
  end
  local cnt = 0
  for _ in pairs(pl.steps) do cnt = cnt + 1 end
  if cnt ~= n then return "the steps are not a plain list" end
  return nil
end

function builder.begin(S, K, k)
  local bp = S.builder_plan
  S.builder_plan = nil
  -- the plan is for this BUILD when it was made a moment ago (the game idles between the bridge's calls, a few ticks can pass)
  if not (bp and bp.tick <= game.tick and game.tick - bp.tick <= 60 and bp.kind == K.name) then return flat_reason(S, "no plan was made for this BUILD") end
  if bp.fail then return flat_reason(S, bp.fail) end
  local malformed = check_plan(bp.plan)
  if malformed then return flat_reason(S, "malformed plan: " .. malformed) end
  local P, pl, inv = S.P, bp.plan, S.inv
  builder.hooks.refresh_plans(S)
  local cache = S.site_cache[K.builder_cell_key or K.cell_key]
  local site = cache and cache.site
  local h = pl.hint
  if not (site and site.fp[1] == h[1] and site.fp[2] == h[2] and site.fp[3] == h[3] and site.fp[4] == h[4]) then
    return flat_reason(S, "the planner's cell site is not the one that was planned")
  end
  for name, n in pairs(pl.bill) do
    if inv.get_item_count(name) < n then return flat_reason(S, "the plan's bill is not in stock: " .. name) end
  end
  S.job_id = S.job_id + 1
  local J = { id = S.job_id, K = K, k = k, site = site, t0 = game.tick, phase = "exec", hold = {}, taken = {}, returned = {}, pending = {}, owner = {},
              placements = 0, removed = 0, invalid = 0, used = 0, walk_ticks = 0, walk_tiles = 0, clearing = { trees = 0, rocks = 0 },
              actual = {}, nsteps = {}, steplog = {}, planned = pl.planned, due = 0, trips = pl.planned and pl.planned.trips or 0,
              store_dist = pl.store_dist or 0, builder = true, reserved = {} }
  J.machines_at_start = 0
  for _, K2 in ipairs(S.kinds) do J.machines_at_start = J.machines_at_start + K2.n end
  for name, n in pairs(pl.bill) do -- the bill: nothing is granted
    inv.remove{ name = name, count = n }
    J.hold[name], J.taken[name] = n, n
  end
  plan.commit_site(P, site)
  -- the lattice blocks that the cell's rectangle reaches stay out of the planner's hands while the cell stands
  local r, pitch = pl.rect, plan.PITCH
  local key0 = plan.nkey(site.i, site.j)
  for bi = floor((r[1] - P.ox) / pitch), floor((r[3] - P.ox) / pitch) do
    for bj = floor((r[2] - P.oy) / pitch), floor((r[4] - P.oy) / pitch) do
      local key = plan.nkey(bi, bj)
      if key ~= key0 and not P.blocks[key] then
        P.blocks[key] = { t = "e3", used = {} }
        J.reserved[#J.reserved + 1] = key
      end
    end
  end
  P.version = P.version + 1
  local cp = S.char.position
  J.anchor_dist = dist(cp.x, cp.y, (site.fp[1] + site.fp[3] + 1) / 2, (site.fp[2] + site.fp[4] + 1) / 2)
  local left = 0
  for _, st in ipairs(pl.steps) do left = left + (st.ticks or 0) end
  J.ex = { steps = pl.steps, i = 0, cur = nil, left = left }
  J.lastpos = { cp.x, cp.y }
  S.job = J
  skill.log_start(S, J) -- the job's start is logged when it starts (the audit reads it as on-time evidence)
  S.job_stats.started = S.job_stats.started + 1
  S.job_stats.builder = (S.job_stats.builder or 0) + 1
  register()
  return true
end

-- ------------------------------------------------------------------ ops
--- What Python needs before it plans a BUILD of `kind`.
bridge.register("macro_builder_prepare", function(req)
  local S = state()
  local B = S.builder
  if not B then return { ok = false, why = "the real builder is off" } end
  local k = S.kind_index[req.kind]
  local K = k and S.kinds[k]
  if not builder_job(S, K) then return { ok = false, why = "not a job kind", flat = true } end
  if S.job then return { ok = false, why = "builder_busy" } end
  if #S.engines == 0 then return { ok = false, why = "no power" } end
  builder.hooks.refresh_plans(S)
  local c = S.site_cache[K.builder_cell_key or K.cell_key]
  if not (c and c.site) then return { ok = false, why = "no cell site" } end
  local stock = {}
  for _, name in ipairs(req.items or {}) do stock[name] = S.inv.get_item_count(name) end
  local cp = S.char.position
  local fp = c.site.fp
  local tol = {}
  for k, v in pairs(B) do
    if type(v) == "number" then tol[k] = v end -- the tolerances in force (DEFAULTS and cfg.builder overrides): the trace's meta records them
  end
  return { ok = true, hint = { fp[1], fp[2], fp[3], fp[4] }, home = B.home, char = { cp.x, cp.y }, stock = stock, tick = game.tick,
           origin = { S.P.ox, S.P.oy }, reach = B.reach, tol = tol, centre = K.builder_cell_key ~= nil,
           mine_mod = S.force.manual_mining_speed_modifier } -- the force's real manual mining speed bonus (a technology such as steel-axe sets it); the planner charges mining at base * (1 + mine_mod)
end)

--- The plan of the next BUILD (or the reason there is none): valid for the tick it was made in.
bridge.register("macro_builder_plan", function(req)
  local S = state()
  if not S.builder then return { ok = false, why = "the real builder is off" } end
  S.builder_plan = { tick = game.tick, kind = req.kind, fail = req.fail, plan = req.plan }
  return { ok = true, tick = game.tick }
end)

--- Test hook (tests/test_exec_walks_game.py): the point the adjust and side-step walks would choose.  {pos = {x, y}, places = {{name, x, y, d}}, cands = {{x, y}}}:
--- the nearest of `cands` that the character can walk to from `pos` when the job still has to place `places`.  Changes nothing in the game.
bridge.register("macro_builder_clear_point", function(req)
  local S = state()
  local J = { ex = { i = 1, steps = {} } }
  for _, pl in ipairs(req.places or {}) do
    J.ex.steps[#J.ex.steps + 1] = { k = "place", name = pl.name, x = pl.x, y = pl.y, d = pl.d }
  end
  return { ok = true, to = nearest_clear(S, J, { x = req.pos[1], y = req.pos[2] }, req.cands) or false }
end)

return builder
