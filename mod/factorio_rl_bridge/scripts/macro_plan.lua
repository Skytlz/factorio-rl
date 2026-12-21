-- Placement planner of the macro executor: where the next machine of every kind goes and
-- which electric poles its placement needs.
--
-- Geometry
-- --------
-- The whole map is covered by a square lattice of *pole nodes* with pitch 7 tiles.  A small
-- electric pole reaches 7.5 tiles, so 4-neighbours of the lattice are wire-connected, and it
-- supplies a 5x5 square, so any footprint of 3x3 tiles or more overlaps the supply square of
-- some node.  The tiles around node (i, j) form *block* (i, j): 7x7 tiles with the node at
-- relative tile (0, 3).  Node tiles are never used for machines.
--
--   district   machines that only need room (furnaces, assemblers, labs, boilers, engines,
--              refineries, the silo) fill blocks along a square spiral around the spawn.
--              A block is claimed by one footprint class and packed with its slots.
--   ore        blocks that contain ore are reserved for mining.  Each has four drill slots
--              (two facing south, two facing north) that drop into a shared chest row:
--                  row 0-2   S S S T T T .        S, T: electric drills (3x3), facing south
--                  row 3     P c c . c c .        P: pole node, c: chests
--                  row 4-6   . B B B U U U        B, U: electric drills, facing north
--              a burner drill (2x2) uses the corner of a slot that touches the same chest tile.
--   wells      a pumpjack sits on its crude-oil well; offshore pumps on surveyed shore tiles.
--
-- Power
-- -----
-- Poles are only ever placed on lattice nodes (or, when the one node that covers an entity
-- is unusable, on a free tile next to the entity) and always form one connected network:
-- the pole plan of a placement is the cheapest lattice path from the existing poles to a
-- node whose supply square touches the new entity.  `pole_need` of a kind is the length of
-- that plan, so it is exactly what the BUILD will consume.
--
-- Steam engines must touch a supplied tile as well, but the contract says that generator
-- kinds never need poles.  Engines are therefore placed on slots that are already supplied
-- when possible; engines that are not (the first one, usually) are *pending* and the plan of
-- the next electric consumer hooks them up.  Each consumer plan additionally pre-wires at
-- most one node towards the next free engine slots, so that engines built later find
-- supplied slots waiting for them.
local plan = {}

local floor, ceil, max, abs = math.floor, math.ceil, math.max, math.abs
local PITCH = 7
local NODE_DY = 3 -- the node of a block sits at relative tile (0, NODE_DY)
local SUPPLY = 2 -- a small pole supplies tiles within +-2 of its own tile
local WIRE2 = 7.5 * 7.5
local MANUAL = defines.build_check_type.manual
local GHOST = defines.build_check_type.manual_ghost
local NORTH, SOUTH = defines.direction.north, defines.direction.south

-- Drill slots of an ore block, relative to the block origin: electric footprint (3x3) base,
-- burner footprint (2x2) base, facing, chest tile.
local DRILL_SLOTS = {
  { ex = 0, ey = 0, bx = 0, by = 1, dir = SOUTH, cx = 1, cy = 3 },
  { ex = 3, ey = 0, bx = 3, by = 1, dir = SOUTH, cx = 4, cy = 3 },
  { ex = 1, ey = 4, bx = 2, by = 4, dir = NORTH, cx = 2, cy = 3 },
  { ex = 4, ey = 4, bx = 5, by = 4, dir = NORTH, cx = 5, cy = 3 },
}
plan.DRILL_SLOTS = DRILL_SLOTS
plan.PITCH = PITCH

local function nkey(i, j) return (i + 8192) * 16384 + (j + 8192) end
plan.nkey = nkey

-- ------------------------------------------------------------------ spiral of blocks
-- Square spiral walk around block (0, 0); consecutive blocks are 4-neighbours, so the
-- district grows contiguously and new poles are usually adjacent to existing ones.
local SPIRAL_I, SPIRAL_J = {}, {}
do
  local i, j, n = 0, 0, 0
  local di, dj = 1, 0
  local run, step, turns = 1, 0, 0
  local LIMIT = 4225 -- 65 x 65 blocks = 455 x 455 tiles
  while n < LIMIT do
    n = n + 1
    SPIRAL_I[n], SPIRAL_J[n] = i, j
    i, j = i + di, j + dj
    step = step + 1
    if step == run then
      step = 0
      di, dj = -dj, di -- turn clockwise (y grows downwards)
      turns = turns + 1
      if turns % 2 == 0 then run = run + 1 end
    end
  end
end

-- ------------------------------------------------------------------ state
--- Fresh planner state.  `origin` is the tile at the centre of block (0, 0).
function plan.new(surface, force, origin)
  local P = {
    surface = surface, force = force,
    ox = origin.x - 3, oy = origin.y - 3,
    blocks = { [nkey(0, 0)] = { t = "reserved" } }, -- the agent's character stands here
    bad = {}, -- [class key][block key * 16 + slot] = true: slot can never be used
    cls = {}, -- district footprint classes
    poles = {}, -- [node key] = pole entity
    pole_list = {}, -- array of {i, j}
    n_poles = 0,
    extra = {}, -- off-lattice poles: {x, y, e}
    unit_node = {}, -- [unit number of a pole] = {i, j} (lattice) or {x, y} (off-lattice)
    broken = {}, -- poles that were destroyed and are to be put back: {i, j} or {x, y}
    node_ok = {}, -- [node key] = usable for a pole? (cache)
    ore = {}, -- [resource] = list of drill slots, nearest first
    ore_ptr = {},
    spots = {}, -- [resource] = free drill slots
    wells = {}, -- list of {e, x, y, used, bad} (set with plan.set_wells)
    well_tiles = nil, -- [tile key] = true for the 3x3 footprint of every well: no pole there (built on first use)
    offshore = {}, -- list of {x, y, dir, used, bad}
    pending = {}, -- machines that still need a supplied tile: {fp = {x0, y0, x1, y1}}
    bad_spot = {}, -- [x * 65536 + y] = true: the game refused a turret there
    hold = {}, -- expiry ticks of the holds below, oldest first (enemy units stood on a site: plan.hold_site)
    hold_slot = {}, -- [class key][block key * 16 + slot] = tick until which the slot is left alone
    hold_spot = {}, -- [x * 65536 + y] = the same for turret spots
    version = 0, -- bumped on every change that can alter a site or a pole plan
    cleared = { trees = 0, rocks = 0 }, -- trees and rocks removed for sites so far (counted per job; still free: docs/EXECUTOR.md)
    clear_cost = false, -- true once clearing is charged (game time or items); read by the executor's virtual_scope
    lattice = true, -- the pole lattice is the only wiring (pole_lattice_wiring)
    landfill = false, -- MacroSpec(landfill=True): a lattice node on water holds a pole on a landfill tile (set by the executor: the item's name)
    line_max = 200, -- ... and a line by land longer than this many poles gives way to one across water (set by the executor: the poles' stock cap)
    stats = { searches = 0, expanded = 0, failed = 0 },
  }
  return P
end

local function block_origin(P, i, j) return P.ox + PITCH * i, P.oy + PITCH * j end
local function node_tile(P, i, j) return P.ox + PITCH * i, P.oy + PITCH * j + NODE_DY end
plan.node_tile = node_tile
plan.block_origin = block_origin

-- ------------------------------------------------------------------ primitive checks
local function no_water(P, x0, y0, x1, y1)
  return P.surface.count_tiles_filtered{
    area = { { x0 + 0.1, y0 + 0.1 }, { x1 + 0.9, y1 + 0.9 } }, collision_mask = "water_tile", limit = 1 } == 0
end

local function no_resource(P, x0, y0, x1, y1)
  return P.surface.count_entities_filtered{
    area = { { x0 + 0.1, y0 + 0.1 }, { x1 + 0.9, y1 + 0.9 } }, type = "resource", limit = 1 } == 0
end

--- Could `name` be built at `pos` once trees and rocks are cleared?  (The forced ghost check
--- ignores everything a player could mark for deconstruction - and water, hence the tile test.)
local function ghost_ok(P, name, pos, dir)
  return P.surface.can_place_entity{ name = name, position = pos, direction = dir, force = P.force,
    build_check_type = GHOST, forced = true }
end

local function wkey(x, y) return (x + 1048576) * 2097152 + (y + 1048576) end

--- Is tile (x, y) inside the 3x3 footprint of a known crude-oil well?  A pumpjack covers its well's tile and the eight around
--- it, and a pole does not collide with a resource: the game accepts a pole there, and the well can never be built on after it.
local function on_well(P, x, y)
  local t = P.well_tiles
  if not t then -- (also a planner state from before this table existed)
    t = {}
    for _, w in ipairs(P.wells) do
      for dx = -1, 1 do
        for dy = -1, 1 do t[wkey(w.x + dx, w.y + dy)] = true end
      end
    end
    P.well_tiles = t
  end
  return t[wkey(x, y)] == true
end
plan.on_well = on_well

--- The survey's list of wells ({e, x, y}): poles keep out of their footprints from here on.
function plan.set_wells(P, wells)
  P.wells = wells
  P.well_tiles = nil
  P.node_ok = {}
  P.version = P.version + 1
end

--- Could a small pole stand on tile (x, y)?
local function pole_tile_ok(P, x, y)
  return not on_well(P, x, y) and ghost_ok(P, "small-electric-pole", { x + 0.5, y + 0.5 })
    and not P.surface.get_tile(x, y).collides_with("water_tile")
end

--- Is tile (x, y) water?  (A tile of a chunk that is not generated is not: the search may look beyond the surveyed map.)
local function wet_tile(P, x, y)
  local tile = P.surface.get_tile(x, y)
  return tile.valid and tile.collides_with("water_tile")
end

--- Does the node's tile lie on water?  (Not kept: a landfill tile ends it.)
local function node_wet(P, i, j)
  local x, y = node_tile(P, i, j)
  return wet_tile(P, x, y)
end

--- With `P.landfill` a node on water is usable too: a landfill tile goes under its pole (the BUILD is charged it, `plan.fill_count`).
local function node_usable(P, i, j)
  local key = nkey(i, j)
  local ok = P.node_ok[key]
  if ok == nil then
    local x, y = node_tile(P, i, j)
    if P.landfill and wet_tile(P, x, y) then
      ok = not on_well(P, x, y) -- (the game's own check refuses any entity on water: the tile comes first)
    else
      ok = pole_tile_ok(P, x, y)
    end
    P.node_ok[key] = ok
  end
  return ok
end

-- Lines under the landfill setting (`ensure_cover`): by land when a land line exists and is no longer than `P.line_max` poles (the stock
-- cap of the poles: a longer line could never be paid), else across water.  Among lines across water a tile counts as this many poles.
-- (A tile is 50 stone and a pole about one piece of ore, but at 50 poles a tile the search walks hundreds of poles round a lake to
-- save a few tiles, beyond the cap: 464 poles and 6 tiles on seed 3012, where 10 gives 110 poles and 15 tiles.)
local FILL_COST = 10

--- Lattice nodes whose supply square touches footprint `fp` and whose own tile is outside it.
local function cover_nodes(P, fp)
  local out = {}
  local i0, i1 = ceil((fp[1] - SUPPLY - P.ox) / PITCH), floor((fp[3] + SUPPLY - P.ox) / PITCH)
  local j0, j1 = ceil((fp[2] - SUPPLY - P.oy - NODE_DY) / PITCH), floor((fp[4] + SUPPLY - P.oy - NODE_DY) / PITCH)
  for i = i0, i1 do
    for j = j0, j1 do
      local x, y = node_tile(P, i, j)
      if not (x >= fp[1] and x <= fp[3] and y >= fp[2] and y <= fp[4]) then out[#out + 1] = { i, j } end
    end
  end
  return out
end

local function extra_covers(ex, fp)
  return ex.x >= fp[1] - SUPPLY and ex.x <= fp[3] + SUPPLY and ex.y >= fp[2] - SUPPLY and ex.y <= fp[4] + SUPPLY
end

--- Is the footprint supplied by an existing pole (or one of the planned `overlay`)?
local function is_covered(P, fp, overlay)
  for _, n in ipairs(cover_nodes(P, fp)) do
    local key = nkey(n[1], n[2])
    if P.poles[key] or (overlay and overlay.nodes[key]) then return true end
  end
  for _, ex in ipairs(P.extra) do
    if extra_covers(ex, fp) then return true end
  end
  if overlay then
    for _, ex in ipairs(overlay.extra) do
      if extra_covers(ex, fp) then return true end
    end
  end
  return false
end
plan.is_covered = is_covered

-- ------------------------------------------------------------------ pole paths
--- Cheapest chain of new lattice poles that connects one of `targets` ({i, j} nodes) to the
--- network (existing poles + overlay).  Returns the chain ordered from the network outwards,
--- or nil.  With no network at all the first usable target becomes the root.
--- `wet` (only under `P.landfill`): nodes on water may be used, each at `FILL_COST` more; without it the chain is by land.
local function find_path(P, targets, overlay, wet)
  local poles, onodes = P.poles, overlay.nodes
  local stats = P.stats
  stats.searches = stats.searches + 1
  local starts = {}
  local fill = P.landfill and wet and true or false -- nodes on water cost FILL_COST more
  local dry = P.landfill and not wet -- ... or are left out (without the setting such a node is not usable at all)
  for _, t in ipairs(targets) do
    if node_usable(P, t[1], t[2]) and not (dry and node_wet(P, t[1], t[2])) then starts[#starts + 1] = t end
  end
  if #starts == 0 then return nil end
  if P.n_poles == 0 and overlay.n == 0 then return { starts[1] } end
  -- heuristic goal: the network node nearest to the first target
  local gi, gj, best = 0, 0, nil
  local ti, tj = starts[1][1], starts[1][2]
  for _, n in ipairs(P.pole_list) do
    local d = abs(n[1] - ti) + abs(n[2] - tj)
    if not best or d < best then best, gi, gj = d, n[1], n[2] end
  end
  for _, n in ipairs(overlay.list) do
    local d = abs(n[1] - ti) + abs(n[2] - tj)
    if not best or d < best then best, gi, gj = d, n[1], n[2] end
  end
  if not best then return { starts[1] } end -- only off-lattice poles exist: start a lattice root
  local g, parent, ni, nj = {}, {}, {}, {}
  local buckets, fmin, fmax = {}, nil, 0
  local function push(i, j, cost, from)
    local key = nkey(i, j)
    g[key], parent[key], ni[key], nj[key] = cost, from, i, j
    local f = cost + max(0, abs(i - gi) + abs(j - gj) - 1)
    local b = buckets[f]
    if not b then b = {}; buckets[f] = b end
    b[#b + 1] = key
    if not fmin or f < fmin then fmin = f end
    if f > fmax then fmax = f end
  end
  for _, t in ipairs(starts) do
    if not g[nkey(t[1], t[2])] then push(t[1], t[2], 1 + ((fill and node_wet(P, t[1], t[2])) and FILL_COST or 0), false) end
  end
  local expanded, limit = 0, P.max_expand or 60000
  while fmin and fmin <= fmax do
    local b = buckets[fmin]
    local key = b and b[#b]
    if not key then
      fmin = fmin + 1
    else
      b[#b] = nil
      local i, j, cost = ni[key], nj[key], g[key]
      expanded = expanded + 1
      -- finished when a 4-neighbour is part of the network
      local done = false
      for d = 1, 4 do
        local a, c = i + (d == 1 and 1 or d == 2 and -1 or 0), j + (d == 3 and 1 or d == 4 and -1 or 0)
        local k2 = nkey(a, c)
        if poles[k2] or onodes[k2] then done = true; break end
      end
      if done then
        local chain = {}
        local k = key
        while k do
          chain[#chain + 1] = { ni[k], nj[k] }
          k = parent[k]
        end
        stats.expanded = stats.expanded + expanded
        return chain
      end
      if expanded > limit then break end
      for d = 1, 4 do
        local a, c = i + (d == 1 and 1 or d == 2 and -1 or 0), j + (d == 3 and 1 or d == 4 and -1 or 0)
        local k2 = nkey(a, c)
        if g[k2] == nil and node_usable(P, a, c) then
          local on_water = (fill or dry) and node_wet(P, a, c)
          if not (dry and on_water) then push(a, c, cost + 1 + (on_water and FILL_COST or 0), key) end
        end
      end
    end
  end
  stats.expanded = stats.expanded + expanded
  stats.failed = stats.failed + 1
  return nil
end

local function new_overlay() return { nodes = {}, list = {}, extra = {}, n = 0 } end

local function overlay_add(overlay, chain, out)
  for _, n in ipairs(chain) do
    local key = nkey(n[1], n[2])
    if not overlay.nodes[key] then
      overlay.nodes[key] = true
      overlay.list[#overlay.list + 1] = n
      overlay.n = overlay.n + 1
      out[#out + 1] = { i = n[1], j = n[2] }
    end
  end
end

--- The poles that supplying `fp` takes, not yet added to anything: a chain to a lattice node that covers it or, without `budget`, a
--- pole on a free tile right next to it with a chain to a lattice node within wire reach.  `wet` as in `find_path`.
--- -> chain (may be empty), the off-lattice tile or nil; nil when there is no way.
local function cover_chain(P, fp, overlay, budget, wet)
  local chain = find_path(P, cover_nodes(P, fp), overlay, wet)
  if chain then return chain, nil end
  if budget then return nil end
  -- No usable lattice node covers the entity: put a pole on a free tile right next to it
  -- and connect that pole to a lattice node within wire reach.
  local best, best_chain, best_tile
  for x = fp[1] - 1, fp[3] + 1 do
    for y = fp[2] - 1, fp[4] + 1 do
      local ring = x < fp[1] or x > fp[3] or y < fp[2] or y > fp[4]
      local on_lattice = (x - P.ox) % PITCH == 0 and (y - P.oy - NODE_DY) % PITCH == 0
      if ring and not on_lattice and pole_tile_ok(P, x, y) then
        local near, in_net = {}, false
        local ci, cj = floor((x - P.ox) / PITCH), floor((y - P.oy - NODE_DY) / PITCH)
        for i = ci, ci + 1 do
          for j = cj, cj + 1 do
            local nx, ny = node_tile(P, i, j)
            if (nx - x) * (nx - x) + (ny - y) * (ny - y) <= WIRE2 then
              local key = nkey(i, j)
              if P.poles[key] or overlay.nodes[key] then in_net = true else near[#near + 1] = { i, j } end
            end
          end
        end
        if in_net then
          best, best_chain, best_tile = 0, {}, { x = x, y = y }
          break
        elseif #near > 0 and not best then
          local c2 = find_path(P, near, overlay, wet)
          if c2 then best, best_chain, best_tile = #c2, c2, { x = x, y = y } end
        end
      end
    end
    if best == 0 then break end
  end
  if not best then return nil end
  return best_chain, best_tile
end

--- Extend `overlay` / `out` with the poles needed to supply footprint `fp`.  -> success.
--- `budget` (optional) limits how many poles may be added; a longer plan is cut at the
--- network end, which is still a connected step towards the target.
--- Under the landfill setting the plan is by land when land gives one of at most `P.line_max` poles (the poles' stock cap: a longer
--- line could never be paid); else it is the cheapest plan across water, if that takes fewer poles than the one by land (or there is
--- none).  `across`: the target is known to lie across water (a well the survey marked), so the search by land, which would fail, is skipped.
local function ensure_cover(P, fp, overlay, out, budget, across)
  if is_covered(P, fp, overlay) then return true end
  local chain, tile
  if not P.landfill then
    chain, tile = cover_chain(P, fp, overlay, budget)
  else
    if not across then chain, tile = cover_chain(P, fp, overlay, budget, false) end
    if not chain or #chain > P.line_max then
      local c2, t2 = cover_chain(P, fp, overlay, budget, true)
      if c2 and (not chain or #c2 < #chain) then chain, tile = c2, t2 end
    end
  end
  if not chain then return false end
  if budget and #chain > budget then
    local cut = {}
    for k = 1, budget do cut[k] = chain[k] end
    chain = cut
  end
  overlay_add(overlay, chain, out)
  if tile then
    overlay.extra[#overlay.extra + 1] = tile
    out[#out + 1] = { x = tile.x, y = tile.y }
  end
  return true
end

-- ------------------------------------------------------------------ what a pole line can reach
--- The lattice nodes a pole line can reach from the spawn inside the square of `R` tiles around `o`: the 4-connected component, over
--- nodes a pole can stand on, of the first usable node of the spiral of blocks (where the network's first pole goes).  Water is what
--- cuts it: a node on water holds no pole, and `find_path` walks from node to node.  -> set [node key] = true, its size; nil when no
--- node near the spawn can hold a pole (nothing is known about reach then).  `dry`: over land only, also under `P.landfill` (what a
--- line reaches without a tile: the default game's reach)
function plan.reach(P, o, R, dry)
  local seen, n = {}, 0
  local qi, qj, head = {}, {}, 1
  local land_only = dry and P.landfill
  local function ok(i, j) return node_usable(P, i, j) and not (land_only and node_wet(P, i, j)) end
  for k = 1, 121 do -- the root: the first usable node around the spawn
    if ok(SPIRAL_I[k], SPIRAL_J[k]) then
      qi[1], qj[1] = SPIRAL_I[k], SPIRAL_J[k]
      seen[nkey(qi[1], qj[1])] = true
      n = 1
      break
    end
  end
  if n == 0 then return nil end
  while head <= #qi do
    local i, j = qi[head], qj[head]
    head = head + 1
    for d = 1, 4 do
      local a, c = i + (d == 1 and 1 or d == 2 and -1 or 0), j + (d == 3 and 1 or d == 4 and -1 or 0)
      local key = nkey(a, c)
      if not seen[key] then
        local x, y = node_tile(P, a, c)
        if abs(x - o.x) <= R and abs(y - o.y) <= R and ok(a, c) then
          seen[key] = true
          n = n + 1
          qi[#qi + 1], qj[#qj + 1] = a, c
        end
      end
    end
  end
  return seen, n
end

--- Can footprint `fp` be supplied by a pole line from the spawn, `reach` being `plan.reach`'s set?  The two ways of `ensure_cover`: a
--- lattice node whose supply square touches it, or a pole on a free tile next to it that a lattice node is within wire reach of.
function plan.reachable(P, reach, fp)
  for _, nd in ipairs(cover_nodes(P, fp)) do
    if reach[nkey(nd[1], nd[2])] then return true end
  end
  for x = fp[1] - 1, fp[3] + 1 do
    for y = fp[2] - 1, fp[4] + 1 do
      local ring = x < fp[1] or x > fp[3] or y < fp[2] or y > fp[4]
      local on_lattice = (x - P.ox) % PITCH == 0 and (y - P.oy - NODE_DY) % PITCH == 0
      if ring and not on_lattice and pole_tile_ok(P, x, y) then
        local ci, cj = floor((x - P.ox) / PITCH), floor((y - P.oy - NODE_DY) / PITCH)
        for i = ci, ci + 1 do
          for j = cj, cj + 1 do
            local nx, ny = node_tile(P, i, j)
            if (nx - x) * (nx - x) + (ny - y) * (ny - y) <= WIRE2 and reach[nkey(i, j)] then return true end
          end
        end
      end
    end
  end
  return false
end

-- ------------------------------------------------------------------ district classes
--- Footprint class of a machine that only needs room: greedy packing of w x h slots into a
--- 7x7 block around the node tile; footprints wider than 6 tiles take a square of blocks.
function plan.class(P, w, h)
  local key = w .. "x" .. h
  local c = P.cls[key]
  if c then return c end
  c = { key = key, w = w, h = h, ptr = 1, slots = {} }
  local n = ceil((max(w, h) + 1) / PITCH)
  c.n = n
  if n == 1 then
    local occ = { [NODE_DY * PITCH] = true } -- (0, NODE_DY)
    for dy = 0, PITCH - h do
      for dx = 0, PITCH - w do
        local free = true
        for y = dy, dy + h - 1 do
          for x = dx, dx + w - 1 do
            if occ[y * PITCH + x] then free = false end
          end
        end
        if free then
          for y = dy, dy + h - 1 do
            for x = dx, dx + w - 1 do occ[y * PITCH + x] = true end
          end
          c.slots[#c.slots + 1] = { dx, dy }
        end
      end
    end
  else
    c.slots[1] = { 1, NODE_DY + 1 }
  end
  P.cls[key] = c
  P.bad[key] = {}
  P.hold_slot[key] = {}
  return c
end

--- The footprint class of a job skill's cell (docs/EXECUTOR.md section 14): one slot per block, the whole block but the node column
--- (PITCH - 1 tiles wide, PITCH tall, right of the pole node), so that the pole node's supply area reaches the left columns.
function plan.cell_class(P)
  local key = "cell"
  local c = P.cls[key]
  if c then return c end
  c = { key = key, w = PITCH - 1, h = PITCH, ptr = 1, n = 1, slots = { { 1, 0 } } }
  P.cls[key] = c
  P.bad[key] = {}
  P.hold_slot[key] = {}
  return c
end

local function block_available(P, c, i, j)
  for a = i, i + c.n - 1 do
    for b = j, j + c.n - 1 do
      local blk = P.blocks[nkey(a, b)]
      if blk and (c.n > 1 or blk.t ~= c.key) then return false end
    end
  end
  return true
end

local function slot_fp(P, c, i, j, s)
  local bx, by = block_origin(P, i, j)
  local x0, y0 = bx + c.slots[s][1], by + c.slots[s][2]
  return { x0, y0, x0 + c.w - 1, y0 + c.h - 1 }
end

local function district_slot_ok(P, c, name, fp)
  local pos = { (fp[1] + fp[3] + 1) / 2, (fp[2] + fp[4] + 1) / 2 }
  return ghost_ok(P, name, pos) and no_water(P, fp[1], fp[2], fp[3], fp[4]) and no_resource(P, fp[1], fp[2], fp[3], fp[4])
end

--- Iterate the free slots of class `c` in allocation order, calling fn(site) until it returns
--- true.  Advances c.ptr past blocks that can never serve the class again.
local function scan_district(P, c, name, fn, max_blocks)
  local bad = P.bad[c.key]
  local hold = P.hold_slot[c.key]
  local now = game.tick
  local seen = 0
  local idx = c.ptr
  local total = #SPIRAL_I
  while idx <= total do
    local i, j = SPIRAL_I[idx], SPIRAL_J[idx]
    local usable = false
    if block_available(P, c, i, j) then
      local key = nkey(i, j)
      local blk = P.blocks[key]
      for s = 1, #c.slots do
        local sk = key * 16 + s
        if not (blk and blk.used[s]) and not bad[sk] then
          local fp = slot_fp(P, c, i, j, s)
          if hold[sk] and hold[sk] > now then
            usable = true -- enemies stood here a moment ago: not now, but the block stays in play
          elseif district_slot_ok(P, c, name, fp) then
            usable = true
            if fn({ kind = "district", cls = c, i = i, j = j, s = s, idx = idx, fp = fp, name = name,
                    pos = { (fp[1] + fp[3] + 1) / 2, (fp[2] + fp[4] + 1) / 2 }, dir = NORTH }) then
              return true
            end
          else
            bad[sk] = true
          end
        end
      end
    end
    if not usable and idx == c.ptr then c.ptr = idx + 1 end
    if usable then
      seen = seen + 1
      if max_blocks and seen >= max_blocks then return false end
    end
    idx = idx + 1
  end
  return false
end

--- The next slot for a machine of footprint class `c`.  With `prefer_covered`, a slot that an
--- existing pole already supplies is taken if one exists among the next few blocks.
function plan.district_site(P, c, name, prefer_covered)
  local first, covered
  scan_district(P, c, name, function(site)
    first = first or site
    if not prefer_covered then return true end
    if is_covered(P, site.fp, nil) then covered = site; return true end
    return false
  end, prefer_covered and 6 or nil)
  return covered or first
end

--- Up to `n` upcoming free slots of class `c` (for pre-wiring engine slots).
function plan.peek_slots(P, c, name, n)
  local out = {}
  scan_district(P, c, name, function(site)
    out[#out + 1] = site
    return #out >= n
  end, n)
  return out
end

-- ------------------------------------------------------------------ ore / wells / shore
local function drill_site(P, rec, machine, w)
  local bx, by = block_origin(P, rec.i, rec.j)
  local sl = DRILL_SLOTS[rec.s]
  local x0, y0
  if w == 3 then x0, y0 = bx + sl.ex, by + sl.ey else x0, y0 = bx + sl.bx, by + sl.by end
  local fp = { x0, y0, x0 + w - 1, y0 + w - 1 }
  return { kind = "ore", rec = rec, fp = fp, name = machine, dir = sl.dir,
           pos = { x0 + w / 2, y0 + w / 2 }, chest = { x = bx + sl.cx, y = by + sl.cy } }
end

local function ore_under(P, res, x0, y0, x1, y1)
  local total = 0
  for _, e in ipairs(P.surface.find_entities_filtered{
    area = { { x0 + 0.1, y0 + 0.1 }, { x1 + 0.9, y1 + 0.9 } }, name = res }) do
    total = total + e.amount
  end
  return total
end

--- Next drill slot on `res` for a drill of tile width `w` (2: burner, 3: electric).  With
--- `accept`, the first usable slot for which accept(site) is true (others are left alone).
function plan.ore_site(P, res, machine, w, min_amount, accept)
  local list = P.ore[res]
  if not list then return nil end
  local pkey = res .. ":" .. w
  local ptr = P.ore_ptr[pkey] or 1
  local idx = ptr
  local passed = 0
  while idx <= #list do
    local rec = list[idx]
    local dead_for_w = (w == 3 and rec.dead3) or (w == 2 and rec.dead2)
    local keep = false -- usable, but not accepted by the caller
    if not rec.used and not dead_for_w and rec.hold and rec.hold > game.tick then
      keep = true -- enemies stood here a moment ago (plan.hold_site)
    elseif not rec.used and not dead_for_w then
      local site = drill_site(P, rec, machine, w)
      local fp = site.fp
      -- what is really left under the drill's mining area right now?
      local left
      if w == 3 then left = ore_under(P, res, fp[1] - 1, fp[2] - 1, fp[3] + 1, fp[4] + 1)
      else left = ore_under(P, res, fp[1], fp[2], fp[3], fp[4]) end
      local ok = left >= min_amount
        and ghost_ok(P, machine, site.pos, site.dir)
        and no_water(P, fp[1], fp[2], fp[3], fp[4])
        and ghost_ok(P, "wooden-chest", { site.chest.x + 0.5, site.chest.y + 0.5 })
        and not P.surface.get_tile(site.chest.x, site.chest.y).collides_with("water_tile")
      if ok then
        if not accept or accept(site) then
          P.ore_ptr[pkey] = ptr
          return site
        end
        keep = true
        passed = passed + 1
        if passed >= 60 then break end
      else
        if w == 3 then rec.dead3 = true else rec.dead2 = true end
        if rec.dead2 and rec.dead3 and not rec.counted_dead then
          rec.counted_dead = true
          P.spots[res] = P.spots[res] - 1
        end
      end
    end
    if idx == ptr and not keep then ptr = ptr + 1 end
    idx = idx + 1
  end
  P.ore_ptr[pkey] = ptr
  return nil
end

function plan.well_site(P, machine)
  for _, w in ipairs(P.wells) do
    if not w.used and not w.bad and not (w.hold and w.hold > game.tick) then
      if w.e.valid and ghost_ok(P, machine, w.e.position) then
        local x, y = floor(w.e.position.x), floor(w.e.position.y)
        return { kind = "well", rec = w, fp = { x - 1, y - 1, x + 1, y + 1 }, name = machine,
                 pos = { w.e.position.x, w.e.position.y }, dir = NORTH }
      end
      w.bad = true
      P.spots["crude-oil"] = P.spots["crude-oil"] - 1
    end
  end
  return nil
end

function plan.offshore_site(P, machine)
  for _, o in ipairs(P.offshore) do
    if not o.used and not o.bad and not (o.hold and o.hold > game.tick) then
      local pos = { o.x + 0.5, o.y + 0.5 }
      if ghost_ok(P, machine, pos, o.dir) and not P.surface.get_tile(o.x, o.y).collides_with("water_tile") then
        return { kind = "offshore", rec = o, fp = { o.x, o.y, o.x, o.y }, name = machine, pos = pos, dir = o.dir }
      end
      o.bad = true
    end
  end
  return nil
end

-- ------------------------------------------------------------------ pole plans
--- The part of every consumer's pole plan that does not depend on its own site: hook up the
--- pending machines (engines without supply) and pre-wire one node towards the next free
--- engine slots.  -> overlay, list of poles
function plan.base_plan(P, engine_cls, engine_name, lookahead)
  local overlay, out = new_overlay(), {}
  -- poles that enemies destroyed go back first: the network is planned as if it were whole
  for _, b in ipairs(P.broken) do
    if b.i then
      overlay_add(overlay, { { b.i, b.j } }, out)
    else
      overlay.extra[#overlay.extra + 1] = { x = b.x, y = b.y }
      out[#out + 1] = { x = b.x, y = b.y }
    end
  end
  for _, m in ipairs(P.pending) do
    ensure_cover(P, m.fp, overlay, out)
  end
  if engine_cls and lookahead > 0 and (P.n_poles > 0 or overlay.n > 0) then
    local before = #out
    for _, site in ipairs(plan.peek_slots(P, engine_cls, engine_name, lookahead)) do
      if #out > before then break end
      ensure_cover(P, site.fp, overlay, out, 1)
    end
  end
  return overlay, out
end

--- Poles that supplying `fp` needs on top of the base plan.  -> list (possibly empty) or nil.
function plan.site_plan(P, fp, base_overlay, across)
  -- work on a shallow extension of the base overlay so that classes do not see each other
  local overlay = { nodes = setmetatable({}, { __index = base_overlay.nodes }), list = {}, extra = {}, n = base_overlay.n }
  for k, n in ipairs(base_overlay.list) do overlay.list[k] = n end
  for k, ex in ipairs(base_overlay.extra) do overlay.extra[k] = ex end
  local out = {}
  if ensure_cover(P, fp, overlay, out, nil, across) then return out end
  return nil
end

--- Poles that the cell of block (i, j) needs on top of the base plan: its OWN node, which supplies the cell's left columns (a neighbouring
--- pole that merely touches the footprint would leave the inserters unpowered).  -> list (possibly empty) or nil.
function plan.node_plan(P, i, j, base_overlay)
  local overlay = { nodes = setmetatable({}, { __index = base_overlay.nodes }), list = {}, extra = {}, n = base_overlay.n }
  for k, n in ipairs(base_overlay.list) do overlay.list[k] = n end
  for k, ex in ipairs(base_overlay.extra) do overlay.extra[k] = ex end
  local out = {}
  local key = nkey(i, j)
  if P.poles[key] or overlay.nodes[key] then return out end
  local chain = find_path(P, { { i, j } }, overlay)
  if not chain then return nil end
  overlay_add(overlay, chain, out)
  return out
end

-- ------------------------------------------------------------------ building
--- Could a free-standing entity (a turret) go on footprint `fp`?  Not on water, on ore, on a
--- pole node, or where the game refused before.
function plan.spot_ok(P, name, fp, pos, dir)
  if P.bad_spot[fp[1] * 65536 + fp[2]] then return false end
  local held = P.hold_spot[fp[1] * 65536 + fp[2]]
  if held and held > game.tick then return false end
  for x = fp[1], fp[3] do
    for y = fp[2], fp[4] do
      if (x - P.ox) % PITCH == 0 and (y - P.oy - NODE_DY) % PITCH == 0 then return false end
    end
  end
  return ghost_ok(P, name, pos, dir) and no_water(P, fp[1], fp[2], fp[3], fp[4]) and no_resource(P, fp[1], fp[2], fp[3], fp[4])
end

--- Count one tree or rock that is about to be removed for a site.
function plan.count_cleared(P, e)
  if e.type == "tree" then P.cleared.trees = P.cleared.trees + 1 else P.cleared.rocks = P.cleared.rocks + 1 end
end

--- Remove what a player would clear by hand before building: trees and rocks.
local function clear_area(P, x0, y0, x1, y1)
  for _, e in ipairs(P.surface.find_entities_filtered{
    area = { { x0 + 0.05, y0 + 0.05 }, { x1 + 0.95, y1 + 0.95 } }, type = { "tree", "simple-entity" } }) do
    plan.count_cleared(P, e)
    e.destroy()
  end
end

local function move_character_away(P, char, x0, y0, x1, y1)
  if not (char and char.valid) then return end
  local p = char.position
  if p.x >= x0 - 1 and p.x <= x1 + 2 and p.y >= y0 - 1 and p.y <= y1 + 2 then
    local bx, by = block_origin(P, 0, 0)
    local to = P.surface.find_non_colliding_position("character", { bx + 3.5, by + 3.5 }, 40, 0.5)
    if to then char.teleport(to) end
  end
end

--- Lattice tiles under a new entity can no longer hold poles.
local function block_nodes_under(P, fp)
  local i0, i1 = ceil((fp[1] - P.ox) / PITCH), floor((fp[3] - P.ox) / PITCH)
  local j0, j1 = ceil((fp[2] - P.oy - NODE_DY) / PITCH), floor((fp[4] - P.oy - NODE_DY) / PITCH)
  for i = i0, i1 do
    for j = j0, j1 do P.node_ok[nkey(i, j)] = false end
  end
end

--- Can the site really be built on right now (after clearing trees and rocks)?
function plan.prepare_site(P, site, char)
  local fp = site.fp
  clear_area(P, fp[1], fp[2], fp[3], fp[4])
  move_character_away(P, char, fp[1], fp[2], fp[3], fp[4])
  if site.chest then
    clear_area(P, site.chest.x, site.chest.y, site.chest.x, site.chest.y)
    move_character_away(P, char, site.chest.x, site.chest.y, site.chest.x, site.chest.y)
  end
  if not P.surface.can_place_entity{ name = site.name, position = site.pos, direction = site.dir, force = P.force,
                                     build_check_type = MANUAL } then
    return false
  end
  if site.chest and not P.surface.can_place_entity{ name = "wooden-chest", position = { site.chest.x + 0.5, site.chest.y + 0.5 },
                                                    force = P.force, build_check_type = MANUAL } then
    return false
  end
  return true
end

--- Mark a site as unusable (the game refused it) so that the planner moves on.
function plan.reject_site(P, site)
  if site.kind == "district" then
    P.bad[site.cls.key][nkey(site.i, site.j) * 16 + site.s] = true
  elseif site.kind == "ore" then
    local rec = site.rec
    if site.fp[3] - site.fp[1] == 2 then rec.dead3 = true else rec.dead2 = true end
    if rec.dead2 and rec.dead3 and not rec.counted_dead then
      rec.counted_dead = true
      P.spots[rec.res] = P.spots[rec.res] - 1
    end
  elseif site.kind == "well" then
    site.rec.bad = true
    P.spots["crude-oil"] = P.spots["crude-oil"] - 1
  elseif site.kind == "turret" then
    P.bad_spot[site.fp[1] * 65536 + site.fp[2]] = true
  else
    site.rec.bad = true
  end
  P.version = P.version + 1
end

--- Enemy units stand on `site`: leave it alone until tick `until_tick` (it is neither offered nor
--- marked unusable) so that the planner offers the next one.  Around a drill slot the other
--- drill slots within `radius` tiles are held too - a drill next to a pack of biters is their
--- next meal.
function plan.hold_site(P, site, until_tick, radius)
  if site.kind == "district" then
    P.hold_slot[site.cls.key][nkey(site.i, site.j) * 16 + site.s] = until_tick
  elseif site.kind == "ore" then
    site.rec.hold = until_tick
    local x, y, r = site.fp[1], site.fp[2], (radius or 0) + PITCH
    for _, list in pairs(P.ore) do
      for _, rec in ipairs(list) do
        if not rec.used then
          local bx, by = block_origin(P, rec.i, rec.j)
          if abs(bx - x) <= r and abs(by - y) <= r then rec.hold = until_tick end
        end
      end
    end
  elseif site.kind == "turret" then
    P.hold_spot[site.fp[1] * 65536 + site.fp[2]] = until_tick
  else
    site.rec.hold = until_tick
  end
  P.hold[#P.hold + 1] = until_tick
  P.version = P.version + 1
end

--- Holds that have run out make their sites available again: the plans have to be recomputed.
function plan.release_holds(P)
  local now, changed = game.tick, false
  while P.hold[1] and P.hold[1] <= now do
    table.remove(P.hold, 1)
    changed = true
  end
  if changed then P.version = P.version + 1 end
end

--- Book-keeping after the entity has been created on `site`.
function plan.commit_site(P, site)
  if site.kind == "district" then
    local c = site.cls
    for a = site.i, site.i + c.n - 1 do
      for b = site.j, site.j + c.n - 1 do
        local key = nkey(a, b)
        P.blocks[key] = P.blocks[key] or { t = c.key, used = {} }
      end
    end
    P.blocks[nkey(site.i, site.j)].used[site.s] = true
  elseif site.kind == "ore" then
    site.rec.used = true
    if not site.rec.counted_dead then P.spots[site.rec.res] = P.spots[site.rec.res] - 1 end
  elseif site.kind == "well" then
    site.rec.used = true
    P.spots["crude-oil"] = P.spots["crude-oil"] - 1
  elseif site.rec then
    site.rec.used = true
  end
  block_nodes_under(P, site.fp)
  P.version = P.version + 1
end

--- Place the poles of a plan (network side first).  -> number placed, number that failed.
--- Landfill tiles the poles of `poles` take: its lattice nodes on water that hold no pole yet (`P.landfill` only).
function plan.fill_count(P, poles)
  if not P.landfill then return 0 end
  local n = 0
  for _, p in ipairs(poles) do
    if p.i and not P.poles[nkey(p.i, p.j)] and node_wet(P, p.i, p.j) then n = n + 1 end
  end
  return n
end

--- -> poles placed, landfill tiles laid under them (`P.landfill`: a lattice node on water gets a tile of the item's first)
function plan.place_poles(P, poles, pole_name, char)
  local placed, failed, filled = 0, 0, 0
  for _, p in ipairs(poles) do
    local x, y, key
    if p.i then
      x, y = node_tile(P, p.i, p.j)
      key = nkey(p.i, p.j)
    else
      x, y = p.x, p.y
    end
    local e
    if not (key and P.poles[key]) then
      clear_area(P, x, y, x, y)
      move_character_away(P, char, x, y, x, y)
      if key and P.landfill and node_wet(P, p.i, p.j) then -- the tile the item places, as a player lays it
        P.surface.set_tiles({ { name = prototypes.item[P.landfill].place_as_tile_result.result.name, position = { x, y } } }, true)
        filled = filled + 1
      end
      if P.surface.can_place_entity{ name = pole_name, position = { x + 0.5, y + 0.5 }, force = P.force, build_check_type = MANUAL } then
        e = P.surface.create_entity{ name = pole_name, position = { x + 0.5, y + 0.5 }, force = P.force }
      end
      if e then
        placed = placed + 1
        if key then
          P.poles[key] = e
          P.pole_list[#P.pole_list + 1] = { p.i, p.j }
          P.n_poles = P.n_poles + 1
          P.unit_node[e.unit_number] = { i = p.i, j = p.j }
        else
          P.extra[#P.extra + 1] = { x = x, y = y, e = e }
          P.unit_node[e.unit_number] = { x = x, y = y }
          block_nodes_under(P, { x, y, x, y })
        end
        if not (P.any_pole and P.any_pole.valid) then P.any_pole = e end
        for k = #P.broken, 1, -1 do -- a destroyed pole has been put back
          local b = P.broken[k]
          if (key and b.i == p.i and b.j == p.j) or (not key and b.x == x and b.y == y) then table.remove(P.broken, k) end
        end
      else
        failed = failed + 1
        -- an enemy standing on the tile blocks it only for now
        local unit_there = P.surface.count_entities_filtered{ area = { { x, y }, { x + 1, y + 1 } }, type = "unit", limit = 1 } > 0
        if key and not unit_there then P.node_ok[key] = false end
        break -- the rest of the chain would not be connected
      end
    end
  end
  P.version = P.version + 1
  return placed, failed, filled
end

--- A pole has been destroyed (unit number `unit`): forget it and remember to put it back.
--- -> true when the unit was one of the executor's poles.
function plan.pole_lost(P, unit)
  local n = P.unit_node[unit]
  if not n then return false end
  P.unit_node[unit] = nil
  if n.i then
    local key = nkey(n.i, n.j)
    P.poles[key] = nil
    for k = #P.pole_list, 1, -1 do
      if P.pole_list[k][1] == n.i and P.pole_list[k][2] == n.j then table.remove(P.pole_list, k) end
    end
    P.n_poles = P.n_poles - 1
    P.broken[#P.broken + 1] = { i = n.i, j = n.j }
  else
    for k = #P.extra, 1, -1 do
      if P.extra[k].x == n.x and P.extra[k].y == n.y then table.remove(P.extra, k) end
    end
    P.broken[#P.broken + 1] = { x = n.x, y = n.y }
  end
  P.version = P.version + 1
  return true
end

--- Any pole of the network that still stands (for reading the network's statistics).
function plan.live_pole(P)
  if P.any_pole and P.any_pole.valid then return P.any_pole end
  P.any_pole = nil
  for _, e in pairs(P.poles) do
    if e.valid then
      P.any_pole = e
      return e
    end
  end
  for _, ex in ipairs(P.extra) do
    if ex.e and ex.e.valid then
      P.any_pole = ex.e
      return ex.e
    end
  end
  return nil
end

--- The machine on `site` is gone: the slot / well / shore position can be used again.
function plan.free_site(P, site)
  local fp = site.fp
  if site.kind == "district" then
    local c = site.cls
    if c.n > 1 then
      for a = site.i, site.i + c.n - 1 do
        for b = site.j, site.j + c.n - 1 do P.blocks[nkey(a, b)] = nil end
      end
    else
      local blk = P.blocks[nkey(site.i, site.j)]
      if blk and blk.used then blk.used[site.s] = nil end
    end
    if site.idx and site.idx < c.ptr then c.ptr = site.idx end
  elseif site.kind == "ore" then
    local rec = site.rec
    if rec.used then
      rec.used = false
      if not rec.counted_dead then P.spots[rec.res] = P.spots[rec.res] + 1 end
    end
    for _, w in ipairs({ 2, 3 }) do
      local pkey = rec.res .. ":" .. w
      if rec.idx and P.ore_ptr[pkey] and rec.idx < P.ore_ptr[pkey] then P.ore_ptr[pkey] = rec.idx end
    end
  elseif site.kind == "well" then
    if site.rec.used then
      site.rec.used = false
      P.spots["crude-oil"] = P.spots["crude-oil"] + 1
    end
  elseif site.rec then
    site.rec.used = false
  end
  -- lattice tiles that were under the machine can hold poles again
  local i0, i1 = ceil((fp[1] - P.ox) / PITCH), floor((fp[3] - P.ox) / PITCH)
  local j0, j1 = ceil((fp[2] - P.oy - NODE_DY) / PITCH), floor((fp[4] - P.oy - NODE_DY) / PITCH)
  for i = i0, i1 do
    for j = j0, j1 do P.node_ok[nkey(i, j)] = nil end
  end
  for k = #P.pending, 1, -1 do
    local q = P.pending[k].fp
    if q[1] == fp[1] and q[2] == fp[2] and q[3] == fp[3] and q[4] == fp[4] then table.remove(P.pending, k) end
  end
  P.version = P.version + 1
end

--- Drop pending machines that are supplied by now.
function plan.settle_pending(P)
  local keep = {}
  for _, m in ipairs(P.pending) do
    if not is_covered(P, m.fp, nil) then keep[#keep + 1] = m end
  end
  P.pending = keep
end

return plan
