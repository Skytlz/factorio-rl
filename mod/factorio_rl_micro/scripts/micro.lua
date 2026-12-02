-- Skill-level ("micro") arenas: many small, isolated build sites on one surface.
--
-- Every arena is a W x H patch of lab tiles surrounded by out-of-map tiles.  An episode
-- places a handful of entities (one per step) and then lets the real game run; nothing is
-- simulated here - mining, dropping, burning fuel and smelting are done by the engine.
--
-- Throughput rules of this file:
--   * one RCON call handles all arenas of the server (ops "reset", "step", "collect"),
--   * replies are fixed-width hex strings (measured: helpers.table_to_json needs about 2.3 us
--     per number, string.format with ten "%04x" per call 0.12 us),
--   * action masks are real surface.can_place_entity results, cached per anchor tile and
--     re-queried only for the anchors whose footprint a change can touch
--     (op "mask_check" recomputes every action from scratch for the tests).
--
-- game.speed and tick stepping are owned by the launcher (FactorioInstance.run_ticks); this
-- mod only keeps the game tick-paused.
--
-- Build check: masks use can_place_entity's default check (ghost_revive: collisions with
-- tiles and entities).  The "manual" check is deliberately not offered: it additionally
-- demands ore under a mining drill (the agent is supposed to learn that) and it reports
-- "placeable" for a drill on top of an identical drill with another direction (a player's
-- click would rotate it).  create_entity itself never refuses an overlapping placement - it
-- stacks the entities (observed) - so "step" builds only where the cached mask allows it.
--
-- Coordinates: an arena's tiles are (0..W-1, 0..H-1) relative to its origin; an entity is
-- addressed by the tile of its top-left corner ("anchor").  Directions: 0 N, 1 E, 2 S, 3 W.
local bridge = require("scripts.bridge")

local floor, ceil, max, min = math.floor, math.ceil, math.max, math.min
local sub, byte, fmt, rep = string.sub, string.byte, string.format, string.rep
local concat, unpack = table.concat, table.unpack or unpack

local DIRS = { defines.direction.north, defines.direction.east, defines.direction.south, defines.direction.west }
local DIR_INDEX = {
  [defines.direction.north] = 0, [defines.direction.east] = 1,
  [defines.direction.south] = 2, [defines.direction.west] = 3,
}
local CHECK = defines.build_check_type.ghost_revive
local POW = {}
for i = 0, 31 do POW[i] = 2 ^ i end

local NONE = 255 -- "no value" in a record byte
local OFFSET = 8 -- drop / pickup tiles are sent as tile + OFFSET (they may lie outside the arena)
-- record = status, type, x, y, direction, drop x, drop y, pickup x, pickup y, resources in reach
local REC_FMT = rep("%02x", 10)
local REC_DONE = fmt(REC_FMT, 1, NONE, NONE, NONE, NONE, NONE, NONE, NONE, NONE, 0)
local REC_INVALID = fmt(REC_FMT, 2, NONE, NONE, NONE, NONE, NONE, NONE, NONE, NONE, 0)

local micro = {}

local function state()
  local M = storage.micro
  if not M then error("micro: call the 'setup' op first") end
  return M
end

-- ------------------------------------------------------------------------------- masks

--- Real can_place_entity for every anchor of entity type `t` in arena `ar` -> row bitmasks.
local function full_rows(M, ar, t, rows)
  local T = M.types[t]
  local arg, pos, cp = T.cp_arg, T.cp_arg.position, M.surface.can_place_entity
  local W = M.W
  for y = 0, M.H - 1 do
    local row = 0
    pos[2] = ar.oy + y + T.hh
    for x = 0, W - 1 do
      pos[1] = ar.ox + x + T.hw
      if cp(arg) then row = row + POW[x] end
    end
    rows[y + 1] = row
  end
  return rows
end

--- Something now occupies tiles [x0..x1] x [y0..y1]: re-ask the game about every anchor of
--- type `t` that is still free and whose footprint touches that box.  -> true if any changed.
local function refresh(M, ar, t, x0, x1, y0, y1)
  local T = M.types[t]
  local rows = ar.rows[t]
  local arg, pos, cp = T.cp_arg, T.cp_arg.position, M.surface.can_place_entity
  local ax0, ax1 = max(0, x0 - T.w + 1), min(M.W - 1, x1)
  local changed = false
  for y = max(0, y0 - T.h + 1), min(M.H - 1, y1) do
    local row = rows[y + 1]
    local new = row
    pos[2] = ar.oy + y + T.hh
    for x = ax0, ax1 do
      local bit = POW[x]
      if row % (bit + bit) >= bit then
        pos[1] = ar.ox + x + T.hw
        if not cp(arg) then new = new - bit end
      end
    end
    if new ~= row then
      rows[y + 1] = new
      changed = true
    end
  end
  return changed
end

-- ------------------------------------------------------------------------------- setup

--- Create the surface and the arena grid.  Request:
---   n, cols, size (W = H), gap,
---   types = { {name, dirs (1 or 4), count, fuel}, ... }, fuel_item, ore, ore_unit, product
local function setup(req)
  local old = storage.micro
  local gen = (old and old.gen or 0) + 1
  if old and old.surface and old.surface.valid then game.delete_surface(old.surface) end
  storage.micro = nil

  local W, H = req.size, req.size
  local gap = req.gap or 4
  local n, cols = req.n, req.cols
  local nrows = ceil(n / cols)
  local px, py = W + gap, H + gap
  if type(n) ~= "number" or n < 1 or type(cols) ~= "number" or cols < 1 then error("micro: bad arena count") end
  if type(req.types) ~= "table" or #req.types == 0 then error("micro: no entity types given") end
  if W > 16 then error("micro: arena size > 16 is not supported by the mask encoding") end
  if gap < 4 then error("micro: gap must be >= 4 tiles") end

  local surface = game.create_surface("micro-" .. gen, { width = 0, height = 0 })
  surface.generate_with_lab_tiles = true
  local ex, ey = cols * px, nrows * py
  surface.request_to_generate_chunks({ ex / 2, ey / 2 }, ceil(max(ex, ey) / 64) + 1)
  surface.force_generate_chunk_requests()
  for _, e in pairs(surface.find_entities_filtered({})) do e.destroy() end
  game.map_settings.pollution.enabled = false -- no enemies: pollution cannot matter, only costs time
  game.tick_paused = true

  -- everything that is not an arena tile becomes out-of-map (nothing can be built there)
  local tiles, k = {}, 0
  for ty = -gap, ey - 1 do
    local row_in = ty >= 0 and (ty % py) < H
    local base = floor(ty / py) * cols
    for tx = -gap, ex - 1 do
      local inside = row_in and tx >= 0 and (tx % px) < W and (base + floor(tx / px)) < n
      if not inside then
        k = k + 1
        tiles[k] = { name = "out-of-map", position = { tx, ty } }
      end
    end
  end
  surface.set_tiles(tiles, false)

  local M = {
    gen = gen, surface = surface, n = n, cols = cols, W = W, H = H, gap = gap,
    ore_name = req.ore or "iron-ore", ore_unit = req.ore_unit or 40, product = req.product or "iron-plate",
    rowfmt = rep("%04x", H), types = {}, chan_t = {}, chan_d = {}, arenas = {}, resets = 0, steps = 0,
  }
  M.ore_arg = { name = M.ore_name, position = { 0, 0 }, amount = 1, enable_tree_removal = false, enable_cliff_removal = false, snap_to_tile_center = true }
  M.count_arg = { area = { { 0, 0 }, { 0, 0 } }, type = "resource" }

  local fuel_item = req.fuel_item or "coal"
  for t, spec in ipairs(req.types) do
    local p = prototypes.entity[spec.name]
    if not p then error("micro: unknown entity '" .. tostring(spec.name) .. "'") end
    local T = {
      name = spec.name, kind = p.type, w = p.tile_width, h = p.tile_height, ndir = spec.dirs, count = spec.count,
      fuel = spec.fuel or 0, hw = p.tile_width / 2, hh = p.tile_height / 2,
      has_drop = (p.type == "mining-drill" or p.type == "inserter"), has_pickup = (p.type == "inserter"),
    }
    if T.fuel > 0 then T.fuel_stack = { name = fuel_item, count = T.fuel } end
    T.cp_arg = { name = T.name, position = { 0, 0 }, direction = defines.direction.north, force = "player", build_check_type = CHECK }
    T.ce_arg = { name = T.name, position = { 0, 0 }, direction = defines.direction.north, force = "player", create_build_effect_smoke = false }
    if p.type == "mining-drill" then T.radius = p.mining_drill_radius end
    M.types[t] = T
    for d = 1, T.ndir do
      M.chan_t[#M.chan_t + 1] = t
      M.chan_d[#M.chan_d + 1] = d
    end
  end
  M.nt, M.n_chan = #M.types, #M.chan_t

  for i = 1, n do
    local c, r = (i - 1) % cols, floor((i - 1) / cols)
    local ar = {
      ox = c * px, oy = r * py, rows = {}, hex = {}, base_rows = {}, base_hex = {}, inv = {},
      locked = false, crafters = {}, chests = {},
    }
    ar.find_arg = { area = { { ar.ox - 2, ar.oy - 2 }, { ar.ox + W + 2, ar.oy + H + 2 } } }
    for t = 1, M.nt do
      ar.base_rows[t] = full_rows(M, ar, t, {})
      ar.base_hex[t] = fmt(M.rowfmt, unpack(ar.base_rows[t]))
      ar.rows[t] = { unpack(ar.base_rows[t]) }
      ar.hex[t] = ar.base_hex[t]
      ar.inv[t] = M.types[t].count
    end
    ar.mask = concat(ar.hex)
    M.arenas[i] = ar
  end
  storage.micro = M

  local types = {}
  for t, T in ipairs(M.types) do
    types[t] = { name = T.name, kind = T.kind, w = T.w, h = T.h, dirs = T.ndir, count = T.count, radius = T.radius }
  end
  return {
    surface = surface.name, n = n, cols = cols, rows = nrows, size = W, gap = gap,
    types = types, n_actions = M.n_chan * W * H + 1, tiles_set = k, tick = game.tick,
    version = script.active_mods["base"],
  }
end

-- ------------------------------------------------------------------------------- reset

local function reset_arena(M, ar, ore, base)
  local surface = M.surface
  -- remove everything: our entities, the old ore, ore items that drills dropped on the ground
  local found = surface.find_entities_filtered(ar.find_arg)
  for j = 1, #found do found[j].destroy() end

  local W, H = M.W, M.H
  local cells = { byte(ore, base + 1, base + W * H) }
  local arg, ce, unit = M.ore_arg, surface.create_entity, M.ore_unit
  local pos = arg.position
  local ox, oy = ar.ox + 0.5, ar.oy + 0.5
  for k = 1, W * H do
    local b = cells[k]
    if b ~= 48 then -- '0' = no ore; '1'..'9','a'..'f' = amount level
      local c = k - 1
      pos[1] = ox + c % W
      pos[2] = oy + floor(c / W)
      arg.amount = ((b <= 57) and (b - 48) or (b - 87)) * unit
      ce(arg)
    end
  end

  -- ore does not collide with buildings: the empty arena's masks (real can_place_entity
  -- results taken at setup) are valid again
  for t = 1, M.nt do
    local rows, base_rows = ar.rows[t], ar.base_rows[t]
    for y = 1, H do rows[y] = base_rows[y] end
    ar.hex[t] = ar.base_hex[t]
    ar.inv[t] = M.types[t].count
  end
  ar.mask = concat(ar.hex)
  ar.locked = false
  ar.crafters = {}
  ar.chests = {}
end

--- Start a new episode.  Request: ore = W*H level characters per arena ('0' none, '1'..'f'
--- amount = level * ore_unit), row-major; ids = optional 0-based arena indices (default: all).
--- Reply: m = the action-mask bitmaps of the reset arenas, in the same order.
local function reset(req)
  local M = state()
  local ore, ids = req.ore, req.ids
  local WH = M.W * M.H
  local count = ids and #ids or M.n
  if #ore ~= count * WH then
    error(fmt("micro: ore string has %d characters, expected %d x %d", #ore, count, WH))
  end
  local masks = {}
  for j = 1, count do
    local ar = M.arenas[ids and (ids[j] + 1) or j]
    if not ar then error("micro: bad arena id") end
    reset_arena(M, ar, ore, (j - 1) * WH)
    masks[j] = ar.mask
  end
  M.resets = M.resets + 1
  return { m = concat(masks) }
end

-- ------------------------------------------------------------------------------- step

--- One placement per arena.  Request: a = 3 hex digits per arena (action index).
--- Reply: r = one 10-byte record per arena describing what the game did,
---        m = the updated action-mask bitmaps of every arena.
local function step(req)
  local M = state()
  local s = req.a
  local n, arenas, types = M.n, M.arenas, M.types
  if #s ~= 3 * n then error(fmt("micro: action string has %d characters, expected %d", #s, 3 * n)) end
  local chan_t, chan_d = M.chan_t, M.chan_d
  local W, WH, nt = M.W, M.W * M.H, M.nt
  local done_a = M.n_chan * WH
  local surface = M.surface
  local ce, count = surface.create_entity, surface.count_entities_filtered
  local count_arg = M.count_arg
  local lt, rb = count_arg.area[1], count_arg.area[2]
  local rowfmt = M.rowfmt
  local recs, masks = {}, {}

  for i = 1, n do
    local ar = arenas[i]
    local a = tonumber(sub(s, 3 * i - 2, 3 * i), 16)
    local rec
    if ar.locked or a == done_a then
      rec = REC_DONE -- "done placing": the arena stays locked until the next reset
      ar.locked = true
    elseif a == nil or a > done_a then
      rec = REC_INVALID
      ar.locked = true
    else
      local c = floor(a / WH)
      local cell = a - c * WH
      local x, y = cell % W, floor(cell / W)
      local t = chan_t[c + 1]
      local T = types[t]
      local bit = POW[x]
      if ar.inv[t] <= 0 or ar.rows[t][y + 1] % (bit + bit) < bit then
        rec = REC_INVALID -- nothing left of this type, or the game does not allow it there
        ar.locked = true
      else
        local arg = T.ce_arg
        local pos = arg.position
        pos[1] = ar.ox + x + T.hw
        pos[2] = ar.oy + y + T.hh
        arg.direction = DIRS[chan_d[c + 1]]
        local e = ce(arg)
        if not e then
          rec = REC_INVALID
          ar.locked = true
        else
          if T.fuel > 0 then e.get_fuel_inventory().insert(T.fuel_stack) end
          ar.inv[t] = ar.inv[t] - 1
          -- report what the game says about the new entity, not what was asked for
          local p = e.position
          local ex, ey = floor(p.x - T.hw - ar.ox + 0.5), floor(p.y - T.hh - ar.oy + 0.5)
          local dcode = (T.ndir > 1) and DIR_INDEX[e.direction] or NONE
          local dx, dy, qx, qy, ores = NONE, NONE, NONE, NONE, 0
          if T.has_drop then
            local dp = e.drop_position
            dx, dy = floor(dp.x) - ar.ox + OFFSET, floor(dp.y) - ar.oy + OFFSET
          end
          if T.has_pickup then
            local pp = e.pickup_position
            qx, qy = floor(pp.x) - ar.ox + OFFSET, floor(pp.y) - ar.oy + OFFSET
          end
          local kind = T.kind
          if kind == "mining-drill" then
            local r = T.radius
            lt[1], lt[2], rb[1], rb[2] = p.x - r, p.y - r, p.x + r, p.y + r
            ores = min(count(count_arg), 254)
          elseif kind == "furnace" or kind == "assembling-machine" then
            ar.crafters[#ar.crafters + 1] = e
          elseif kind == "container" then
            ar.chests[#ar.chests + 1] = e
          end
          rec = fmt(REC_FMT, 0, t - 1, ex, ey, dcode or NONE, dx, dy, qx, qy, ores)
          local changed = false
          for t2 = 1, nt do
            if refresh(M, ar, t2, ex, ex + T.w - 1, ey, ey + T.h - 1) then
              ar.hex[t2] = fmt(rowfmt, unpack(ar.rows[t2]))
              changed = true
            end
          end
          if changed then ar.mask = concat(ar.hex) end
        end
      end
    end
    recs[i] = rec
    masks[i] = ar.mask
  end
  M.steps = M.steps + 1
  return { r = concat(recs), m = concat(masks) }
end

-- ------------------------------------------------------------------------------- collect

--- After the evaluation window.  Reply: p = per arena 4 hex digits "products finished by the
--- arena's furnaces" + 4 hex digits "product items lying in the arena's chests".
local function collect()
  local M = state()
  local out = {}
  local product, chest_inv = M.product, defines.inventory.chest
  for i = 1, M.n do
    local ar = M.arenas[i]
    local made, stored = 0, 0
    local cr = ar.crafters
    for j = 1, #cr do
      local e = cr[j]
      if e.valid then made = made + e.products_finished end
    end
    local ch = ar.chests
    for j = 1, #ch do
      local e = ch[j]
      if e.valid then stored = stored + e.get_inventory(chest_inv).get_item_count(product) end
    end
    out[i] = fmt("%04x%04x", min(made, 65535), min(stored, 65535))
  end
  return { p = concat(out), tick = game.tick }
end

-- ------------------------------------------------------------------------------- ground truth (tests, debugging)

local STATUS_NAME = {}
for name, value in pairs(defines.entity_status) do STATUS_NAME[value] = name end

local function arena_ids(M, req)
  if req.ids then return req.ids end
  local ids = {}
  for i = 1, M.n do ids[i] = i - 1 end
  return ids
end

--- Everything the game holds inside the given arenas, read from the surface (not from this
--- mod's own bookkeeping).  Slow; meant for tests.
local function dump(req)
  local M = state()
  local out = {}
  for j, id in ipairs(arena_ids(M, req)) do
    local ar = M.arenas[id + 1]
    local ents = {}
    for _, e in pairs(M.surface.find_entities_filtered(ar.find_arg)) do
      local p = e.position
      local d = { name = e.name, type = e.type, x = p.x - ar.ox, y = p.y - ar.oy }
      if e.type == "resource" then
        d.amount = e.amount
      elseif e.type == "item-entity" then
        d.item = e.stack.name
        d.count = e.stack.count
      else
        d.direction = DIR_INDEX[e.direction]
        d.status = STATUS_NAME[e.status]
        local bb = e.bounding_box
        d.box = { bb.left_top.x - ar.ox, bb.left_top.y - ar.oy, bb.right_bottom.x - ar.ox, bb.right_bottom.y - ar.oy }
        local fuel = e.get_fuel_inventory()
        if fuel then d.fuel = fuel.get_item_count() end
        if e.type == "mining-drill" or e.type == "inserter" then
          local dp = e.drop_position
          d.drop = { dp.x - ar.ox, dp.y - ar.oy }
          d.drop_target = e.drop_target and e.drop_target.name or nil
        end
        if e.type == "inserter" then
          local pp = e.pickup_position
          d.pickup = { pp.x - ar.ox, pp.y - ar.oy }
        end
        if e.type == "mining-drill" then
          d.mining_target = e.mining_target and e.mining_target.name or nil
        end
        if e.type == "furnace" or e.type == "assembling-machine" then
          d.products_finished = e.products_finished
          d.output = e.get_inventory(defines.inventory.crafter_output).get_item_count()
          d.input = e.get_inventory(defines.inventory.crafter_input).get_item_count()
        end
        if e.type == "container" then
          d.contents = e.get_inventory(defines.inventory.chest).get_item_count(M.product)
        end
      end
      ents[#ents + 1] = d
    end
    out[j] = { id = id, entities = ents, inv = ar.inv, locked = ar.locked, origin = { ar.ox, ar.oy } }
  end
  return out
end

--- Ask the game about every single action (entity type x direction x anchor) of the given
--- arenas with fresh can_place_entity calls.  Reply per arena: bits = '0'/'1' per placement
--- action in action-index order, plus the mod's bookkeeping (inventory, locked) and the
--- cached bitmaps, so that the tests can compare the three.
local function mask_check(req)
  local M = state()
  local W, H = M.W, M.H
  local cp = M.surface.can_place_entity
  local out = {}
  for j, id in ipairs(arena_ids(M, req)) do
    local ar = M.arenas[id + 1]
    local bits = {}
    for c = 1, M.n_chan do
      local T = M.types[M.chan_t[c]]
      local arg = { name = T.name, position = { 0, 0 }, direction = DIRS[M.chan_d[c]], force = "player", build_check_type = CHECK }
      for y = 0, H - 1 do
        for x = 0, W - 1 do
          arg.position[1] = ar.ox + x + T.hw
          arg.position[2] = ar.oy + y + T.hh
          bits[#bits + 1] = cp(arg) and "1" or "0"
        end
      end
    end
    out[j] = { id = id, bits = concat(bits), inv = ar.inv, locked = ar.locked, cached = ar.mask }
  end
  return out
end

local function status()
  local M = storage.micro
  if not M then return { ready = false, tick = game.tick } end
  return {
    ready = true, tick = game.tick, n = M.n, resets = M.resets, steps = M.steps, surface = M.surface.name,
    entities = M.surface.count_entities_filtered({}), tick_paused = game.tick_paused, speed = game.speed,
  }
end

bridge.register("setup", setup)
bridge.register("reset", reset)
bridge.register("step", step)
bridge.register("collect", collect)
bridge.register("dump", dump)
bridge.register("mask_check", mask_check)
bridge.register("status", status)

-- ============================================================================= arena engine v2
-- Ops arena_setup / arena_reset / arena_step / arena_sense / arena_mark / arena_collect / arena_dump /
-- arena_mask_check / arena_status (docs/MICRO.md Part II).  Level-agnostic: entity types, channels,
-- directions, variants, footprints and the observation planes (scripts/planes.lua) come from the
-- request and from the game's own prototypes.  Everything is stored in storage.arena; the ops above
-- (storage.micro, levels 1 to 3) are untouched.
-- Unlike the old ops, the arena ops offer the build check "manual" (the player's rules, the default of the arena; see
-- docs/MICRO.md 12.3b): the old comment above about "manual" being deliberately not offered applies to levels 1 to 3 only.
local planes = require("scripts.planes")
local CODE = planes.CODE

local TILE_FREE = "lab-dark-1"
local TILE_BLOCKED = "water"
local measure         -- counters of an arena (defined with the reward window below)
local ENC             -- the plane encoder (has a metatable, so it is kept out of `storage`; rebuilt lazily after a load)

local function E(A)
  if not ENC then ENC = planes.new(A.enc_cfg) end
  return ENC
end

local function astate()
  local A = storage.arena
  if not A then error("arena: call the 'arena_setup' op first") end
  return A
end

local function geo(A, name)
  local g = A.geo[name]
  if not g then
    local p = prototypes.entity[name]
    if not p then error("arena: unknown entity '" .. tostring(name) .. "'") end
    g = { w = p.tile_width, h = p.tile_height, dir = p.supports_direction, kind = p.type }
    g.rot = g.dir and g.w ~= g.h
    g.radius = (p.type == "mining-drill") and p.mining_drill_radius or nil
    -- tiles by which the collision box sticks out of the tile footprint (an offshore pump: 1 x 1 tile, box 1.35 deep)
    local cb = p.collision_box
    local ex, ey = max(math.abs(cb.left_top.x), math.abs(cb.right_bottom.x)), max(math.abs(cb.left_top.y), math.abs(cb.right_bottom.y))
    g.margin = max(0, ceil(ex - g.w / 2 - 1e-6), ceil(ey - g.h / 2 - 1e-6))
    A.margin = max(A.margin or 0, g.margin)
    A.geo[name] = g
  end
  return g
end

--- footprint of `name` facing direction index d (0..3)
local function dims(g, d)
  if g.rot and d % 2 == 1 then return g.h, g.w end
  return g.w, g.h
end

local function mark_dirty(ar, cl, y)
  local key = cl * 64 + y
  if not ar.dirty[key] then
    ar.dirty[key] = true
    ar.dlist[#ar.dlist + 1] = key
  end
end

--- re-ask the game about the anchors of every mask class whose footprint touches tiles
--- [x0..x1] x [y0..y1]; `both`: also anchors that are not free now (an entity was removed)
local function a_refresh(A, ar, x0, x1, y0, y1, both, dep_only)
  local cp = A.surface.can_place_entity
  local cfr = A.surface.can_fast_replace
  local manual = A.manual
  local W, H = A.W, A.H
  local m2 = 2 * (A.margin or 0)   -- the box of the changed entity and the box of the anchor may each stick out
  for cl = 1, A.ncls do
    local C = A.cls[cl]
    if dep_only and not C.dep then goto next_class end
    local rows = ar.rows[cl]
    local arg = C.cp_arg
    local pos = arg.position
    local gpos = C.gr_arg and C.gr_arg.position
    local ax0, ax1 = max(0, x0 - m2 - C.w + 1), min(W - C.w, x1 + m2)
    for y = max(0, y0 - m2 - C.h + 1), min(H - C.h, y1 + m2) do
      local row = rows[y + 1]
      local new = row
      pos[2] = ar.oy + y + C.hh
      for x = ax0, ax1 do
        local bit = POW[x]
        local free = row % (bit + bit) >= bit
        if free or both then
          pos[1] = ar.ox + x + C.hw
          local ok
          if manual then   -- the player's rules (resources under a drill, the shore for a pump) and no collision
            gpos[1], gpos[2] = pos[1], pos[2]
            ok = cp(arg) and not cfr(C.gr_arg)
          else
            ok = cp(arg)
          end
          if ok and not free then new = new + bit
          elseif (not ok) and free then new = new - bit end
        end
      end
      if new ~= row then
        rows[y + 1] = new
        mark_dirty(ar, cl, y)
      end
    end
    ::next_class::
  end
end

-- ------------------------------------------------------------------------------- setup

--- items one lane of one belt tile holds at saturation, found by filling a fresh belt of the vocabulary (or the
--- first belt prototype of the game) until it takes no more; the belt is destroyed again
local function lane_capacity_of(A, types)
  local name
  for _, spec in ipairs(types) do
    local p = prototypes.entity[spec.name]
    if p and p.type == "transport-belt" then name = spec.name break end
  end
  if not name then
    for n, p in pairs(prototypes.entity) do
      if p.type == "transport-belt" then name = n break end
    end
  end
  if not name then return 4 end
  local e = A.surface.create_entity({ name = name, position = { 0.5, 0.5 }, direction = defines.direction.east, force = "player" })
  if not e then return 4 end
  local line = e.get_transport_line(1)
  local item
  for n in pairs(prototypes.item) do item = n break end -- any item
  local len, pos, last, gap = line.line_length, 1 / 64, nil, 0
  while pos < len do   -- scan the line: an item goes in wherever the game's item spacing leaves room
    if line.insert_at(pos, { name = item, count = 1 }) then
      if last then gap = max(gap, pos - last) end   -- the first items at the very back may sit closer; the widest gap is the spacing
      last = pos
    end
    pos = pos + 1 / 64
  end
  e.destroy()
  return gap > 0 and floor(len / gap + 0.5) or 4
end

--- Request: n, cols, size, gap, ore, ore_unit, fuel_item, fuel_count, free_fuel, remove,
---   types = { {name, dirs, variants = {"input","output"} | nil, count}, ... } (vocabulary order),
---   items = {names}, fluids = {names}, lane_capacity, fluid_volume = {name -> volume}
local function arena_setup(req)
  local old = storage.arena
  local gen = (old and old.gen or 0) + 1
  if old and old.surface and old.surface.valid then game.delete_surface(old.surface) end
  storage.arena = nil

  local W, H = req.size, req.size
  local gap, n, cols = req.gap or 4, req.n, req.cols
  if type(n) ~= "number" or n < 1 or n > 65535 or type(cols) ~= "number" or cols < 1 then error("arena: bad arena count") end
  if W > 32 then error("arena: size > 32 is not supported by the 32-bit mask rows") end
  if gap < 4 then error("arena: gap must be >= 4 tiles") end
  if type(req.types) ~= "table" or #req.types == 0 then error("arena: no entity types given") end
  local nrows = ceil(n / cols)
  local pad = req.margin or 0   -- opt-in: the arena is larger than the observation window by `pad` tiles on every side (docs/MICRO.md 12.11)
  if type(pad) ~= "number" or pad < 0 or pad > 32 then error("arena: bad margin") end
  local AW, AH = W + 2 * pad, H + 2 * pad
  local px, py = AW + gap, AH + gap

  local surface = game.create_surface("arena-" .. gen, { width = 0, height = 0 })
  surface.generate_with_lab_tiles = true
  local ex, ey = cols * px, nrows * py
  surface.request_to_generate_chunks({ ex / 2, ey / 2 }, ceil(max(ex, ey) / 64) + 1)
  surface.force_generate_chunk_requests()
  for _, e in pairs(surface.find_entities_filtered({})) do e.destroy() end
  game.map_settings.pollution.enabled = false
  game.tick_paused = true

  local tiles, k = {}, 0
  for ty = -gap, ey - 1 do
    local row_in = ty >= 0 and (ty % py) < AH
    local base = floor(ty / py) * cols
    for tx = -gap, ex - 1 do
      local inside = row_in and tx >= 0 and (tx % px) < AW and (base + floor(tx / px)) < n
      if not inside then
        k = k + 1
        tiles[k] = { name = "out-of-map", position = { tx, ty } }
      end
    end
  end
  surface.set_tiles(tiles, false)

  local A = {
    gen = gen, surface = surface, n = n, cols = cols, W = W, H = H, gap = gap, nrows = nrows, pad = pad,
    ore_name = req.ore or "iron-ore", ore_unit = req.ore_unit or 40,
    fuel_item = req.fuel_item or "coal", fuel_count = req.fuel_count or 0, free_fuel = req.free_fuel and true or false,
    types = {}, geo = {}, chan_t = {}, chan_d = {}, chan_v = {}, chan_cls = {}, cls = {}, arenas = {},
    resets = 0, steps = 0, rig = {},
  }
  -- build check: "manual" asks the game with the player's rules (prototype tile rules: a pump on the shore facing water,
  -- resources under a drill; items lying on the ground do not block, as for a player) and excludes the answers a click would
  -- turn into a rotate, a replace or an upgrade of an existing entity (can_fast_replace), because create_entity would stack the
  -- new entity on the old one; "ghost_revive" is the check of the old levels (collisions with tiles and entities only)
  A.manual = (req.build_check ~= "ghost_revive")
  A.check_type = A.manual and defines.build_check_type.manual or defines.build_check_type.ghost_revive
  A.ore_arg = { name = A.ore_name, position = { 0, 0 }, amount = 1, enable_tree_removal = false, enable_cliff_removal = false, snap_to_tile_center = true }
  A.count_arg = { area = { { 0, 0 }, { 0, 0 } }, type = "resource" }

  -- vocabulary, channels, mask classes
  local type_index, cls_key = {}, {}
  for t, spec in ipairs(req.types) do
    local g = geo(A, spec.name)
    local T = { name = spec.name, kind = g.kind, ndir = spec.dirs, variants = spec.variants, count = spec.count or 0,
                supports = g.dir, w = g.w, h = g.h, dir_dep = (g.kind == "offshore-pump") }
    if (g.dir and true or false) ~= (spec.dirs > 1) then
      -- the game and the data dump disagree about rotation; reported to Python, which raises
      T.dir_mismatch = true
    end
    A.types[t] = T
    type_index[spec.name] = t - 1
    for _, v in ipairs(spec.variants or { false }) do
      for d = 1, spec.dirs do
        local dn = (spec.dirs > 1) and (d - 1) or 0
        local w, h = dims(g, dn)
        local key = spec.name .. ":" .. w .. "x" .. h .. (T.dir_dep and (":" .. dn) or "")
        local cl = cls_key[key]
        if not cl then
          cl = #A.cls + 1
          cls_key[key] = cl
          A.cls[cl] = {
            t = t, w = w, h = h, hw = w / 2, hh = h / 2, dep = (g.kind == "mining-drill"), radius = g.radius,
            cp_arg = { name = spec.name, position = { 0, 0 }, direction = DIRS[dn + 1], force = "player", build_check_type = A.check_type },
          }
          if A.manual then
            -- argument of can_fast_replace: true over every entity that a click would rotate, replace or upgrade in place
            A.cls[cl].gr_arg = { name = spec.name, position = { 0, 0 }, direction = DIRS[dn + 1], force = "player" }
          end
        end
        A.chan_t[#A.chan_t + 1] = t
        A.chan_d[#A.chan_d + 1] = dn
        A.chan_v[#A.chan_v + 1] = v or false
        A.chan_cls[#A.chan_cls + 1] = cl
      end
    end
  end
  A.nt, A.n_chan, A.ncls = #A.types, #A.chan_t, #A.cls
  A.ndep = 0
  for cl = 1, A.ncls do
    if A.cls[cl].dep then A.ndep = A.ndep + 1 end
  end
  if A.ncls > 255 then error("arena: more than 255 mask classes") end
  A.remove_chan = req.remove and A.n_chan or nil   -- 0-based channel index of `remove`
  A.n_chan_total = A.n_chan + (req.remove and 1 or 0)
  A.n_actions = A.n_chan_total * W * H + 1
  if A.n_actions > 65535 then error("arena: more than 65535 actions") end

  local item_index, fluid_index = {}, {}
  for i, name in ipairs(req.items or {}) do item_index[name] = i - 1 end
  for i, name in ipairs(req.fluids or {}) do fluid_index[name] = i - 1 end
  -- the encoder object has a metatable and must not live in `storage`; only its configuration does
  local directional = {}
  for _, spec in ipairs(req.types) do directional[spec.name] = spec.dirs > 1 or nil end
  A.rig_every = max(1, req.rig_every or 1)
  -- recipes: `req.recipes` {entity name -> recipe} is set on every agent-placed entity of that name; `req.recipe_names` (list) names the
  -- RECIPE planes (docs/MICRO.md 12.11)
  A.recipes = req.recipes or {}
  local recipe_index = {}
  for i, name in ipairs(req.recipe_names or {}) do
    if not prototypes.recipe[name] then error("arena: unknown recipe '" .. tostring(name) .. "'") end
    recipe_index[name] = i - 1
  end
  for ent, rcp in pairs(A.recipes) do
    if not prototypes.recipe[rcp] then error("arena: unknown recipe '" .. tostring(rcp) .. "' for " .. tostring(ent)) end
    local fr = game.forces.player.recipes[rcp]
    if not (fr and fr.enabled) then error("arena: recipe '" .. rcp .. "' is not enabled for the player force (" .. tostring(ent) .. ")") end
  end
  -- per-sink counters (the sink chests in layout order) and the share-of-window source (docs/MICRO.md 12.11)
  A.n_sinks = req.n_sinks or 0
  A.share = req.share or {}
  A.share_types = {}
  for _, s in ipairs(A.share) do
    if s[2] ~= "working" and s[2] ~= "fuelled" then error("arena: unknown share condition '" .. tostring(s[2]) .. "'") end
    A.share_types[s[1]] = s[2]
  end
  A.share_every = max(1, req.share_every or 10)
  A.share_on = false
  A.lane_capacity = req.lane_capacity or lane_capacity_of(A, req.types)
  A.enc_cfg = { types = type_index, items = item_index, fluids = fluid_index, lane_capacity = A.lane_capacity,
                fluid_volume = req.fluid_volume or {}, directional = directional, recipes = recipe_index }
  A.open_types = { "transport-belt", "underground-belt", "splitter", "pipe", "pipe-to-ground" }
  ENC = planes.new(A.enc_cfg)
  -- planes cleared before a full re-read: plain numbers, kept in storage so that a saved game still has them
  local dyn = {}
  for i = 0, 3 do dyn[#dyn + 1] = CODE.ST + i end
  for _, c in ipairs({ CODE.FILL, CODE.OPEN_BELT, CODE.OPEN_PIPE, CODE.POWERED }) do dyn[#dyn + 1] = c end
  for i = 0, #(req.items or {}) - 1 do dyn[#dyn + 1] = CODE.ITEM + i end
  for i = 0, #(req.fluids or {}) - 1 do dyn[#dyn + 1] = CODE.FLUID + i end
  A.dyn_codes = dyn

  -- base rows: the empty arena's real can_place_entity results (identical in every arena)
  local cp = surface.can_place_entity
  local cfr = surface.can_fast_replace
  local base = {}
  for cl = 1, A.ncls do
    local C = A.cls[cl]
    local arg, pos = C.cp_arg, C.cp_arg.position
    local gr = C.gr_arg
    local rows = {}
    for y = 0, H - 1 do
      local row = 0
      pos[2] = pad + y + C.hh
      for x = 0, W - 1 do
        pos[1] = pad + x + C.hw
        -- an anchor whose footprint sticks out of the window is never allowed (with a margin the tiles beyond it are ground)
        local ok = (x + C.w <= W) and (y + C.h <= H) and cp(arg)
        if ok and gr then gr.position[1], gr.position[2] = pos[1], pos[2]; ok = not cfr(gr) end
        if ok then row = row + POW[x] end
      end
      rows[y + 1] = row
    end
    base[cl] = rows
  end
  A.base = base

  for i = 1, n do
    local c, r = (i - 1) % cols, floor((i - 1) / cols)
    local ar = {
      ox = c * px + pad, oy = r * py + pad, rows = {}, dirty = {}, dlist = {}, inv = {}, ents = {}, owner = {}, sinks = {}, share_ents = {},
      feeders = {}, drains = {}, drained = 0, locked = false, steps = 0, water = {}, base_counts = { 0, 0, 0, 0, 0 },
    }
    ar.ctx = { ai = i - 1, ox = ar.ox, oy = ar.oy, W = W, H = H }
    ar.find_arg = { area = { { ar.ox - 2 - pad, ar.oy - 2 - pad }, { ar.ox + W + 2 + pad, ar.oy + H + 2 + pad } } }
    for cl = 1, A.ncls do ar.rows[cl] = { unpack(base[cl]) } end
    for t = 1, A.nt do ar.inv[t] = A.types[t].count end
    A.arenas[i] = ar
  end
  storage.arena = A

  local types, hexrows = {}, {}
  for t, T in ipairs(A.types) do
    types[t] = { name = T.name, kind = T.kind, w = T.w, h = T.h, dirs = T.ndir, supports = T.supports or false, mismatch = T.dir_mismatch or false }
  end
  for cl = 1, A.ncls do hexrows[cl] = fmt(rep("%08x", H), unpack(base[cl])) end
  return {
    surface = surface.name, n = n, size = W, gap = gap, types = types, n_actions = A.n_actions, n_chan = A.n_chan_total,
    n_classes = A.ncls, base = concat(hexrows), tick = game.tick, version = script.active_mods["base"],
    code = CODE, chan_cls = A.chan_cls, lane_capacity = A.lane_capacity, build_check = A.manual and "manual" or "ghost_revive", margin = pad,
  }
end

-- ------------------------------------------------------------------------------- entities

local function put_fuel(A, e)
  if A.free_fuel and A.fuel_count > 0 then
    local fi = e.get_fuel_inventory()
    if fi then fi.insert({ name = A.fuel_item, count = A.fuel_count }) end
  end
end

--- create an entity with its footprint's top-left tile at (x, y); -> entity or nil
local function a_create(A, ar, name, x, y, d, variant, recipe)
  local g = geo(A, name)
  local w, h = dims(g, d)
  local arg = { name = name, position = { ar.ox + x + w / 2, ar.oy + y + h / 2 }, direction = DIRS[d + 1], force = "player",
                create_build_effect_smoke = false }
  if variant then arg.type = variant end
  local e = A.surface.create_entity(arg)
  if e and recipe then
    -- set_recipe's return value (the items it removed) is ignored: recipes are set on fresh, empty entities
    e.set_recipe(recipe)
    local r = e.get_recipe()
    if not r or r.name ~= recipe then
      error("arena: " .. name .. " did not take recipe '" .. recipe .. "' (a recipe its crafting categories cannot make)")
    end
  end
  return e
end

--- register an entity the arena knows about; emits its static planes; -> record
local function a_register(A, ar, e, agent, out)
  local ctx = ar.ctx
  local x0, y0, w, h, d = E(A):_box(e, ctx)
  local rec = { e = e, x = x0, y = y0, w = w, h = h, d = d, agent = agent, t = E(A).types[e.name] }
  ar.ents[#ar.ents + 1] = rec
  local sc = A.share_types[e.name]
  if sc then ar.share_ents[#ar.share_ents + 1] = { e = e, cond = sc } end
  if agent then
    for j = 0, h - 1 do
      for i = 0, w - 1 do ar.owner[(y0 + j) * 64 + x0 + i] = rec end
    end
  else
    for j = 0, h - 1 do
      for i = 0, w - 1 do
        local x, y = x0 + i, y0 + j
        if x >= 0 and y >= 0 and x < A.W and y < A.H then out[#out + 1] = fmt("%04x%02x%02x%02x%02x", ctx.ai, CODE.FIXED, x, y, 255) end
      end
    end
  end
  E(A):static(e, ctx, out)
  return rec
end

local function neighbours_open(A, ar, rec, out)
  local x0, y0, w, h = rec.x, rec.y, rec.w, rec.h
  local ox, oy = ar.ox, ar.oy
  local area = { { ox + x0 - 1, oy + y0 - 1 }, { ox + x0 + w + 1, oy + y0 + h + 1 } }
  local list = A.surface.find_entities_filtered({ area = area, type = A.open_types })
  for i = 1, #list do
    local e2 = list[i]
    if e2 ~= rec.e then E(A):open(e2, ar.ctx, out) end
  end
end

--- entities connected to `e` over a distance (an underground belt's pair, the other end of a pipe-to-ground)
local function partners(e)
  local list = {}
  if e.type == "underground-belt" then
    local p = e.underground_belt_neighbour
    if p then list[1] = p end
  elseif e.type == "pipe-to-ground" then
    for _, group in pairs(e.fluidbox_neighbours) do
      for _, p in ipairs(group) do list[#list + 1] = p end
    end
  end
  return list
end

local function refresh_partners(A, ar, list, out)
  for i = 1, #list do
    if list[i].valid then E(A):open(list[i], ar.ctx, out) end
  end
end

local function power_refresh(A, ar, out)
  out[#out + 1] = fmt("%04x%02x%02x%02x%02x", ar.ctx.ai, CODE.CLEAR, 0, 0, CODE.POWERED)
  local list = {}
  for i = 1, #ar.ents do
    local e = ar.ents[i].e
    if e.valid and (e.type == "electric-pole" or e.type == "electric-energy-interface") then list[#list + 1] = e end
  end
  E(A):power(list, ar.ctx, out)
end

local function a_sense(A, ar, out)
  local enc, ctx = E(A), ar.ctx
  local dyn = A.dyn_codes
  for i = 1, #dyn do out[#out + 1] = fmt("%04x%02x%02x%02x%02x", ctx.ai, CODE.CLEAR, 0, 0, dyn[i]) end
  local list = {}
  for i = 1, #ar.ents do
    local e = ar.ents[i].e
    if e.valid then
      enc:dynamic(e, ctx, out)
      list[#list + 1] = e
    end
  end
  enc:power(list, ctx, out)
end

-- ------------------------------------------------------------------------------- reset

local function item_list(e, items)
  if items then
    for _, it in ipairs(items) do e.insert({ name = it[1], count = it[2] }) end
  end
end

--- Under the player's rules a drill needs resources in its mining area.  The base rows were computed on an arena without ore:
--- re-ask only the drill anchors whose mining area can reach an ore tile.  `cells`: the arena's ore characters.
local function dep_ore_refresh(A, ar, cells)
  local W, H = A.W, A.H
  local cp = A.surface.can_place_entity
  local cfr = A.surface.can_fast_replace
  for cl = 1, A.ncls do
    local C = A.cls[cl]
    if C.dep then
      local r = ceil(C.radius or 1)
      local cand = {}
      for k = 1, W * H do
        if cells[k] ~= 48 then
          local tx, ty = (k - 1) % W, floor((k - 1) / W)
          for y = max(0, ty - r - C.h), min(H - C.h, ty + r + C.h) do
            local bits = cand[y] or 0
            for x = max(0, tx - r - C.w), min(W - C.w, tx + r + C.w) do
              local bit = POW[x]
              if bits % (bit + bit) < bit then bits = bits + bit end
            end
            cand[y] = bits
          end
        end
      end
      local rows = ar.rows[cl]
      local arg, gr = C.cp_arg, C.gr_arg
      for y, bits in pairs(cand) do
        local row = rows[y + 1]
        local new = row
        arg.position[2] = ar.oy + y + C.hh
        for x = 0, W - C.w do
          local bit = POW[x]
          if bits % (bit + bit) >= bit then
            local free = row % (bit + bit) >= bit
            arg.position[1] = ar.ox + x + C.hw
            gr.position[1], gr.position[2] = arg.position[1], arg.position[2]
            local ok = cp(arg) and not cfr(gr)
            if ok and not free then new = new + bit elseif (not ok) and free then new = new - bit end
          end
        end
        if new ~= row then
          rows[y + 1] = new
          mark_dirty(ar, cl, y)
        end
      end
    end
  end
end

local function reset_arena(A, ar, ore, base_i, blocked, lay, inv, out)
  local surface = A.surface
  local found = surface.find_entities_filtered(ar.find_arg)
  for j = 1, #found do found[j].destroy() end
  if #ar.water > 0 then
    local ts = {}
    for j, p in ipairs(ar.water) do ts[j] = { name = TILE_FREE, position = p } end
    surface.set_tiles(ts, false)
    ar.water = {}
  end
  local W, H = A.W, A.H
  if blocked then
    local ts = {}
    for k = 1, W * H do
      if byte(blocked, base_i + k) == 49 then
        local c = k - 1
        local p = { ar.ox + c % W, ar.oy + floor(c / W) }
        ts[#ts + 1] = { name = TILE_BLOCKED, position = p }
        ar.water[#ar.water + 1] = p
      end
    end
    if #ts > 0 then surface.set_tiles(ts, false) end
  end
  local cells = { byte(ore, base_i + 1, base_i + W * H) }
  local arg, ce, unit = A.ore_arg, surface.create_entity, A.ore_unit
  local pos = arg.position
  local ox, oy = ar.ox + 0.5, ar.oy + 0.5
  for k = 1, W * H do
    local b = cells[k]
    if b ~= 48 then
      local c = k - 1
      pos[1] = ox + c % W
      pos[2] = oy + floor(c / W)
      arg.amount = ((b <= 57) and (b - 48) or (b - 87)) * unit
      ce(arg)
    end
  end
  for cl = 1, A.ncls do
    local rows, base = ar.rows[cl], A.base[cl]
    for y = 1, H do rows[y] = base[y] end
  end
  -- the base rows were computed on dry land: tiles that became water change in both directions (an offshore pump needs the shore)
  if #ar.water > 0 then
    a_refresh(A, ar, 0, W - 1, 0, H - 1, true)
  elseif A.manual and A.ndep > 0 then
    dep_ore_refresh(A, ar, cells)
  end
  for t = 1, A.nt do ar.inv[t] = inv and inv[t] or A.types[t].count end
  ar.ents, ar.owner, ar.sinks, ar.feeders, ar.drains = {}, {}, {}, {}, {}
  ar.share_ents = {}
  ar.drained, ar.locked, ar.steps = 0, false, 0
  ar.base_counts = { 0, 0, 0, 0, 0 }

  -- the episode's layout: fixed scenery, or entities placed "by the agent" (reverse-curriculum prefix)
  for _, p in ipairs(lay or {}) do
    -- p = {name, x, y, dir, variant, role, agent, items, watts}
    local name, x, y, d, variant, role, agent, items, watts, lanes = p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10]
    local recipe = p[11]
    if recipe == "" then recipe = nil end
    if recipe == nil and agent == 1 then recipe = A.recipes[name] end
    if variant == "" then variant = nil end
    if items and #items == 0 then items = nil end
    local e = a_create(A, ar, name, x, y, d, variant, recipe)
    if not e then error(fmt("arena: layout entity %s at (%d, %d) could not be created", name, x, y)) end
    put_fuel(A, e)
    item_list(e, items)
    local rec = a_register(A, ar, e, agent == 1, out)
    if agent == 1 then
      local t = rec.t
      if t then ar.inv[t + 1] = ar.inv[t + 1] - 1 end
    end
    if role == "sink" then
      ar.sinks[#ar.sinks + 1] = e
      rec.sink = true
    elseif role == "feeder" then ar.feeders[#ar.feeders + 1] = { e = e, item = items and items[1][1] or A.ore_name, lanes = lanes or 2 }
    elseif role == "drain" then ar.drains[#ar.drains + 1] = e
    elseif role == "source" then
      e.electric_buffer_size = watts
      e.power_production = watts / 60
      e.power_usage = 0
    end
    a_refresh(A, ar, rec.x, rec.x + rec.w - 1, rec.y, rec.y + rec.h - 1, false)
  end
  for i = 1, #ar.ents do
    local r = ar.ents[i]
    E(A):open(r.e, ar.ctx, out)
  end
  a_sense(A, ar, out)
end

local function emit_rows(A, ar, full, out)
  local ai = ar.ctx.ai
  if full then
    for cl = 1, A.ncls do
      local rows = ar.rows[cl]
      for y = 0, A.H - 1 do out[#out + 1] = fmt("%04x%02x%02x%08x", ai, cl - 1, y, rows[y + 1]) end
    end
  else
    local dl = ar.dlist
    for j = 1, #dl do
      local key = dl[j]
      local cl, y = floor(key / 64), key % 64
      out[#out + 1] = fmt("%04x%02x%02x%08x", ai, cl - 1, y, ar.rows[cl][y + 1])
    end
  end
  ar.dirty, ar.dlist = {}, {}
end

--- Request: ore (W*H chars per arena), blocked (W*H chars '0'/'1' per arena, optional), lay (per arena a
--- list of {name, x, y, dir, variant, role, agent, items, watts}), inv (per arena counts, optional),
--- full (send every mask row).  Reply: m = mask rows that differ from the empty arena (or all), s = plane writes.
local function arena_reset(req)
  local A = astate()
  A.open_types = A.open_types or { "transport-belt", "underground-belt", "splitter", "pipe", "pipe-to-ground" }
  local ore, blocked, lays, invs = req.ore, req.blocked, req.lay, req.inv
  local WH = A.W * A.H
  local ids = req.ids
  local count = ids and #ids or A.n
  if #ore ~= count * WH then error(fmt("arena: ore string has %d characters, expected %d x %d", #ore, count, WH)) end
  local mout, sout = {}, {}
  A.rig_list = {}
  for j = 1, count do
    local ar = A.arenas[ids and (ids[j] + 1) or j]
    if not ar then error("arena: bad arena id") end
    reset_arena(A, ar, ore, (j - 1) * WH, blocked, lays and lays[j] or nil, invs and invs[j] or nil, sout)
    -- rows that differ from the empty arena
    for cl = 1, A.ncls do
      local rows, base = ar.rows[cl], A.base[cl]
      for y = 0, A.H - 1 do
        if req.full or rows[y + 1] ~= base[y + 1] then
          mout[#mout + 1] = fmt("%04x%02x%02x%08x", ar.ctx.ai, cl - 1, y, rows[y + 1])
        end
      end
    end
    ar.dirty, ar.dlist = {}, {}
  end
  for i = 1, A.n do
    local ar = A.arenas[i]
    if #ar.feeders > 0 or #ar.drains > 0 then A.rig_list[#A.rig_list + 1] = ar end
  end
  A.resets = A.resets + 1
  return { m = concat(mout), s = concat(sout) }
end

-- ------------------------------------------------------------------------------- step

local R_FMT = rep("%02x", 6)
local R_DONE = fmt(R_FMT, 1, NONE, NONE, NONE, NONE, 0)
local R_INVALID = fmt(R_FMT, 2, NONE, NONE, NONE, NONE, 0)

--- one action per arena (4 hex digits).  Reply: r = 6-byte record per arena (status 0 placed / 1 done /
--- 2 invalid / 3 removed, type, x, y, direction, aux), m = changed mask rows, s = plane writes
local function share_start(A)
  if #A.share == 0 then return end
  A.share_on = true
  for i = 1, A.n do
    local ar = A.arenas[i]
    ar.share_hits, ar.share_n = 0, 0
  end
end

local function arena_step(req)
  local A = astate()
  local s = req.a
  local n, arenas = A.n, A.arenas
  if #s ~= 4 * n then error(fmt("arena: action string has %d characters, expected %d", #s, 4 * n)) end
  local W, WH = A.W, A.W * A.H
  local done_a = A.n_actions - 1
  local surface = A.surface
  local count = surface.count_entities_filtered
  local count_arg = A.count_arg
  local lt, rb = count_arg.area[1], count_arg.area[2]
  local enc = E(A)
  local recs, mout, sout = {}, {}, {}
  local full = req.full

  for i = 1, n do
    local ar = arenas[i]
    local a = tonumber(sub(s, 4 * i - 3, 4 * i), 16)
    local rec
    if ar.locked or a == done_a then
      rec = R_DONE
      ar.locked = true
    elseif a == nil or a > done_a then
      rec = R_INVALID
      ar.locked = true
    else
      local c = floor(a / WH)
      local cell = a - c * WH
      local x, y = cell % W, floor(cell / W)
      if A.remove_chan and c == A.remove_chan then
        local r = ar.owner[y * 64 + x]
        if not r or not r.e.valid then
          rec = R_INVALID
          ar.locked = true
        else
          enc:static_off(r.e, ar.ctx, sout)
          local t = r.t
          local rx, ry, rw, rh, rd = r.x, r.y, r.w, r.h, r.d
          local kind = r.e.type
          local far = partners(r.e)
          r.e.destroy()
          for j = 1, #ar.ents do
            if ar.ents[j] == r then table.remove(ar.ents, j) break end
          end
          for j = 0, rh - 1 do
            for i2 = 0, rw - 1 do ar.owner[(ry + j) * 64 + rx + i2] = nil end
          end
          if t then ar.inv[t + 1] = ar.inv[t + 1] + 1 end
          a_refresh(A, ar, rx, rx + rw - 1, ry, ry + rh - 1, true)
          neighbours_open(A, ar, r, sout)
          refresh_partners(A, ar, far, sout)
          if kind == "electric-pole" or kind == "electric-energy-interface" then power_refresh(A, ar, sout) end
          rec = fmt(R_FMT, 3, t or NONE, rx, ry, rd or NONE, 0)
          ar.steps = ar.steps + 1
        end
      else
        local ci = c + 1
        local t = A.chan_t[ci]
        local T = A.types[t]
        local cl = A.chan_cls[ci]
        local bit = POW[x]
        if ar.inv[t] <= 0 or ar.rows[cl][y + 1] % (bit + bit) < bit then
          rec = R_INVALID
          ar.locked = true
        else
          local d = A.chan_d[ci]
          local v = A.chan_v[ci]
          local e = a_create(A, ar, T.name, x, y, d, v or nil, A.recipes[T.name])
          if not e then
            rec = R_INVALID
            ar.locked = true
          else
            put_fuel(A, e)
            ar.inv[t] = ar.inv[t] - 1
            local r = a_register(A, ar, e, true, sout)
            local ores = 0
            local g = A.geo[T.name]
            if g.radius then
              local p = e.position
              lt[1], lt[2], rb[1], rb[2] = p.x - g.radius, p.y - g.radius, p.x + g.radius, p.y + g.radius
              ores = min(count(count_arg), 254)
            end
            a_refresh(A, ar, r.x, r.x + r.w - 1, r.y, r.y + r.h - 1, false)
            enc:open(e, ar.ctx, sout)
            neighbours_open(A, ar, r, sout)
            refresh_partners(A, ar, partners(e), sout)
            local kind = e.type
            if kind == "electric-pole" or kind == "electric-energy-interface" then power_refresh(A, ar, sout) end
            rec = fmt(R_FMT, 0, t - 1, r.x, r.y, r.d or NONE, ores)
            ar.steps = ar.steps + 1
          end
        end
      end
    end
    recs[i] = rec
    emit_rows(A, ar, full, mout)
  end
  A.steps = A.steps + 1
  if req.mark then
    A.item = req.item
    for i = 1, n do arenas[i].base_counts = measure(A, arenas[i], A.item) end
    share_start(A)
  end
  return { r = concat(recs), m = concat(mout), s = concat(sout) }
end

-- ------------------------------------------------------------------------------- sense, mark, collect

--- the dynamic planes of every arena, re-read from the game (after a run)
local function arena_sense(req)
  local A = astate()
  local out, mout = {}, {}
  for i = 1, A.n do a_sense(A, A.arenas[i], out) end
  if A.manual and A.ndep > 0 then
    -- ore under a drill can run out during a run, which changes the player's answer for the drill anchors that are
    -- still free: re-ask exactly those (resources never come back, so no anchor turns valid)
    for i = 1, A.n do
      local ar = A.arenas[i]
      a_refresh(A, ar, 0, A.W - 1, 0, A.H - 1, false, true)
      emit_rows(A, ar, req and req.full, mout)
    end
  end
  if req and req.mark then
    A.item = req.item
    for i = 1, A.n do A.arenas[i].base_counts = measure(A, A.arenas[i], A.item) end
    share_start(A)
  end
  return { s = concat(out), m = concat(mout) }
end

function measure(A, ar, item)
  local smelted, produced, stored, sink = 0, 0, 0, 0
  local ents = ar.ents
  for i = 1, #ents do
    local r = ents[i]
    local e = r.e
    if e.valid then
      local kind = e.type
      if kind == "furnace" then
        smelted = smelted + e.products_finished
      elseif kind == "assembling-machine" then
        produced = produced + e.products_finished
      elseif kind == "container" and (r.agent or r.sink) then
        local c = e.get_item_count(item)
        stored = stored + c
        if r.sink then sink = sink + c end
      end
    end
  end
  local per
  if A.n_sinks > 0 then   -- the sink chests in layout order (docs/MICRO.md 12.11)
    per = {}
    for j = 1, A.n_sinks do
      local s = ar.sinks[j]
      per[j] = (s and s.valid) and s.get_item_count(item) or 0
    end
  end
  return { smelted, produced, stored, sink, ar.drained, per }
end

--- start of the reward window: snapshot every counter.  Request: item (nil: all items)
local function arena_mark(req)
  local A = astate()
  A.item = req.item
  for i = 1, A.n do
    local ar = A.arenas[i]
    ar.base_counts = measure(A, ar, A.item)
  end
  share_start(A)
  return { tick = game.tick }
end

--- counters since the mark: 5 x 6 hex digits per arena (smelted, produced, stored, sink, drained)
local function arena_collect(req)
  local A = astate()
  local out = {}
  for i = 1, A.n do
    local ar = A.arenas[i]
    local m, b = measure(A, ar, A.item), ar.base_counts
    local s = fmt("%06x%06x%06x%06x%06x", min(max(m[1] - b[1], 0), 0xffffff), min(max(m[2] - b[2], 0), 0xffffff),
      min(max(m[3] - b[3], 0), 0xffffff), min(max(m[4] - b[4], 0), 0xffffff), min(max(m[5] - b[5], 0), 0xffffff))
    if A.n_sinks > 0 then   -- one counter per sink chest, then (below) the share counters: only when the task asks for them
      for j = 1, A.n_sinks do
        s = s .. fmt("%06x", min(max(m[6][j] - ((b[6] and b[6][j]) or 0), 0), 0xffffff))
      end
    end
    if #A.share > 0 then s = s .. fmt("%06x%06x", min(ar.share_hits or 0, 0xffffff), min(ar.share_n or 0, 0xffffff)) end
    out[i] = s
  end
  A.share_on = false
  local sense
  if req and req.sense then
    local so = {}
    for i = 1, A.n do a_sense(A, A.arenas[i], so) end
    sense = concat(so)
  end
  return { p = concat(out), s = sense or "", tick = game.tick }
end

-- ------------------------------------------------------------------------------- rig (measurement only)

local function on_tick_rig()
  local A = storage.arena
  if not A or not A.rig_list or #A.rig_list == 0 then return end
  if A.rig_every > 1 and game.tick % A.rig_every ~= 0 then return end
  for k = 1, #A.rig_list do
    local ar = A.rig_list[k]
    for i = 1, #ar.feeders do
      local f = ar.feeders[i]
      if f.e.valid then
        for li = 1, f.lanes do
          local line = f.e.get_transport_line(li)
          if line.can_insert_at_back() then line.insert_at_back({ name = f.item, count = 1 }) end
        end
      end
    end
    for i = 1, #ar.drains do
      local e = ar.drains[i]
      if e.valid then
        for li = 1, e.get_max_transport_line_index() do
          local line = e.get_transport_line(li)
          local c = line.get_item_count()
          if c > 0 then
            ar.drained = ar.drained + c
            line.clear()
          end
        end
      end
    end
  end
end
-- share of the window: every `share_every` ticks of an open window, an arena counts a hit when it holds at least one tracked entity and every
-- tracked entity satisfies its condition ("working": status working; "fuelled": a non-empty fuel inventory or fuel burning)
local STATUS_WORKING = defines.entity_status.working
local function share_ok(s)
  local e = s.e
  if not e.valid then return nil end
  if s.cond == "working" then return e.status == STATUS_WORKING end
  local fi = e.get_fuel_inventory()
  if fi and not fi.is_empty() then return true end
  local b = e.burner
  return b ~= nil and b.remaining_burning_fuel > 0
end

local function share_tick()
  local A = storage.arena
  if not A or not A.share_on or game.tick % A.share_every ~= 0 then return end
  for i = 1, A.n do
    local ar = A.arenas[i]
    local list = ar.share_ents
    local seen, all = 0, true
    for j = 1, #list do
      local r = share_ok(list[j])
      if r ~= nil then
        seen = seen + 1
        if not r then all = false break end
      end
    end
    ar.share_n = (ar.share_n or 0) + 1
    if seen > 0 and all then ar.share_hits = (ar.share_hits or 0) + 1 end
  end
end

micro.events = { [defines.events.on_tick] = function() on_tick_rig(); share_tick() end }

-- ------------------------------------------------------------------------------- ground truth

local function arena_dump(req)
  local A = astate()
  local out = {}
  local ids = req.ids
  if not ids then
    ids = {}
    for i = 1, A.n do ids[i] = i - 1 end
  end
  for j, id in ipairs(ids) do
    local ar = A.arenas[id + 1]
    local ents = {}
    for _, e in pairs(A.surface.find_entities_filtered(ar.find_arg)) do
      local p = e.position
      local d = { name = e.name, type = e.type, x = p.x - ar.ox, y = p.y - ar.oy }
      if e.type == "resource" then
        d.amount = e.amount
      elseif e.type == "item-entity" then
        d.item = e.stack.name
        d.count = e.stack.count
      else
        d.direction = DIR_INDEX[e.direction]
        d.status = STATUS_NAME[e.status]
        local bb = e.bounding_box
        d.box = { bb.left_top.x - ar.ox, bb.left_top.y - ar.oy, bb.right_bottom.x - ar.ox, bb.right_bottom.y - ar.oy }
        local fuel = e.get_fuel_inventory()
        if fuel then d.fuel = fuel.get_item_count() end
        if e.type == "mining-drill" or e.type == "inserter" then
          local dp = e.drop_position
          d.drop = { dp.x - ar.ox, dp.y - ar.oy }
        end
        if e.type == "inserter" then
          local pp = e.pickup_position
          d.pickup = { pp.x - ar.ox, pp.y - ar.oy }
        end
        if e.type == "underground-belt" then
          d.variant = e.belt_to_ground_type
          d.paired = e.underground_belt_neighbour ~= nil
        end
        local ok, nb = pcall(function() return e.belt_neighbours end)
        if ok and nb then
          d.belt_in, d.belt_out = #nb.inputs, #nb.outputs
          d.belt_out_at = {}
          for _, o in ipairs(nb.outputs) do d.belt_out_at[#d.belt_out_at + 1] = { o.position.x - ar.ox, o.position.y - ar.oy } end
        end
        if e.type == "pipe" then
          local nn = 0
          for _, g in pairs(e.fluidbox_neighbours) do nn = nn + #g end
          d.fluid_neighbours = nn
        elseif e.type == "pipe-to-ground" then
          local open = 0
          for _, cc in pairs(e.get_fluid_box_pipe_connections(1) or {}) do
            if cc.target == nil then open = open + 1 end
          end
          d.open_connections = open
        end
        if e.type == "electric-pole" or e.type == "electric-energy-interface" then d.network = e.electric_network_id end
        if e.type == "furnace" or e.type == "assembling-machine" then d.products_finished = e.products_finished end
        if e.type == "assembling-machine" then
          local rcp = e.get_recipe()
          d.recipe = rcp and rcp.name or nil
        end
        if e.type == "container" then d.items = e.get_item_count() end
        if e.type == "transport-belt" or e.type == "underground-belt" or e.type == "splitter" then
          local total = 0
          for li = 1, e.get_max_transport_line_index() do total = total + e.get_transport_line(li).get_item_count() end
          d.on_belt = total
        end
      end
      ents[#ents + 1] = d
    end
    out[j] = { id = id, entities = ents, inv = ar.inv, locked = ar.locked, origin = { ar.ox, ar.oy }, drained = ar.drained }
  end
  return out
end

--- every placement action asked afresh: bits per channel in action order, anchors 0..W-1 x 0..H-1
local function arena_mask_check(req)
  local A = astate()
  local W, H = A.W, A.H
  local cp = A.surface.can_place_entity
  local cfr = A.surface.can_fast_replace
  local out = {}
  local ids = req.ids
  if not ids then
    ids = {}
    for i = 1, A.n do ids[i] = i - 1 end
  end
  for j, id in ipairs(ids) do
    local ar = A.arenas[id + 1]
    local bits = {}
    for c = 1, A.n_chan do
      local T = A.types[A.chan_t[c]]
      local g = geo(A, T.name)
      local w, h = dims(g, A.chan_d[c])
      local arg = { name = T.name, position = { 0, 0 }, direction = DIRS[A.chan_d[c] + 1], force = "player", build_check_type = A.check_type }
      local gr = A.manual and { name = T.name, position = { 0, 0 }, direction = DIRS[A.chan_d[c] + 1], force = "player" } or nil
      for y = 0, H - 1 do
        for x = 0, W - 1 do
          arg.position[1] = ar.ox + x + w / 2
          arg.position[2] = ar.oy + y + h / 2
          local ok = (x + w <= W) and (y + h <= H) and cp(arg)
          if ok and gr then gr.position[1], gr.position[2] = arg.position[1], arg.position[2]; ok = not cfr(gr) end
          bits[#bits + 1] = ok and "1" or "0"
        end
      end
    end
    local own = {}
    for y = 0, H - 1 do
      for x = 0, W - 1 do own[#own + 1] = ar.owner[y * 64 + x] and "1" or "0" end
    end
    out[j] = { id = id, bits = concat(bits), own = concat(own), inv = ar.inv, locked = ar.locked }
  end
  return out
end

local function arena_status()
  local A = storage.arena
  if not A then return { ready = false, tick = game.tick } end
  return {
    ready = true, tick = game.tick, n = A.n, resets = A.resets, steps = A.steps, surface = A.surface.name,
    entities = A.surface.count_entities_filtered({}), tick_paused = game.tick_paused, speed = game.speed,
  }
end

bridge.register("arena_setup", arena_setup)
bridge.register("arena_reset", arena_reset)
bridge.register("arena_step", arena_step)
bridge.register("arena_sense", arena_sense)
bridge.register("arena_mark", arena_mark)
bridge.register("arena_collect", arena_collect)
bridge.register("arena_dump", arena_dump)
bridge.register("arena_mask_check", arena_mask_check)
bridge.register("arena_status", arena_status)

return micro
