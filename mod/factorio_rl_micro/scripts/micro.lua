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

return micro
