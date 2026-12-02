-- planes.lua: the single plane encoder of the micro environment (MASTER).
--
-- This file turns what the *game* says about entities into observation-plane writes.  It is used by
-- the arena host (mod/factorio_rl_micro/scripts/micro.lua) and, as a byte-identical copy written by
-- scripts/sync_planes.py, by the macro bridge mod (mod/factorio_rl_bridge/scripts/planes.lua), so
-- that a window of a real game and an arena are encoded by the same code.  Edit the master only;
-- run `python scripts/sync_planes.py` afterwards (tests/test_micro.py fails when they differ).
--
-- A write is the record  arena(4 hex) code(2) x(2) y(2) value(2)  = 12 hex digits; `value` is a
-- byte, the plane value is value / 255.  Codes below.  Nothing here depends on the arena code:
--
--   local enc = planes.new{ types = {name -> 0-based index}, items = {...}, fluids = {...},
--                           directional = {name -> true}, lane_capacity = 4, fluid_volume = {entity name -> volume},
--                           recipes = {recipe name -> 0-based index} }
--   enc:static(e, ctx, out)    occ, dir, drop, pick of one entity
--   enc:dynamic(e, ctx, out)   status, fill, item and fluid contents, open_belt, open_pipe
--   enc:open(e, ctx, out)      only the two open-end planes
--   enc:power(entities, ctx, out)   the powered plane
--   enc:window(surface, area, ctx, out)   everything, for every entity in an area
--   ctx = { ai = arena index, ox = origin tile x, oy = origin tile y, W = width, H = height }
--
-- "Open end": a belt-like entity whose output has no belt to go to (LuaEntity.belt_neighbours.outputs
-- is empty; for an underground entrance: no paired exit, LuaEntity.underground_belt_neighbour is nil), a pipe with fewer than two neighbours (fluidbox_neighbours), a pipe-to-ground connection
-- with no target (get_fluid_box_pipe_connections).  Both are read from the game, not from geometry.
local planes = {}

local floor, ceil, min = math.floor, math.ceil, math.min
local fmt, concat = string.format, table.concat

planes.CODE = {
  OCC = 0,        -- + type index (0..63): tile covered by an entity of that vocabulary type
  DIR = 64,       -- + 0..3: tile covered by a directional entity facing N, E, S, W
  DROP = 68,      -- the game's drop position of a drill or inserter (value 255 adds, 0 removes one)
  PICK = 69,      -- the game's pickup position of an inserter (same convention)
  OPEN_BELT = 70,
  OPEN_PIPE = 71,
  POWERED = 72,
  ST = 73,        -- + 0..3: status group working, no_power, waiting, blocked
  FIXED = 77,
  BLOCKED = 78,
  FILL = 79,
  ITEM = 80,      -- + 0..15: amount of the task's item k
  FLUID = 96,     -- + 0..7: amount of the task's fluid k
  RECIPE = 112,   -- + 0..15: tile covered by a crafting machine whose recipe is the task's recipe k (static: written at placement)
  CLEAR = 255,    -- not a plane: zero the plane whose code is in `value`, for this arena (x and y are 0)
}
local CODE = planes.CODE

local DIR_INDEX = {
  [defines.direction.north] = 0, [defines.direction.east] = 1,
  [defines.direction.south] = 2, [defines.direction.west] = 3,
}

local BELT_LIKE = { ["transport-belt"] = true, ["underground-belt"] = true, ["splitter"] = true, ["loader"] = true, ["loader-1x1"] = true, ["linked-belt"] = true }
local PIPE_LIKE = { ["pipe"] = true, ["pipe-to-ground"] = true }
local STORAGE = { ["container"] = true, ["logistic-container"] = true, ["furnace"] = true, ["assembling-machine"] = true, ["lab"] = true }
local POLE = "electric-pole"
local SOURCE = "electric-energy-interface"

-- Status groups, built from the game's own defines (names that this game version lacks are ignored).
local GROUP = {}
for g, names in pairs({
  [0] = { "working", "normal" },
  [1] = { "no_power", "low_power", "no_fuel", "not_plugged_in_electric_network", "recharging_after_power_outage" },
  [2] = { "waiting_for_source_items", "item_ingredient_shortage", "fluid_ingredient_shortage", "no_ingredients",
          "no_input_fluid", "no_minable_resources", "low_input_fluid", "missing_required_fluid", "no_recipe",
          "waiting_for_more_items", "waiting_for_target_to_be_built", "missing_science_packs" },
  [3] = { "waiting_for_space_in_destination", "full_output", "full_burnt_result_output", "pipeline_overextended" },
}) do
  for _, n in ipairs(names) do
    local v = defines.entity_status[n]
    if v ~= nil then GROUP[v] = g end
  end
end

local function emit(out, ctx, code, x, y, v)
  if x < 0 or y < 0 or x >= ctx.W or y >= ctx.H then return end
  out[#out + 1] = fmt("%04x%02x%02x%02x%02x", ctx.ai, code, x, y, v)
end

local TILE_SUFFIX = {}   -- "xxyyff" of a tile, by y * 256 + x (the powered plane writes 255)

local Enc = {}
Enc.__index = Enc

function planes.new(cfg)
  local self = setmetatable({}, Enc)
  self.types = cfg.types or {}
  self.items = cfg.items or {}
  self.fluids = cfg.fluids or {}
  self.directional = cfg.directional or {}   -- entities that get a direction plane (the caller knows which)
  self.lane_capacity = cfg.lane_capacity or 4
  self.fluid_volume = cfg.fluid_volume or {}
  self.recipes = cfg.recipes or {}           -- recipe name -> index of its RECIPE plane (empty: no recipe planes)
  self.has_recipes = next(self.recipes) ~= nil
  self.stack = {}   -- item name -> stack size, cached
  self.supply = {}  -- pole name -> supply area distance, cached
  self.geo = {}     -- entity name -> {w, h, directional}, cached
  return self
end

function Enc:_geo(e)
  local g = self.geo[e.name]
  if not g then
    local p = e.prototype
    g = { w = p.tile_width, h = p.tile_height, rot = p.supports_direction and p.tile_width ~= p.tile_height,
          dir = self.directional[e.name] and true or false }
    self.geo[e.name] = g
  end
  return g
end

--- anchor tile (top-left of the footprint as placed) and size of an entity, relative to ctx
function Enc:_box(e, ctx)
  local g = self:_geo(e)
  local w, h = g.w, g.h
  local d = DIR_INDEX[e.direction]
  if g.rot and d and d % 2 == 1 then w, h = h, w end
  local p = e.position
  return floor(p.x - w / 2 + 0.01) - ctx.ox, floor(p.y - h / 2 + 0.01) - ctx.oy, w, h, g.dir and d or nil
end

local function each_tile(x0, y0, w, h, fn)
  for j = 0, h - 1 do
    for i = 0, w - 1 do fn(x0 + i, y0 + j) end
  end
end

function Enc:static(e, ctx, out)
  local x0, y0, w, h, d = self:_box(e, ctx)
  local t = self.types[e.name]
  for j = 0, h - 1 do
    for i = 0, w - 1 do
      if t then emit(out, ctx, CODE.OCC + t, x0 + i, y0 + j, 255) end
      if d then emit(out, ctx, CODE.DIR + d, x0 + i, y0 + j, 255) end
    end
  end
  local kind = e.type
  if self.has_recipes and kind == "assembling-machine" then
    local r = e.get_recipe()
    local k = r and self.recipes[r.name]
    if k then
      for j = 0, h - 1 do
        for i = 0, w - 1 do emit(out, ctx, CODE.RECIPE + k, x0 + i, y0 + j, 255) end
      end
    end
  end
  if kind == "mining-drill" or kind == "inserter" then
    local dp = e.drop_position
    emit(out, ctx, CODE.DROP, floor(dp.x) - ctx.ox, floor(dp.y) - ctx.oy, 255)
  end
  if kind == "inserter" then
    local pp = e.pickup_position
    emit(out, ctx, CODE.PICK, floor(pp.x) - ctx.ox, floor(pp.y) - ctx.oy, 255)
  end
end

--- the drop / pickup tiles of an entity about to be removed, as removal writes (value 0)
function Enc:static_off(e, ctx, out)
  local kind = e.type
  if kind == "mining-drill" or kind == "inserter" then
    local dp = e.drop_position
    emit(out, ctx, CODE.DROP, floor(dp.x) - ctx.ox, floor(dp.y) - ctx.oy, 0)
  end
  if kind == "inserter" then
    local pp = e.pickup_position
    emit(out, ctx, CODE.PICK, floor(pp.x) - ctx.ox, floor(pp.y) - ctx.oy, 0)
  end
end

local function q(v) -- fraction 0..1 -> byte
  if v <= 0 then return 0 end
  if v >= 1 then return 255 end
  return floor(v * 255 + 0.5)
end

local UNIT = { [0] = { 0, -1 }, [1] = { 1, 0 }, [2] = { 0, 1 }, [3] = { -1, 0 } }

--- open-end flags of one belt-like or pipe-like entity -> "belt" | "pipe", flag, per_tile
--- (nil when not applicable).  `flag`: the entity has no belt / pipe after it.  A splitter also gets `per_tile`
--- (tile index j * w + i + 1 -> open) because each of its two outputs ends or continues on its own.
function Enc:open_flags(e, ctx)
  local kind = e.type
  if kind == "splitter" and ctx then
    local x0, y0, w, h = self:_box(e, ctx)
    local u = UNIT[DIR_INDEX[e.direction]]
    local covered = {}
    for _, o in ipairs(e.belt_neighbours.outputs) do
      local ox, oy, ow, oh = self:_box(o, ctx)
      for jj = 0, oh - 1 do
        for ii = 0, ow - 1 do covered[(oy + jj) * 256 + ox + ii] = true end
      end
    end
    local per, any = {}, false
    for j = 0, h - 1 do
      for i = 0, w - 1 do
        local open = not covered[(y0 + j + u[2]) * 256 + x0 + i + u[1]]
        per[j * w + i + 1] = open
        if open then any = true end
      end
    end
    return "belt", any, per
  end
  if kind == "underground-belt" and e.belt_to_ground_type == "input" then
    -- an entrance is open until it has its exit (the pair is not a belt neighbour in the game's data)
    return "belt", e.underground_belt_neighbour == nil
  elseif BELT_LIKE[kind] then
    return "belt", #e.belt_neighbours.outputs == 0
  elseif kind == "pipe" then
    local n = 0
    for _, group in pairs(e.fluidbox_neighbours) do n = n + #group end
    return "pipe", n < 2
  elseif kind == "pipe-to-ground" then
    local conns = e.get_fluid_box_pipe_connections(1)
    for _, c in pairs(conns or {}) do
      if c.target == nil then return "pipe", true end
    end
    return "pipe", false
  end
  return nil
end

function Enc:open(e, ctx, out)
  local what, flag, per = self:open_flags(e, ctx)
  if not what then return end
  local x0, y0, w, h = self:_box(e, ctx)
  local code = (what == "belt") and CODE.OPEN_BELT or CODE.OPEN_PIPE
  for j = 0, h - 1 do
    for i = 0, w - 1 do
      local f = per and per[j * w + i + 1] or (not per and flag)
      emit(out, ctx, code, x0 + i, y0 + j, f and 255 or 0)
    end
  end
end

function Enc:_stack(name)
  local s = self.stack[name]
  if not s then
    s = prototypes.item[name].stack_size
    self.stack[name] = s
  end
  return s
end

function Enc:dynamic(e, ctx, out)
  local kind = e.type
  local x0, y0, w, h = self:_box(e, ctx)
  local status = e.status
  local group = status ~= nil and GROUP[status] or nil
  local fill, vals = nil, nil   -- vals: list of {code, byte}
  if BELT_LIKE[kind] then
    local n = e.get_max_transport_line_index()
    local cap = n * self.lane_capacity
    local total = 0
    local per = {}
    for i = 1, n do
      local line = e.get_transport_line(i)
      total = total + line.get_item_count()
      for name, k in pairs(self.items) do
        per[name] = (per[name] or 0) + line.get_item_count(name)
      end
    end
    fill = min(1, total / cap)
    vals = {}
    for name, k in pairs(self.items) do vals[#vals + 1] = { CODE.ITEM + k, q((per[name] or 0) / cap) } end
  elseif STORAGE[kind] then
    vals = {}
    for name, k in pairs(self.items) do
      vals[#vals + 1] = { CODE.ITEM + k, q(e.get_item_count(name) / self:_stack(name)) }
    end
    if kind == "container" then
      local inv = e.get_inventory(defines.inventory.chest)
      fill = 1 - inv.count_empty_stacks() / #inv
    end
  elseif PIPE_LIKE[kind] then
    local volume = self.fluid_volume[e.name] or 100
    vals = {}
    for name, k in pairs(self.fluids) do vals[#vals + 1] = { CODE.FLUID + k, q(e.get_fluid_count(name) / volume) } end
    fill = min(1, e.get_fluid_count() / volume)
  end
  local what, flag, per = self:open_flags(e, ctx)
  for j = 0, h - 1 do
    for i = 0, w - 1 do
      local x, y = x0 + i, y0 + j
      local tile_open = flag
      if per then tile_open = per[j * w + i + 1] end
      if group then emit(out, ctx, CODE.ST + group, x, y, 255) end
      if fill and fill > 0 then emit(out, ctx, CODE.FILL, x, y, q(fill)) end
      if vals then
        for _, cv in ipairs(vals) do
          if cv[2] > 0 then emit(out, ctx, cv[1], x, y, cv[2]) end
        end
      end
      if what and tile_open then emit(out, ctx, what == "belt" and CODE.OPEN_BELT or CODE.OPEN_PIPE, x, y, 255) end
    end
  end
end

function Enc:_supply(name)
  local d = self.supply[name]
  if not d then
    d = prototypes.entity[name].get_supply_area_distance()
    self.supply[name] = d
  end
  return d
end

--- does the electric network of `e` have anything that can produce power?  LuaEntity.electric_network ->
--- LuaElectricSubNetwork.parent_network -> LuaElectricNetwork.flow_last_tick.maximum_production (energy per tick that
--- the producers in the network could supply at the last network update; 0 with an empty network or a generator
--- without fuel).  The value exists after the first tick that follows the building of a producer.
local function network_produces(e)
  local sub = e.electric_network
  if not sub then return false end
  local net = sub.parent_network
  if not net then return false end
  local f = net.flow_last_tick
  return f ~= nil and (f.maximum_production or 0) > 0
end

--- powered plane: tiles in the supply area of every pole whose network has a producer.  A power source interface
--- of the rig counts at once (it has no last tick yet when it was just built); anything else (steam engine, solar
--- panel, ...) counts once the network has run a tick (`network_produces`).
function Enc:power(entities, ctx, out)
  local nets = {}
  for _, e in ipairs(entities) do
    if e.valid and e.type == SOURCE then
      local id = e.electric_network_id
      if id then nets[id] = true end
    end
  end
  local seen = {}
  local pre = fmt("%04x%02x", ctx.ai, CODE.POWERED)   -- a record is the prefix and a suffix per tile, cached: formatting each one was the cost
  local W, H, ox, oy = ctx.W, ctx.H, ctx.ox, ctx.oy
  for _, e in ipairs(entities) do
    local live = false
    if e.valid and e.type == POLE then
      local id = e.electric_network_id
      live = nets[id]
      if live == nil then
        live = network_produces(e)
        if id then nets[id] = live end
      end
    end
    if live then
      local d = self:_supply(e.name)
      local p = e.position
      for y = floor(p.y - d) - oy, ceil(p.y + d) - 1 - oy do
        for x = floor(p.x - d) - ox, ceil(p.x + d) - 1 - ox do
          local k = y * 256 + x
          if x >= 0 and y >= 0 and x < W and y < H and not seen[k] then
            seen[k] = true
            local suf = TILE_SUFFIX[k]
            if not suf then suf = fmt("%02x%02xff", x, y); TILE_SUFFIX[k] = suf end
            out[#out + 1] = pre .. suf
          end
        end
      end
    end
  end
end

function Enc:window(surface, area, ctx, out)
  local ents = {}
  for _, e in pairs(surface.find_entities_filtered({ area = area })) do
    local kind = e.type
    if kind ~= "resource" and kind ~= "item-entity" and kind ~= "character" then ents[#ents + 1] = e end
  end
  for _, e in ipairs(ents) do
    self:static(e, ctx, out)
    self:dynamic(e, ctx, out)
  end
  self:power(ents, ctx, out)
end

function planes.format(out)
  return concat(out)
end

return planes
