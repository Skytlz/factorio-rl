-- Map survey of the macro executor: what the freshly generated world offers around the spawn.
--
--   * crude oil is typically 200-500 tiles away, so chunks are generated in rings until a
--     field with enough wells has been found (docs/MAP_SURVEY.md),
--   * solid ore within `ore_radius` tiles becomes drill slots on the planner's block grid
--     (scripts/macro_plan.lua) plus a list of tiles for manual mining,
--   * the nearest trees (for MINE(wood)) and offshore-pump positions on the nearest shore.
local plan = require("scripts.macro_plan")

local survey = {}

local floor, sqrt, max = math.floor, math.sqrt, math.max
local PITCH = plan.PITCH
local MANUAL = defines.build_check_type.manual
local GHOST = defines.build_check_type.manual_ghost
local DIRS = { defines.direction.north, defines.direction.east, defines.direction.south, defines.direction.west }

local function tkey(x, y) return (x + 32768) * 65536 + (y + 32768) end

local function dist2(p, o) return (p.x - o.x) * (p.x - o.x) + (p.y - o.y) * (p.y - o.y) end

--- The wells of `found` that a pole line from the spawn can reach inside the square of `R` tiles (issue 36): a well across water that
--- the pole lattice cannot cross never gets a pumpjack, so it is not a well the executor knows.  `dry`: by land only, also under the
--- landfill setting.  -> list of entities
local function reachable_wells(P, o, R, found, dry)
  local all = {}
  for k, w in ipairs(found) do all[k] = { e = w, x = floor(w.position.x), y = floor(w.position.y) } end
  plan.set_wells(P, all) -- no pole stands in the footprint of a well, a reachable one or not
  local reach = plan.reach(P, o, R, dry)
  if not reach then return found end
  local out = {}
  for _, w in ipairs(all) do
    if plan.reachable(P, reach, { w.x - 1, w.y - 1, w.x + 1, w.y + 1 }) then out[#out + 1] = w.e end
  end
  return out
end

--- Generate chunks ring by ring until `min_wells` crude-oil wells are known that a pole line can reach by land.  Under the landfill
--- setting the search is the same one (the wells by land decide how far it goes), and the wells across water of the searched area
--- are known as well, after those that land reaches.
local function find_oil(S, P, cfg, out)
  local surface, o = S.surface, S.origin
  local wells, all, found, R = {}, {}, 0, 0
  local radius_used = 0
  for k, r in ipairs(cfg.oil_radius_chunks) do
    surface.request_to_generate_chunks({ o.x, o.y }, r)
    surface.force_generate_chunk_requests()
    radius_used = r
    R = r * 32
    all = surface.find_entities_filtered{ area = { { o.x - R, o.y - R }, { o.x + R, o.y + R } }, name = "crude-oil" }
    wells, found = all, #all
    if found >= cfg.min_wells or k == #cfg.oil_radius_chunks then -- (fewer wells than asked for: the next ring is searched whatever can be reached)
      wells = reachable_wells(P, o, R, all, true)
      if #wells >= cfg.min_wells then break end
    end
  end
  local wet = {} -- [tile key] = true: a well that only a line across water reaches (landfill setting)
  if P.landfill then
    local dry = {}
    for _, w in ipairs(wells) do dry[tkey(floor(w.position.x), floor(w.position.y))] = true end
    wells = reachable_wells(P, o, R, all, false)
    for _, w in ipairs(wells) do
      local key = tkey(floor(w.position.x), floor(w.position.y))
      if not dry[key] then wet[key] = true end
    end
  end
  table.sort(wells, function(a, b)
    local da, db = dist2(a.position, o), dist2(b.position, o)
    if da ~= db then return da < db end
    if a.position.x ~= b.position.x then return a.position.x < b.position.x end
    return a.position.y < b.position.y
  end)
  -- keep the wells of the nearest fields only: a real factory would not pipe oil from
  -- everywhere, and the pole lines should stay meaningful.  Under the landfill setting the wells that land reaches come first: they
  -- are the wells of the default game, in its order, and the wells across water follow, nearest first, while fewer than `max_wells`
  -- are kept.  (The policy does not choose the well, so the dear ones do not stand before the cheap ones, and the setting takes no
  -- well of the default game away.)
  local keep, across = {}, 0
  for _, w in ipairs(wells) do
    local x, y = floor(w.position.x), floor(w.position.y)
    if #keep < cfg.max_wells and not wet[tkey(x, y)] then keep[#keep + 1] = { e = w, x = x, y = y } end
  end
  for _, w in ipairs(wells) do
    local x, y = floor(w.position.x), floor(w.position.y)
    if #keep < cfg.max_wells and wet[tkey(x, y)] then
      keep[#keep + 1] = { e = w, x = x, y = y, across = true } -- only a line across water reaches it (the planner skips the search by land)
      across = across + 1
    end
  end
  plan.set_wells(P, keep)
  P.spots["crude-oil"] = #keep
  out.generated_chunk_radius = radius_used
  out.wells = #keep
  out.wells_found = found -- every well of the searched area
  out.wells_unreachable = found - #wells -- ... of which no pole line can reach these (across water, without the landfill setting; none of them is kept)
  if P.landfill then out.wells_across_water = across end -- kept wells that only a line across water reaches
  out.nearest_well = keep[1] and sqrt(dist2(keep[1].e.position, o)) or nil
end

--- A map can be poor in one resource near the spawn (339k iron ore within 448 tiles on one seed:
--- less than a wasteful factory needs).  Like the oil search, widen the ore survey ring by ring,
--- generating more of the map, until every solid resource offers enough ore tiles.
local function choose_ore_radius(S, cfg, out)
  local surface, o = S.surface, S.origin
  local radii = { cfg.ore_radius }
  for _, r in ipairs(cfg.ore_radius_more or {}) do
    if r > radii[#radii] then radii[#radii + 1] = r end
  end
  local chosen = radii[1]
  for _, R in ipairs(radii) do
    chosen = R
    local chunks = math.ceil(R / 32)
    if chunks > (out.generated_chunk_radius or 0) then
      surface.request_to_generate_chunks({ o.x, o.y }, chunks)
      surface.force_generate_chunk_requests()
      out.generated_chunk_radius = chunks
    end
    local area = { { o.x - R, o.y - R }, { o.x + R, o.y + R } }
    local enough = true
    for _, res in ipairs(S.resources) do
      local need = type(cfg.min_ore_tiles) == "table" and cfg.min_ore_tiles[res] or (res ~= "crude-oil" and cfg.min_ore_tiles) or nil
      if need and type(need) == "number" and surface.count_entities_filtered{ area = area, name = res } < need then
        enough = false
        break
      end
    end
    if enough then break end
  end
  return chosen
end

--- Ore tiles -> totals, drill slots per resource (nearest first) and manual-mining lists.
local function find_ore(S, P, cfg, out)
  local surface, o = S.surface, S.origin
  local R = cfg.ore_radius
  local area = { { o.x - R, o.y - R }, { o.x + R, o.y + R } }
  local solid = {}
  for _, res in ipairs(S.resources) do
    if res ~= "crude-oil" then solid[res] = true end
  end
  local tiles, blocks = {}, {}
  S.ore0, S.hand = {}, {}
  out.ore, out.ore_tiles, out.drill_slots = {}, {}, {}
  for res in pairs(solid) do
    local ents = surface.find_entities_filtered{ area = area, name = res }
    local map, total = {}, 0
    for _, e in ipairs(ents) do
      local x, y = floor(e.position.x), floor(e.position.y)
      local a = e.amount
      map[tkey(x, y)] = a
      total = total + a
      local bi, bj = floor((x - P.ox) / PITCH), floor((y - P.oy) / PITCH)
      local bk = plan.nkey(bi, bj)
      if not blocks[bk] then blocks[bk] = { bi, bj } end
    end
    tiles[res] = map
    S.ore0[res] = total
    out.ore[res] = total
    out.ore_tiles[res] = #ents
    -- manual mining works through the tiles nearest to the spawn
    table.sort(ents, function(a, b)
      local da, db = dist2(a.position, o), dist2(b.position, o)
      if da ~= db then return da > db end
      if a.position.x ~= b.position.x then return a.position.x > b.position.x end
      return a.position.y > b.position.y
    end)
    local hand, n = {}, #ents
    for k = max(1, n - cfg.hand_tiles + 1), n do hand[#hand + 1] = ents[k] end
    S.hand[res] = hand -- nearest last (popped from the end)
  end
  -- drill slots
  local lists = {}
  for res in pairs(solid) do lists[res] = {} end
  local block_keys = {}
  for bk in pairs(blocks) do block_keys[#block_keys + 1] = bk end
  table.sort(block_keys)
  for _, bk in ipairs(block_keys) do
    local bi, bj = blocks[bk][1], blocks[bk][2]
    local bx, by = plan.block_origin(P, bi, bj)
    local any = false
    for s, sl in ipairs(plan.DRILL_SLOTS) do
      local best_res, best_amt, best_b = nil, 0, 0
      for res in pairs(solid) do
        local map = tiles[res]
        local amt = 0
        for x = bx + sl.ex - 1, bx + sl.ex + 3 do
          for y = by + sl.ey - 1, by + sl.ey + 3 do
            amt = amt + (map[tkey(x, y)] or 0)
          end
        end
        if amt > best_amt or (amt == best_amt and amt > 0 and res < best_res) then
          local b = 0
          for x = bx + sl.bx, bx + sl.bx + 1 do
            for y = by + sl.by, by + sl.by + 1 do
              b = b + (map[tkey(x, y)] or 0)
            end
          end
          best_res, best_amt, best_b = res, amt, b
        end
      end
      if best_res and (best_amt >= cfg.min_ore_electric or best_b >= cfg.min_ore_burner) then
        local cx, cy = bx + 3.5 - o.x, by + 3.5 - o.y
        local rec = { i = bi, j = bj, s = s, res = best_res, amt = best_amt, amtb = best_b,
                      d = sqrt(cx * cx + cy * cy) }
        if best_amt < cfg.min_ore_electric then rec.dead3 = true end
        if best_b < cfg.min_ore_burner then rec.dead2 = true end
        local l = lists[best_res]
        l[#l + 1] = rec
        any = true
      end
    end
    if any then P.blocks[bk] = { t = "ore" } end
  end
  for res, l in pairs(lists) do
    -- nearest block ring first, richest slot first inside a ring
    table.sort(l, function(a, b)
      local ra, rb = floor(a.d / (2 * PITCH)), floor(b.d / (2 * PITCH))
      if ra ~= rb then return ra < rb end
      if a.amt ~= b.amt then return a.amt > b.amt end
      if a.i ~= b.i then return a.i < b.i end
      if a.j ~= b.j then return a.j < b.j end
      return a.s < b.s
    end)
    for k, rec in ipairs(l) do rec.idx = k end
    P.ore[res] = l
    P.spots[res] = #l
    out.drill_slots[res] = #l
  end
end

--- Trees, nearest last (MINE(wood) pops them from the end of the list).
function survey.find_trees(S, cfg)
  local surface, o = S.surface, S.origin
  local trees = {}
  for _, r in ipairs(cfg.tree_radii) do
    if r > 0 then
      trees = surface.find_entities_filtered{ position = { o.x, o.y }, radius = r, type = "tree" }
    else
      trees = surface.find_entities_filtered{ type = "tree" }
    end
    if #trees >= cfg.min_trees then break end
  end
  table.sort(trees, function(a, b)
    local da, db = dist2(a.position, o), dist2(b.position, o)
    if da ~= db then return da > db end
    if a.position.x ~= b.position.x then return a.position.x > b.position.x end
    return a.position.y > b.position.y
  end)
  local n = #trees
  local keep = {}
  for k = max(1, n - cfg.max_trees + 1), n do keep[#keep + 1] = trees[k] end
  S.trees = keep
  return #keep, n
end

--- Offshore-pump positions on the shore nearest to the spawn.
local function find_shore(S, P, cfg, out)
  local surface, o = S.surface, S.origin
  local water = {}
  for _, r in ipairs(cfg.water_radii) do
    water = surface.find_tiles_filtered{ position = { o.x, o.y }, radius = r, collision_mask = "water_tile" }
    if #water > 0 then break end
  end
  out.water_tiles = #water
  local wet = {}
  for _, t in ipairs(water) do wet[tkey(t.position.x, t.position.y)] = true end
  local seen, shore = {}, {}
  for _, t in ipairs(water) do
    local x, y = t.position.x, t.position.y
    for d = 1, 4 do
      local a, b = x + (d == 1 and 1 or d == 2 and -1 or 0), y + (d == 3 and 1 or d == 4 and -1 or 0)
      local k = tkey(a, b)
      if not wet[k] and not seen[k] then
        seen[k] = true
        shore[#shore + 1] = { x = a, y = b, d = (a + 0.5 - o.x) ^ 2 + (b + 0.5 - o.y) ^ 2 }
      end
    end
  end
  table.sort(shore, function(a, b)
    if a.d ~= b.d then return a.d < b.d end
    if a.x ~= b.x then return a.x < b.x end
    return a.y < b.y
  end)
  out.shore_tiles = #shore
  local sites, tested = {}, 0
  for _, t in ipairs(shore) do
    if #sites >= cfg.offshore_sites or tested >= cfg.max_shore_tests then break end
    tested = tested + 1
    -- keep pumps apart and away from pole nodes
    local free = (t.x - P.ox) % PITCH ~= 0 or (t.y - P.oy - 3) % PITCH ~= 0
    for _, s in ipairs(sites) do
      if math.abs(s.x - t.x) < 3 and math.abs(s.y - t.y) < 3 then free = false end
    end
    if free then
      for _, dir in ipairs(DIRS) do
        local arg = { name = "offshore-pump", position = { t.x + 0.5, t.y + 0.5 }, direction = dir, force = S.force,
                      build_check_type = MANUAL }
        local ok = surface.can_place_entity(arg)
        if not ok then
          -- a tree or a rock may be in the way; those are cleared when building
          arg.build_check_type, arg.forced = GHOST, true
          ok = surface.can_place_entity(arg)
            and surface.count_entities_filtered{ area = { { t.x - 1, t.y - 1 }, { t.x + 2, t.y + 2 } }, type = { "tree", "simple-entity" }, limit = 1 } > 0
        end
        if ok then
          sites[#sites + 1] = { x = t.x, y = t.y, dir = dir }
          break
        end
      end
    end
  end
  P.offshore = sites
  out.offshore_sites = #sites
  out.nearest_shore = shore[1] and sqrt(shore[1].d) or nil
end

--- Run the whole survey.  Fills S (ore totals, manual-mining lists, trees) and the planner
--- state P (drill slots, wells, shore) and returns a summary for the Python side.
function survey.run(S, P, cfg)
  local out = {}
  for _, res in ipairs(S.resources) do P.spots[res] = 0 end
  find_oil(S, P, cfg, out)
  cfg.ore_radius = choose_ore_radius(S, cfg, out) -- cfg is this episode's own copy
  out.ore_radius = cfg.ore_radius
  find_ore(S, P, cfg, out)
  out.trees, out.trees_in_range = survey.find_trees(S, cfg)
  find_shore(S, P, cfg, out)
  return out
end

return survey
