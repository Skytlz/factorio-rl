-- The world read of the real builder (docs/SCRIPTED_EXECUTOR.md section 4.2, slice E3): for a rectangle of tiles, one class per tile and
-- the lists that the grid's entity layers are built from.  Python (factorio_rl/exec_world.py) turns the reply into a `WorldGrid`.
--
--   /rl {"op": "macro_world", "x0": ..., "y0": ..., "w": ..., "h": ...}     (w, h at most 128)
--
-- Classes of `rows` (one string of w characters per tile row, the characters of `WorldGrid.from_text`), later ones win:
--   .  free   o  ore (a resource entity, oil wells too)   T  tree   R  rock (a minable simple-entity)   X  foreign (a neutral entity or an
--   unminable simple-entity)   E  enemy structure   #  cliff   ~  water (the tile collides with the character)   ?  unexplored (the
--   chunk is not generated)
-- Lists: `trees` {name, x, y}; `rocks` {name, x, y, lx, ly, rx, ry} (the tile box of the collision box); `own` {name, type, lx, ly, rx, ry,
-- dir} for every entity of the player's force except the character (the tile box of its collision box; `dir` the game's direction number).
-- The grid is a PLAN, not a verdict: the legality of every placement is asked from the game when the step runs.
local bridge = require("scripts.bridge")

local floor, ceil = math.floor, math.ceil
local MAX_SIDE = 128

-- entity types that are not part of the ground a character walks or a building stands on
local SKIP = { character = true, ["item-entity"] = true, ["entity-ghost"] = true, ["item-request-proxy"] = true, fish = true, corpse = true,
               unit = true, explosion = true, ["smoke-with-trigger"] = true, ["particle-source"] = true, projectile = true, ["highlight-box"] = true,
               ["flying-text"] = true, ["fire"] = true, ["stream"] = true, ["cliff-explosives"] = true, ["character-corpse"] = true,
               ["combat-robot"] = true, ["construction-robot"] = true, ["logistic-robot"] = true, ["sticker"] = true, ["beam"] = true,
               ["leaf-particle"] = true, ["rail-remnants"] = true, ["tile-ghost"] = true, ["deconstructible-tile-proxy"] = true, ["artillery-flare"] = true }

local function tile_box(e)
  local bb = e.bounding_box
  local lx, ly = floor(bb.left_top.x + 0.01), floor(bb.left_top.y + 0.01)
  local rx, ry = ceil(bb.right_bottom.x - 0.01) - 1, ceil(bb.right_bottom.y - 0.01) - 1
  if rx < lx then rx = lx end
  if ry < ly then ry = ly end
  return lx, ly, rx, ry
end

local function read_world(surface, x0, y0, w, h, force_name)
  local g = {}
  for j = 1, h do
    local r = {}
    for i = 1, w do r[i] = "." end
    g[j] = r
  end
  local function put(x, y, c)
    local i, j = x - x0 + 1, y - y0 + 1
    if i >= 1 and i <= w and j >= 1 and j <= h then g[j][i] = c end
  end
  local function put_box(lx, ly, rx, ry, c)
    for y = ly, ry do
      for x = lx, rx do put(x, y, c) end
    end
  end
  local area = { { x0, y0 }, { x0 + w, y0 + h } }
  local trees, rocks, own, wells = {}, {}, {}, {}
  local ore, tree_t, rock_t, foreign, enemy, cliff = {}, {}, {}, {}, {}, {}
  for _, e in pairs(surface.find_entities_filtered{ area = area }) do
    local t = e.type
    if t == "resource" then
      ore[#ore + 1] = e
      if e.name == "crude-oil" then wells[#wells + 1] = { floor(e.position.x), floor(e.position.y) } end -- the centre tile of a well: a pumpjack covers it and the eight around
    elseif t == "tree" then
      trees[#trees + 1] = { e.name, e.position.x, e.position.y }
      tree_t[#tree_t + 1] = e
    elseif t == "cliff" then
      cliff[#cliff + 1] = e
    elseif t == "simple-entity" then
      if prototypes.entity[e.name].mineable_properties.minable then
        local lx, ly, rx, ry = tile_box(e)
        rocks[#rocks + 1] = { e.name, e.position.x, e.position.y, lx, ly, rx, ry }
        rock_t[#rock_t + 1] = { lx, ly, rx, ry }
      else
        foreign[#foreign + 1] = e
      end
    elseif not SKIP[t] then
      local fname = e.force and e.force.name or "neutral"
      if fname == force_name then
        local lx, ly, rx, ry = tile_box(e)
        own[#own + 1] = { e.name, t, lx, ly, rx, ry, e.direction }
      elseif fname == "enemy" then
        enemy[#enemy + 1] = e
      else
        foreign[#foreign + 1] = e
      end
    end
  end
  for _, e in ipairs(ore) do put(floor(e.position.x), floor(e.position.y), "o") end
  for _, e in ipairs(tree_t) do put(floor(e.position.x), floor(e.position.y), "T") end
  for _, b in ipairs(rock_t) do put_box(b[1], b[2], b[3], b[4], "R") end
  for _, e in ipairs(foreign) do local lx, ly, rx, ry = tile_box(e); put_box(lx, ly, rx, ry, "X") end
  for _, e in ipairs(enemy) do local lx, ly, rx, ry = tile_box(e); put_box(lx, ly, rx, ry, "E") end
  for _, e in ipairs(cliff) do local lx, ly, rx, ry = tile_box(e); put_box(lx, ly, rx, ry, "#") end
  -- water: every tile that collides with the character (deep and shallow water; void)
  for _, t in pairs(surface.find_tiles_filtered{ area = area, collision_mask = "player" }) do
    put(t.position.x, t.position.y, "~")
  end
  -- unexplored: ungenerated chunks
  for cy = floor(y0 / 32), floor((y0 + h - 1) / 32) do
    for cx = floor(x0 / 32), floor((x0 + w - 1) / 32) do
      if not surface.is_chunk_generated({ cx, cy }) then put_box(cx * 32, cy * 32, cx * 32 + 31, cy * 32 + 31, "?") end
    end
  end
  local rows = {}
  for j = 1, h do rows[j] = table.concat(g[j]) end
  return rows, trees, rocks, own, wells
end

bridge.register("macro_world", function(req)
  local x0, y0, w, h = floor(tonumber(req.x0)), floor(tonumber(req.y0)), floor(tonumber(req.w)), floor(tonumber(req.h))
  if not (x0 and y0 and w and h) or w < 1 or h < 1 or w > MAX_SIDE or h > MAX_SIDE then
    error("macro_world: the rectangle must be at most " .. MAX_SIDE .. " x " .. MAX_SIDE .. " tiles")
  end
  local S = storage.macro
  local surface = (S and S.surface) or game.surfaces.nauvis or game.surfaces[1]
  local force = (S and S.force and S.force.name) or "player"
  local rows, trees, rocks, own, wells = read_world(surface, x0, y0, w, h, force)
  return { x0 = x0, y0 = y0, w = w, h = h, tick = game.tick, rows = rows, trees = trees, rocks = rocks, own = own, wells = wells }
end)

return { read_world = read_world }
