-- Defence layer of the macro executor: where turrets go.
--
-- The agent only says BUILD(gun-turret) or BUILD(flamethrower-turret); this module decides
-- where the turret protects most.  Measured (docs/EXECUTOR.md, "Defence"): attack groups run
-- from their nest straight into the polluting factory and eat whatever stands there, most of
-- it in the dense core; a ring of turrets around the outline of a big factory leaves the
-- inside unprotected.  Turrets are therefore placed *among* the machines:
--
--   assets      every machine the agent has built weighs 1 plus its pollution (attacks go for
--               polluted places: a drill weighs about 3, a boiler 6, a lab 1), more on the
--               side of the factory that faces the enemy nests (the survey lists the nests
--               around the spawn and is refreshed every five game minutes); a place where a
--               machine was lost in the last quarter of an hour weighs 3, so turrets follow
--               the attacks.  Assets are summed in cells of 6 tiles.
--   batteries   turrets stand in groups ("batteries") so that they cover each other; a
--               battery protects the assets within COVER tiles of its first turret.
--   protection  assets covered by c turrets count as protected to c / (c + 3): the first
--               turrets of a place matter most (measured: 8 turrets hold what 24 hold as long
--               as the groups are small).
--   the next    goes where it adds most protection: it joins a battery or founds a new one,
--   turret      whichever protects more (the sum over the assets in reach of
--               weight x (protection with one turret more - protection now)).  A battery of
--               one is completed to a pair first.  So the district gets the first turrets, and
--               every other cluster that pollutes or is being attacked - each ore field with
--               drills (attack groups head for the drills: they pollute most), the power
--               plant, the oil field - gets a pair long before the district has all it wants:
--               of 24 turrets about half go to the district.
--   the spot    the free spot nearest to the battery on a 3-tile grid (not on water, ore or a
--               pole node), so a battery's turrets stand within a few tiles of each other.
--
-- Gun turrets need no electricity.  Flamethrower turrets face away from the middle of the
-- factory.  Ammunition, flamethrower fluid and repairs come from the stockpile through the
-- daemon (scripts/macro_logistics.lua).
local plan = require("scripts.macro_plan")

local defence = {}

local floor, sqrt, max, min, abs = math.floor, math.sqrt, math.max, math.min, math.abs
local CELL = 6 -- tiles per asset cell
local COVER = 14 -- a battery protects machines this close (gun turrets shoot 18 tiles)
local JOIN = 8 -- turrets this close to a battery's first turret belong to it
local APART = 12 -- a new battery is founded at least this far from the others
local HALF = 3 -- turrets that protect a place to one half
local FACING = { defines.direction.east, defines.direction.south, defines.direction.west, defines.direction.north }

-- cells within COVER tiles of a cell
local NEAR = {}
for dx = -3, 3 do
  for dy = -3, 3 do
    if (dx * CELL) ^ 2 + (dy * CELL) ^ 2 <= (COVER + 1) ^ 2 then NEAR[#NEAR + 1] = { dx, dy } end
  end
end

-- candidate spots around a battery: a 3-tile grid, nearest first
local SPOTS = {}
for dx = -12, 12, 3 do
  for dy = -12, 12, 3 do SPOTS[#SPOTS + 1] = { dx, dy, dx * dx + dy * dy } end
end
table.sort(SPOTS, function(a, b)
  if a[3] ~= b[3] then return a[3] < b[3] end
  if a[1] ~= b[1] then return a[1] < b[1] end
  return a[2] < b[2]
end)

local function ckey(cx, cy) return (cx + 8192) * 16384 + (cy + 8192) end

--- Enemy nests around the spawn (refreshed every five game minutes or on demand).
function defence.refresh_nests(S, now)
  if not now and S.nest_tick and game.tick - S.nest_tick < 18000 then return end
  S.nest_tick = game.tick
  local o, R = S.origin, S.cfg.nest_radius
  local nests = {}
  for _, e in ipairs(S.surface.find_entities_filtered{
    area = { { o.x - R, o.y - R }, { o.x + R, o.y + R } }, type = "unit-spawner", force = "enemy" }) do
    nests[#nests + 1] = { x = e.position.x, y = e.position.y }
  end
  S.nests = nests
end

--- Asset cells, batteries and the choice for the next turret.
--- -> { options = {{x, y, score, join = battery index or nil}, ...} best first, batteries, cells, mx, my }
function defence.analyse(S)
  defence.refresh_nests(S)
  -- the machines and their middle
  local pts, wts, sx, sy = {}, {}, 0, 0
  for _, K in ipairs(S.kinds) do
    if K.role ~= "turret" then
      for _, m in ipairs(K.recs) do
        if m.e.valid then
          local p = m.e.position
          pts[#pts + 1] = p
          wts[#pts] = K.asset
          sx, sy = sx + p.x, sy + p.y
        end
      end
    end
  end
  local mx, my = S.origin.x + 0.5, S.origin.y + 0.5
  if #pts > 0 then mx, my = sx / #pts, sy / #pts end
  -- the direction the threat comes from: nearer nests count more
  local tx, ty, tw = 0, 0, 0
  for _, nest in ipairs(S.nests or {}) do
    local dx, dy = nest.x - mx, nest.y - my
    local d = max(60, sqrt(dx * dx + dy * dy))
    local v = (250 / d) ^ 2
    tx, ty, tw = tx + v * dx / d, ty + v * dy / d, tw + v
  end
  if tw > 0 then tx, ty = tx / tw, ty / tw end
  local cells, order = {}, {}
  local function add(x, y, w)
    local cx, cy = floor(x / CELL), floor(y / CELL)
    local key = ckey(cx, cy)
    local c = cells[key]
    if not c then
      c = { cx = cx, cy = cy, w = 0, c = 0 }
      cells[key] = c
      order[#order + 1] = c
    end
    c.w = c.w + w
  end
  for i, p in ipairs(pts) do
    local dx, dy = p.x - mx, p.y - my
    local d = sqrt(dx * dx + dy * dy)
    local facing = d > 1 and max(0, (dx * tx + dy * ty) / d) or 0
    add(p.x, p.y, wts[i] * (1 + facing))
  end
  local horizon = game.tick - S.tick0 - 54000 -- losses of the last 15 game minutes
  local lost = S.threat.lost
  for k = #lost, 1, -1 do
    if lost[k].tick < horizon then break end
    add(lost[k].x, lost[k].y, 3)
  end
  if #order == 0 then add(mx, my, 1) end -- nothing built yet: guard the spawn
  -- batteries
  local batteries = {}
  for _, m in ipairs(S.turrets) do
    if m.e.valid then
      local p = m.e.position
      local home
      for _, b in ipairs(batteries) do
        if abs(p.x - b.x) <= JOIN and abs(p.y - b.y) <= JOIN then home = b; break end
      end
      if home then
        home.n = home.n + 1
      else
        batteries[#batteries + 1] = { x = p.x, y = p.y, n = 1, v = 0 }
      end
    end
  end
  for _, b in ipairs(batteries) do
    local bx, by = floor(b.x / CELL), floor(b.y / CELL)
    for _, o in ipairs(NEAR) do
      local c = cells[ckey(bx + o[1], by + o[2])]
      if c then c.c = c.c + b.n end
    end
  end
  -- what one more turret in reach of the cell (cx, cy) adds: assets covered by c turrets are
  -- protected to c / (c + HALF)
  local function gain(cx, cy)
    local g = 0
    for _, o in ipairs(NEAR) do
      local c = cells[ckey(cx + o[1], cy + o[2])]
      if c then g = g + c.w * HALF / ((c.c + HALF) * (c.c + HALF + 1)) end
    end
    return g
  end
  -- join a battery (a single turret gets its partner first) ...
  local options = {}
  for i, b in ipairs(batteries) do
    b.v = gain(floor(b.x / CELL), floor(b.y / CELL))
    options[#options + 1] = { score = b.v + (b.n == 1 and 1e6 or 0), x = floor(b.x), y = floor(b.y), join = i }
  end
  -- ... or found a new one where uncovered assets are worth most
  local seen = {}
  for _, c0 in ipairs(order) do
    for dx = -1, 1 do
      for dy = -1, 1 do
        local cx, cy = c0.cx + dx, c0.cy + dy
        local key = ckey(cx, cy)
        if not seen[key] then
          seen[key] = true
          local px, py = cx * CELL + CELL / 2, cy * CELL + CELL / 2
          local free = true
          for _, b in ipairs(batteries) do
            if abs(px - b.x) < APART and abs(py - b.y) < APART then free = false; break end
          end
          if free then
            local score = gain(cx, cy)
            if score > 0 then options[#options + 1] = { score = score, x = floor(px), y = floor(py) } end
          end
        end
      end
    end
  end
  table.sort(options, function(a, b)
    if a.score ~= b.score then return a.score > b.score end
    if a.x ~= b.x then return a.x < b.x end
    return a.y < b.y
  end)
  return { options = options, batteries = batteries, cells = #order, mx = mx, my = my }
end

--- Where the next turret of kind K goes, or nil.
function defence.site(S, K)
  local P = S.P
  local a = defence.analyse(S)
  for k = 1, min(#a.options, 40) do -- the best option that has a free spot
    local o = a.options[k]
    -- flamethrower turrets look away from the middle of the factory
    local dx, dy = o.x - a.mx, o.y - a.my
    local dir = abs(dx) >= abs(dy) and (dx >= 0 and FACING[1] or FACING[3]) or (dy >= 0 and FACING[2] or FACING[4])
    local w, h = K.w, K.h
    if dir == defines.direction.east or dir == defines.direction.west then w, h = K.h, K.w end
    for _, sp in ipairs(SPOTS) do
      local x0, y0 = o.x + sp[1], o.y + sp[2]
      local fp = { x0, y0, x0 + w - 1, y0 + h - 1 }
      local pos = { x0 + w / 2, y0 + h / 2 }
      if plan.spot_ok(P, K.machine, fp, pos, dir) then
        return { kind = "turret", fp = fp, name = K.machine, pos = pos, dir = dir }
      end
    end
  end
  return nil
end

return defence
