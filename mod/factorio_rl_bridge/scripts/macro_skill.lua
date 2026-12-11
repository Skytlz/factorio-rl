-- The job protocol of the logistics variant (docs/EXECUTOR.md section 14).
--
-- Under MacroSpec(logistics="inserters") a BUILD of a furnace kind runs as a JOB when the cell can be built: its bill of materials is
-- in stock and the factory has power.  Otherwise it is the flat build of the default game (a fallback that the flat_build_time scope
-- declares).  A job is run by the one builder (the character) BESIDE the factory:
--
--   begin    the planner chooses the cell's block (planner_site_choice), the bill of materials is taken from the stockpile (nothing is
--            granted), the poles of the site are placed as for any build (pole_lattice_wiring), the trees and rocks on the block were
--            cleared (free_clearing), and the executor puts a DEPOT chest at a fixed tile of the block: the job's source, scaffolding
--            (port_selection),
--   walk     the character walks to the block: ticks = distance / running speed, charged, then it is placed there (a teleport),
--   act      the skill places entities (and removes them again) one ACTION at a time through `macro_job_step`: each action costs
--            `place_ticks` of game time, in which the factory runs.  The action encoding and the observation (`macro_job_obs`) are those
--            of the arena (ArenaSpec of factorio_rl/envs/micro_env.py, level 4 of factorio_rl/envs/micro_levels.py): a policy trained
--            there transfers unchanged.  The oracle stub (factorio_rl/skills/oracle.py) acts through the same two ops, from the observation,
--   measure  after `done` (or the step budget) the factory runs `measure_ticks` and the cell's flow is measured,
--   end      connected | partial | failed | entity_destroyed | character_died | timeout.  A partial cell stays (the strategist
--            decides); a failed job takes its parts back (the items AND what they held return to the stockpile, counted).
--
-- The job's clock: the builder acts only when `game.tick >= J.clock`; every action advances J.clock by `place_ticks`.  The Python loop
-- (factorio_rl/skills/driver.py) issues actions between the strategist's steps while the clock allows, so the job advances beside the
-- factory in game time (an entity appears when the step that pays for it has passed, never earlier).
local plan = require("scripts.macro_plan")
local planes = require("scripts.planes")
local bridge = require("scripts.bridge")
local logistics = require("scripts.macro_logistics")
local mlog = require("scripts.macro_log")

local skill = {}

local floor, ceil, max, min = math.floor, math.ceil, math.max, math.min
local MANUAL = defines.build_check_type.manual
local D = defines.direction
local DIRS = { D.north, D.east, D.south, D.west } -- the arena's direction index 0..3 (micro.lua DIRS)
-- set by scripts/macro.lua (they need its machine registry)
skill.hooks = {}

-- The plane encoder object has a metatable, which Factorio's `storage` cannot hold: it lives here, rebuilt when needed.
local enc

local function encoder(S)
  if enc then return enc end
  local T = S.task
  local types, directional, items, fluids = {}, {}, {}, {}
  for i, t in ipairs(T.types) do
    types[t.name] = i - 1
    if t.dirs > 1 then directional[t.name] = true end
  end
  for i, n in ipairs(T.items) do items[n] = i - 1 end
  for i, n in ipairs(T.fluids) do fluids[n] = i - 1 end
  enc = planes.new{ types = types, items = items, fluids = fluids, directional = directional, lane_capacity = T.lane_capacity or 4,
                    fluid_volume = {} }
  return enc
end

local geo_cache = {}
local function geo(name)
  local g = geo_cache[name]
  if not g then
    local p = prototypes.entity[name]
    g = { w = p.tile_width, h = p.tile_height, rot = p.supports_direction and p.tile_width ~= p.tile_height, type = p.type }
    geo_cache[name] = g
  end
  return g
end
local function dims(g, d)
  if g.rot and d % 2 == 1 then return g.h, g.w end
  return g.w, g.h
end

--- The counters' entity class (trace.ENTITY_CLASSES) of a part of a cell, by the prototype's TYPE (not its name).
local function part_class(name)
  local t = prototypes.entity[name].type
  if t == "inserter" then return "inserters" end
  if t == "electric-pole" then return "poles" end
  if t == "transport-belt" or t == "underground-belt" or t == "splitter" then return "belts" end
  return "other"
end
skill.part_class = part_class

--- Count one part in a side of the counters.  Poles go to the pole counters the report reads (`macro_counters` replaces the
--- entity table's `poles` by `poles_lost` / `poles_healed`).
local function count_part(S, side, cls)
  if cls == "poles" then
    if side == "lost" then S.poles_lost = S.poles_lost + 1 else S.poles_healed = S.poles_healed + 1 end
  else
    S.ent[side][cls] = (S.ent[side][cls] or 0) + 1
  end
end

--- A cell was lost (macro.lua lose_machine, before its parts are destroyed): its parts besides the machine count as lost, and what was
--- lost is queued PER KIND, oldest first, for the job that builds that kind again (count_rebuilt).  An entry belongs to a lost machine
--- of the kind that is still waiting to be rebuilt: entries beyond `lost_pending` were replaced by a flat BUILD (which has no parts) and
--- are dropped, so a lost cell's parts are never credited to anything else and never stay pending behind a replaced machine.
function skill.lost_cell(S, K, m)
  S.lost_cells = S.lost_cells or {}
  local q = S.lost_cells[K.name]
  if not q then q = {}; S.lost_cells[K.name] = q end
  while #q > (S.lost_pending[K.name] or 0) do table.remove(q, 1) end
  local entry = {}
  for _, part in ipairs(m.cell.parts) do
    if part ~= m.e and part.valid then
      local cls = part_class(part.name)
      entry[cls] = (entry[cls] or 0) + 1
      count_part(S, "lost", cls)
    end
  end
  q[#q + 1] = entry
end

local function okey(ax, ay) return (ay + 32768) * 65536 + (ax + 32768) end -- tile key of J.owner (coordinates may be negative)

local function dist(a, b) return math.sqrt((a[1] - b[1]) ^ 2 + (a[2] - b[2]) ^ 2) end

-- ------------------------------------------------------------------ setup
--- Which kinds have a job skill (called by macro.reset after the kinds exist).  The task (cfg.job_task, sent by Python from the arena
--- level's TaskSpec) names the vocabulary, the inventory (the bill), the items, the window and the step budget.  A furnace kind is a job
--- kind when its machine is in the vocabulary with a count of one and its recipe takes solid ingredients; every other kind keeps the
--- flat build.
function skill.setup(S, spec)
  S.job, S.job_id, S.job_log, S.job_stats = nil, 0, {}, { started = 0, blocked = 0, flat = 0, depots = 0 }
  S.real_banked_in, S.real_banked_out = {}, {} -- the same, kept apart in what the cells delivered and what they took out (evidence report)
  S.real_banked, S.real_cells = {}, 0 -- real_moves of cells that are gone, and how many cells ever stood (docs/EXECUTOR.md 14.3)
  S.lost_items = {} -- the items in the output slots / chests of those machines (evidence 7)
  S.lost_fluid, S.lost_blind = {}, {} -- the fluid that left with the machines that were lost or taken away (per fluid), and the machines whose fluid could not be read (per kind): evidence 6
  S.direct_peak, S.direct_un = {}, {} -- the highest direct fluid value of every consumer that was ever joined to a maker, and the fluids with a pipe, tank or pump in the way (macro.lua peak / note_direct; evidence `direct`)
  S.task, enc, geo_cache = nil, nil, {}
  local T = S.cfg.job_task
  if not (spec.logistics and type(T) == "table" and prototypes.entity["inserter"] and #S.chest_priority > 0) then return end
  local inv_types = {}
  for _, t in ipairs(T.types) do inv_types[t.name] = true end
  local chest
  for _, c in ipairs(S.chest_priority) do
    if inv_types[c] then chest = chest or c end
  end
  if not (chest and inv_types["inserter"]) then return end
  local bill = {}
  for name, n in pairs(T.inventory) do bill[name] = n end
  for _, K in ipairs(S.kinds) do
    if K.role == "crafter" and K.ptype == "furnace" and inv_types[K.machine] and bill[K.machine] == 1 then
      local solid = true
      for name in pairs(K.ing) do
        if S.is_fluid[name] then solid = false end
      end
      if solid then
        S.job_kinds[K.name] = true
        K.cell_cls = plan.cell_class(S.P)
        K.cell_key = K.cell_cls.key .. ":cell"
      end
    end
  end
  if next(S.job_kinds) then
    S.task, S.task_chest, S.task_bill = T, chest, bill
    -- the depot is the level's SCENERY chest (the arena's ore chest, not a vocabulary type: the agent's own chests stay distinguishable)
    local sc = T.scenery and prototypes.entity[T.scenery]
    S.task_scenery = (sc and sc.type == "container" and not inv_types[T.scenery]) and T.scenery or chest
  end
end

--- Is the bill of a cell in stock?  (the machine, the inserters and the chest of the task's inventory.)
function skill.bill_in_stock(S)
  if not S.task then return false end
  for name, n in pairs(S.task_bill) do
    if S.inv.get_item_count(name) < n then return false end
  end
  return true
end

local function legal(S, name, pos, dir)
  local s = S.surface
  return s.can_place_entity{ name = name, position = pos, direction = dir, force = S.force, build_check_type = MANUAL }
    and not s.can_fast_replace{ name = name, position = pos, direction = dir, force = S.force }
end

--- Seconds until the builder is free (an estimate: what the running job still has to walk, act and measure).
function skill.busy_seconds(S)
  local J = S.job
  if not J then return 0 end
  local ticks
  if J.ex and skill.hooks.busy then
    ticks = skill.hooks.busy(S, J) -- the real builder (macro_builder.lua): the plan's ticks left
  else
    local left = (S.task.steps - J.used) * S.cfg.place_ticks + S.cfg.measure_ticks
    if J.phase == "walk" then
      ticks = max(0, J.due - game.tick) + left
    elseif J.phase == "act" then
      ticks = max(0, J.clock - game.tick) + left
    else
      ticks = max(0, J.due - game.tick)
    end
  end
  -- MacroSpec(builder_jobs=True, builder_kinds=True): the codec masks every BUILD while this is above 0 and the mod refuses a cell's BUILD while S.job is set,
  -- so a job still set never reads free.  The plan's time runs out on the tick of its last step, and the job ends at the next period (docs/EXECUTOR.md 15.12)
  if S.builder and S.builder.masked then ticks = max(ticks, 1) end
  return ticks / 60
end

-- ------------------------------------------------------------------ returning items
local function status_name(e)
  for n, v in pairs(defines.entity_status) do
    if v == e.status then return n end
  end
  return "?"
end

local function ret(J, name, n)
  J.returned[name] = (J.returned[name] or 0) + n
end

--- A machine leaves the registry (destroyed by enemies, removed, undone, picked up): the fluid in its boxes is gone with it, neither consumed nor held.  Read while the entity is valid
--- (the evidence's `lost_fluid`, per fluid); a machine whose entity is already invalid is counted in `lost_blind` (per kind) and the audit allows what its boxes could hold.
function skill.note_fluid_loss(S, m, K)
  if not S.lost_fluid then return end
  local inv = m.out or m.chest -- what `held` of the evidence counts while the machine stands: its output slots, a drill's chest; it is lost with it (evidence 7)
  pcall(function()
    if inv and inv.valid then
      for _, st in ipairs(inv.get_contents()) do S.lost_items[st.name] = (S.lost_items[st.name] or 0) + st.count end
    end
  end)
  local e = m.e
  local ok, c = pcall(function() if e and e.valid then return e.get_fluid_contents() end end)
  if ok and c then
    for f, a in pairs(c) do S.lost_fluid[f] = (S.lost_fluid[f] or 0) + a end
  elseif K and K.name then
    S.lost_blind[K.name] = (S.lost_blind[K.name] or 0) + 1
  end
end

--- Hand back what is inside entity `e` (counted per flow scope: a chest's contents are depot_hauling, a furnace's its own scopes).
local function empty_part(S, e)
  local function take(inv, scope)
    if not (inv and inv.valid) then return end
    for _, st in ipairs(inv.get_contents()) do
      local n = S.inv.insert{ name = st.name, count = st.count }
      if n > 0 then
        inv.remove{ name = st.name, count = n }
        logistics.count(S, scope, "removed", st.name, n)
      end
    end
  end
  if e.type == "container" or e.type == "logistic-container" then
    take(e.get_inventory(defines.inventory.chest), "depot_hauling")
  elseif e.type == "furnace" then
    take(e.get_inventory(defines.inventory.crafter_input), "ingredients")
    take(e.get_inventory(defines.inventory.crafter_output), "products")
    take(e.get_fuel_inventory(), "fuel")
  end
end

--- Take a part back: its contents and (for a part the job placed: `item`) its item return to the stockpile.
local function take_back(S, J, e, item)
  if not e.valid then return end
  empty_part(S, e)
  if item then
    S.inv.insert{ name = e.name, count = 1 }
    ret(J, e.name, 1)
    J.removed = J.removed + 1
  end
  if e.unit_number then S.units[e.unit_number] = nil end
  e.destroy()
end

local function give_back(S, J)
  for name, n in pairs(J.hold) do
    if n > 0 then
      S.inv.insert{ name = name, count = n }
      ret(J, name, n)
    end
  end
  J.hold = {}
end

--- A failed job takes everything it placed back (parts and what they held); the site is free again.
local function undo(S, J)
  local m = J.m
  local parts = {}
  for _, e in ipairs(J.pending) do parts[#parts + 1] = e end
  if m then
    for _, e in ipairs(m.cell.parts) do parts[#parts + 1] = e end
  end
  if m and m.cell then skill.bank_real(S, m) end -- the cell's real moves are read from the furnace's slots: bank them BEFORE the parts are emptied (``unregister`` banks them from empty slots otherwise: every finished plate reads as taken out by the cell's inserters; eleventh review 11-A5)
  for _, e in ipairs(parts) do if e.valid then empty_part(S, e) end end -- what the parts hold comes back FIRST (a counted move), so that ``unregister`` does not note it as lost with the machine (tenth review: lost_items would count a slot that comes back)
  if m then
    skill.hooks.unregister(S, m, false)
    J.m = nil
  end
  for _, e in ipairs(parts) do take_back(S, J, e, true) end
  J.pending = {}
  if J.depot and J.depot.valid then take_back(S, J, J.depot, false) end -- the executor's own chest: its contents return, it is no item
  plan.free_site(S.P, J.site)
end

local function net_spent(J)
  local out = {}
  for name, n in pairs(J.taken) do
    local s = n - (J.returned[name] or 0)
    if s > 0 then out[name] = s end
  end
  return out
end

--- Rebuilt is counted when the job ENDS with its cell standing (connected, partial, or kept), never when a part is placed: a job that fails
--- takes its parts back and counts nothing, and a part that is removed and placed again counts once.  The machine is rebuilt when the kind
--- has a lost machine pending (`lost_pending`, the pool the flat BUILD uses too); the parts are credited against the oldest queued lost
--- cell of the SAME kind (`lost_cells`), class by class, no more than that cell lost.
function skill.count_rebuilt(S, J)
  local K, m = J.K, J.m
  local pend = S.lost_pending[K.name] or 0
  local q = S.lost_cells and S.lost_cells[K.name]
  if q then
    while #q > pend do table.remove(q, 1) end -- replaced by a flat BUILD meanwhile
  end
  if pend < 1 then return end
  S.lost_pending[K.name] = pend - 1
  S.ent.rebuilt.machines = (S.ent.rebuilt.machines or 0) + 1
  local entry = q and table.remove(q, 1)
  if not entry then return end
  for _, part in ipairs(m.cell.parts) do
    if part ~= m.e and part.valid then
      local cls = part_class(part.name)
      if (entry[cls] or 0) > 0 then
        entry[cls] = entry[cls] - 1
        count_part(S, "rebuilt", cls)
      end
    end
  end
end

--- The canonical text of a finished job's record, for the hash the mod logs with it (``rh`` of the "job" line; review of issue 40, fix 2).  Every number is
--- printed with "%.14g" and the fields come in this fixed order; items_spent is sorted by item name.  ``factorio_rl.trace.job_canon`` builds the SAME text from the
--- X.jobs.jsonl record (the fields of the mod's raw record that the python side copies unchanged), so a record whose placements, items_spent, flow, times or any
--- other of these fields was edited after the game no longer matches the hash the mod logged.
local function jnum(x) return string.format("%.14g", tonumber(x) or 0) end
-- The real builder's own fields of a job record (log format 9, tenth review 10-A4): planned against actual ticks per phase, the step log, the side and adjust steps, the unstuck log ... They are known when the record is
-- hashed (``skill.hooks.record`` has put them into it) and are logged inside the text as the game's own JSON, which python parses and compares with the record (numbers within 1e-9), never re-renders.
local EXT_KEYS = { "planned", "actual", "counts", "steplog", "builder_ticks", "return_walk_ticks", "walk_straight_tiles", "stuck", "steps_done", "steps_planned", "side_steps", "adjust_steps", "unstuck", "unstuck_log",
  "reactive", "stuck_near", "adjust_timeouts" }
local function ext_text(rec)
  local t, any = {}, false
  for _, k in ipairs(EXT_KEYS) do
    if rec[k] ~= nil then t[k] = rec[k]; any = true end
  end
  return any and helpers.table_to_json(t) or "-"
end
local function canon_job(rec)
  local sp = {}
  for name, n in pairs(rec.items_spent or {}) do sp[#sp + 1] = tostring(name) end
  table.sort(sp)
  for i, name in ipairs(sp) do sp[i] = name .. ":" .. jnum(rec.items_spent[name]) end
  local an, cl = rec.anchor or {}, rec.clearing or {}
  local fl = rec.flow == nil and "-" or jnum(rec.flow)
  local ws = rec.window_s == nil and "-" or jnum(rec.window_s)
  local ms = {}
  for name in pairs(rec.machine_status or {}) do ms[#ms + 1] = tostring(name) end
  table.sort(ms)
  for i, name in ipairs(ms) do ms[i] = name .. ":" .. jnum(rec.machine_status[name]) end -- (log format 4: the machine status shares the record carries)
  return table.concat({ jnum(rec.job), tostring(rec.kind), tostring(rec.status), tostring(rec.fail_reason or ""), jnum(rec.t_start), jnum(rec.t_end), jnum(rec.ticks),
    jnum(an[1]), jnum(an[2]), jnum(rec.anchor_dist), jnum(rec.store_dist), jnum(rec.machines_at_start), jnum(rec.walk_ticks), jnum(rec.walk_tiles), jnum(rec.trips),
    jnum(rec.placements), jnum(rec.removed), jnum(rec.invalid), table.concat(sp, ","), jnum(cl.trees), jnum(cl.rocks), fl, ws, jnum(rec.actions), #ms > 0 and table.concat(ms, ",") or "-", tostring(rec.executor or "-"), ext_text(rec) }, "|") -- (log format 6: the executor the record names, "e3" for the real builder, is part of the record the mod vouches for)
end

local function finish(S, J, status, reason)
  if status == "entity_destroyed" then
    J.m = nil -- the registry already dropped the machine (lose_machine); the other parts went with it, and what they held is lost
    for _, e in ipairs(J.pending) do
      if e.valid then e.destroy() end
    end
    J.pending = {}
    if J.depot and J.depot.valid then J.depot.destroy() end
    plan.free_site(S.P, J.site)
  elseif status ~= "connected" and status ~= "partial" and not J.keep then
    undo(S, J)
  end
  if J.m and status ~= "entity_destroyed" then skill.count_rebuilt(S, J) end -- the cell stands: it replaces a lost one, if there is one
  give_back(S, J)
  if skill.hooks.cleanup then skill.hooks.cleanup(S, J) end -- the real builder: stop walking, free the blocks the job reserved
  local t_end = game.tick
  local rec = {
    job = J.id, kind = J.K.name, t_start = (J.t0 - S.tick0) / 60, t_end = (t_end - S.tick0) / 60, ticks = t_end - J.t0,
    anchor = { J.site.fp[1], J.site.fp[2] }, anchor_dist = J.anchor_dist, store_dist = J.store_dist or 0, machines_at_start = J.machines_at_start,
    walk_ticks = J.walk_ticks, walk_tiles = J.walk_tiles, trips = J.trips or 0, placements = J.placements, removed = J.removed,
    invalid = J.invalid, items_spent = net_spent(J),
    clearing = J.clearing,
    status = status, fail_reason = reason, flow = J.flow, window_s = J.window_s, product = J.product, machine_status = J.machine_status,
    actions = J.used,
  }
  if J.m and J.m.cell then J.m.cell.job = nil end
  local extra = skill.hooks.record and skill.hooks.record(S, J) -- the real builder: planned against actual ticks per phase
  if extra then
    for key, v in pairs(extra) do rec[key] = v end
  end
  S.job_log[#S.job_log + 1] = rec
  if S.mlog and not J.start_logged then -- the real builder (macro_builder.lua) starts its jobs itself and writes no job_start: the start is logged here, with the end, from the job's own record (review of issue 40, confirmation fix 1)
    mlog.write(S, S.mlog, { k = "job_start", job = J.id, kind = J.K.name, late = true }) -- `late`: written at the END of the job (the audit says it is no evidence of when the job started)
    J.start_logged = true
  end
  local rc = S.mlog and canon_job(rec) -- (log format 8: the text is logged WITH its hash, so python verifies the hash over the exact bytes and compares the numbers; the game's "%.14g" is not correctly rounded and python cannot re-render it)
  if S.mlog then mlog.write(S, S.mlog, { k = "job", job = rec.job, kind = rec.kind, status = rec.status, t_start = rec.t_start, t_end = rec.t_end, rh = mlog.sha256(rc), rc = rc }) end -- the mod's own witness of the job log (fifth review, A3)
  if S.job == J then S.job = nil end -- a released job (macro_builder.lua) is no longer the running one: the builder may be on the next job
  if J.released and S.measuring then
    for i, x in ipairs(S.measuring) do
      if x == J then
        table.remove(S.measuring, i)
        break
      end
    end
  end
end
skill.finish = finish
skill.canon_job = canon_job -- (read by the probe op macro_canon_probe: the live test of log format 8)

--- Log the start of a job (a `job_start` line) when it begins.  `start_job` does it itself; a dispatch that starts jobs another way (the real builder, macro_builder.lua) calls this right after `S.job = J`.
function skill.log_start(S, J)
  if S.mlog and not J.start_logged then
    mlog.write(S, S.mlog, { k = "job_start", job = J.id, kind = J.K.name })
    J.start_logged = true
  end
end

--- The machine of the running job was destroyed (macro.lua lose_machine calls this): the job ends, the registry is consistent.
function skill.on_destroyed(S, m, why)
  local J = S.job
  if J and J.m == m then
    J.m = nil
    finish(S, J, "entity_destroyed", why or "an entity of the job was destroyed")
    return
  end
  for _, R in ipairs(S.measuring or {}) do -- a released job whose window runs
    if R.m == m then
      R.m = nil
      return finish(S, R, "entity_destroyed", why or "an entity of the job was destroyed")
    end
  end
end


-- ------------------------------------------------------------------ real moves of the cells (logi-counters/3 `real_moves`)
--- What the cell's inserters moved at its ends, exact from the furnace: the ingredients delivered into it are the crafts it started times
--- the recipe's amounts plus what still sits in its input slot, the products taken out are the crafts it finished times the product
--- amounts less what still sits in its output slot (docs/LOGI_EVAL.md 5.1: one move per unit consumed and one per unit produced, no hops).
--- A machine that is gone keeps the last values read (a snapshot per report), so the counts never fall.
function skill.real_of(S, m)
  local c = m.cell
  if not c then return nil end
  local e = m.e
  if e and e.valid then
    local rin, rout = skill.real_parts(S, m)
    local out = {}
    for name, n in pairs(rin) do out[name] = n end
    for name, n in pairs(rout) do out[name] = (out[name] or 0) + n end
    c.real_snap, c.real_snap_in, c.real_snap_out = out, rin, rout
  end
  return c.real_snap
end

--- The same count split in what the cell's inserters delivered INTO the machine and what they took OUT of it, and assigning nothing (a read for the
--- evidence report: whether it is taken must not change what the counters later say).  A machine that is gone gives the last split `real_of` stored.
function skill.real_parts(S, m)
  local c = m.cell
  if not c then return {}, {} end
  local e = m.e
  if e and e.valid then
    local r = S.kinds[m.k].recipe and prototypes.recipe[S.kinds[m.k].recipe]
    if not r then return {}, {} end -- a lab cell (MacroSpec(builder_kinds=True)): a lab finishes no products; its packs are not counted as real moves
    local fin = e.products_finished
    local started = fin + (e.is_crafting() and 1 or 0)
    local inp, outp = e.get_inventory(defines.inventory.crafter_input), e.get_inventory(defines.inventory.crafter_output)
    local rin, rout = {}, {}
    for _, ing in ipairs(r.ingredients) do
      if ing.type == "item" then
        rin[ing.name] = (rin[ing.name] or 0) + started * ing.amount + (inp and inp.get_item_count(ing.name) or 0)
      end
    end
    for _, p in ipairs(r.products) do
      if p.type == "item" then
        local amt = (p.amount or ((p.amount_min + p.amount_max) / 2)) * (p.probability or 1)
        rout[p.name] = max(0, fin * amt - (outp and outp.get_item_count(p.name) or 0))
      end
    end
    return rin, rout
  end
  return c.real_snap_in or {}, c.real_snap_out or {}
end

--- A cell leaves the registry: its last counts are kept.
function skill.bank_real(S, m)
  local c = m.cell
  if not c or c.banked then return end
  local r = skill.real_of(S, m)
  c.banked = true
  for name, n in pairs(r or {}) do S.real_banked[name] = (S.real_banked[name] or 0) + n end
  for name, n in pairs(c.real_snap_in or {}) do S.real_banked_in[name] = (S.real_banked_in[name] or 0) + n end
  for name, n in pairs(c.real_snap_out or {}) do S.real_banked_out[name] = (S.real_banked_out[name] or 0) + n end
end

--- What the cells delivered into their machines and took out of them, cumulative, per item: the cells that are gone (banked, kept apart in and out) and the
--- ones that stand or are dead but not yet banked (their last split).  Assigns nothing.
function skill.real_split(S)
  local rin, rout = {}, {}
  for name, n in pairs(S.real_banked_in or {}) do rin[name] = n end
  for name, n in pairs(S.real_banked_out or {}) do rout[name] = n end
  for _, K in ipairs(S.kinds) do
    for _, m in ipairs(K.recs) do
      if m.cell and not m.cell.banked and not m.dead then
        local i, o = skill.real_parts(S, m)
        for name, n in pairs(i) do rin[name] = (rin[name] or 0) + n end
        for name, n in pairs(o) do rout[name] = (rout[name] or 0) + n end
      end
    end
  end
  return rin, rout
end

--- Cumulative real moves of all cells: those gone and those standing.
function skill.real_moves(S)
  local out = {}
  for name, n in pairs(S.real_banked or {}) do out[name] = n end
  for _, K in ipairs(S.kinds) do
    for _, m in ipairs(K.recs) do
      if m.cell and not m.cell.banked and not m.dead then
        for name, n in pairs(skill.real_of(S, m) or {}) do out[name] = (out[name] or 0) + n end
      end
    end
  end
  return out
end

--- The game ends while a job runs: the job ends with status `timeout` (the record's formats have no status for this), its parts stay.
function skill.abort(S)
  local copy = {}
  for i, R in ipairs(S.measuring or {}) do copy[i] = R end
  for _, R in ipairs(copy) do -- released jobs whose windows still run: ended like a running job, their cells stay
    R.keep = true
    finish(S, R, "timeout", "the game ended while the job's measurement window was running")
  end
  local J = S.job
  if not J then return end
  J.keep = true
  finish(S, J, "timeout", "the game ended while the job was running")
end

-- ------------------------------------------------------------------ begin
--- Start a job for kind `K` on `site` (the planner's choice: the cell's block), `poles` placed with `pole_item`; `cleared0` is the
--- planner's clearing count from before the site was prepared.  -> true | false, why  (macro.do_build has checked that the builder is
--- free, that the bill is in stock and that the factory has power).
function skill.begin(S, K, k, site, poles, pole_item, cleared0)
  local inv, P, T = S.inv, S.P, S.task
  local fp = site.fp -- {x0, y0, x1, y1}: the block without the node column
  -- the job's source: the depot chest, a fixed tile of the block (the executor's scaffolding: port_selection)
  local depot = S.surface.create_entity{ name = S.task_scenery, position = { fp[1] + 0.5, fp[2] + 0.5 }, force = S.force }
  if not depot then
    plan.reject_site(P, site)
    return false, "build " .. K.name .. ": the depot chest of the cell cannot be placed"
  end
  S.job_id = S.job_id + 1
  S.job_stats.depots = S.job_stats.depots + 1 -- the grant: a free chest of the scenery type (port_selection, docs/EXECUTOR.md 14.3)
  local J = { id = S.job_id, K = K, k = k, site = site, t0 = game.tick, phase = "walk", hold = {}, taken = {}, returned = {}, pending = {},
              owner = {}, depot = depot, placements = 0, removed = 0, invalid = 0, used = 0, cleared0 = cleared0 }
  J.machines_at_start = 0
  for _, K2 in ipairs(S.kinds) do J.machines_at_start = J.machines_at_start + K2.n end
  for name, n in pairs(S.task_bill) do -- the bill: nothing is granted
    inv.remove{ name = name, count = n }
    J.hold[name], J.taken[name] = n, n
  end
  if #poles > 0 then
    local placed = plan.place_poles(P, poles, pole_item, S.char)
    if placed > 0 then
      inv.remove{ name = pole_item, count = placed }
      S.placed = S.placed + placed
      J.taken[pole_item] = (J.taken[pole_item] or 0) + placed
    end
    for _, ex in ipairs(P.extra) do
      if ex.e and not ex.listed then
        ex.listed = true
        S.all_entities[#S.all_entities + 1] = ex.e
      end
    end
  end
  plan.commit_site(P, site)
  S.all_entities[#S.all_entities + 1] = depot
  -- the window of the task (arena size), centred on the block
  local W = T.size
  J.wx, J.wy = fp[1] - floor((W - (fp[3] - fp[1] + 1)) / 2), fp[2] - floor((W - (fp[4] - fp[2] + 1)) / 2)
  -- walking: the character is the builder; the time is charged, then it stands at the block (a teleport; the way is a straight line
  -- that ignores obstacles: both are named under character_only_courier in docs/EXECUTOR.md)
  local cp = S.char.position
  J.target = { fp[1] - 1.5, fp[2] + 3.5 }
  J.anchor_dist = dist({ cp.x, cp.y }, { fp[1] + 0.5, fp[2] + 0.5 })
  local speed = prototypes.entity["character"].running_speed -- tiles per tick
  J.walk_tiles = dist({ cp.x, cp.y }, J.target)
  J.walk_ticks = ceil(J.walk_tiles / speed)
  J.due = game.tick + J.walk_ticks
  -- the job's own clearing: what the planner removed for ITS site and poles between the BUILD's start (cleared0) and here.  Nothing else runs
  -- in between (one synchronous call), so the difference is exact; read later, the global counter would also hold the trees and rocks of the
  -- flat BUILDs the strategist makes while the job runs (review 2, bug 8)
  J.clearing = { trees = P.cleared.trees - cleared0.trees, rocks = P.cleared.rocks - cleared0.rocks }
  S.job = J
  if S.mlog then
    mlog.write(S, S.mlog, { k = "job_start", job = J.id, kind = J.K.name })
    J.start_logged = true
  end
  S.job_stats.started = S.job_stats.started + 1
  return true
end

-- ------------------------------------------------------------------ the action phase and the end
local function to_measure(S, J)
  if not J.m then return finish(S, J, "failed", "the skill ended the job without placing the machine") end
  J.phase = "measure"
  J.t_measure = max(game.tick, J.clock or 0)
  -- the window: the configured one, or three crafts of the machine when its cycle is long (a steel furnace makes nothing in 20 s)
  local K = J.K
  J.due = J.t_measure + max(S.cfg.measure_ticks, K.rate > 0 and ceil(3 * 60 / K.rate) or 0)
  J.finished0 = nil -- sampled when the window starts (J.t_measure can lie after game.tick, see advance)
  if K.role == "lab" then -- a lab finishes no products (products_finished is a crafting machine's): the window samples whether it works
    J.lab_n, J.lab_w = 0, 0
    return
  end
  if J.t_measure <= game.tick then J.finished0 = J.m.e.products_finished end
end

--- The measurement window of job `J` at tick `now`: the first sample, the lab's samples, and at the window's end the flow and the job's end.
local function measure_step(S, J, now)
  if J.lab_n then
    if now >= J.t_measure and now < J.due and J.m and J.m.e.valid then
      J.lab_n = J.lab_n + 1
      if J.m.e.status == defines.entity_status.working then J.lab_w = J.lab_w + 1 end
    end
  elseif J.finished0 == nil and now >= J.t_measure and J.m and J.m.e.valid then
    J.finished0 = J.m.e.products_finished
  end
  if now < J.due then return end
  local m = J.m
  if not (m and m.e.valid) then return finish(S, J, "entity_destroyed", "the furnace is gone") end
  J.window_s = (now - J.t_measure) / 60
  if J.lab_n then
    J.flow = J.lab_n > 0 and J.lab_w / J.lab_n or 0 -- a lab: the share of the window's samples in which it worked (not items per second)
  else
    local amount = 0
    for _, p in ipairs(prototypes.recipe[J.K.recipe].products) do
      if p.type == "item" then amount = amount + (p.amount or ((p.amount_min + p.amount_max) / 2)) * (p.probability or 1) end
      J.product = J.product or p.name
    end
    J.flow = (m.e.products_finished - (J.finished0 or m.e.products_finished)) * amount / J.window_s
  end
  J.machine_status = { [status_name(m.e)] = 1 }
  local powered = true
  for _, part in ipairs(m.cell.parts) do
    if part.valid and part.type == "inserter" and part.status == defines.entity_status.no_power then powered = false end
  end
  if J.flow > 0 and powered then return finish(S, J, "connected", nil) end
  if not powered then return finish(S, J, "partial", "an inserter of the cell has no power") end
  if J.lab_n then return finish(S, J, "partial", "the lab did not work in the measured window") end
  return finish(S, J, "partial", "the furnace made nothing in the measured window")
end

--- The released jobs (macro_builder.lua, BuilderConfig.release): the builder left them at their last placement; their windows run on here.
function skill.advance_measuring(S)
  local list = S.measuring
  if not (list and #list > 0) then return end
  local now = game.tick
  local copy = {}
  for i, J in ipairs(list) do copy[i] = J end
  for _, J in ipairs(copy) do measure_step(S, J, now) end
end

--- The job's daemon step (macro.on_period, every `period` ticks): the walk ends, the measurement window ends.
function skill.advance(S)
  if S.measuring then skill.advance_measuring(S) end
  local J = S.job
  if not J then return end
  if not (S.char and S.char.valid) then return finish(S, J, "character_died", "the character is gone") end
  local now = game.tick
  if now - J.t0 > S.cfg.job_timeout then
    return finish(S, J, "timeout", "the job took longer than " .. S.cfg.job_timeout .. " ticks")
  end
  if J.phase == "measure" then return measure_step(S, J, now) end
  if now < J.due then return end
  if J.phase == "walk" then
    local to = S.surface.find_non_colliding_position("character", J.target, 8, 0.5)
    S.char.teleport(to or J.target)
    local cp = S.char.position
    J.stand = { x = cp.x, y = cp.y }
    J.phase, J.clock = "act", now
    return
  end
end

--- The builder stands at the cell while the job acts.  A flat BUILD of another kind that the strategist makes meanwhile moves the
--- character off ITS site (move_character_away in macro_plan.lua: a collision rule, not a walk); the job puts it back at its place
--- (a teleport, no time charged: named under character_only_courier like the others).
local function restore(S, J)
  if J.phase ~= "act" or not J.stand or not (S.char and S.char.valid) then return end
  local c = S.char.position
  if (c.x - J.stand.x) ^ 2 + (c.y - J.stand.y) ^ 2 > 0.25 then
    local to = S.surface.find_non_colliding_position("character", J.stand, 4, 0.5)
    S.char.teleport(to or J.stand)
  end
end

local function add_part(S, J, e)
  local m = J.m
  m.cell.parts[#m.cell.parts + 1] = e
  S.units[e.unit_number] = m
  if e.type == "container" or e.type == "logistic-container" then
    m.cell.outs[#m.cell.outs + 1] = e.get_inventory(defines.inventory.chest)
  end
end

local function reject(J, why)
  J.invalid = J.invalid + 1
  return { s = 2, why = why }
end

--- One action of the skill in the arena's encoding: kind "place" (t = vocabulary index, x, y = window tile of the footprint's top-left
--- corner, d = direction index), "remove" (x, y) or "done".  -> {s = 0 placed | 1 done | 2 rejected | 3 removed, ...}.  A rejected action
--- takes no time; every other one advances the job's clock by `place_ticks`.
function skill.step(S, req)
  local J, T = S.job, S.task
  if not (J and T) then return { s = 2, why = "no job is running" } end
  if J.phase ~= "act" then return { s = 2, why = "the job is not in its action phase (" .. J.phase .. ")" } end
  if not (J.depot and J.depot.valid) then -- destroyed before the machine stood: nothing was registered, so no event told the job
    finish(S, J, "entity_destroyed", "the depot chest is gone")
    return { s = 2, why = "the depot chest of the job is gone: the job ended" }
  end
  restore(S, J)
  local now = game.tick
  if now < J.clock then return { s = 2, why = "the builder is busy for " .. (J.clock - now) .. " more ticks", wait = J.clock - now } end
  local kind = req.kind
  local function charged(res)
    J.used = J.used + 1
    J.clock = J.clock + S.cfg.place_ticks -- the action's own time: a long strategist step lets the builder catch up on several, never earlier than the clock
    res.used, res.clock, res.now = J.used, J.clock, now
    if J.used >= T.steps then to_measure(S, J) end
    return res
  end
  if kind == "done" then
    to_measure(S, J)
    return { s = 1, used = J.used }
  end
  local W, fp = T.size, J.site.fp
  if kind == "remove" then
    local e = J.owner[okey(J.wx + req.x, J.wy + req.y)]
    if not (e and e.valid) then return reject(J, "nothing the job placed stands on that tile") end
    local g = geo(e.name)
    local name = e.name
    -- forget the part everywhere
    for key, o in pairs(J.owner) do
      if o == e then J.owner[key] = nil end
    end
    for i = #J.pending, 1, -1 do
      if J.pending[i] == e then table.remove(J.pending, i) end
    end
    local m = J.m
    if m then
      if e == m.e then
        local rest = {}
        for _, p in ipairs(m.cell.parts) do
          if p ~= e then rest[#rest + 1] = p end
        end
        skill.hooks.unregister(S, m, false)
        J.m = nil
        for _, p in ipairs(rest) do
          if p.valid and p.unit_number then S.units[p.unit_number] = nil end
          J.pending[#J.pending + 1] = p
        end
      else
        for i = #m.cell.parts, 1, -1 do
          if m.cell.parts[i] == e then table.remove(m.cell.parts, i) end
        end
        m.cell.outs = {}
        for _, p in ipairs(m.cell.parts) do
          if p.type == "container" and p.valid then m.cell.outs[#m.cell.outs + 1] = p.get_inventory(defines.inventory.chest) end
        end
      end
    end
    empty_part(S, e)
    if e.unit_number then S.units[e.unit_number] = nil end
    e.destroy()
    J.hold[name] = (J.hold[name] or 0) + 1
    J.removed = J.removed + 1
    return charged({ s = 3, x = req.x, y = req.y })
  end
  if kind ~= "place" then return reject(J, "unknown action kind " .. tostring(kind)) end
  local tp = T.types[(req.t or -1) + 1]
  if not tp then return reject(J, "no such entity type " .. tostring(req.t)) end
  local name, d = tp.name, req.d or 0
  local g = geo(name)
  local w, h = dims(g, d)
  local x, y = req.x, req.y
  if (J.hold[name] or 0) < 1 then return reject(J, "no " .. name .. " left in the job's bill") end
  if x < 0 or y < 0 or x + w > W or y + h > W then return reject(J, "outside the window") end
  local ax, ay = J.wx + x, J.wy + y
  if ax < fp[1] or ay < fp[2] or ax + w - 1 > fp[3] or ay + h - 1 > fp[4] then return reject(J, "outside the cell's block") end
  if name == J.K.machine and J.m then return reject(J, "one " .. name .. " per job") end
  local pos = { ax + w / 2, ay + h / 2 }
  local c = S.char.position
  if dist({ c.x, c.y }, pos) > prototypes.entity["character"].build_distance then return reject(J, "out of the builder's reach") end
  local dir = (tp.dirs > 1) and DIRS[d + 1] or D.north
  if not legal(S, name, pos, dir) then return reject(J, "the game refuses " .. name .. " at " .. ax .. "," .. ay) end
  local e = S.surface.create_entity{ name = name, position = pos, direction = dir, force = S.force }
  if not e then return reject(J, "create_entity refused " .. name) end
  J.hold[name] = J.hold[name] - 1
  J.placements = J.placements + 1
  S.placed = S.placed + 1
  S.all_entities[#S.all_entities + 1] = e
  for j = 0, h - 1 do
    for i = 0, w - 1 do J.owner[okey(ax + i, ay + j)] = e end
  end
  if name == J.K.machine then
    local m = skill.hooks.register(S, J.K, J.k, e, nil)
    m.site = J.site
    S.real_cells = S.real_cells + 1
    m.cell = { job = J, parts = { e }, outs = {}, depot = J.depot, in_inv = J.depot.get_inventory(defines.inventory.chest) }
    S.units[e.unit_number] = m
    S.units[J.depot.unit_number] = m
    J.m = m
    for _, p in ipairs(J.pending) do
      if p.valid then add_part(S, J, p) end
    end
    J.pending = {}
  elseif J.m then
    add_part(S, J, e)
  else
    J.pending[#J.pending + 1] = e
  end
  return charged({ s = 0, x = x, y = y })
end


skill.legal = legal -- for the real builder (macro_builder.lua)
skill.to_measure = to_measure

-- ------------------------------------------------------------------ ops
--- What the skill sees: the arena's observation of the window of the running job, as the game reports it.  The mod returns the raw
--- facts (plane writes of planes.lua, one row of free anchors per mask class, the tiles of what the job placed, the bill, the goal
--- tile, blocked tiles, ore levels); factorio_rl/skills/view.py assembles them with the arena's own functions
--- (ArenaVecEnv._apply_sense, _apply_rows, _observe), so the tensors and the mask are the arena's.  req.classes lists the mask classes
--- as the ArenaSpec has them: {name, w, h, dir}.
bridge.register("macro_job_obs", function(req)
  local S = storage.macro
  if not S then error("macro: no episode") end
  local J, T = S.job, S.task
  if not (J and T) then return { active = false } end
  if not (J.depot and J.depot.valid) then
    finish(S, J, "entity_destroyed", "the depot chest is gone")
    return { active = false }
  end
  restore(S, J)
  local W, fp = T.size, J.site.fp
  local ctx = { ai = 0, ox = J.wx, oy = J.wy, W = W, H = W }
  local en, out = encoder(S), {}
  local area = { { J.wx, J.wy }, { J.wx + W, J.wy + W } }
  local ents, poles = {}, {}
  -- LuaEntity values are not stable table keys (find_entities_filtered returns other objects than the ones J.owner holds), so the set of
  -- the job's parts is keyed by unit_number: "A unique number identifying this entity for the lifetime of the save ... Only entities
  -- inheriting from EntityWithOwnerPrototype, as well as ItemRequestProxyPrototype and EntityGhostPrototype are assigned a unit number.
  -- Returns nil otherwise" (LuaEntity.unit_number).  Every type the job places inherits it (furnace, inserter, container, belt, pole);
  -- for one that did not, `is_owned` falls back to the tile of the entity's position (always inside its footprint) and its name.  (Not
  -- script.register_on_object_destroyed: its registration number is stable for any object, but registering is a permanent global side effect.)
  local owned = {}
  for _, o in pairs(J.owner) do
    if o.valid and o.unit_number then owned[o.unit_number] = true end
  end
  local function is_owned(e)
    if e.unit_number then return owned[e.unit_number] == true end
    local o = J.owner[okey(floor(e.position.x), floor(e.position.y))]
    return o ~= nil and o.valid and o.name == e.name
  end
  for _, e in pairs(S.surface.find_entities_filtered{ area = area }) do
    local kind = e.type
    if kind ~= "resource" and kind ~= "item-entity" and kind ~= "character" and kind ~= "tree" and kind ~= "simple-entity" then
      ents[#ents + 1] = e
    end
  end
  for _, e in ipairs(ents) do -- static planes (a_register): everything the job did not place is FIXED
    if not is_owned(e) then
      local x0, y0, w, h = en:_box(e, ctx)
      for j = 0, h - 1 do
        for i = 0, w - 1 do
          local x, y = x0 + i, y0 + j
          if x >= 0 and y >= 0 and x < W and y < W then out[#out + 1] = string.format("%04x%02x%02x%02x%02x", 0, planes.CODE.FIXED, x, y, 255) end
        end
      end
    end
    en:static(e, ctx, out)
  end
  for _, e in ipairs(ents) do en:open(e, ctx, out) end
  for _, e in ipairs(ents) do en:dynamic(e, ctx, out) end
  for _, e in pairs(S.surface.find_entities_filtered{ area = { { J.wx - 4, J.wy - 4 }, { J.wx + W + 4, J.wy + W + 4 } }, type = "electric-pole" }) do
    poles[#poles + 1] = e
  end
  en:power(poles, ctx, out)
  -- one row of free anchors per class: the arena's can_place_entity and not can_fast_replace, and what only a real game has: the
  -- cell's block (everything else of the window is blocked) and the builder's reach
  local rows, reach = {}, prototypes.entity["character"].build_distance
  local c = S.char.position
  for ci, C in ipairs(req.classes) do
    local r = {}
    local hw, hh = C.w / 2, C.h / 2
    for y = 0, W - C.h do
      local row = 0
      for x = 0, W - C.w do
        local ax, ay = J.wx + x, J.wy + y
        if ax >= fp[1] and ay >= fp[2] and ax + C.w - 1 <= fp[3] and ay + C.h - 1 <= fp[4]
          and dist({ c.x, c.y }, { ax + hw, ay + hh }) <= reach
          and legal(S, C.name, { ax + hw, ay + hh }, DIRS[C.dir + 1]) then
          row = row + 2 ^ x
        end
      end
      r[y + 1] = row
    end
    rows[ci] = r
  end
  local own = {}
  for key, _ in pairs(J.owner) do own[#own + 1] = { key % 65536 - 32768 - J.wx, floor(key / 65536) - 32768 - J.wy } end
  local inv = {}
  for i, t in ipairs(T.types) do inv[i] = J.hold[t.name] or 0 end
  local blocked, ore = {}, {}
  for y = 0, W - 1 do
    for x = 0, W - 1 do
      local ax, ay = J.wx + x, J.wy + y
      local inside = ax >= fp[1] and ay >= fp[2] and ax <= fp[3] and ay <= fp[4]
      local wet = S.surface.count_tiles_filtered{ area = { { ax + 0.1, ay + 0.1 }, { ax + 0.9, ay + 0.9 } }, collision_mask = "water_tile", limit = 1 } > 0
      blocked[#blocked + 1] = (inside and not wet) and 0 or 1
    end
  end
  if T.resource then -- a task without a resource has no ore (a nil name would drop the filter and list every entity)
    for _, r in pairs(S.surface.find_entities_filtered{ area = area, name = T.resource }) do
      local x, y = floor(r.position.x) - J.wx, floor(r.position.y) - J.wy
      if x >= 0 and y >= 0 and x < W and y < W then ore[#ore + 1] = { x, y, r.amount } end
    end
  end
  local dp = J.depot.position
  return { active = true, phase = J.phase, now = game.tick, clock = J.clock or J.due, used = J.used, steps = T.steps, job = J.id,
           ox = J.wx, oy = J.wy, W = W, planes = planes.format(out), rows = rows, own = own, inv = inv, blocked = blocked, ore = ore,
           goal = { { floor(dp.x) - J.wx, floor(dp.y) - J.wy } } }
end)

--- One action of the skill (the arena's encoding, see skill.step).
bridge.register("macro_job_step", function(req)
  local S = storage.macro
  if not S then error("macro: no episode") end
  return skill.step(S, req)
end)

--- Finished jobs since index `since` (raw records; Python adds the reference flow and the skill's identity), and the builder's state.
bridge.register("macro_jobs", function(req)
  local S = storage.macro
  if not S then error("macro: no episode") end
  if req.abort then skill.abort(S) end
  local new = {}
  for k = (req.since or 0) + 1, #(S.job_log or {}) do new[#new + 1] = S.job_log[k] end
  local st = S.job_stats or {}
  return { n = #(S.job_log or {}), new = new, busy = skill.busy_seconds(S), running = S.job ~= nil,
           phase = S.job and S.job.phase or "", clock = S.job and (S.job.clock or S.job.due) or 0, now = game.tick,
           started = st.started or 0, blocked = st.blocked or 0, flat = st.flat or 0, depots = st.depots or 0,
           builder = st.builder or 0, flat_why = st.flat_why or {} }
end)

--- The skill identity the python side gave to finished jobs (``skill_hash`` of the job records: the mod does not know it, the executor does).  Each entry is
--- logged as a "job_skill" line, so the hash a record carries is the one the executor reported when the job ended (review of issue 40, fix 2).  Writes only that line.
bridge.register("macro_job_skills", function(req)
  local S = storage.macro
  if not S then error("macro: no episode") end
  local n = 0
  for _, e in ipairs(type(req.skills) == "table" and req.skills or {}) do
    if S.mlog then mlog.write(S, S.mlog, { k = "job_skill", job = e.job, skill_hash = tostring(e.hash), window = tonumber(e.window), level = tonumber(e.level) }) end
    n = n + 1
  end
  return { n = n }
end)

return skill
