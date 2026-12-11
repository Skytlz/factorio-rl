-- The macro executor: strategist-level actions carried out in the real game.
--
--   /rl {"op": "macro_reset", "spec": <MacroSpec.to_json()>, "cfg": {...}}   start an episode on this map
--   /rl {"op": "macro_step", "v": verb, "arg": name, "ticks": n}          apply one action, run n ticks
--   /rl {"op": "macro_obs"}                                                 -> RawObs fields (or "busy")
--   /rl {"op": "macro_info"}                                                diagnostics
--
-- One action = one RCON call: the op applies the action and sets game.ticks_to_run, the
-- engine then advances exactly that many ticks at full speed while the logistics daemon
-- (scripts/macro_logistics.lua) feeds the machines, and "macro_obs" reports the new state.
--
-- What is real: every entity is created with surface.create_entity after the game's own
-- placement check and is paid for from the stockpile; recipes, fuel, electricity, mining,
-- research, hand crafting (the character's crafting queue) and the rocket are engine
-- mechanics.  What is not: items and fluids move without belts, inserters and pipes
-- (virtual logistics), manual mining is instant book-keeping on real resource entities,
-- the builder clears trees and rocks instantly, the character does not have to walk, and a
-- mining drill that has emptied its slot is moved to a fresh one (or picked up) for free.
--
-- See docs/EXECUTOR.md and docs/MACRO_SPEC.md.
local bridge = require("scripts.bridge")
local plan = require("scripts.macro_plan")
local survey = require("scripts.macro_survey")
local logistics = require("scripts.macro_logistics")
local defence = require("scripts.macro_defence")
local skill = require("scripts.macro_skill")
local builder = require("scripts.macro_builder")
local mlog = require("scripts.macro_log")

local macro = {}

-- docs/LOGI_EVAL.md section 5.1, in the order of factorio_rl/trace.py ABSTRACTIONS
macro.ABSTRACTIONS = { "flat_build_time", "free_clearing", "free_drill_moves", "character_indestructible", "inventory_bonus",
                       "hand_mining_bookkeeping", "hand_craft_from_stockpile", "stock_caps", "battery_planner", "pole_healing",
                       "pole_lattice_wiring", "planner_site_choice", "port_selection", "oracle_skill_stub", "stockpile_hub",
                       "character_only_courier" }

local floor, ceil, max, min = math.floor, math.ceil, math.max, math.min
local concat = table.concat

--- Is a BUILD of kind `K` a job (docs/EXECUTOR.md 15.9 step 2)?  The R1 skill's job kinds (`S.job_kinds`, the furnace kinds of the job level), and with the
--- real builder also the kinds Python sent in `cfg.builder.kinds` (`S.builder_kinds`, set by builder.setup only under MacroSpec(builder_kinds=True)).  With
--- the builder off, or the setting off, this is the old test `S.job_kinds[K.name]`.
local function is_job(S, K)
  return S.job_kinds[K.name] or (S.builder ~= nil and S.builder_kinds ~= nil and S.builder_kinds[K.name] == true)
end

--- The site-cache key and the lattice class of kind `K`'s cell: a builder kind's own class (one per machine footprint), else the R1 cell class.
local function cell_key(K) return K.builder_cell_key or K.cell_key end
local function cell_cls(K) return K.builder_cell_cls or K.cell_cls end
local ST = defines.entity_status
local SILO = defines.rocket_silo_status

local DEFAULT_CFG = {
  period = 30, -- ticks between two runs of the logistics daemon
  probe_cells = false, -- diagnostic: a list of kind names whose machines the daemon samples each run (macro_logistics.lua logistics.probe), read-only
  oil_radius_chunks = { 12, 20, 32 }, -- generate the map in rings until oil is found
  min_wells = 8, -- widen the oil search until this many wells are known (3 until the PPO oil survey, docs/PPO.md section 13)
  max_wells = 24,
  ore_radius = 384, -- tiles around the spawn in which solid ore is surveyed (the first generated ring) ...
  ore_radius_more = { 640, 1024 }, -- ... widened step by step (generating more of the map) while a solid
  min_ore_tiles = { ["iron-ore"] = 1800, ["copper-ore"] = 1200, coal = 900, stone = 400 }, -- resource has fewer ore tiles than this
  hand_tiles = 400, -- ore tiles kept per resource for manual mining
  min_ore_electric = 1500, -- ore under a drill's mining area that makes a slot worth using
  min_ore_burner = 300,
  tree_radii = { 128, 256, 512, 0 }, -- 0 = the whole generated map
  min_trees = 600,
  max_trees = 4000,
  water_radii = { 128, 256, 512, 1024 },
  offshore_sites = 6,
  max_shore_tests = 3000,
  engine_lookahead = 4, -- free engine slots that consumer builds keep pre-wired
  inventory_bonus = 20000, -- stacks of the stockpile
  chest_bar = 2, -- a drill's chest holds one stack
  disable_pollution = true, -- false when the map has enemies (RealConfig(enemies=True))
  threat_log = false, -- record attack groups, damage and losses in detail (op "macro_threat")
  nest_radius = 700, -- enemy nests within this distance of the spawn decide where turrets go
  turret_magazines = 10, -- magazines the daemon keeps in a gun turret (what an inserter would)
  repair_hp_per_s = 120, -- health one repair restores per second and damaged building
  blocked_hold = 7200, -- ticks a site is left alone after enemies stood on it at a BUILD (two game minutes)
  blocked_radius = 12, -- ... and the free drill slots within this many tiles of it
  blocked_tries = 4, -- sites one BUILD tries before it gives up (nothing happens then)
  place_ticks = 30, -- game time one placement of a job takes (a guess of docs/LEARNED_LOGISTICS.md section 3.3: 0.5 s)
  measure_ticks = 1200, -- the last window of a job: the cell's flow is measured while the factory runs
  job_task = false, -- the arena level's task (factorio_rl/skills/task.py) the job skill works on; false: no kind has a job skill
  job_timeout = 14400, -- ticks after which a job that is still running ends with status timeout
  builder = false, -- the real builder (macro_builder.lua, docs/EXECUTOR.md section 15): a table arms it; false: the R1 job of macro_skill.lua
}

local function state()
  local S = storage.macro
  if not S then error("macro: no episode - call the 'macro_reset' op first") end
  return S
end

-- ------------------------------------------------------------------ daemon scheduling
local hook_up_pending, heal_poles, find_site -- defined below (they need the planner helpers)
local function on_period()
  local S = storage.macro
  if S and S.active then
    if not builder.walking(S) then -- both place poles, and placing teleports the character off the site (move_character_away): not while a builder job walks it
      if #S.P.broken > 0 then heal_poles(S) end
      if #S.P.pending > 0 then hook_up_pending(S) end
    end
    if S.job or (S.measuring and #S.measuring > 0) then skill.advance(S) end -- (released jobs: their windows end here too)
    logistics.run(S)
  end
end

local registered_period
local function schedule(period)
  if registered_period == period then return end
  if registered_period then script.on_nth_tick(registered_period, nil) end
  script.on_nth_tick(period, on_period)
  registered_period = period
end

function macro.on_load()
  if storage.macro and storage.macro.active then schedule(storage.macro.period) end
  builder.on_load()
end

-- ------------------------------------------------------------------ reset
local function entity_tiles(name)
  local p = prototypes.entity[name]
  return p.tile_width, p.tile_height, p.type
end

local function destroy_previous(S)
  for _, m in ipairs(S.all_entities or {}) do
    if m.valid then m.destroy() end
  end
  if S.char and S.char.valid then S.char.destroy() end
end

--- What a game declares virtual (docs/LOGI_EVAL.md section 5.3, item 3), read from the game's state.  It is recomputed at EVERY
--- counters report (op macro_counters) and the Python side raises when it differs from the first report: the declaration is constant
--- through a game or the game is in error.  Two kinds of entry (docs/EXECUTOR.md section 14.2 says which is which):
---   DERIVED  from state that can differ between games or change during one (the roles of the spec's kinds, the character's
---            destructible flag, the force's inventory bonus, the caps, the mine targets, the job kinds, the depot service);
---   DECLARED because the code path always runs (a constant of the executor: the entry is true of every game of this mod).
--- The order is FLOW_SCOPES then ABSTRACTIONS of factorio_rl/trace.py.
local function derive_virtual(S)
  local role = {}
  for _, K in ipairs(S.kinds) do role[K.role] = true end
  local flow = {
    ingredients = role.crafter, products = role.crafter, drill_output = role.miner or role.pumpjack,
    fuel = #S.fuel_priority > 0, boiler_water = role.boiler or role.offshore, steam = role.generator and role.boiler,
    lab_packs = role.lab, silo_parts = role.silo,
    ammunition = role.turret and (#S.ammo_priority > 0 or #S.turret_fluids > 0),
    repairs = role.turret and S.repair_item and true,
    depot_hauling = next(S.job_kinds) ~= nil or S.depot_service, -- DERIVED: the daemon serves the depot chest of a cell (a job kind) or the variant's depot service (port_selection reads the same flag)
  }
  local flat = false -- is there a kind whose BUILD takes the flat time and places the machine at once?
  for _, K in ipairs(S.kinds) do flat = flat or not S.job_kinds[K.name] end
  local abst = {
    flat_build_time = flat,
    free_clearing = not S.P.clear_cost,
    free_drill_moves = logistics.relocate ~= nil, -- DECLARED: the daemon's relocate hook always runs when a drill has no ore
    character_indestructible = S.char ~= nil and S.char.valid and S.char.destructible == false, -- DERIVED, read from the character now
    inventory_bonus = S.force.character_inventory_slots_bonus > 0, -- DERIVED, read from the force now
    hand_mining_bookkeeping = #S.mine_targets > 0,
    hand_craft_from_stockpile = S.stock_is_character,
    stock_caps = next(S.cap_base) ~= nil,
    battery_planner = role.turret and true,
    pole_healing = heal_poles ~= nil, -- DECLARED: on_period always heals broken poles
    pole_lattice_wiring = S.P.lattice,
    planner_site_choice = find_site ~= nil, -- DECLARED: every BUILD takes the planner's site
    port_selection = S.depot_service,
    oracle_skill_stub = next(S.job_kinds) ~= nil,
    stockpile_hub = S.stock_is_character and not S.depot_hub,
    character_only_courier = S.couriers == 1,
  }
  -- DECLARED (code paths that always run, noted in docs/EXECUTOR.md 14.2): the character is teleported off a site before a build
  -- (macro_plan.move_character_away) and a walking job is a straight line that ignores obstacles; both are covered by
  -- character_only_courier (no new class: see the report)
  local out = {}
  for _, name in ipairs(logistics.SCOPES) do
    if flow[name] then out[#out + 1] = name end
  end
  for _, name in ipairs(macro.ABSTRACTIONS) do
    if abst[name] then out[#out + 1] = name end
  end
  return out
end

local function reset(req)
  local spec = req.spec
  if type(spec) ~= "table" or not spec.kinds then error("macro_reset: 'spec' (MacroSpec.to_json()) is required") end
  if storage.macro then destroy_previous(storage.macro) end
  local cfg = {}
  for k, v in pairs(DEFAULT_CFG) do cfg[k] = v end
  for k, v in pairs(req.cfg or {}) do
    if DEFAULT_CFG[k] == nil then error("macro_reset: unknown cfg key '" .. tostring(k) .. "'") end
    cfg[k] = v
  end
  local surface = game.surfaces.nauvis or game.surfaces[1]
  local force = game.forces.player
  local spawn = force.get_spawn_position(surface)
  local S = {
    active = false, cfg = cfg, period = cfg.period, surface = surface, force = force, tick0 = game.tick,
    origin = { x = floor(spawn.x), y = floor(spawn.y) },
    items = {}, is_fluid = {}, cap_base = {}, cap = {}, cons = {}, fluid = {},
    kinds = {}, kind_index = {}, techs = {}, tech_index = {}, tech_obj = {},
    hand = {}, mine_targets = spec.mine_targets, mine_yield = spec.mine_yield, resources = spec.resources,
    fuel_priority = spec.fuel_priority, pole_priority = spec.pole_priority, chest_priority = spec.chest_priority,
    science_packs = spec.science_packs,
    cap_seconds = spec.cap_seconds, craft_queue_max = spec.craft_queue_max,
    rocket_parts_required = spec.rocket_parts_required,
    research_switch = spec.research_switch and true or false, -- MacroSpec(research_switch=True): RESEARCH may replace a running research
    -- defence (MacroSpec(defence=True)): what turrets are loaded with, what repairs cost
    ammo_priority = spec.ammo_priority or {}, turret_fluids = spec.turret_fluid_priority or {},
    repair_item = spec.repair_item or false, repair_hp = 0, repair_credit = 0, repairs_used = 0,
    damaged = {}, turrets = {}, nests = {}, ammo_rank = {}, turret_site = {},
    mach = {}, engines = {}, boilers = {}, all_entities = {}, n_offshore = 0, rot = 0, runs = 0,
    lab_tech = false, lab_ing = {}, rocket_done = false, launched = false, launching = false,
    rejects = 0, last_reject = "", site_ok = {}, pole_need = {}, cell_ok = {}, cell_need = {}, plan_version = -1,
    recipe_time = {}, relocated = 0, gathered = 0, picked_up = 0, compact = false,
    units = {}, -- [unit number of a machine or of a drill's chest] = machine record
    losses = 0, lost = {}, poles_lost = 0, poles_healed = 0, -- what enemies (or anything else) destroyed
    blocked = 0, last_blocked = "", -- builds that enemy units standing on the site prevented
    held = 0, -- sites put on hold because enemies stood on them
    threat = { groups = {}, lost = {}, hits = {}, hit_count = {}, killers = {} }, -- details for "macro_threat"
    -- counters (docs/LOGI_EVAL.md section 5): what the daemon moved per flow scope, entities lost and rebuilt by class, and the
    -- script moves that belong to no flow scope
    mv = logistics.new_counters(), ent = { lost = {}, rebuilt = {} }, lost_pending = {},
    other = { pickup = {}, mine = {}, cheat = {}, ore_moved = {}, drill_moved = {} }, placed = 0,
    -- what is armed (read by derive_virtual): kinds built through the job protocol, the depot rule, who carries and stores
    job_kinds = {}, depot_service = spec.logistics ~= nil and spec.logistics ~= false, depot_hub = false, couriers = 1,
    stock_is_character = true,
  }
  S.mlog = req.record and mlog.start(S) or nil -- the mod's own chained log of the game (play.py asks for it when it records a trace)
  S.test_ops = req.test_ops and true or false -- tests that destroy cells ask for it; play.py never does (macro_test_kill_cell refuses without it)
  for i, it in ipairs(spec.items) do
    S.items[i] = it.name
    S.is_fluid[it.name] = it.fluid
    S.cap_base[it.name] = it.cap_base
    S.cap[it.name] = it.cap_base
    S.cons[it.name] = 0
    if it.fluid then S.fluid[it.name] = 0 end
  end
  for i, t in ipairs(spec.techs) do
    S.techs[i] = t
    S.tech_index[t] = i
    S.tech_obj[i] = force.technologies[t]
    if not S.tech_obj[i] then error("macro_reset: unknown technology " .. t) end
  end
  for i, r in ipairs(spec.hand) do
    S.hand[i] = r
    S.recipe_time[r] = prototypes.recipe[r].energy
  end
  -- trigger technologies (see logistics.check_triggers)
  S.hq, S.triggers, S.triggers_open = {}, {}, true
  for i in ipairs(spec.techs) do
    local tech = S.tech_obj[i]
    local trig = tech.prototype.research_trigger
    if trig then
      local item, fluid, count
      if trig.type == "craft-item" then
        item = type(trig.item) == "table" and trig.item.name or trig.item
        fluid, count = false, trig.count or 1
      elseif trig.type == "mine-entity" then
        local ent = trig.entity or (trig.entities and trig.entities[1])
        if type(ent) == "table" then ent = ent.name end
        local proto = ent and prototypes.entity[ent]
        if not proto then error("macro_reset: cannot read the mine-entity trigger of " .. tech.name .. ": " .. serpent.line(trig)) end
        local p = proto.mineable_properties.products[1]
        item, fluid, count = p.name, p.type == "fluid", 1
      else
        error("macro_reset: unsupported research trigger '" .. tostring(trig.type) .. "' of " .. tech.name)
      end
      local prereqs = {}
      for _, p in pairs(tech.prerequisites) do prereqs[#prereqs + 1] = p end
      S.triggers[#S.triggers + 1] = { tech = tech, item = item, fluid = fluid, count = count, prereqs = prereqs }
    end
  end

  -- the agent's body: owns the stockpile and the hand-crafting queue
  force.character_inventory_slots_bonus = cfg.inventory_bonus
  if cfg.disable_pollution then game.map_settings.pollution.enabled = false end
  local pos = surface.find_non_colliding_position("character", { S.origin.x + 0.5, S.origin.y + 0.5 }, 30, 0.5)
  S.char = surface.create_entity{ name = "character", position = pos or { S.origin.x + 0.5, S.origin.y + 0.5 }, force = force }
  -- The character is the stockpile and the hands of the agent, i.e. part of the logistics
  -- abstraction: it cannot be damaged and enemies do not attack it.
  S.char.destructible = false
  S.inv = S.char.get_main_inventory()
  S.stock_is_character = S.inv ~= nil
  for name, count in pairs(spec.start_items) do
    if S.inv.insert{ name = name, count = count } ~= count then error("macro_reset: could not insert start item " .. name) end
  end
  S.istats = force.get_item_production_statistics(surface)
  S.fstats = force.get_fluid_production_statistics(surface)
  S.kstats = force.get_kill_count_statistics(surface)

  -- prototype facts the executor needs
  S.pump_per_s = 0
  S.engine_w, S.boiler_w = 0, 0
  local P = plan.new(surface, force, S.origin)
  S.P = P
  for k, kd in ipairs(spec.kinds) do
    local w, h, ptype = entity_tiles(kd.machine)
    local K = {
      name = kd.name, machine = kd.machine, role = kd.role, recipe = kd.recipe, resource = kd.resource,
      rate = kd.rate, ing = kd["in"], electric = kd.electric, needs_chest = kd.needs_chest,
      w = w, h = h, ptype = ptype, n = 0, recs = {},
    }
    K.needs_supply = kd.electric or kd.role == "generator"
    -- how much the machine attracts attacks: they go for polluted places (scripts/macro_defence.lua)
    local proto = prototypes.entity[kd.machine]
    local source = proto.burner_prototype or proto.electric_energy_source_prototype
    local per_joule = source and source.emissions_per_joule and source.emissions_per_joule.pollution or 0
    K.pollution_per_min = per_joule * proto.get_max_energy_usage() * 3600
    K.asset = 1 + K.pollution_per_min / 6
    if kd.role == "miner" then
      if w == h and (w == 2 or w == 3) then
        K.site_key = "ore:" .. kd.resource .. ":" .. w .. (kd.electric and "e" or "b")
      else
        K.site_key = "unsupported"
      end
    elseif kd.role == "pumpjack" then
      K.site_key = "well"
    elseif kd.role == "offshore" then
      K.site_key = "offshore"
      S.pump_per_s = prototypes.entity[kd.machine].get_pumping_speed() * 60
    elseif kd.role == "turret" then
      K.site_key = "turret:" .. kd.machine
    else
      K.cls = plan.class(P, w, h)
      K.site_key = K.cls.key .. (kd.electric and ":e" or kd.role == "generator" and ":g" or "")
      if kd.role == "generator" then
        S.engine_cls, S.engine_name = K.cls, kd.machine
        S.engine_w = prototypes.entity[kd.machine].get_max_power_output() * 60
      elseif kd.role == "boiler" then
        S.boiler_w = prototypes.entity[kd.machine].get_max_energy_usage() * 60
      end
    end
    S.kinds[k] = K
    S.kind_index[kd.name] = k
    S.site_ok[k], S.pole_need[k] = 0, 0
  end
  skill.setup(S, spec) -- which kinds have a job skill (the logistics variant only)
  builder.setup(S) -- the real builder (opt-in: cfg.builder)

  for rank, a in ipairs(S.ammo_priority) do S.ammo_rank[a] = rank end
  if S.repair_item then
    local rp = prototypes.item[S.repair_item]
    S.repair_hp = rp.get_durability() * rp.speed -- health one pack restores (the game's own value)
  end
  local info = survey.run(S, P, cfg)
  defence.refresh_nests(S, true)
  info.nests = #S.nests
  S.survey = info
  S.virtual = derive_virtual(S) -- the first declaration; every counters report recomputes it
  storage.macro = S
  S.active = true
  schedule(S.period)
  info.tick = game.tick
  info.origin = S.origin
  return info
end

-- ------------------------------------------------------------------ sites and pole plans
find_site = function(S, K, cell)
  local P = S.P
  if cell then return plan.district_site(P, cell_cls(K), K.machine, false) end
  if K.role == "miner" then
    if K.site_key == "unsupported" then return nil end
    return plan.ore_site(P, K.resource, K.machine, K.w, K.w == 3 and S.cfg.min_ore_electric or S.cfg.min_ore_burner)
  elseif K.role == "pumpjack" then
    return plan.well_site(P, K.machine)
  elseif K.role == "offshore" then
    return plan.offshore_site(P, K.machine)
  elseif K.role == "turret" then
    -- the choice is kept while nothing relevant has changed (it costs about a millisecond)
    local machines = 0
    for _, K2 in ipairs(S.kinds) do machines = machines + K2.n end
    local c = S.turret_site[K.site_key]
    if c and c.site and c.turrets == #S.turrets and c.losses == S.losses and math.abs(machines - c.machines) <= 4
      and game.tick - c.tick < 1800 and plan.spot_ok(P, K.machine, c.site.fp, c.site.pos, c.site.dir) then
      return c.site
    end
    local site = defence.site(S, K)
    S.turret_site[K.site_key] = { site = site, turrets = #S.turrets, losses = S.losses, machines = machines, tick = game.tick }
    return site
  end
  return plan.district_site(P, K.cls, K.machine, K.role == "generator")
end

--- Recompute, for every kind, where its next machine would go and which poles that needs.
local function refresh_plans(S)
  local P = S.P
  plan.release_holds(P)
  if S.plan_version == P.version then return end
  plan.settle_pending(P)
  local overlay, base = plan.base_plan(P, S.engine_cls, S.engine_name, S.cfg.engine_lookahead)
  local cache = {}
  for k, K in ipairs(S.kinds) do
    local c = cache[K.site_key]
    if c == nil then
      c = { site = false, poles = {} }
      for _ = 1, 50 do
        local site = find_site(S, K)
        if not site then break end
        if not K.electric then
          c.site = site
          break
        end
        local extra = plan.site_plan(P, site.fp, overlay)
        if extra then
          c.site = site
          for _, p in ipairs(base) do c.poles[#c.poles + 1] = p end
          for _, p in ipairs(extra) do c.poles[#c.poles + 1] = p end
          break
        end
        plan.reject_site(P, site) -- cannot be electrified: try the next one
      end
      cache[K.site_key] = c
    end
    S.site_ok[k] = c.site and 1 or 0
    S.pole_need[k] = c.site and #c.poles or 0
    if is_job(S, K) then -- the cell of a job kind (its inserters are electric whatever its machine is)
      local cc = cache[cell_key(K)]
      if cc == nil then
        cc = { site = false, poles = {} }
        for _ = 1, 50 do
          local site = find_site(S, K, true)
          if not site then break end
          local extra = plan.node_plan(P, site.i, site.j, overlay) -- the cell's own node: its inserters must be supplied
          if extra then
            cc.site = site
            for _, p in ipairs(base) do cc.poles[#cc.poles + 1] = p end
            for _, p in ipairs(extra) do cc.poles[#cc.poles + 1] = p end
            break
          end
          plan.reject_site(P, site)
        end
        cache[cell_key(K)] = cc
      end
      S.cell_ok[k] = cc.site and 1 or 0
      S.cell_need[k] = cc.site and #cc.poles or 0
    end
  end
  S.site_cache = cache
  S.plan_version = P.version
end

-- ------------------------------------------------------------------ building
local function fluid_boxes(e)
  local map = {}
  for i = 1, e.fluids_count do
    local f = e.get_fluid_filter(i)
    if f then map[f.name] = i end
  end
  return map
end

--- Fuel items that keep a burner going for two service intervals of `span` seconds.
local function fuel_counts(S, machine, span)
  local w = prototypes.entity[machine].get_max_energy_usage() * 60
  local out = {}
  for _, f in ipairs(S.fuel_priority) do
    local v = prototypes.item[f].fuel_value
    out[f] = max(1, ceil(w * span * 2 / max(v, 1)))
  end
  return out
end

local function register_machine(S, K, k, e, chest)
  local role = K.role
  -- A machine whose cycle is long does not need the daemon on every run: it is served every
  -- `every` runs (1, 2 or 4) and buffers what it can use until the run after the next.
  local cycle = K.rate > 0 and 60 / K.rate or 1e9 -- ticks per craft / per mined unit
  if role == "lab" or role == "silo" or role == "boiler" then cycle = 4 * S.period end
  local every = 1
  if cycle >= 4 * S.period then every = 4 elseif cycle >= 2 * S.period then every = 2 end
  local span = S.period * every / 60 -- seconds between two services
  local m = { e = e, k = k, role = role, have = {}, moved = 0, every = every, phase = #S.mach % every }
  K.recs[#K.recs + 1] = m
  S.units[e.unit_number] = m
  S.all_entities[#S.all_entities + 1] = e
  if chest then
    S.units[chest.unit_number] = m
    S.all_entities[#S.all_entities + 1] = chest
  end
  K.n = K.n + 1
  -- stock caps follow the consumption of what has been built (MacroCodec.caps)
  for name, a in pairs(K.ing) do
    S.cons[name] = S.cons[name] + K.rate * a
    S.cap[name] = max(S.cap_base[name], S.cap_seconds * S.cons[name])
  end
  if role == "crafter" or role == "silo" then
    m.inp = e.get_inventory(defines.inventory.crafter_input)
    m.cyc = max(1, ceil(K.rate * span * 2))
    m.ing = {}
    for _, name in ipairs(S.items) do -- deterministic order
      local a = K.ing[name]
      if a then m.ing[#m.ing + 1] = { name, a, S.is_fluid[name] } end
    end
    if role == "crafter" then
      m.out = e.get_output_inventory()
      local boxes = fluid_boxes(e)
      for _, p in ipairs(prototypes.recipe[K.recipe].products) do
        if S.cap[p.name] then
          if p.type == "fluid" then
            m.prod_fluids = m.prod_fluids or {}
            m.prod_fluids[#m.prod_fluids + 1] = { p.name, boxes[p.name] }
            if not boxes[p.name] then error("no output fluid box for " .. p.name .. " in " .. K.name) end
          else
            m.prod_items = m.prod_items or {}
            m.prod_items[#m.prod_items + 1] = p.name
          end
        end
      end
      m.fuel = e.get_fuel_inventory()
      if m.fuel then m.fuel_n = fuel_counts(S, K.machine, span) end
    else
      S.silo = e
    end
    S.mach[#S.mach + 1] = m
  elseif role == "miner" then
    m.chest_entity = chest
    m.chest = chest.get_inventory(defines.inventory.chest)
    m.fuel = e.get_fuel_inventory()
    if m.fuel then m.fuel_n = fuel_counts(S, K.machine, span) end
    S.mach[#S.mach + 1] = m
  elseif role == "pumpjack" then
    m.prod_fluids = {}
    for _, p in ipairs(prototypes.entity[K.resource].mineable_properties.products or {}) do
      if p.type == "fluid" and S.cap[p.name] then m.prod_fluids[#m.prod_fluids + 1] = { p.name, 1 } end
    end
    S.mach[#S.mach + 1] = m
  elseif role == "lab" then
    m.inp = e.get_inventory(defines.inventory.lab_input)
    m.ing = S.lab_ing
    S.mach[#S.mach + 1] = m
  elseif role == "boiler" then
    m.fuel = e.get_fuel_inventory()
    m.fuel_n = fuel_counts(S, K.machine, span)
    m.steam_box = 2
    for i = 1, e.fluids_count do
      local f = e.get_fluid_filter(i)
      if f and f.name ~= "water" then m.steam_box = i end
    end
    S.mach[#S.mach + 1] = m
    S.boilers[#S.boilers + 1] = m
  elseif role == "generator" then
    m.vol = 200
    local ok, vol = pcall(function() return e.get_fluid_box_prototype(1).get_volume() end)
    if ok and type(vol) == "number" and vol > 0 then m.vol = vol end
    S.engines[#S.engines + 1] = m
  elseif role == "offshore" then
    S.n_offshore = S.n_offshore + 1
  elseif role == "turret" then
    m.every = 1
    if K.ptype == "ammo-turret" then m.ammo = e.get_inventory(defines.inventory.turret_ammo) end
    S.mach[#S.mach + 1] = m
    S.turrets[#S.turrets + 1] = m
  end
  return m
end

--- An action could not be carried out.  With a correct mask this never happens; it is counted,
--- reported to Python and written to the game's log.
local function fail(S, why)
  S.rejects = S.rejects + 1
  S.last_reject = why
  log("[macro] refused at tick " .. game.tick .. ": " .. why)
  return false, why
end

--- An action that the mask allowed cannot be carried out *right now* because enemies are in
--- the way.  Nothing is consumed and nothing is marked as unusable; the agent can try again.
local function blocked(S, why)
  S.blocked = S.blocked + 1
  S.last_blocked = why
  return false, "blocked: " .. why
end

--- Enemy units - or a nest that an expansion party has founded - on the site or next to it?
local function enemy_units_on(S, fp)
  return S.surface.count_entities_filtered{
    area = { { fp[1] - 1, fp[2] - 1 }, { fp[3] + 2, fp[4] + 2 } }, force = "enemy", limit = 1 } > 0
end

local function first_in_stock(inv, names, count)
  for _, n in ipairs(names) do
    if inv.get_item_count(n) >= count then return n end
  end
  return nil
end

--- Machines that need a supplied tile but have none yet (typically a steam engine built when
--- the only pole stands at the first lab) are wired up as soon as the stockpile holds the poles
--- for it - paid for like every other pole.  Without this an engine stays unconnected until
--- another electric consumer happens to be built, and a strategist that built its lab first
--- waits for power forever.  Called after every build and from the daemon.
hook_up_pending = function(S)
  local P = S.P
  if #P.pending == 0 then return 0 end
  plan.settle_pending(P)
  if #P.pending == 0 then return 0 end
  local _, poles = plan.base_plan(P, nil, nil, 0)
  if #poles == 0 then return 0 end
  local pole_item = first_in_stock(S.inv, S.pole_priority, #poles)
  if not pole_item then return 0 end
  local placed = plan.place_poles(P, poles, pole_item, S.char)
  if placed > 0 then S.inv.remove{ name = pole_item, count = placed }; S.placed = S.placed + placed end
  for _, ex in ipairs(P.extra) do
    if ex.e and not ex.listed then
      ex.listed = true
      S.all_entities[#S.all_entities + 1] = ex.e
    end
  end
  plan.settle_pending(P)
  return placed
end

--- Does a BUILD of kind `K` run as a job right now?  Only when the cell can be built: a cell site exists, the bill of materials is in
--- stock and the factory has power (a steam engine stands).  Otherwise it is the flat build (flat_build_time).
local function use_cell(S, K, k)
  if S.builder and is_job(S, K) then -- the real builder reads its bill (the spec's, or the cell's for a builder kind: machine, inserters, chests, all from stock)
    return S.cell_ok[k] == 1 and #S.engines > 0 and builder.bill_in_stock(S, K)
  end
  return S.job_kinds[K.name] and S.cell_ok[k] == 1 and #S.engines > 0 and skill.bill_in_stock(S)
end

local function do_build(S, name)
  local k = S.kind_index[name]
  if not k then return fail(S, "unknown kind " .. tostring(name)) end
  local K = S.kinds[k]
  local P, inv = S.P, S.inv
  if inv.get_item_count(K.machine) < 1 then return fail(S, "build " .. name .. ": no " .. K.machine .. " in stock") end
  if is_job(S, K) then refresh_plans(S) end -- S.cell_ok is as old as the last refresh: a stale 1 refused the BUILD with "no site"
  local job = use_cell(S, K, k)
  if job and S.job then
    S.job_stats.blocked = S.job_stats.blocked + 1
    return blocked(S, "builder_busy: the builder is busy with job " .. S.job.id)
  end
  if builder.walking(S) then -- every flat build prepares a site and teleports the character off it (move_character_away): not while a builder job walks it
    S.job_stats.blocked = S.job_stats.blocked + 1
    return blocked(S, "builder_busy: the builder is walking job " .. S.job.id .. " (a flat BUILD of " .. name .. " would move the character)")
  end
  local counted = false -- the real builder counts the reason of every flat build of a job kind (job_stats.flat_why sums to job_stats.flat)
  if job and S.builder then -- the real builder: the plan Python made for this BUILD, or the flat build with the reason counted
    if builder.begin(S, K, k) then return true end
    job, counted = false, true
  end
  if is_job(S, K) and not job then S.job_stats.flat = S.job_stats.flat + 1 end -- the cell cannot be built yet: the flat build
  if S.builder and is_job(S, K) and not job and not counted then
    builder.count_flat(S, S.cell_ok[k] ~= 1 and "no cell site" or (#S.engines == 0 and "no power: no steam engine" or "the bill is not in stock"))
  end
  local cleared0 = { trees = P.cleared.trees, rocks = P.cleared.rocks } -- before the site is prepared (the job's clearing)
  if K.role == "silo" and S.silo then return fail(S, "build " .. name .. ": only one silo") end
  local site, poles, pole_item, chest_item
  local tries = 0 -- sites of this BUILD that enemies stood on
  while true do
    refresh_plans(S)
    local c = S.site_cache[job and cell_key(K) or K.site_key]
    if not c.site then
      if tries > 0 then return blocked(S, "build " .. name .. ": enemy units on the site, no other site") end
      return fail(S, "build " .. name .. ": no site")
    end
    poles, pole_item, chest_item = c.poles, nil, nil
    if #poles > 0 then
      pole_item = first_in_stock(inv, S.pole_priority, #poles)
      if not pole_item then
        if tries > 0 then return blocked(S, "build " .. name .. ": enemy units on the site, the next one needs more poles") end
        return fail(S, "build " .. name .. ": needs " .. #poles .. " electric poles")
      end
    end
    if K.needs_chest then
      chest_item = first_in_stock(inv, S.chest_priority, 1)
      if not chest_item then return fail(S, "build " .. name .. ": needs a chest") end
    end
    site = c.site
    if plan.prepare_site(P, site, S.char) then break end
    if not enemy_units_on(S, site.fp) then
      plan.reject_site(P, site)
      return fail(S, "build " .. name .. ": the game refuses the planned site")
    end
    -- Enemies stand there.  The site is not lost, but nothing can be built on it now and whatever
    -- is built next to them is eaten: leave it alone for a while and take the next site.
    plan.hold_site(P, site, game.tick + S.cfg.blocked_hold, S.cfg.blocked_radius)
    S.held = S.held + 1
    tries = tries + 1
    if tries >= S.cfg.blocked_tries then return blocked(S, "build " .. name .. ": enemy units on the site") end
  end
  if job then -- a job: the builder does the rest, beside the factory
    local ok, why = skill.begin(S, K, k, site, poles, pole_item, cleared0)
    if not ok then return fail(S, why) end
    return true
  end
  local e = S.surface.create_entity{
    name = K.machine, position = site.pos, direction = site.dir, force = S.force,
    recipe = (K.ptype == "assembling-machine") and K.recipe or nil,
  }
  if not e then
    plan.reject_site(P, site)
    return fail(S, "build " .. name .. ": create_entity failed")
  end
  if K.ptype == "assembling-machine" then
    local r = e.get_recipe()
    if not r or r.name ~= K.recipe then
      e.set_recipe(K.recipe)
      r = e.get_recipe()
    end
    if not r or r.name ~= K.recipe then
      e.destroy()
      return fail(S, "build " .. name .. ": recipe " .. K.recipe .. " is not available")
    end
  end
  local chest
  if chest_item then
    local dp = e.drop_position
    local cx, cy = floor(dp.x), floor(dp.y)
    if cx ~= site.chest.x or cy ~= site.chest.y then
      -- the drill drops somewhere else than planned: follow the game
      for _, t in ipairs(S.surface.find_entities_filtered{ area = { { cx + 0.05, cy + 0.05 }, { cx + 0.95, cy + 0.95 } }, type = { "tree", "simple-entity" } }) do
        plan.count_cleared(P, t)
        t.destroy()
      end
    end
    chest = S.surface.create_entity{ name = chest_item, position = { cx + 0.5, cy + 0.5 }, force = S.force }
    if not chest then
      e.destroy()
      plan.reject_site(P, site)
      return fail(S, "build " .. name .. ": no room for the chest")
    end
    chest.get_inventory(defines.inventory.chest).set_bar(S.cfg.chest_bar)
    inv.remove{ name = chest_item, count = 1 }
  end
  inv.remove{ name = K.machine, count = 1 }
  plan.commit_site(P, site)
  if #poles > 0 then
    local placed = plan.place_poles(P, poles, pole_item, S.char)
    if placed > 0 then inv.remove{ name = pole_item, count = placed }; S.placed = S.placed + placed end
    for _, ex in ipairs(P.extra) do
      if ex.e and not ex.listed then
        ex.listed = true
        S.all_entities[#S.all_entities + 1] = ex.e
      end
    end
  end
  local m = register_machine(S, K, k, e, chest)
  S.placed = S.placed + 1 + (chest and 1 or 0)
  if (S.lost_pending[K.name] or 0) > 0 then
    S.lost_pending[K.name] = S.lost_pending[K.name] - 1
    local cls = K.role == "turret" and "turrets" or "machines"
    S.ent.rebuilt[cls] = (S.ent.rebuilt[cls] or 0) + 1
  end
  m.site = site
  if site.kind == "ore" then m.slot = site.rec end
  if K.needs_supply and not plan.is_covered(P, site.fp, nil) then
    -- no supplied tile yet: the pole plan of the next electric consumer hooks it up
    P.pending[#P.pending + 1] = { fp = site.fp, gen = K.role == "generator" }
  end
  plan.settle_pending(P)
  hook_up_pending(S)
  return true
end

--- Take machine record `m` out of every list (the entities themselves are the caller's
--- business).  With `free`, its site can be built on again.
local function unregister(S, m, free)
  local K = S.kinds[m.k]
  skill.note_fluid_loss(S, m, K) -- the fluid in the machine goes with it (every way out of the registry: lost, removed, undone, picked up): the evidence's `lost_fluid` (review 8, A1)
  if m.cell then skill.bank_real(S, m) end
  m.dead = true -- the daemon drops the record after its current run
  S.compact = true
  for i, r in ipairs(K.recs) do
    if r == m then
      table.remove(K.recs, i)
      K.n = K.n - 1
      break
    end
  end
  for name, a in pairs(K.ing) do
    S.cons[name] = max(0, S.cons[name] - K.rate * a)
    S.cap[name] = max(S.cap_base[name], S.cap_seconds * S.cons[name])
  end
  for _, list in ipairs({ S.engines, S.boilers, S.turrets }) do
    for i = #list, 1, -1 do
      if list[i] == m then table.remove(list, i) end
    end
  end
  if m.role == "offshore" then S.n_offshore = max(0, S.n_offshore - 1) end
  if m.role == "silo" then
    S.silo = nil
    if not S.launched then S.rocket_done = false end
  end
  for unit, r in pairs(S.units) do
    if r == m then S.units[unit] = nil end
  end
  if free and m.site then plan.free_site(S.P, m.site) end
  S.P.version = S.P.version + 1
end

--- A burner drill mines only the 2x2 tiles under it, a fraction of its slot.  When those are
--- empty the rest of the slot's ore (the 5x5 tiles an electric drill on the slot would reach)
--- is gathered under the drill - the book-keeping equivalent of shifting the drill around
--- inside its slot.  The ore is conserved.  -> true when there was ore to gather.
local function gather_slot_ore(S, m, K)
  local rec, P = m.slot, S.P
  if not rec then return false end
  local bx, by = plan.block_origin(P, rec.i, rec.j)
  local sl = plan.DRILL_SLOTS[rec.s]
  local x0, y0 = bx + sl.ex - 1, by + sl.ey - 1
  local tiles = S.surface.find_entities_filtered{ area = { { x0 + 0.1, y0 + 0.1 }, { x0 + 4.9, y0 + 4.9 } }, name = K.resource }
  local p = m.e.position
  local tx, ty = floor(p.x - 1), floor(p.y - 1)
  local total, outside = 0, 0
  for _, r in ipairs(tiles) do
    total = total + r.amount
    local rx, ry = floor(r.position.x), floor(r.position.y)
    if rx < tx or rx > tx + 1 or ry < ty or ry > ty + 1 then outside = outside + r.amount end
  end
  if total <= 0 then return false end
  if outside <= 0 then
    m.e.update_connections() -- there is ore under the drill after all: make it look again
    return true
  end
  for _, r in ipairs(tiles) do r.destroy() end
  local per, rest = floor(total / 4), total % 4
  for dx = 0, 1 do
    for dy = 0, 1 do
      local a = per + (rest > 0 and 1 or 0)
      rest = rest - 1
      if a > 0 then
        S.surface.create_entity{ name = K.resource, position = { tx + dx + 0.5, ty + dy + 0.5 }, amount = a,
                                 enable_tree_removal = false, enable_cliff_removal = false }
      end
    end
  end
  m.e.update_connections() -- an idle drill does not notice new ore by itself
  P.version = P.version + 1 -- neighbouring slots have lost ore
  S.gathered = S.gathered + 1
  -- the ore moved (destroyed and created again under the drill, amounts conserved): counted, abstraction free_drill_moves
  S.other.ore_moved[K.resource] = (S.other.ore_moved[K.resource] or 0) + total
  return true
end

--- Put all items of an inventory into the stockpile.
local function empty_into_stockpile(S, source, scope)
  if source and source.valid then
    for _, st in ipairs(source.get_contents()) do
      local n = S.inv.insert{ name = st.name, count = st.count }
      logistics.count(S, scope, "removed", st.name, n)
    end
  end
end

--- Try to set the drill of machine record `m` up on a fresh slot.  -> success
local function move_drill(S, m, K)
  local P = S.P
  -- an electric drill only moves to a slot that existing poles already supply (a move costs nothing)
  local accept = K.electric and function(site) return plan.is_covered(P, site.fp, nil) end or nil
  local site = plan.ore_site(P, K.resource, K.machine, K.w, K.w == 3 and S.cfg.min_ore_electric or S.cfg.min_ore_burner, accept)
  if not site then return false end
  if not plan.prepare_site(P, site, S.char) then
    plan.reject_site(P, site)
    return false
  end
  local e = S.surface.create_entity{ name = K.machine, position = site.pos, direction = site.dir, force = S.force }
  if not e then
    plan.reject_site(P, site)
    return false
  end
  local dp = e.drop_position
  local chest = S.surface.create_entity{ name = m.chest_entity.name, position = { floor(dp.x) + 0.5, floor(dp.y) + 0.5 }, force = S.force }
  if not chest then
    e.destroy()
    plan.reject_site(P, site)
    return false
  end
  chest.get_inventory(defines.inventory.chest).set_bar(S.cfg.chest_bar)
  empty_into_stockpile(S, m.chest, "drill_output")
  empty_into_stockpile(S, m.fuel, "fuel")
  S.units[m.e.unit_number], S.units[m.chest_entity.unit_number] = nil, nil
  m.e.destroy()
  m.chest_entity.destroy()
  plan.commit_site(P, site)
  m.e, m.chest_entity, m.slot, m.site = e, chest, site.rec, site
  S.units[e.unit_number], S.units[chest.unit_number] = m, m
  m.chest = chest.get_inventory(defines.inventory.chest)
  m.fuel = e.get_fuel_inventory()
  S.all_entities[#S.all_entities + 1] = e
  S.all_entities[#S.all_entities + 1] = chest
  S.relocated = S.relocated + 1
  S.placed = S.placed + 2 -- the drill and its chest were created again (the old pair destroyed: free_drill_moves)
  S.other.drill_moved[K.machine] = (S.other.drill_moved[K.machine] or 0) + 1
  return true
end

--- A drill has emptied the ore it can reach.  In the macro MDP ore is one pool per resource
--- and drills do not sit on dead ground, so the executor does what a player would do:
---   1. a burner drill first gets the rest of its slot's ore (gather_slot_ore),
---   2. the drill and its chest move to the next free slot of the resource, at no cost,
---   3. if there is no such slot (none left, or - for an electric drill - none within the
---      existing pole network) the drill and its chest are picked up: they return to the
---      stockpile as items and the kind's machine count drops by one, so the strategist can
---      (and has to) place the drill again, paying for the poles of a new area.
local function relocate_drill(S, m)
  local K = S.kinds[m.k]
  if K.role ~= "miner" or K.site_key == "unsupported" then return end
  if builder.walking(S) then return end -- a move prepares a site and teleports the character off it: asked again next period
  if K.w == 2 and gather_slot_ore(S, m, K) then return end
  if move_drill(S, m, K) then return end
  empty_into_stockpile(S, m.chest, "drill_output")
  empty_into_stockpile(S, m.fuel, "fuel")
  S.inv.insert{ name = K.machine, count = 1 }
  S.inv.insert{ name = m.chest_entity.name, count = 1 }
  local pk = S.other.pickup
  pk[K.machine] = (pk[K.machine] or 0) + 1
  pk[m.chest_entity.name] = (pk[m.chest_entity.name] or 0) + 1
  unregister(S, m, false)
  m.e.destroy()
  m.chest_entity.destroy()
  S.picked_up = S.picked_up + 1
end
logistics.relocate = relocate_drill

local note_direct -- (defined with the evidence report below: brings the direct-fluid peaks of the machines joined to one that is about to be lost up to date)

--- A machine (or a drill's chest) has been destroyed or has vanished.  The machine is taken
--- out of every list, its site becomes free again, and the loss is counted.  A drill and its
--- chest are one machine: when one of them dies the other one goes too.  Whatever was inside
--- is lost with it, as in the game.
local function lose_machine(S, m, gone, cause)
  if m.dead then return end
  local K = S.kinds[m.k]
  local T = S.threat
  if #T.lost < 20000 then
    local p = m.e.valid and m.e.position or (m.site and { x = m.site.pos[1], y = m.site.pos[2] }) or { x = 0, y = 0 }
    T.lost[#T.lost + 1] = { tick = game.tick - S.tick0, kind = K.name, by = cause and cause.valid and cause.name or nil,
                            x = floor(p.x), y = floor(p.y) }
  end
  if note_direct then pcall(note_direct, S, m.e) end -- before the machine goes: the peaks of the consumers joined to it, and its own, stay in the evidence's `direct` (confirmation fix 2)
  unregister(S, m, true)
  for _, part in ipairs({ m.e, m.chest_entity }) do
    if part and part.valid and part ~= gone then part.destroy() end
  end
  if m.cell then -- a cell is one machine with its inserters and chests
    skill.lost_cell(S, K, m) -- the parts besides the machine count as lost, per kind, for the job that builds the cell again
    for _, part in ipairs(m.cell.parts) do
      if part.valid and part ~= gone then part.destroy() end
    end
    if m.cell.depot and m.cell.depot.valid and m.cell.depot ~= gone then m.cell.depot.destroy() end
    skill.on_destroyed(S, m, "an entity of the running job was destroyed")
  end
  S.losses = S.losses + 1
  S.lost[K.name] = (S.lost[K.name] or 0) + 1
  local cls = K.role == "turret" and "turrets" or "machines"
  S.ent.lost[cls] = (S.ent.lost[cls] or 0) + 1
  S.lost_pending[K.name] = (S.lost_pending[K.name] or 0) + 1
end
logistics.lost = lose_machine

--- Something on the map died or was removed by a script.
local function on_removed(ev)
  local S = storage.macro
  if not (S and S.active) then return end
  local e = ev.entity
  local unit = e.valid and e.unit_number
  if not unit then return end
  local m = S.units[unit]
  if m then
    lose_machine(S, m, e, ev.cause)
  elseif plan.pole_lost(S.P, unit) then
    S.poles_lost = S.poles_lost + 1
  end
end

--- Attack waves and what they hit, for the measurements behind the simulator's attack model.
local function on_group_set_off(ev)
  local S = storage.macro
  if not (S and S.active and S.cfg.threat_log) then return end
  local g = ev.group
  if not (g and g.valid) then return end
  local T = S.threat
  if #T.groups >= 5000 then return end
  local units, n = {}, 0
  for _, u in ipairs(g.members) do
    units[u.name] = (units[u.name] or 0) + 1
    n = n + 1
  end
  local cmd = g.has_command and g.command or nil
  local p = g.position
  T.groups[#T.groups + 1] = { tick = game.tick - S.tick0, n = n, units = units, x = floor(p.x), y = floor(p.y),
                              command = cmd and cmd.type or nil,
                              tx = cmd and cmd.destination and floor(cmd.destination.x) or nil,
                              ty = cmd and cmd.destination and floor(cmd.destination.y) or nil }
end

local function on_damaged(ev)
  local S = storage.macro
  if not (S and S.active) then return end
  local e = ev.entity
  if e.force ~= S.force then return end
  local unit = e.unit_number
  if unit and S.repair_item and e ~= S.char then S.damaged[unit] = e end -- the daemon repairs it
  if not S.cfg.threat_log then return end
  local T = S.threat
  local name = e.name
  T.hits[name] = (T.hits[name] or 0) + ev.final_damage_amount
  T.hit_count[name] = (T.hit_count[name] or 0) + 1
  local c = ev.cause
  if c and c.valid then T.killers[c.name] = (T.killers[c.name] or 0) + ev.final_damage_amount end
end

--- Records whose entity is no longer valid (removed without an event) are dropped too.
local function sweep(S)
  local gone
  for _, K in ipairs(S.kinds) do
    for _, m in ipairs(K.recs) do
      local broken = not m.e.valid or (m.chest_entity and not m.chest_entity.valid)
      for _, part in ipairs(m.cell and m.cell.parts or {}) do broken = broken or not part.valid end
      if m.cell and m.cell.depot then broken = broken or not m.cell.depot.valid end
      if broken then
        gone = gone or {}
        gone[#gone + 1] = m
      end
    end
  end
  for _, m in ipairs(gone or {}) do lose_machine(S, m, nil) end
  local P = S.P
  for unit, n in pairs(P.unit_node) do
    local e = n.i and P.poles[plan.nkey(n.i, n.j)]
    if n.i and not (e and e.valid) then
      if plan.pole_lost(P, unit) then S.poles_lost = S.poles_lost + 1 end
    end
  end
  for k = #P.extra, 1, -1 do
    local ex = P.extra[k]
    if not (ex.e and ex.e.valid) then
      table.remove(P.extra, k)
      P.broken[#P.broken + 1] = { x = ex.x, y = ex.y }
      P.version = P.version + 1
      S.poles_lost = S.poles_lost + 1
    end
  end
end

--- Destroyed poles are put back one by one as soon as the stockpile holds a pole (paid for like
--- every pole), so that the network heals.  -> poles placed
heal_poles = function(S)
  local P, placed = S.P, 0
  for k = #P.broken, 1, -1 do
    local pole_item = first_in_stock(S.inv, S.pole_priority, 1)
    if not pole_item then break end
    local b = P.broken[k]
    if plan.place_poles(P, { b }, pole_item, S.char) > 0 then
      S.inv.remove{ name = pole_item, count = 1 }
      placed = placed + 1
      S.placed = S.placed + 1
    end
  end
  if placed > 0 then
    S.poles_healed = S.poles_healed + placed
    for _, ex in ipairs(P.extra) do
      if ex.e and not ex.listed then
        ex.listed = true
        S.all_entities[#S.all_entities + 1] = ex.e
      end
    end
    plan.settle_pending(P)
  end
  return placed
end

-- ------------------------------------------------------------------ other actions
local function tree_wood(tree)
  local total = 0
  for _, p in ipairs(tree.prototype.mineable_properties.products or {}) do
    if p.name == "wood" then total = total + (p.amount or ((p.amount_min + p.amount_max) / 2)) end
  end
  return total
end

local function valid_tree(S)
  local trees = S.trees
  while #trees > 0 do
    local t = trees[#trees]
    if t.valid then return t end
    trees[#trees] = nil
  end
  survey.find_trees(S, S.cfg) -- the list ran dry: look again (further out)
  trees = S.trees
  while #trees > 0 do
    local t = trees[#trees]
    if t.valid then return t end
    trees[#trees] = nil
  end
  return nil
end

local function valid_ore(S, res)
  local list = S.hand[res]
  while true do
    while #list > 0 do
      local e = list[#list]
      if e.valid and e.amount > 0 then return e end
      list[#list] = nil
    end
    local o, R = S.origin, S.cfg.ore_radius
    local more = S.surface.find_entities_filtered{ area = { { o.x - R, o.y - R }, { o.x + R, o.y + R } }, name = res, limit = S.cfg.hand_tiles }
    if #more == 0 then return nil end
    S.hand[res] = more
    list = more
  end
end

local function do_mine(S, target)
  local idx
  for i, n in ipairs(S.mine_targets) do
    if n == target then idx = i end
  end
  if not idx then return fail(S, "unknown mine target " .. tostring(target)) end
  local yield = S.mine_yield[idx]
  local got = 0
  if target == "wood" then
    local felled = 0
    while got < yield and felled < 100 do
      local t = valid_tree(S)
      if not t then break end
      got = got + tree_wood(t)
      felled = felled + 1
      S.trees[#S.trees] = nil
      t.destroy()
    end
    got = min(got, yield)
  else
    local left = yield
    while left > 0 do
      local e = valid_ore(S, target)
      if not e then break end
      local a = e.amount
      if a > left then
        e.amount = a - left
        left = 0
      else
        left = left - a
        S.hand[target][#S.hand[target]] = nil
        e.deplete()
      end
    end
    got = yield - left
  end
  if got <= 0 then return fail(S, "mine " .. target .. ": nothing left") end
  got = floor(got)
  S.inv.insert{ name = target, count = got }
  S.istats.on_flow(target, got) -- the game does not count script-made items itself
  S.other.mine[target] = (S.other.mine[target] or 0) + got
  return true
end

local function do_craft(S, recipe)
  logistics.sync_crafts(S) -- account what has finished before the queue changes
  local q = S.char.crafting_queue
  local pending = 0
  for _, it in ipairs(q or {}) do
    if not it.prerequisite then pending = pending + it.count end
  end
  if pending >= S.craft_queue_max then return fail(S, "craft " .. tostring(recipe) .. ": queue full") end
  local n = S.char.begin_crafting{ recipe = recipe, count = 1, silent = true }
  if n < 1 then return fail(S, "craft " .. tostring(recipe) .. ": the game refuses (missing ingredients or locked)") end
  local now = {}
  for _, it in ipairs(S.char.crafting_queue or {}) do now[it.recipe] = (now[it.recipe] or 0) + it.count end
  S.hq = now -- includes the intermediate crafts the game queued in front
  return true
end

--- Laboratories that stand.
local function lab_count(S)
  local n = 0
  for _, K in ipairs(S.kinds) do
    if K.role == "lab" then n = n + K.n end
  end
  return n
end

--- RESEARCH.  Without research switching it is refused while another research runs.  With it
--- (spec.research_switch) a research that is running is replaced, as a player does in the research screen:
--- the game keeps what the interrupted technology has reached (LuaTechnology.saved_progress) and continues
--- from it when the technology is chosen again.  The labs keep the science packs they hold and are handed
--- the packs of the new research at once (logistics.feed_labs): the daemon alone would bring them a lab at
--- a time.  A research that starts while none runs is left to the daemon in both variants: a lab that does
--- not hold its packs waits for its turn, at most four runs.
local function do_research(S, tech)
  if not S.tech_index[tech] then return fail(S, "unknown technology " .. tostring(tech)) end
  local force = S.force
  local cur = force.current_research
  if not S.research_switch then
    if cur then return fail(S, "research " .. tech .. ": another research is running") end
  else
    -- The rule of MacroCodec.action_mask on the game's own state: a laboratory, an available technology,
    -- not the current research.  (Without research switching the executor has never asked for a laboratory.)
    if lab_count(S) == 0 then return fail(S, "research " .. tech .. ": no laboratory") end
    if cur then
      if cur.name == tech then return fail(S, "research " .. tech .. ": it is the current research") end
      -- Behind a running research the game also queues a technology that waits for that very research
      -- (add_research returns true), and the queue written below would come out empty: refuse it here.
      for _, p in pairs(S.tech_obj[S.tech_index[tech]].prerequisites) do
        if not p.researched then return fail(S, "research " .. tech .. ": a prerequisite is not researched") end
      end
    end
  end
  -- (the game checks that the technology can be researched; behind a running research it only queues it)
  if not force.add_research(tech) then return fail(S, "research " .. tech .. ": the game refuses") end
  if cur then
    force.research_queue = { tech } -- the queue is the new research alone: nothing starts by itself when it is done
    local now = force.current_research
    if not (now and now.name == tech) then
      force.research_queue = { cur.name } -- a refused action changes nothing: the old research goes on from what the game kept
      return fail(S, "research " .. tech .. ": the game did not switch")
    end
    logistics.feed_labs(S)
  end
  return true
end

local function do_launch(S)
  local silo = S.silo
  if not (silo and silo.valid) then return fail(S, "launch: no silo") end
  if S.launched then return fail(S, "launch: already launched") end
  if not silo.launch_rocket() then return fail(S, "launch: the rocket is not ready") end
  S.launching = true
  return true
end

local function apply(S, verb, arg)
  if verb == "wait" or verb == "wait_long" then return true end
  if verb == "mine" then return do_mine(S, arg) end
  if verb == "craft" then return do_craft(S, arg) end
  if verb == "build" then return do_build(S, arg) end
  if verb == "research" then return do_research(S, arg) end
  if verb == "launch" then return do_launch(S) end
  return fail(S, "unknown verb " .. tostring(verb))
end

-- ------------------------------------------------------------------ observation
local function network_flow(S)
  local pole = plan.live_pole(S.P)
  if not pole then return nil end
  local sub = pole.electric_network
  if not sub then return nil end
  return sub.parent_network.flow_last_tick
end

--- Enemy units and nests killed by the player force so far.
local function kill_count(S)
  local n = 0
  for _, c in pairs(S.kstats.input_counts) do n = n + c end
  return n
end

local function rocket_state(S)
  local silo = S.silo
  if S.launched then return S.rocket_parts_required, false end
  if not (silo and silo.valid) then return 0, false end
  local st = silo.rocket_silo_status
  if st ~= SILO.building_rocket then
    S.rocket_done = true
    return S.rocket_parts_required, st == SILO.rocket_ready
  end
  if S.rocket_done then return S.rocket_parts_required, false end
  return silo.rocket_parts, false
end

-- Number -> string.  tostring() and table.concat() on numbers are slow in the game's Lua
-- (about 0.7 us per number, measured: an observation of 700 numbers cost 0.6 ms); "%d" is seven
-- times faster and small integers come from a table.
local fmt = string.format
local INT = {}
for i = 0, 4095 do INT[i] = fmt("%d", i) end

local function num(x)
  local s = INT[x]
  if s then return s end
  if x == floor(x) and x > -1e15 and x < 1e15 then return fmt("%d", x) end
  return fmt("%.3f", x)
end

local function observe(S)
  sweep(S)
  refresh_plans(S)
  if S.triggers_open then logistics.check_triggers(S) end
  local inv, fluid, force = S.inv, S.fluid, S.force
  local cont = {}
  for _, st in ipairs(inv.get_contents()) do cont[st.name] = (cont[st.name] or 0) + st.count end
  local ip, ic = S.istats.input_counts, S.istats.output_counts
  local fp, fc = S.fstats.input_counts, S.fstats.output_counts
  local stock, produced, consumed = {}, {}, {}
  for i, name in ipairs(S.items) do
    if S.is_fluid[name] then
      stock[i] = num(fluid[name])
      produced[i] = num(fp[name] or 0)
      consumed[i] = num(fc[name] or 0)
    else
      stock[i] = num(cont[name] or 0)
      produced[i] = num(ip[name] or 0)
      consumed[i] = num(ic[name] or 0)
    end
  end

  -- electricity
  local flow = network_flow(S)
  local sat, demand = 1, 0
  if flow then
    demand = flow.maximum_consumption * 60
    sat = max(0, min(1, flow.consumption_satisfaction))
  end
  local P = S.P
  local n_eng = #S.engines -- engines that feed the network
  for _, m in ipairs(P.pending) do
    if m.gen then n_eng = n_eng - 1 end
  end
  local fuel_in_stock = false
  for _, f in ipairs(S.fuel_priority) do
    if (cont[f] or 0) >= 1 then fuel_in_stock = true end
  end
  local water = S.n_offshore > 0 or fluid.water >= 1
  local n_boil = 0
  for _, b in ipairs(S.boilers) do
    local has_water = water or b.e.get_fluid_count("water") > 0
    local has_fuel = fuel_in_stock or not b.fuel.is_empty() or b.e.burner.remaining_burning_fuel > 0
    if has_water and has_fuel then n_boil = n_boil + 1 end
  end
  local cap_w = min(n_eng * S.engine_w, n_boil * S.boiler_w)

  -- machines
  local machines, working = {}, {}
  local WORKING, LOW = ST.working, ST.low_power
  local site_ok, pole_need = {}, {}
  for k, K in ipairs(S.kinds) do
    machines[k] = INT[K.n] or num(K.n)
    local cellk = is_job(S, K) and use_cell(S, K, k)
    if S.builder and S.builder.masked and S.builder_kinds and S.builder_kinds[K.name] then
      -- MacroSpec(builder_jobs=True, builder_kinds=True): the codec owns the legality of a builder kind's BUILD, so its site is the cell's (no fall-back to
      -- the flat site) and its poles the cell's; the codec adds "a steam engine stands" and the builder-busy clause (docs/EXECUTOR.md 15.12)
      site_ok[k] = INT[S.cell_ok[k] or 0]
      pole_need[k] = num(S.cell_need[k] or 0)
    else
      site_ok[k] = INT[cellk and S.cell_ok[k] or S.site_ok[k]]
      pole_need[k] = cellk and num(S.cell_need[k]) or INT[S.pole_need[k]] or num(S.pole_need[k])
    end
    local w = 0
    if K.n > 0 then
      if K.role == "offshore" then
        if fluid.water < S.cap.water then w = K.n end
      else
        for _, m in ipairs(K.recs) do
          local st = m.e.status
          if st == WORKING then w = w + 1 elseif st == LOW then w = w + sat end
        end
      end
    end
    working[k] = num(w)
  end

  -- research
  local cur = force.current_research
  local cur_idx = cur and (S.tech_index[cur.name] or 0) - 1 or -1
  local frac = cur and force.research_progress or 0
  -- per technology: is it researched, and how much of it is (the current research: its progress; one that
  -- was left for another research: what the game has kept of it; a finished one: 0)
  local tech_done, tech_progress = {}, {}
  for i, t in ipairs(S.tech_obj) do
    local done = t.researched
    tech_done[i] = done and "1" or "0"
    local p = 0
    if i - 1 == cur_idx then p = frac elseif not done then p = t.saved_progress end
    tech_progress[i] = p > 0 and fmt("%.6f", p) or "0"
  end

  -- hand-crafting queue
  local q = S.char.crafting_queue
  local qlen, qtime = 0, 0
  if q then
    for _, it in ipairs(q) do
      if not it.prerequisite then qlen = qlen + it.count end
      qtime = qtime + it.count * (S.recipe_time[it.recipe] or prototypes.recipe[it.recipe].energy)
    end
    if q[1] then
      qtime = qtime - S.char.crafting_queue_progress * (S.recipe_time[q[1].recipe] or prototypes.recipe[q[1].recipe].energy)
    end
  end

  -- resources
  local ore, spots, mine_ok = {}, {}, {}
  local normal_oil = prototypes.entity["crude-oil"] and prototypes.entity["crude-oil"].normal_resource_amount or 1
  for r, res in ipairs(S.resources) do
    if res == "crude-oil" then
      local y = 0
      for _, w in ipairs(P.wells) do
        if not w.bad and w.e.valid then y = y + w.e.amount / normal_oil end
      end
      ore[r] = num(y)
    else
      ore[r] = num(max(0, (S.ore0[res] or 0) - (ip[res] or 0)))
    end
    spots[r] = num(max(0, P.spots[res] or 0))
  end
  for i, target in ipairs(S.mine_targets) do
    if target == "wood" then
      mine_ok[i] = valid_tree(S) and "1" or "0"
    else
      mine_ok[i] = valid_ore(S, target) and "1" or "0"
    end
  end

  local parts, ready = rocket_state(S)
  local scalars = {
    num(game.tick - S.tick0), num(cur_idx), fmt("%.6f", frac), num(qlen), num(qtime), num(floor(cap_w + 0.5)),
    num(floor(demand + 0.5)), fmt("%.5f", sat), num(parts), ready and "1" or "0", S.launched and "1" or "0",
    num(game.tick), num(S.rejects), num(#P.pending), num(P.n_poles + #P.extra), num(S.runs),
    fmt("%.5f", game.forces.enemy.get_evolution_factor(S.surface)), num(kill_count(S)), num(S.losses),
  }
  return concat({
    concat(scalars, ","), concat(stock, ","), concat(produced, ","), concat(consumed, ","),
    concat(machines, ","), concat(working, ","), concat(tech_done, ","), concat(ore, ","),
    concat(spots, ","), concat(mine_ok, ","), concat(site_ok, ","), concat(pole_need, ","),
    concat(tech_progress, ","),
  }, "|")
end

skill.hooks.register = register_machine
skill.hooks.unregister = unregister
builder.hooks.refresh_plans = refresh_plans

-- ------------------------------------------------------------------ the log's lines about what is not the executor's protocol
--- A state-changing op that is not an action of the MDP (macro_cheat, macro_test_kill_cell, macro_profile) writes a line of kind "op" to the mod's log
--- BEFORE it acts; `audit_modlog` refuses the evidence of a game whose log has one.  Executor protocol (macro_step, macro_reset, macro_jobs,
--- macro_job_step, macro_builder_prepare, macro_builder_plan) is not a cheat and is not logged here: macro_step has its own "action" line, the others are
--- audited by their own files (X.jobs.jsonl).  The read-only ops (ping, info, macro_obs, macro_info, macro_counters, macro_evidence, macro_log_flush,
--- macro_logi, macro_threat, macro_world, macro_world_dump, macro_job_obs, macro_direct_scan) write nothing.
local function note_op(S, name, extra)
  if not S.mlog then return end
  local rec = { k = "op", op = name }
  for key, v in pairs(extra or {}) do rec[key] = v end
  mlog.write(S, S.mlog, rec)
end

-- ------------------------------------------------------------------ events
macro.events = {
  --- A console command typed or sent that is not the bridge's own /rl is a line of kind "console" (the command and its first 200 characters): something
  --- outside the protocol ran in this game (a /c or /sc can change anything).  Only while a log is kept.
  [defines.events.on_console_command] = function(ev)
    local S = storage.macro
    if not (S and S.mlog) or ev.command == "rl" then return end
    local par = ev.parameters or ""
    if #par > 200 then par = par:sub(1, 200) .. "..." end
    mlog.write(S, S.mlog, { k = "console", command = ev.command, parameters = par, player = ev.player_index })
  end,
  [defines.events.on_entity_died] = on_removed,
  [defines.events.script_raised_destroy] = on_removed,
  [defines.events.on_unit_group_finished_gathering] = on_group_set_off,
  [defines.events.on_entity_damaged] = on_damaged,
  [defines.events.on_resource_depleted] = function()
    -- an ore tile is gone (drills or manual mining): planned drill sites may have run dry
    local S = storage.macro
    if S and S.active then S.P.version = S.P.version + 1 end
  end,
  [defines.events.on_rocket_launched] = function()
    local S = storage.macro
    if not (S and S.active) then return end
    S.launched = true
    S.launch_tick = game.tick
    if S.launching then
      S.launching = false
      -- the LAUNCH action lasts until the rocket has left: stop the clock now
      if game.ticks_to_run > 1 then game.ticks_to_run = 1 end
    end
  end,
}

-- ------------------------------------------------------------------ ops
bridge.register("macro_reset", reset)

bridge.register("macro_step", function(req)
  local S = state()
  if game.ticks_to_run > 0 then error("macro_step: the previous step is still running") end
  local ok, err = apply(S, req.v, req.arg)
  if S.mlog then mlog.write(S, S.mlog, { k = "action", v = req.v, arg = req.arg, ok = ok and true or false }) end
  local ticks = tonumber(req.ticks) or 0
  if not ok and req.fail_ticks then ticks = tonumber(req.fail_ticks) or ticks end
  if ticks > 0 then
    -- a paused server spins its main loop 60 x game.speed times a second: the speed is raised
    -- only while ticks run ("speed") and dropped again by macro_obs ("idle")
    if req.speed then game.speed = req.speed end
    game.ticks_to_run = ticks
  end
  return { ok = ok, err = err }
end)

bridge.register("macro_obs", function(req)
  local S = state()
  local left = game.ticks_to_run
  if left > 0 then return "busy," .. left end
  if req.idle and game.speed ~= req.idle then game.speed = req.idle end
  return observe(S)
end)

--- Diagnostics: what the executor has done and what it plans (not part of the MDP).
bridge.register("macro_info", function(req)
  local S = state()
  refresh_plans(S)
  local P = S.P
  local out = {
    tick = game.tick, t = (game.tick - S.tick0) / 60, period = S.period, runs = S.runs, min_wells = S.cfg.min_wells,
    rejects = S.rejects, last_reject = S.last_reject, poles = P.n_poles, extra_poles = #P.extra,
    pending = #P.pending, machines = #S.mach, engines = #S.engines, boilers = #S.boilers,
    offshore = S.n_offshore, survey = S.survey, planner = P.stats, launched = S.launched,
    losses = S.losses, lost = S.lost, poles_lost = S.poles_lost, poles_healed = S.poles_healed, broken_poles = #P.broken,
    blocked = S.blocked, last_blocked = S.last_blocked, held = S.held, repairs_used = S.repairs_used, nests = #S.nests,
    rocket_done = S.rocket_done, launch_tick = S.launch_tick, origin = S.origin, relocated = S.relocated, gathered = S.gathered,
    picked_up = S.picked_up,
    finished = game.finished, finished_but_continuing = game.finished_but_continuing,
    trees = #S.trees,
  }
  local in_turrets = 0
  for _, m in ipairs(S.turrets) do
    if m.ammo and m.ammo.valid then in_turrets = in_turrets + m.ammo.get_item_count() end
  end
  out.turrets = #S.turrets
  out.turret_ammo = in_turrets
  -- the builder (docs/EXECUTOR.md section 14): the running job, the registry's size, the finished jobs
  local J = S.job
  out.job = J and { id = J.id, phase = J.phase, placements = J.placements, used = J.used, invalid = J.invalid,
                    machine = J.m ~= nil, clock = J.clock or J.due, due = J.due, t_measure = J.t_measure, t0 = J.t0, now = game.tick,
                    step = (J.ex and J.ex.cur) and { k = J.ex.cur.k, age = game.tick - (J.ex.cur.t0 or game.tick) } or false } or false
  local nu = 0
  for _ in pairs(S.units) do nu = nu + 1 end
  out.units, out.job_log = nu, #(S.job_log or {})
  if req.batteries then
    local a = defence.analyse(S)
    out.batteries = a.batteries
    out.next_turret = a.options[1]
  end
  if req.kinds then -- the job-kind gate (docs/EXECUTOR.md 15.9 step 2, test (c)): which kinds are jobs and under which cell keys
    out.kinds = {}
    for _, K in ipairs(S.kinds) do
      out.kinds[#out.kinds + 1] = { name = K.name, job = S.job_kinds[K.name] == true, builder = (S.builder_kinds or {})[K.name] == true,
                                    is_job = is_job(S, K) and true or false, cell_key = K.cell_key or false, builder_cell_key = K.builder_cell_key or false }
    end
    out.measuring = S.measuring and #S.measuring or 0
    out.release = (S.builder and S.builder.release) or false
    out.masked = (S.builder and S.builder.masked) or false
  end
  if req.sites then
    out.sites = {}
    for key, c in pairs(S.site_cache) do
      out.sites[key] = c.site and { fp = c.site.fp, poles = #c.poles, kind = c.site.kind } or false
    end
  end
  if req.caps then
    out.caps = S.cap
    out.fluid = S.fluid
  end
  if req.entities then
    -- one record per machine: where it is, what the game says about it, and what the daemon
    -- has taken out of it so far ("moved": items / fluid units; "finished": crafts completed)
    local names = {}
    for n, v in pairs(ST) do names[v] = n end
    local list = {}
    for _, K in ipairs(S.kinds) do
      for _, m in ipairs(K.recs) do
        local e = m.e
        local rec = { kind = K.name, x = e.position.x, y = e.position.y, status = names[e.status] or "?",
                      moved = m.moved }
        if K.needs_supply then rec.connected = e.is_connected_to_electric_network() end
        if K.role == "crafter" then
          rec.finished = e.products_finished
          local r = e.get_recipe()
          rec.recipe = r and r.name or nil
        end
        if K.role == "silo" then rec.finished = S.rocket_done and S.rocket_parts_required or e.rocket_parts end
        if K.role == "turret" then
          if m.ammo then
            local slot = m.ammo[1]
            rec.ammo, rec.ammo_count = slot.valid_for_read and slot.name or nil, slot.valid_for_read and slot.count or 0
          else
            rec.fluid = e.get_fluid_count()
          end
          rec.kills = e.kills
        end
        rec.health = e.get_health_ratio()
        list[#list + 1] = rec
      end
    end
    out.entities = list
  end
  return out
end)

--- The counters of docs/LOGI_EVAL.md section 5.1 as the game has them now (cumulative since the reset): what the daemon moved per
--- flow scope, the game's own production statistics per item (`consumed`, `produced`), the entities lost and rebuilt by class, the
--- declared virtual scope (constant through a game).  Python (RealBackend.counters_report) turns it into one logi-counters/2 line.
bridge.register("macro_counters", function(req)
  local S = state()
  local ip, ic = S.istats.input_counts, S.istats.output_counts
  local fp, fc = S.fstats.input_counts, S.fstats.output_counts
  local produced, consumed = {}, {}
  for _, name in ipairs(S.items) do
    local p, c
    if S.is_fluid[name] then p, c = fp[name] or 0, fc[name] or 0 else p, c = ip[name] or 0, ic[name] or 0 end
    if p > 0 then produced[name] = p end
    if c > 0 then consumed[name] = c end
  end
  local lost, rebuilt = {}, {}
  for k, v in pairs(S.ent.lost) do lost[k] = v end
  for k, v in pairs(S.ent.rebuilt) do rebuilt[k] = v end
  lost.poles, rebuilt.poles = S.poles_lost, S.poles_healed
  return { t = (game.tick - S.tick0) / 60, virtual_scope = derive_virtual(S), moved = S.mv, produced = produced, consumed = consumed,
           lost = lost, rebuilt = rebuilt, other = S.other, placed = S.placed, cleared = S.P.cleared,
           real = (S.real_cells or 0) > 0 and skill.real_moves(S) or nil }
end)

--- What the machines HOLD right now, measured (docs/LOGI_EVAL.md section 5.5, snapshot version 3): the contents of every crafter's output inventory and of every
--- miner's output chest per item (the output slots: made but not yet taken out by anything), and the fluid in the fluid boxes of the machines that make or use a fluid
--- per fluid.  The audit's removal floor and fluid balance used bounds (stack size x machines, the boxes' volume); this is the measurement.  `lua_version` is the
--- tag of THIS report's format, written by the Lua itself (Python stamps snapshot_version and audit_revision; the mod did not tag anything).  Read-only: it changes no
--- game state and no bookkeeping, so the default game's actions, masks, observations and rewards cannot differ.
-- The evidence report (docs/LOGI_EVAL.md 5.6): what the machines hold and what the cells moved, MEASURED.  Bump EVIDENCE_VERSION whenever the table's
-- format changes: the trace reader refuses a version it does not know.  Read-only: nothing here assigns to the game state or to `storage`
-- (whether it is called must not change what the counters say).  While a log is kept (`S.mlog`, macro_reset's `record`) the report is also
-- written to the mod's own chained log, beside the actions.
-- Fluid that machines pass on to each other without any mover (review of issue 40, fix 3).  A machine's OUTPUT box of fluid F whose connection meets the INPUT box of F of a crafting
-- machine C (LuaEntity.get_fluid_box_neighbours(i): the entity and its box index; get_fluid_filter and get_fluid_box_prototype(i).production_type give the fluid and the side): C can
-- take F from that maker with no daemon move.  direct[F] is then the most such consumers consumed of F: for each joined consumer C (once), (products_finished + 1) x the amount of F in the
-- ingredients of C's recipe (the +1: a craft in progress has taken its ingredients).  A neighbour that is not a crafting machine (a pipe, a tank, a pump, a boiler), or whose box is
-- input-output, could carry F anywhere, so F is listed in direct_unmeasured and the audit holds it to the unmeasured floor.  The registry holds the machines the daemon knows; a consumer
-- lost and rebuilt is a consumer of its own: each consumer's highest value is kept (peak, note_direct from lose_machine), so `direct` never falls.
--- The side of fluid box `i` of entity `e`: "input" or "output" (or "input-output", "none").  LuaEntity.get_fluid_box_prototype gives an ARRAY of prototypes for a crafting machine
--- (a live probe found `production_type` absent from it), so the first element is read then.
local function box_side(e, i)
  local proto = e.get_fluid_box_prototype(i)
  if type(proto) == "table" then proto = proto[1] end
  return proto and proto.production_type
end

local function amount_of(rec, f)
  local a = 0
  for _, ing in ipairs(rec.ingredients) do
    if ing.type == "fluid" and ing.name == f then a = a + ing.amount end
  end
  return a
end

--- The highest value consumer `c` has had for fluid `f` while joined to a maker: (products_finished + 1) x the recipe's amount.  Kept per consumer in S.direct_peak (bookkeeping the evidence
--- reads; nothing in the game reads it), so the sum below never falls: a consumer that is lost keeps its peak, one whose maker is lost or rebuilt keeps it, a machine built in its place is
--- another consumer with a count of its own (the confirmation review of issue 40, fix 2).
local function peak(S, c, f, rec)
  local cur = ((c.products_finished or 0) + 1) * amount_of(rec, f)
  local key = f .. ":" .. tostring(c.unit_number)
  local p = S.direct_peak[key]
  if not p then S.direct_peak[key] = { f = f, v = cur } elseif cur > p.v then p.v = cur end
end

local function direct_scan(ents, S0)
  local S = S0 or { direct_peak = {}, direct_un = {} }
  for _, e in ipairs(ents) do
    if e.valid and e.fluids_count and e.fluids_count > 0 then
      for i = 1, e.fluids_count do
        local ok, f, pt = pcall(function()
          local flt = e.get_fluid_filter(i)
          if not flt then return nil end
          return flt.name, box_side(e, i)
        end)
        if ok and f and pt == "output" then
          local okn, nbs = pcall(function() return e.get_fluid_box_neighbours(i) end)
          for _, nb in ipairs(okn and nbs or {}) do
            local c, j = nb.entity, nb.index
            if c and c.valid then
              local okc, cf, cpt, rec = pcall(function()
                local flt2 = c.get_fluid_filter(j)
                return flt2 and flt2.name, box_side(c, j), c.get_recipe()
              end)
              if not okc or cf == nil then
                if okc == false or c.type == "pipe" or c.type == "pipe-to-ground" or c.type == "storage-tank" or c.type == "pump" then S.direct_un[f] = true end
              elseif cf == f then
                if cpt == "input" and rec then
                  peak(S, c, f, rec)
                elseif cpt ~= "output" then
                  S.direct_un[f] = true -- a consumer without a recipe (boiler, engine) or an input-output box: nothing says how much it took
                end
              end
            else
              S.direct_un[f] = true
            end
          end
        end
      end
    end
  end
  local direct, l = {}, {}
  for _, p in pairs(S.direct_peak) do direct[p.f] = (direct[p.f] or 0) + p.v end
  for f in pairs(S.direct_un) do l[#l + 1] = f end
  table.sort(l)
  return direct, l
end

--- A crafting machine is about to be lost (lose_machine; the test op does the same): the peaks of every consumer joined to it are brought up to date NOW (it as a consumer: its own;
--- it as a maker: the consumers on its output boxes), because after the loss no scan sees the join.  A neighbour that is a pipe, tank or pump makes the fluid unmeasured, as in the scan.
note_direct = function(S, e)
  if not (e and e.valid and e.type == "assembling-machine" and e.fluids_count and e.fluids_count > 0) then return end
  for i = 1, e.fluids_count do
    local ok, f, side = pcall(function()
      local flt = e.get_fluid_filter(i)
      if not flt then return nil end
      return flt.name, box_side(e, i)
    end)
    if ok and f and (side == "input" or side == "output") then
      local okn, nbs = pcall(function() return e.get_fluid_box_neighbours(i) end)
      for _, nb in ipairs(okn and nbs or {}) do
        local o, oj = nb.entity, nb.index
        if o and o.valid then
          local okp, of, oside, orec = pcall(function()
            local f2 = o.get_fluid_filter(oj)
            return f2 and f2.name, box_side(o, oj), o.get_recipe()
          end)
          if okp and of == f then
            if side == "input" and oside == "output" then
              local rec = e.get_recipe()
              if rec then peak(S, e, f, rec) end
            elseif side == "output" and oside == "input" and orec then
              peak(S, o, f, orec)
            end
          elseif okp and of == nil and (o.type == "pipe" or o.type == "pipe-to-ground" or o.type == "storage-tank" or o.type == "pump") then
            S.direct_un[f] = true
          end
        end
      end
    end
  end
end

--- Test op (state-changing: it is logged as an op and the audit refuses the game, like macro_test_kill_cell; needs test_ops): note the direct fluid of the machine standing at `position`, then
--- destroy it.  tests/test_direct_scan_real.py also kills registered machines with die(), which goes through lose_machine itself.
bridge.register("macro_test_lose_consumer", function(req)
  local S = state()
  if not S.test_ops then error("macro_test_lose_consumer is a test-only op: macro_reset must be given test_ops") end
  note_op(S, "macro_test_lose_consumer", {})
  for _, e in ipairs(game.surfaces[1].find_entities_filtered{ position = req.position, radius = 1 }) do
    if e.type == "assembling-machine" then
      pcall(note_direct, S, e)
      e.destroy()
      return { lost = true }
    end
  end
  return { lost = false }
end)

--- Test op (state-changing: logged as an op, the audit refuses the game; needs test_ops): fill the first registered machine of kind `kind` with `amount` of fluid `fluid`, then take it out of the game
--- the way `how` says: "die" (enemies: ``lose_machine``, the entity is destroyed by the registry), "remove" (a skill job's REMOVE / undo / pick-up: ``unregister``, then the entity is destroyed).  Eighth review, 8-A1.
bridge.register("macro_test_lose_fluid_machine", function(req)
  local S = state()
  if not S.test_ops then error("macro_test_lose_fluid_machine is a test-only op: macro_reset must be given test_ops") end
  note_op(S, "macro_test_lose_fluid_machine", { kind = req.kind, how = req.how })
  for _, K in ipairs(S.kinds) do
    if K.name == req.kind then
      for _, m in ipairs(K.recs) do
        if m.e and m.e.valid and not m.dead then
          if req.how == "peek" then return { lost = false, exists = true } end
          if req.amount and req.amount > 0 then m.e.insert_fluid{ name = req.fluid, amount = req.amount } end
          if req.how == "remove" then
            unregister(S, m, false)
            m.e.destroy()
          else
            lose_machine(S, m, nil, nil)
          end
          return { lost = true }
        end
      end
    end
  end
  return { lost = false }
end)

--- READ-ONLY (a test op): the same scan over the machines standing within 1 tile of these positions (tests place two machines with joined fluid boxes by script and read what the evidence would say).
bridge.register("macro_direct_scan", function(req)
  local ents = {}
  for _, pos in ipairs(req.positions or {}) do
    for _, e in ipairs(game.surfaces[1].find_entities_filtered{ position = pos, radius = 1 }) do
      if e.type == "assembling-machine" then ents[#ents + 1] = e end
    end
  end
  local direct, un = direct_scan(ents, (not req.fresh) and storage.macro or nil) -- `fresh`: a scan of its own, that neither reads nor adds to the peaks kept for the evidence
  return { direct = direct, direct_unmeasured = un }
end)

--- READ-ONLY (a test op; changes nothing, logs nothing): for each pair {a, b} a job record whose numbers are made of a / b in the game (so the doubles are the game's own), the canonical text the mod would hash
--- (``canon_job``, the text of the job line's ``rc``), its SHA-256, and the record as the game's JSON printer writes it (the path of a real record to X.jobs.jsonl).  tests/test_canon_probe_real.py.
bridge.register("macro_canon_probe", function(req)
  local out = {}
  for _, ab in ipairs(req.pairs or {}) do
    local a, b = ab[1], ab[2]
    local x = a / b
    local rec = { job = a, kind = "stone-furnace", status = "connected", t_start = x * 7, t_end = x * 7 + b / 3, ticks = 600, anchor = { x, -x }, anchor_dist = x * 3, store_dist = b / a,
      machines_at_start = 2, walk_ticks = 50, walk_tiles = x * 11, trips = 1, placements = 4, removed = 0, invalid = 0, items_spent = { ["iron-plate"] = x, ["copper-plate"] = b / 7 },
      clearing = { trees = 1, rocks = 0 }, flow = x, window_s = a / 3, actions = 4, machine_status = { working = x / 5, idle = 1 / 3 }, executor = "e3" }
    local text = skill.canon_job(rec)
    out[#out + 1] = { text, mlog.sha256(text), helpers.table_to_json(rec) }
  end
  return out
end)

local EVIDENCE_VERSION = 8 -- 8: `kinds` (the machines of each kind that stand, per kind name: the audit compares them with the trace's own per-kind counts, which a forger could otherwise move between kinds); 7: `lost_items` (the items in the output slots and chests of machines that left the game); 6: `lost_fluid` / `lost_blind` (the fluid that left with machines that were destroyed or taken away); 5: `direct` never falls (the highest value of each consumer is kept, also across the loss of a consumer or of its maker); 4: `direct` / `direct_unmeasured` (the fluid that machines joined directly could pass, review of issue 40 fix 3: no `links`); 3 had `links` (fluid segment ids: unusable for machines); 2 had none
bridge.register("macro_evidence", function(req)
  local S = state()
  local held, held_fluid, n_m = {}, {}, 0
  local ents = {}

  for _, K in ipairs(S.kinds) do
    for _, m in ipairs(K.recs) do
      local e = m.e
      if e and e.valid then
        n_m = n_m + 1
        ents[#ents + 1] = e
        local inv = m.out or m.chest
        if inv and inv.valid then
          for _, st in ipairs(inv.get_contents()) do held[st.name] = (held[st.name] or 0) + st.count end
        end
        for fname, amount in pairs(e.get_fluid_contents()) do held_fluid[fname] = (held_fluid[fname] or 0) + amount end -- every fluid box of the machine: crafters, boilers, engines, pumps
      end
    end
  end
  -- what the cells' own movers (inserters, belts, pipes of the job cells) have moved, cumulative, per item, split in what they delivered INTO their
  -- machines and what they took OUT (`real` = the sum: the number the counters report as `real_moves`; skill.real_split assigns nothing)
  local real, real_in, real_out = {}, {}, {}
  if (S.real_cells or 0) > 0 then
    real_in, real_out = skill.real_split(S)
    for name, n in pairs(real_in) do real[name] = n end
    for name, n in pairs(real_out) do real[name] = (real[name] or 0) + n end
  end
  local direct, direct_unmeasured = direct_scan(ents, S)
  local kinds = {}
  for _, K in ipairs(S.kinds) do kinds[K.name] = K.n end
  local res = { lua_version = EVIDENCE_VERSION, t = (game.tick - S.tick0) / 60, held = held, held_fluid = held_fluid, real = real, real_in = real_in, real_out = real_out, machines = n_m, kinds = kinds, direct = direct, direct_unmeasured = direct_unmeasured, lost_fluid = S.lost_fluid or {}, lost_blind = S.lost_blind or {}, lost_items = S.lost_items or {} }
  if S.mlog then
    local rec = { k = "evidence" }
    for k, v in pairs(res) do rec[k] = v end
    mlog.write(S, S.mlog, rec)
  end
  return res
end)
--- Write the mod's waiting log lines to the file (called by the Python side before it reads the log at the end of a game; changes nothing in the game).
bridge.register("macro_log_flush", function(req)
  local S = state()
  if S.mlog and req.final and not S.mlog.ended then -- the game ends: the last line says how many lines the log has (log format 6), so a prefix or a log with its last lines dropped is no complete log
    S.mlog.ended = true
    mlog.write(S, S.mlog, { k = "end", n = S.mlog.n })
  end
  if S.mlog then mlog.flush(S.mlog) end
  return { lines = S.mlog and S.mlog.n or 0 }
end)

--- TEST ONLY (tests and tools/ that check what happens when a real cell is lost): destroy the machine of the first standing cell.  `raise`: the engine's
--- destroy event is raised (the mod banks the cell's real moves at once, as when enemies kill it); without it the entity is just gone and the record
--- finds out later (a cell that is dead but not yet banked).
bridge.register("macro_test_kill_cell", function(req)
  local S = state()
  if not S.test_ops then error("macro_test_kill_cell is a test-only op: macro_reset must be given test_ops (scripts/play.py never does)") end
  note_op(S, "macro_test_kill_cell", { raise = req.raise and true or false })
  for _, K in ipairs(S.kinds) do
    for _, m in ipairs(K.recs) do
      if m.cell and not m.dead and m.e and m.e.valid then
        m.e.destroy({ raise_destroy = req.raise and true or false })
        return { kind = K.name, tick = game.tick }
      end
    end
  end
  return { kind = nil }
end)

--- Measured features of the logistics variant that the planner and the entities know (RawObs.idle_cause, site_dist, ore_dist,
--- water_dist, base_extent, entities_per_pack; docs/MACRO_SPEC.md section 10).  0 means "none" for a distance.
local IDLE_OF = {}
do
  local E = defines.entity_status
  for _, s in ipairs({ "item_ingredient_shortage", "fluid_ingredient_shortage", "no_ingredients", "missing_science_packs",
                       "no_input_fluid", "missing_required_fluid" }) do IDLE_OF[E[s]] = 1 end -- no ingredients
  for _, s in ipairs({ "full_output", "waiting_for_space_in_destination", "full_burnt_result_output" }) do IDLE_OF[E[s]] = 2 end -- output full
  for _, s in ipairs({ "no_power", "low_power" }) do IDLE_OF[E[s]] = 3 end -- no power
  IDLE_OF[E.no_fuel] = 4 -- no fuel
end

bridge.register("macro_logi", function(req)
  local S = state()
  refresh_plans(S)
  local P = S.P
  -- the factory: bounding box of its machines and its centre
  local x0, y0, x1, y1
  for _, K in ipairs(S.kinds) do
    for _, m in ipairs(K.recs) do
      if m.e.valid then
        local p = m.e.position
        x0, x1 = x0 and min(x0, p.x) or p.x, x1 and max(x1, p.x) or p.x
        y0, y1 = y0 and min(y0, p.y) or p.y, y1 and max(y1, p.y) or p.y
      end
    end
  end
  local cx, cy = S.origin.x + 0.5, S.origin.y + 0.5
  local extent = { 0, 0 }
  if x0 then
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    extent = { x1 - x0 + 1, y1 - y0 + 1 }
  end
  local function dist(x, y) return math.sqrt((x - cx) ^ 2 + (y - cy) ^ 2) end
  -- idle machines by cause: share of the kind's machines
  local idle, site_dist = {}, {}
  for k, K in ipairs(S.kinds) do
    local c = { 0, 0, 0, 0 }
    local n = 0
    if K.role ~= "offshore" and K.role ~= "generator" then
      for _, m in ipairs(K.recs) do
        if m.e.valid then
          n = n + 1
          local cause = IDLE_OF[m.e.status]
          if cause then c[cause] = c[cause] + 1 end
        end
      end
    end
    for j = 1, 4 do idle[#idle + 1] = n > 0 and c[j] / n or 0 end
    local cache = S.site_cache and S.site_cache[K.site_key]
    local site = cache and cache.site
    site_dist[k] = site and dist(site.pos[1], site.pos[2]) or 0
  end
  -- nearest free ore slot of each resource, nearest free well, nearest free shore tile
  local ore_dist = {}
  for r, res in ipairs(S.resources) do
    local best = 0
    if res == "crude-oil" then
      for _, w in ipairs(P.wells) do
        if not w.used and not w.bad then
          local d = dist(w.x, w.y)
          if best == 0 or d < best then best = d end
        end
      end
    else
      for _, rec in ipairs(P.ore[res] or {}) do
        if not rec.used and not (rec.dead2 and rec.dead3) then
          local bx, by = plan.block_origin(P, rec.i, rec.j)
          local d = dist(bx + 3.5, by + 3.5)
          if best == 0 or d < best then best = d end
        end
      end
    end
    ore_dist[r] = best
  end
  local water = 0
  for _, o in ipairs(P.offshore) do
    if not o.used and not o.bad then
      local d = dist(o.x + 0.5, o.y + 0.5)
      if water == 0 or d < water then water = d end
    end
  end
  local packs = 0
  for _, name in ipairs(S.science_packs or {}) do packs = packs + (S.istats.get_input_count(name) or 0) end
  return { builder_busy = { skill.busy_seconds(S) }, idle_cause = idle, site_dist = site_dist, ore_dist = ore_dist, water_dist = { water }, base_extent = extent,
           entities_per_pack = { packs > 0 and S.placed / packs or 0 } }
end)

--- The enemy side of the game (not part of the MDP's observation beyond evolution / kills /
--- losses): pollution, nests, attack groups, what was hit and lost.  With cfg.threat_log the
--- lists `groups` (attack waves when they set off) and `lost` are filled; `since_group` /
--- `since_lost` return only the entries after those indices.
bridge.register("macro_threat", function(req)
  local S = state()
  local surface, o, T = S.surface, S.origin, S.threat
  local R = req.radius or 1000
  local area = { { o.x - R, o.y - R }, { o.x + R, o.y + R } }
  local spawners = surface.find_entities_filtered{ area = area, type = "unit-spawner", force = "enemy" }
  local nearest, nearest_at
  for _, e in ipairs(spawners) do
    local d = math.sqrt((e.position.x - o.x) ^ 2 + (e.position.y - o.y) ^ 2)
    if not nearest or d < nearest then nearest, nearest_at = d, { x = e.position.x - o.x, y = e.position.y - o.y } end
  end
  local pstats = game.get_pollution_statistics(surface)
  local emitted, absorbed = 0, 0
  for _, v in pairs(pstats.input_counts) do emitted = emitted + v end
  for _, v in pairs(pstats.output_counts) do absorbed = absorbed + v end
  local groups, lost = {}, {}
  for k = (req.since_group or 0) + 1, #T.groups do groups[#groups + 1] = T.groups[k] end
  for k = (req.since_lost or 0) + 1, #T.lost do lost[#lost + 1] = T.lost[k] end
  return {
    tick = game.tick - S.tick0, evolution = game.forces.enemy.get_evolution_factor(surface),
    pollution = surface.get_total_pollution(), emitted = emitted, absorbed = absorbed,
    emitted_by = pstats.input_counts, absorbed_by = pstats.output_counts,
    kills = S.kstats.input_counts, deaths = S.kstats.output_counts, losses = S.losses, lost_by_kind = S.lost,
    poles_lost = S.poles_lost, poles_healed = S.poles_healed, broken_poles = #S.P.broken,
    spawners = #spawners, nearest_spawner = nearest, nearest_spawner_at = nearest_at,
    worms = surface.count_entities_filtered{ area = area, type = "turret", force = "enemy" },
    units = surface.count_entities_filtered{ area = area, type = "unit", force = "enemy" },
    n_groups = #T.groups, n_lost = #T.lost, groups = groups, lost = lost,
    hits = T.hits, hit_count = T.hit_count, hit_by = T.killers,
  }
end)

--- Test and debugging aid (NOT an action of the MDP): put items / fluids into the stockpile,
--- mark technologies as researched.
bridge.register("macro_cheat", function(req)
  local S = state()
  note_op(S, "macro_cheat", { items = req.items, techs = req.techs and #req.techs or 0, all_techs = req.all_techs and true or false })
  for name, count in pairs(req.items or {}) do
    if S.is_fluid[name] then
      S.fluid[name] = S.fluid[name] + count
      S.other.cheat[name] = (S.other.cheat[name] or 0) + count
    elseif count > 0 then
      S.inv.insert{ name = name, count = count }
      S.other.cheat[name] = (S.other.cheat[name] or 0) + count
    elseif count < 0 then
      local removed = S.inv.remove{ name = name, count = -count }
      S.other.cheat[name] = (S.other.cheat[name] or 0) + removed -- gross: a removal is a count of its own, never subtracted
    end
  end
  for _, t in ipairs(req.techs or {}) do
    S.force.technologies[t].researched = true
  end
  if req.all_techs then
    for _, t in ipairs(S.tech_obj) do t.researched = true end
  end
  return true
end)

--- Ore really lying in the ground (the game's own resource entities), counted over the chunks that existed at the first call (`mark`): an
--- executor-independent number for scripts/audit_trace.py (it was a /sc in play.py; a console command in the game is a line in the log).  Reads only.
bridge.register("macro_ground_ore", function(req)
  local s = game.surfaces.nauvis
  if req.mark then
    local chunks = {}
    for c in s.get_chunks() do
      if s.is_chunk_generated(c) then chunks[#chunks + 1] = { c.x, c.y } end
    end
    storage.audit_chunks = chunks
  end
  local out = { ["iron-ore"] = 0, ["copper-ore"] = 0, coal = 0, stone = 0 }
  local chunks = storage.audit_chunks or {}
  for _, c in ipairs(chunks) do
    local x, y = c[1] * 32, c[2] * 32
    for _, e in ipairs(s.find_entities_filtered{ area = { { x, y }, { x + 32, y + 32 } }, type = "resource" }) do
      local p = e.position
      if out[e.name] and p.x >= x and p.x < x + 32 and p.y >= y and p.y < y + 32 then out[e.name] = out[e.name] + e.amount end
    end
  end
  out.chunks = #chunks
  local n = 0
  for c in s.get_chunks() do
    if s.is_chunk_generated(c) then n = n + 1 end
  end
  out.chunks_now = n
  return out
end)

--- The world picture of `play.py --render` (the /sc that used to do this is a console command, which the mod's log records and `audit_modlog` refuses).  Reads only,
--- writes nothing to the log (fifth review: a render game must not be refused by the log).
bridge.register("macro_world_dump", function(req)
  local R = tonumber(req.radius) or 600
  local s = game.surfaces.nauvis
  local f = game.forces.player
  local c = f.get_spawn_position(s)
  local area = { { c.x - R, c.y - R }, { c.x + R, c.y + R } }
  local out = { center = { c.x, c.y }, radius = R, tick = game.tick, entities = {}, res = {}, wells = {}, water = {}, trees = {} }
  for _, e in ipairs(s.find_entities_filtered{ area = area, force = f }) do
    if e.type ~= "character" then
      local b = e.bounding_box
      out.entities[#out.entities + 1] = { e.name, e.type, b.left_top.x, b.left_top.y, b.right_bottom.x, b.right_bottom.y }
    end
  end
  local CELL = 4
  for _, name in ipairs({ "iron-ore", "copper-ore", "coal", "stone" }) do
    local cells, list = {}, {}
    for _, e in ipairs(s.find_entities_filtered{ area = area, type = "resource", name = name }) do
      local k = math.floor(e.position.x / CELL) .. "," .. math.floor(e.position.y / CELL)
      if not cells[k] then cells[k] = true; list[#list + 1] = { math.floor(e.position.x / CELL) * CELL, math.floor(e.position.y / CELL) * CELL } end
    end
    out.res[name] = list
  end
  for _, e in ipairs(s.find_entities_filtered{ area = area, type = "resource", name = "crude-oil" }) do
    out.wells[#out.wells + 1] = { e.position.x, e.position.y }
  end
  local seen = {}
  for _, t in ipairs(s.find_tiles_filtered{ area = area, collision_mask = "water_tile" }) do
    local k = math.floor(t.position.x / CELL) .. "," .. math.floor(t.position.y / CELL)
    if not seen[k] then seen[k] = true; out.water[#out.water + 1] = { math.floor(t.position.x / CELL) * CELL, math.floor(t.position.y / CELL) * CELL } end
  end
  out.cell = CELL
  out.nests = {}
  for _, e in ipairs(s.find_entities_filtered{ area = area, force = "enemy", type = { "unit-spawner", "turret" } }) do
    out.nests[#out.nests + 1] = { e.position.x, e.position.y }
  end
  out.enemy_units = s.count_entities_filtered{ area = area, force = "enemy", type = "unit" }
  return out
end)

--- Time one run of the logistics daemon (for the benchmark script): prints the game's
--- profiler string, e.g. "Duration: 0.123ms".
bridge.register("macro_profile", function(req)
  local S = state()
  note_op(S, "macro_profile", { n = req.n })
  local n = req.n or 20
  local p = helpers.create_profiler()
  for _ = 1, n do logistics.run(S) end
  p.stop()
  p.divide(n)
  local p2 = helpers.create_profiler()
  for _ = 1, n do
    S.plan_version = -1
    observe(S)
  end
  p2.stop()
  p2.divide(n)
  local p3 = helpers.create_profiler()
  for _ = 1, n do observe(S) end
  p3.stop()
  p3.divide(n)
  rcon.print({ "", "daemon ", p, " | obs+replan ", p2, " | obs ", p3, "\n" })
  return { machines = #S.mach }
end)

return macro
