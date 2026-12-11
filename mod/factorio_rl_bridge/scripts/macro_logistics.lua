-- Virtual logistics of the macro executor: the one rule of the game that is abstracted.
--
-- Every `period` ticks the daemon moves items and fluids between the *stockpile* (the
-- inventory of the agent's character plus a table of fluid amounts) and the machines the
-- agent has built, instead of belts, inserters and pipes:
--
--   * products leave a machine while the stockpile holds less than the item's cap
--     (docs/MACRO_SPEC.md section 3); above the cap they stay inside and the machine is no
--     longer fed, so it stalls like any machine whose output is blocked (a recipe with
--     several products stalls when any of them is blocked),
--   * ingredients are topped up to a small buffer (what the machine can use until the next
--     run, at least one craft) and only in whole crafts, so scarce items are not parked in
--     machines that cannot use them; machines are served in rotating order,
--   * burner machines get the first fuel of the priority list that is in stock,
--   * mining drills drop into their chest (limited to one stack), which is emptied here;
--     a drill that has emptied the ore under it is moved to the next free slot of its resource
--     or, if there is none, picked up into the stockpile,
--   * boilers get water, their steam goes to the steam engines,
--   * every offshore pump adds its pumping speed in water to the stockpile,
--   * labs get the science packs of the current research, the silo its rocket-part
--     ingredients until the rocket is complete.
--
-- Everything else (crafting, burning fuel, mining, power, research, the rocket) is done by
-- the game engine itself.
local logistics = {}

local floor, ceil, max, min = math.floor, math.ceil, math.max, math.min
local BUILDING_ROCKET = defines.rocket_silo_status.building_rocket
local NO_MINABLE = defines.entity_status.no_minable_resources

-- ------------------------------------------------------------------ counters
-- Every move the daemon (or any other script) makes of an item or fluid between the stockpile and an entity is counted
-- in the flow scope it belongs to (docs/LOGI_EVAL.md section 5.1): `S.mv[scope].inserted[item]` is what went INTO an
-- entity (a consumer, a fuel slot, a turret, a boiler), `.removed[item]` what came OUT of one (a producer, a drill chest,
-- a pump).  Pure bookkeeping: nothing here reads randomness or changes a game decision.
logistics.SCOPES = { "ingredients", "products", "drill_output", "fuel", "boiler_water", "steam", "lab_packs", "silo_parts",
                     "ammunition", "repairs", "depot_hauling" }

function logistics.new_counters()
  local mv = {}
  for _, s in ipairs(logistics.SCOPES) do mv[s] = { inserted = {}, removed = {} } end
  return mv
end

--- Count `n` of `item` moved in `scope`; side is "inserted" or "removed".
local function count(S, scope, side, item, n)
  if n > 0 then
    local t = S.mv[scope][side]
    t[item] = (t[item] or 0) + n
  end
end
logistics.count = count

-- Set by scripts/macro.lua (they need the placement planner):
logistics.relocate = nil -- function(S, machine), called for a drill without ore
logistics.lost = nil -- function(S, machine), called for a machine whose entity is gone

local function pick_fuel(S, stock)
  for _, f in ipairs(S.fuel_priority) do
    if (stock[f] or 0) >= 1 then return f end
  end
  return nil
end

--- Keep a burner's fuel slot from running empty.
local function refuel(S, m, stock, inv)
  if not m.fuel.is_empty() then return end
  local f = pick_fuel(S, stock)
  if not f then return end
  local n = min(m.fuel_n[f] or 1, stock[f])
  local ins = m.fuel.insert{ name = f, count = n }
  if ins > 0 then
    inv.remove{ name = f, count = ins }
    stock[f] = stock[f] - ins
    count(S, "fuel", "inserted", f, ins)
  end
end

--- Is some product of the machine at its stock cap?  The one rule of a blocked machine: ``collect`` (a flat machine) and ``serve_cell`` (a job cell) read it, and a
--- machine that is blocked is not fed (a recipe with several products stalls when any of them is blocked).
local function products_blocked(m, stock, fluid, cap)
  if m.prod_items then
    for _, p in ipairs(m.prod_items) do
      if (stock[p] or 0) >= cap[p] then return true end
    end
  end
  if m.prod_fluids then
    for _, pf in ipairs(m.prod_fluids) do
      if fluid[pf[1]] >= cap[pf[1]] then return true end
    end
  end
  return false
end

--- Move finished products to the stockpile.  -> true when some product is blocked by its cap.
local function collect(S, m, stock, fluid, inv, cap)
  local blocked = products_blocked(m, stock, fluid, cap)
  local e = m.e
  if m.prod_items then
    local out = m.out
    for _, p in ipairs(m.prod_items) do
      if (stock[p] or 0) < cap[p] then
        local n = out.get_item_count(p)
        if n > 0 then
          local ins = inv.insert{ name = p, count = n }
          if ins > 0 then
            out.remove{ name = p, count = ins }
            stock[p] = (stock[p] or 0) + ins
            m.moved = m.moved + ins
            count(S, "products", "removed", p, ins)
          end
        end
      end
    end
  end
  if m.prod_fluids then
    for _, pf in ipairs(m.prod_fluids) do
      local p = pf[1]
      if fluid[p] < cap[p] then
        local r = e.remove_fluid(pf[2], 1e9)
        if r then
          fluid[p] = fluid[p] + r.amount
          m.moved = m.moved + r.amount
          count(S, "products", "removed", p, r.amount)
        end
      end
    end
  end
  return blocked
end

--- A cell built by a job (macro_skill.lua) has its machine fed and emptied by real inserters.  The daemon serves only the DEPOT
--- chests: it fills the input chest with the recipe's ingredients and empties the output chest into the stockpile (depot_hauling),
--- and it still fuels a burner machine (fuel).  The machine's own ingredients and products are not touched.
local function cell_ok(m)
  for _, part in ipairs(m.cell.parts) do
    if not part.valid then return false end
  end
  return m.cell.depot == nil or m.cell.depot.valid
end

--- The valid input chests of a cell (macro_builder.lua attach: one per input inserter; a cell of the skill or with one chest: c.in_inv), or nil.
local function cell_chests(c)
  if c.ins and #c.ins > 1 then
    local out = {}
    for _, ch in ipairs(c.ins) do if ch.valid then out[#out + 1] = ch end end
    if #out > 0 then return out end
  end
  if c.in_inv and c.in_inv.valid then return { c.in_inv } end
  return nil
end

local function serve_cell(S, m, stock, fluid, inv, cap)
  local c = m.cell
  -- as ``collect``: a cell whose product is at its cap is not fed (its own output chest is not stock).  Not while its job runs (``c.job``, cleared when the job
  -- ends, after the measurement window): a cell built over the cap must make something in that window, or the job reads partial (flow 0) where it is connected
  local blocked = c.job == nil and products_blocked(m, stock, fluid, cap)
  for _, out_inv in ipairs(c.outs) do -- every chest the skill placed: whatever lies in it goes into the stockpile
    if out_inv.valid then
      for _, p in ipairs(m.prod_items or {}) do
        if (stock[p] or 0) < cap[p] then
          local n = out_inv.get_item_count(p)
          if n > 0 then
            local ins = inv.insert{ name = p, count = n }
            if ins > 0 then
              out_inv.remove{ name = p, count = ins }
              stock[p] = (stock[p] or 0) + ins
              m.moved = m.moved + ins
              count(S, "depot_hauling", "removed", p, ins)
            end
          end
        end
      end
    end
  end
  if m.fuel then refuel(S, m, stock, inv) end
  local chests = not blocked and cell_chests(c)
  if chests then
    local k = #chests
    for _, g in ipairs(m.ing) do
      for _, ch in ipairs(chests) do -- each chest topped up to its part of the buffer (one chest: the whole buffer, as before)
        local need = ceil(4 * m.cyc * g[2] / k - ch.get_item_count(g[1]) - 1e-9)
        if need > 0 then
          local n = min(need, stock[g[1]] or 0)
          if n > 0 then
            local ins = ch.insert{ name = g[1], count = n }
            if ins > 0 then
              inv.remove{ name = g[1], count = ins }
              stock[g[1]] = stock[g[1]] - ins
              count(S, "depot_hauling", "inserted", g[1], ins)
            end
          end
        end
      end
    end
  end
end

--- Top the ingredient buffer up to `cycles` whole crafts (never a partial craft).
local function feed(S, m, stock, fluid, inv, cycles)
  local e, ing = m.e, m.ing
  local n = #ing
  if n == 0 then return end
  local inp = m.inp
  local have = m.have
  local scope = m.role == "lab" and "lab_packs" or m.role == "silo" and "silo_parts" or "ingredients"
  for k = 1, n do
    local g = ing[k]
    local h, avail
    if g[3] then
      h = e.get_fluid_count(g[1])
      avail = h + fluid[g[1]]
    else
      h = inp.get_item_count(g[1])
      avail = h + (stock[g[1]] or 0)
    end
    have[k] = h
    local c = floor(avail / g[2] + 1e-9)
    if c < cycles then cycles = c end
  end
  if cycles < 1 then return end
  for k = 1, n do
    local g = ing[k]
    local need = cycles * g[2] - have[k]
    if need > 1e-9 then
      if g[3] then
        local ins = e.insert_fluid{ name = g[1], amount = min(need, fluid[g[1]]) }
        fluid[g[1]] = max(0, fluid[g[1]] - ins)
        count(S, scope, "inserted", g[1], ins)
      else
        need = ceil(need - 1e-9)
        local ins = inp.insert{ name = g[1], count = need }
        if ins > 0 then
          inv.remove{ name = g[1], count = ins }
          stock[g[1]] = stock[g[1]] - ins
          count(S, scope, "inserted", g[1], ins)
        end
      end
    end
  end
end

-- ------------------------------------------------------------------ book-keeping
-- The agent's body is a character without a player.  The engine runs its crafting queue
-- normally and counts the ingredients of every finished craft as consumed, but (unlike for
-- a player) it neither counts the products in the force's production statistics nor lets
-- them complete "craft-item" trigger technologies.  The executor adds those two things:

local function product_amount(p)
  return (p.amount or ((p.amount_min + p.amount_max) / 2)) * (p.probability or 1)
end

--- Count the products of the hand crafts (intermediates included) that finished since the
--- last call.
function logistics.sync_crafts(S)
  local now = {}
  for _, it in ipairs(S.char.crafting_queue or {}) do now[it.recipe] = (now[it.recipe] or 0) + it.count end
  for recipe, pending in pairs(S.hq) do
    local done = pending - (now[recipe] or 0)
    if done > 0 then
      for _, p in ipairs(prototypes.recipe[recipe].products) do
        if p.type == "item" then S.istats.on_flow(p.name, product_amount(p) * done) end
      end
    end
  end
  S.hq = now
end

--- Trigger technologies as docs/MACRO_SPEC.md defines them: done once the prerequisites
--- are researched and enough of the trigger item has been produced.
function logistics.check_triggers(S)
  local open = false
  for _, tr in ipairs(S.triggers) do
    local tech = tr.tech
    if not tech.researched then
      local ready = true
      for _, p in ipairs(tr.prereqs) do
        if not p.researched then ready = false; break end
      end
      if ready then
        local made = tr.fluid and S.fstats.get_input_count(tr.item) or S.istats.get_input_count(tr.item)
        if made >= tr.count then tech.researched = true else open = true end
      else
        open = true
      end
    end
  end
  S.triggers_open = open
end

--- What the labs are fed: the science packs of the current research (looked up when the research changes).
local function lab_ingredients(S)
  local cur = S.force.current_research
  local cur_name = cur and cur.name or false
  if cur_name ~= S.lab_tech then
    S.lab_tech = cur_name
    local ing = {}
    if cur then
      for _, p in ipairs(cur.research_unit_ingredients) do ing[#ing + 1] = { p.name, p.amount, false } end
    end
    S.lab_ing = ing
  end
  return S.lab_ing
end

--- Research switching (do_research in scripts/macro.lua): the research has just been replaced, and every
--- lab gets the packs of the new one now instead of on its next turn.  A turn comes every fourth run and a
--- RESEARCH lasts one run, so decisions that go back and forth between two technologies would otherwise
--- show each lab the same technology on every turn of its own: half of the labs would never be given the
--- packs the other technology needs, for as long as the pattern lasts.
function logistics.feed_labs(S)
  local inv = S.inv
  if not (inv and inv.valid) then return end
  local lab_ing = lab_ingredients(S)
  if #lab_ing == 0 then return end
  local stock, fluid = {}, S.fluid
  for _, st in ipairs(inv.get_contents()) do stock[st.name] = (stock[st.name] or 0) + st.count end
  for _, m in ipairs(S.mach) do
    if m.role == "lab" and not m.dead and m.e.valid and not m.cell then -- (a lab cell's chest is filled on its own turn, logistics.run)
      m.ing = lab_ing
      feed(S, m, stock, fluid, inv, 3)
    end
  end
end

--- One run of the daemon.
-- ------------------------------------------------------------------ the cell probe (diagnostic, read-only; docs/EXECUTOR.md 15.12)
-- cfg.probe_cells = { kind name, ... }: at the start of every run, before anything is served, each machine of those kinds (cells and flat ones) is
-- sampled: the machine's status, its inserters' statuses (input: dropping into the machine; output: picking from it), what its depot chest (a cell)
-- or its input slots (flat) hold of each ingredient, the free stock of it, the machine's ask and entitlement (fair shares), and its product's
-- stock against the cap.  Each game minute one line per machine goes to script-output/probe_cells.jsonl with the minute's sums; the crafts come from
-- products_finished.  Nothing in the game is changed.
local PROBE_FILE = "probe_cells.jsonl"
local probe_status

local function probe_line(S, m, a, t1)
  local K = S.kinds[m.k]
  local out = { t0 = a.t0 / 60, t1 = t1 / 60, unit = a.unit, kind = K.name, cell = a.cell, n = a.n, crafts = m.e.products_finished - a.fin0,
                full_rate = K.rate, every = m.every, cyc = m.cyc, served = a.served, ms = a.ms, ii = a.ii, io = a.io, ing = {}, prod = a.prod,
                bonus = game.forces.player.inserter_stack_size_bonus, n_in = a.n_in, n_out = a.n_out, n_chests = a.n_chests }
  for x, g in pairs(a.ing) do
    out.ing[x] = { per_craft = g.per_craft, hold_mean = g.hold / a.n, hold_min = g.hold_min, short = g.short, inside_mean = g.inside / a.n,
                   free_mean = g.free / a.n, free_min = g.free_min }
  end
  helpers.write_file(PROBE_FILE, helpers.table_to_json(out) .. "\n", true)
end

function logistics.probe(S, stock)
  local want = S.cfg.probe_cells
  if type(want) ~= "table" then return end
  local P = S.probe
  if not P then
    if not probe_status then
      probe_status = {}
      for name, v in pairs(defines.entity_status) do probe_status[v] = name end
    end
    local kinds = {}
    for _, name in ipairs(want) do kinds[name] = true end
    P = { kinds = kinds, t0 = game.tick, acc = {} }
    S.probe = P
    helpers.write_file(PROBE_FILE, helpers.table_to_json({ probe = 1, kinds = want, period = S.period }) .. "\n", false)
  end
  local now = game.tick
  if now - P.t0 >= 3600 then -- a game minute: one line per machine, then start again
    for _, m in ipairs(S.mach) do
      local a = m.e.valid and P.acc[m.e.unit_number]
      if a and a.n > 0 then probe_line(S, m, a, now) end
    end
    P.acc, P.t0 = {}, now
  end
  local function bump(t, k) t[k] = (t[k] or 0) + 1 end
  for _, m in ipairs(S.mach) do
    local K = S.kinds[m.k]
    if not m.dead and m.e.valid and K and P.kinds[K.name] and m.ing then
      local u = m.e.unit_number
      local a = P.acc[u]
      if not a then
        a = { t0 = now, unit = u, cell = m.cell ~= nil, n = 0, fin0 = m.e.products_finished, served = 0, ms = {}, ii = {}, io = {}, ing = {},
              prod = { stock_frac_max = 0, capped = 0, out_chest_max = 0 }, n_in = 0, n_out = 0 }
        P.acc[u] = a
      end
      a.n = a.n + 1
      if (S.runs + m.phase) % m.every == 0 then a.served = a.served + 1 end
      bump(a.ms, probe_status[m.e.status] or "?")
      if m.cell then
        local nin, nout = 0, 0
        for _, part in ipairs(m.cell.parts) do
          if part.valid and part.type == "inserter" then
            if part.drop_target == m.e then nin = nin + 1; bump(a.ii, probe_status[part.status] or "?")
            elseif part.pickup_target == m.e then nout = nout + 1; bump(a.io, probe_status[part.status] or "?") end
          end
        end
        a.n_in, a.n_out = nin, nout
      end
      local chests = m.cell and cell_chests(m.cell)
      a.n_chests = chests and #chests or 0
      for _, g in ipairs(m.ing) do
        local x, per = g[1], g[2]
        if not g[3] then
          local r = a.ing[x]
          if not r then r = { per_craft = per, hold = 0, hold_min = 1e9, short = 0, inside = 0, free = 0, free_min = 1e9 }; a.ing[x] = r end
          local h = 0
          for _, ch in ipairs(chests or {}) do h = h + ch.get_item_count(x) end
          local inside = m.inp and m.inp.valid and m.inp.get_item_count(x) or 0
          r.hold, r.hold_min = r.hold + h, math.min(r.hold_min, h)
          if (chests and h or inside) < per then r.short = r.short + 1 end
          r.inside = r.inside + inside
          local f = stock[x] or 0
          r.free, r.free_min = r.free + f, math.min(r.free_min, f)
        end
      end
      for _, p in ipairs(m.prod_items or {}) do
        local c = S.cap[p]
        if c and c > 0 then
          local fr = (stock[p] or 0) / c
          if fr > a.prod.stock_frac_max then a.prod.stock_frac_max = fr end
          if fr >= 1 then a.prod.capped = a.prod.capped + 1 end
        end
        if m.cell then
          for _, oi in ipairs(m.cell.outs) do
            if oi.valid then a.prod.out_chest_max = math.max(a.prod.out_chest_max, oi.get_item_count(p)) end
          end
        end
      end
    end
  end
end

function logistics.run(S)
  local inv = S.inv
  if not (inv and inv.valid) then return end
  if next(S.hq) then logistics.sync_crafts(S) end
  if S.triggers_open then logistics.check_triggers(S) end
  local stock, fluid, cap = {}, S.fluid, S.cap
  for _, st in ipairs(inv.get_contents()) do stock[st.name] = (stock[st.name] or 0) + st.count end
  local machines = S.mach
  local n = #machines
  local dt = S.period / 60
  if S.cfg.probe_cells then logistics.probe(S, stock) end -- diagnostic, read-only (cfg.probe_cells)

  -- water from offshore pumps
  if S.n_offshore > 0 then
    local room = cap.water - fluid.water
    if room > 0 then
      local add = min(room, S.n_offshore * S.pump_per_s * dt)
      fluid.water = fluid.water + add
      S.fstats.on_flow("water", add)
      count(S, "boiler_water", "removed", "water", add)
    end
  end

  -- the current research decides what labs are fed
  local lab_ing = lab_ingredients(S)

  local run = S.runs
  local start = S.rot % max(n, 1)
  S.rot = S.rot + 17
  for k = 1, n do
    local m = machines[(start + k - 1) % n + 1]
    local role = m.role
    if m.dead or (run + m.phase) % m.every ~= 0 then
      -- not this machine's turn (slow machines are served every 2nd or 4th run)
    elseif not m.e.valid or (m.chest_entity and not m.chest_entity.valid) or (m.cell and not cell_ok(m)) then
      logistics.lost(S, m) -- destroyed without the executor having been told
    elseif role == "crafter" and m.cell then
      serve_cell(S, m, stock, fluid, inv, cap)
    elseif role == "crafter" then
      local blocked = collect(S, m, stock, fluid, inv, cap)
      if m.fuel then refuel(S, m, stock, inv) end
      if not blocked then feed(S, m, stock, fluid, inv, m.cyc) end
    elseif role == "miner" then
      local chest = m.chest
      if not chest.is_empty() then
        for _, st in ipairs(chest.get_contents()) do
          local p = st.name
          local c = cap[p]
          if c and (stock[p] or 0) < c then
            local ins = inv.insert{ name = p, count = st.count }
            if ins > 0 then
              chest.remove{ name = p, count = ins }
              stock[p] = (stock[p] or 0) + ins
              m.moved = m.moved + ins
              count(S, "drill_output", "removed", p, ins)
            end
          end
        end
      end
      if m.fuel then refuel(S, m, stock, inv) end
      -- the ore under the drill is gone: the executor moves it to a fresh slot or picks it up
      if m.e.status == NO_MINABLE and logistics.relocate then logistics.relocate(S, m) end
    elseif role == "lab" and m.cell then
      -- a lab cell (the real builder under MacroSpec(builder_kinds=True)): its inserter feeds the lab; the daemon fills the depot chest with the packs of
      -- the running research (three units' worth per refill, the `cycles` the daemon gives a lab it feeds itself) and touches nothing else
      if #lab_ing > 0 then
        m.ing, m.cyc = lab_ing, 3
        serve_cell(S, m, stock, fluid, inv, cap)
      end
    elseif role == "lab" then
      if #lab_ing > 0 then
        m.ing = lab_ing
        feed(S, m, stock, fluid, inv, 3)
      end
    elseif role == "boiler" then
      refuel(S, m, stock, inv)
      local e = m.e
      local w = e.get_fluid_count("water")
      if w < 100 and fluid.water > 0 then
        local ins = e.insert_fluid{ name = "water", amount = min(200 - w, fluid.water) }
        fluid.water = max(0, fluid.water - ins)
        count(S, "boiler_water", "inserted", "water", ins)
      end
    elseif role == "pumpjack" then
      for _, pf in ipairs(m.prod_fluids) do
        local p = pf[1]
        if fluid[p] < cap[p] then
          local r = m.e.remove_fluid(pf[2], 1e9)
          if r then
            fluid[p] = fluid[p] + r.amount
            m.moved = m.moved + r.amount
            count(S, "drill_output", "removed", p, r.amount)
          end
        end
      end
    elseif role == "turret" then
      local e = m.e
      if m.ammo then
        -- keep the gun loaded with the best ammunition the stockpile has (a slot holds one type)
        local slot = m.ammo[1]
        local cur = slot.valid_for_read and slot.name or nil
        local best
        for _, a in ipairs(S.ammo_priority) do
          if (stock[a] or 0) >= 1 then best = a; break end
        end
        if cur and best and best ~= cur and S.ammo_rank[best] < S.ammo_rank[cur] then
          local back = inv.insert(slot) -- better magazines have arrived: the old ones go back
          if back > 0 then
            count(S, "ammunition", "removed", cur, back)
            stock[cur] = (stock[cur] or 0) + back
            if back >= slot.count then slot.clear() else slot.count = slot.count - back end
          end
          cur = slot.valid_for_read and slot.name or nil
        end
        local want = cur or best
        if want and (stock[want] or 0) >= 1 then
          local have = cur and slot.count or 0
          if have < S.cfg.turret_magazines / 2 then
            local ins = m.ammo.insert{ name = want, count = min(S.cfg.turret_magazines - have, stock[want]) }
            if ins > 0 then
              inv.remove{ name = want, count = ins }
              stock[want] = stock[want] - ins
              count(S, "ammunition", "inserted", want, ins)
            end
          end
        end
      else
        -- flamethrower turret: fluid from the fluid stockpile (it keeps the fluid it holds)
        local have = e.get_fluid_count()
        if have < 50 then
          local f = have > 0 and e.get_fluid(1) or nil
          local name = f and f.name
          if not name then
            for _, cand in ipairs(S.turret_fluids) do
              if (fluid[cand] or 0) >= 1 then name = cand; break end
            end
          end
          if name and (fluid[name] or 0) > 0 then
            local ins = e.insert_fluid{ name = name, amount = min(100 - have, fluid[name]) }
            fluid[name] = max(0, fluid[name] - ins)
            count(S, "ammunition", "inserted", name, ins)
          end
        end
      end
    elseif role == "silo" then
      if not S.rocket_done then
        local e = m.e
        if e.rocket_silo_status ~= BUILDING_ROCKET then
          S.rocket_done = true -- all parts made: the silo is assembling / holding the rocket
        else
          -- never feed more than the rocket still needs
          local left = S.rocket_parts_required - e.rocket_parts - (e.is_crafting() and 1 or 0)
          if left > 0 then feed(S, m, stock, fluid, inv, min(m.cyc, left)) end
        end
      end
    end
  end

  -- steam: from the boilers to the engines that have room (an engine holds 400 ticks of steam)
  local engines, boilers = S.engines, S.boilers
  if #engines > 0 and #boilers > 0 and run % 2 == 0 then
    local bi, nb = 1, #boilers
    local estart = S.rot % #engines
    for k = 1, #engines do
      local g = engines[(estart + k - 1) % #engines + 1]
      local e = g.e
      local room = e.valid and g.vol - e.get_fluid_count() or 0
      while room > 1 and bi <= nb do
        local b = boilers[bi]
        local asked = room
        local r = b.e.valid and b.e.remove_fluid(b.steam_box, asked)
        if r and r.amount > 0 then
          local got = e.insert_fluid(r)
          room = room - got
          count(S, "steam", "removed", r.name, r.amount)
          count(S, "steam", "inserted", r.name, got)
          if r.amount < asked - 1e-6 then bi = bi + 1 end -- this boiler is drained
        else
          bi = bi + 1
        end
      end
      if bi > nb then break end
    end
  end
  -- repairs: every damaged building regains health at the rate of one repair, paid for with
  -- repair packs from the stockpile (one pack = the game's durability x speed); turrets first
  if S.repair_item and next(S.damaged) then
    local packs = stock[S.repair_item] or 0
    local credit, used = S.repair_credit, 0
    local per = S.cfg.repair_hp_per_s * dt
    for pass = 1, 2 do
      for unit, e in pairs(S.damaged) do
        if not e.valid then
          S.damaged[unit] = nil
        else
          local turret = e.type == "ammo-turret" or e.type == "fluid-turret"
          if turret == (pass == 1) then
            local missing = e.max_health - e.health
            if missing <= 0 then
              S.damaged[unit] = nil
            else
              local heal = min(missing, per)
              while credit < heal and packs > 0 do
                packs, used, credit = packs - 1, used + 1, credit + S.repair_hp
              end
              heal = min(heal, credit)
              if heal > 0 then
                e.health = e.health + heal
                credit = credit - heal
              end
            end
          end
        end
      end
    end
    S.repair_credit = credit
    if used > 0 then
      inv.remove{ name = S.repair_item, count = used }
      S.istats.on_flow(S.repair_item, -used)
      count(S, "repairs", "inserted", S.repair_item, used)
      S.repairs_used = S.repairs_used + used
    end
  end

  if S.compact then -- drills were picked up: drop their records
    local keep = {}
    for _, m in ipairs(machines) do
      if not m.dead then keep[#keep + 1] = m end
    end
    S.mach = keep
    S.compact = false
  end
  S.runs = S.runs + 1
end

return logistics
