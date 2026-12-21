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
--     machines that cannot use them; machines are served in rotating order (with cfg.fair_share an ingredient that is short is
--     shared in proportion to what each machine draws at full speed, part of a craft at a time: fair_feed),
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

-- ------------------------------------------------------------------ the hand window
-- cfg.hand_window > 0 (seconds): what came into the stockpile from a machine, a drill chest or a depot within the last hand_window
-- seconds is held back from the machines' ingredients (feed, a depot's input chest); hand crafts and builds may take it first.  The
-- simulator's machines see a product one sub-step (SimConfig.substep_seconds, 5 s) after it is made, so at every decision its stock
-- holds about that much of every flow; without the window the daemon hands a product on within its run (half a second), and a hand
-- craft that needs a whole set of a scarce item (ten plates for a drill) waits for as long as machines draw on it (issue 62).
-- Fuel, boiler water, ammunition and repairs are not held back.
local function held(S, item)
  local H = S.hold
  return H and H.held[item] or 0
end

local function hold(S, item, n)
  local H = S.hold
  if H then
    local slot = H.ring[H.pos]
    slot[item] = (slot[item] or 0) + n
    H.held[item] = (H.held[item] or 0) + n
  end
end

--- What of `item` the machines may take: the stock less what is held back.
local function free(S, stock, item)
  return max(0, (stock[item] or 0) - held(S, item))
end

--- A run starts: the oldest slot of the window is released.
local function age_hold(S)
  local w = S.cfg.hand_window or 0
  if w <= 0 then return end
  local H = S.hold
  if not H then
    local k = max(1, floor(w * 60 / S.period + 0.5)) -- runs per window
    H = { ring = {}, pos = 1, held = {}, k = k }
    for i = 1, k do H.ring[i] = {} end
    S.hold = H
    return
  end
  H.pos = H.pos % H.k + 1
  for item, n in pairs(H.ring[H.pos]) do
    local left = H.held[item] - n
    H.held[item] = left > 1e-6 and left or nil
  end
  H.ring[H.pos] = {}
end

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
            hold(S, p, ins)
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

local function serve_cell(S, m, stock, fluid, inv, cap, due)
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
              hold(S, p, ins)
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
  if chests and due then
    due[#due + 1] = { m = m, chest = c.in_inv, chests = #chests > 1 and chests or nil } -- cfg.fair_share: filled with the others' shares (fair_feed)
  elseif chests then
    for _, g in ipairs(m.ing) do
      local need = ceil(4 * m.cyc * g[2] - c.in_inv.get_item_count(g[1]) - 1e-9)
      if need > 0 then
        local n = min(need, free(S, stock, g[1]))
        if n > 0 then
          local ins = c.in_inv.insert{ name = g[1], count = n }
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
      avail = h + free(S, stock, g[1])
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

-- ------------------------------------------------------------------ fair shares
-- With cfg.fair_share an ingredient that the free stock cannot give every machine that asks for it is shared in proportion to
-- what each draws at full speed, as the simulator rations it (FactorySim._substep).  Without it a machine takes whole crafts on its turn while
-- they last, so one whose craft is large starves next to many small ones: one sulfur plant (30 petroleum gas a craft) beside
-- three plastic plants (20 a craft) under one refinery got no gas for 1.4 game hours (issue 62).
--
-- A machine measures its ask on its turn (`m.ask[item]`: whole crafts up to its buffer, a depot chest its level, less what it
-- holds), and the ask stands until its next turn.  An ingredient is short when the free stock is less than all the asks together.
-- Then, in every run, each machine that asks for it gains an ENTITLEMENT (`m.ent[item]`, up to one ask): the part of the stock not
-- yet claimed by entitlements, in proportion to the WEIGHTS of the askers, and what a machine at its ask cannot take goes to the
-- others (water-filling: the machines get all of a short item, as in the simulator).  A machine's weight is what it draws of the
-- item per second at full speed (its kind's rate times the amount a craft takes), as the simulator shares a short item in proportion
-- to `want @ A_in`; a lab's weight is its ask (packs go to labs alone, all alike).  Weighting by the asks instead favours the slow
-- machines, since a buffer is at least one craft: a red-pack assembler (0.1 gear/s) asks one gear per service every 2 s, an inserter
-- assembler (1 gear/s) two every 1 s, so a gear shortage went 64 % to the red packs against 26 % in the simulator, and the real game
-- banked red packs where the simulator banked green ones (issue 62).  On its turn the machine is given what it is entitled to, in
-- whole items and whole units of fluid (at least one while the entitlement is positive), even if that is not yet a whole craft, as
-- an inserter or a pipe would fill it, and the entitlement goes down by what it got.  Its plentiful ingredients still come in whole
-- crafts only.
-- Since every machine that asks gains, served this run or not, the machines that share a producer's turn (`m.every`: every 1st,
-- 2nd or 4th run) do not get every fresh product first; and since nothing is set aside, what is not handed out stays in the stock
-- for the hand.  An entitlement is dropped when its ingredient is no longer short, with a stale ask (output full, no research) and
-- with the machine.  The machines due in a run are fed after every product of the run has been collected.

--- Queue a machine for this run's feeding, `n` crafts (serve_cell queues a cell's depot input chest as `chest`).
local function due_add(due, m, n) due[#due + 1] = { m = m, n = n } end

local function fair_feed(S, due, stock, fluid, inv)
  local is_fluid, runs = S.is_fluid, S.runs
  local function pool(x) return is_fluid[x] and fluid[x] or free(S, stock, x) end
  -- (1) the machines due measure what they ask for
  for _, d in ipairs(due) do
    local m = d.m
    local ask, have = {}, {}
    for k, g in ipairs(m.ing) do
      local x = g[1]
      local h, want
      if d.chests then -- a cell with several input chests: the sum of what each lacks of its part of the buffer
        h, want = 0, 0
        for _, ch in ipairs(d.chests) do
          local hc = ch.get_item_count(x)
          h = h + hc
          want = want + max(0, ceil(4 * m.cyc * g[2] / #d.chests - hc - 1e-9))
        end
      else
        if d.chest then h = d.chest.get_item_count(x)
        elseif g[3] then h = m.e.get_fluid_count(x)
        else h = m.inp.get_item_count(x) end
        want = d.chest and ceil(4 * m.cyc * g[2] - h - 1e-9) or d.n * g[2] - h
      end
      have[k] = h
      if want > 1e-9 then ask[x] = want end
    end
    d.have = have
    m.ask, m.ask_run = ask, runs
  end
  -- the weight of machine `m` for item `x`: per second at full speed (a lab, or an item its kind does not list: its ask)
  local function weight(m, x, want)
    if m.role == "lab" then return want end
    local K = S.kinds[m.k]
    local a = K and K.ing[x]
    return (a and K.rate > 0) and K.rate * a or want
  end
  -- (2) the asks of every machine, served this run or not, who asks for what, and the entitlements not yet handed out
  local D, askers, claimed = {}, {}, {}
  for _, m in ipairs(S.mach) do
    if m.ask and not m.dead and runs - m.ask_run < m.every then
      for x, want in pairs(m.ask) do
        D[x] = (D[x] or 0) + want
        local list = askers[x]
        if not list then list = {}; askers[x] = list end
        list[#list + 1] = m
      end
      if m.ent then
        for x, e in pairs(m.ent) do if e > 0 then claimed[x] = (claimed[x] or 0) + e end end
      end
    else
      m.ent = nil -- gone, or no longer asking
    end
  end
  -- (3) every short ingredient: the stock not yet claimed goes to its askers in proportion to their weights, none past one ask, and
  -- what a machine at its ask cannot take goes to the others (water-filling), so that the machines get all of it, as in the
  -- simulator, and the hand only what the window holds back
  local share = {}
  for x, dem in pairs(D) do
    local supply = pool(x)
    if supply < dem then
      share[x] = true
      local rows, Wl = {}, 0
      for _, m in ipairs(askers[x]) do
        local want = m.ask[x]
        local e0 = m.ent and m.ent[x] or 0
        local room, w = want - e0, weight(m, x, want)
        m.ent = m.ent or {}
        m.ent[x] = min(want, e0)
        if room > 1e-9 and w > 0 then
          rows[#rows + 1] = { m = m, room = room, w = w, lv = room / w }
          Wl = Wl + w
        end
      end
      table.sort(rows, function(a, b) return a.lv < b.lv end)
      local left, s = max(0, supply - (claimed[x] or 0)), math.huge
      for _, r in ipairs(rows) do -- (in rising order of the level at which a machine reaches its ask)
        if r.lv * Wl >= left then s = left / Wl; break end -- the level stops below this machine's ask, and below every later one's
        left, Wl = left - r.room, Wl - r.w -- this one is filled up to its ask
      end
      for _, r in ipairs(rows) do r.m.ent[x] = r.m.ent[x] + min(r.room, s * r.w) end
    end
  end
  -- (4) an entitlement to an ingredient that is no longer short is dropped
  for _, m in ipairs(S.mach) do
    local ent = m.ent
    if ent then
      for x in pairs(ent) do if not share[x] then ent[x] = nil end end
      m.ent = next(ent) and ent or nil
    end
  end
  -- (5) the machines due get what they are entitled to of a short ingredient, then whole crafts of the plentiful ones
  for _, d in ipairs(due) do
    local m = d.m
    local have, ask, ent = d.have, m.ask, m.ent
    local scope = d.chest and "depot_hauling" or m.role == "lab" and "lab_packs" or m.role == "silo" and "silo_parts" or "ingredients"
    local function give(k, x, n, fl)
      local ins
      if fl then
        -- whole units, as the whole crafts of feed() keep them: a share of 9.9999 for a craft of 10 would never craft, and the
        -- engine refuses to insert the vanishing rest
        n = min(ceil(n - 1e-9), floor(fluid[x] + 1e-9))
        if n < 1 then return end
        ins = m.e.insert_fluid{ name = x, amount = n }
        fluid[x] = max(0, fluid[x] - ins)
      else
        n = min(ceil(n - 1e-9), stock[x] or 0)
        if d.chests and n > 0 then -- spread over the chests, the emptiest first, each up to its part of the buffer; what is left into the emptiest
          local part = ceil(4 * m.cyc * m.ing[k][2] / #d.chests - 1e-9)
          local order = {}
          for _, ch in ipairs(d.chests) do order[#order + 1] = { ch = ch, h = ch.get_item_count(x) } end
          table.sort(order, function(a, b) return a.h < b.h end)
          ins = 0
          for _, o in ipairs(order) do
            local put = min(n - ins, max(0, part - o.h))
            if put > 0 then ins = ins + o.ch.insert{ name = x, count = put } end
          end
          if ins < n then ins = ins + order[1].ch.insert{ name = x, count = n - ins } end
        else
          ins = n > 0 and (d.chest or m.inp).insert{ name = x, count = n } or 0
        end
        if ins > 0 then
          inv.remove{ name = x, count = ins }
          stock[x] = stock[x] - ins
        end
      end
      if ins > 0 then
        count(S, scope, "inserted", x, ins)
        have[k] = have[k] + ins
        if ent and ent[x] then ent[x] = ent[x] - ins end
        if ask[x] then ask[x] = ask[x] - ins > 1e-9 and ask[x] - ins or nil end -- what it still lacks stands until its next turn
      end
    end
    local crafts = d.n
    for k, g in ipairs(m.ing) do
      local x = g[1]
      if share[x] then
        local e = ent and ent[x] or 0
        if e > 1e-9 then
          local n = min(ceil(e - 1e-9), ask[x] or 0, pool(x))
          if n > 1e-9 then give(k, x, n, g[3]) end
        end
        if not d.chest then crafts = min(crafts, floor(have[k] / g[2] + 1e-9)) end
      elseif not d.chest then
        crafts = min(crafts, floor((have[k] + min(ask[x] or 0, pool(x))) / g[2] + 1e-9))
      end
    end
    for k, g in ipairs(m.ing) do
      local x = g[1]
      if not share[x] then
        local n = d.chest and floor(min(ask[x] or 0, pool(x)) + 1e-9) or crafts * g[2] - have[k]
        if n > 1e-9 then give(k, x, n, g[3]) end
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

--- `on_flow` shows in the statistics one tick later (docs/EXECUTOR.md section 6), and every observation falls on
--- the tick of a daemon run (decisions last multiples of `period` ticks from tick 0).  What sync_crafts counts in a
--- tick is therefore also kept for that tick, and the readers add it (`logistics.made_now`): without it a hand craft
--- that finished during a decision was in the stock at its end and in `produced` only at the end of the next (issue 72).
local function count_made(S, name, n)
  S.istats.on_flow(name, n)
  if S.made_tick ~= game.tick then S.made_tick, S.made_now = game.tick, {} end
  S.made_now[name] = (S.made_now[name] or 0) + n
end

--- What sync_crafts counted of an item in this tick: not yet in the item statistics.
function logistics.made_now(S, name)
  return S.made_tick == game.tick and S.made_now[name] or 0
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
        if p.type == "item" then count_made(S, p.name, product_amount(p) * done) end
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
  local due = S.cfg.fair_share and {} or nil
  for _, m in ipairs(S.mach) do
    if m.role == "lab" and not m.dead and m.e.valid then
      m.ing = lab_ing
      if due then due_add(due, m, 3) else feed(S, m, stock, fluid, inv, 3) end
    end
  end
  if due then fair_feed(S, due, stock, fluid, inv) end
end

--- One run of the daemon.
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
  age_hold(S)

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

  local due = S.cfg.fair_share and {} or nil -- machines to feed once every product of the run is in (fair_feed)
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
      serve_cell(S, m, stock, fluid, inv, cap, due)
    elseif role == "crafter" then
      local blocked = collect(S, m, stock, fluid, inv, cap)
      if m.fuel then refuel(S, m, stock, inv) end
      if blocked then
      elseif due then due_add(due, m, m.cyc)
      else feed(S, m, stock, fluid, inv, m.cyc) end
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
              hold(S, p, ins)
              m.moved = m.moved + ins
              count(S, "drill_output", "removed", p, ins)
            end
          end
        end
      end
      if m.fuel then refuel(S, m, stock, inv) end
      -- the ore under the drill is gone: the executor moves it to a fresh slot or picks it up
      if m.e.status == NO_MINABLE and logistics.relocate then logistics.relocate(S, m) end
    elseif role == "lab" then
      if #lab_ing > 0 then
        m.ing = lab_ing
        if due then due_add(due, m, 3) else feed(S, m, stock, fluid, inv, 3) end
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
          if left <= 0 then
          elseif due then due_add(due, m, min(m.cyc, left))
          else feed(S, m, stock, fluid, inv, min(m.cyc, left)) end
        end
      end
    end
  end

  if due then fair_feed(S, due, stock, fluid, inv) end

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
