-- The /rl console command and the op registry (same wire format as factorio_rl_bridge, so
-- FactorioInstance.call() works unchanged):
--
--   /rl {"op": "<name>", ...}   ->   {"ok": true, "result": ...} | {"ok": false, "error": "..."}
--
-- This mod is self-contained: it must never be loaded together with factorio_rl_bridge
-- (both would register the /rl command).
local bridge = { ops = {} }

--- Register an RCON operation. `fn(request)` receives the decoded JSON request table and
--- returns a JSON-serialisable value (or nil). Errors are caught and reported to Python.
function bridge.register(name, fn)
  if bridge.ops[name] then error("factorio_rl_micro: duplicate op '" .. name .. "'") end
  bridge.ops[name] = fn
end

local function reply(tbl)
  rcon.print(helpers.table_to_json(tbl))
end

local function on_command(cmd)
  if cmd.player_index ~= nil then return end -- RCON / server console only
  local ok, req = pcall(helpers.json_to_table, cmd.parameter or "")
  if not ok or type(req) ~= "table" then
    reply({ ok = false, error = "request is not a JSON object" })
    return
  end
  local fn = bridge.ops[req.op]
  if not fn then
    reply({ ok = false, error = "unknown op: " .. tostring(req.op) })
    return
  end
  local ok2, res = xpcall(fn, debug.traceback, req)
  if ok2 then
    reply({ ok = true, result = res })
  else
    reply({ ok = false, error = tostring(res) })
  end
end

-- The map is created paused and saved so: a server started on it stands at tick 0 (see the bridge mod).
function bridge.on_init()
  game.tick_paused = true
end

function bridge.add_commands()
  commands.add_command("rl", "factorio_rl micro bridge (RCON only): /rl <json>", on_command)
end

bridge.register("ping", function(req)
  return { pong = true, tick = game.tick, echo = req.echo }
end)

bridge.register("info", function()
  local ops = {}
  for name in pairs(bridge.ops) do ops[#ops + 1] = name end
  table.sort(ops)
  local surfaces = {}
  for _, s in pairs(game.surfaces) do surfaces[#surfaces + 1] = s.name end
  return {
    tick = game.tick,
    tick_paused = game.tick_paused,
    speed = game.speed,
    mods = script.active_mods,
    ops = ops,
    surfaces = surfaces,
  }
end)

return bridge
