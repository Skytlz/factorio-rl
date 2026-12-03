-- Core of the bridge: the /rl console command, the op registry and a few generic ops.
local bridge = { ops = {} }

--- Register an RCON operation. `fn(request)` receives the decoded JSON request table and
--- returns a JSON-serialisable value (or nil). Errors are caught and reported to Python.
function bridge.register(name, fn)
  if bridge.ops[name] then error("factorio_rl_bridge: duplicate op '" .. name .. "'") end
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

function bridge.add_commands()
  commands.add_command("rl", "factorio_rl bridge (RCON only): /rl <json>", on_command)
end

function bridge.on_init()
  storage.bridge = storage.bridge or { created_tick = game.tick }
  -- The map is created paused, and the pause is saved with it: a server started on it stands at tick 0 until a
  -- step runs ticks.  Paused only by the launcher's first RCON command, it ran for a few ticks first (2 to 4 on
  -- one machine), a number that depends on the wall clock and so made the start of every episode differ.
  game.tick_paused = true
end

-- ---------------------------------------------------------------- generic ops
bridge.register("ping", function(req)
  return { pong = true, tick = game.tick, echo = req.echo }
end)

bridge.register("info", function()
  local ops = {}
  for name in pairs(bridge.ops) do ops[#ops + 1] = name end
  table.sort(ops)
  return {
    tick = game.tick,
    tick_paused = game.tick_paused,
    speed = game.speed,
    mods = script.active_mods,
    ops = ops,
    finished = game.finished,
    finished_but_continuing = game.finished_but_continuing,
    surfaces = (function() local t = {} for _, s in pairs(game.surfaces) do t[#t + 1] = s.name end return t end)(),
  }
end)

return bridge
