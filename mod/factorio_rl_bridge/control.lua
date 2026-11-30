-- factorio_rl_bridge: entry point.
--
-- Each module under scripts/ is an "event_handler lib" (see __core__/lualib/event_handler.lua):
-- a table that may define  events = {[defines.events.x] = fn},  on_nth_tick = {[n] = fn},
-- on_init, on_load, on_configuration_changed, add_commands.   Modules register their
-- RCON operations with  bridge.register("op_name", function(request) ... return result end).
--
--   /rl {"op": "<name>", ...}   ->   {"ok": true, "result": ...} | {"ok": false, "error": "..."}
local handler = require("event_handler")

local bridge = require("scripts.bridge")
handler.add_lib(bridge)

-- The macro executor (strategist-level actions, virtual logistics, observation).
local ok, macro = pcall(require, "scripts.macro")
if ok then
  handler.add_lib(macro)
elseif not (string.find(tostring(macro), "no such file", 1, true) or string.find(tostring(macro), "not found", 1, true)) then
  error(macro)
end
