-- factorio_rl_micro: entry point.
--
-- Skill-level ("micro") environment: many small arenas on one surface, primitive spatial
-- placement actions, real game physics.  See docs/MICRO.md.
--
--   /rl {"op": "<name>", ...}   ->   {"ok": true, "result": ...} | {"ok": false, "error": "..."}
local handler = require("event_handler")

local bridge = require("scripts.bridge")
handler.add_lib(bridge)

-- The arena host: ops setup / reset / step / collect (+ dump / mask_check / status).
handler.add_lib(require("scripts.micro"))
