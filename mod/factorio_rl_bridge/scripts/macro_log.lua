-- The mod's own record of a game, written to script-output with helpers.write_file (append mode) and chained by SHA-256: "consistent with the mod's unsigned
-- log" (docs/LOGI_EVAL.md 5.6).  Every line is `<hash> <json>`; hash = sha256_hex(previous hash .. json), the first previous hash is 64 zeros.
-- There is no secret in it: whoever can edit the file and recompute the hashes can write another game.  What it separates is code paths: the Python side that
-- writes the trace and the counters cannot change what the mod measured or which actions the mod was asked to run.
--
-- Lines (all carry `k`, `tick` and `t`, the game time in seconds since the episode began):
--   start     {k, v = FORMAT, tick, t}                          first line of an episode (the file is rewritten)
--   action    {k, tick, t, v, arg, ok}                          one per macro_step: the verb and argument the mod was asked to run
--   evidence  {k, tick, t, lua_version, held, held_fluid, real, real_in, real_out, machines}   one per macro_evidence call
--   job_start {k, tick, t, job, kind[, late]}                   (format 2) a skill job began (`late`: the real builder's, written when the job ended)
--   job       {k, tick, t, job, kind, status, t_start, t_end, rh, rc}  (format 2; rh from 3; rc from 8: the canonical text rh hashes; the builder's own fields in it from 9) it ended: the same job, kind, status and times as its record in X.jobs.jsonl; rh = sha256 of the record's canonical text (macro_skill.lua canon_job)
--   job_skill {k, tick, t, job, skill_hash, window, level}       (format 3; window and level from format 4) the identity the executor reported for that job (macro_job_skills)
local mlog = {}

mlog.FORMAT = 10  -- 10: the evidence line carries `kinds` (the machines of each kind, evidence lua_version 8); 9: the text `rc` also holds the real builder's own fields of the record (planned, actual, steplog, side_steps ..., as JSON, last field); 8: the job line carries `rc`, the exact canonical text of the record that `rh` hashes (python never re-renders a float); 7: the evidence is lua_version 7 (`lost_items`); 6: the evidence is lua_version 6 (`lost_fluid`, `lost_blind`), the job hash covers the executor, and the log ends with an `end` line {n} when the game ends; 5: the evidence is lua_version 5 (`direct` never falls); 4: the job hash covers machine_status too and job_skill carries window and level (confirmation review of issue 40, fix 3); 2: job_start / job lines (fifth review, A3); 3: the job line carries rh (hash of the whole job record) and a job_skill line follows each job (review of issue 40, fix 2); the reader accepts 1 and 2 too
mlog.FILE = "macro_log.jsonl"
local ZERO = string.rep("0", 64)

local band, bxor, bnot, rshift, rrotate = bit32.band, bit32.bxor, bit32.bnot, bit32.rshift, bit32.rrotate
local MOD = 4294967296
local K = {
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
}

local function be32(x)
  return string.char(rshift(x, 24) % 256, rshift(x, 16) % 256, rshift(x, 8) % 256, x % 256)
end

--- SHA-256 of a string as 64 hex digits (the audit recomputes it with Python's hashlib, so a mistake here shows at once).
function mlog.sha256(msg)
  local len = #msg
  local bits = len * 8
  msg = msg .. "\128" .. string.rep("\0", (55 - len) % 64) .. be32(math.floor(bits / MOD)) .. be32(bits % MOD)
  local h0, h1, h2, h3, h4, h5, h6, h7 = 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
  local w = {}
  for chunk = 1, #msg, 64 do
    local b = { string.byte(msg, chunk, chunk + 63) }
    for i = 1, 16 do
      local j = (i - 1) * 4
      w[i] = b[j + 1] * 16777216 + b[j + 2] * 65536 + b[j + 3] * 256 + b[j + 4]
    end
    for i = 17, 64 do
      local w15, w2 = w[i - 15], w[i - 2]
      local s0 = bxor(rrotate(w15, 7), rrotate(w15, 18), rshift(w15, 3))
      local s1 = bxor(rrotate(w2, 17), rrotate(w2, 19), rshift(w2, 10))
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) % MOD
    end
    local a, bb, c, d, e, f, g, h = h0, h1, h2, h3, h4, h5, h6, h7
    for i = 1, 64 do
      local S1 = bxor(rrotate(e, 6), rrotate(e, 11), rrotate(e, 25))
      local ch = bxor(band(e, f), band(bnot(e), g))
      local t1 = (h + S1 + ch + K[i] + w[i]) % MOD
      local S0 = bxor(rrotate(a, 2), rrotate(a, 13), rrotate(a, 22))
      local maj = bxor(band(a, bb), band(a, c), band(bb, c))
      local t2 = (S0 + maj) % MOD
      h, g, f, e, d, c, bb, a = g, f, e, (d + t1) % MOD, c, bb, a, (t1 + t2) % MOD
    end
    h0, h1, h2, h3 = (h0 + a) % MOD, (h1 + bb) % MOD, (h2 + c) % MOD, (h3 + d) % MOD
    h4, h5, h6, h7 = (h4 + e) % MOD, (h5 + f) % MOD, (h6 + g) % MOD, (h7 + h) % MOD
  end
  return string.format("%08x%08x%08x%08x%08x%08x%08x%08x", h0, h1, h2, h3, h4, h5, h6, h7)
end

-- helpers.write_file costs about 3 ms a call (measured: 30 % of an 8 h game when every line was written at once), so lines are chained at once but written to
-- the file in blocks: every FLUSH_EVERY lines and whenever the Python side asks (`macro_log_flush`, before it reads the file at the end of a game).
local FLUSH_EVERY = 64

--- Begin the log of an episode: the file is rewritten with its first line.  -> the log state to keep in S.mlog.
function mlog.start(S)
  local L = { prev = ZERO, n = 0, buf = {} }
  mlog.write(S, L, { k = "start", v = mlog.FORMAT }, false)
  return L
end

--- Append one line (the record gets `tick` and `t` of this moment) and chain it.
function mlog.write(S, L, rec, append)
  rec.tick = game.tick
  rec.t = (game.tick - S.tick0) / 60
  local json = helpers.table_to_json(rec)
  local h = mlog.sha256(L.prev .. json)
  L.prev, L.n = h, L.n + 1
  local line = h .. " " .. json .. "\n"
  if append == false then
    helpers.write_file(mlog.FILE, line, false) -- the first line of an episode: the file is rewritten
    return
  end
  L.buf[#L.buf + 1] = line
  if #L.buf >= FLUSH_EVERY then mlog.flush(L) end
end

--- Write the lines that are waiting.
function mlog.flush(L)
  if #L.buf > 0 then
    helpers.write_file(mlog.FILE, table.concat(L.buf), true)
    L.buf = {}
  end
end

return mlog