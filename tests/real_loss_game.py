"""real_loss_game.py: ``scripts/play.py`` with two cells destroyed at decisions K1 and K2 (env FRL_K1, FRL_K2; default 150 and 400): the first with the engine's destroy
event, so that the mod banks the cell's real moves at once (as when enemies kill it), the second without it, so that the cell is dead but not yet banked.  FRL_LOSS_NOEV=1:
``macro_evidence`` is never called (the control game).  Run from the repo root, with the game lock held and an instance of your own:

    python tests/real_loss_game.py --backend real --policy scripted --instance 31 --max-hours 1.0 --logistics inserters --job-materials --name loss_a --quiet
    FRL_LOSS_NOEV=1 python tests/real_loss_game.py ... --name loss_b ...

then ``scripts/audit_trace.py runs/play/loss_a.jsonl`` passes and loss_a and loss_b have byte-identical ``.counters.jsonl`` and ``.jobs.jsonl`` (docs/LOGI_EVAL.md 5.6).
Needs the mod's test-only op ``macro_test_kill_cell``.
"""
import os, runpy, sys
sys.path.insert(0, os.getcwd())
import factorio_rl.trace as T
from factorio_rl.envs import real_backend as rb
K1, K2 = int(os.environ.get("FRL_K1", "150")), int(os.environ.get("FRL_K2", "400"))
if os.environ.get("FRL_LOSS_NOEV") == "1":
    rb.RealBackend._evidence = lambda self, i: None
orig = T.record_episode
def rec(env, policy, **kw):
    be = env.backend; n = [0]
    def pol(raw, mask, obs):
        n[0] += 1
        if n[0] in (K1, K2):
            print(f"LOSS decision {n[0]} raise={n[0] == K1}:", be.instances[0].call("macro_test_kill_cell", **{"raise": n[0] == K1}), flush=True)
        return policy(raw, mask, obs)
    return orig(env, pol, **kw)
T.record_episode = rec
# the kill op is test-only: the mod refuses it unless macro_reset is given test_ops (play.py never gives it)
from factorio_rl.instance import FactorioInstance as _FI
_call = _FI.call
def _call_test_ops(self, op, *a, **kw):
    if op == "macro_reset":
        kw["test_ops"] = True
    return _call(self, op, *a, **kw)
_FI.call = _call_test_ops
sys.argv = ["play.py"] + sys.argv[1:]
runpy.run_path(os.path.join("scripts", "play.py"), run_name="__main__")


