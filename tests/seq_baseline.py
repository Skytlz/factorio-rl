"""Stored decision sequences of the scripted strategist (the proof that the default game is unchanged).

``record(name)`` plays the first episode of each env of a seeded simulator batch and returns the actions per env; ``python tests/seq_baseline.py``
writes them to ``tests/data/scripted_sequences.json.gz``.  The stored file was generated from origin e6eb835 (before slice O), so
``tests/test_scripted_jobs.py`` compares today's strategist with it action for action.  The simulator is the surrogate (virtual logistics,
no duration table), randomised maps with the origin's default ranges (``ORIGIN_MAPS``), B=2 envs, seeds below; a long game is ~1500 to 3500 decisions.
"""
import gzip
import json
import sys
from pathlib import Path

import torch

from factorio_rl.baselines import ScriptedStrategist
from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv
from factorio_rl.sim import PRE_SURVEY_MAPS, FactorySim, SimConfig
from factorio_rl.spec import MacroCodec, MacroSpec

DATA = Path(__file__).parent / "data" / "scripted_sequences.json.gz"
CASES = {  # name -> (MacroSpec kwargs, seed, max decisions per env)
    "default": (dict(), 3, 6000),
    "defence": (dict(defence=True), 5, 12000),
    "research_switch": (dict(research_switch=True), 7, 400),  # the strategist cannot leave a running research alone: a short run
    "inserters": (dict(logistics="inserters"), 9, 6000),
}
B = 2
# The stored sequences were played on the default maps of the origin.  A default range of SimConfig that has changed since is written out
# here, so that the strategist is still compared with the origin's decisions on the origin's maps (issue 31: ``oil_wells`` was (5, 18);
# 2026-12-10: the slots, ore per slot, oil yield and wood before the survey at the executor's radius, ``PRE_SURVEY_MAPS``).
ORIGIN_MAPS = dict(oil_wells=(5, 18), oil_depletion=False, **PRE_SURVEY_MAPS)  # (wells that keep their yield: the default until issue 60)


def record(name: str, cfg=None, cap: int | None = None) -> list[list[int]]:
    """``cfg``: a ScriptedConfig for the strategist (default: its default); ``cap``: stop after that many decisions per env (default: the
    case's own).  The stored file is for the default config and the case's cap."""
    kw, seed, case_cap = CASES[name]
    cap = case_cap if cap is None else cap
    spec = MacroSpec(**kw)
    codec = MacroCodec(spec)
    sim = FactorySim(spec, B, "cpu", SimConfig(**ORIGIN_MAPS), seed=seed)
    env = MacroVecEnv(sim, codec, EnvConfig(max_steps=cap))
    agent = ScriptedStrategist(spec) if cfg is None else ScriptedStrategist(spec, cfg)
    _, mask = env.reset()
    seqs: list[list[int]] = [[] for _ in range(B)]
    done = [False] * B
    for _ in range(cap):
        a = agent.act(env.raw, mask)
        for e in range(B):
            if not done[e]:
                seqs[e].append(int(a[e]))
        _, mask, _, _, info = env.step(a)
        for ep in info["episodes"]:
            done[ep["env"]] = True
        if all(done):
            break
    return seqs


if __name__ == "__main__":
    torch.set_num_threads(2)
    names = sys.argv[1:] or list(CASES)
    out = json.loads(gzip.open(DATA, "rt").read()) if DATA.exists() else {}
    for n in names:
        out[n] = record(n)
        print(n, [len(s) for s in out[n]], flush=True)
    DATA.parent.mkdir(exist_ok=True)
    with gzip.open(DATA, "wt") as f:
        json.dump(out, f)
