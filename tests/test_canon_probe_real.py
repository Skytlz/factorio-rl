"""Log format 8, live: the mod hashes and logs the canonical text of a job record, and python checks the record against that text without re-rendering a float
(docs/LOGI_EVAL.md 5.13).  The probe op ``macro_canon_probe`` builds job records from a / b in the game (a = 1..12, every non-whole b = 1..409: about 4 500 awkward doubles of
the kind the game's "%.14g" prints differently from python's), returns the canonical text, its SHA-256 and the record as the game's JSON printer writes it; python must find 100 %
of the records equal to their text (``job_text_problem``) and the game's hash equal to hashlib's, while the old re-rendering (``job_canon``) fails on some of the same records
(the probe has teeth).  Run with the game lock held, instance 21:  ``pytest tests/test_canon_probe_real.py -m factorio -s``."""
from __future__ import annotations

import hashlib
import json

import pytest

import factorio_rl.trace as T
from factorio_rl.envs.real_backend import RealBackend, RealConfig
from factorio_rl.spec import MacroSpec

pytestmark = pytest.mark.factorio


def test_the_mods_text_and_hash_agree_with_python_on_every_awkward_double():
    pairs = [[a, b] for a in range(1, 13) for b in range(1, 410) if a % b]
    be = RealBackend(MacroSpec(), 1, instance_ids=[21], seed=1234, cfg=RealConfig(reseed=False, record_log=True))
    n = bad_text = bad_hash = old_fail = 0
    try:
        be.reset()
        inst = be.instances[0]
        for i in range(0, len(pairs), 400):
            for text, h, js in inst.call("macro_canon_probe", fresh=True, pairs=pairs[i:i + 400]):
                rec = json.loads(js)
                n += 1
                bad_hash += hashlib.sha256(text.encode("utf-8")).hexdigest() != h
                bad_text += T.job_text_problem(rec, text, ext=True) is not None
                old_fail += T.job_canon(rec, executor=True) + "|-" != text
    finally:
        be.close() if hasattr(be, "close") else None
    print(f"canon probe: {n} records, text mismatches {bad_text}, hash mismatches {bad_hash}, the old re-rendering differs on {old_fail}")
    assert n == len(pairs) and n > 4000
    assert bad_text == 0 and bad_hash == 0
    assert old_fail > 0, "the probe must contain doubles the game prints differently from python (it did on 0.2 % of 96 797)"
