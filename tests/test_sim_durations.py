"""Measured job durations in the simulator (slices M and M2 of wave 2, docs/SIM.md section 14, docs/SCRIPTED_EXECUTOR.md sections 6 and 8).

No game needed.  What this file pins:

* the default simulator is bit for bit what it was before slice M (digests of seeded games recorded from the origin code, 6026e5f, and
  from 12e48ca for the settings of slice N), and one spec with every job setting has a digest of its own;
* a duration table is data (file, hash, prior vs measured) and ``fit_durations`` recovers the distribution that generated a log;
* under ``MacroSpec(builder_jobs=True)`` with a table a BUILD is a job: drawn duration, builder busy, the machine at the due boundary of
  a sub-step (inside the step, so it works for the rest of it), the bill back on a failed draw, housekeeping occupying the builder;
* under ``bill`` the codec's plan is the bill, REMOVE pays its share of it, CONNECT is played through the mask with a run of pieces
  drawn from data, ``pending_job`` names the job on the builder, ``caps_off`` is the codec's.
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv
from factorio_rl.sim import FactorySim, SimConfig, durations as D
from factorio_rl.sim.durations import (JOB_CLASSES, NQ, DurationError, DurationTable, Row, build_prior, content_hash, fit_table,
                                       quantile_at)
from factorio_rl.spec import CAPS_OFF, PENDING_HOUSEKEEPING, PENDING_NONE, TICKS_PER_SECOND, MacroCodec, MacroSpec
from factorio_rl.trace import JOBS_FORMAT, load_jobs

ROOT = Path(__file__).resolve().parent.parent
SJOB = 0x6A6F62  # FactorySim's job stream: Generator(cpu).manual_seed(seed ^ SJOB); reset draws [n, 2], then every step [n, 6]


@pytest.fixture(scope="module")
def spec():
    return MacroSpec()


@pytest.fixture(scope="module")
def fspec(spec):
    """The wave 1 variant: its BUILD is the flat 120 ticks (no job model, no table)."""
    return MacroSpec(spec.gd, logistics="inserters")


@pytest.fixture(scope="module")
def lspec(spec):
    """The job model alone: BUILD returns after the 30 ticks of issue and the job runs beside the strategist (builder_jobs)."""
    return MacroSpec(spec.gd, logistics="inserters", builder_jobs=True)


@pytest.fixture(scope="module")
def rspec(spec):
    """REMOVE and the job model, without the bill (a remove returns the machine's item)."""
    return MacroSpec(spec.gd, logistics="inserters", remove=True, builder_jobs=True)


@pytest.fixture(scope="module")
def fullspec(spec):
    """Every setting that touches the job path, on the inserters variant."""
    return MacroSpec(spec.gd, logistics="inserters", remove=True, bill=True, builder_jobs=True)


@pytest.fixture(scope="module")
def bspec(spec):
    """The same with belts: CONNECT(target) actions."""
    return MacroSpec(spec.gd, logistics="belts", remove=True, bill=True, builder_jobs=True)


# ============================================================================= the default simulator is unchanged
ORIGIN_RAW_SKIPPED = ("pending_job", "connect_ok", "connect_need")


def digest(sp, seed=31, steps=90, n=16, all_fields=False, rw=None, **sim_kw):
    """sha256 over every observation, mask, reward, done flag and RawObs field of a seeded game (cpu, float32); ``all_fields`` also
    hashes the three fields slice N added (pending_job, connect_ok, connect_need), which the digests recorded at origin lack."""
    sim = FactorySim(sp, n, "cpu", SimConfig(), seed=seed, **sim_kw)
    g = np.random.default_rng(seed)
    for e in range(n):
        techs = [t for t in sp.techs if g.random() < 0.9]
        sim.set_state(e, stock={k: float(g.integers(0, 80)) for k in sp.items}, techs=techs,
                      machines={k.name: int(g.integers(0, 3)) for k in sp.kinds if k.role != "silo"})
    sim.set_state(stock={"coal": 300.0})
    codec = MacroCodec(sp, reward=rw)
    env = MacroVecEnv(sim, codec, EnvConfig(max_steps=40, max_game_seconds=1e12))
    env._raw = sim.raw()
    env._state = codec.init_state(env._raw)
    obs, mask = env._observe()
    h = hashlib.sha256()

    def put(x):
        h.update(str((tuple(x.shape), str(x.dtype))).encode())
        h.update(x.detach().cpu().contiguous().numpy().tobytes())

    gen = torch.Generator().manual_seed(seed)
    put(obs), put(mask)
    for _ in range(steps):
        a = torch.multinomial(mask.float().cpu(), 1, generator=gen)[:, 0]
        obs, mask, reward, done, info = env.step(a)
        put(obs), put(mask), put(reward), put(done)
        for f in sorted(vars(env.raw)):
            if all_fields or f not in ORIGIN_RAW_SKIPPED:  # the fields slice N added to RawObs are not in the digests recorded at origin
                put(getattr(env.raw, f))
    return h.hexdigest()[:16]


# Recorded by running ``digest`` on the ORIGIN checkout (6026e5f, before slice M) on the machine that ran the slice: a cpu / float32
# digest, exact on that class of machine (the portable check of the same game is PEACEFUL_FINGERPRINT in tests/test_sim.py).
ORIGIN_DIGESTS = {"default": ("55897a13be6c", "b79682e9de793083"), "defence": ("b6eec2a0d3cf", "2d09260075d72868"),
                  "inserters": ("cf2b31eaa26b", "244051d961915117")}
# Recorded by running ``digest`` on a checkout of 12e48ca (this slice's start, with slice N's spec) for the settings that exist there.
ORIGIN_12E48CA_DIGESTS = {"research_switch": "91fb41bbf1abb9af", "defence+research_switch": "ae63402af19c2fae", "force": "02df35782990ff23", "belts": "76368b3772acbcdd"}
# Pins of this implementation (nothing to record them from at origin), with ``all_fields``, the prior table 812b17de7b3c.
JOB_DIGESTS = {"inserters+remove+bill+jobs": "cb249917bb72ff22", "belts+remove+bill+jobs": "0dd6c42514e86266"}


@pytest.mark.parametrize("name", ["default", "defence", "inserters"])
def test_without_a_table_the_simulator_is_bit_identical_to_origin(spec, name):
    """The same seed, the same actions: the same observations, rewards, masks and RawObs, byte for byte, as the code before slice M."""
    sp = {"default": spec, "defence": MacroSpec(spec.gd, defence=True), "inserters": MacroSpec(spec.gd, logistics="inserters")}[name]
    fp, want = ORIGIN_DIGESTS[name]
    assert sp.fingerprint == fp  # and the spec fingerprints are those of the origin
    assert digest(sp) == want
    assert digest(sp, duration_table=None) == want
    sim = FactorySim(sp, 2, "cpu", SimConfig(), seed=1)
    assert not sim._jobs and not any(hasattr(sim, f) for f in ("pend_due", "pend_active", "skill_rec", "occ_ticks"))
    assert sim.dur is None and not sim.raw().builder_busy.any() and not sim.raw().skill_record.any()


def test_the_settings_of_slice_n_off_are_bit_identical_to_the_origin_of_this_slice(spec):
    """Slice M2 changes the job path and the code around it (the step's constants are now filled by a helper, the sub-step reads its
    constants through a Python-bool branch, the layout comes from the spec).  With every setting off and no table, the games of the
    research-switch variant, of both variants together, of the owner's recipe flags (force_research + force_launch with
    action_cost 0.002) and of the belts variant without a table are what they were: digests recorded by running ``digest`` on a
    checkout of 12e48ca, the commit this slice started from (cpu / float32)."""
    from factorio_rl.spec import RewardConfig
    cases = {"research_switch": (MacroSpec(spec.gd, research_switch=True), None),
             "defence+research_switch": (MacroSpec(spec.gd, defence=True, research_switch=True), None),
             "force": (MacroSpec(spec.gd, force_research=True, force_launch=True), RewardConfig(action_cost=0.002)),
             "belts": (MacroSpec(spec.gd, logistics="belts"), None)}
    assert {k: digest(sp, rw=rw) for k, (sp, rw) in cases.items()} == ORIGIN_12E48CA_DIGESTS


def test_the_eight_spec_fingerprints_are_those_of_the_origin(spec):
    """spec.py is not touched by slice M and a table is no part of a fingerprint (docs/SIM.md section 14.5)."""
    got = {(lg, d, r): MacroSpec(spec.gd, defence=d, research_switch=r, logistics=lg).fingerprint
           for lg in (None, "inserters") for d, r in ((False, False), (True, False), (False, True), (True, True))}
    assert list(got.values()) == ["55897a13be6c", "b6eec2a0d3cf", "bd71220efd8c", "e87ffc8938e4",
                                  "cf2b31eaa26b", "5603e85e514b", "9b1b2196068d", "41ddec34a675"]


def test_the_digest_sees_a_change(spec):
    """The guard above is not blind: another seed or a perturbed state gives another digest."""
    assert digest(spec, seed=32) != ORIGIN_DIGESTS["default"][1]


# ============================================================================= the table is data
def hand_table(ticks=(1000.0, 5000.0), p=1.0, edges=(), n_jobs=None, min_jobs=1, items=None, rates=None, ret=None, extra=None):
    """A table of straight-line quantile functions (knot i = lo + (hi - lo) i / 32) in every row, one value of ``p``."""
    nb = len(edges) + 1
    q = np.tile(np.linspace(ticks[0], ticks[1], NQ), (nb, 1))

    def row(**kw):
        return Row(q.copy(), np.full(nb, p), np.full(nb, 3.0), {k: np.full(nb, v) for k, v in (items or {}).items()},
                   None if n_jobs is None else np.asarray(n_jobs), **kw)

    rows = {D.POOLED: row()}
    for cls in JOB_CLASSES:
        rows[cls] = row(rate_per_machine_hour=(rates or {}).get(cls), return_share=ret if cls == "remove" else None)
    rows.update(extra or {})
    t = DurationTable("measured", {"kind": "test"}, np.asarray(edges, float), rows, min_jobs)
    t.hash = t.to_dict()["hash"]
    return t


def test_a_table_file_has_a_hash_and_a_tampered_one_is_refused(tmp_path):
    t = hand_table(edges=(10.0,), n_jobs=[5, 80], min_jobs=30)
    h = t.save(tmp_path / "t.json")
    again = DurationTable.load(tmp_path / "t.json")
    assert again.hash == h == content_hash(json.loads((tmp_path / "t.json").read_text())) and again.label == "measured"
    assert np.array_equal(again.rows["*"].ticks_q, t.rows["*"].ticks_q) and again.min_jobs == 30
    doc = json.loads((tmp_path / "t.json").read_text())
    doc["rows"]["*"]["ticks_q"][0][3] += 1.0  # one number edited by hand
    (tmp_path / "bad.json").write_text(json.dumps(doc))
    with pytest.raises(DurationError, match="hash"):
        DurationTable.load(tmp_path / "bad.json")
    doc["hash"] = content_hash(doc)  # re-hashed: now the quantile function itself is invalid if it decreases
    doc["rows"]["*"]["ticks_q"][0][4] = 0.0
    doc["hash"] = content_hash(doc)
    (tmp_path / "bad2.json").write_text(json.dumps(doc))
    with pytest.raises(DurationError, match="non-decreasing"):
        DurationTable.load(tmp_path / "bad2.json")


def test_the_shipped_prior_is_the_labelled_stub_and_regenerates_from_its_parameters(spec):
    """Every number of the prior is a designed guess with its source in the file; the file is what ``--prior`` writes."""
    shipped = DurationTable.load()  # verifies the hash
    assert shipped.label == "prior" and "none is measured" in shipped.header["notes"]
    assert all(r.n_jobs is None for r in shipped.rows.values())  # a prior counts no jobs
    assert all(r.source.startswith("prior:") and "[designed]" in r.source for r in shipped.rows.values())
    regen = build_prior(spec.gd.character["running_speed"])
    assert regen.to_dict() == json.loads(D.PRIOR_FILE.read_text(encoding="utf-8"))
    from factorio_rl.spec import DUR_BUILD
    assert D.PRIOR_PARAMS["place_ticks"][0] == float(DUR_BUILD) == shipped.header["params"]["place_ticks"]  # read from the spec, not typed
    assert shipped.header["running_speed_tiles_per_tick"] == spec.gd.character["running_speed"] == 0.15  # the dump's number
    for name, (val, source) in D.PRIOR_PARAMS.items():  # every parameter carries a stated source
        assert isinstance(source, str) and ("[designed]" in source or "[unverified]" in source or "spec.DUR_BUILD" in source), name
    hk = [shipped.rows[c] for c in D.HOUSEKEEPING]
    assert all(r.rate_per_machine_hour and (r.p_success == 1.0).all() for r in hk)
    # a bigger base is a longer walk: the median grows with the bucket
    med = shipped.rows["*"].ticks_q[:, NQ // 2]
    assert (np.diff(med) > 0).all() and med[0] > 5 * D.PRIOR_PARAMS["place_ticks"][0]


def test_quantile_interpolation_is_exact_at_the_knots_and_linear_between():
    q = torch.tensor(np.tile(np.arange(NQ, dtype=np.float32) ** 2, (5, 1)))
    u = torch.tensor([0.0, 1.0 / 32, 0.5, 0.75, 0.999999])
    got = quantile_at(q, u)
    assert got[0] == 0.0 and got[1] == 1.0 and got[2] == 256.0 and got[3] == 576.0
    assert abs(float(got[4]) - 32.0 ** 2) < 0.1
    mid = quantile_at(q[:1], torch.tensor([0.5 / 32]))  # halfway between knot 0 and 1
    assert float(mid) == pytest.approx(0.5)


def test_borrowing_is_nearest_populated_bucket_then_pooled_row(lspec):
    t = hand_table(edges=(10.0, 50.0), n_jobs=[5, 100, 3], min_jobs=30)
    t.rows["*"].ticks_q[:] = np.stack([np.full(NQ, 111.0), np.full(NQ, 222.0), np.full(NQ, 333.0)])
    thin = Row(np.full((3, NQ), 999.0), np.ones(3), np.ones(3), {}, np.array([1, 2, 3]))  # nothing populated: the pooled row stands in
    t.rows["connect"] = thin
    t.hash = t.to_dict()["hash"]
    b = D.BoundDurations(t, lspec, "cpu")
    pooled = lspec.n_kinds  # the build rows
    assert b.tq[0, :, 0].tolist() == [222.0, 222.0, 222.0]  # buckets 0 and 2 borrow from the populated bucket 1
    assert b.borrowed[0].tolist() == [True, False, True] and b.report["borrowed_buckets"] >= 3
    assert b.tq[b.row_connect, :, 0].tolist() == [222.0] * 3 and "connect" in b.report["row_fallbacks"]
    assert pooled == b.K
    with pytest.raises(DurationError, match="no bucket"):
        D.BoundDurations(hand_table(edges=(10.0,), n_jobs=[1, 2], min_jobs=30), lspec, "cpu")

# ============================================================================= a BUILD is a job
FURNACE = "stone-furnace:iron-plate"
DRILL = "electric-mining-drill:iron-ore"


def lsim(sp, table, n=1, seed=0, cfg=None, codec=None, **over):
    return FactorySim(sp, n, "cpu", cfg or SimConfig.deterministic(**over), seed=seed, codec=codec, duration_table=table)


def step(sim, verb_or_id, arg=None, n=1, check=True):
    a = verb_or_id if isinstance(verb_or_id, int) else sim.spec.encode_action(verb_or_id, arg)
    for _ in range(n):
        sim.step(torch.full((sim.num_envs,), a, dtype=torch.long))
        if check:
            assert bool(sim.last_valid.all())


def stream(seed, n, steps, reset_draw=False):
    """The job stream of a simulator of ``seed``, replayed: what ``u`` every step saw (independent of the simulator's code)."""
    g = torch.Generator().manual_seed(seed ^ SJOB)
    if reset_draw:
        torch.rand(n, 2, generator=g)
    return [torch.rand(n, 6, generator=g) for _ in range(steps)]


def test_the_job_path_is_the_setting_and_the_table_one_the_others_condition(spec, fspec, lspec, rspec, fullspec):
    with pytest.raises(ValueError, match="builder_jobs"):  # a table without the setting: the mask would not know the builder is busy
        lsim(fspec, hand_table())
    with pytest.raises(ValueError, match="builder_jobs"):
        lsim(spec, hand_table())
    with pytest.raises(ValueError, match="duration table"):  # the setting without a table
        FactorySim(lspec, 1, "cpu", SimConfig.deterministic())
    for sp in (fullspec, rspec):
        with pytest.raises(ValueError, match="builder_jobs"):  # the setting needs its table
            FactorySim(sp, 1, "cpu", SimConfig.deterministic())
    for kw in (dict(bill=True), dict(logistics="inserters", remove=True)):
        with pytest.raises(ValueError, match="builder_jobs"):  # REMOVE and the bill are jobs of the builder, never without: the spec itself refuses them
            MacroSpec(spec.gd, **kw)
    sim = FactorySim(fspec, 2, "cpu", SimConfig.deterministic())  # the wave 1 variant plays the flat guess and says so
    assert sim.job_meta() == {"duration_table": None, "flat_build_time": True, "ranges": None}
    assert FactorySim(spec, 1, "cpu", SimConfig.deterministic()).job_meta()["flat_build_time"] is False
    sim.set_state(stock={"stone-furnace": 1})
    step(sim, "build", FURNACE)
    assert float(sim.machines[0, fspec.kind_index[FURNACE]]) == 1.0 and float(sim.raw().t[0]) == 2.0  # the machine at once, 120 ticks
    # the default spec with the setting plays jobs too (a logistics variant is not required)
    plain = lsim(MacroSpec(spec.gd, builder_jobs=True), hand_table())
    assert plain._jobs and plain.job_meta()["flat_build_time"] is False
    # without a spec that has the actions the layout is empty; with it the slices are read from the spec
    assert not FactorySim(spec, 1, "cpu", SimConfig.deterministic())._rc and rspec.remove_slice.stop > rspec.remove_slice.start


@pytest.mark.parametrize("seed", [0, 5])
def test_sampled_durations_follow_the_quantile_function_at_fixed_seeds(lspec, seed):
    n = 64
    sim = lsim(lspec, hand_table(ticks=(1000.0, 5000.0), p=0.7), n, seed=seed)
    sim.set_state(stock={"stone-furnace": 1})
    step(sim, "build", FURNACE)
    u = stream(seed, n, 1)[0]
    want = torch.round(1000.0 + 4000.0 * u[:, 0])
    assert (sim.pend_due.float() - want).abs().max() <= 1.0 and bool(sim.pend_active.all())  # float32 interpolation: one tick
    assert torch.equal(sim.pend_ok, u[:, 1] < 0.7) and 10 < int(sim.pend_ok.sum()) < n - 5
    assert torch.equal(sim.raw().builder_busy, sim._seconds((sim.pend_due - sim.tick).clamp(min=0)))
    # a flat quantile function gives exactly its value, whatever the draw
    flat = lsim(lspec, hand_table(ticks=(777.0, 777.0)), n, seed=seed)
    flat.set_state(stock={"stone-furnace": 1})
    step(flat, "build", FURNACE)
    assert bool((flat.pend_due == 777).all())


def test_the_machine_appears_when_the_job_is_due_and_the_builder_is_busy_until_then(lspec):
    sim = lsim(lspec, hand_table(ticks=(3000.0, 3000.0)))
    k = lspec.kind_index[FURNACE]
    sim.set_state(stock={"stone-furnace": 2})
    step(sim, "build", FURNACE)  # issue time 30 ticks (DUR_ISSUE of builder_jobs)
    raw = sim.raw()
    assert float(raw.machines[0, k]) == 0.0 and float(sim.stock[0, lspec.item_index["stone-furnace"]]) == 1.0  # bill taken, no machine yet
    assert float(raw.builder_busy[0]) == (3000 - 30) / TICKS_PER_SECOND and int(sim.pend_due[0]) == 3000
    step(sim, "build", FURNACE, check=False)  # one builder: refused (the codec's mask clause hides it from a policy)
    assert not bool(sim.last_valid[0]) and int(sim.invalid_count[0]) == 1 and float(sim.stock[0, lspec.item_index["stone-furnace"]]) == 1.0
    seen = []
    while float(sim.raw().builder_busy[0]) > 0:
        step(sim, "wait")
        seen.append((int(sim.tick[0]), float(sim.machines[0, k]), float(sim.raw().builder_busy[0])))
    ticks = [t for t, _, _ in seen]
    assert ticks == [660, 1260, 1860, 2460, 3060]  # 60 (the build and the refused one) + 600 per WAIT
    assert [m for _, m, _ in seen] == [0, 0, 0, 0, 1]  # present at the first step end at or after the due tick 3000, not at the start
    assert [b for *_, b in seen] == [(3000 - t) / TICKS_PER_SECOND for t in ticks[:4]] + [0.0]
    step(sim, "build", FURNACE)  # idle again
    assert int(sim.pend_due[0]) == 3060 + 3000


def test_a_failed_draw_returns_the_whole_bill_and_a_success_adds_the_drill_with_its_ore(lspec):
    k = lspec.kind_index[DRILL]
    full = {"electric-mining-drill": 1, "wooden-chest": 1, "small-electric-pole": 50}
    for p in (0.0, 1.0):
        sim = lsim(lspec, hand_table(ticks=(2000.0, 2000.0), p=p))
        sim.set_state(stock=full)
        before = sim.stock.clone()
        step(sim, "build", DRILL)
        spent = before - sim.stock
        assert float(spent[0, lspec.item_index["electric-mining-drill"]]) == 1.0 and float(spent[0, lspec.item_index["wooden-chest"]]) == 1.0
        assert float(spent.sum()) > 2.0  # and the poles of the line
        assert bool((sim.pend_items[0] == spent[0]).all())  # the job holds exactly what the step took
        step(sim, "wait", n=4)
        assert not bool(sim.pend_active[0])
        if p == 0.0:
            assert torch.equal(sim.stock, before) and float(sim.machines.sum()) == 0 and float(sim.reach().sum()) == 0
            assert not bool(sim.electrified.any())
            assert sim.raw().skill_record[0, k].tolist() == [0.0, 3.0, float(spent.sum()), 2000.0, 1.0]  # success 0, one job
        else:
            assert float(sim.machines[0, k]) == 1.0 and float(sim.reach()[0, k]) == float(sim.slot_ore[0, 0])  # its slot's ore
            assert bool(sim.electrified[0, 0]) and torch.equal(spent, before - sim.stock)
            assert sim.raw().skill_record[0, k].tolist() == [1.0, 3.0, float(spent.sum()), 2000.0, 1.0]


def test_the_skill_record_is_an_exponential_average_per_kind_and_env(lspec):
    sim = lsim(lspec, hand_table(ticks=(3000.0, 3000.0)), n=2, skill_alpha=0.25)
    k = lspec.kind_index[FURNACE]
    sim.set_state(stock={"stone-furnace": 5})
    sim.job_time_scale[:] = torch.tensor([1.0, 2.0])
    step(sim, "build", FURNACE)
    step(sim, "wait", n=12)  # (120 + 7200 ticks: both jobs, of 3000 and 6000 ticks, are done)
    sim.job_time_scale[:] = torch.tensor([2.0, 1.0])
    step(sim, "build", FURNACE)
    step(sim, "wait", n=12)
    rec = sim.raw().skill_record[:, k]
    assert rec[:, 4].tolist() == [2.0, 2.0] and rec[:, 0].tolist() == [1.0, 1.0]  # jobs, success
    assert rec[0, 3].item() == pytest.approx(3000 + 0.25 * (6000 - 3000)) and rec[1, 3].item() == pytest.approx(6000 + 0.25 * (3000 - 6000))
    assert not bool(sim.raw().skill_record[:, [i for i in range(lspec.n_kinds) if i != k]].any())  # other kinds untouched


def test_simconfig_ranges_scale_durations_and_success(lspec):
    n = 4096
    base = lsim(lspec, hand_table(ticks=(1000.0, 1000.0), p=1.0), n)
    scaled = lsim(lspec, hand_table(ticks=(1000.0, 1000.0), p=1.0), n, seed=3, cfg=SimConfig(job_time_scale=(1.0, 3.0), job_success_scale=(0.5, 0.5)))
    for s in (base, scaled):
        s.set_state(stock={"stone-furnace": 1})
        step(s, "build", FURNACE)
    assert bool((base.pend_due == 1000).all())
    t = scaled.job_time_scale
    assert 1.0 <= float(t.min()) < 1.1 and 2.9 < float(t.max()) <= 3.0 and float(t.mean()) == pytest.approx(2.0, abs=0.05)  # sampled per env
    assert float((scaled.pend_due - 1000.0 * t).abs().max()) <= 0.5 + 1e-3  # rounded to a tick
    assert float(scaled.pend_ok.float().mean()) == pytest.approx(0.5, abs=0.03)  # 1.0 x 0.5
    assert scaled.job_meta()["ranges"] == {"job_time_scale": [1.0, 3.0], "job_success_scale": [0.5, 0.5], "skill_alpha": 0.25}
    for bad in ({"job_time_scale": 0.0}, {"job_success_scale": (2.0, 1.0)}, {"skill_alpha": 0.0}):
        with pytest.raises(ValueError):
            lsim(lspec, hand_table(), cfg=SimConfig(**bad))

# ============================================================================= REMOVE, the bill, CONNECT, pending_job
def play(sim, steps, seed=5, keep=None, per_step=None):
    """Random valid actions of the codec's mask (optionally ANDed with ``keep``, a [A] bool) through MacroVecEnv.  Every action the mask
    allows must be accepted by the simulator; returns the count of actions per type (index = FactorySim.act_type) and the env."""
    sp, codec = sim.spec, sim.codec
    env = MacroVecEnv(sim, codec, EnvConfig(max_steps=10**9, max_game_seconds=1e12))
    env._raw = sim.raw()
    env._state = codec.init_state(env._raw)
    obs, mask = env._observe()
    g = torch.Generator().manual_seed(seed)
    types = torch.zeros(8, dtype=torch.long)
    for i in range(steps):
        if keep is not None:
            mask = mask & keep
        a = torch.multinomial(mask.float(), 1, generator=g)[:, 0]
        types += torch.bincount(sim.act_type[a], minlength=8)
        obs, mask, reward, done, info = env.step(a)
        assert bool(sim.last_valid.all()), [sp.describe_action(int(x)) for x in a[~sim.last_valid]]  # the mask is the simulator's precondition
        assert bool(torch.isfinite(obs).all()) and bool(torch.isfinite(sim.S).all()) and float(sim.S.min()) >= 0.0 and float(sim.machines.min()) >= 0
        assert bool((env.raw.stock == torch.where(sim.is_fluid, env.raw.stock, env.raw.stock.floor())).all())
        if per_step is not None:
            per_step(i, a, env)
    return types, env


def rich(sim, seed=2):
    """Every action type reachable: most technologies, a stock of everything, a few machines (the helper of test_sim.py)."""
    from test_sim import rich_state
    rich_state(sim, sim.spec, seed=seed)


def test_remove_and_connect_actions_are_read_from_the_spec(spec, lspec, rspec, bspec):
    for sp in (spec, lspec):  # the default and the job model alone have none: empty slices
        assert sp.remove_slice.stop == sp.remove_slice.start and sp.connect_slice.stop == sp.connect_slice.start
    sim = lsim(bspec, hand_table())
    K, C = bspec.n_kinds, len(bspec.connect_items)
    assert sim.act_type[bspec.remove_slice].tolist() == [6] * K and sim.act_type[bspec.connect_slice].tolist() == [7] * C
    assert sim.act_kind[bspec.remove_slice].tolist() == list(range(K)) and sim.act_cn[bspec.connect_slice].tolist() == list(range(C))
    assert bool((sim.act_type[:bspec.A_LAUNCH + 1] < 6).all()) and bspec.n_actions == C + K + bspec.A_LAUNCH + 1
    a = bspec.encode_action("connect", "iron-plate")
    assert bspec.decode_action(a) == ("connect", "iron-plate") and int(sim.act_cn[a]) == bspec.connect_items.index("iron-plate")
    a = bspec.encode_action("remove", FURNACE)
    assert int(sim.act_kind[a]) == bspec.kind_index[FURNACE]
    assert FactorySim(rspec, 1, "cpu", SimConfig.deterministic(), duration_table=hand_table()).spec.connect is False


def test_remove_takes_the_machine_out_when_done_and_pays_its_share_of_the_item(rspec):
    sp = rspec
    k, item = sp.kind_index[FURNACE], sp.item_index["stone-furnace"]
    rm = sp.remove_slice.start + k
    sim = lsim(sp, hand_table(ticks=(1000.0, 1000.0), ret=1.0), n=2)
    sim.set_state(stock={"stone-furnace": 0.0})
    sim.set_state(0, machines={FURNACE: 3})  # env 1 has none
    step(sim, rm, check=False)
    assert sim.last_valid.tolist() == [True, False]  # nothing to remove in env 1: refused, no job
    assert sim.pend_active.tolist() == [True, False] and int(sim.pend_cls[0]) == 2
    assert float(sim.machines[0, k]) == 3.0 and float(sim.stock[0, item]) == 0.0  # still standing, nothing paid, until done
    step(sim, rm, check=False)  # the builder is busy
    assert sim.last_valid.tolist() == [False, False]
    step(sim, "wait", n=2)
    assert float(sim.machines[0, k]) == 2.0 and float(sim.stock[0, item]) == 1.0 and not bool(sim.pend_active.any())  # the item back
    # a share below one gives back whole items only (floor): half an item is none, and the machine is gone all the same
    sim = lsim(sp, hand_table(ticks=(500.0, 500.0), ret=0.5), n=1)
    sim.set_state(machines={FURNACE: 2}, stock={"stone-furnace": 0.0})
    step(sim, rm)
    step(sim, "wait", n=2)
    assert float(sim.machines[0, k]) == 1.0 and float(sim.stock[0, item]) == 0.0
    # a machine destroyed while the job runs (the enemy model does that): no refund, no machine out of nothing
    sim = lsim(sp, hand_table(ticks=(500.0, 500.0), ret=1.0), n=1)
    sim.set_state(machines={FURNACE: 1}, stock={"stone-furnace": 0.0})
    step(sim, rm)
    sim.machines[0, k] = 0.0
    step(sim, "wait", n=2)
    assert float(sim.machines[0, k]) == 0.0 and float(sim.stock[0, item]) == 0.0 and not bool(sim.pend_active.any())
    # a failed remove changes nothing; a drill's ore leaves its reach with it
    sim = lsim(sp, hand_table(ticks=(500.0, 500.0), p=0.0, ret=1.0), n=1)
    sim.set_state(machines={FURNACE: 2}, stock={"stone-furnace": 0.0})
    step(sim, sp.remove_slice.start + k)
    step(sim, "wait", n=2)
    assert float(sim.machines[0, k]) == 2.0 and float(sim.stock[0, item]) == 0.0
    kd = sp.kind_index[DRILL]
    sim = lsim(sp, hand_table(ticks=(500.0, 500.0), ret=1.0), n=1)
    sim.set_state(machines={DRILL: 2}, stock={"electric-mining-drill": 0.0})
    slot = float(sim.slot_ore[0, 0])
    assert float(sim.reach()[0, kd]) == 2 * slot
    step(sim, sp.remove_slice.start + kd)
    step(sim, "wait", n=2)
    assert float(sim.machines[0, kd]) == 1.0 and float(sim.reach()[0, kd]) == slot and float(sim.stock[0, sp.item_index["electric-mining-drill"]]) == 1.0


def test_under_bill_remove_pays_its_share_of_the_bill_whole_and_the_silo_is_never_removed(fullspec, rspec):
    sp = fullspec
    k, ix = sp.kind_index[FURNACE], sp.item_index
    bill = sp.kind_bill[k]
    assert bill[ix["stone-furnace"]] == 1 and bill[ix["inserter"]] == 3 and bill[ix["wooden-chest"]] == 2  # hand-worked in docs/MACRO_SPEC.md 10.3
    for ret in (1.0, 0.5, 0.7):
        sim = lsim(sp, hand_table(ticks=(500.0, 500.0), ret=ret), n=1)
        sim.set_state(machines={FURNACE: 2}, stock={n: 0.0 for n in sp.items})
        step(sim, "remove", FURNACE)
        step(sim, "wait", n=2)
        want = np.floor(ret * bill + 1e-4)  # whole items: floor of each item's share
        assert sim.stock[0].tolist() == want.tolist() and float(sim.machines[0, k]) == 1.0, ret
    # without ``bill`` the machine's item alone comes back (a BUILD without it takes nothing else of the cell): nothing is minted
    sim = lsim(rspec, hand_table(ticks=(500.0, 500.0), ret=1.0), n=1)
    sim.set_state(machines={FURNACE: 2}, stock={n: 0.0 for n in rspec.items})
    step(sim, "remove", FURNACE)
    step(sim, "wait", n=2)
    assert float(sim.stock.sum()) == 1.0 and float(sim.stock[0, rspec.item_index["stone-furnace"]]) == 1.0
    # the silo: the mask never offers it and the simulator refuses it
    silo = sp.kinds[int(sp.silo_kinds[0])].name
    sim = lsim(sp, hand_table(ticks=(500.0, 500.0)), n=1)
    sim.set_state(machines={silo: 1})
    assert not bool(sim.codec.action_mask(sim.raw())[0, sp.encode_action("remove", silo)])
    step(sim, "remove", silo, check=False)
    assert not bool(sim.last_valid[0]) and not bool(sim.pend_active[0]) and float(sim.machines[0, sp.kind_index[silo]]) == 1.0


def test_under_bill_a_build_takes_what_the_codec_plans_and_the_hand_crafts_lengthen_the_job(fullspec):
    sp = fullspec
    codec = MacroCodec(sp)
    k, ix = sp.kind_index[FURNACE], sp.item_index
    stock = {"stone-furnace": 1, "iron-plate": 60, "copper-plate": 30, "wood": 40}  # no inserter, no chest: both are crafted on the way
    for p in (1.0, 0.0):
        sim = lsim(sp, hand_table(ticks=(2000.0, 2000.0), p=p), codec=codec)
        sim.set_state(stock=stock, techs=list(sp.techs))
        assert bool(codec.action_mask(sim.raw())[0, sp.encode_action("build", FURNACE)])
        ok, consume, gain, seconds = codec.build_execute(sim.whole_stock(), sim.tech_done, torch.tensor([k]), sim._pole_need())
        assert bool(ok[0]) and float(seconds[0]) > 0 and float(consume[0, ix["iron-plate"]]) > 0 and float(consume[0, ix["wood"]]) > 0
        before = sim.stock.clone()
        step(sim, "build", FURNACE)
        assert torch.equal(before - sim.stock, consume)  # exactly the plan, nothing else (not the old machine + chest + poles)
        assert int(sim.pend_due[0]) == 2000 + round(float(seconds[0]) * TICKS_PER_SECOND)  # the crafts are part of the job
        assert torch.equal(sim.pend_items, consume) and torch.equal(sim.pend_gain, gain)
        step(sim, "wait", n=6)
        assert not bool(sim.pend_active[0])
        if p == 0.0:
            assert torch.equal(sim.stock, before) and float(sim.machines.sum()) == 0  # a failed job returns exactly what it took
        else:
            assert torch.equal(sim.stock, before - consume + gain) and float(sim.machines[0, k]) == 1.0  # the surplus of the crafts is the gain
    # the mask and the simulator agree on a bill that is not complete: nothing to craft the inserters from
    sim = lsim(sp, hand_table(), codec=codec)
    sim.set_state(stock={"stone-furnace": 1, "iron-plate": 1, "wood": 40}, techs=list(sp.techs))
    assert not bool(codec.action_mask(sim.raw())[0, sp.encode_action("build", FURNACE)])
    before = sim.stock.clone()
    step(sim, "build", FURNACE, check=False)
    assert not bool(sim.last_valid[0]) and torch.equal(sim.stock, before) and not bool(sim.pend_active[0])
    # the old clauses (machine + chest + poles) are gone under bill: a furnace and a chest in stock are not a bill
    sim.set_state(stock={"stone-furnace": 1, "wooden-chest": 2, "iron-plate": 0, "wood": 0})
    step(sim, "build", FURNACE, check=False)
    assert not bool(sim.last_valid[0])


def test_randomized_games_conserve_items_exactly(fullspec):
    """No machine can run (no ore, no fuel, no power), so the stockpile changes only through jobs; every env keeps a shadow ledger that
    is computed from the codec's own plan (independently of the simulator) and from the success draws it reads: -consume at the start
    of a BUILD, +consume on a failure, +gain on a success, +floor(share x bill) on a REMOVE.  The simulator's stock must equal it,
    exactly, in every step of 24 random games of 200 steps (random success draws, durations, WAIT_LONG)."""
    sp = fullspec
    codec = MacroCodec(sp)
    ret = 0.6
    sim = lsim(sp, hand_table(ticks=(200.0, 3500.0), p=0.5, ret=ret), n=24, seed=9, codec=codec, cfg=SimConfig())
    rich(sim)
    sim.set_state(stock={n: 0.0 for n in ("iron-ore", "copper-ore", "coal", "stone", "wood", "crude-oil", "solid-fuel")}, techs=list(sp.techs))
    sim.machines.zero_()
    sim.machines[:, sp.kind_index["lab"]] = 1  # a lab without research or power does nothing
    sim.S[:, sim.POOL0:sim.PAD] = 0.0
    env = MacroVecEnv(sim, codec, EnvConfig(max_steps=10**9, max_game_seconds=1e12))
    env._raw = sim.raw()
    env._state = codec.init_state(env._raw)
    obs, mask = env._observe()
    keep = torch.zeros(sp.n_actions, dtype=torch.bool)
    for sl in (slice(sp.A_WAIT, sp.A_WAIT_LONG + 1), sp.build_slice, sp.remove_slice):
        keep[sl] = True
    keep[sp.build_slice.start + sp.kind_index["offshore-pump"]] = False  # the one machine that runs without fuel or power: it makes water
    shadow = sim.stock.clone()
    kind_bill = torch.as_tensor(sp.kind_bill)
    g = torch.Generator().manual_seed(3)
    kinds_started = set()
    for _ in range(200):
        mask = mask & keep
        a = torch.multinomial(mask.float(), 1, generator=g)[:, 0]
        before = dict(active=sim.pend_active.clone(), start=sim.pend_start.clone(), items=sim.pend_items.clone(), ok=sim.pend_ok.clone(),
                      cls=sim.pend_cls.clone(), k=sim.pend_k.clone(), gain=sim.pend_gain.clone(), machines=sim.machines.clone())
        kind = sim.act_kind[a]
        ok, consume, gain, _ = codec.build_execute(sim.whole_stock(), sim.tech_done, kind, sim._pole_need())  # the plan, before the step
        is_build = sim.act_type[a] == 3
        obs, mask, reward, done, info = env.step(a)
        assert bool(sim.last_valid.all())
        shadow -= consume * is_build.float().unsqueeze(1)  # the bill leaves now
        kinds_started |= set(kind[is_build].tolist())
        fin = before["active"] & (~sim.pend_active | (sim.pend_start != before["start"]))  # the job of before finished in this step
        succ = fin & before["ok"]
        back = fin & ~before["ok"] & (before["cls"] == 0)
        stands = before["machines"].gather(1, before["k"].unsqueeze(1))[:, 0] >= 1
        refund = torch.floor(ret * kind_bill[before["k"]] + 1e-4)
        shadow += (before["items"] * back.float().unsqueeze(1) + before["gain"] * (succ & (before["cls"] == 0)).float().unsqueeze(1)
                   + refund * (succ & (before["cls"] == 2) & stands).float().unsqueeze(1))
        assert torch.equal(sim.stock, shadow)
    assert len(kinds_started) >= 5 and float(sim.machines.sum()) > 24 and int(sim.invalid_count.sum()) == 0


def test_connect_is_played_through_the_mask_and_pending_job_names_every_job(bspec):
    sp = bspec
    iron = sp.connect_items.index("iron-plate")
    codec = MacroCodec(sp)
    sim = lsim(sp, hand_table(ticks=(900.0, 900.0), p=1.0), codec=codec, n=2)
    sim.set_state(machines={FURNACE: 1}, techs=list(sp.techs))
    gear = next(k.name for k in sp.kinds if k.role == "crafter" and sp.kind_in[k.index, sp.item_index["iron-plate"]] > 0 and k.name != FURNACE)
    sim.set_state(0, machines={gear: 1})  # env 0: a maker and a user of iron plates stand; env 1: only the maker
    cn = sp.encode_action("connect", "iron-plate")
    raw = sim.raw()
    assert raw.connect_ok.shape == (2, len(sp.connect_items)) and raw.connect_ok.dtype == torch.bool and raw.connect_need.dtype == torch.float32
    assert raw.connect_ok[:, iron].tolist() == [True, False]  # a route needs a source and a starved target
    assert float(raw.connect_need.min()) >= 1.0 and bool((raw.connect_need == raw.connect_need.round()).all())
    assert raw.pending_job.tolist() == [PENDING_NONE] * 2
    need = int(raw.connect_need[0, iron])
    belt = sp.item_index["transport-belt"]
    assert need == math.ceil(math.exp((math.log(8.0) + math.log(89.0)) / 2)) == 27  # the prior has no figure: the tiles of the run, at the midpoint
    sim.set_state(stock={n: 0.0 for n in sp.items})
    sim.set_state(stock={"transport-belt": float(need + 3)})
    assert codec.action_mask(sim.raw())[:, cn].tolist() == [True, False]
    before = sim.stock.clone()
    step(sim, cn, check=False)
    assert sim.last_valid.tolist() == [True, False] and sim.pend_cls.tolist()[0] == 1
    assert float((before - sim.stock)[0, belt]) == need and float((before - sim.stock)[0].sum()) == need  # the pieces of the run, no more
    assert torch.equal(sim.stock[1], before[1])
    assert sim.raw().pending_job.tolist() == [cn, PENDING_NONE]  # the action id, CONNECT target included
    assert sim.raw().connect_need[0, iron] == need  # the same number the next step: the run is part of the env's state
    step(sim, "wait", n=2)
    assert sim.connected.tolist() == [1, 0] and sim.raw().pending_job.tolist() == [PENDING_NONE] * 2  # only the counter changes (docs/SIM.md 14.12)
    # a run is charged in pieces of the mover: short of one piece, the mask refuses and the simulator agrees
    sim.set_state(0, stock={"transport-belt": float(need - 1), "iron-plate": 0.0, "iron-gear-wheel": 0.0})
    assert not bool(codec.action_mask(sim.raw())[0, cn])
    step(sim, cn, check=False)
    assert not bool(sim.last_valid[0])
    # a failed job returns the pieces
    sim = lsim(sp, hand_table(ticks=(900.0, 900.0), p=0.0), codec=codec, n=1)
    sim.set_state(stock={n: 0.0 for n in sp.items})
    sim.set_state(machines={FURNACE: 1, gear: 1}, stock={"transport-belt": float(need)}, techs=list(sp.techs))
    step(sim, cn)
    assert float(sim.stock[0, belt]) == 0.0
    step(sim, "wait", n=2)
    assert float(sim.stock[0, belt]) == need and int(sim.connected[0]) == 0
    # the other jobs: BUILD and REMOVE with the bill, housekeeping, and the builder idle again
    sim = lsim(sp, hand_table(ticks=(900.0, 900.0)), codec=codec, n=1)
    sim.set_state(machines={FURNACE: 20}, stock={"stone-furnace": 1, "inserter": 5, "wooden-chest": 5}, techs=list(sp.techs))
    step(sim, "build", FURNACE)
    assert int(sim.raw().pending_job[0]) == sp.encode_action("build", FURNACE)
    step(sim, "wait", n=2)
    step(sim, "remove", FURNACE)
    assert int(sim.raw().pending_job[0]) == sp.encode_action("remove", FURNACE)
    sim = lsim(sp, hand_table(ticks=(900.0, 900.0), rates={"haul": 1.0}), codec=codec, n=1)  # housekeeping: 0.33 arrivals a minute
    sim.set_state(machines={FURNACE: 20})
    seen = set()
    for _ in range(40):
        step(sim, "wait_long")
        seen.add(int(sim.raw().pending_job[0]))
    assert PENDING_HOUSEKEEPING in seen and PENDING_NONE in seen  # the executor's own work, and a free builder


def test_the_run_of_connect_comes_from_the_table_or_a_seeded_draw_and_the_mask_and_the_charge_agree(bspec):
    sp = bspec
    iron, power, water = (sp.connect_items.index(x) for x in ("iron-plate", "power", "water"))
    # no figure in the table: tiles of a route in the SimConfig range per env and target, poles for power; fixed by the env's seed
    sim = lsim(bspec, hand_table(), n=64, seed=4, cfg=SimConfig())
    need0 = sim.raw().connect_need.clone()
    assert float(need0[:, iron].min()) >= 8 and float(need0[:, iron].max()) <= 89 and float(need0[:, iron].std()) > 5  # tiles, one draw per env
    assert float(need0[:, power].min()) >= 3 and float(need0[:, power].max()) <= 13  # SimConfig.pole_line["default"], the survey's poles
    assert float((need0[:, iron] - need0[:, water]).abs().max()) > 0  # another target, another run
    step(sim, "wait_long", n=3)
    assert torch.equal(sim.raw().connect_need, need0)  # the mask of every step reads what the charge will take
    again = lsim(bspec, hand_table(), n=64, seed=4, cfg=SimConfig())
    assert torch.equal(again.raw().connect_need, need0) and not torch.equal(lsim(bspec, hand_table(), n=64, seed=5, cfg=SimConfig()).raw().connect_need, need0)
    sim.reset(torch.tensor([0, 1]))
    assert not torch.equal(sim.raw().connect_need[:2], need0[:2]) and torch.equal(sim.raw().connect_need[2:], need0[2:])  # a new episode, a new run
    # a table with a figure: its mean of the mover in the machine count's bucket, times the spread; midpoint 1.0 with randomize off
    t = hand_table(edges=(10.0,), items={"transport-belt": 20.0, "pipe": 7.0})
    t.rows["connect"].items_mean["transport-belt"] = np.array([20.0, 40.0])
    t.hash = t.to_dict()["hash"]
    sim = lsim(bspec, t, n=2)
    sim.set_state(1, machines={FURNACE: 20})
    need = sim.raw().connect_need
    assert need[:, iron].tolist() == [20.0, 40.0] and float(need[0, water]) == 7.0  # (the pipe: fluid targets take pipes)
    sim = lsim(bspec, t, n=1, cfg=SimConfig(connect_spread=(2.0, 2.0)))
    assert float(sim.raw().connect_need[0, iron]) == 40.0
    for bad in ({"connect_tiles": (5.0, 2.0)}, {"connect_spread": 0.0}):
        with pytest.raises(ValueError):
            lsim(bspec, hand_table(), cfg=SimConfig(**bad))
    assert lsim(bspec, hand_table()).job_meta()["ranges"]["connect_tiles"] == [8.0, 89.0]  # the run model is part of what a header records


def test_every_job_is_played_and_completes_under_all_the_settings_on_both_variants(fullspec, bspec):
    for sp, table_seed in ((fullspec, 11), (bspec, 12)):
        sim = FactorySim(sp, 48, "cpu", SimConfig(), seed=table_seed, duration_table=DurationTable.load())
        rich(sim)
        sim.set_state(stock={"transport-belt": 120.0, "pipe": 40.0})
        types, env = play(sim, 300, seed=7)
        assert bool((types[[1, 2, 3, 4, 6]] > 0).all()) and (types[7] > 0 if sp.connect else types[7] == 0), types  # mine, craft, build, research, remove
        assert int(sim.invalid_count.sum()) == 0 and int(sim.hk_ticks.sum()) > 0
        assert float(sim.machines.sum()) > 0 and float(env.raw.skill_record[:, :, 4].sum()) > 10
        if sp.connect:
            assert int(sim.connected.sum()) > 0  # CONNECT started and completed
        assert bool((sim.pend_due[sim.pend_active] > sim.tick[sim.pend_active]).all())


# ============================================================================= a job completes inside the step
def furnace_game(lspec, scale, n=None, **cfg):
    """A burner furnace on iron ore, fuelled; the job that places it lasts 300 x scale ticks (scale per env); returns the simulator after
    the BUILD (30 ticks) and one WAIT_LONG (3600 ticks)."""
    n = n or len(scale)
    sim = lsim(lspec, hand_table(ticks=(300.0, 300.0)), n=n, **cfg)
    sim.set_state(stock={"stone-furnace": 1, "iron-ore": 5000, "coal": 500})
    sim.job_time_scale[:] = torch.tensor(scale, dtype=torch.float32)
    step(sim, "build", FURNACE)
    step(sim, "wait_long")
    return sim


def test_a_job_due_early_in_a_long_wait_gives_its_machine_the_output_of_the_rest_of_the_step(lspec):
    """The job is due at tick 300 (270 into the 3600-tick WAIT_LONG, which starts at tick 30): the machine is placed at the next
    sub-step boundary (a sub-step is 300 ticks) and works for 11 of the 12 sub-steps, 55 s; at 900 ticks (870 in) 9 sub-steps, 45 s; a job that
    comes due after the step gives nothing.  Before slice M2 the machine appeared at the end of the step: 0, 0, 0."""
    sim = furnace_game(lspec, [1.0, 3.0, 17.0])
    k, plate = lspec.kind_index[FURNACE], lspec.item_index["iron-plate"]
    rate = float(sim.A_out[k, plate])  # plates per machine-second, from the game data
    assert rate == pytest.approx(1 / 3.2)
    assert sim.produced[:, plate].tolist() == pytest.approx([55 * rate, 45 * rate, 0.0], rel=1e-4)
    assert sim.machines[:, k].tolist() == [1.0, 1.0, 0.0] and sim.pend_active.tolist() == [False, False, True]  # (5100 ticks: in the next step)
    assert float(sim.stock[0, lspec.item_index["iron-ore"]]) == pytest.approx(5000 - 55 * rate, rel=1e-5)
    assert float(sim.stock[0, lspec.item_index["stone-furnace"]]) == 0.0
    step(sim, "wait_long")  # the third job (due at 5100) comes due 1470 ticks into this step: boundary 5, so 7 sub-steps, 35 s
    assert float(sim.machines[2, k]) == 1.0 and float(sim.produced[2, plate]) == pytest.approx(35 * rate, rel=1e-4)
    assert float(sim.produced[0, plate]) == pytest.approx(115 * rate, rel=1e-4)


def test_mid_step_completion_is_the_same_in_the_compact_and_the_masked_scheme_and_in_a_mixed_batch(lspec):
    """Long actions among short ones are integrated alone (``compact_fraction``); a job that completes at sub-step 5 of a 12-sub-step
    WAIT_LONG must give the same state whether the batch is gathered (1.0) or integrated whole (0.0)."""
    outs = []
    for frac in (0.0, 1.0):
        sim = lsim(lspec, hand_table(ticks=(300.0, 300.0)), n=6, cfg=SimConfig.deterministic(compact_fraction=frac))
        sim.set_state(stock={"stone-furnace": 1, "iron-ore": 5000, "coal": 500})
        sim.job_time_scale[:] = torch.tensor([1.0, 5.0, 9.0, 1.0, 5.0, 40.0])
        step(sim, "build", FURNACE)
        a = torch.tensor([lspec.A_WAIT_LONG, lspec.A_WAIT_LONG, lspec.A_WAIT_LONG, lspec.A_WAIT, lspec.A_WAIT, lspec.A_WAIT_LONG])
        sim.step(a)
        sim.step(a)
        outs.append(sim)
    a, b = outs
    for name in ("machines", "pend_active", "pend_due", "tick", "electrified"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    for name in ("S", "produced", "consumed"):  # (a batched matmul of another size may sum in another order)
        assert torch.allclose(getattr(a, name), getattr(b, name), rtol=1e-5, atol=1e-3), name
    k, plate = lspec.kind_index[FURNACE], lspec.item_index["iron-plate"]
    assert float(a.produced[1, plate]) > float(a.produced[2, plate]) > 0  # an earlier job, more output
    assert float(a.machines[0, k]) == 1.0 and float(a.produced[3, plate]) > 0  # (WAIT: 600 ticks: the 300-tick job inside it too)


def test_a_drill_placed_inside_the_step_mines_for_the_rest_of_it_and_a_removed_one_stops(lspec, rspec):
    burner = "burner-mining-drill:iron-ore"
    drill, ore = lspec.kind_index[burner], lspec.item_index["iron-ore"]
    sim = lsim(lspec, hand_table(ticks=(300.0, 300.0)), n=1)
    sim.set_state(stock={"burner-mining-drill": 1, "wooden-chest": 1, "coal": 100, "iron-ore": 0}, techs=list(lspec.techs))
    step(sim, "build", burner)
    assert float(sim.reach()[0, drill]) == 0.0
    step(sim, "wait_long")
    rate = float(sim.A_out[drill, ore])
    # the slot's ore is in reach from the boundary (not a step later) and the drill mined from there: 55 s
    assert float(sim.machines[0, drill]) == 1.0 and float(sim.produced[0, ore]) == pytest.approx(55 * rate, rel=1e-4) and rate > 0
    assert float(sim.reach()[0, drill]) == pytest.approx(float(sim.slot_ore[0, 0]) * float(sim.burner_share[0]) - 55 * rate, rel=1e-4)
    sim = lsim(rspec, hand_table(ticks=(300.0, 300.0)), n=1)
    sim.set_state(machines={FURNACE: 1}, stock={"iron-ore": 5000, "coal": 500, "stone-furnace": 0})
    plate, k = rspec.item_index["iron-plate"], rspec.kind_index[FURNACE]
    rate = float(sim.A_out[k, plate])
    step(sim, "remove", FURNACE)
    step(sim, "wait_long")
    assert float(sim.machines[0, k]) == 0.0 and float(sim.stock[0, rspec.item_index["stone-furnace"]]) == 1.0
    assert float(sim.produced[0, plate]) == pytest.approx(5.5 * rate, rel=1e-4)  # it worked through the issue step (0.5 s) and the first sub-step of the WAIT (5 s)


def test_caps_off_is_the_codecs_none_the_simulator_overflows_nothing_and_the_default_still_caps(spec):
    from factorio_rl.sim import factory_sim
    sp = MacroSpec(spec.gd, caps_off=True)
    assert CAPS_OFF == factory_sim._BIG == 1e20 and bool((MacroCodec(sp).caps(torch.zeros(1, sp.n_kinds)) == CAPS_OFF).all())
    k, plate = sp.kind_index[FURNACE], sp.item_index["iron-plate"]
    res = {}
    for name, s_ in (("off", sp), ("capped", spec)):
        sim = FactorySim(s_, 2, "cpu", SimConfig.deterministic())
        sim.set_state(machines={FURNACE: 40}, stock={"iron-ore": 1e6, "coal": 1e5})
        cap = float(sim.codec.caps(sim.machines)[0, plate])
        for _ in range(12):
            sim.step(torch.full((2,), s_.A_WAIT_LONG))
            assert bool(torch.isfinite(sim.S).all()) and bool(torch.isfinite(sim.C).all()) and bool(torch.isfinite(sim.raw().stock).all())
        res[name] = (float(sim.stock[0, plate]), cap, float(sim.C[0, sim.cCAP][plate]))
    assert res["capped"][0] <= res["capped"][1] + 1e-3 and res["capped"][2] == res["capped"][1]  # the default stops at the cap
    assert res["off"][0] > 3 * res["capped"][1] and res["off"][2] == float(torch.tensor(CAPS_OFF))  # (1e20 in float32) caps_off: no cap, so the furnaces ran on
    # and under the job settings, with the production of the factory in the loop, nothing becomes inf or NaN
    full = MacroSpec(spec.gd, logistics="belts", remove=True, bill=True, builder_jobs=True, caps_off=True)
    sim = FactorySim(full, 24, "cpu", SimConfig(), seed=3, duration_table=DurationTable.load())
    rich(sim)
    sim.set_state(machines={FURNACE: 30}, stock={"iron-ore": 1e6, "coal": 1e5})
    play(sim, 120, seed=1)
    assert bool(torch.isfinite(sim.S).all()) and bool(torch.isfinite(sim.C).all()) and float(sim.S.max()) < 1e19


def test_the_digest_of_a_game_with_every_job_setting_is_pinned(bspec, fullspec):
    """The digests of the games of the settings (all RawObs fields, pending_job, connect_ok and connect_need too): there is no origin to
    record them from (the origin does not play these settings), so they pin THIS implementation: a later change to the job path (the
    bill, the run of CONNECT, mid-step completion, the refund) must change them on purpose."""
    table = DurationTable.load()
    assert table.hash == "812b17de7b3c"  # the stub prior the digests were recorded with
    got = {"inserters+remove+bill+jobs": digest(fullspec, duration_table=table, all_fields=True),
           "belts+remove+bill+jobs": digest(bspec, duration_table=table, all_fields=True)}
    assert got == JOB_DIGESTS, got
    assert digest(bspec, duration_table=table, all_fields=True, seed=32) != JOB_DIGESTS["belts+remove+bill+jobs"]
# ============================================================================= housekeeping occupies the builder
def test_housekeeping_arrivals_are_poisson_whatever_the_builder_does_and_wait_for_an_idle_one(lspec):
    """lambda = 2 arrivals of 300 ticks per one-minute step (haul, 100 machines, 1.2 per machine and hour): none is lost to a
    one-per-step cap, and the share of the builder they take is lambda x 300 / 3600 ticks = 1/6 exactly in expectation."""
    n, steps, rate, M, d = 4096, 20, 1.2, 100, 300.0
    lam = rate * M * 60 / 3600
    assert lam == pytest.approx(2.0)
    sim = lsim(lspec, hand_table(ticks=(d, d), rates={"haul": rate}), n, seed=1)
    sim.set_state(machines={FURNACE: M})
    step(sim, "wait_long", n=steps)
    assert float(sim.builder_busy_share().mean()) == pytest.approx(lam * d / 3600, abs=0.004)  # 0.1667; a one-per-step draw gives 0.1441
    assert bool((sim.hk_ticks == sim.occ_ticks).all()) and bool((sim.hk_ticks % 300 == 0).all())  # whole arrivals
    total = (sim.hk_ticks + sim.hk_backlog_ticks).float() / d  # arrivals so far (the last step's still wait in the pending job or the backlog)
    assert float(total.mean()) == pytest.approx(lam * steps, rel=0.01) and float(total.var()) == pytest.approx(lam * steps, rel=0.1)  # Poisson
    assert bool((sim.pend_cls[sim.pend_active] == 3).all())
    # arrivals are sorted into classes by the rates' shares, each with its own row
    t = hand_table(ticks=(100.0, 100.0), rates={"haul": 1.0, "refuel": 1.0})
    t.rows["refuel"].ticks_q[:] = 500.0
    t.hash = t.to_dict()["hash"]
    mix = lsim(lspec, t, n, seed=2)
    mix.set_state(machines={FURNACE: 60})
    step(mix, "wait_long")
    want = 2 * 60 * 60 / 3600 * (100 + 500) / 2  # ticks per env: arrivals (2 per machine-hour x 1 minute x 60) x the mean of the two rows
    assert float((mix.hk_ticks + mix.hk_backlog_ticks).float().mean()) == pytest.approx(want, rel=0.03)
    # more arrivals in a step than the slots drawn one by one: the rest enter at the row's mean, so the total stays right
    big = lsim(lspec, hand_table(ticks=(1000.0, 5000.0), rates={"haul": 600.0}), 512, seed=3)  # 100 machines: 1000 arrivals a minute
    big.set_state(machines={FURNACE: M})
    step(big, "wait_long")
    assert float((big.hk_ticks + big.hk_backlog_ticks).float().mean()) == pytest.approx(1000 * 3000, rel=0.02)


def test_a_strategist_that_builds_back_to_back_leaves_the_backlog_standing_not_dropped(lspec):
    """The design's rule: housekeeping runs when the builder is idle and the strategist started no job in its step.  A policy that
    builds every step therefore never gets it, but the work is not forgotten: it accumulates, and is done when the builder is let go."""
    n, steps = 2048, 10
    rate, M = 400.0, 100  # 5.6 arrivals of 2000 ticks per 30-tick step (the issue time of builder_jobs)
    t = hand_table(ticks=(30.0, 30.0), rates={"haul": rate})  # builds are over inside the step; a haul takes 2000 ticks
    t.rows["haul"].ticks_q[:] = 2000.0
    t.hash = t.to_dict()["hash"]
    busy = lsim(lspec, t, n, seed=4)
    busy.set_state(machines={FURNACE: M}, stock={"stone-furnace": 1000.0})
    lam_step = rate * M * 30 / 216000
    step(busy, "build", FURNACE, n=steps)
    assert int(busy.hk_ticks.sum()) == 0 and int(busy.occ_ticks.sum()) == n * steps * 30  # not one tick of housekeeping ran
    assert float(busy.hk_backlog_ticks.float().mean()) == pytest.approx(
        sum(rate * (M + k) * 30 / 216000 * 2000 for k in range(steps)), rel=0.03) and lam_step > 5  # (each build adds a machine, so a higher rate)
    t.rows["*"].ticks_q[:] = 3000.0  # a long job holds the builder: arrivals during it are kept, not dropped
    t.hash = t.to_dict()["hash"]
    slow = lsim(lspec, t, 1024, seed=5)
    slow.set_state(machines={FURNACE: M}, stock={"stone-furnace": 5.0})
    step(slow, "build", FURNACE)
    step(slow, "wait", n=4)  # 2430 ticks in all, the job runs to 3000
    assert bool(slow.pend_active.all()) and int(slow.hk_ticks.sum()) == 0
    assert float(slow.hk_backlog_ticks.float().mean()) == pytest.approx(rate * M * 2430 / 216000 * 2000, rel=0.02)
    step(busy, "wait")  # the strategist stops: the whole backlog becomes one job of the builder
    assert bool((busy.pend_cls == 3).all()) and bool((busy.hk_backlog_ticks == 0).all())
    assert float(busy.raw().builder_busy.mean()) > 100.0
    step(busy, "build", FURNACE, check=False)  # and a busy builder refuses the next build
    assert not bool(busy.last_valid.any())


def test_the_builders_busy_share_comes_out_of_the_arrival_rate_and_the_job_length(lspec):
    n, steps = 4096, 20
    t = hand_table(ticks=(600.0, 600.0), rates={"haul": 0.03})  # 3 arrivals per hour of 100 machines, 10 s each
    sim = lsim(lspec, t, n, seed=4)
    sim.set_state(machines={FURNACE: 100})
    step(sim, "wait_long", n=steps)
    lam = 3 / 60  # arrivals per one-minute step: Poisson, so the share is exactly lam x 600 / 3600 (the old one-per-step draw lost 2.4 %)
    assert float(sim.builder_busy_share().mean()) == pytest.approx(lam * 600 / 3600, abs=0.0004)
    assert bool((sim.hk_ticks == sim.occ_ticks).all())
    t = hand_table(ticks=(600.0, 600.0))  # no rates in the table: no housekeeping at all
    quiet = lsim(lspec, t, 64)
    quiet.set_state(machines={FURNACE: 100})
    step(quiet, "wait_long", n=5)
    assert int(quiet.occ_ticks.sum()) == 0 and not bool(quiet.pend_active.any()) and int(quiet.hk_backlog_ticks.sum()) == 0


def test_a_thin_bucket_borrows_and_every_draw_that_did_is_counted(lspec):
    t = hand_table(ticks=(500.0, 500.0), edges=(10.0,), n_jobs=[5, 100], min_jobs=30)
    t.rows["*"].ticks_q[1] = 2000.0  # the populated bucket
    t.hash = t.to_dict()["hash"]
    sim = lsim(lspec, t, n=3)
    sim.set_state(stock={"stone-furnace": 1})
    sim.set_state(1, machines={FURNACE: 20})  # env 0: no machines (bucket 0); env 1: 20 (bucket 1)
    sim.set_state(2, machines={FURNACE: 10})  # env 2: exactly on the edge: a bucket holds machines >= its lower edge
    step(sim, "build", FURNACE)
    assert sim.borrowed_draws.tolist() == [1, 0, 0] and sim.pend_due.tolist() == [2000] * 3  # bucket 0 drew from bucket 1
    assert sim.dur.report["borrowed_buckets"] > 0

# ============================================================================= fitting from job logs
def synth_records(n, seed=0, haul=0):
    """logi-job/2 records whose ticks follow a known law: a log-normal (sigma 0.3) around 800 / 1500 / 2600 ticks for fewer than 100,
    100 to 299 and 300 or more machines; 90 % connected below 300 machines, 70 % above."""
    g = np.random.default_rng(seed)
    recs = []
    for i in range(n + haul):
        m = int(g.integers(0, 400))
        med = 800.0 if m < 100 else 1500.0 if m < 300 else 2600.0
        ticks = int(round(med * math.exp(0.3 * g.standard_normal())))
        ok = g.random() < (0.9 if m < 300 else 0.7)
        recs.append({"format": JOBS_FORMAT, "job": i, "kind": (FURNACE, "lab")[i % 2], "t_start": 0.0, "t_end": ticks / 60.0, "ticks": ticks,
                     "anchor": [1, 2], "anchor_dist": 10.0, "store_dist": 20.0, "machines_at_start": m, "walk_ticks": 100, "walk_tiles": 15.0,
                     "trips": 1, "placements": 4 + (i % 3), "removed": 0, "invalid": 0, "items_spent": {"inserter": 2 + i % 2},
                     "clearing": {"trees": 0, "rocks": 0}, "skill_hash": "oracle", "window": 14, "level": 4,
                     "status": "connected" if ok else "failed", "fail_reason": None if ok else "no space",
                     "job_eta": float(g.uniform(0.2, 1.0)), "flow": 0.5, "ideal": 0.6, **({"job_type": "haul"} if i >= n else {})})
    return recs


def write_jobs(path, recs):
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")


def test_fit_durations_recovers_the_distribution_that_generated_the_log(lspec, tmp_path):
    write_jobs(tmp_path / "a.jobs.jsonl", synth_records(12000, seed=1, haul=300))
    recs = load_jobs(tmp_path / "a.jobs.jsonl", items=lspec.item_index, kinds=lspec.kind_index)  # the log passes the real parser
    t = fit_table(recs, n_buckets=4, min_jobs=30, machine_hours=1500.0)
    assert t.label == "measured" and t.n_buckets == 4
    assert np.allclose(t.bucket_edges, [100, 200, 300], atol=8)  # quantiles of the pooled machines_at_start (uniform 0..399)
    z = np.array([D.NormalDist().inv_cdf(float(x)) for x in np.clip(np.arange(NQ) / (NQ - 1), 0.02, 0.98)])
    row = t.rows["*"]
    for b, med in ((0, 800.0), (2, 1500.0), (3, 2600.0)):  # (bucket 1 straddles the cut at 100 as far as its edge drifts)
        want = med * np.exp(0.3 * z)
        assert np.allclose(row.ticks_q[b, 2:-2], want[2:-2], rtol=0.07), (b, row.ticks_q[b, 2:-2] / want[2:-2])
    assert row.p_success[0] == pytest.approx(0.9, abs=0.04) and row.p_success[3] == pytest.approx(0.7, abs=0.05)
    assert row.n_jobs.sum() == 12000 and row.placements_mean[0] == pytest.approx(5.0, abs=0.1)
    assert row.items_mean["inserter"][0] == pytest.approx(2.5, abs=0.1) and row.eta_q.shape == (4, NQ)
    assert FURNACE in t.rows and "lab" in t.rows and t.rows[FURNACE].n_jobs.sum() == 6000  # one row per kind of the log, and the pool
    assert t.rows["haul"].rate_per_machine_hour == pytest.approx(300 / 1500.0) and "refuel" not in t.rows
    assert fit_table(recs, machine_hours=None).rows["haul"].rate_per_machine_hour is None  # no exposure, no rate
    b = D.BoundDurations(t, lspec, "cpu")  # and the simulator can use it: the log's kinds have their own rows
    assert b.report["kind_rows"] == 2 and b.report["pooled_rows"] == lspec.n_kinds - 2 and "refuel" in b.report["housekeeping_rate_missing"]
    with pytest.raises(DurationError):
        fit_table([r for r in recs if r.get("job_type") == "haul"])  # no build job: no pooled row


def test_the_fit_leaves_timeouts_out_keeps_failed_jobs_apart_and_the_simulator_draws_them_so(lspec):
    recs = synth_records(6000, seed=3)
    for r in recs:
        if r["status"] == "failed":
            r["ticks"] *= 3  # a failed job is a slow one in this log
    for r in recs[::50]:
        if r["status"] == "connected":
            r.update(status="partial", fail_reason="half done")
    recs += [{**recs[0], "status": "timeout", "fail_reason": "cap", "ticks": 10 ** 6, "job": 9000 + i} for i in range(300)]
    t = fit_table(recs, n_buckets=3)
    row = t.rows["*"]
    assert int(row.n_timeout.sum()) == 300 and int(row.n_jobs.sum()) == 6000  # counted, and in no other number
    assert float(row.ticks_q.max()) < 1e5 and float(row.ticks_q_fail.max()) < 1e5
    assert bool((row.ticks_q_fail[:, 16] > 1.8 * row.ticks_q[:, 16]).all())  # the failed ones are slower than the connected ones
    assert 0.005 < float(row.p_partial[0]) < 0.03 and float(row.p_success.max()) < 0.95
    assert all(not r.p_partial is None for r in t.rows.values())
    again = DurationTable.from_dict(json.loads(json.dumps(t.to_dict())))  # survives the file
    assert np.array_equal(again.rows["*"].ticks_q_fail, row.ticks_q_fail) and np.array_equal(again.rows["*"].n_timeout, row.n_timeout)
    # the simulator: a job that does not connect draws from the failed-job quantiles
    tab = hand_table(ticks=(100.0, 100.0), p=0.5)
    tab.rows["*"].ticks_q_fail = np.full((1, NQ), 5000.0)
    tab.hash = tab.to_dict()["hash"]
    sim = lsim(lspec, tab, n=512, seed=6)
    sim.set_state(stock={"stone-furnace": 1})
    step(sim, "build", FURNACE)
    assert bool((sim.pend_due[sim.pend_ok] == 100).all()) and bool((sim.pend_due[~sim.pend_ok] == 5000).all())
    assert 100 < int(sim.pend_ok.sum()) < 412


def test_the_fit_script_writes_a_table_the_loader_and_the_checker_accept(tmp_path, lspec):
    spec_ = importlib.util.spec_from_file_location("fit_durations", ROOT / "scripts" / "fit_durations.py")
    mod = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mod)
    write_jobs(tmp_path / "x.jobs.jsonl", synth_records(900, seed=2))
    out = tmp_path / "t.json"
    assert mod.main([str(tmp_path / "x.jobs.jsonl"), "--out", str(out), "--buckets", "3", "--min-jobs", "20", "--executor-commit", "abc1234",
                     "--param", "place_ticks=120"]) == 0
    t = DurationTable.load(out)
    assert t.header["executor_commit"] == "abc1234" and t.header["executor_params"] == {"place_ticks": 120.0} and t.header["n_jobs"] == 900
    assert t.header["jobs_hash"] == hashlib.sha256((tmp_path / "x.jobs.jsonl").read_bytes()).hexdigest()[:12] and t.min_jobs == 20
    assert mod.main(["--check", str(out)]) == 0
    sim = lsim(lspec, t, n=8)  # drawn from the measured table without error
    sim.set_state(stock={"stone-furnace": 1})
    step(sim, "build", FURNACE)
    assert bool((sim.pend_due >= 1).all())
    out.write_text(out.read_text().replace('"label": "measured"', '"label": "prior"'))
    with pytest.raises(DurationError, match="hash"):
        mod.main(["--check", str(out)])


# ============================================================================= what checkpoints and headers record
def test_the_tables_hash_and_the_ranges_are_recorded_and_a_mismatch_warns(lspec, fspec):
    a, b = lsim(lspec, hand_table(ticks=(1.0, 2.0))), lsim(lspec, hand_table(ticks=(1.0, 3.0)), job_time_scale=(1.0, 2.0))
    ma, mb = a.job_meta(), b.job_meta()
    assert ma["duration_table"] == {"hash": a.duration_table.hash, "label": "measured", "format": D.FORMAT, "min_jobs": 1, "n_buckets": 1}
    assert ma["ranges"]["job_time_scale"] == [1.0, 1.0] and mb["ranges"]["job_time_scale"] == [1.0, 2.0]
    assert D.mismatch_warnings(ma, ma) == [] and D.mismatch_warnings(None, None) == []
    msgs = D.mismatch_warnings(ma, mb)
    assert len(msgs) == 2 and "duration table" in msgs[0] and "duration ranges" in msgs[1]
    with pytest.warns(UserWarning, match="checkpoint: duration table"):
        D.warn_on_mismatch(ma, mb)
    flat = FactorySim(fspec, 1, "cpu", SimConfig.deterministic()).job_meta()
    assert "no table (flat build time)" in D.mismatch_warnings(flat, ma)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        D.warn_on_mismatch(ma, ma)
    assert a.spec.fingerprint == lspec.fingerprint != fspec.fingerprint == "cf2b31eaa26b"  # the table is not part of the spec fingerprint; the setting is

# ============================================================================= robustness and cost
def test_fuzz_with_the_prior_table_housekeeping_and_a_builder_busy_mask(lspec):
    """Random valid actions, the builder-busy clause of slice N emulated on the mask (BUILD off while busy): every action is accepted,
    the pending slot stays consistent, stocks stay whole and non-negative, jobs and housekeeping do happen."""
    from test_sim import rich_state
    lcodec = MacroCodec(lspec)
    sim = FactorySim(lspec, 48, "cpu", SimConfig(), seed=11, duration_table=DurationTable.load())
    rich_state(sim, lspec, seed=2)
    env = MacroVecEnv(sim, lcodec, EnvConfig(max_steps=10**9, max_game_seconds=1e12))
    env._raw = sim.raw()
    env._state = lcodec.init_state(env._raw)
    obs, mask = env._observe()
    bs = lspec.build_slice
    g = torch.Generator().manual_seed(7)
    for i in range(300):
        mask = mask.clone()
        mask[:, bs] &= (env.raw.builder_busy == 0).unsqueeze(1)  # stands in for slice N's mask clause
        a = torch.multinomial(mask.float(), 1, generator=g)[:, 0]
        obs, mask, reward, done, info = env.step(a)
        assert bool(sim.last_valid.all()), [lspec.describe_action(int(x)) for x in a[~sim.last_valid]]
        assert bool(torch.isfinite(obs).all()) and float(sim.S.min()) >= 0.0 and float(sim.machines.min()) >= 0.0
        assert bool((sim.pend_due[sim.pend_active] > sim.tick[sim.pend_active]).all())  # a pending job is not yet due
        assert bool((sim.pend_cls <= 3).all()) and float(env.raw.builder_busy.min()) >= 0.0
        assert bool((env.raw.stock == torch.where(sim.is_fluid, env.raw.stock, env.raw.stock.floor())).all())
    rec = env.raw.skill_record
    assert float(rec[:, :, 4].sum()) > 10 and float(rec[:, :, 0].min()) >= 0 and float(rec[:, :, 0].max()) <= 1.0  # builds were drawn
    assert int(sim.hk_ticks.sum()) > 0 and int(sim.invalid_count.sum()) == 0 and float(sim.builder_busy_share().max()) <= 1.0


def test_no_job_code_loops_over_environments_or_syncs_with_the_host():
    """The job functions, and every ``if self._jobs`` branch and ``... if self._jobs else ...`` expression added to step, _apply_actions,
    _finish, raw and reset, contain no Python loop over the batch and no host synchronisation (``.item()``, ``nonzero``, ``tolist``,
    ``float(`` / ``int(`` of a tensor).  The one exception is ``_housekeeping_draw``: ``torch.poisson`` needs the CPU generator, so it
    copies the [B] rates to the host and the counts back, as every step's ``torch.rand`` draw already does."""
    import ast
    import re
    import textwrap
    bad = r"\brange\(|\.tolist\(\)|\.item\(\)|nonzero|\.any\(\)|float\(|\bint\("

    def clean(src, name, cpu_ok=False):
        pat = bad if cpu_ok else bad + r"|\.cpu\(\)"
        assert not re.search(pat, src), (name, re.search(pat, src).group())
        for node in ast.walk(ast.parse(textwrap.dedent(src))):
            if isinstance(node, ast.For):  # only over a literal tuple (the names of five tensors), never over the batch
                assert isinstance(node.iter, ast.Tuple), (name, ast.dump(node.iter)[:80])
            assert not isinstance(node, (ast.While, ast.comprehension)), name

    for fn in (FactorySim._start_jobs, FactorySim._complete_jobs, FactorySim._housekeeping_draw, FactorySim._housekeeping_take,
               FactorySim._job_resolve, FactorySim._plan_completion, FactorySim._job_edge, FactorySim._pending_job, FactorySim._connect_view,
               D.BoundDurations.bucket, D.BoundDurations.ticks, quantile_at):
        clean(inspect.getsource(fn), fn.__name__, cpu_ok=fn is FactorySim._housekeeping_draw)
    seen = 0
    for fn in (FactorySim.step, FactorySim._apply_actions, FactorySim._prepare, FactorySim._substep, FactorySim._finish, FactorySim.raw, FactorySim.reset):
        src = textwrap.dedent(inspect.getsource(fn))
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, (ast.If, ast.IfExp)) and ast.unparse(node.test) == "self._jobs":
                parts = node.body if isinstance(node, ast.If) else [node.body]
                for p in parts:
                    clean(ast.unparse(p), fn.__name__ + ": the self._jobs branch")
                    seen += 1
    assert seen >= 10  # step, _apply_actions (two), _prepare, _substep, _finish (two), raw (three), reset: the branches were really found


def best_step_time(sim, a, reps=4, steps=12):
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(steps):
            sim.step(a)
        out.append((time.perf_counter() - t0) / steps)
    return min(out)


def test_a_step_with_the_table_costs_a_small_factor_of_a_step_without(fspec, lspec):
    """Smoke bound on cpu at 512 envs (the 4096-env figures of docs/SIM.md section 14.8 come from scripts/sim_bench.py)."""
    from test_sim import rich_state
    n = 512
    plain = FactorySim(fspec, n, "cpu", SimConfig(), seed=3)
    tab = FactorySim(lspec, n, "cpu", SimConfig(), seed=3, duration_table=DurationTable.load())
    for s in (plain, tab):
        rich_state(s, lspec, seed=2)
    a = torch.full((n,), lspec.A_WAIT_LONG, dtype=torch.long)
    for s in (plain, tab):
        s.step(a)  # warm up
    ratio = best_step_time(tab, a) / best_step_time(plain, a)
    assert ratio < 4.0, ratio


# ============================================================================= the codec's mask and the simulator (slice N's clauses)
def test_the_codec_masks_build_and_remove_while_the_builder_is_busy(rspec):
    codec = MacroCodec(rspec)
    sim = lsim(rspec, hand_table(ticks=(3000.0, 3000.0)))
    sim.set_state(machines={FURNACE: 2}, stock={"stone-furnace": 3})
    free = codec.action_mask(sim.raw())[0]
    build, remove = rspec.encode_action("build", FURNACE), rspec.encode_action("remove", FURNACE)
    assert bool(free[build]) and bool(free[remove])
    step(sim, "build", FURNACE)
    busy = codec.action_mask(sim.raw())[0]
    assert float(sim.raw().builder_busy[0]) > 0 and not bool(busy[rspec.build_slice].any()) and not bool(busy[rspec.remove_slice].any())
    assert bool(busy[rspec.A_WAIT]) and float(sim.raw().t[0]) == rspec.action_durations[build] / TICKS_PER_SECOND  # (the issue time of N)


def test_the_simulator_plays_the_real_remove_action_of_the_spec(rspec):
    sim = lsim(rspec, hand_table(ticks=(500.0, 500.0)))
    assert rspec.remove_slice == slice(rspec.A_LAUNCH + 1, rspec.A_LAUNCH + 1 + rspec.n_kinds)
    k = rspec.kind_index[FURNACE]
    sim.set_state(machines={FURNACE: 2})
    step(sim, "remove", FURNACE)
    step(sim, "wait", n=3)
    assert float(sim.machines[0, k]) == 1.0
    assert rspec.decode_action(rspec.encode_action("remove", FURNACE)) == ("remove", FURNACE)
# ============================================================================= throughput (python tests/test_sim_durations.py --envs 4096 --device cuda)
def bench(n: int, device: str, steps: int = 60, warmup: int = 15) -> dict:
    """Env-steps per second of ``FactorySim.step`` + ``raw`` alone (the mask and the sampling are not timed), uniformly random valid
    actions from a rich state, as scripts/sim_bench.py's number (a): the default spec, the logistics variant with the flat BUILD time
    (no table), and the variant with the shipped prior table (BUILD off while the builder is busy, as slice N's mask will have it)."""
    base = MacroSpec()
    out = {}
    for name, sp, tab in (("default", base, None), ("variant, flat", MacroSpec(base.gd, logistics="inserters"), None),
                          ("variant, table", MacroSpec(base.gd, logistics="inserters", builder_jobs=True), DurationTable.load()),
                          ("belts, remove, bill, table", MacroSpec(base.gd, logistics="belts", remove=True, bill=True, builder_jobs=True), DurationTable.load())):
        codec = MacroCodec(sp, device)
        sim = FactorySim(sp, n, device, SimConfig(), seed=0, codec=codec, duration_table=tab)
        _rich_fast(sim, sp)
        gen = torch.Generator(device=device).manual_seed(0)
        total = 0.0
        for i in range(warmup + steps):
            raw = sim.raw()
            mask = codec.action_mask(raw)
            if tab is not None:
                mask[:, sp.build_slice] &= (raw.builder_busy == 0).unsqueeze(1)
            a = torch.multinomial(mask.float(), 1, generator=gen)[:, 0]
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            sim.step(a)
            sim.raw()
            if device == "cuda":
                torch.cuda.synchronize()
            if i >= warmup:
                total += time.perf_counter() - t0
        out[name] = {"env_steps_per_s": round(n * steps / total), "ms_per_step": round(1e3 * total / steps, 2)}
    return out


def _rich_fast(sim, sp):  # the vectorised rich state of scripts/sim_bench.py (rich_state of test_sim loops over envs)
    B, dev = sim.num_envs, sim.device
    g = torch.Generator().manual_seed(1)
    sim.tech_done[:] = (torch.rand(B, sp.n_techs, generator=g) < 0.9).to(dev)
    m = torch.floor(torch.rand(B, sp.n_kinds, generator=g) * 3.0)
    m[:, torch.as_tensor(sp.silo_kinds)] = 0.0
    sim.machines[:] = m.to(dev)
    sim.refill_reach()
    sim.stock[:] = torch.floor(torch.rand(B, sp.n_items, generator=g) * 80.0).to(dev)
    sim.stock[:, sp.item_index["coal"]] = 300.0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=60)
    args = ap.parse_args()
    print(json.dumps({"envs": args.envs, "device": args.device, **bench(args.envs, args.device, args.steps)}, indent=1))