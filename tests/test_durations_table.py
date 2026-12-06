"""The table and its fit: three populations, each borrowing on its own count (docs/SIM.md section 14.2; issue 24, findings D1, D4, D5, D7 to D10).

No game needed.  What this file pins, apart from the reference games of ``tests/test_sim_durations.py`` (the co-owner's layer):

* a kind or class whose jobs ALL time out has a row and binds its own success rate (D1);
* the success durations of a bucket come only from buckets that have successes, the failure durations from failures, the rates from every
  job, each on its own count (D4, D5, D9), and the report says where a quantity was borrowed, per quantity (D7);
* a table the simulator cannot run on is a ``DurationError``, not a wrong game (D8); the pieces of a CONNECT run come from connected runs (D10);
* a randomized property over random job logs, checked against an oracle written from the log, not from ``durations.py``;
* the shipped prior binds bit for bit as it did before the three-population rule.
"""
from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
import pytest
import torch

from factorio_rl.sim import FactorySim, SimConfig, durations as D
from factorio_rl.sim.durations import JOB_CLASSES, NQ, DurationError, DurationTable, build_prior, content_hash, fit_table
from factorio_rl.spec import MacroSpec

FURNACE = "stone-furnace:iron-plate"
DRILL = "electric-mining-drill:iron-ore"


@pytest.fixture(scope="module")
def spec():
    return MacroSpec()


@pytest.fixture(scope="module")
def lspec(spec):
    return MacroSpec(spec.gd, logistics="inserters", builder_jobs=True)


@pytest.fixture(scope="module")
def bspec(spec):
    return MacroSpec(spec.gd, logistics="belts", remove=True, bill=True, builder_jobs=True)


def jobs(kind, machines, ok=0, bad=0, cut=0, ok_ticks=600, bad_ticks=600, partial=0, job_type=None, spent=None, **extra):
    """Records of one kind (or class) at one machine count: ``ok`` that connected, ``bad`` that failed, ``partial`` that ended partial, ``cut`` that
    timed out.  (Only the fields ``fit_table`` reads, and what ``extra`` adds: it ignores the rest.)"""
    out = []
    for st, n, tk in (("connected", ok, ok_ticks), ("failed", bad, bad_ticks), ("partial", partial, bad_ticks), ("timeout", cut, 10 ** 6)):
        for _ in range(n):
            r = {"kind": kind, "machines_at_start": machines, "status": st, "ticks": tk, "placements": 4,
                 "items_spent": dict(spent if spent is not None else {"inserter": 2}), "job_eta": None, **extra}
            if job_type:
                r["job_type"] = job_type
            out.append(r)
    return out


def lsim(sp, table, n=1, seed=0):
    return FactorySim(sp, n, "cpu", SimConfig.deterministic(), seed=seed, duration_table=table)


def build_once(sim, kind):
    sim.set_state(stock={"electric-mining-drill": 1, "wooden-chest": 1, "small-electric-pole": 50, "stone-furnace": 1})
    sim.step(torch.full((sim.num_envs,), sim.spec.encode_action("build", kind), dtype=torch.long))
    assert bool(sim.last_valid.all())


def bind(table, sp):
    return D.BoundDurations(table, sp, "cpu")


# ============================================================================= D1: a row of timeouts
def test_d1_a_kind_whose_jobs_all_time_out_has_a_row_and_binds_its_own_success_rate(lspec):
    """200 jobs that all time out next to furnace builds that connect: the rate is 0, not the pooled row's 1.0 (it had no row)."""
    t = fit_table(jobs(FURNACE, 5, 300) + jobs(DRILL, 5, cut=200), n_buckets=1, min_jobs=30)
    row = t.rows[DRILL]
    assert row.p_success.tolist() == [0.0] and row.n_timeout.tolist() == [200] and row.n_jobs.tolist() == [0] and row.n_ticks.tolist() == [0]
    b = bind(t, lspec)
    assert b.pok[lspec.kind_index[DRILL]].tolist() == [0.0] and b.pok[lspec.kind_index[FURNACE]].tolist() == [1.0]
    assert DRILL in b.report["row_fallbacks"]  # its durations are the pooled row's (it has none)
    assert torch.equal(b.tq[lspec.kind_index[DRILL]], b.tq[lspec.kind_index[FURNACE]])
    sim = lsim(lspec, t, n=64, seed=3)
    build_once(sim, DRILL)
    assert not bool(sim.pend_ok.any())  # no draw connects


def test_d1_a_class_whose_jobs_all_time_out_binds_its_own_rate_and_one_failure_does_not_flip_it(lspec):
    for extra, want in ((jobs("-", 5, cut=200, job_type="connect"), 0.0),
                        (jobs("-", 5, bad=1, cut=200, job_type="connect"), 0.0),
                        (jobs("-", 5, ok=25, cut=200, job_type="connect"), 25 / 225)):
        t = fit_table(jobs(FURNACE, 5, 300) + extra, n_buckets=1, min_jobs=30)
        b = bind(t, lspec)
        assert float(b.pok[b.row_connect, 0]) == pytest.approx(want), want
        assert "connect" not in b.report["class_rows_missing"]
    t = fit_table(jobs(FURNACE, 5, 300), n_buckets=1, min_jobs=30)  # no connect job at all: the pooled rate stands, as before
    assert "connect" in bind(t, lspec).report["class_rows_missing"]


def test_d1_timeouts_alone_make_a_row_in_every_bucket_and_a_log_of_timeouts_is_still_refused():
    t = fit_table(jobs(FURNACE, 5, 100) + jobs(FURNACE, 500, 100) + jobs(DRILL, 500, cut=50), n_buckets=2, min_jobs=30)
    assert t.rows[DRILL].p_success.tolist() == [0.0, 0.0] and t.rows[DRILL].n_timeout.tolist() == [0, 50]
    assert t.rows[DRILL].to_dict()["n_ticks"] == [0, 0]
    with pytest.raises(DurationError, match="every job timed out"):
        fit_table(jobs(DRILL, 5, cut=50), n_buckets=1)
    with pytest.raises(DurationError, match="pooled"):  # no build finished, though a connect job did
        fit_table(jobs(DRILL, 5, cut=50) + jobs("-", 5, ok=40, job_type="connect"), n_buckets=1)


# ============================================================================= D4: success durations of a bucket that never connected
def test_d4_a_bucket_never_draws_success_durations_from_a_neighbour_that_never_connected(lspec):
    """DRILL: bucket 0 (no machines) 100 jobs of which 21 connected (5000 ticks); bucket 1 (500 machines) 100 failures of 50 ticks, none connected.
    Bucket 0 keeps its own rate 0.21 and borrows its success durations: from a source that HAS successes (the pooled row), not from bucket 1's
    failures (21 % of the builds used to succeed in 50 ticks)."""
    recs = jobs(DRILL, 0, 21, 79, ok_ticks=5000, bad_ticks=700) + jobs(DRILL, 500, 0, 100, bad_ticks=50)
    recs += jobs(FURNACE, 0, 300, ok_ticks=5000) + jobs(FURNACE, 500, 300, ok_ticks=5000)
    t = fit_table(recs, n_buckets=2, min_jobs=30)
    row = t.rows[DRILL]
    assert row.n_ticks.tolist() == [21, 0] and row.p_success[0] == pytest.approx(0.21) and row.p_success[1] == 0.0
    b = bind(t, lspec)
    k = lspec.kind_index[DRILL]
    assert float(b.pok[k, 0]) == pytest.approx(0.21) and float(b.pok[k, 1]) == 0.0  # the rates are the kind's own
    assert float(b.tq[k].min()) == 5000.0 and float(b.tq[k].max()) == 5000.0  # the successes took 5000, in both buckets
    sim = lsim(lspec, t, n=2000, seed=4)
    build_once(sim, DRILL)
    assert 0.15 < float(sim.pend_ok.float().mean()) < 0.27 and bool((sim.pend_due[sim.pend_ok] >= 5000).all())


def test_d4_the_success_durations_come_from_the_nearest_bucket_of_the_kind_that_has_successes_then_the_pool(lspec):
    recs = jobs(DRILL, 0, 100, ok_ticks=1000) + jobs(DRILL, 50, 0, 100, bad_ticks=10) + jobs(DRILL, 500, 3, 97, ok_ticks=9000, bad_ticks=10)
    recs += jobs(FURNACE, 0, 300, ok_ticks=2000) + jobs(FURNACE, 50, 300, ok_ticks=2000) + jobs(FURNACE, 500, 300, ok_ticks=2000)
    t = fit_table(recs, n_buckets=3, min_jobs=30)
    b = bind(t, lspec)
    k = lspec.kind_index[DRILL]
    assert b.tq[k, :, 0].tolist() == [1000.0, 1000.0, 1000.0]  # the one bucket of the kind with 30 successes, whatever lies between
    assert b.pok[k].tolist() == pytest.approx([1.0, 0.0, 0.03])
    assert b.borrowed_by["success_ticks"][k].tolist() == [False, False, True]  # (bucket 1 never connects: nothing to borrow for)


def test_d4_a_table_whose_pool_has_no_bucket_of_successes_is_refused(lspec):
    with pytest.raises(DurationError, match="no bucket"):
        bind(fit_table(jobs(FURNACE, 5, 10, 200), n_buckets=1, min_jobs=30), lspec)  # 210 jobs, 10 connected: no success duration to lend


# ============================================================================= D5: failure durations on the count of failures
def test_d5_a_kind_that_mostly_fails_keeps_its_measured_failure_durations_and_borrows_the_successes(lspec):
    """DRILL: 5 connected (600) and 95 failed (3000) of 100: the failures are its own (3000), the 5 successes are too few and come from the pool
    (600); the pool's own failures (the furnaces', 400) are not drawn instead of the drill's (1549 against 3000 measured)."""
    recs = jobs(DRILL, 5, 5, 95, ok_ticks=600, bad_ticks=3000) + jobs(FURNACE, 5, 300, 100, ok_ticks=600, bad_ticks=400)
    t = fit_table(recs, n_buckets=1, min_jobs=30)
    b = bind(t, lspec)
    k = lspec.kind_index[DRILL]
    assert float(b.tqf[k].min()) == 3000.0 and float(b.tqf[k].max()) == 3000.0
    assert float(b.tq[k].min()) == 600.0 and float(b.tq[k].max()) == 600.0
    assert float(b.pok[k, 0]) == pytest.approx(0.05)
    by = {q: bool(b.borrowed_by[q][k, 0]) for q in D.BoundDurations.QUANTITIES}
    assert by == {"rate": False, "success_ticks": True, "failure_ticks": False, "placements": False, "items": False}
    sim = lsim(lspec, t, n=2000, seed=5)
    build_once(sim, DRILL)
    assert bool((sim.pend_due[~sim.pend_ok] == 3000).all()) and bool((sim.pend_due[sim.pend_ok] == 600).all())


def test_d5_failures_are_borrowed_on_their_own_count_not_on_the_successes(lspec):
    """A bucket with 100 successes and 3 failures (under ``min_fail``) keeps its successes and its own 3 failures (the seventh review: a
    neighbour that follows another law is not a better source), counted as borrowed because they are thin (nothing else of the bucket is)."""
    recs = jobs(DRILL, 0, 100, 3, ok_ticks=700, bad_ticks=111) + jobs(DRILL, 500, 10, 90, ok_ticks=800, bad_ticks=222)
    recs += jobs(FURNACE, 0, 300, 100, ok_ticks=900, bad_ticks=333) + jobs(FURNACE, 500, 500, 100, ok_ticks=900, bad_ticks=333)  # (more up there: the edge)
    t = fit_table(recs, n_buckets=2, min_jobs=30)
    assert t.bucket_edges.tolist() == [500.0]
    b = bind(t, lspec)
    k = lspec.kind_index[DRILL]
    assert b.tq[k, 0, 0] == 700.0 and b.tq[k, 1, 0] == 700.0  # bucket 1 has 10 successes: it reads bucket 0's
    assert b.tqf[k, 1, 0] == 222.0  # bucket 1 has 90 failures of its own
    assert b.tqf[k, 0].tolist() == [111.0] * NQ  # bucket 0 has 3 (< 5): its own, not bucket 1's 222
    assert not torch.equal(b.tqf[k, 0], b.tqf[lspec.kind_index[FURNACE], 0])  # (and not the pool's, whose failures took 333)
    assert b.borrowed_by["failure_ticks"][k].tolist() == [True, False] and b.borrowed_by["success_ticks"][k].tolist() == [False, True]
    assert b.borrowed_by["rate"][k].tolist() == [False, False] and b.borrowed[k].tolist() == [True, True]


# ============================================================================= D7: a truthful report
def test_d7_a_row_that_falls_back_to_the_pooled_row_is_borrowed_and_counted(lspec):
    recs = jobs(FURNACE, 5, 5) + jobs(DRILL, 5, 300, 30)  # the furnace row: 5 jobs, under min_jobs 30 everywhere
    t = fit_table(recs, n_buckets=1, min_jobs=30)
    b = bind(t, lspec)
    kf, kd = lspec.kind_index[FURNACE], lspec.kind_index[DRILL]
    assert bool(b.borrowed[kf, 0]) and not bool(b.borrowed[kd, 0])
    assert FURNACE in b.report["row_fallbacks"] and DRILL not in b.report["row_fallbacks"]
    rep = b.report
    assert rep["borrowed"]["rate"] >= 1 and rep["borrowed"]["success_ticks"] >= 1 and rep["borrowed"]["placements"] >= 1
    assert rep["borrowed_buckets"] >= 1 and FURNACE in rep["row_fallbacks_by"]["success_ticks"]
    assert FURNACE in rep["row_fallbacks_by"]["failure_ticks"]  # (the pooled rate 0.9 can fail: its failure durations are the pool's too)
    assert DRILL not in rep["row_fallbacks_by"]["rate"] and DRILL not in rep["row_fallbacks_by"]["failure_ticks"]
    sim = lsim(lspec, t, n=2)
    build_once(sim, FURNACE)
    assert sim.borrowed_draws.tolist() == [1, 1]  # (0 before: only a bucket read from another bucket of its row counted)
    sim = lsim(lspec, t, n=2)
    build_once(sim, DRILL)
    assert sim.borrowed_draws.tolist() == [0, 0]


def test_d7_the_report_counts_each_quantity_of_a_well_measured_table_as_not_borrowed(lspec):
    recs = jobs(FURNACE, 5, 80, 40, bad_ticks=300) + jobs(DRILL, 5, 80, 40, bad_ticks=300)
    b = bind(fit_table(recs, n_buckets=1, min_jobs=30), lspec)
    assert b.report["borrowed_buckets"] == 0 and all(v == 0 for v in b.report["borrowed"].values()) and b.report["row_fallbacks"] == []
    assert not bool(b.borrowed.any())


# ============================================================================= D8: what the simulator cannot run on is refused
def good_table(lspec):
    return fit_table(jobs(FURNACE, 5, 80, 40) + jobs(DRILL, 5, 80, 40) + jobs("-", 5, 40, 5, job_type="connect"), n_buckets=1, min_jobs=30)


def test_d8_a_sum_of_shares_above_one_is_refused(lspec):
    t = good_table(lspec)
    t.rows["*"].p_success[:] = 0.8
    t.rows["*"].p_partial[:] = 0.5
    with pytest.raises(DurationError, match="p_success \\+ p_partial"):
        bind(t, lspec)


def test_d8_more_jobs_behind_the_durations_than_jobs_is_refused(lspec):
    t = good_table(lspec)
    t.rows[DRILL].n_ticks = t.rows[DRILL].n_jobs + 1
    with pytest.raises(DurationError, match="n_ticks"):
        bind(t, lspec)


def test_d8_a_row_for_a_name_the_spec_does_not_have_is_refused_and_a_role_or_a_class_is_not(lspec):
    t = good_table(lspec)
    t.rows["stone-furnace:no-such-recipe"] = copy.deepcopy(t.rows["*"])
    with pytest.raises(DurationError, match="no-such-recipe"):
        bind(t, lspec)
    t = good_table(lspec)
    t.rows["role:lab"] = copy.deepcopy(t.rows["*"])  # a role of the prior's
    bind(t, lspec)


def test_d8_a_duration_above_the_maximum_is_refused_not_a_job_of_one_tick(lspec):
    """A float32 above 9.2e18 wraps to the smallest int64 in the simulator's rounding and ``clamp(min=1)`` made the job last ONE tick."""
    assert float(torch.round(torch.tensor([1e19])).long()[0]) < 0  # the cause
    for field in ("ticks_q", "ticks_q_fail"):
        t = good_table(lspec)
        getattr(t.rows["*"], field)[:] = 1e19
        with pytest.raises(DurationError, match="MAX_TICKS"):
            bind(t, lspec)
        with pytest.raises(DurationError, match="MAX_TICKS"):  # and in a file
            doc = t.to_dict()
            DurationTable.from_dict(json.loads(json.dumps(doc)))
    t = good_table(lspec)
    t.rows["*"].ticks_q[:] = D.MAX_TICKS  # the maximum itself is a job
    bind(t, lspec)


@pytest.mark.parametrize("bad", [5.0, "abc", "12", None, [[1.0, 2.0]], [1.0, "x"], {"a": 1}])
def test_d8_bucket_edges_that_are_no_list_of_numbers_are_a_duration_error(lspec, bad):
    t = good_table(lspec)
    t.bucket_edges = bad
    with pytest.raises(DurationError):
        bind(t, lspec)
    doc = good_table(lspec).to_dict()
    doc["bucket_edges"] = bad
    doc["hash"] = content_hash(doc)
    with pytest.raises(DurationError):
        DurationTable.from_dict(json.loads(json.dumps(doc)))


# ============================================================================= D9: each quantity reads its own source
def two_bucket_log():
    """DRILL in two buckets, every quantity with its own population: the rate over all jobs, the successes, the failures, the placements."""
    a = jobs(DRILL, 0, ok=6, bad=2, partial=2, cut=0, ok_ticks=111, bad_ticks=11, placements=1)  # 10 jobs: thin everywhere
    b = jobs(DRILL, 500, ok=60, bad=20, partial=20, cut=10, ok_ticks=222, bad_ticks=22, placements=7)  # 110 jobs
    f = jobs(FURNACE, 0, 300, 100, ok_ticks=999, bad_ticks=99, placements=3) + jobs(FURNACE, 500, 300, 100, ok_ticks=999, bad_ticks=99, placements=3)
    return a + b + f


def test_d9_every_quantity_of_a_thin_bucket_is_read_from_the_source_of_its_own_count(lspec):
    t = fit_table(two_bucket_log(), n_buckets=2, min_jobs=30)
    row = t.rows[DRILL]
    assert row.n_jobs.tolist() == [10, 100] and row.n_timeout.tolist() == [0, 10] and row.n_ticks.tolist() == [6, 60]
    b = bind(t, lspec)
    k = lspec.kind_index[DRILL]
    assert b.pok[k].tolist() == pytest.approx([60 / 110, 60 / 110])  # p_success of bucket 1, over its 110 jobs
    assert b.ppart[k].tolist() == pytest.approx([20 / 110, 20 / 110])  # p_partial of the same source (not the bucket's own 0.2 and not 0)
    assert b.tq[k, :, 0].tolist() == [222.0, 222.0]  # success durations
    # failure durations: bucket 1's own (40 jobs of 22 ticks and its 10 timeouts at the 10**6 they cost); bucket 0 (4 failures) its own 11 ticks
    assert b.tqf[k, 1, 0] == 22.0 and b.tshare[k, 1] == pytest.approx(10 / 50) and b.tcap[k, 1] == 10 ** 6  # (40 failures of 22 ticks, 10 timeouts at the cap)
    assert b.tqf[k, 0, 0] == 11.0 and b.tshare[k, 0] == 0.0  # bucket 0 (4 failures < 5): its own, thin
    assert b.plc[k].tolist() == [7.0, 7.0]
    assert b.borrowed[k].tolist() == [True, False]
    for q in b.borrowed_by:
        assert b.borrowed_by[q][k].tolist() == [True, False] or q == "items", q


def test_d9_the_union_of_the_borrowed_quantities_is_the_flag_of_the_draw(lspec):
    """Bucket 0 of the kind has everything of its own except one quantity at a time: that alone marks its draws as borrowed."""
    for ok, bad, flag in ((100, 100, False), (100, 4, True), (5, 100, True)):  # (successes, failures): failure durations / success durations thin
        recs = jobs(DRILL, 0, ok, bad, ok_ticks=300, bad_ticks=40) + jobs(DRILL, 500, 100, 100, ok_ticks=300, bad_ticks=40)
        recs += jobs(FURNACE, 0, 200, 50) + jobs(FURNACE, 500, 200, 50)
        b = bind(fit_table(recs, n_buckets=2, min_jobs=30), lspec)
        k = lspec.kind_index[DRILL]
        assert bool(b.borrowed[k, 0]) is flag and not bool(b.borrowed[k, 1])


# ============================================================================= D10: the connect row from connected runs
def test_d10_the_pieces_of_a_run_of_every_class_come_from_the_connected_runs(lspec):
    recs = jobs(FURNACE, 5, 40)
    conn = (jobs("-", 5, 30, job_type="connect", spent={"transport-belt": 30}) + jobs("-", 5, 30, job_type="connect", spent={"pipe": 20})
            + jobs("-", 5, 30, job_type="connect", spent={"small-electric-pole": 12}))
    stopped = (jobs("-", 5, bad=40, job_type="connect", spent={"transport-belt": 4}) + jobs("-", 5, partial=40, job_type="connect", spent={"pipe": 2}))
    row = fit_table(recs + conn + stopped, n_buckets=1, min_jobs=10).rows["connect"]
    assert float(row.items_mean["transport-belt"][0]) == 30.0 and float(row.items_mean["pipe"][0]) == 20.0
    assert float(row.items_mean["small-electric-pole"][0]) == 12.0
    assert float(fit_table(recs + stopped, n_buckets=1, min_jobs=10).rows["connect"].items_mean["transport-belt"][0]) == 0.0  # none connected: none


# ============================================================================= the fit tolerates what it does not read
def test_fit_table_ignores_fields_of_a_record_it_does_not_read(lspec):
    """The real builder will add planned-against-actual ticks per phase to a job record: ``fit_table`` does not read them (docs/SIM.md 14.2 says
    where they would enter) and the table is the one of the log without them."""
    plain = jobs(FURNACE, 5, 80, 40) + jobs(DRILL, 5, 80, 40)
    rich = [{**r, "phases": [{"name": "walk", "planned_ticks": 10, "actual_ticks": 14}], "planned_ticks": 700, "future_field": {"a": [1]}} for r in plain]
    assert fit_table(rich, n_buckets=1).hash == fit_table(plain, n_buckets=1).hash


# ============================================================================= the prior binds as it always did
def test_the_shipped_prior_binds_to_its_own_numbers_and_borrows_nothing(spec):
    """By value (no pinned digest): every bound array of a job class row is the table's own row, every kind's is one of the table's rows, the
    edges are the table's, and nothing is borrowed.  (The prior is format 1 and counts nothing: every quantity is populated.)  That the bound
    arrays are those of master e995dd6 was compared array by array when this was written, in the commit message."""
    t = DurationTable.load()
    assert t.hash == "812b17de7b3c" and t.version == 1
    f32 = lambda x: np.asarray(x, np.float64).astype(np.float32)
    for logi in ("inserters", "belts"):
        sp = MacroSpec(spec.gd, logistics=logi, remove=True, bill=True, builder_jobs=True)
        b = bind(t, sp)
        assert not bool(b.borrowed.any()) and b.report["borrowed_buckets"] == 0 and b.report["row_fallbacks"] == []
        assert np.array_equal(b.edges.numpy(), f32(t.bucket_edges)) or np.array_equal(b.edges.numpy(), np.asarray(t.bucket_edges))
        K = sp.n_kinds
        for i, name in enumerate(JOB_CLASSES):
            r = t.rows[name]
            for bk in range(t.n_buckets):
                assert np.array_equal(b.tq[K + i, bk].numpy(), f32(r.ticks_q[bk])), (name, bk)
                want_f = r.ticks_q_fail if r.ticks_q_fail is not None else r.ticks_q
                assert np.array_equal(b.tqf[K + i, bk].numpy(), f32(want_f[bk])), (name, bk)
                assert float(b.pok[K + i, bk]) == pytest.approx(float(r.p_success[bk]), abs=1e-7), (name, bk)
        cands = [t.rows[n] for n in t.rows if n == "*" or n.startswith("role:")]
        for k in range(K):
            for bk in range(t.n_buckets):
                assert any(np.array_equal(b.tq[k, bk].numpy(), f32(r.ticks_q[bk])) and float(b.pok[k, bk]) == pytest.approx(float(r.p_success[bk]), abs=1e-7)
                           for r in cands), (k, bk)


# ============================================================================= the property: random logs against an oracle written from the log
SUCC_LO, SUCC_HI = 2000, 9000  # the ticks of a connected job; a failed one takes 20 to 800: the two populations are told apart by their range
FAIL_LO, FAIL_HI = 20, 800
PROFILES = {  # share of (connected, failed, partial, timeout)
    "mixed": (0.45, 0.3, 0.1, 0.15), "mostly_fail": (0.06, 0.8, 0.04, 0.1), "all_fail": (0.0, 0.9, 0.1, 0.0), "all_timeout": (0.0, 0.0, 0.0, 1.0),
    "mostly_ok": (0.9, 0.05, 0.0, 0.05), "mostly_timeout": (0.1, 0.1, 0.0, 0.8)}


def random_log(g, names):
    levels = sorted(int(x) for x in g.choice([0, 3, 15, 60, 250], size=int(g.integers(1, 5)), replace=False))
    recs = []
    owners = [(str(n), None) for n in g.choice(names, size=int(g.integers(1, 5)), replace=False)] + \
             [("-", c) for c in JOB_CLASSES if g.random() < 0.4]
    for kind, cls in owners:
        prof = PROFILES[str(g.choice(sorted(PROFILES)))]
        for m in levels:
            n = int(g.choice([0, 4, 12, 25, 45, 90]))
            for st in g.choice(["connected", "failed", "partial", "timeout"], size=n, p=prof):
                tk = int(g.integers(SUCC_LO, SUCC_HI)) if st == "connected" else int(g.integers(FAIL_LO, FAIL_HI)) if st != "timeout" else 10 ** 6
                r = {"kind": kind, "machines_at_start": m, "status": str(st), "ticks": tk, "placements": int(g.integers(1, 9)),
                     "items_spent": {"inserter": 2}, "job_eta": None}
                if cls:
                    r["job_type"] = cls
                recs.append(r)
    anchor = names[0]  # the pool always has something to lend somewhere: 45 successes and 15 failures at the highest machine count
    recs += [{"kind": anchor, "machines_at_start": levels[-1], "status": "connected" if i < 45 else "failed", "ticks":
              int(g.integers(SUCC_LO, SUCC_HI)) if i < 45 else int(g.integers(FAIL_LO, FAIL_HI)), "placements": 4, "items_spent": {}, "job_eta": None}
             for i in range(60)]
    return recs


class Oracle:
    """What a bound row must read, from the log alone (nothing of ``durations.py``): per quantity the own bucket if it has ``min_jobs`` of the
    quantity's count, else (rates, success durations, placements) the nearest such bucket of the row, else the pooled builds' nearest bucket
    that has them; the failure durations in between take the row's own failures pooled over its buckets (the timeouts are failures, at
    their ticks); the pool stands only where ``min_jobs`` finished jobs stand behind its rate and failures."""

    def __init__(self, recs, edges, min_jobs, min_fail=D.DEFAULT_MIN_FAIL):
        self.edges, self.nb, self.mj, self.mf = np.asarray(edges), len(edges) + 1, min_jobs, min_fail
        self.typ = lambda r: r.get("job_type", "build")
        builds = [r for r in recs if self.typ(r) == "build"]
        self.pool = self.stats(builds)
        for b, s in enumerate(self.pool):  # the pool stands where finished jobs do, or the jobs of the kinds other than its largest
            per_kind = {}
            for r in builds:
                if int(np.searchsorted(self.edges, r["machines_at_start"], side="right")) == b:
                    per_kind[r["kind"]] = per_kind.get(r["kind"], 0) + 1
            s["stands"] = s["jobs"] >= min_jobs or s["all"] - max(per_kind.values(), default=0) >= min_jobs
        self.recs = recs

    def stats(self, sel):
        d = [{"all": 0, "succ": [], "fail": [], "jobs": 0, "plc": []} for _ in range(self.nb)]
        for r in sel:
            s = d[int(np.searchsorted(self.edges, r["machines_at_start"], side="right"))]
            s["all"] += 1
            if r["status"] != "timeout":
                s["jobs"] += 1
                s["plc"].append(r["placements"])
            if r["status"] == "connected":
                s["succ"].append(r["ticks"])
            else:
                s["fail"].append(r["ticks"])  # a timeout is a failure that cost its ticks
        return d

    def own(self, name):
        return self.stats([r for r in self.recs if (self.typ(r) == "build" and r["kind"] == name) or self.typ(r) == name])

    def nearest(self, rows, b, ok):
        cand = [i for i, s in enumerate(rows) if ok(s)]
        return rows[cand[int(np.argmin([abs(i - b) for i in cand]))]] if cand else None

    def source(self, own, b, count, pool_needs_finished=False):
        """The stats of the source bucket of ``b``: the own bucket or the nearest own bucket with ``min_jobs``, else the row's jobs of all its
        buckets summed if they number ``min_jobs``, then the pool (which, for the rate and the failures, needs its evidence)."""
        s = self.nearest(own, b, lambda s: count(s) >= self.mj)
        if s is not None:
            return s
        if sum(count(x) for x in own) >= self.mj:
            return {"all": sum(x["all"] for x in own), "succ": [v for x in own for v in x["succ"]], "fail": [v for x in own for v in x["fail"]],
                    "jobs": sum(x["jobs"] for x in own), "plc": [v for x in own for v in x["plc"]], "stands": True}
        return self.nearest(self.pool, b, lambda s: count(s) >= self.mj and (not pool_needs_finished or s["stands"]))

    def failure_range(self, own, b, is_pool_row):
        """(min, max) of the failure ticks that bucket ``b`` may draw from, or None (nothing measured: the success durations): the own bucket
        if it has any failure (the pool's own buckets stand only where finished jobs do), else the nearest own bucket with ``min_fail``,
        else the nearest with any, else the pool's nearest bucket with ``min_fail`` where the pool stands."""
        own = self.pool if is_pool_row else own
        ok = lambda s, k: len(s["fail"]) >= k and (not is_pool_row or s["stands"])
        if ok(own[b], 1):
            return min(own[b]["fail"]), max(own[b]["fail"])
        s = self.nearest(own, b, lambda s: ok(s, self.mf)) or self.nearest(own, b, lambda s: ok(s, 1))
        if s is not None:
            return min(s["fail"]), max(s["fail"])
        s = self.nearest(self.pool, b, lambda s: len(s["fail"]) >= self.mf and s["stands"])
        return None if s is None else (min(s["fail"]), max(s["fail"]))


def test_property_random_logs_bind_each_quantity_from_its_own_population(lspec):
    names = [k.name for k in lspec.kinds][:6]
    N, checked, skipped, own_rates, thin_rates, mixed_cells = 5000, 0, 0, 0, 0, 0
    for seed in range(120):
        g = np.random.default_rng(seed)
        recs = random_log(g, names)
        mj = int(g.choice([10, 20, 30]))
        t = fit_table(recs, n_buckets=int(g.integers(1, 5)), min_jobs=mj)
        orc = Oracle(recs, t.bucket_edges, mj, t.min_fail)
        try:
            b = bind(t, lspec)
        except DurationError:  # (the pooled builds have no bucket with min_jobs successes: refused, and the oracle agrees)
            assert all(len(s["succ"]) < mj for s in orc.pool), seed
            skipped += 1
            continue
        gen = torch.Generator().manual_seed(seed)
        owners = [(lspec.kind_index[n], n, False) for n in names] + [(lspec.n_kinds + JOB_CLASSES.index(c), c, c in D.HOUSEKEEPING) for c in JOB_CLASSES]
        for r, name, hk in owners:
            own = orc.own(name)
            is_pool_row = sum(s["all"] for s in own) == 0  # (no job of the kind or class: no row, the pooled one stands in)
            for bk in range(b.nb):
                where = f"seed {seed} row {name} bucket {bk}"
                src = orc.source(own, bk, lambda s: s["all"], pool_needs_finished=True)  # the rate: every job of the bucket
                measured = len(src["succ"]) / src["all"]
                assert float(b.pok[r, bk]) == pytest.approx(measured, abs=1e-6), where
                if own[bk]["all"] >= mj:  # a bucket with min_jobs jobs of any outcome binds its OWN rate, within the sampling error of 5000 draws
                    own_rates += 1
                    assert src is own[bk]
                    drawn = float((torch.rand(N, generator=gen) < b.pok[r, bk]).float().mean())
                    assert abs(drawn - len(own[bk]["succ"]) / own[bk]["all"]) < 4.5 * (0.25 / N) ** 0.5, where
                else:
                    thin_rates += 1
                sp = orc.source(own, bk, lambda s: len(s["succ"]))
                pl = orc.source(own, bk, lambda s: s["jobs"])
                assert pl is not None and float(b.plc[r, bk]) == pytest.approx(np.mean(pl["plc"]), rel=1e-5), where
                fr = orc.failure_range(own, bk, is_pool_row)
                u = torch.rand(N, generator=gen)
                row_t, bk_t = torch.full((N,), r, dtype=torch.long), torch.full((N,), bk, dtype=torch.long)
                lo_f, hi_f = fr if fr is not None else (min(sp["succ"]), max(sp["succ"]))
                if hk and float(b.pok[r, bk]) < 1.0:  # an arrival of housekeeping draws from tq alone: tq is the mixture of all its outcomes
                    lo_f, hi_f = min(min(sp["succ"]), lo_f), max(max(sp["succ"]), hi_f)
                    s = b.ticks(row_t, bk_t, u, torch.ones(N, dtype=torch.bool))
                    assert float(s.min()) >= lo_f - 1e-3 and float(s.max()) <= hi_f + 1e-3, where
                elif float(b.pok[r, bk]) > 0.0:  # a success duration is drawn from the successes of its source, never from a population without
                    assert sp is not None, where
                    lo, hi = min(sp["succ"]), max(sp["succ"])
                    s = b.ticks(row_t, bk_t, u, torch.ones(N, dtype=torch.bool))
                    assert float(s.min()) >= lo - 1e-3 and float(s.max()) <= hi + 1e-3 and float(s.min()) >= SUCC_LO - 1e-3, where
                if float(b.pok[r, bk]) < 1.0:  # a failure duration: the failures of its source (a timeout is one), else the success durations
                    f = b.ticks(row_t, bk_t, u, torch.zeros(N, dtype=torch.bool))
                    assert float(f.min()) >= lo_f - 1e-3 and float(f.max()) <= hi_f + 1e-3, where
                    mixed_cells += all(len(s["fail"]) < t.min_fail for s in own) and sum(len(s["fail"]) for s in own) >= 1 and not is_pool_row
                checked += 1
    assert skipped <= 12 and checked > 2000 and own_rates > 300 and thin_rates > 300 and mixed_cells > 10, (skipped, checked, own_rates, thin_rates, mixed_cells)


# ============================================================================= review of dc77c76: the rate source against the placements source
def test_review_the_partial_share_follows_the_rate_source_not_the_placements_source(lspec):
    """A bucket of 50 jobs of which 40 timed out has its OWN rate (50 jobs of any outcome) but only 10 jobs behind its placements: its p_partial
    is its own share over the 50 (0.1) while its placements are the neighbour's.  (A ``ppart`` read from the placements source gave 0.2.)"""
    a = jobs(DRILL, 0, ok=5, partial=5, cut=40, ok_ticks=111, bad_ticks=11, placements=1)
    b = jobs(DRILL, 500, ok=60, bad=20, partial=20, ok_ticks=222, bad_ticks=22, placements=7)
    f = jobs(FURNACE, 0, 300, 100, ok_ticks=999, bad_ticks=99, placements=3) + jobs(FURNACE, 500, 300, 100, ok_ticks=999, bad_ticks=99, placements=3)
    t = fit_table(a + b + f, n_buckets=2, min_jobs=30)
    assert t.bucket_edges.tolist() == [500.0] and t.rows[DRILL].n_jobs.tolist() == [10, 100]
    bd = bind(t, lspec)
    k = lspec.kind_index[DRILL]
    assert bd.ppart[k].tolist() == pytest.approx([5 / 50, 20 / 100])  # its own share in bucket 0, not the neighbour's 0.2
    assert bd.pok[k].tolist() == pytest.approx([5 / 50, 60 / 100])
    assert bd.plc[k].tolist() == [7.0, 7.0]  # the placements are the neighbour's: 10 jobs are too few
    assert bd.borrowed_by["rate"][k].tolist() == [False, False] and bd.borrowed_by["placements"][k].tolist() == [True, False]


# ============================================================================= review: the degraded mode, names of the game data, bucket edges
def test_review_names_of_the_game_data_are_accepted_for_a_variant_the_spec_lacks_and_listed_unused(spec, lspec):
    turret = next(k.name for k in MacroSpec(spec.gd, defence=True).kinds if k.name not in lspec.kind_index)
    t = good_table(lspec)
    t.rows[turret] = copy.deepcopy(t.rows["*"])  # the turret builds of a defence game, bound to the default variant
    b = bind(t, lspec)
    assert b.report["unused_rows"] == [turret]
    assert bind(good_table(lspec), lspec).report["unused_rows"] == []
    t.rows["gun-turret:typo"] = copy.deepcopy(t.rows["*"])  # a name that is no kind of the game data at all
    with pytest.raises(DurationError, match="typo"):
        bind(t, lspec)


def test_review_a_pool_without_successes_binds_only_in_the_degraded_mode_and_says_so(lspec):
    prior = DurationTable.load()
    log = jobs(FURNACE, 5, 8, 2) + jobs(DRILL, 5, 3, 7)  # 20 jobs, 11 connected: min_jobs 30 is met by nothing
    with pytest.raises(DurationError, match="no bucket"):
        bind(fit_table(log, n_buckets=1, min_jobs=30), lspec)
    t = fit_table(log, n_buckets=1, min_jobs=30, prior_successes=True)
    assert t.header[D.PRIOR_SUCCESSES_KEY] == prior.hash == "812b17de7b3c"
    b = bind(t, lspec)
    k = lspec.kind_index[FURNACE]
    assert b.report["prior_successes"] == prior.hash
    assert torch.equal(b.tq[k, 0], torch.as_tensor(prior.rows["*"].ticks_q[0], dtype=torch.float32))  # the prior's pooled successes (bucket of 0 machines)
    assert float(b.pok[k, 0]) == pytest.approx(11 / 20)  # the rate is the pool's measured, thin as it is
    for q in ("success_ticks", "rate", "placements"):
        assert bool(b.borrowed_by[q][k, 0]), q
    assert bool(b.borrowed[k, 0]) and b.report["borrowed"]["success_ticks"] > 0
    t.header[D.PRIOR_SUCCESSES_KEY] = "000000000000"  # a prior that is not the shipped one
    with pytest.raises(DurationError, match="prior"):
        bind(t, lspec)
    ok = fit_table(jobs(FURNACE, 5, 80, 40) + jobs(DRILL, 5, 80, 40), n_buckets=1, min_jobs=30, prior_successes=True)  # a pool that has them
    assert bind(ok, lspec).report["prior_successes"] is None and not bool(bind(ok, lspec).borrowed.any())


def test_review_the_fit_script_binds_before_it_writes_and_the_flag_is_the_only_way_round(tmp_path):
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    sp1 = importlib.util.spec_from_file_location("fit_durations_r", root / "scripts" / "fit_durations.py")
    script = importlib.util.module_from_spec(sp1)
    sp1.loader.exec_module(script)
    sp2 = importlib.util.spec_from_file_location("test_sim_durations_r", root / "tests" / "test_sim_durations.py")
    td = importlib.util.module_from_spec(sp2)
    sp2.loader.exec_module(td)
    td.write_jobs(tmp_path / "early.jobs.jsonl", td.synth_records(10, seed=2))  # tonight's first log: 10 jobs
    out = tmp_path / "t.json"
    args = [str(tmp_path / "early.jobs.jsonl"), "--out", str(out), "--buckets", "1", "--min-jobs", "30", "--specs", "inserters"]
    assert script.main(args) == 2 and not out.exists()  # refused at fit time, nothing written
    assert script.main(args + ["--prior-successes"]) == 0
    t = DurationTable.load(out)
    assert t.header[D.PRIOR_SUCCESSES_KEY] == DurationTable.load().hash


def edge_log(frac, n=600, seed=0):
    """The reviewer's log: finished jobs at 1 to 49 machines, timeouts at 100 to 300, ``frac`` of the jobs timing out."""
    g = np.random.default_rng(seed)
    return [{"kind": FURNACE, "machines_at_start": int(g.integers(100, 301)), "status": "timeout", "ticks": 10 ** 6, "placements": 4,
             "items_spent": {}, "job_eta": None} if g.random() < frac else
            {"kind": FURNACE, "machines_at_start": int(g.integers(1, 50)), "status": "connected", "ticks": 600, "placements": 4,
             "items_spent": {}, "job_eta": None} for _ in range(n)]


def test_review_timeouts_do_not_crowd_the_duration_buckets():
    """Edges over every job (the first version) left the finished jobs 5, 4 and 2 of 6 buckets at 20, 50 and 80 % timeouts; the edges of the
    finished jobs plus at most two above them leave them all 6 (docs/SIM.md 14.2)."""
    for frac, before_want in ((0.2, 5), (0.5, 4), (0.8, 2)):
        recs = edge_log(frac)
        fin = np.array([r["machines_at_start"] for r in recs if r["status"] != "timeout"], float)
        m_all = np.array([r["machines_at_start"] for r in recs], float)
        old = np.unique(np.quantile(m_all, np.arange(1, 6) / 6))
        old = old[old > m_all.min()]
        occupied = lambda e: int((np.bincount(np.searchsorted(e, fin, side="right"), minlength=len(e) + 1) > 0).sum())
        assert occupied(old) == before_want, frac
        t = fit_table(recs, n_buckets=6, min_jobs=30)
        assert occupied(t.bucket_edges) == 6 and len(t.bucket_edges) <= 5 + 2, frac
        to = np.array([r["machines_at_start"] for r in recs if r["status"] == "timeout"])
        assert (np.searchsorted(t.bucket_edges, to, side="right") >= 6).all()  # the timeouts sit in the (at most two) buckets above the finished ones
        assert int(t.rows["*"].n_timeout.sum()) == len(to)


def test_review_the_fit_never_pools_two_executors(tmp_path):
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    sp1 = importlib.util.spec_from_file_location("fit_durations_x", root / "scripts" / "fit_durations.py")
    script = importlib.util.module_from_spec(sp1)
    sp1.loader.exec_module(script)
    sp2 = importlib.util.spec_from_file_location("test_sim_durations_x", root / "tests" / "test_sim_durations.py")
    td = importlib.util.module_from_spec(sp2)
    sp2.loader.exec_module(td)
    recs = td.synth_records(600, seed=3)
    for i, r in enumerate(recs):  # the real builder's records carry the executor and per-phase ticks (fields the fit ignores)
        if i % 2:
            r.update(executor="e3", phases=[{"name": "walk", "planned_ticks": 10, "actual_ticks": 12}])
    td.write_jobs(tmp_path / "mixed.jobs.jsonl", recs)
    out = tmp_path / "t.json"
    base = [str(tmp_path / "mixed.jobs.jsonl"), "--out", str(out), "--buckets", "2", "--min-jobs", "20", "--specs", "inserters"]
    assert script.main(base) == 2 and not out.exists()  # a log of two executors is refused, not pooled
    with pytest.raises(DurationError, match=r"\['e3', 'standin'\]"):
        D.select_executor(recs)
    assert script.main(base + ["--executor", "e3"]) == 0
    t = DurationTable.load(out)
    assert t.header["executor"] == "e3" and t.header["n_jobs"] == 300
    assert script.main(base + ["--executor", "standin"]) == 0 and DurationTable.load(out).header["executor"] == "standin"
    assert script.main(base + ["--executor", "e9"]) == 2  # none of it in the log
    td.write_jobs(tmp_path / "old.jobs.jsonl", td.synth_records(600, seed=3))  # records without the field: one executor, the stand-in
    assert script.main([str(tmp_path / "old.jobs.jsonl"), "--out", str(out), "--buckets", "2", "--min-jobs", "20", "--specs", "inserters"]) == 0
    assert DurationTable.load(out).header["executor"] == "standin"


def test_review_a_degraded_table_names_the_prior_in_its_meta_and_no_other_table_does(lspec):
    log = jobs(FURNACE, 5, 8, 2) + jobs(DRILL, 5, 3, 7)
    t = fit_table(log, n_buckets=1, min_jobs=30, prior_successes=True)
    assert t.meta()["pool_successes_from_prior"] == "812b17de7b3c"
    assert lsim(lspec, t).job_meta()["duration_table"]["pool_successes_from_prior"] == "812b17de7b3c"
    assert "pool_successes_from_prior" not in fit_table(log, n_buckets=1, min_jobs=30).meta()
    assert DurationTable.load().meta() == {"hash": "812b17de7b3c", "label": "prior", "format": D.FORMAT, "min_jobs": 30, "n_buckets": 4}  # byte for byte as before
    assert "pool_successes_from_prior" not in lsim(lspec, DurationTable.load()).job_meta()["duration_table"]


# ============================================================================= issue 41 (fifth review)
CAP = 10 ** 6  # the ticks a record of a timed-out job carries in these logs (``jobs``)


def draws(b, row, bucket, n=200_000, seed=0):
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(n, 2, generator=g)
    ok = u[:, 1] < b.pok[row, bucket]
    return b.ticks(torch.full((n,), row, dtype=torch.long), torch.full((n,), bucket, dtype=torch.long), u[:, 0], ok).double()


def log_mean(recs):
    return float(np.mean([r["ticks"] for r in recs]))


def test_d1_a_kind_whose_jobs_all_time_out_costs_what_a_timeout_costs(lspec):
    recs = jobs(FURNACE, 5, 300) + jobs(DRILL, 5, cut=200)
    b = bind(fit_table(recs, n_buckets=1, min_jobs=30), lspec)
    m = float(draws(b, lspec.kind_index[DRILL], 0).mean())
    assert m == pytest.approx(CAP, rel=0.02)  # master: the pooled row's 600


@pytest.mark.parametrize("ok,bad,cut", [(55, 15, 30), (40, 10, 50)])
def test_d1_a_kind_with_timeouts_costs_the_mean_of_its_log(lspec, ok, bad, cut):
    recs = jobs(FURNACE, 5, 300) + jobs(DRILL, 5, ok, bad, cut, ok_ticks=800, bad_ticks=2400)
    b = bind(fit_table(recs, n_buckets=1, min_jobs=30), lspec)
    law = log_mean([r for r in recs if r["kind"] == DRILL])
    assert float(draws(b, lspec.kind_index[DRILL], 0).mean()) == pytest.approx(law, rel=0.06)  # master: a third of it


def test_d1_housekeeping_costs_ticks_per_machine_hour_of_its_log(lspec):
    recs = jobs(FURNACE, 5, 300) + jobs("-", 5, 70, 10, 20, ok_ticks=500, bad_ticks=1000, job_type="haul")
    b = bind(fit_table(recs, n_buckets=1, min_jobs=30, machine_hours=1000.0), lspec)
    row = lspec.n_kinds + JOB_CLASSES.index("haul")
    law = log_mean([r for r in recs if r.get("job_type") == "haul"])
    assert float(b.mean_ticks[row, 0]) == pytest.approx(law, rel=0.02)  # the knot below the point mass carries the mean where it can (1.6 % off here: the share is a multiple of 1/32); 5 % off before
    assert float(draws(b, row, 0).mean()) == pytest.approx(law, rel=0.03)  # master: 0.16 of it (the cap was dropped)
    x = draws(b, row, 0)
    assert float((x >= 10 ** 6 - 1).double().mean()) == pytest.approx(0.2, abs=1 / 32)  # the share at the cap is a multiple of 1/32 (0.156 before for 0.187)
    assert float((x >= 10 ** 6 - 1).double().mean()) == pytest.approx(round(0.2 * 32) / 32, abs=0.01)


def test_d1_the_prior_and_a_log_without_timeouts_are_unchanged_by_the_cost(lspec):
    recs = jobs(FURNACE, 5, 80, 20, ok_ticks=700, bad_ticks=300)
    t = fit_table(recs, n_buckets=1, min_jobs=30)
    assert t.rows["*"].n_timeout.tolist() == [0] and t.rows["*"].ticks_q_fail[0].tolist() == [300.0] * NQ  # no timeout: failures are the failed jobs


def test_d1_format_two_marks_the_timeouts_in_the_failures_and_format_one_is_read_as_it_was(lspec):
    recs = jobs(FURNACE, 5, 300) + jobs(DRILL, 5, 40, 10, 50, ok_ticks=800, bad_ticks=2400)
    t = fit_table(recs, n_buckets=1, min_jobs=30)
    d = t.to_dict()
    assert t.version == 2 and d["format"] == D.FORMAT_V2 and DurationTable.from_dict(d).hash == t.hash
    d1 = {**copy.deepcopy(d), "format": D.FORMAT}
    d1["hash"] = content_hash(d1)
    with pytest.raises(DurationError, match="relabelled"):  # (the seventh review: the file with its format 2 fields, relabelled, bound without the timeouts it charges)
        DurationTable.from_dict(d1)
    d1.pop("min_fail")  # a genuine format 1 file has none of the format 2 fields
    for r in d1["rows"].values():
        r.pop("timeout_ticks"), r.pop("max_kind", None)
    d1["hash"] = content_hash(d1)
    t1 = DurationTable.from_dict(d1)
    assert t1.version == 1 and t1.to_dict()["format"] == D.FORMAT
    k = lspec.kind_index[DRILL]
    new, old = bind(t, lspec), bind(t1, lspec)
    # the same file read as format 1 counts only the failed jobs (10) behind the failure durations, not the 50 timeouts too
    assert float(draws(new, k, 0).mean()) > 1.5 * float(draws(old, k, 0).mean())
    assert DurationTable.load().version == 1 and DurationTable.load().to_dict()["format"] == D.FORMAT
    d3 = {**d, "format": "factorio-durations/3"}
    d3["hash"] = content_hash(d3)
    with pytest.raises(DurationError, match="format"):
        DurationTable.from_dict(d3)


def test_d2_a_thin_buckets_failures_come_from_the_rows_own_failures_not_the_pool(bspec):
    pool = sum((jobs(FURNACE, m, 200, 30, ok_ticks=700, bad_ticks=600) for m in (5, 60, 400)), [])
    rem = sum((jobs("-", m, 100, 12, ok_ticks=300, bad_ticks=1800, job_type="remove") for m in (5, 60, 400)), [])  # 12 failures a bucket, 36 in all
    t = fit_table(pool + rem, n_buckets=3, min_jobs=30)
    assert t.n_buckets == 3
    b = bind(t, bspec)
    for bk in range(3):
        assert b.tqf[b.row_remove, bk].tolist() == [1800.0] * NQ  # master: the pool's 600
    law = log_mean(rem)
    assert float(np.mean([draws(b, b.row_remove, bk).mean().item() for bk in range(3)])) == pytest.approx(law, rel=0.05)


def test_d3_one_kinds_timeouts_do_not_set_the_pooled_rate_of_other_kinds(lspec):
    """The reviewer's case: 160 timeouts of one kind at 600 and 900 machines; the kinds that read the pool had a success rate of 0 there (master
    0.6): no finished job stands behind the pooled row in those buckets, so they read the pool's nearest bucket that has some."""
    recs = jobs(FURNACE, 5, 40, 20) + jobs(DRILL, 600, cut=80) + jobs(DRILL, 900, cut=80)
    t = fit_table(recs, n_buckets=3, min_jobs=30)
    b = bind(t, lspec)
    other = next(n for n in lspec.kind_index if n not in (FURNACE, DRILL) and n not in t.rows)
    k = lspec.kind_index[other]
    assert b.pok[k].min().item() == pytest.approx(2 / 3, abs=0.01), b.pok[k].tolist()
    assert b.pok[lspec.kind_index[DRILL]].tolist()[-1] == 0.0  # the kind itself keeps its own rate


def test_d6_a_table_with_a_zero_knot_in_a_bucket_that_holds_jobs_is_refused():
    t = fit_table(jobs(FURNACE, 5, 80, 20), n_buckets=1, min_jobs=30)
    for key in ("ticks_q", "ticks_q_fail"):
        d = copy.deepcopy(t.to_dict())
        d["rows"]["*"][key][0][0] = 0.0
        d["hash"] = content_hash(d)
        with pytest.raises(DurationError, match="under 1 tick"):
            DurationTable.from_dict(d)


def knots_mean(q):
    q = np.asarray(q, float)
    return (q[0] + q[-1]) / 2 / (NQ - 1) + q[1:-1].sum() / (NQ - 1)


def lognormal_log(g, sigma, n, med=800.0):
    return [{"kind": FURNACE, "machines_at_start": 5, "status": "connected", "ticks": int(med * np.exp(sigma * g.standard_normal())) + 1, "placements": 4,
             "items_spent": {}, "job_eta": None} for _ in range(n)]


def test_d7_the_fitted_knots_keep_the_mean_of_the_log_whatever_its_size_and_no_knot_is_a_sample_maximum():
    """Fix 5: the ends of the quantile function carry the means of their end cells, so its mean is the sample's (a clip at the 99.5 % quantile
    lost 1.5 % at sigma 1 and 3.5 to 5 % at sigma 1.5, a clip at 95 % far more) and does not grow with the size of the log (a sample maximum would)."""
    for sigma, ns in ((0.5, (300, 3000, 30000)), (1.0, (300, 3000, 30000)), (1.5, (3000, 30000))):
        for n in ns:
            g = np.random.default_rng(int(sigma * 10) + n)
            recs = lognormal_log(g, sigma, n)
            q = np.asarray(fit_table(recs, n_buckets=1, min_jobs=30).rows["*"].ticks_q[0], float)
            ticks = np.array([r["ticks"] for r in recs], float)
            assert q[-1] <= ticks.max() and q[-1] >= q[-2] and q[0] >= ticks.min()
            assert knots_mean(q) / ticks.mean() == pytest.approx(1.0, abs=0.03), (sigma, n)
    assert knots_mean(fit_table(lognormal_log(np.random.default_rng(1), 1.5, 3000), n_buckets=1, min_jobs=30).rows["*"].ticks_q[0]) > 0  # (it fits)


# ============================================================================= the sixth round (issue 41, reviewer's findings 1 to 7)
def failing_rows(ms, per_bucket, grow=None, ok=200, bad_ticks=1000):
    """A drill whose failures per machine-count bucket are ``per_bucket`` (``grow``: their ticks), next to healthy furnaces failing at 3000 ticks."""
    recs = sum((jobs(FURNACE, m, 300 + 60 * j, 120, ok_ticks=700, bad_ticks=3000) for j, m in enumerate(ms)), [])  # (a growing share of the jobs: three buckets)
    for j, m in enumerate(ms):
        recs += jobs(DRILL, m, ok, per_bucket[j], ok_ticks=800, bad_ticks=bad_ticks * (1.0 if grow is None else grow[j]))
    return recs


def test_f1_failures_that_grow_with_the_machine_count_are_each_buckets_own_from_min_fail_failures(lspec):
    """The reviewer's case: x1, x3, x9 over three buckets with 20 failures each (below ``min_jobs``): the failures of the bucket, not the mixture of
    all (4.06 to 4.52 times the law in the first bucket, 0.45 to 0.50 in the last)."""
    ms = (5, 60, 400)
    t = fit_table(failing_rows(ms, (20, 20, 20), grow=(1.0, 3.0, 9.0)), n_buckets=3, min_jobs=30)
    assert t.n_buckets == 3 and t.min_fail == D.DEFAULT_MIN_FAIL
    b = bind(t, lspec)
    k = lspec.kind_index[DRILL]
    for j, want in enumerate((1000.0, 3000.0, 9000.0)):
        assert b.tqf[k, j].tolist() == [want] * NQ and float(b.tshare[k, j]) == 0.0
    assert not b.borrowed_by["failure_ticks"][k].any()


def test_f1_the_failure_tiers_in_order_own_bucket_nearest_bucket_all_own_then_the_pool(lspec):
    ms = (5, 60, 400)
    mf = D.DEFAULT_MIN_FAIL

    def drill(nf):
        recs = failing_rows(ms, nf)
        for m, n, ticks in zip(ms, nf, (100.0, 200.0, 300.0)):  # (the failures of bucket j take 100 * (j + 1) ticks)
            recs = [r for r in recs if not (r["kind"] == DRILL and r["machines_at_start"] == m and r["status"] == "failed")] + jobs(DRILL, m, bad=n, bad_ticks=ticks)
        b = bind(fit_table(recs, n_buckets=3, min_jobs=30), lspec)
        return b, lspec.kind_index[DRILL]

    b, k = drill((mf, mf - 1, 0))  # bucket 0 has min_fail: its own; bucket 1 has 4: its OWN too (a neighbour may follow another law); bucket 2 none: the nearest with min_fail
    assert b.tqf[k, 0, 0] == 100.0 and b.tqf[k, 1, 0] == 200.0 and b.tqf[k, 2, 0] == 100.0
    assert b.borrowed_by["failure_ticks"][k].tolist() == [False, True, False]  # (thin is borrowed; bucket 2 cannot fail: nothing of it is drawn)
    b, k = drill((mf - 1, mf - 2, mf - 3))  # none has min_fail: each its own, thin
    assert [float(b.tqf[k, j, 0]) for j in range(3)] == [100.0, 200.0, 300.0] and b.borrowed_by["failure_ticks"][k].all()
    b, k = drill((2, 1, 1))  # fewer than min_fail in all: still each its own (the issue 41 re-review: 1 to 4 failures read the pool)
    assert [float(b.tqf[k, j, 0]) for j in range(3)] == [100.0, 200.0, 300.0] and float(b.tqf[k, 0, 16]) < 3000.0
    assert b.borrowed_by["failure_ticks"][k].all() and DRILL not in b.report["row_fallbacks_by"]["failure_ticks"]
    b, k = drill((0, 0, 0))  # no failure of its own at all: pok is 1, nothing is drawn
    assert b.pok[k].tolist() == [1.0, 1.0, 1.0]


def test_f1_a_small_log_keeps_the_failures_of_its_row_where_the_pool_fails_ten_times_as_long(bspec):
    """400 removes, 21 failures in all (7 a bucket) at 450 ticks next to a pool whose failures take 3000: master and the first fix drew the pool's
    (1.4 to 1.5 times the law; 2.2 to 2.4 at 9000)."""
    ms = (5, 60, 400)
    recs = sum((jobs(FURNACE, m, 300, 120, ok_ticks=700, bad_ticks=3000) for m in ms), [])
    recs += sum((jobs("-", m, 127, 7, ok_ticks=300, bad_ticks=450, job_type="remove") for m in ms), [])
    t = fit_table(recs, n_buckets=3, min_jobs=30)
    b = bind(t, bspec)
    assert t.n_buckets == 3
    for bk in range(3):
        assert b.tqf[b.row_remove, bk].tolist() == [450.0] * NQ


@pytest.mark.parametrize("fails", [(2, 0, 2), (3, 1, 0), (1, 0, 0)])
def test_f1_a_row_with_one_to_four_failures_in_all_reads_them_not_the_pool(bspec, fails):
    """The re-review: 80 to 120 removes with 1 to 4 failures in all (3+1+0, 2+0+2) bound the pool's failures (1.00 to 1.92 of the law at 9000 ticks,
    acbae1d 0.95 to 1.07).  Measured (docs/SIM.md 14.2): the row's own failures mixed across its buckets, with no shrinking toward the pool."""
    ms = (5, 60, 400)
    recs = sum((jobs(FURNACE, m, 300, 120, ok_ticks=700, bad_ticks=9000) for m in ms), [])
    recs += sum((jobs("-", m, 40 - f, f, ok_ticks=300, bad_ticks=450, job_type="remove") for m, f in zip(ms, fails)), [])
    b = bind(fit_table(recs, n_buckets=3, min_jobs=30), bspec)
    for bk in range(3):
        assert b.tqf[b.row_remove, bk].tolist() == [450.0] * NQ
    assert bool(b.borrowed_by["failure_ticks"][b.row_remove].any()) and "remove" not in b.report["row_fallbacks_by"]["failure_ticks"]


@pytest.mark.parametrize("tshare, mean_tol, share_lo", [(0.05, 0.002, 0.03), (0.2, 0.02, 0.18), (0.5, 0.002, 0.46)])
def test_f10_a_housekeeping_row_draws_its_timeouts_as_a_run_of_knots_at_the_cap_and_keeps_the_mean(lspec, tshare, mean_tol, share_lo):
    """The re-review: a haul with 20 % timeouts drew the cap 5 times in 32 for 0.187 in the log and its mean was up to 5 % off.  The top knots are
    the cap (a multiple of 1/32), the knot below carries the mean (exact where it can)."""
    g = np.random.default_rng(0)
    n, cut = 1000, int(1000 * tshare)
    hk = [{**jobs("-", 5, 1, job_type="haul")[0], "ticks": int(500 * np.exp(0.3 * g.standard_normal()))} for _ in range(n - cut - 80)]
    hk += jobs("-", 5, bad=80, bad_ticks=900, job_type="haul") + jobs("-", 5, cut=cut, job_type="haul")
    for r in hk:
        if r["status"] == "timeout":
            r["ticks"] = 14401
    t = fit_table(jobs(FURNACE, 5, 300) + hk, n_buckets=1, min_jobs=30, machine_hours=1000.0)
    b = bind(t, lspec)
    row = lspec.n_kinds + JOB_CLASSES.index("haul")
    law = float(np.mean([r["ticks"] for r in hk]))
    u = (torch.arange(100000) + 0.5) / 100000
    x = D.quantile_at(b.tq[row, 0].unsqueeze(0).expand(len(u), -1), u).double()
    assert float(b.mean_ticks[row, 0]) == pytest.approx(law, rel=mean_tol)
    assert share_lo <= float((x >= 14401 - 1e-6).double().mean()) <= tshare + 0.01  # (a multiple of 1/32, never above the log's share by more than the grid)


def test_g1_a_bucket_with_a_few_failures_binds_its_own_not_a_neighbours(lspec):
    """The seventh review (7-D1): failures that grow x1, x3, x9 over three buckets with (4, 4, 5) and (1, 0, 3) of them: the second rung read
    the nearest bucket with min_fail (the 9x one, 2.14 and 1.72 of the law); a bucket binds its own failures wherever it has any."""
    ms = (5, 60, 400)
    for nf in ((4, 4, 5), (1, 0, 3)):
        recs = failing_rows(ms, nf)
        for m, n, ticks in zip(ms, nf, (1000.0, 3000.0, 9000.0)):
            recs = [r for r in recs if not (r["kind"] == DRILL and r["machines_at_start"] == m and r["status"] == "failed")] + jobs(DRILL, m, bad=n, bad_ticks=ticks)
        b = bind(fit_table(recs, n_buckets=3, min_jobs=30), lspec)
        k = lspec.kind_index[DRILL]
        for j, n in enumerate(nf):
            if n:
                assert float(b.tqf[k, j, 0]) == (1000.0, 3000.0, 9000.0)[j], (nf, j)


def test_g2_a_row_with_too_few_jobs_in_every_bucket_binds_its_own_jobs_summed_over_its_buckets(bspec):
    """7-D2: 80 removes over three buckets (27, 27, 26: under min_jobs 30 in each) bound the pooled BUILD row's rate and durations (0.7 against a
    law of 0.96); the row's own jobs of all its buckets come before the pool, for the rate, the success durations and the placements."""
    groups = ((5, 6), (60, 61), (400, 401))  # (two machine counts a bucket, so that the quantile edges fall between the groups)
    recs = sum((jobs(FURNACE, m, 150 + 2 * (m == 401), 60, ok_ticks=700, bad_ticks=900) for g in groups for m in g), [])  # (+2: the groups hold as many jobs, so the edges fall between them)
    for j, (ma, mb) in enumerate(groups):  # 27, 27 and 26 removes, one failure each
        tk = (300, 900, 900)[j]  # (the buckets differ in their successes: 26, 16 and 25 of them, so the sum is a weighted mixture, not a plain average)
        recs += jobs("-", ma, 13 - (j == 2), 1, ok_ticks=tk, bad_ticks=450, job_type="remove", placements=1)
        recs += jobs("-", mb, 13 - 10 * (j == 1), 10 * (j == 1), ok_ticks=tk, bad_ticks=450, job_type="remove", placements=1)
    t = fit_table(recs, n_buckets=3, min_jobs=30)
    assert t.n_buckets == 3 and t.rows["remove"].n_jobs.tolist() == [27, 27, 26]
    b = bind(t, bspec)
    row = b.row_remove
    assert b.pok[row].tolist() == pytest.approx([67 / 80] * 3, abs=0.01)  # (0.8375: the row's own, not the pool's 0.7)
    assert b.tq[row, :, 12].tolist() == [300.0] * 3 and b.tq[row, :, 20].tolist() == [900.0] * 3  # (26 of the 67 successes are 300 ticks: 0.39 of them, by weight)
    assert b.plc[row].tolist() == [1.0] * 3
    assert b.borrowed_by["rate"][row].all() and "remove" not in b.report["row_fallbacks_by"]["rate"]  # (the row's jobs summed: borrowed from its other buckets, not the pool)
    assert "remove" not in b.report["row_fallbacks_by"]["success_ticks"] and "remove" not in b.report["row_fallbacks_by"]["placements"]


def test_g3_the_aalen_johansen_masses_of_a_censored_sample():
    """7-D3: the duration distribution of jobs the game cut is estimated, not dropped.  A hand case: ends at 1 and 3, a job cut at 2."""
    m = D._cause_masses([(1.0, 0), (3.0, 0)], [2.0], 1)
    assert m[0][0] == [1.0, 3.0] and m[0][1] == pytest.approx([1 / 3, 2 / 3])
    m = D._cause_masses([(1.0, 0)], [5.0, 5.0], 1)  # the survival left beyond the last observation goes to the largest time observed
    assert m[0][0] == [1.0, 5.0] and m[0][1] == pytest.approx([1 / 3, 2 / 3])
    m = D._cause_masses([(1.0, 0), (2.0, 1)], [], 2)  # no censoring: the empirical masses of each cause
    assert m[0][1] == pytest.approx([0.5]) and m[1][1] == pytest.approx([0.5])
    m = D._cause_masses([(1.0, 0), (4.0, 1)], [2.0], 2)  # two causes: the cut job leaves the risk set at 2, the cause 1 mass is S(3) / 2 = 1 / 3 * ...
    assert sum(m[0][1]) + sum(m[1][1]) == pytest.approx(1.0) and sum(m[0][1]) == pytest.approx(1 / 3) and sum(m[1][1]) == pytest.approx(2 / 3)


def test_g3_the_survival_left_beyond_the_last_observation_is_shared_between_the_causes_as_their_masses():
    """Two failures-to-connect at 1, one other at 3, three jobs cut at 10: the estimate cannot see past 10, so the half of the jobs that
    survive it goes to the causes in the proportions of what they hold so far (2/3 and 1/3), not all to one of them (the reviewer's mutant)."""
    m = D._cause_masses([(1.0, 0), (1.0, 0), (3.0, 1)], [10.0, 10.0, 10.0], 2)
    assert m[0][0] == [1.0, 10.0] and m[1][0] == [3.0, 10.0]
    assert m[0][1] == pytest.approx([1 / 3, 1 / 3]) and m[1][1] == pytest.approx([1 / 6, 1 / 6])
    assert sum(m[0][1]) + sum(m[1][1]) == pytest.approx(1.0)


def censored_log(game, sigma=0.5, med=2000.0, n=3000, seed=0, p_ok=0.9):
    g = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        start, dur = g.uniform(0, game), med * np.exp(sigma * g.standard_normal())
        if start + dur > game:  # still running when the game ended: the mod's abort record
            out.append({**jobs(FURNACE, 5, 1)[0], "status": "timeout", "ticks": max(1, int(game - start)), "fail_reason": D.GAME_END_REASON})
        else:
            out.append({**jobs(FURNACE, 5, 1)[0], "status": "connected" if g.random() < p_ok else "failed", "ticks": max(1, int(dur))})
    return out


@pytest.mark.parametrize("game, lo", [(5000, 0.93), (20000, 0.97), (100000, 0.98)])
def test_g3_jobs_cut_by_the_end_of_the_game_are_censored_observations_not_dropped(game, lo):
    """Lognormal jobs of median 2000 ticks (sigma 0.5) started over a game of ``game`` ticks: leaving the cut jobs out kept the ones that
    were short enough to end (the mean of the fitted successes 0.79, 0.96, 0.99 of the law's); the Aalen-Johansen estimate puts the cut
    jobs back, to within the tail beyond the game."""
    recs = censored_log(game)
    cut = sum(r["status"] == "timeout" for r in recs)
    assert cut > 0
    t = fit_table(recs + jobs(DRILL, 5, 300), n_buckets=1, min_jobs=30)
    row = t.rows[FURNACE]
    law = 2000.0 * np.exp(0.5 ** 2 / 2)
    assert knots_mean(row.ticks_q[0]) / law >= lo and knots_mean(row.ticks_q[0]) / law <= 1.02
    assert float(row.p_success[0]) == pytest.approx(0.9, abs=0.025)  # the share that connects stays right
    assert t.header["game_end_aborts"] == cut and int(row.n_jobs.sum()) == len(recs) - cut  # (the counts are the jobs that ended)


def test_g3_the_naive_fit_that_leaves_the_cut_jobs_out_is_biased_low():
    """The same log without its cut jobs: the length-biased sample (the check that the test above can fail)."""
    recs = [r for r in censored_log(5000) if r["status"] != "timeout"]
    row = fit_table(recs + jobs(DRILL, 5, 300), n_buckets=1, min_jobs=30).rows[FURNACE]
    assert knots_mean(row.ticks_q[0]) / (2000.0 * np.exp(0.5 ** 2 / 2)) < 0.85


def test_g4_a_table_is_refused_with_one_exception_type_whatever_is_wrong_with_it(lspec):
    """7-D4: of 100 malformed tables 12 bound and 14 raised a KeyError, TypeError or ValueError.  A seeded sample of the same kind of damage:
    a refused file is a ``DurationError``, and one that binds plays only finite, non-negative numbers of at least a tick."""
    import random
    base = fit_table(jobs(FURNACE, 5, 80, 20, cut=10) + jobs(DRILL, 5, 90, 20) + jobs("-", 5, 90, 5, job_type="remove"), n_buckets=1, min_jobs=30).to_dict()
    garbage = [None, "x", -1, 0, 1e12, float("nan"), float("inf"), [], {}, True, [1, 2], [[1]], -1e9, 0.5, "1", [None]]

    def walk(o, p=()):
        yield p
        if isinstance(o, dict):
            for k, v in o.items():
                yield from walk(v, p + (k,))
        elif isinstance(o, list):
            for i, v in enumerate(o):
                yield from walk(v, p + (i,))
    allp = [p for p in walk(base) if p and p[0] != "hash"]
    rng, refused, bound = random.Random(4), 0, 0
    for _ in range(300):
        d, p, v = copy.deepcopy(base), rng.choice(allp), rng.choice(garbage + ["DEL"])
        o = d
        for k in p[:-1]:
            o = o[k]
        if v == "DEL" and isinstance(o, dict):
            del o[p[-1]]
        else:
            o[p[-1]] = v
        d["hash"] = content_hash(d)
        try:
            b = bind(DurationTable.from_dict(json.loads(json.dumps(d))), lspec)
        except DurationError:
            refused += 1
            continue
        bound += 1
        for a in (b.tq, b.tqf, b.pok, b.plc, b.items, b.rate, b.ret, b.tshare, b.tcap):
            assert bool(torch.isfinite(a).all()) and float(a.min()) >= 0.0, p
    assert refused > 250 and bound > 0
    d = copy.deepcopy(base)
    d["header"] = "a string"
    d["hash"] = content_hash(d)
    with pytest.raises(DurationError, match="header"):
        DurationTable.from_dict(d)
    for v, why in (([2.5], "whole"), ([float("nan")], "whole"), (["7"], "numbers"), ([True], "numbers")):  # counts that numpy would coerce to a number
        d = copy.deepcopy(base)
        d["rows"]["*"]["n_jobs"] = v
        d["hash"] = content_hash(d)
        with pytest.raises(DurationError, match=why):
            DurationTable.from_dict(d)
    d = copy.deepcopy(base)
    d["rows"]["*"]["ticks_q"][0] = [0.5] * NQ  # a job that lasts half a tick
    d["hash"] = content_hash(d)
    with pytest.raises(DurationError, match="under 1 tick"):
        DurationTable.from_dict(d)
    d = copy.deepcopy(base)
    del d["rows"]["*"]["n_timeout"]  # a measured format 2 row without a count would bind as a prior
    d["hash"] = content_hash(d)
    with pytest.raises(DurationError, match="lacks"):
        DurationTable.from_dict(d)
    nb = len(base["bucket_edges"]) + 1
    for field, v, why in (("timeout_ticks", [0.5] * nb, "under 1 tick"), ("n_jobs", [10 ** 12] * nb, "MAX_COUNT"), ("n_timeout", [10 ** 12] * nb, "MAX_COUNT"),
                          ("placements_mean", [1e12] * nb, "MAX_PER_JOB")):
        d = copy.deepcopy(base)
        d["rows"]["*"][field] = v  # absurd or sub-tick numbers that are finite: they used to bind (a half-tick timeout was played)
        d["hash"] = content_hash(d)
        with pytest.raises(DurationError, match=why):
            DurationTable.from_dict(d)
    d = copy.deepcopy(base)
    it = next(iter(d["rows"]["*"]["items_mean"]))
    d["rows"]["*"]["items_mean"][it] = [1e12] * nb
    d["hash"] = content_hash(d)
    with pytest.raises(DurationError, match="MAX_PER_JOB"):
        DurationTable.from_dict(d)


def test_f9_the_meta_names_the_binding_rules_and_a_resume_under_other_rules_warns():
    t = fit_table(jobs(FURNACE, 5, 80, 20), n_buckets=1, min_jobs=30)
    m = t.meta()
    assert m["binding_rules"] == D.BIND_RULES == 3 and "binding_rules" not in DurationTable.load().meta()  # (the prior binds as it always did)
    old = {"duration_table": {k: v for k, v in m.items() if k != "binding_rules"}, "ranges": None}  # a checkpoint of the rules before
    new = {"duration_table": m, "ranges": None}
    msgs = D.mismatch_warnings(old, new)
    assert len(msgs) == 1 and "binding rules" in msgs[0] and m["hash"] in msgs[0]
    assert D.mismatch_warnings(new, new) == [] and D.mismatch_warnings({"duration_table": DurationTable.load().meta(), "ranges": None},
                                                                          {"duration_table": DurationTable.load().meta(), "ranges": None}) == []
    d1 = {**copy.deepcopy(t.to_dict()), "format": D.FORMAT}
    d1.pop("min_fail")
    for r in d1["rows"].values():
        r.pop("timeout_ticks"), r.pop("max_kind", None)
    d1["hash"] = content_hash(d1)
    assert DurationTable.from_dict(d1).meta()["binding_rules"] == 3  # a format 1 measured file too


def test_f1_min_fail_is_part_of_the_table_and_of_its_meta():
    t = fit_table(jobs(FURNACE, 5, 80, 20), n_buckets=1, min_jobs=30, min_fail=5)
    assert t.min_fail == 5 and t.to_dict()["min_fail"] == 5 and t.meta()["min_fail"] == 5
    assert DurationTable.from_dict(json.loads(json.dumps(t.to_dict()))).min_fail == 5
    assert t.hash != fit_table(jobs(FURNACE, 5, 80, 20), n_buckets=1, min_jobs=30, min_fail=6).hash
    p = DurationTable.load()  # the prior (format 1) has none: its file, hash and meta are as they were
    assert "min_fail" not in p.to_dict() and "min_fail" not in p.meta() and p.min_fail == D.DEFAULT_MIN_FAIL
    for bad in (0, -1, 2.5, "3", True):
        d = copy.deepcopy(t.to_dict())
        d["min_fail"] = bad
        d["hash"] = content_hash(d)
        with pytest.raises(DurationError, match="min_fail"):
            DurationTable.from_dict(d)


def test_f2_jobs_cut_by_the_end_of_the_game_are_left_out_of_the_fit_and_counted():
    base = jobs(FURNACE, 5, 80, 20) + jobs(DRILL, 5, 60, 10, cut=5)
    cut = jobs(FURNACE, 5, cut=50, fail_reason=D.GAME_END_REASON) + jobs(DRILL, 5, cut=7, fail_reason=D.GAME_END_REASON)
    for r in cut:
        r["ticks"] = 123  # (cut short by the end of the game: not the cap)
    t0, t1 = fit_table(base, n_buckets=1, min_jobs=30), fit_table(base + cut, n_buckets=1, min_jobs=30)
    assert t1.header["game_end_aborts"] == 57 and "game_end_aborts" not in t0.header
    assert t1.to_dict()["rows"] == t0.to_dict()["rows"]  # no rate, no duration, no arrival counts them
    assert t1.rows[FURNACE].n_timeout.tolist() == [0] and t1.rows[DRILL].n_timeout.tolist() == [5]  # (a timeout at the cap is not an abort)
    with pytest.raises(DurationError, match="end of the game"):
        fit_table(cut, n_buckets=1)


def test_f3_timeouts_of_two_kinds_set_the_pooled_rate_and_those_of_one_kind_do_not(lspec):
    ms = (5, 600, 900)
    base = jobs(FURNACE, 5, 40, 20)
    one = fit_table(base + jobs(DRILL, 600, cut=80) + jobs(DRILL, 900, cut=80), n_buckets=3, min_jobs=30)
    both = fit_table(base + jobs(DRILL, 600, cut=40) + jobs(DRILL, 900, cut=40) + jobs(FURNACE, 600, cut=40) + jobs(FURNACE, 900, cut=40), n_buckets=3, min_jobs=30)
    other = next(n for n in lspec.kind_index if n not in (FURNACE, DRILL))
    k = lspec.kind_index[other]
    b1, b2 = bind(one, lspec), bind(both, lspec)
    assert b1.pok[k].tolist() == pytest.approx([2 / 3] * 3, abs=1e-6)  # the reviewer's original case: one kind's 160 timeouts say nothing about the others
    assert b2.pok[k].tolist() == pytest.approx([2 / 3, 0.0, 0.0], abs=1e-6)  # two kinds' 160 say the pool times out there
    assert b2.tshare[k, 1:].tolist() == [1.0, 1.0] and b2.tcap[k, 1:].tolist() == [10 ** 6, 10 ** 6]
    assert both.rows["*"].max_kind.tolist() == [60, 40, 40] and one.rows["*"].max_kind.tolist() == [60, 80, 80]


@pytest.mark.parametrize("n_timeouts", [12, 200, 2000])
def test_f4_the_timeouts_are_a_point_mass_at_the_cap_of_the_size_the_log_says(lspec, n_timeouts):
    """12 of 4000 failures (0.3 %), 200 (5 %), 2000 (50 %): the share drawn at the cap is the log's (33 knots drew 0.0, 3.1 and 49 %; the
    99.5 % clip removed the cap of 0.3 %), and so is the mean."""
    cap = 14401
    fails = jobs(DRILL, 5, bad=4000 - n_timeouts, bad_ticks=1200) + jobs(DRILL, 5, cut=n_timeouts)
    for i, r in enumerate(fails):
        if r["status"] == "timeout":
            r["ticks"] = cap
        else:
            r["ticks"] = 600 + (i * 7919) % 1200  # the other failures spread over 600 to 1799 (a constant would not show how the rest of u is spent)
    fmean = float(np.mean([r["ticks"] for r in fails if r["status"] != "timeout"]))
    recs = jobs(FURNACE, 5, 300, 20) + jobs(DRILL, 5, 4000, ok_ticks=800) + fails
    t = fit_table(recs, n_buckets=1, min_jobs=30)
    b = bind(t, lspec)
    k = lspec.kind_index[DRILL]
    N = 300_000
    u = torch.rand(N, generator=torch.Generator().manual_seed(3))
    x = b.ticks(torch.full((N,), k, dtype=torch.long), torch.zeros(N, dtype=torch.long), u, torch.zeros(N, dtype=torch.bool)).double()
    share = n_timeouts / 4000
    assert float((x >= cap).double().mean()) == pytest.approx(share, abs=4.5 * (share * (1 - share) / N) ** 0.5 + 1e-4)
    assert float(x.mean()) == pytest.approx((1 - share) * fmean + share * cap, rel=0.01)
    assert float(x[x < cap].mean()) == pytest.approx(fmean, rel=0.01)  # the rest of u spreads over the other failures' quantile function (u, not u / (1 - s), would crowd it into the low end)
    assert float(b.tshare[k, 0]) == pytest.approx(share) and float(b.tcap[k, 0]) == cap


def test_f5_a_heavy_tail_keeps_its_mean_at_every_log_size():
    """The level pinned: the mean of the fitted function over the sample's is within 3 % (a clip at 95 % loses 15 %, at 99.5 % 4 % at sigma 1.5)."""
    for n in (3000, 30000):
        recs = lognormal_log(np.random.default_rng(n), 1.5, n)
        q = fit_table(recs, n_buckets=1, min_jobs=30).rows["*"].ticks_q[0]
        assert knots_mean(q) / np.mean([r["ticks"] for r in recs]) > 0.985, n


def test_f5_the_ends_of_a_mixture_and_the_bottom_end_keep_their_cell_means():
    """A mixture of two heavy-tailed functions has the weighted mean of theirs (its top knot the mean of its top cell, not the largest knot), and a
    sample with a few very low values does not take its minimum as the bottom knot."""
    qa = fit_table(lognormal_log(np.random.default_rng(5), 1.5, 3000, med=400.0), n_buckets=1, min_jobs=30).rows["*"].ticks_q[0]
    qb = fit_table(lognormal_log(np.random.default_rng(6), 1.5, 3000, med=1500.0), n_buckets=1, min_jobs=30).rows["*"].ticks_q[0]
    m = D.mix_quantiles(np.stack([qa, qb]), np.array([0.3, 0.7]))
    assert knots_mean(m) == pytest.approx(0.3 * knots_mean(qa) + 0.7 * knots_mean(qb), rel=0.02)
    recs = jobs(FURNACE, 5, 1, ok_ticks=10) + [{**jobs(FURNACE, 5, 1)[0], "ticks": 500 + i % 500} for i in range(2999)]
    q = fit_table(recs, n_buckets=1, min_jobs=30).rows["*"].ticks_q[0]
    assert q[0] > 400 and knots_mean(q) == pytest.approx(np.mean([r["ticks"] for r in recs]), rel=0.005)


def test_f8_the_abort_string_of_the_mod_is_the_one_the_fit_leaves_out():
    """``skill.abort()`` (mod/factorio_rl_bridge/scripts/macro_skill.lua) records the jobs the end of the game cut as a timeout with this
    reason; a reworded string there would silently turn those jobs into failures at the cut ticks, so the two are pinned together."""
    import pathlib
    lua = (pathlib.Path(__file__).resolve().parents[1] / "mod" / "factorio_rl_bridge" / "scripts" / "macro_skill.lua").read_text(encoding="utf-8")
    assert f'finish(S, J, "timeout", "{D.GAME_END_REASON}")' in lua
    assert lua.count(D.GAME_END_REASON) == 1  # (and no second wording of an abort)
    cut = jobs(FURNACE, 5, 40, 3) + jobs(DRILL, 5, cut=2, fail_reason=D.GAME_END_REASON)
    assert fit_table(cut, n_buckets=1, min_jobs=30).header["game_end_aborts"] == 2


def test_f8_the_cost_of_a_timeout_is_the_mean_of_the_caps_of_the_bucket():
    """Two caps in one bucket (a log of two games): the point mass is at their mean, not their maximum."""
    recs = jobs(DRILL, 5, 40, 3) + jobs(DRILL, 5, cut=10) + jobs(DRILL, 5, cut=10)
    for i, r in enumerate(x for x in recs if x["status"] == "timeout"):
        r["ticks"] = 10000 if i < 10 else 20000
    row = fit_table(recs, n_buckets=1, min_jobs=30).rows[DRILL]
    assert float(row.timeout_ticks[0]) == 15000.0 and int(row.n_timeout[0]) == 20


def test_f7_a_row_that_cannot_fail_is_no_row_that_reads_its_failures_from_the_pool(lspec):
    """A kind whose every job connected has no failure durations of its own and the pool's would be 'borrowed' by name only: they are never drawn
    (``p_success`` 1), so the report does not list the row; a row that can fail in a bucket where it has too few failures is listed."""
    pool = jobs(FURNACE, 0, 80, 40, bad_ticks=300) + jobs(FURNACE, 500, 300, 100, bad_ticks=300)  # (more up there: the edge at 500)
    k = lspec.kind_index[DRILL]
    t = fit_table(pool + jobs(DRILL, 0, 100) + jobs(DRILL, 500, 10, 40), n_buckets=2, min_jobs=30)
    b = bind(t, lspec)
    assert t.bucket_edges.tolist() == [500.0]
    assert b.pok[k].tolist() == pytest.approx([1.0, 0.2]) and b.borrowed_by["failure_ticks"][k].tolist() == [False, False]  # 40 failures: its own
    b = bind(fit_table(pool + jobs(DRILL, 0, 100) + jobs(DRILL, 500, 49, 1), n_buckets=2, min_jobs=30), lspec)
    assert b.pok[k].tolist() == pytest.approx([1.0, 0.98]) and b.borrowed_by["failure_ticks"][k].tolist() == [False, True]  # can fail at 500, has 1: its own one, borrowed
    assert DRILL not in b.report["row_fallbacks_by"]["failure_ticks"] and b.tqf[k, 1].tolist() == [600.0] * NQ  # (not the pool's 300)
    b = bind(fit_table(jobs(FURNACE, 5, 80, 40, bad_ticks=300) + jobs(DRILL, 5, 100), n_buckets=1, min_jobs=30), lspec)
    assert b.pok[k].tolist() == [1.0] and DRILL not in b.report["row_fallbacks_by"]["failure_ticks"]  # cannot fail: nothing is drawn, nothing is borrowed


def test_d5_the_two_refusals_exit_two_with_the_reason_and_no_traceback(tmp_path, capsys):
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    sp1 = importlib.util.spec_from_file_location("fit_durations_s", root / "scripts" / "fit_durations.py")
    script = importlib.util.module_from_spec(sp1)
    sp1.loader.exec_module(script)
    good = tmp_path / "t.json"
    fit_table(jobs(FURNACE, 5, 80, 20), n_buckets=1, min_jobs=30).save(good)
    assert script.main(["--check", str(good)]) == 0
    bad = tmp_path / "bad.json"
    bad.write_text(good.read_text().replace('"label": "measured"', '"label": "prior"'))
    assert script.main(["--check", str(bad)]) == 2
    assert "REFUSED" in capsys.readouterr().err
    empty = tmp_path / "empty.jobs.jsonl"
    empty.write_text("")
    assert script.main([str(empty), "--out", str(tmp_path / "o.json"), "--specs", "inserters"]) == 2 and not (tmp_path / "o.json").exists()
    assert script.main([str(tmp_path / "missing.jobs.jsonl"), "--out", str(tmp_path / "o.json")]) == 2
    assert script.main(["--check", str(tmp_path / "missing.json")]) == 2


def test_d4_prior_successes_marks_a_table_degraded_only_when_something_is_borrowed(lspec):
    """The flag with a pool that has its own successes borrows nothing: the header does not name the prior and the meta (which checkpoints
    record) does not either; with a pool that has none, both do."""
    full = fit_table(jobs(FURNACE, 5, 80, 40) + jobs(DRILL, 5, 80, 40), n_buckets=1, min_jobs=30, prior_successes=True)
    assert D.PRIOR_SUCCESSES_KEY not in full.header and "pool_successes_from_prior" not in full.meta()
    assert full.hash == fit_table(jobs(FURNACE, 5, 80, 40) + jobs(DRILL, 5, 80, 40), n_buckets=1, min_jobs=30).hash
    thin = fit_table(jobs(FURNACE, 5, 8, 2) + jobs(DRILL, 5, 3, 7), n_buckets=1, min_jobs=30, prior_successes=True)
    assert thin.header[D.PRIOR_SUCCESSES_KEY] == DurationTable.load().hash and thin.meta()["pool_successes_from_prior"] == DurationTable.load().hash

