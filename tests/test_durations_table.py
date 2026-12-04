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
    """A bucket with 100 successes and 5 failures keeps its successes and borrows its failure durations, from the nearest bucket of the kind
    that has 30 failures (not from the pool), and its draw is counted as borrowed (nothing else of the bucket is)."""
    recs = jobs(DRILL, 0, 100, 5, ok_ticks=700, bad_ticks=111) + jobs(DRILL, 500, 10, 90, ok_ticks=800, bad_ticks=222)
    recs += jobs(FURNACE, 0, 300, 100, ok_ticks=900, bad_ticks=333) + jobs(FURNACE, 500, 500, 100, ok_ticks=900, bad_ticks=333)  # (more up there: the edge)
    t = fit_table(recs, n_buckets=2, min_jobs=30)
    assert t.bucket_edges.tolist() == [500.0]
    b = bind(t, lspec)
    k = lspec.kind_index[DRILL]
    assert b.tq[k, 0, 0] == 700.0 and b.tq[k, 1, 0] == 700.0  # bucket 1 has 10 successes: it reads bucket 0's
    assert b.tqf[k, 0, 0] == 222.0 and b.tqf[k, 1, 0] == 222.0  # bucket 0 has 5 failures: it reads bucket 1's 90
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
    assert b.tqf[k, :, 0].tolist() == [22.0, 22.0]  # failure durations: from the same bucket, not from the successes
    assert b.plc[k].tolist() == [7.0, 7.0]
    assert b.borrowed[k].tolist() == [True, False]
    for q in b.borrowed_by:
        assert b.borrowed_by[q][k].tolist() == [True, False] or q == "items", q


def test_d9_the_union_of_the_borrowed_quantities_is_the_flag_of_the_draw(lspec):
    """Bucket 0 of the kind has everything of its own except one quantity at a time: that alone marks its draws as borrowed."""
    for ok, bad, flag in ((100, 100, False), (100, 5, True), (5, 100, True)):  # (successes, failures): failure durations / success durations thin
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
def test_the_shipped_prior_binds_bit_for_bit_as_before_the_three_populations(spec):
    """The digest was taken on master (acbae1d): every bound array that is a copy of the table (the derived ``mean_ticks`` is a float32 sum
    whose order the platform may change) for three job specs.  A prior counts nothing, so every quantity is populated and nothing is borrowed."""
    t = DurationTable.load()
    assert t.hash == "812b17de7b3c"
    specs = {"ins": MacroSpec(spec.gd, logistics="inserters", builder_jobs=True),
             "full": MacroSpec(spec.gd, logistics="inserters", remove=True, bill=True, builder_jobs=True),
             "belts": MacroSpec(spec.gd, logistics="belts", remove=True, bill=True, builder_jobs=True)}
    h = hashlib.sha256()
    for n, sp in specs.items():
        b = bind(t, sp)
        assert not bool(b.borrowed.any()) and b.report["borrowed_buckets"] == 0 and b.report["row_fallbacks"] == []
        for a in ("edges", "tq", "tqf", "pok", "plc", "items", "ppart", "rate", "ret", "borrowed"):
            x = getattr(b, a).numpy()
            h.update(f"{n}.{a}".encode()), h.update(str(x.shape).encode()), h.update(np.ascontiguousarray(x).tobytes())
    assert h.hexdigest()[:16] == "380c138f12e5c47f"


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
    """What a bound row must read, from the log alone: the same-kind bucket nearest to the bucket (the lower on a tie) that has ``min_jobs`` of the
    quantity's count, else the pooled builds' one; nothing from a population that is not there."""

    def __init__(self, recs, edges, min_jobs):
        self.edges, self.nb, self.mj = np.asarray(edges), len(edges) + 1, min_jobs
        self.typ = lambda r: r.get("job_type", "build")
        self.pool = self.stats([r for r in recs if self.typ(r) == "build"])
        self.recs = recs

    def stats(self, sel):
        d = [{"all": 0, "succ": [], "fail": [], "jobs": 0, "plc": []} for _ in range(self.nb)]
        for r in sel:
            s = d[int(np.searchsorted(self.edges, r["machines_at_start"], side="right"))]
            s["all"] += 1
            if r["status"] != "timeout":
                s["jobs"] += 1
                s["plc"].append(r["placements"])
                s["succ" if r["status"] == "connected" else "fail"].append(r["ticks"])
        return d

    def own(self, name):
        return self.stats([r for r in self.recs if (self.typ(r) == "build" and r["kind"] == name) or self.typ(r) == name])

    def source(self, own, b, count):
        """(stats of the source bucket) for bucket ``b``: own row first, then the pool; None if neither has ``min_jobs`` of the count."""
        for rows in (own, self.pool):
            cand = [i for i, s in enumerate(rows) if count(s) >= self.mj]
            if cand:
                return rows[cand[int(np.argmin([abs(i - b) for i in cand]))]]
        return None


def test_property_random_logs_bind_each_quantity_from_its_own_population(lspec):
    names = [k.name for k in lspec.kinds][:6]
    N, checked, skipped, own_rates, thin_rates = 5000, 0, 0, 0, 0
    for seed in range(120):
        g = np.random.default_rng(seed)
        recs = random_log(g, names)
        mj = int(g.choice([10, 20, 30]))
        t = fit_table(recs, n_buckets=int(g.integers(1, 5)), min_jobs=mj)
        orc = Oracle(recs, t.bucket_edges, mj)
        try:
            b = bind(t, lspec)
        except DurationError:  # (the pooled builds have no bucket with min_jobs successes: refused, and the oracle agrees)
            assert all(len(s["succ"]) < mj for s in orc.pool), seed
            skipped += 1
            continue
        gen = torch.Generator().manual_seed(seed)
        owners = [(lspec.kind_index[n], n) for n in names] + [(lspec.n_kinds + JOB_CLASSES.index(c), c) for c in JOB_CLASSES]
        for r, name in owners:
            own = orc.own(name)
            for bk in range(b.nb):
                where = f"seed {seed} row {name} bucket {bk}"
                src = orc.source(own, bk, lambda s: s["all"])  # the rate: every job of the bucket
                measured = len(src["succ"]) / src["all"]
                assert float(b.pok[r, bk]) == pytest.approx(measured, abs=1e-6), where
                if own[bk]["all"] >= mj:  # a bucket with min_jobs jobs of any outcome binds its OWN rate, within the sampling error of 5000 draws
                    own_rates += 1
                    assert src is own[bk]
                    drawn = float((torch.rand(N, generator=gen) < b.pok[r, bk]).float().mean())
                    assert abs(drawn - own[bk]["succ"].__len__() / own[bk]["all"]) < 4.5 * (0.25 / N) ** 0.5, where
                else:
                    thin_rates += 1
                sp = orc.source(own, bk, lambda s: len(s["succ"]))
                fp = orc.source(own, bk, lambda s: len(s["fail"]))
                pl = orc.source(own, bk, lambda s: s["jobs"])
                assert pl is not None and float(b.plc[r, bk]) == pytest.approx(np.mean(pl["plc"]), rel=1e-5), where
                u = torch.rand(N, generator=gen)
                row_t, bk_t = torch.full((N,), r, dtype=torch.long), torch.full((N,), bk, dtype=torch.long)
                if float(b.pok[r, bk]) > 0.0:  # a success duration is drawn from the successes of its source, never from a population without
                    assert sp is not None, where
                    lo, hi = min(sp["succ"]), max(sp["succ"])
                    s = b.ticks(row_t, bk_t, u, torch.ones(N, dtype=torch.bool))
                    assert float(s.min()) >= lo - 1e-3 and float(s.max()) <= hi + 1e-3 and float(s.min()) >= SUCC_LO - 1e-3, where
                if float(b.pok[r, bk]) < 1.0:  # a failure duration: the failures of its source, else (none measured anywhere) the success durations
                    f = b.ticks(row_t, bk_t, u, torch.zeros(N, dtype=torch.bool))
                    lo, hi = (min(fp["fail"]), max(fp["fail"])) if fp is not None else (min(sp["succ"]), max(sp["succ"]))
                    assert float(f.min()) >= lo - 1e-3 and float(f.max()) <= hi + 1e-3, where
                checked += 1
    assert skipped <= 12 and checked > 2000 and own_rates > 300 and thin_rates > 300, (skipped, checked, own_rates, thin_rates)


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
