"""Measured job durations in the simulator (slice M of wave 2, docs/SIM.md section 14, docs/SCRIPTED_EXECUTOR.md sections 6 and 8).

No game needed.  What this file pins:

* the default simulator is bit for bit what it was before slice M (digests of seeded games recorded from the origin code, 6026e5f);
* a duration table is data (file, hash, prior vs measured) and ``fit_durations`` recovers the distribution that generated a log;
* under ``MacroSpec(logistics=...)`` with a table a BUILD is a job: drawn duration, builder busy, the machine at the due time,
  the bill back on a failed draw, housekeeping occupying the builder, REMOVE and CONNECT with their effects.

Tests that need slice N (the REMOVE action and the builder-busy mask clause in ``spec.py``) are marked ``needs slice N`` and skip
until N lands; REMOVE and CONNECT are exercised meanwhile through ``JobSpec``, a stand-in that gives the spec the layout the seam
``job_action_layout`` assumes (docs/SIM.md section 14.7).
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
from factorio_rl.sim.factory_sim import job_action_layout
from factorio_rl.spec import TICKS_PER_SECOND, MacroCodec, MacroSpec
from factorio_rl.trace import JOBS_FORMAT, load_jobs

ROOT = Path(__file__).resolve().parent.parent
SJOB = 0x6A6F62  # FactorySim's job stream: Generator(cpu).manual_seed(seed ^ SJOB); reset draws [n, 2], then every step [n, 6]


@pytest.fixture(scope="module")
def spec():
    return MacroSpec()


@pytest.fixture(scope="module")
def lspec(spec):
    return MacroSpec(spec.gd, logistics="inserters")


@pytest.fixture(scope="module")
def lcodec(lspec):
    return MacroCodec(lspec)


# ============================================================================= the default simulator is unchanged
ORIGIN_RAW_SKIPPED = ("pending_job", "connect_ok", "connect_need")


def digest(sp, seed=31, steps=90, n=16, **sim_kw):
    """sha256 over every observation, mask, reward, done flag and RawObs field of a seeded game (cpu, float32)."""
    sim = FactorySim(sp, n, "cpu", SimConfig(), seed=seed, **sim_kw)
    g = np.random.default_rng(seed)
    for e in range(n):
        techs = [t for t in sp.techs if g.random() < 0.9]
        sim.set_state(e, stock={k: float(g.integers(0, 80)) for k in sp.items}, techs=techs,
                      machines={k.name: int(g.integers(0, 3)) for k in sp.kinds if k.role != "silo"})
    sim.set_state(stock={"coal": 300.0})
    codec = MacroCodec(sp)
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
            if f not in ORIGIN_RAW_SKIPPED:  # the fields slice N added to RawObs are not in the digests recorded at origin
                put(getattr(env.raw, f))
    return h.hexdigest()[:16]


# Recorded by running ``digest`` on the ORIGIN checkout (6026e5f, before slice M) on the machine that ran the slice: a cpu / float32
# digest, exact on that class of machine (the portable check of the same game is PEACEFUL_FINGERPRINT in tests/test_sim.py).
ORIGIN_DIGESTS = {"default": ("55897a13be6c", "b79682e9de793083"), "defence": ("b6eec2a0d3cf", "2d09260075d72868"),
                  "inserters": ("cf2b31eaa26b", "244051d961915117")}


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


def test_a_table_needs_a_logistics_spec_and_a_variant_without_one_is_flat(spec, lspec):
    with pytest.raises(ValueError, match="logistics"):
        lsim(spec, hand_table())
    sim = FactorySim(lspec, 2, "cpu", SimConfig.deterministic())
    assert sim.job_meta() == {"duration_table": None, "flat_build_time": True, "ranges": None}  # says flat_build_time
    assert FactorySim(spec, 1, "cpu", SimConfig.deterministic()).job_meta()["flat_build_time"] is False
    sim.set_state(stock={"stone-furnace": 1})
    step(sim, "build", FURNACE)
    assert float(sim.machines[0, lspec.kind_index[FURNACE]]) == 1.0 and float(sim.raw().t[0]) == 2.0  # the machine at once, 120 ticks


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
    step(sim, "build", FURNACE)  # issue time 120 ticks (the static BUILD time of the spec; slice N shortens it)
    raw = sim.raw()
    assert float(raw.machines[0, k]) == 0.0 and float(sim.stock[0, lspec.item_index["stone-furnace"]]) == 1.0  # bill taken, no machine yet
    assert float(raw.builder_busy[0]) == (3000 - 120) / TICKS_PER_SECOND and int(sim.pend_due[0]) == 3000
    step(sim, "build", FURNACE, check=False)  # one builder: refused (slice N's mask clause hides it from a policy)
    assert not bool(sim.last_valid[0]) and int(sim.invalid_count[0]) == 1 and float(sim.stock[0, lspec.item_index["stone-furnace"]]) == 1.0
    seen = []
    while float(sim.raw().builder_busy[0]) > 0:
        step(sim, "wait")
        seen.append((int(sim.tick[0]), float(sim.machines[0, k]), float(sim.raw().builder_busy[0])))
    ticks = [t for t, _, _ in seen]
    assert ticks == [840, 1440, 2040, 2640, 3240]  # 240 + 600 per WAIT
    assert [m for _, m, _ in seen] == [0, 0, 0, 0, 1]  # present at the first step end at or after the due tick 3000, not at the start
    assert [b for *_, b in seen] == [(3000 - t) / TICKS_PER_SECOND for t in ticks[:4]] + [0.0]
    step(sim, "build", FURNACE)  # idle again
    assert int(sim.pend_due[0]) == 3240 + 3000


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

# ============================================================================= REMOVE and CONNECT
class JobSpec:
    """A stand-in for slice N's spec: the real spec with the action layout that ``job_action_layout`` assumes (REMOVE(kind) for every
    kind, one CONNECT) appended after the real actions, 30 ticks of issue time each.  Same fingerprint, so the real codec serves."""

    def __init__(self, base, remove_kinds=None):
        self._base = base
        self.remove_kinds = list(range(base.n_kinds)) if remove_kinds is None else list(remove_kinds)
        n0 = base.n_actions
        self.remove_slice = slice(n0, n0 + len(self.remove_kinds))
        self.connect_slice = slice(self.remove_slice.stop, self.remove_slice.stop + 1)
        self.n_actions = self.connect_slice.stop
        self.action_durations = np.concatenate([base.action_durations, np.full(self.n_actions - n0, 30, np.int64)])

    def __getattr__(self, name):
        return getattr(self._base, name)


def test_the_seam_reads_the_layout_from_the_spec_and_the_default_has_none(spec, lspec):
    assert job_action_layout(spec) == job_action_layout(lspec) == {"remove": None, "connect": None, "remove_kinds": None}
    sp = JobSpec(lspec, remove_kinds=[3, 5])
    lay = job_action_layout(sp)
    assert lay["remove"] == sp.remove_slice and lay["connect"] == sp.connect_slice and lay["remove_kinds"] == [3, 5]
    sim = FactorySim(sp, 1, "cpu", SimConfig.deterministic(), codec=MacroCodec(lspec), duration_table=hand_table())
    assert sim.act_type[sp.remove_slice].tolist() == [6, 6] and sim.act_type[sp.connect_slice].tolist() == [7]
    assert sim.act_kind[sp.remove_slice].tolist() == [3, 5] and bool((sim.act_type[:lspec.n_actions] < 6).all())


def test_remove_takes_the_machine_out_when_done_and_pays_its_share_of_the_item(lspec, lcodec):
    sp = JobSpec(lspec)
    k, item = lspec.kind_index[FURNACE], lspec.item_index["stone-furnace"]
    rm = sp.remove_slice.start + k
    sim = lsim(sp, hand_table(ticks=(1000.0, 1000.0), ret=1.0), n=2, codec=lcodec)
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
    sim = lsim(sp, hand_table(ticks=(500.0, 500.0), ret=0.5), n=1, codec=lcodec)
    sim.set_state(machines={FURNACE: 2}, stock={"stone-furnace": 0.0})
    step(sim, rm)
    step(sim, "wait", n=2)
    assert float(sim.machines[0, k]) == 1.0 and float(sim.stock[0, item]) == 0.0
    # a machine destroyed while the job runs (the enemy model does that): no refund, no machine out of nothing
    sim = lsim(sp, hand_table(ticks=(500.0, 500.0), ret=1.0), n=1, codec=lcodec)
    sim.set_state(machines={FURNACE: 1}, stock={"stone-furnace": 0.0})
    step(sim, rm)
    sim.machines[0, k] = 0.0
    step(sim, "wait", n=2)
    assert float(sim.machines[0, k]) == 0.0 and float(sim.stock[0, item]) == 0.0 and not bool(sim.pend_active.any())
    # a failed remove changes nothing; a drill's ore leaves its reach with it
    sim = lsim(sp, hand_table(ticks=(500.0, 500.0), p=0.0, ret=1.0), n=1, codec=lcodec)
    sim.set_state(machines={FURNACE: 2}, stock={"stone-furnace": 0.0})
    step(sim, sp.remove_slice.start + k)
    step(sim, "wait", n=2)
    assert float(sim.machines[0, k]) == 2.0 and float(sim.stock[0, item]) == 0.0
    kd = lspec.kind_index[DRILL]
    sim = lsim(sp, hand_table(ticks=(500.0, 500.0), ret=1.0), n=1, codec=lcodec)
    sim.set_state(machines={DRILL: 2}, stock={"electric-mining-drill": 0.0})
    slot = float(sim.slot_ore[0, 0])
    assert float(sim.reach()[0, kd]) == 2 * slot
    step(sim, sp.remove_slice.start + kd)
    step(sim, "wait", n=2)
    assert float(sim.machines[0, kd]) == 1.0 and float(sim.reach()[0, kd]) == slot and float(sim.stock[0, lspec.item_index["electric-mining-drill"]]) == 1.0


def test_connect_spends_the_tables_bill_and_returns_it_when_the_draw_fails(lspec, lcodec):
    sp = JobSpec(lspec)
    cn, plate = sp.connect_slice.start, lspec.item_index["iron-plate"]
    for p in (1.0, 0.0):
        sim = lsim(sp, hand_table(ticks=(500.0, 500.0), p=p, items={"iron-plate": 4.0}), n=3, codec=lcodec)
        sim.set_state(0, stock={"iron-plate": 10.0})
        sim.set_state(1, stock={"iron-plate": 3.0})  # short of the bill of 4: refused
        sim.set_state(2, stock={"iron-plate": 4.0})
        step(sim, cn, check=False)
        assert sim.last_valid.tolist() == [True, False, True] and sim.pend_cls.tolist()[0::2] == [1, 1]
        assert sim.stock[:, plate].tolist() == [6.0, 3.0, 0.0] and float(sim.raw().builder_busy[0]) == pytest.approx((500 - 30) / TICKS_PER_SECOND)
        step(sim, "wait", n=2)
        assert sim.connected.tolist() == ([1, 0, 1] if p else [0, 0, 0])
        assert sim.stock[:, plate].tolist() == ([6.0, 3.0, 0.0] if p else [10.0, 3.0, 4.0])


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
    rate, M = 100.0, 100  # 5.6 arrivals of 2000 ticks per 120-tick step
    t = hand_table(ticks=(30.0, 30.0), rates={"haul": rate})  # builds are over inside the step; a haul takes 2000 ticks
    t.rows["haul"].ticks_q[:] = 2000.0
    t.hash = t.to_dict()["hash"]
    busy = lsim(lspec, t, n, seed=4)
    busy.set_state(machines={FURNACE: M}, stock={"stone-furnace": 1000.0})
    lam_step = rate * M * 120 / 216000
    step(busy, "build", FURNACE, n=steps)
    assert int(busy.hk_ticks.sum()) == 0 and int(busy.occ_ticks.sum()) == n * steps * 30  # not one tick of housekeeping ran
    assert float(busy.hk_backlog_ticks.float().mean()) == pytest.approx(
        sum(rate * (M + k) * 120 / 216000 * 2000 for k in range(steps)), rel=0.03) and lam_step > 5  # (each build adds a machine, so a higher rate)
    t.rows["*"].ticks_q[:] = 3000.0  # a long job holds the builder: arrivals during it are kept, not dropped
    t.hash = t.to_dict()["hash"]
    slow = lsim(lspec, t, 1024, seed=5)
    slow.set_state(machines={FURNACE: M}, stock={"stone-furnace": 5.0})
    step(slow, "build", FURNACE)
    step(slow, "wait", n=4)  # 2520 ticks in all, the job runs to 3000
    assert bool(slow.pend_active.all()) and int(slow.hk_ticks.sum()) == 0
    assert float(slow.hk_backlog_ticks.float().mean()) == pytest.approx(rate * M * 2520 / 216000 * 2000, rel=0.02)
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
def test_the_tables_hash_and_the_ranges_are_recorded_and_a_mismatch_warns(lspec):
    a, b = lsim(lspec, hand_table(ticks=(1.0, 2.0))), lsim(lspec, hand_table(ticks=(1.0, 3.0)), job_time_scale=(1.0, 2.0))
    ma, mb = a.job_meta(), b.job_meta()
    assert ma["duration_table"] == {"hash": a.duration_table.hash, "label": "measured", "format": D.FORMAT, "min_jobs": 1, "n_buckets": 1}
    assert ma["ranges"]["job_time_scale"] == [1.0, 1.0] and mb["ranges"]["job_time_scale"] == [1.0, 2.0]
    assert D.mismatch_warnings(ma, ma) == [] and D.mismatch_warnings(None, None) == []
    msgs = D.mismatch_warnings(ma, mb)
    assert len(msgs) == 2 and "duration table" in msgs[0] and "duration ranges" in msgs[1]
    with pytest.warns(UserWarning, match="checkpoint: duration table"):
        D.warn_on_mismatch(ma, mb)
    flat = FactorySim(lspec, 1, "cpu", SimConfig.deterministic()).job_meta()
    assert "no table (flat build time)" in D.mismatch_warnings(flat, ma)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        D.warn_on_mismatch(ma, ma)
    assert a.spec.fingerprint == lspec.fingerprint == "cf2b31eaa26b"  # the table is not part of the spec fingerprint

# ============================================================================= robustness and cost
def test_fuzz_with_the_prior_table_housekeeping_and_a_builder_busy_mask(lspec, lcodec):
    """Random valid actions, the builder-busy clause of slice N emulated on the mask (BUILD off while busy): every action is accepted,
    the pending slot stays consistent, stocks stay whole and non-negative, jobs and housekeeping do happen."""
    from test_sim import rich_state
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
               D.BoundDurations.bucket, D.BoundDurations.ticks, quantile_at):
        clean(inspect.getsource(fn), fn.__name__, cpu_ok=fn is FactorySim._housekeeping_draw)
    seen = 0
    for fn in (FactorySim.step, FactorySim._apply_actions, FactorySim._finish, FactorySim.raw, FactorySim.reset):
        src = textwrap.dedent(inspect.getsource(fn))
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, (ast.If, ast.IfExp)) and ast.unparse(node.test) == "self._jobs":
                parts = node.body if isinstance(node, ast.If) else [node.body]
                for p in parts:
                    clean(ast.unparse(p), fn.__name__ + ": the self._jobs branch")
                    seen += 1
    assert seen >= 8  # step, _apply_actions (two), _finish (two), raw (two), reset: the branches were really found


def best_step_time(sim, a, reps=4, steps=12):
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(steps):
            sim.step(a)
        out.append((time.perf_counter() - t0) / steps)
    return min(out)


def test_a_step_with_the_table_costs_a_small_factor_of_a_step_without(lspec):
    """Smoke bound on cpu at 512 envs (the 4096-env figures of docs/SIM.md section 14.8 come from scripts/sim_bench.py)."""
    from test_sim import rich_state
    n = 512
    plain = FactorySim(lspec, n, "cpu", SimConfig(), seed=3)
    tab = FactorySim(lspec, n, "cpu", SimConfig(), seed=3, duration_table=DurationTable.load())
    for s in (plain, tab):
        rich_state(s, lspec, seed=2)
    a = torch.full((n,), lspec.A_WAIT_LONG, dtype=torch.long)
    for s in (plain, tab):
        s.step(a)  # warm up
    ratio = best_step_time(tab, a) / best_step_time(plain, a)
    assert ratio < 4.0, ratio


# ============================================================================= waits for slice N (skipped until spec.py has landed)
NEEDS_N = "needs slice N (MacroSpec(remove=True, builder_jobs=True), its remove_slice and builder-busy mask clause; docs/SIM.md section 14.7): complete after N merges"


@pytest.fixture(scope="module")
def nspec(spec):
    """The variant spec of slice N (REMOVE and the builder-busy clause), or None while its keywords do not exist."""
    try:
        return MacroSpec(spec.gd, logistics="inserters", remove=True, builder_jobs=True)
    except TypeError:
        return None


def test_the_codec_masks_build_and_remove_while_the_builder_is_busy_needs_slice_N(nspec):
    if nspec is None or not getattr(nspec, "remove", False):
        pytest.skip(NEEDS_N)
    codec = MacroCodec(nspec)
    sim = lsim(nspec, hand_table(ticks=(3000.0, 3000.0)), codec=codec)
    sim.set_state(machines={FURNACE: 2}, stock={"stone-furnace": 3})
    free = codec.action_mask(sim.raw())[0]
    build, remove = nspec.encode_action("build", FURNACE), nspec.encode_action("remove", FURNACE)
    assert bool(free[build]) and bool(free[remove])
    step(sim, "build", FURNACE)
    busy = codec.action_mask(sim.raw())[0]
    assert float(sim.raw().builder_busy[0]) > 0 and not bool(busy[nspec.build_slice].any()) and not bool(busy[nspec.remove_slice].any())
    assert bool(busy[nspec.A_WAIT]) and float(sim.raw().t[0]) == nspec.action_durations[build] / TICKS_PER_SECOND  # (the issue time of N)


def test_the_simulator_plays_the_real_remove_action_of_the_spec_needs_slice_N(nspec):
    if nspec is None or not getattr(nspec, "remove", False):
        pytest.skip(NEEDS_N)
    codec = MacroCodec(nspec)
    sim = lsim(nspec, hand_table(ticks=(500.0, 500.0)), codec=codec)
    lay = job_action_layout(nspec)
    assert lay["remove"] == nspec.remove_slice and lay["remove_kinds"] == list(range(nspec.remove_slice.stop - nspec.remove_slice.start))
    k = nspec.kind_index[FURNACE]
    sim.set_state(machines={FURNACE: 2})
    step(sim, "remove", FURNACE)
    step(sim, "wait", n=3)
    assert float(sim.machines[0, k]) == 1.0
    assert nspec.decode_action(nspec.encode_action("remove", FURNACE)) == ("remove", FURNACE)


# ============================================================================= throughput (python tests/test_sim_durations.py --envs 4096 --device cuda)
def bench(n: int, device: str, steps: int = 60, warmup: int = 15) -> dict:
    """Env-steps per second of ``FactorySim.step`` + ``raw`` alone (the mask and the sampling are not timed), uniformly random valid
    actions from a rich state, as scripts/sim_bench.py's number (a): the default spec, the logistics variant with the flat BUILD time
    (no table), and the variant with the shipped prior table (BUILD off while the builder is busy, as slice N's mask will have it)."""
    base = MacroSpec()
    out = {}
    for name, sp, tab in (("default", base, None), ("variant, flat", MacroSpec(base.gd, logistics="inserters"), None),
                          ("variant, table", MacroSpec(base.gd, logistics="inserters"), DurationTable.load())):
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