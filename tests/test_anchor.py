"""The KL anchor of PPO (PPOConfig.anchor_*, docs/PPO.md section 14): the KL itself, the term in the loss, the drift meter,
the reference in checkpoints and the evaluation-gated reference of train_macro.  CPU only, toy environments."""
import csv
import json
import math

import pytest
import torch

from factorio_rl import train_macro
from factorio_rl.agent import PPO, PPOConfig, Policy
from factorio_rl.agent import distributions as D
from factorio_rl.agent.toy_envs import TechTreeEnv


def small_cfg(**kw) -> PPOConfig:
    base = dict(rollout_len=32, minibatch_size=2048, hidden_size=64, num_layers=2, lr=3e-3, log_interval=0, save_interval=0)
    base.update(kw)
    return PPOConfig(**base)


def params(model) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


# =============================================================================== the KL
def test_kl_of_masked_distributions():
    torch.manual_seed(0)
    mask = torch.tensor([[True, True, False, True], [True, False, False, False]])
    lp, m = D.masked_log_probs(torch.randn(2, 4), mask)
    lq, _ = D.masked_log_probs(torch.randn(2, 4), mask)
    kl = D.kl(lp, lq, m)
    p, q = lp.exp(), lq.exp()
    by_hand = sum(float(p[0, a] * (lp[0, a] - lq[0, a])) for a in (0, 1, 3))
    assert float(kl[0]) == pytest.approx(by_hand, rel=1e-6)
    assert float(kl[1]) == 0.0  # one valid action: both distributions are the same point
    assert torch.isfinite(kl).all() and float(D.kl(lp, lp, m).abs().max()) == 0.0
    # forward and reverse differ: erosion of an action q takes (p small where q is not) costs more in KL(q || p)
    lp2, m2 = D.masked_log_probs(torch.tensor([[math.log(0.002), 0.0]]), torch.ones(1, 2, dtype=torch.bool))
    lq2, _ = D.masked_log_probs(torch.tensor([[math.log(0.057 / 0.943), 0.0]]), torch.ones(1, 2, dtype=torch.bool))
    assert float(D.kl(lq2, lp2, m2)) > 2 * float(D.kl(lp2, lq2, m2))


def test_kl_gradient_is_finite_with_masked_actions():
    logits = torch.randn(3, 5, requires_grad=True)
    mask = torch.tensor([[True, False, True, True, False]] * 3)
    lp, m = D.masked_log_probs(logits, mask)
    ref, _ = D.masked_log_probs(torch.randn(3, 5), mask)
    D.kl(ref, lp, m).sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert float(logits.grad[:, [1, 4]].abs().max()) == 0.0  # masked logits get no gradient


# =============================================================================== the trainer
def test_reference_with_zero_coefficient_only_measures():
    """A reference with anchor_coef 0 changes nothing in training (the meter draws no random numbers), and it is measured."""
    cfg = small_cfg(seed=4, total_steps=3 * 32 * 32)
    plain = PPO(TechTreeEnv(32, seed=0), cfg, verbose=False, tensorboard=False)
    measured = PPO(TechTreeEnv(32, seed=0), cfg, verbose=False, tensorboard=False)
    measured.set_anchor(measured.model, {"step": 0})
    plain.learn()
    row = measured.learn()
    a, b = params(plain.model), params(measured.model)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert row["anchor/kl_fwd"] > 0 and row["anchor/kl_rev"] > 0 and math.isnan(row["loss/anchor_kl"])
    assert row["anchor/ref_step"] == 0 and row["anchor/coef"] == 0


def test_a_strong_anchor_holds_the_policy_near_its_reference():
    def drift(coef: float) -> float:
        cfg = small_cfg(seed=2, total_steps=12 * 32 * 32, anchor_coef=coef)
        ppo = PPO(TechTreeEnv(32, seed=1), cfg, verbose=False, tensorboard=False)
        ppo.set_anchor(ppo.model, {"step": 0})
        row = ppo.learn()
        if coef > 0:
            assert row["loss/anchor_kl"] >= 0
        return row["anchor/kl_fwd"]

    free, held = drift(0.0), drift(3.0)
    assert free > 0.05  # the toy task moves the initially uniform policy a long way
    assert held < 0.2 * free


def test_reverse_kl_is_accepted_and_bad_settings_are_refused():
    ppo = PPO(TechTreeEnv(8, seed=0), small_cfg(anchor_coef=1.0, anchor_kl="reverse", total_steps=2 * 32 * 8), verbose=False,
              tensorboard=False)
    ppo.set_anchor(ppo.model)
    assert ppo.learn()["loss/anchor_kl"] >= 0
    with pytest.raises(ValueError, match="anchor_kl"):
        PPO(TechTreeEnv(8, seed=0), small_cfg(anchor_kl="both"), verbose=False, tensorboard=False)
    with pytest.raises(ValueError, match="anchor_coef"):
        PPO(TechTreeEnv(8, seed=0), small_cfg(anchor_coef=-1.0), verbose=False, tensorboard=False)


def test_the_reference_is_kept_in_checkpoints_and_left_out_of_snapshots(tmp_path):
    cfg = small_cfg(seed=1, total_steps=2 * 32 * 16, anchor_coef=0.5, snapshot_steps=512)
    ppo = PPO(TechTreeEnv(16, seed=0), cfg, run_dir=tmp_path / "run", verbose=False, tensorboard=False)
    ppo.set_anchor(ppo.model, {"step": 0, "launched_rate": 0.25})
    ref = params(ppo.anchor_model)
    ppo.learn()
    assert not all(torch.equal(ref[k], v) for k, v in params(ppo.model).items())  # the policy moved, the reference did not
    assert all(torch.equal(ref[k], v) for k, v in params(ppo.anchor_model).items())
    assert not any(p.requires_grad for p in ppo.anchor_model.parameters())

    again = PPO(TechTreeEnv(16, seed=0), cfg, verbose=False, tensorboard=False)
    again.load(tmp_path / "run" / "ckpt_latest.pt")
    assert again.anchor_info == {"step": 0, "launched_rate": 0.25}
    assert all(torch.equal(ref[k], v) for k, v in params(again.anchor_model).items())

    snap = sorted((tmp_path / "run" / "snapshots").glob("*.pt"))[-1]
    assert "anchor" not in torch.load(snap, weights_only=True)
    Policy.load(snap, "cpu")  # still a policy
    from_snap = PPO(TechTreeEnv(16, seed=0), cfg, verbose=False, tensorboard=False)
    from_snap.set_anchor(from_snap.model)
    from_snap.load(snap)  # a checkpoint without a reference leaves none behind
    assert from_snap.anchor_model is None and from_snap.anchor_info == {}

    other = PPO(TechTreeEnv(16, seed=0), small_cfg(hidden_size=32), verbose=False, tensorboard=False)
    with pytest.raises(ValueError, match="anchor reference"):
        other.load_anchor(tmp_path / "run" / "ckpt_latest.pt")
    same = PPO(TechTreeEnv(16, seed=0), cfg, verbose=False, tensorboard=False)
    same.load_anchor(snap)
    assert same.anchor_info["step"] == torch.load(snap, weights_only=True)["global_step"]
    assert same.global_step == 0  # only the reference is taken


# =============================================================================== train_macro
TOY = ["--backend", "toy-techtree", "--num-envs", "16", "--rollout-len", "16", "--hidden-size", "32", "--num-layers", "1",
       "--minibatch-size", "128", "--device", "cpu", "--no-tensorboard", "--seed", "3"]


def test_train_macro_picks_the_reference_by_evaluation(tmp_path):
    """The first evaluation that reaches anchor_start becomes the reference; later ones only with anchor_margin more."""
    res = train_macro.main(TOY + ["--total-steps", str(8 * 256), "--run-name", "anc", "--runs-dir", str(tmp_path),
                                  "--anchor-coef", "0.1", "--anchor-eval-steps", "512", "--anchor-eval-episodes", "16",
                                  "--anchor-eval-gate", "0", "--anchor-start", "0", "--anchor-margin", "2"])
    run = tmp_path / "anc"
    log = json.loads((run / "anchor_log.json").read_text())
    assert [e["steps"] for e in log] == [512, 1024, 1536, 2048]
    assert log[0]["taken"] and log[0]["ref_step"] is None
    assert not any(e["taken"] for e in log[1:]) and all(e["ref_step"] == 512 for e in log[1:])  # a margin of 2 is never met
    ckpt = torch.load(run / "ckpt_latest.pt", weights_only=True)
    assert ckpt["anchor"]["info"]["step"] == 512 and res["global_step"] == 2048
    with open(run / "progress.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert "anchor/kl_fwd" in rows[0] and rows[0]["anchor/kl_fwd"] in ("", "nan")  # the column from the first row on, empty
    assert float(rows[-1]["anchor/ref_step"]) == 512 and float(rows[-1]["loss/anchor_kl"]) >= 0

    # a resume keeps the checkpoint's reference and the log
    train_macro.main(["--resume", str(run), "--total-steps", str(10 * 256), "--device", "cpu", "--no-tensorboard"])
    log = json.loads((run / "anchor_log.json").read_text())
    assert [e["steps"] for e in log] == [512, 1024, 1536, 2048, 2560] and log[-1]["ref_step"] == 512


def test_train_macro_fixed_reference_from_a_checkpoint(tmp_path):
    train_macro.main(TOY + ["--total-steps", str(2 * 256), "--run-name", "base", "--runs-dir", str(tmp_path)])
    base = tmp_path / "base" / "ckpt_latest.pt"
    train_macro.main(["--resume", str(base), "--run-name", "cont", "--runs-dir", str(tmp_path), "--total-steps", str(4 * 256),
                      "--anchor-coef", "0.3", "--anchor-ref", str(base), "--device", "cpu", "--no-tensorboard"])
    ckpt = torch.load(tmp_path / "cont" / "ckpt_latest.pt", weights_only=True)
    start = torch.load(base, weights_only=True)
    assert ckpt["anchor"]["info"] == {"source": str(base), "step": 512}
    assert all(torch.equal(start["model"][k], v) for k, v in ckpt["anchor"]["model"].items())
    assert not (tmp_path / "cont" / "anchor_log.json").exists()  # no evaluations: the reference is fixed

    # with evaluations as well, the given reference is scored once on the same maps before the first comparison
    train_macro.main(["--resume", str(base), "--run-name", "cont2", "--runs-dir", str(tmp_path), "--total-steps", str(6 * 256),
                      "--anchor-ref", str(base), "--anchor-eval-steps", "512", "--anchor-eval-episodes", "16", "--anchor-start", "0",
                      "--anchor-margin", "2", "--device", "cpu", "--no-tensorboard"])
    log = json.loads((tmp_path / "cont2" / "anchor_log.json").read_text())
    assert [e["steps"] for e in log] == [1024, 1536] and log[0]["ref_step"] == 512 and log[0]["ref_launched_rate"] is not None
    assert not any(e["taken"] for e in log)
