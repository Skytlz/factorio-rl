"""Trace recording / persistence / comparison, on the fake backend."""
import torch

from factorio_rl.envs.macro_vec import EnvConfig, MacroVecEnv
from factorio_rl.spec import MacroCodec, MacroSpec
from factorio_rl.trace import Trace, compare, record_episode

from test_macro_vec import FakeBackend


def test_record_save_load_compare(tmp_path):
    codec = MacroCodec(MacroSpec())
    spec = codec.spec

    def policy(raw, mask, obs):
        a = torch.full((raw.batch,), spec.A_WAIT_LONG)
        return torch.where(mask[:, spec.A_LAUNCH], torch.full_like(a, spec.A_LAUNCH), a)

    env = MacroVecEnv(FakeBackend(codec, 1), codec, EnvConfig(max_game_seconds=1e9, max_steps=10**9))
    tr = record_episode(env, policy, backend_name="fake", meta={"seed": 1})
    assert tr.actions == ["wait_long", "wait_long", "launch"]
    assert tr.episode["launched"] and tr.steps[-1]["after"]["launched"]
    assert tr.steps[-1]["after"]["t"] == 121.0
    assert abs(tr.total_reward() - tr.episode["return"]) < 1e-5
    assert "ROCKET LAUNCHED after 3 decisions" in tr.timeline()
    assert tr.start["stock"] == {"wood": 1.0, "iron-plate": 8.0, "burner-mining-drill": 1.0, "stone-furnace": 1.0}
    p = tmp_path / "t.jsonl"
    tr.save(p)
    back = Trace.load(p)
    assert back.actions == tr.actions and back.episode == tr.episode and back.meta == {"seed": 1}
    c = compare(tr, back)
    assert c["launched"] == (True, True) and c["end_t"] == (121.0, 121.0) and c["techs"] == []
    ts, vs = back.series("stock", "iron-plate")
    assert ts[0] == 60.0 and vs[0] == 8.0


def test_snapshot_shows_where_technologies_were_left_only_with_research_switching():
    from factorio_rl.trace import snapshot

    plain = MacroSpec()
    switch = MacroSpec(plain.gd, research_switch=True)
    raw = MacroCodec(switch).blank_raw(1)
    a, b = switch.techs.index("automation"), switch.techs.index("logistics")
    raw.research_cur[0], raw.research_frac[0] = a, 0.25
    raw.tech_progress[0, a], raw.tech_progress[0, b] = 0.25, 0.4
    snap = snapshot(switch, raw)
    assert snap["research"] == "automation" and snap["research_frac"] == 0.25
    assert snap["tech_progress"] == {"automation": 0.25, "logistics": 0.4}
    assert set(snap) - set(snapshot(plain, raw)) == {"tech_progress"}  # the traces of the default MDP are what they were
