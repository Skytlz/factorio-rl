"""The loop that runs a job through the action interface: ``macro_job_obs`` -> policy -> ``macro_job_step``.

How it is driven (a design choice of this slice, docs/EXECUTOR.md 14.3): the job lives in the game (the mod holds its clock: every
action costs ``place_ticks`` of game time and may only be issued when the clock has been reached); the strategist's steps advance
the game.  After every strategist step the backend calls :meth:`SkillDriver.advance`, which issues actions for as long as the job's
clock is not ahead of the game: a 120-tick BUILD step pays for four 30-tick actions.  An action therefore takes effect when the step
that paid for it has ended (at most one strategist step late; the factory has run through that time).  Cost: two bridge calls per
action (observation, step) plus the one ``macro_jobs`` poll per strategist step that the variant already makes.  A job of the
level-4 cell is 4 placements and a ``done``: about 10 calls for the actions.
"""
from __future__ import annotations

from .task import JobTask, class_request
from .view import JobView


class SkillDriver:
    def __init__(self, jt: JobTask, policy):
        self.jt, self.spec, self.policy = jt, jt.spec, policy
        self.view = JobView(jt)
        self.classes = class_request(jt)
        self.job_id: int | None = None
        self.actions = 0  # actions issued, all jobs
        self.rejected = 0  # actions the mod refused (the mask allowed them: should stay 0)
        self.masked = 0  # actions the policy chose that the mask forbids (replaced by done)
        self.calls = 0  # bridge calls made by the loop
        self.evidence: dict | None = None
        self.why: list[str] = []  # reasons of the first refused actions (the mask allowed them: a finding)
        self.log: list = []  # the last actions and the mod's answers (debugging; bounded)

    @property
    def skill_hash(self) -> str:
        return getattr(self.policy, "skill_hash", "unknown")

    def advance(self, inst, state: dict, limit: int = 64) -> int:
        """Issue the actions the job's clock allows.  ``state`` is the ``macro_jobs`` reply.  -> actions issued."""
        if not state.get("running") or state.get("phase") != "act" or state["now"] < state["clock"]:
            return 0
        sp, n = self.spec, 0
        while n < limit:
            reply = inst.call("macro_job_obs", classes=self.classes)
            self.calls += 1
            if not reply.get("active") or reply["phase"] != "act" or reply["now"] < reply["clock"]:
                break
            if reply["job"] != self.job_id:
                self.job_id = reply["job"]
                self.policy.reset()
            obs, mask = self.view.observe(reply)
            a = int(self.policy.act(obs, mask))
            notes = getattr(self.policy, "notes", None)
            if notes:
                self.why.extend(notes[: max(0, 10 - len(self.why))])
                del notes[:]
                if self.evidence is None:  # the first time a skill gives up: what it saw (a finding to read, not a feature)
                    self.evidence = {k: reply[k] for k in ("phase", "now", "clock", "used", "inv", "own", "rows", "blocked", "goal", "ox", "oy")}
            if not bool(mask[0, a]):
                self.masked += 1
                if len(self.why) < 10:
                    self.why.append(f"masked: {sp.describe_action(a)}")
                a = sp.A_DONE  # a policy must not choose what the mask forbids; end the job cleanly
            dec = sp.decode_action(a)
            if dec is None:
                req = {"kind": "done"}
            elif dec[0] == "remove":
                req = {"kind": "remove", "x": dec[1], "y": dec[2]}
            else:
                name, x, y, d, _ = dec
                req = {"kind": "place", "t": sp.type_index(name), "x": x, "y": y, "d": d}
            res = inst.call("macro_job_step", **req)
            self.log.append((req, res))
            del self.log[:-200]
            self.calls += 1
            n += 1
            self.actions += 1
            if res["s"] == 2:
                self.rejected += 1
                if len(self.why) < 10:
                    self.why.append(str(res.get("why")))
                break
            if res["s"] == 1 or res.get("clock", 0) > res.get("now", 0):
                break  # done, or the clock is ahead of the game: no call to find that out
        return n
