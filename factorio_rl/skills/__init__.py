"""Skills of the job protocol (docs/EXECUTOR.md section 14, docs/LEARNED_LOGISTICS.md section 3.3).

Under ``MacroSpec(logistics="inserters")`` a BUILD of a kind that has a skill is a job run by the one builder beside the factory
(``mod/factorio_rl_bridge/scripts/macro_skill.lua``).  This package is the Python side: it turns the mod's raw job records into
``logi-job/2`` lines (``factorio_rl.trace.load_jobs``) with the reference flow of ``factorio_rl.flow``, and names the skill.
"""
from .jobs import ORACLE_SKILL_HASH, SKILL_LEVEL, SKILL_WINDOW, job_record, skill_record_row
from .oracle import OracleSkillStub
from .checkpoint import CheckpointSkill, random_checkpoint
from .driver import SkillDriver
from .task import JobTask, class_request, load_task, task_request
from .view import JobView

__all__ = ["ORACLE_SKILL_HASH", "SKILL_LEVEL", "SKILL_WINDOW", "job_record", "skill_record_row", "OracleSkillStub", "CheckpointSkill",
           "random_checkpoint", "SkillDriver", "JobTask", "JobView", "class_request", "load_task", "task_request"]
