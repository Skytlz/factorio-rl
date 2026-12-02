"""The job's task: the arena level the skill was trained on, read from the level itself (nothing is written a second time).

``load_task("level-4")`` returns the level's :class:`TaskSpec` and :class:`ArenaSpec`; ``task_request`` is what the mod needs of it
(``cfg.job_task`` of ``macro_reset``), ``class_request`` the mask classes of the ArenaSpec in the mod's terms.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..envs.micro_env import ArenaSpec, TaskSpec, make_level


@dataclass
class JobTask:
    name: str
    level: object
    task: TaskSpec
    spec: ArenaSpec


def load_task(name: str = "level-4") -> JobTask:
    from ..envs import micro_levels  # noqa: F401  (registers the ladder)

    level = make_level(name)
    return JobTask(name, level, level.task, ArenaSpec(level.task))


def task_request(jt: JobTask) -> dict:
    """``cfg.job_task`` of ``macro_reset``: the vocabulary (in the task's order, with the directions each type has), the inventory
    (the job's bill of materials), the items the planes carry, the window and the step budget."""
    t, sp = jt.task, jt.spec
    return {
        "name": t.name, "size": t.size, "steps": t.placement_steps,
        "types": [{"name": n, "dirs": sp.info[n].dirs} for n in sp.types],
        "inventory": {n: int(c) for n, c in t.inventory if c > 0},
        "items": list(t.items), "fluids": list(t.fluids), "scenery": t.layout_entities[0] if t.layout_entities else None, "resource": t.resource, "ore_unit": t.ore_unit,
    }


def class_request(jt: JobTask) -> list[dict]:
    """One entry per mask class of the ArenaSpec, in class order: the entity, its footprint in the class's orientation and the
    direction index of the first channel of the class (what the arena's mod asks ``can_place_entity`` with)."""
    sp = jt.spec
    out: list[dict | None] = [None] * sp.n_classes
    for ci, ch in enumerate(sp.channels):
        cl = sp.class_of[ci]
        if out[cl] is None:
            name = sp.types[ch.entity]
            w, h = sp.info[name].footprint(ch.direction)
            out[cl] = {"name": name, "w": int(w), "h": int(h), "dir": int(ch.direction)}
    assert all(c is not None for c in out)
    return out  # type: ignore[return-value]
