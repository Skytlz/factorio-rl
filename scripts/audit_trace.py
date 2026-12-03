#!/usr/bin/env python3
"""Audit a real-game episode: could everything the agent owned and placed have come from the game?

    .venv/bin/python scripts/audit_trace.py runs/play/real_scripted_s1234.jsonl

Reads the trace written by scripts/play.py (and the entity counts next to its picture, when
`--render` was used) and checks, from the game's own production statistics:

* no item is in the stockpile or standing on the map as an entity that was not produced
  (or part of the freeplay start inventory);
* the science packs produced cover the research that was completed;
* the rocket inputs and raw resources are of the expected order of magnitude;
* no action was invalid;
* (traces recorded with the current play.py) the ore that left the ground, summed over the game's
  own resource entities before and after the episode, is at least the ore the agent reports mining.

Exit status 1 if an item exceeds what was produced.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorio_rl.spec import DUR_BUILD, DUR_CRAFT, START_ITEMS, MacroSpec  # noqa: E402
from factorio_rl.trace import Trace  # noqa: E402

NON_MACHINE_ENTITIES = ("wooden-chest", "iron-chest", "small-electric-pole", "medium-electric-pole")


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    specs, gd = {}, None
    import itertools
    # craft_ticks: the default and the one tested value (DUR_BUILD, docs/MACRO_SPEC.md section 10)
    for (defence, research_switch, force_research, craft_cap, force_launch), craft_ticks in itertools.product(
            itertools.product((False, True), repeat=5), (DUR_CRAFT, DUR_BUILD)):
        sp = MacroSpec(gd, defence=defence, research_switch=research_switch, force_research=force_research,
                       craft_cap=craft_cap, force_launch=force_launch, craft_ticks=craft_ticks)
        specs[sp.fingerprint], gd = sp, sp.gd  # (the game data is read once)
    worst = 0
    for arg in sys.argv[1:]:
        path = Path(arg)
        tr = Trace.load(path)
        spec = specs.get(tr.spec_fingerprint)  # the variant the trace was recorded with
        if spec is None:
            spec = next(iter(specs.values()))
            print(f"warning: {path.name} was recorded with spec {tr.spec_fingerprint}, which none of the variants has; "
                  f"auditing it with {spec.summary()}")
        # the last snapshot of a finished episode is reconstructed; the one before it is complete
        end = tr.steps[-2]["after"] if len(tr.steps) > 1 else tr.steps[-1]["after"]
        final = tr.steps[-1]["after"]
        placed: dict[str, float] = defaultdict(float)
        for kind, n in end["machines"].items():
            placed[kind.split(":")[0]] += n
        counts_path = path.with_suffix(".counts.json")
        have_counts = counts_path.exists()
        if have_counts:
            for ent, n in json.loads(counts_path.read_text()).items():
                if ent in NON_MACHINE_ENTITIES:
                    placed[ent] += n
        excess = []
        for item in spec.items:
            got = START_ITEMS.get(item, 0) + end["produced"].get(item, 0.0)
            used = end["stock"].get(item, 0.0) + placed.get(item, 0.0)
            if used > got + 1e-6:
                excess.append((item, used, got))
        done = set(final["techs"])
        need = {p: sum(float(spec.tech_packs[t, spec.item_index[p]] * spec.tech_cost[t]) for t in range(spec.n_techs) if spec.techs[t] in done)
                for p in spec.science_packs}
        made = {p: end["produced"].get(p, 0.0) for p in spec.science_packs}
        short = {p: (made[p], need[p]) for p in need if made[p] + 1e-6 < need[p]}
        print(f"{path.name}: {len(tr.steps)} decisions, {final['t'] / 3600:.2f} game hours, launched={final['launched']}, "
              f"{len(done)}/{spec.n_techs} technologies, invalid actions {sum(1 for s in tr.steps if not s['valid'])}")
        print(f"  items owned or placed beyond start + produced: {excess if excess else 'none'}"
              + ("" if have_counts else "   (no .counts.json: chests and poles on the map not included)"))
        print(f"  science packs produced vs needed for the completed research: "
              + ", ".join(f"{p.replace('-science-pack', '')} {int(made[p])}/{int(need[p])}" for p in need)
              + (f"   SHORT: {short}" if short else ""))
        print("  placed / produced (+start): " + ", ".join(
            f"{i} {int(n)}/{int(START_ITEMS.get(i, 0) + end['produced'].get(i, 0))}" for i, n in sorted(placed.items(), key=lambda kv: -kv[1])[:10]))
        print("  mined: " + ", ".join(f"{i} {int(end['produced'].get(i, 0)):,}" for i in ("iron-ore", "copper-ore", "coal", "stone", "crude-oil"))
              + " | rocket inputs: " + ", ".join(f"{i} {int(end['produced'].get(i, 0))}" for i in ("processing-unit", "low-density-structure", "rocket-fuel")))
        g = tr.meta.get("ground_ore") or {}
        bad_ground = False
        if "start" in g and "end" in g:
            # executor-independent: what left the ground (the game's resource entities) vs what the agent says it mined
            rows = []
            for res in ("iron-ore", "copper-ore", "coal", "stone"):
                removed = g["start"][res] - g["end"][res]
                mined = final["produced"].get(res, end["produced"].get(res, 0.0)) if final.get("produced") else end["produced"].get(res, 0.0)
                rows.append(f"{res} {int(removed):,} removed / {int(mined):,} mined")
                if mined > removed + 5:  # more ore in the factory than left the ground
                    bad_ground = True
            print("  ground truth: " + "; ".join(rows) + ("   MORE MINED THAN REMOVED" if bad_ground else ""))
        worst = max(worst, 1 if (excess or short or bad_ground) else 0)
    return worst


if __name__ == "__main__":
    sys.exit(main())
