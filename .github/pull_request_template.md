## What and why

<!-- One or two paragraphs: what changes, and what it is for. -->

## Checks

- [ ] `pytest -m "not factorio"` passes locally (CI runs it and the game tests against headless Factorio).
- [ ] The default MDP is unchanged (fingerprint, mask, observation, reward, simulator output), or the change to it
      is stated above.  New behaviour is an opt-in variant with its own fingerprint part.
- [ ] Docs that describe what changed are updated (`docs/`, `DESIGN.md`, `CLAUDE.md`).
- [ ] Results name their abstraction (a launch under virtual logistics is not an unassisted win) and say how
      many runs they rest on.
