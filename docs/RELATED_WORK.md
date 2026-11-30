# Related work

Survey for the hierarchical-RL Factorio prototype (see `MACRO_SPEC.md`). Every reference was opened
and checked on 2026-11-26; numbers come from the cited source. What could not be checked is listed
at the end.

## 1. Factorio as an AI testbed

**Factorio Learning Environment (FLE).** Hopkins, Bakler and Khan [1, 2] expose the game to LLM
agents as a Python REPL: each step is a program run against a Python API whose calls reach
server-side Lua over RCON on a headless multiplayer server. *Lab-play* gives fixed resources and a
throughput target (24 tasks in the arXiv text, 33 in the NeurIPS 2025 version); *open-play* asks
for the largest factory on a generated map over 5,000 steps. The best model, Claude 3.5 Sonnet,
scored 21.9% in lab-play (7 of 24 tasks completed); in open-play it reached labs, science packs and
electric mining drills, but no model built complex automation such as electronic circuits, which is
far from a rocket. Reported failures are spatial (overlapping entities, misplaced inserters),
repeated identical fixes and breaking working structures. The headless server handled about 218
API operations per second.
*Implication:* layout, not tech-tree knowledge, is the bottleneck, and real-game throughput is far
too low for on-policy RL.

**Later FLE versions.** v0.2.0 (May 2025) added multi-agent play, MCP tool use, vision snapshots
and backtracking; lab-play rose to 29.1% with Claude 3.7 Sonnet [3]. v0.3.0 (2025) removed the game
client dependency and added a headless renderer and a Gym-style interface; its notes still report
agents relying on manual logistics and chests instead of full automation [4]. Kant [5] argues for
Factorio as a system-engineering benchmark.

**Earlier academic uses.** Reid et al. [6] defined a logistic transport-belt problem as an integer
program, built a language-agnostic game interface, and compared simulated annealing, genetic
programming and evolutionary RL on it. Patterson et al. [7] study blueprint optimisation with
constraint programming, framing it as bin-packing plus routing plus network design.
*Implication:* even isolated layout sub-problems are hard combinatorial problems, which supports
keeping them out of the strategist's action space.

**RL simulators and hobby projects.** Factoriax [8] is a JAX Factorio-style grid simulator (1B PPO
steps in about 8 minutes on an A100). On its "Easy Rocket" task PPO reaches 17.7 of 25 achievements
and never arranges machines into a working layout; no transfer to the real game is claimed.
FactorioGym [9] is the closest relative of this project: a Lua mod over RCON on headless Factorio
2.0 plus a hand-built C simulator checked against game traces. Action-masked policies trained only
in the simulator score 90.6% on held-out layouts in the real game, but learned results cover only a
drill, a furnace and fuel. It reports about 260 decisions/s in the game (8 workers) against about
950,000/s in the simulator. Factorion [10] (supervised pretraining, then RL, on a 15x15 belt-layout
simulator) names building from source/sink markers alone as its open problem.
*Implication:* "train in a fast surrogate, verify in the game" already works at small scale; we
found no learned policy that reaches the rocket.

**LLM rocket launch.** In a self-reported blog run [11], GPT-5.6 Sol (in Codex, through a Python
library enforcing reach and fog-of-war limits) launched a rocket in peaceful mode after 13.5 hours
of game time, covering unconnected production systems by hand-ferrying items. It is not
peer-reviewed and links no code.

**Official API facilities** (docs version 2.1.25). `rcon.print` returns text to the calling RCON
connection [12]; a headless server is started with `--start-server` plus `--rcon-port` and
`--rcon-password` [15]. `game.tick_paused` pauses entity updates and `game.ticks_to_run` runs an
exact number of ticks while paused; `game.speed` scales the update rate [13]. Together they give
exact "act, advance N ticks, observe" stepping for macro-actions.
`helpers.send_udp` and `recv_udp` are documented and need `--enable-lua-udp`; received packets
surface through `on_udp_packet_received` only after entering game state [14, 16]. `--dump-data`
writes `data.raw` as JSON and the runtime `prototypes` global gives read-only prototype access
[15, 17]; these feed the simulator's tables. Two caveats: `game.take_screenshot` does nothing
headless [13], and a dedicated server pauses while no player is connected (`auto_pause`) [18].

## 2. Long-horizon RL in open-ended and crafting games

| System | Horizon | Action abstraction | Data / compute |
|---|---|---|---|
| MineRL diamond 2019 [19, 20] | ObtainDiamond item chain | Low-level; all top-9 teams pruned actions | 8M frames (~110 h); 60M-pair demo dataset |
| VPT [21] | ~24,000 actions (20 min) for diamond tools | Raw mouse/keyboard at 20 Hz | 70k h video; 9 days on 720 V100s, then RL on 1.4e10 frames |
| DreamerV3 [22] | Episodes up to 36,000 steps | Low-level, block-breaking setting of prior work | 100M steps, one A100 for 9 days, no human data |
| Voyager [23], GITM [24] | Open-ended tech tree | LLM writes code / plans over structured actions | No training; GITM: one 32-core CPU node |
| Crafter [25], Craftax [26] | 10,000-step episodes, 22 achievements | 17 discrete actions | 1M-step budget; Craftax: 1B PPO steps in under an hour |
| NetHack LE [27, 28] | Full game; no agent near winning in 2021 | Keyboard commands | Cheap, fast simulator |
| AlphaStar [29] | Full StarCraft II games | Up to 10^26 choices per step, APM-capped | Supervised init from human games, then league RL |
| OpenAI Five [30] | ~20,000 steps per game | 8,000-80,000 discrete actions; item purchases and courier scripted | 10 months, 770 PFlops/s-days, PPO + GAE |

Implications for this project:

- In MineRL 2019 no team obtained a diamond; the top four all used hierarchical RL and seven of
  nine used human data [20]. Flat RL under a small sample budget did not solve an item chain much
  shorter than our 47-technology tree.
- Success from low-level actions needed either enormous priors (VPT: diamond pickaxe in 2.5% of
  episodes after 70k hours of video [21]) or 100M steps with sparse rewards on 12 milestone items
  (DreamerV3 [22]). We know of no comparable demonstration corpus for Factorio, so we shorten the
  horizon by abstraction instead.
- Raising the action level is the cheapest lever: GITM improved ObtainDiamond success by 47.5
  points over RL controllers by planning over structured actions [24], and in the 2021 NetHack
  Challenge symbolic bots beat deep RL "by a large margin" [28]. Scripted competence is a strong
  baseline.
- OpenAI Five combined scripted sub-systems, a shaped reward, randomised environment properties
  and PPO with GAE [30]; AlphaStar started from imitation [29]. Our ingredients are standard.
- Craftax, Factoriax and factory-sim show the payoff of a fast simulator: a billion or more steps
  per hour instead of hundreds per second [8, 9, 26].

## 3. Techniques the design relies on

**Options, macro-actions, SMDP discounting.** Sutton, Precup and Singh [31] show that a set of
options over an MDP forms a semi-MDP; an option lasting k steps discounts its successor value by
gamma^k. Bradtke and Duff [32] give continuous-time SMDP versions of TD and Q-learning. Our
macro-actions last 30 to 3,600 ticks, so discounting must use elapsed game time, not decision
count, or returns are distorted in favour of long waits. Pang et al. [33] is the nearest game
precedent: a two-level StarCraft II agent with macro-actions mined from expert play and curriculum
transfer, winning over 93% against the hardest non-cheating built-in AI after under two days on one
machine. TStarBots [34] beat the cheating-level built-in AI both with deep RL over a flat action
structure and with hard-coded rules over a hierarchical one.

**Invalid action masking.** Huang and Ontanon [35] justify logit masking as a valid policy-gradient
update and show it matters more as the invalid-action space grows. With about 200 macro-actions,
most invalid early (unresearched recipes, missing items), masking with the executor's exact
preconditions is a requirement.

**PPO and GAE.** PPO [36] with generalised advantage estimation [37] is what OpenAI Five scaled
[30]; the lambda-return must use the SMDP form above.

**Potential-based reward shaping.** Ng, Harada and Russell [38] prove that adding
gamma*Phi(s') - Phi(s) leaves the optimal policy unchanged and that this form is necessary in
general. Milestone bonuses that are not potential differences can change the optimum; OpenAI Five
states its shaped reward is only "modeled loosely" on this and carries no guarantee [30]. With
variable-duration actions the potential term needs the same gamma^k.

**Curriculum learning.** Bengio et al. [39] and the RL survey of Narvekar et al. [40] motivate
ordering tasks from easy to hard. Factoriax attributes its plateau to an achievement curriculum
that never rewards key intermediates [8], a warning for our milestone design.

**Sim-to-real, domain randomisation, surrogates.** Tobin et al. [41] train only on randomised
simulation and transfer to the real world; we randomise what the simulator cannot know (ore
amounts, drill positions, oil yield, pole-line length). DreamerV3 [22] represents the learned
surrogate, FactorioGym [9] the hand-built one. FactorioGym's simulator overestimated one held-out
task by about 8 points, so only evaluation in the real game counts.

**Behaviour cloning then RL.** DQfD [42], VPT [21] and AlphaStar [29] pretrain on demonstrations
before RL. Without human macro-action data, our analogue is cloning a scripted planner, with the
usual risk that fine-tuning forgets the prior (VPT adds a KL term to the frozen policy [21]).

## 4. Positioning

**(a) Strategist over macro-actions, scripted executor: not novel as a method.** It is the options
framework [31] with hand-written options, the architecture that won MineRL 2019 [20], that Pang et
al. used in StarCraft II [33], and that LLM agents use with a language model as planner [23, 24].
What we found no precedent for is a *learned, non-LLM* policy choosing the full build, research and
launch order up to the rocket and being evaluated in the real game. The claim must stay narrow: the
executor uses virtual logistics, so a launch here is not "beating Factorio" in the sense of [1] or
[11] and is not comparable to their scores.

**(b) Surrogate generated from prototype data: an incremental contribution.** Training in a fast
re-implementation and checking in the game is established [9], and fast Factorio-like simulators
exist [8, 10]. Those are spatial and cover a small slice of the game; ours is a non-spatial flow
model of the whole tech tree whose tables are read from the installed game's prototypes, so it
should follow game versions without re-measurement. We found no prior work doing exactly this, but
the search was not exhaustive and we claim no priority. Its fidelity is unproven until calibration
against the real game is reported.

**(c) The gap to fully learned spatial play is the hard part, and it remains open.** The sources
agree: FLE agents fail on spatial reasoning [1], PPO in Factoriax never builds a working layout
[8], Factorion cannot yet build from markers [10], FactorioGym's learned policies place a drill and
a furnace [9], and blueprint design alone is a constraint-optimisation research problem [7]. This
project removes belts, inserters, pipes and routing by construction. It tests whether RL can learn
*what* to build and *when*; it says nothing about *where* and *how to connect*.

## References

1. Hopkins, Bakler, Khan. "Factorio Learning Environment." arXiv:2503.09617, 2025. https://arxiv.org/abs/2503.09617
2. Same, NeurIPS 2025 Datasets and Benchmarks Track. https://proceedings.neurips.cc/paper_files/paper/2025/hash/75f3a62e55187bc3e5e5961fa2a46bcf-Abstract-Datasets_and_Benchmarks_Track.html
3. Bakler, Kant, Hopkins. FLE v0.2.0 release notes, 2025. https://jackhopkins.github.io/factorio-learning-environment/versions/0.2.0.html
4. Kant, Hopkins, Sharma, Kyars. FLE v0.3.0 release notes, 2025. https://jackhopkins.github.io/factorio-learning-environment/versions/0.3.0.html (code: https://github.com/JackHopkins/factorio-learning-environment)
5. Kant. "Develop AI Agents for System Engineering in Factorio." arXiv:2502.01492, 2025. https://arxiv.org/abs/2502.01492
6. Reid, Miralavy, Kelly, Banzhaf, Gondro. "The Factory Must Grow: Automation in Factorio." arXiv:2102.04871, 2021 (submitted to GECCO 2021). https://arxiv.org/abs/2102.04871
7. Patterson, Espasa, Chang, Hoffmann. "Towards Automatic Design of Factorio Blueprints." arXiv:2310.01505, 2023. https://arxiv.org/abs/2310.01505
8. Beurskens, Tomilin, Simao. "Factoriax: A GPU-Accelerated Factorio-Style Simulator for Reinforcement Learning." arXiv:2610.05569, 2026. https://arxiv.org/abs/2610.05569
9. Agrawal. FactorioGym and factory-sim (GitHub, 2026). https://github.com/divagr18/FactorioGym , https://github.com/divagr18/factory-sim
10. beyarkay. Factorion (GitHub). https://github.com/beyarkay/factorion
11. Madden. "GPT-5.6 Sol can beat Factorio." Blog post, 2026-10-31. https://ryanmadden.net/gpt-56-beats-factorio/
12. Factorio Lua API, LuaRCON. https://lua-api.factorio.com/latest/classes/LuaRCON.html
13. Factorio Lua API, LuaGameScript (`tick_paused`, `ticks_to_run`, `speed`, `take_screenshot`). https://lua-api.factorio.com/latest/classes/LuaGameScript.html
14. Factorio Lua API, LuaHelpers (`send_udp`, `recv_udp`, `table_to_json`, `write_file`). https://lua-api.factorio.com/latest/classes/LuaHelpers.html
15. Factorio Wiki, Command line parameters. https://wiki.factorio.com/Command_line_parameters
16. Factorio Lua API, Events (`on_rocket_launched`, `on_udp_packet_received`). https://lua-api.factorio.com/latest/events.html
17. Factorio Lua API, LuaPrototypes. https://lua-api.factorio.com/latest/classes/LuaPrototypes.html
18. Factorio Wiki, Multiplayer (dedicated server). https://wiki.factorio.com/Multiplayer ; `auto_pause` is documented in the installed game's `data/server-settings.example.json`.
19. Guss et al. "MineRL: A Large-Scale Dataset of Minecraft Demonstrations." IJCAI 2019. https://arxiv.org/abs/1907.13440 (competition proposal: https://arxiv.org/abs/1904.10079)
20. Milani et al. "Retrospective Analysis of the 2019 MineRL Competition on Sample Efficient Reinforcement Learning." PMLR, NeurIPS 2019 Competition and Demonstration Track, 2020. https://arxiv.org/abs/2003.05012
21. Baker et al. "Video PreTraining (VPT): Learning to Act by Watching Unlabeled Online Videos." NeurIPS 2022. https://arxiv.org/abs/2206.11795
22. Hafner, Pasukonis, Ba, Lillicrap. "Mastering Diverse Domains through World Models." arXiv:2301.04104, 2023; published as "Mastering diverse control tasks through world models," Nature 640, 2025. https://arxiv.org/abs/2301.04104 , https://www.nature.com/articles/s41586-025-08744-2
23. Wang et al. "Voyager: An Open-Ended Embodied Agent with Large Language Models." arXiv:2305.16291, 2023. https://arxiv.org/abs/2305.16291
24. Zhu et al. "Ghost in the Minecraft: Generally Capable Agents for Open-World Environments via Large Language Models with Text-based Knowledge and Memory." arXiv:2305.17144, 2023. https://arxiv.org/abs/2305.17144
25. Hafner. "Benchmarking the Spectrum of Agent Capabilities." ICLR 2022. https://arxiv.org/abs/2109.06780
26. Matthews et al. "Craftax: A Lightning-Fast Benchmark for Open-Ended Reinforcement Learning." arXiv:2402.16801, 2024. https://arxiv.org/abs/2402.16801
27. Kuttler et al. "The NetHack Learning Environment." NeurIPS 2020. https://arxiv.org/abs/2006.13760
28. Hambro et al. "Insights From the NeurIPS 2021 NetHack Challenge." arXiv:2203.11889, 2022. https://arxiv.org/abs/2203.11889
29. Vinyals et al. "Grandmaster level in StarCraft II using multi-agent reinforcement learning." Nature 575, 350-354, 2019. https://www.nature.com/articles/s41586-019-1724-z ; figures quoted from https://deepmind.google/discover/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/
30. Berner et al. (OpenAI). "Dota 2 with Large Scale Deep Reinforcement Learning." arXiv:1912.06680, 2019. https://arxiv.org/abs/1912.06680
31. Sutton, Precup, Singh. "Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning." Artificial Intelligence 112, 181-211, 1999. https://people.cs.umass.edu/~barto/courses/cs687/Sutton-Precup-Singh-AIJ99.pdf
32. Bradtke, Duff. "Reinforcement Learning Methods for Continuous-Time Markov Decision Problems." NIPS 7, 1994. https://proceedings.neurips.cc/paper/1994/hash/07871915a8107172b3b5dc15a6574ad3-Abstract.html
33. Pang, Liu, Meng, Zhang, Yu, Lu. "On Reinforcement Learning for Full-length Game of StarCraft." AAAI 2019. https://arxiv.org/abs/1809.09095
34. Sun et al. "TStarBots: Defeating the Cheating Level Builtin AI in StarCraft II in the Full Game." arXiv:1809.07193, 2018. https://arxiv.org/abs/1809.07193
35. Huang, Ontanon. "A Closer Look at Invalid Action Masking in Policy Gradient Algorithms." FLAIRS 35, 2022. https://arxiv.org/abs/2006.14171
36. Schulman, Wolski, Dhariwal, Radford, Klimov. "Proximal Policy Optimization Algorithms." arXiv:1707.06347, 2017. https://arxiv.org/abs/1707.06347
37. Schulman, Moritz, Levine, Jordan, Abbeel. "High-Dimensional Continuous Control Using Generalized Advantage Estimation." ICLR 2016. https://arxiv.org/abs/1506.02438
38. Ng, Harada, Russell. "Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping." ICML 1999, 278-287. https://mlanthology.org/icml/1999/ng1999icml-policy/
39. Bengio, Louradour, Collobert, Weston. "Curriculum Learning." ICML 2009, 41-48. https://mlanthology.org/icml/2009/bengio2009icml-curriculum
40. Narvekar, Peng, Leonetti, Sinapov, Taylor, Stone. "Curriculum Learning for Reinforcement Learning Domains: A Framework and Survey." JMLR 21(181), 2020. https://arxiv.org/abs/2003.04960
41. Tobin, Fong, Ray, Schneider, Zaremba, Abbeel. "Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World." IROS 2017. https://arxiv.org/abs/1703.06907
42. Hester et al. "Deep Q-learning from Demonstrations." AAAI 2018. https://arxiv.org/abs/1704.03732

## Unverified or excluded

- AlphaStar training duration and hardware: not stated in the sources we could open (the Nature
  article pages redirect to a login), so no figure is given. Bibliographic data for [22] and [29]
  was confirmed through index listings and the DeepMind post, not the Nature pages themselves.
- [11] is a single self-reported blog post; wall-clock time, cost and code are not published.
- FLE lab-play task count differs between versions of [1] (the arXiv abstract says eight, the paper
  body 24) and [2] (33); results quoted here are from the arXiv body.
- The 2.0 version and the PPO-with-masks description of [9] come from its README, not a paper; the
  peer-reviewed venues of [6], [23], [26] and [41] were not checked beyond the arXiv pages.
- Dropped: a Factorio forum thread "I made an AI agent for Factorio" (HTTP 403), the "Autonomous
  Player" mod (page marked "WIP NOT READY YET", no results), a secondary report of another LLM
  rocket launch with no primary source, and a secondary claim that the FLE paper contains PPO
  experiments (not found in the paper).
