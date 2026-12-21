# The surrogate simulator (`FactorySim`) and the scripted strategist

`factorio_rl/sim/factory_sim.py` is a fast, vectorised model of the macro MDP of
`docs/MACRO_SPEC.md` (sections 2-6): a `MacroBackend` that `MacroVecEnv` wraps exactly like the
real game.  `factorio_rl/baselines/scripted.py` is a hand-written strategist that plays that MDP
from `RawObs` + the action mask only.  This document describes the model, what it leaves out,
how fast it is, how well the scripted baseline does, and what building the baseline revealed
about the MDP itself.

| file | content |
|---|---|
| `factorio_rl/sim/factory_sim.py` | `SimConfig`, `FactorySim` |
| `factorio_rl/sim/durations.py`, `factorio_rl/sim/data/duration_prior.json` | the job-duration table, its stub prior and the fit (section 14) |
| `scripts/fit_durations.py` | fits a duration table from `logi-job/2` files, writes the prior, checks a table file |
| `tests/test_sim_durations.py` | tests of the job model and of the unchanged default (section 14.10; no game) |
| `factorio_rl/baselines/scripted.py` | `ScriptedConfig`, `ScriptedStrategist` |
| `tests/test_sim.py` | 44 tests of the dynamics (CPU, ~10 s; one GPU test) |
| `tests/test_scripted.py` | 16 tests of the strategist (CPU, ~1 min; one GPU test) |
| `scripts/sim_bench.py` | throughput table and per-phase profile |
| `scripts/sim_scripted.py` | plays N maps with the strategist, prints timelines and a summary |

```bash
.venv/bin/python -m pytest tests/test_sim.py tests/test_scripted.py -q
.venv/bin/python scripts/sim_bench.py                         # all devices / batch sizes
.venv/bin/python scripts/sim_bench.py --devices cuda --envs 4096 --profile
.venv/bin/python scripts/sim_scripted.py --seeds 10           # 10 random maps + the timeline of the first
```

```python
from factorio_rl.spec import MacroSpec, MacroCodec
from factorio_rl.sim import FactorySim, SimConfig
from factorio_rl.envs.macro_vec import MacroVecEnv, EnvConfig
from factorio_rl.baselines import ScriptedStrategist

spec = MacroSpec(); codec = MacroCodec(spec, "cuda")
sim = FactorySim(spec, 4096, "cuda", SimConfig(), seed=0, codec=codec)   # or SimConfig.deterministic()
env = MacroVecEnv(sim, codec, EnvConfig())
obs, mask = env.reset()
agent = ScriptedStrategist(spec)                 # per-env Python loop: meant for small batches
obs, mask, reward, done, info = env.step(agent.act(env.raw, mask))
```

## 1. State

Everything is a float32 tensor with leading dimension `num_envs`; nothing in `step()` or `raw()`
loops over envs.

* **Extended stock** `X[B, J]`: the 61 items/fluids, then *pseudo items*: research progress of
  the current technology (units), rocket parts, ore left in the ground per resource (crude oil:
  summed well yield, constant), the wood that can still be mined by hand, **the ore within reach
  of the drills of each miner kind** (8 columns, section 4), and a padding column.  With them,
  depletion, "the research is finished" and "the rocket is complete" need no special code: they
  are an ingredient running out or a product reaching its cap.
* `machines[B, K]`, `tech_done[B, T]`, `research_cur[B]`, `tick[B]` (integer game ticks),
  `launched[B]`, counters `produced`/`consumed[B, I]`.
* `research_left[B, T]`: the research units an interrupted technology was left with
  (`MacroSpec(research_switch=True)`; all zero otherwise).  The progress column above belongs to
  the current research only.  `raw()` reports `tech_progress = research_left / unit count`, plus
  `research_frac` at the current research's index.
* Hand-crafting queue: `CRAFT_QUEUE_MAX` slots per env with a completion tick and a gain vector.
* The map of the episode: drill slots, ore per slot and pole-line length per resource, the share
  of a slot that a burner drill reaches, mean well yield.
* Stock is fractional internally.  **What the agent sees and can spend is whole items**:
  `RawObs.stock = floor(stock + 1e-4)` for solids (fluids stay fractional), and CRAFT plans on
  that view, so the mask and the hand-crafting planner only ever deal with whole items.

## 2. One step

1. **The action takes effect** (`_apply_actions`).  MINE adds `mine_yield` items, takes them out of
   the ground and counts them as produced.  BUILD takes 1 machine item, 1 chest for drills (first
   available of `CHEST_PRIORITY`), `pole_need` poles (first type of `POLE_PRIORITY` with enough in
   stock) and adds a machine; a mining drill also takes a slot and adds the ore of that slot to
   the reach of its kind (section 4).  RESEARCH sets the current research; with
   `research_switch` it may replace a running one: the progress column is saved into
   `research_left` of the interrupted technology, loaded from the new one's entry, and that
   entry is cleared (gather / scatter, no loop).  CRAFT calls
   `MacroCodec.craft_execute` on the whole-item stock: the ingredients leave at once, the product
   (plus surplus intermediates) is queued with completion tick `max(now, end of the queue) +
   seconds x 60`.  LAUNCH marks the env; `launched` becomes true after the action's duration.
   The simulator re-checks every precondition of `MacroCodec.action_mask` on its own state; an
   action that fails changes nothing (time still passes) and is counted in `invalid_count`
   (`last_valid` tells which envs).  The fuzz tests assert that a mask-valid action is never
   rejected, i.e. mask and simulator agree.
2. **Time advances** by the env's own action duration (`spec.action_durations`), in sub-steps of
   at most `cfg.substep_seconds` (5 s): sub-step `i` of an env lasts
   `dt = clip(duration - i h, 0, h)`.  Durations are 0.5, 1, 2, 10 and 60 s, so an env needs 1, 2
   or 12 sub-steps.  All envs run the first sub-step together; before each later *stage* (sub-step
   2; sub-steps 3-12) the envs that are still running are counted, and if they are at most
   `compact_fraction` of the batch they are gathered, integrated alone and scattered back,
   otherwise everybody is integrated in place and the finished envs get `dt = 0` (which changes
   nothing).  Both paths give the same result (tested).
3. **Bookkeeping** (`_finish`): counters, research completion, trigger technologies, launch, and
   the observables of the last sub-step (`working`, `power_demand`, `power_sat`).

## 3. The sub-step

Notation for one env.  Kinds `k`: the 116 real kinds plus one *virtual lab kind* per researchable
technology.  `A_in[k, j]`, `A_out[k, j]`: what one machine of kind `k` consumes / produces of
(extended) item `j` per second at full speed:

| kind | `A_in` | `A_out` |
|---|---|---|
| crafter | `kind_rate x kind_in` | `kind_rate x kind_out` |
| mining drill | `kind_rate` of the ground ore of its resource *and* of the ore within reach of its kind | `kind_rate x kind_out` (the ore item) |
| pumpjack | - | `kind_rate x 10` crude oil, times the well yield (through the machine count, below) |
| offshore pump | - | 1200 water |
| rocket silo | `kind_rate x kind_in` | `kind_rate` rocket parts |
| lab kind of technology `t` | `tech_packs[t] / tech_time[t]` | `1 / tech_time[t]` research units |

Constants of a step: flow machine counts `n_k = machines_k` (pumpjacks: `x mean well yield`; the
lab kind of the current research: `sum(labs x lab_speed) x (1 + researched laboratory-speed
bonuses)`, all other lab kinds 0); caps `C_j` = `MacroCodec.caps(machines)` for items, the unit
count of the current research for the progress column, `rocket_parts_required` for the rocket
parts, infinite otherwise; electric draw `e_k = machines_k x kind_elec_w` and burner power
`b_k = machines_k x kind_fuel_w`; idle drain `D0 = sum(machines x kind_drain_w)`; generation
capacity `Pcap = min(boilers x 1.8 MW, steam engines x 0.9 MW)` if there is an offshore pump,
else 0.

For a sub-step of length `dt`:

```
w_k    = n_k dt                                        machine-seconds asked for
(1) output room
room_j = max(0, C_j - X_j)
q_j    = min(1, room_j / sum_k w_k A_out[k,j])         share of the wanted output of j that fits
g_k    = min over the products j of k of q_j           a multi-product recipe: its most blocked product
(2) ingredients (fair proportional rationing)
D_j    = sum_k w_k g_k A_in[k,j]                       what the kinds that can run ask for
r_j    = clip(X'_j / D_j, 0, 1)                        X' = X minus the fuel reserve, see below
f_k    = min over the ingredients j of k of r_j
u_k    = g_k f_k                                       activity (0..1) at full power
(3) electricity and fuel
demand = D0 + sum_k u_k e_k
gen    = min(demand, Pcap)
need   = (sum_k u_k b_k + gen) dt                      fuel energy: burner machines + boilers
used   = min(need, fuel energy in stock)               phi = used / need
power_sat = phi gen / demand
m_k    = w_k u_k x (power_sat if k is electric, phi if k burns fuel, 1 otherwise)
(4) flows
X     <- max(0, X + m (A_out - A_in))
fuel:  `used` is taken from the FUEL_PRIORITY items in order, each until it is exhausted
queue: every hand craft whose completion tick is <= the end of the sub-step is delivered
```

* **Stock cannot go negative**: `sum_k m_k A_in[k,j] <= r_j D_j <= X'_j`.  (The `max(0, .)` only
  removes rounding noise.)
* **Fuel reserve.**  Coal, solid fuel and wood are also ingredients (plastic, rocket fuel, poles).
  Burners come first: before the rationing, the fuel that the burners and boilers could burn at
  most in this sub-step (`(sum_k b_k + min(Pcap, full electric draw)) dt`, taken in priority
  order) is set aside; crafters share what is left.  What the burners then really use is never more
  than the reserve, the rest returns to the stock.  Without this rule a plastic plant could reserve
  the last coal, fail to run for lack of electricity, and leave the power plant dead for good.
* **Energy accounting is exact per sub-step**: the fuel items that disappear are worth exactly the
  heat the burner machines used plus the electricity delivered (boiler and engine efficiency 1).
* A stalled or unpowered electric machine draws only its idle drain; an unpowered machine still
  *asks* for power, so `power_demand > 0` and `power_sat = 0` without a power plant.
* The order (1) -> (2) -> (3) matters when several kinds compete: a kind whose output is blocked
  does not take part in the ingredient rationing; a brown-out slows every electric kind after the
  rationing (the ingredients it then does not use stay in the stock).

**End of the step.**  `produced += sum m A_out` + hand-craft deliveries (+ MINE);
`consumed += sum m A_in` + fuel burnt (+ what CRAFT took).  BUILD is not consumption (as in the
game's statistics).  The current research is done when its progress reaches the unit count; then
trigger technologies whose prerequisites are done and whose `produced[item] >= count` are
completed (as many passes as the longest chain of trigger technologies: 2).  `working[k]` is
`machines_k x` the activity of the env's **last** sub-step (labs: the activity of the current
research's lab kind; boilers and engines: delivered power / their capacity), likewise
`power_demand` and `power_sat`; `power_cap` is `Pcap` if any fuel is in stock, else 0.

**`pole_need`** follows MACRO_SPEC section 6: 0 poles for non-electric kinds, 1 in the factory
district, the sampled pole-line length for the first electric drill or pumpjack on a resource and
1 afterwards.  `mine_ok` holds while at least one action's yield is left in the ground (hand
mining is not tied to slots).

## 4. Ore: drill slots, not a pool

In the game every mining drill empties only the ore under its own slot, and a patch offers a
fixed number of slots.  The simulator models this per *kind* (not per drill), which keeps the
state small and everything vectorised:

* Per env and solid resource `r`: `slots[r]` and `slot_ore[r]`, sampled at reset.  The ore in the
  ground is `slots[r] x slot_ore[r]`.
* **A drill takes a slot.**  `spots_free[r] = slots[r] -` all drills on `r`, burner and electric
  together; `site_ok` of every miner kind of `r` needs `spots_free[r] >= 1` (and ore in the
  ground).  Without `remove` drills are never removed, so a slot is spent for good; with `remove` (14.4) a removed drill gives its slot
  back (`spots_free` follows `machines`), and the ore in the reach of its kind falls by its share, 1 / the drills of the kind.
  A drill built after that brings a slot's ore or, if that is less, the ore in the ground that no standing drill reaches
  (`FactorySim._unclaimed_ore`): a slot that a removed drill had mined out is not fresh ore (it was until 2026-12-04, issue 15).  The
  bound exists only with `remove`; a drill the enemy destroys and one built in its place are not bound by it.
* **A drill brings the ore of its slot.**  BUILD adds `slot_ore[r]` to the *reach* of the kind for
  an electric drill and `burner_share x slot_ore[r]` for a burner drill (its 2x2 tiles cover about
  a third of the slot; in general: every drill type with a smaller mining area than the largest
  one).  The reach is one pseudo-item column per miner kind and an ingredient of that kind like
  the ground ore, so a kind can only mine what is left within its reach: when that is gone its
  drills stand idle (`working = 0`) however much ore the ground still holds.  Kinds do not share
  their reach: electric drills cannot get at what burner drills left behind.
* **`RawObs.ore[r]` is the ore left in the ground**: `slots x slot_ore` minus everything mined, the
  stranded ore included - what the real executor reports.  The reach of the kinds is *not* in
  `RawObs`; an agent sees its drills fall idle (`working`) while `ore[r]` is still large and
  `spots_free[r]` tells how many more drills (slots) it can still add.
* MINE by hand draws on the ground total only.  The ground total is the hard limit for everybody
  (a drill cannot mine ore that was taken by hand from under it).

Pooling the reach per kind instead of per drill means: the *amount* each kind can ever mine is
exact, but after a kind has run dry a newly built drill shares its fresh slot with the old
drills of its kind (they all work again and empty it together, faster than one drill would).

`FactorySim.reach()` / `drill_reach()` give the ore within reach of every kind and what a new
drill would add; `set_state(slots=..., slot_ore=..., burner_share=..., reach={kind: ore},
ore={resource: ore in the ground})` sets all of it by name (to mirror a real map), and
`set_state(machines=...)` gives drills that are written into the state fresh slots.

## 5. Domain randomisation (`SimConfig`)

Sampled uniformly per episode at `reset` (from a CPU generator, so the maps of a seed are the same
on cpu and cuda); `reset(env_ids)` touches only those envs.  The defaults are the ranges measured
on real maps with the executor (`scripts/slot_survey.py`, 48 seeds from 2000, the executor's own ore
radius: 384 tiles, which it widened to 640 on 41 maps and to 1024 on 5, `runs/slot_survey_r384.json`;
p10 / median / p90 over maps).  Until 2026-12-10 the slots and the ore per slot came from a survey at
256 tiles (12 seeds, `runs/slot_survey_r256.json`), a radius the executor never uses: the scripted
strategist ran out of slots in 31 of 32 simulator games and in none of 16 real ones, and launched at
4.52 h (4.16-5.06) against 4.11 h in the real game; with the surveyed ranges it launches at 4.19 h
(4.11-4.22) and never runs out (the default-game calibration, `runs/cal_default/`).  The old ranges
are `PRE_SURVEY_MAPS` (`SimConfig(**PRE_SURVEY_MAPS)`): the recorded reference games and every
policy trained until then were played on them.

| quantity | default range | measured |
|---|---|---|
| drill slots | iron 240-650, copper 205-470, coal 145-490, stone 95-310 (until 2026-12-10: 50-120, 35-120, 25-80, 15-45) | iron 242 / 384 / 651, copper 206 / 305 / 470, coal 147 / 251 / 492, stone 94 / 216 / 310 (at 256 tiles: iron 55 / 74 / 110, copper 32 / 58 / 135, coal 26 / 39 / 77, stone 16 / 22 / 28) |
| ore per slot (total ore / slots) | iron 29k-48k, copper 29k-47k, coal 34k-52k, stone 24k-41k (until 2026-12-10: 6k-16k, 6k-16k, 8k-18k, 5k-10k) | iron 28.8k / 39.1k / 47.8k, copper 29.0k / 37.3k / 47.0k, coal 33.6k / 42.8k / 51.6k, stone 23.9k / 34.1k / 41.4k; ore is richer far from the spawn (at 256 tiles about 10k) |
| share of a slot under a burner drill | 0.30-0.36 | 0.33 on every map and resource |
| pole line to a patch | 3-13 poles; crude oil 26-75 | nearest slot 24-89 tiles away, poles on a 7-tile lattice; nearest well 179 / 260 / 396 tiles, first pumpjack roughly 26-75 poles |
| oil wells | 8-24 (5-18 until issue 31) | with the executor's `min_wells` 8, 48 maps (`runs/pole_survey_minwells8_48maps.json`): 9 / 16.5 / 24 known wells (min 8; 13 maps at the executor's cap of 24), 9 / 16.5 / 24 with a pumpjack (one map 4: no pole line to its second field). With `min_wells` 3 it was 4 / 9 / 23 |
| fields across water (`oil_fill_share`, `oil_fill_tiles`; only with `MacroSpec(landfill=True)`) | share 0 (default: no field needs landfill); surveyed 0.06 (`SURVEYED_OIL_FILL`), 1-15 tiles | issue 36, 48 maps (seeds 3000 to 3094), the executor's own lines under the setting: five lines across water on four maps (seeds 3006, 3012, 3062, 3068) of 15, 15, 1 and 6, and 2 landfill tiles, among about 80 further fields.  Each further field of an episode lies across water with that probability; its line then takes the tiles as well as the poles, charged with the field's first pumpjack (`RawObs.landfill_need`), drawn from a random stream of its own so that the maps do not shift.  With one oil field (the default `oil_fields`) nothing needs landfill |
| oil fields (`oil_fields`, opt-in) | one field (default); surveyed mix 8 / 42 / 35 / 15 % for 1 - 4 fields (35 / 46 / 17 / 2 % until issue 37), line to a further field 25-110 poles | `scripts/pole_survey.py`, 48 maps, the executor's `min_wells` 8 (`runs/pole_survey_master_0d8dd60.json`; map for map the survey of the row above): 1 / 2 / 3 / 4 / 6 fields on 4 / 20 / 17 / 6 / 1 maps; first field 1 / 4 / 11 wells; line to the first field 6 / 28 / 70 poles, to a later one 29 / 57 / 103 (max 168); 1.6 poles for a pumpjack inside a field. With `min_wells` 3 (`runs/pole_survey.json`): 17 / 22 / 8 / 1 maps, first field 1 / 4 / 10 wells, later line 27 / 47 / 105 |
| mean well yield | 130-190 % (130-170 % until 2026-12-10) | 1.34 / 1.54 / 1.88 (48 maps of the slot survey); 1.34 / 1.48 / 1.66 earlier |
| wood within reach | 3.5k-14k (3.5k-9k until 2026-12-10) | 882 / 1828 / 3485 trees, 4 wood each (916 / 1908 / 2301 earlier) |

**Oil fields.**  By default the wells of an episode are one field: the first pumpjack takes the
pole line, every later one a single pole.  On real maps the wells lie in one to four fields and
the first pumpjack of each field needs a line of its own, longer than the first
(`docs/PPO.md` section 13).  `SimConfig(oil_fields=SURVEYED_OIL_FIELDS)` (`--sim-cfg
"oil_fields=(0.08,0.42,0.35,0.15)"`) draws the number of fields with those probabilities,
splits the wells among them at random (at least one each, filled in order), keeps
`pole_line["crude-oil"]` for the first field and draws the line of every further field from
`oil_field_line` (25-110).  `pole_need` of the pumpjack is then the line of the field the next
pumpjack opens, and 1 inside a field; a field's line stays paid when its pumpjacks are destroyed.
Without the setting nothing else is drawn, so a seed gives the same map as before.  The mix was
(0.35, 0.46, 0.17, 0.02) until issue 37, surveyed with the executor's `min_wells` 3; the runs
trained with it (`runs/sim_oilf_s*`) keep it in their `run.json`, and it is still a valid value
of the setting.  Not modelled: a fifth and sixth field (one map of 48 has six; it is counted as
four), the size of the first field (1 / 4 / 11 wells on the maps, a random share of the wells
here), and the line growing shorter as the factory spreads.

**Oil well depletion** (`oil_depletion`, on by default since issue 60, 2026-12-11): wells lose yield as they are pumped, as in
the game (section 6).  `--sim-cfg oil_depletion=False` gives the wells that keep their yield, the model of the games recorded
before and of the policies trained before; the pinned reference games keep it (`ORIGIN_MAPS`, `REFERENCE_MAPS` in the tests).

`SimConfig.deterministic()` (= `randomize=False`) gives every env and every episode the midpoint
of each range: iron 445 slots x 38.5k = 17.1M ore, copper 338 x 38k = 12.8M, coal 318 x 43k = 13.7M,
stone 203 x 32.5k = 6.6M, patches 8 poles away, a burner drill reaches 33 % of its slot, 16 wells x 160 %
with a 51-pole line, 8750 wood (before 2026-12-10: iron 85 x 11k, copper 78 x 11k, coal 53 x 13k, stone
30 x 7.5k, 150 %, 6250 wood).  Tables are dicts keyed by resource name with a `"default"`
fallback, so `--sim-cfg "slot_ore={'default': (4e3, 6e3)}" oil_wells="(4, 4)"` works from
`train_macro`.

## 6. Approximations and known differences from the real game

Besides the differences listed in MACRO_SPEC section 7 (fluid flow instead of whole crafts in
individual machines, constant well yield (by default; see the oil wells below), hand-craft statistics; ore is no longer pooled per
resource, section 4):

* **One-pass rationing.**  The shares of a scarce ingredient are proportional to what the
  competing kinds ask for at full speed; a kind that is then limited by a *different* ingredient
  does not hand its share back within the sub-step (the unused part simply stays in the stock).
  The same holds for the room under a cap when several kinds make the same item.
* **Brown-outs** scale electric machines after the rationing, as the spec says
  (`power_sat = capacity / demand`); the true fixed point (slower machines need fewer ingredients)
  is not iterated.
* **One sub-step of delay per stage** of a production chain: what is produced in a sub-step is
  available to its consumers in the next one.  Totals in steady state do not depend on the
  sub-step length (tested for 1, 2.5 and 5 s).
* No internal machine buffers: output above the cap is simply not produced (the machine stalls).
* Burner fuel is not pre-loaded into machines; it is taken when burnt.  Boilers need an offshore
  pump but consume no water.
* The pole model is section 6 of the spec, nothing more: no geometry, no walking; the action
  durations are the fixed ones of the spec.
* The silo draws `kind_elec_w`; a launch takes 1 s (spec).  After the launch the silo stays idle.
* Ore, wells and wood are the only map properties.  Wood is not in `RawObs.ore`, so its pool is
  only visible through `mine_ok`.
* float32: the ore in the ground is of the order 10^7 (10^6 before the slot survey of 2026-12-10), where one update resolves
  0.5-2 ore (above 2^24 = 16.8M the spacing is 2: a MINE of 5 ore can take 4 or 6 from the ground total);
  over a long game `RawObs.ore` drifts against the exactly counted `produced` (a few units on the old maps, more on the surveyed ones; not measured).

What the real executor does differently (from `docs/EXECUTOR.md` sections 4-7 and the first
transfer runs; not modelled unless stated):

* **Poles.**  In the game most district builds need 0 or 1 pole (one pole serves four machines),
  the first lab typically 3 (it hooks up the steam engines), the first electric drill of a
  resource 2-7, the first pumpjack about 70.  The simulator charges 1 pole for every district
  build (conservative) and the sampled line for the first electric machine on a resource.
* **Steam engines** deliver nothing in the game until an electric consumer has been built after
  them (they are hooked up by the consumer's pole plan); `power_cap` only rises then.  In the
  simulator an engine counts as soon as it is built.
* **Drills** empty the ore under their own slot one by one; the simulator pools the reach per
  kind (section 4), and all slots of a resource hold the same amount (on a real map they range
  from 2k to 40k ore).
* **Whole crafts.**  The executor feeds a machine only when every ingredient of a whole craft is
  in the stockpile, and machines hold one or two crafts of ingredients; the simulator lets
  fractions of a craft flow.  The average rates are the same; what differs is that in the
  simulator a recipe with large quanta (30 rails, an electric furnace and a productivity module
  per production-science craft) already trickles when a fraction of each is there.
* **Trees are finite and MINE(wood) takes 9 of them** (36 wood); the wood pool is modelled, with
  the measured range.  **Wood is a fuel**: when coal runs out, burners eat the wood that poles and
  chests need - in the simulator as in the game (`FUEL_PRIORITY`).
* **Brown-outs**: the game's network reports a demand 16/15 of the nominal draw, so its
  `power_sat` reads 0.567 where machines really run at 0.605 of full speed; the simulator reports
  0.605 for both.
* **Oil wells** lose yield in the game.  Measured on 2026-12-07 with `scripts/oil_wells_measure.py`
  (about 30 s): ten wells of 20 - 200 % on a fresh map, one powered pumpjack each, the oil taken
  out every 20 s, 16 game hours, and the same wells in the simulator (`tests/test_oil_vs_game.py`
  runs five of them for three hours).  A pumpjack makes one cycle
  per second (mining speed 1, mining time 1).  Above 100 % a cycle gives 10 x yield crude oil and
  takes `infinite_depletion_amount` (10) from the well; below 100 % a cycle gives 10 and takes 10,
  but the cycles slow down in proportion to the yield.  A working pumpjack therefore makes
  10 x yield crude oil per second either way, and its well loses **0.12 x min(yield, 1) per hour**
  (0.12 = 10 x 3600 / `normal` 300 000): linearly above 100 % (a 150 % well is at 100 % after
  4.2 hours), exponentially below it (half-life 5.8 hours).  The floor is not the prototype's
  `minimum` (60 000, 20 %) alone but **max(minimum, starting amount x minimum / normal)**: a well
  that started at 150 % stops at 30 %.  A well without a pumpjack, or whose pumpjack stands still
  (no power, output full), keeps its yield.  The earlier note here (12 points per hour down to
  20 %) was derived from the prototype alone, and both parts were wrong below 100 %.  The map-100
  trace of `docs/PPO.md` section 13 agrees with the measurement: the summed yield of its three
  pumped wells fell 0.35 per hour while all were above 100 % (0.36 predicted) and 0.185 per hour
  in the last two hours, all below (0.188 predicted).

  `SimConfig.oil_depletion` (**on by default** since issue 60, 2026-12-11; `--sim-cfg oil_depletion=False` turns it off) models
  this.  Every env holds the yield of each of its wells (`well_y`, all at the episode's
  `oil_yield` at reset).  The pumpjacks stand on the first wells in the order they were built and
  make the summed yield of those wells, so a new pumpjack gets a fresh well.  After every step,
  each occupied well loses 0.12 x min(yield, 1) per hour of the time the pumpjacks worked, down to
  its floor.  That time is taken from the machine-seconds the sub-steps worked, so brown-outs and
  a full stock slow the depletion as in the game.  `RawObs.ore` of crude oil is the summed yield
  of all wells, as the real backend reports it (`macro.lua`: the wells the executor knows).
  A pumpjack pollutes per second of work whatever the yield of its well, in the threat model as
  in the game (prototype emissions; `ratemod` holds the yield the step's pumpjacks work at).
  Against the 16-hour measurement every simulated well is within 0.006 yield of the game's, and
  the oil pumped is the same (2 549 059 in the game, 2 549 063 in the simulator).
  Not modelled: the wells of one map differ in yield (the simulator gives each the episode's
  mean), and a pumpjack that is destroyed and rebuilt goes back to the last occupied well rather
  than to the one it stood on.  Without the setting every well keeps its yield, so a long game
  has more oil in its late phases than the real one: a 150 % well is at 90 % after five hours
  of pumping and at 50 % after ten.

  What it changes for the recipe's policies (2026-12-07; `sim_ac_s1` - `s4`, 256 simulated games
  each under their own settings, the same maps with and without depletion;
  `scripts/eval_sim_cfg.py RUNS --toggle oil_depletion [--sim-cfg "{'oil_wells': (4, 4)}"]`):

  | wells per map | launched without depletion | launched with depletion | game hours |
  |---|---|---|---|
  | 8 - 24 (default) | 92.2 / 91.4 / 90.2 / 95.7 % | 91.0 / 94.5 / 89.8 / 96.1 % | the same |
  | 4 (`oil_wells=(4, 4)`) | 90.6 / 93.4 / 90.6 / 96.1 % | 77.0 / 80.9 / 60.2 / 93.4 % | 0.5 - 1.8 longer |

  With many wells the policies have oil to spare and the decay does not bind before the launch.
  On few wells, where the real failures of `docs/PPO.md` section 13 came from, the default
  simulator rates them as good as anywhere, and with depletion they lose up to 30 points.

Not calibrated against the real game here.  What was compared with the real game is in section 5 (the surveyed ranges of the maps)
and in `docs/PPO.md` section 13 (the real-game failures and their causes); a `docs/CALIBRATION.md` was planned and never written.

## 7. Findings about the MDP

Things that are properties of the *specified* MDP (they will be the same in the real backend as
far as the executor implements the spec), found while writing the baseline:

1. **The oil chain can lock itself for good.**  A refinery stalls when any of its products is at
   its cap; caps are `max(cap_base, 120 s of consumption)`; machines can be neither removed nor
   switched to another recipe.  State observed in a full game (an earlier version of the
   strategist, from 4 h 30 min until the 12 h limit, rocket at 55.6 parts): petroleum gas at its
   cap, plastic and sulfur at their caps, light oil 0, rocket fuel 0.  The refineries cannot run
   because of the gas, the rocket-fuel assemblers cannot run without light oil, the silo waits for
   rocket fuel: nothing moves, and no amount of waiting helps.  The only way out is to BUILD a
   consumer of the gas whose own product still has room (solid fuel from petroleum gas).
   `tests/test_sim.py::test_the_oil_chain_can_lock_itself` reproduces it in 20 lines.  An agent
   has to learn to keep an outlet for every refinery product.
2. **Ore income cannot be rebuilt from nothing.**  A mining drill costs plates.  Machines take
   scarce plates continuously, in fractions; a hand craft needs the whole set at one instant.  A
   factory whose drills have run dry therefore starves its own crafter: whatever trickles in (by
   hand: 0.5 ore/s) is turned into gears, circuits and science packs by the machines that stand,
   up to caps that amount to thousands of plates.  This is what happened to the PPO policy in the
   real game (the coordinator's transfer run, `runs/play/real_ppo_smoke_s100.jsonl`: 53 iron slots
   used up, 47 of them by burner drills; all drills idle with 201k of 332k ore still in the
   ground) and, before it was taught otherwise, to the scripted strategist on a map with many
   small slots (no iron income and 14 of 47 technologies after four hours).  With drill slots
   (section 4) the simulator reproduces it: drills must be added *before* the slots under the
   standing ones are empty, burner drills strand two thirds of their slot, and `spots_free` is a
   budget for the whole game.
3. **Basic oil processing is a one-way street.**  One basic refinery is needed to make the first 75
   chemical science packs (advanced oil processing costs them).  It can never be removed or
   converted, and from then on takes crude oil in proportion to its capacity (fair rationing) at
   45 petroleum gas per 100 crude instead of 97.5 with advanced processing and cracking.  The
   strategist limits it to one refinery and, where oil is scarce, out-builds it with advanced ones.
4. **Research cannot be switched** in the default MDP.  RESEARCH is only valid while nothing is
   being researched, so a technology started before its science packs can be made blocks the
   laboratories for all other technologies until those packs exist.  The opt-in variant
   `MacroSpec(research_switch=True)` lifts this (MACRO_SPEC section 9).
5. **Hand-mined wood is the best early fuel**: one MINE(wood) yields 36 wood = 72 MJ, one
   MINE(coal) 5 coal = 20 MJ, both in 10 s (7.2 MW of fuel by hand).  But the trees are finite
   (97-250 MINE actions with the default range) and the same wood makes the poles and chests.
6. **Raw materials of a whole game** with the strategist's recipes (optional technologies
   included): 669k crude oil (science 345k, the 100 rocket parts 312k of which 212k for rocket
   fuel made from petroleum gas - 121k with the cheapest mix -, the silo 12k), 250k iron ore, 190k
   copper ore, 19k coal plus fuel, 20k stone.  A field of summed yield `y` delivers `10 y` crude
   per second: with the default maps (65-306 per second, median 170) oil is 0.6-2.9 h of pumping.
7. Building a consumer of an item raises that item's cap by 120 s of its consumption; "more
   consumers" is therefore also "more buffer".

## 8. Tests

`tests/test_sim.py` (44 tests): protocol and start state equal to `MacroCodec.blank_raw`; each env
advances by its own duration; item conservation through a recipe and the invariant
`stock = start + produced - consumed` over random factories and actions; fair rationing; cap
back-pressure; multi-product stall and its release by cracking; the oil lock of section 7; shared
output room; brown-out scaling (3 loads) and boiler fuel = electricity; power needs pump, boiler,
engine and fuel; fuel priority and energy accounting; partial fuel; burners before fuel-eating
crafters; pumpjack yield and offshore pump; research time against the analytic value (1-3 labs,
with laboratory-speed bonuses), pack and power limits; trigger technologies incl. a chain within
one step; hand-craft queue against the codec plan (FIFO timing, surplus intermediates, queue
limit, whole items); **drill slots**: a burner drill's kind stops after `burner_share x slot_ore`
and an electric drill's after `slot_ore` while `ore[r]` is still positive, a further drill brings
its own slot, kinds do not share their reach, burner and electric drills share the slots, ore
totals are conserved (ground = slots x slot_ore - mined, reach = brought - mined, never
negative), hand mining and the ground total, `set_state(reach=...)`; MINE and BUILD costs for all
5 targets / all 116 kinds (both priority choices); mask <-> simulator agreement; silo, rocket and
LAUNCH through `MacroVecEnv`; two fuzz runs through `MacroVecEnv` (from the start with
auto-resets, and from rich mid-game states in which all six action types occur);
`reset(env_ids)` isolation; randomisation ranges and the deterministic preset; determinism;
compacted = masked time advance; cpu = cuda; sub-step length.  **Research switching**: an
A / B / A story keeps the exact progress, consumes the packs once and pays the reward once; five
envs switching, staying, starting late and without a lab in one batch; the default refusing a
second research with `tech_progress` still filled; a fuzz of valid actions (peaceful, and
defence under attack) in which no progress is lost; without a switch the variant plays the
default game (same state, `RawObs` and default part of the observation, same reward); cpu =
cuda; a codec or backend of another spec is refused.

**Oil well depletion** (6 tests): the simulated wells follow the closed form of the measured law (200 %
to 22 %, linear above 100 %, exponential below, the floors); only the wells under pumpjacks lose
yield and a new pumpjack makes the oil of a fresh well; no power, no depletion, and with the stock
at its cap the wells lose exactly what the oil pumped took; on by default (issue 60), a reset makes the wells
fresh, `set_state(wells=...)` refuses more wells than the simulator holds; `train_macro --sim-cfg
oil_depletion=True` reaches the simulator; under `defence` a pumpjack on a depleting well pollutes
as much per hour as on a fresh one.  `tests/test_oil_vs_game.py` (game, 7 s, through
`scripts/oil_wells_measure.py`): five wells of 22 - 200 % in the running game and in the simulator
for three hours, every half hour within
0.005 yield, the two floors (20 %, and 30 % for a well the game made at 150 %) and the oil
pumped within 1 %.

`tests/test_scripted.py` (16 tests): section 10.

## 9. Performance

`scripts/sim_bench.py`, uniformly random *valid* actions, 200 vector steps after 30 warm-up steps;
**sim + raw** = `FactorySim.step` + `raw()` alone, **full env** = the whole `MacroVecEnv.step` (simulator, mask,
encoding, reward, bookkeeping, auto-reset).  `start`: episodes from the freeplay start; `rich`: mid-game
factories (every action type occurs).  Env-steps per second (milliseconds per vector step):

| device | scenario | envs | sim + raw | full env |
|---|---|---|---|---|
| cpu | start | 256 | 45,839 (5.6 ms) | 29,790 (8.6 ms) |
| cpu | start | 1024 | 89,927 (11.4 ms) | 41,840 (24.5 ms) |
| cpu | start | 4096 | 133,096 (30.8 ms) | 52,019 (78.7 ms) |
| cpu | rich | 256 | 57,808 (4.4 ms) | 31,951 (8.0 ms) |
| cpu | rich | 1024 | 124,607 (8.2 ms) | 47,765 (21.4 ms) |
| cpu | rich | 4096 | 194,777 (21.0 ms) | 54,205 (75.6 ms) |
| cuda | start | 256 | 22,003 (11.6 ms) | 13,662 (18.7 ms) |
| cuda | start | 1024 | 81,810 (12.5 ms) | 55,292 (18.5 ms) |
| cuda | start | 4096 | 317,407 (12.9 ms) | 184,896 (22.2 ms) |
| cuda | rich | 256 | 23,293 (11.0 ms) | 13,766 (18.6 ms) |
| cuda | rich | 1024 | 90,481 (11.3 ms) | 56,298 (18.2 ms) |
| cuda | rich | 4096 | 342,203 (12.0 ms) | 180,677 (22.7 ms) |
Machine: Ryzen 7800X3D (torch uses 8 threads), RTX 4070 SUPER, torch 2.15.  **This table was
measured while a PPO training run of another engineer used the same GPU (95 % utilisation) and
the CPU (load average 12).**  On the idle machine the pooled-ore version of the simulator
(`e69b22d8`) gave, with the same script: cuda / 4096 envs / start: sim + raw 426,038 (9.6 ms), full
env 279,524 (14.7 ms); cpu / 4096 / start: 108,872 and 44,938.  The drill slots cost nothing
measurable: an A/B of the two versions under identical (shared-GPU) conditions gave 172k-193k
(pooled) against 172k-197k (slots) full env-steps/s over three rounds.  The target of the brief,
150k full env-steps/s on cuda with 4096 envs, is met in both conditions.  Peak GPU memory of the
benchmark process: 251 MiB.

Where a vector step goes (cuda, 4096 envs, `--profile`, which synchronises after every phase;
idle machine, 15.2 ms in total): the 12 sub-steps 5.7 ms (37 %), `MacroCodec.action_mask` 3.3 ms
(21 %), applying the actions 2.7 ms (18 %, of which about 1 ms is `MacroCodec.craft_execute` on
the envs that craft), `MacroCodec.encode` 1.1 ms, `step_state` 0.7 ms, bookkeeping 0.6 ms, `raw()`
0.5 ms, step constants 0.4 ms.  On the GPU the cost is almost independent of the batch (launch
overhead of about 900 small tensor operations per step), so throughput grows nearly linearly with
`num_envs`.  On the CPU at 4096 envs `MacroCodec.action_mask` alone is half of the step (45 of
92 ms; its hand-crafting planner works on a dense [B, 36 recipes, 61 items] tensor at five
levels), the sub-steps 21 ms.

What keeps the simulator cheap: one matmul per quantity instead of per-kind code (demand, supply,
flows, statistics once per step from the accumulated machine-seconds); ground ore, reach,
research and rocket as pseudo items, labs as virtual kinds, so there is one code path; padded
gathers instead of [B, K, I] masks; per-action tables for everything an action does; packed
state/constant tensors so that the still-running envs of a long action can be gathered and
scattered with one index operation each (measured on the CPU with 4096 envs and random actions:
31 ms per step instead of 78 ms); observation tensors only built in the last sub-step of a stage; no host
round-trips except three small ones per step (how many envs are still running; which envs craft).

## 10. The scripted strategist

`ScriptedStrategist(spec).act(raw, mask) -> LongTensor[B]` (a Python loop over envs; numpy on the
CPU whatever the device of the env).  It reads only `RawObs`, the mask and the `MacroSpec`
tables, never the simulator, and only returns mask-valid actions (asserted at every decision of
every test game).  Memory per env: which hand crafts are in flight (kept in step with
`queue_len`), how long it has been idle, the material needs of the last plan, the ore and drill
slots of every resource when the episode started and how much it has mined by hand; a new episode
is recognised by the clock jumping back.

How a decision is made (first rule that yields an action):

1. **LAUNCH** when the mask offers it.
2. **RESEARCH** when the slot is free: among the technologies the mask offers whose packs are in
   stock, in production, or few enough (80) to hand-craft from what the factory makes, the one with
   the highest `(100 x [unlocks a machine, a science pack or laboratory speed] + 1 + number of
   technologies depending on it) / (unit count x unit time)`.  Order on the median map:
   automation, electric mining drill, logistic science pack, steel, ...
   The strategist does not know research switching: under that variant's mask it would replace
   the running research at almost every decision (`test_the_strategist_does_not_know_research_switching`),
   so `play.py` and `eval_real.py` refuse `--policy scripted` with `--research-switch`, and
   `sim_scripted.py` and `warm_start.py` have no such option.
3. **Fuel by hand** if the burners' and boilers' fuel covers less than 90 s and the drills do not
   keep up - as long as a pair of hands can cover the gap (the best `mine_yield x fuel_value`
   target: wood); in a large factory only as a last resort instead of waiting.
4. **The plan** (recomputed at every decision):
   * *Demand.*  Science packs that can be made and that the remaining research still needs, at
     `science_rate` (0.6/s) or "the rest within an hour"; the silo's own ingredients over 30 min
     once all of them can be made; the rocket-part ingredients at 1000 in 40 min; items of pending
     trigger technologies; the materials of the next 12 build candidates (so that e.g. steel is
     made because a pumpjack needs it).  Trigger technologies within reach count as done for
     planning (the first lab, 50 iron plates, ... are part of the plan).
   * *Recipes.*  Every item is made by its cheapest unlocked recipe (raw-material value, as
     `MacroSpec.item_value`).  Joint products (refining) form a chain heavy oil -> light oil ->
     petroleum gas found from the tables (a recipe that turns one joint product plus water into
     another); the refinery rate is the smallest that covers all three demands when every surplus
     is converted downward.  An item that has a recipe from the end of such a chain is made from
     it (solid fuel from petroleum gas): that keeps an outlet on the gas (finding 1) at the price
     of more crude per rocket fuel.
   * *Scale.*  If the map cannot deliver the raw materials (oil yield, drill slots), the rocket's
     share shrinks first, then the science packs that depend on the scarce raw material.  One-off
     needs are never scaled.
   * *Machines.*  Per recipe `ceil(rate / (0.9 x machine rate))` machines of the tier with the
     lowest cost of ownership (machine value + one hour of its energy, per unit of speed) among
     the tiers that can really be made - a tier whose item needs something no machine makes yet is
     skipped (the first steel comes from a stone furnace), and when it comes to building, a tier
     whose item can be crafted right now wins over a better one that cannot.  Pumpjacks (rate x
     mean yield), offshore pumps, and coal for 1.3 x 80 % of the burner and boiler load of the
     planned factory.  Refineries are over-provisioned by 1.5 (they share the room of their
     products with the crackers) and, when oil is scarce, to 6 x the capacity of leftover basic
     refineries (finding 3).  Recipes that a later technology replaces get one machine.
   * *Drills* are judged by the ore they can still reach, not by their number (finding 2).  From
     `RawObs` alone: ore per slot = ore in the ground / free slots at the start of the episode;
     what the standing drills of a resource were given = their number x that (x 0.33 for burner
     drills); what they have mined = `produced` - mined by hand.  The difference, spread over the
     next 30 minutes, is the rate the plan counts on (drills that visibly stand idle while their
     ore is wanted count as empty whatever the estimate says).  Electric drills as soon as they
     can be made; at most 3 burner drills per resource, as a bootstrap.
5. **Science by hand**: packs of the running research that no machine makes yet.
6. **Build, bottleneck first**: candidates ordered by capacity / requirement (in tenths), upstream
   first among equals - but **drills first**: a drill for a resource whose standing drills will be
   empty within 20 minutes comes before everything, then drills for resources whose drills cover
   less than half of the plan's need.  For each candidate: place it if the mask allows; else craft
   its item, a chest, or poles; an electric machine is only placed if the steam plant can carry it
   - otherwise the next pump / boiler / engine comes first (boilers : engines = 1 : 2).  What the
   first blocked candidate is waiting for (up to 60 items; for a drill everything its craft will
   take) is not spent on later candidates.
7. **Mine by hand** the raw material behind that shortage while its drills deliver less than 1/s;
   else **wait** 10 s (60 s after four idle decisions).

### Results in the simulator

One episode per seed through `MacroVecEnv` with its default limits (12 game hours, 5000 decisions),
`SimConfig()` (randomised maps), `ScriptedConfig()`; `scripts/sim_scripted.py --seeds 50`.

**Launched: 50 of 50 seeds** (seeds 0-9: 10 of 10).

| over the launches | min | p10 | median | mean | p90 | max |
|---|---|---|---|---|---|---|
| game time of the launch (h) | 4.09 | 4.15 | 4.53 | 4.54 | 5.06 | 5.45 |
| decisions | 2084 | 2321 | 2569 | 2553 | 2875 | 2945 |
| machines at the end | 535 | 622 | 730 | 728 | 855 | 904 |

The first ten seeds:

| seed | iron (slots x ore) | copper | coal | stone | oil | launch | decisions | machines |
|---|---|---|---|---|---|---|---|---|
| 0 | 899k (61) | 601k (59) | 852k (63) | 420k (43) | 10 wells x 1.41 = 14.1 | 4:37:17 | 2395 | 659 |
| 1 | 1026k (116) | 855k (91) | 556k (42) | 189k (21) | 10 wells x 1.32 = 13.2 | 4:10:58 | 2594 | 761 |
| 2 | 1033k (71) | 1252k (119) | 358k (25) | 214k (29) | 11 wells x 1.63 = 17.9 | 4:43:44 | 2688 | 765 |
| 3 | 673k (110) | 859k (110) | 603k (61) | 136k (21) | 18 wells x 1.32 = 23.8 | 4:10:42 | 2941 | 903 |
| 4 | 798k (71) | 580k (38) | 725k (54) | 210k (24) | 13 wells x 1.62 = 21.1 | 5:03:22 | 2326 | 629 |
| 5 | 748k (54) | 1796k (114) | 552k (62) | 176k (23) | 5 wells x 1.50 = 7.5 | 5:21:18 | 2084 | 535 |
| 6 | 1075k (75) | 682k (56) | 405k (34) | 137k (23) | 10 wells x 1.34 = 13.4 | 4:20:41 | 2425 | 688 |
| 7 | 1528k (118) | 493k (44) | 1031k (74) | 254k (27) | 15 wells x 1.53 = 22.9 | 4:43:10 | 2427 | 665 |
| 8 | 989k (83) | 681k (49) | 301k (34) | 205k (30) | 6 wells x 1.47 = 8.8 | 4:50:01 | 2340 | 655 |
| 9 | 1079k (81) | 932k (89) | 550k (63) | 384k (40) | 17 wells x 1.63 = 27.7 | 4:13:33 | 2839 | 842 |

The median map (`--deterministic`): launch after 4:06:07, 2730 decisions (1361 craft, 817 build, 285 wait, 147 wait_long, 76 mine, 43 research, 1 launch), 817 machines.  Milestones (game time):

| automation | electric-mining-drill | logistic-science-pack | steel-processing | oil-processing | chemical-science-pack | advanced-oil-processing | production-science-pack | utility-science-pack | rocket-silo | launch |
|---|---|---|---|---|---|---|---|---|---|---|
| 0:06:41 | 0:10:11 | 0:19:24 | 0:23:03 | 0:42:24 | 0:59:57 | 1:30:26 | 1:48:36 | 2:28:49 | 3:32:13 | 4:06:07 |
For comparison, on the pooled-ore simulator (section 11; maps with 2-12 oil wells) the same
strategist without the drill bookkeeping launched on 49 of 50 seeds (median 4.98 h; the miss was a
map with 2 wells of 120 %), and the PPO policy of `runs/ppo_smoke_sim` on 93 % of its evaluation
episodes after 7.7 h on average.

In the real game: `docs/EXECUTOR.md` section 7a reports rocket launches of an *earlier* version of
this strategist through the real executor (map seed 1234 after 8.45 game hours, seed 100 after
11.99 h); the current version has not been run there.

Limits found with hand-made maps (`SimConfig` overrides, one game each): every range at its lower
end (iron 300k, copper 210k, coal 200k, stone 75k, 5 wells x 130 %): no launch, 47 technologies and
48 rocket parts after 12 h - the copper is used up; 60 slots of 5000 ore for every resource
(300k each): no launch, 45 parts.  The strategist builds a large factory (535-904 machines) and
does not budget the ore of the whole map; with the default ranges such maps are rare (none among
the 50 seeds).  400 slots of 2000 ore each (every drill is empty after 67 minutes of work): launch
(this is a test); only 600 wood on the median map: launch after 4:08:38 (iron chests and medium
poles take over); every range at its upper end: launch after 4:10:05.


### Tests

`tests/test_scripted.py`: a whole game on the median map (launch, all 47 technologies, within the
env's default limits, every action mask-valid and accepted by the simulator); the first ten
minutes are played by hand (mines, crafts, builds; no long waits; the first research within 10
minutes); every researchable technology is started exactly once and in an order that respects the
prerequisites; brown-outs are the exception (< 2 % of the decisions); the action mix; three random
maps in one batch incl. the restart of an env after its launch; determinism; a cuda env; recipe
choice from the tables at three technology states; the oil balance (no by-product left over for
gas-only, gas + lubricant and rocket-fuel demand); tier choice (first steel from a stone furnace,
what can be crafted now wins, burner -> electric drills, assembler tiers); drills are judged by
the ore they can still reach (fresh slots, nearly empty slots, hand-mined ore, idle drills) and
the plan then asks for electric drills; a whole game on a map where every drill runs dry within
about an hour of work (400 slots of 2000 ore per resource); research is only started when the
packs can be supplied; the memory follows the episode; `ScriptedConfig` changes the plan.

## 11. History: what earlier policies were trained on

* **Pooled ore.**  `runs/ppo_smoke_sim` (60 M steps, 93 % of the stochastic evaluation episodes
  launched, mean 7.7 game hours, 2470 decisions) and every other policy trained before the drill
  slots used `factory_sim.py` with sha1 `e69b22d801b7...`: **ore was pooled per resource** (400k-1.2M iron etc.; any drill of any type could mine all of it), with
  2-12 oil wells of 100-200 %, pole lines of 3-9 (ore) and 28-67 (oil) poles and 20k-60k wood.
  Such a policy is rewarded for exactly what fails in the game (many cheap burner drills, no
  replacement of drills) and must not be evaluated against the numbers of this document.
* **Drill slots (now).**  Changes of the dynamics, all of them in this document: (1) ore is
  reached slot by slot and kind by kind (section 4): new state `slots`, `slot_ore`,
  `burner_share` and one reach column per miner kind; BUILD of a drill adds its slot's ore to the
  reach of its kind; a miner kind consumes its reach as well as the ground ore.  `spots_free`,
  `site_ok`, `ore` and `mine_ok` are computed as before (from `slots` instead of `spots`).
  (2) `SimConfig`: `ore` and `spots` are replaced by `slots`, `slot_ore` and `burner_share`; new
  default ranges for `oil_wells` (5-18, was 2-12), `oil_yield` (1.3-1.7, was 1.0-2.0),
  `pole_line` (3-13 and 26-75, was 3-9 and 28-67) and `wood` (3.5k-9k, was 20k-60k).
  (3) No other rule changed.  One change without effect on the results: the observation tensors
  of a sub-step are only built in the last sub-step of a stage (checked bit-identical against
  `e69b22d8` on cpu and cuda before the slot model went in).
  The slot-model file has sha1 `c28ff3f5595331b1a4544e847ebd7c6ca1665c16`.  The PPO run
  `sim_slots_v1` was started (19:47) one edit before that version; the only later edit (19:51) is
  the `pools=` alias of `set_state`, which does not touch the dynamics.

## 12. Enemies: the attack model (`factorio_rl/sim/threat.py`)

Active for `MacroSpec(defence=True)` with `SimConfig.enemies` (default `True`).  With
`enemies=False`, and always on the peaceful spec, `FactorySim.threat` is `None`, no line of the
attack model runs and the dynamics are bit-identical to the simulator before it existed (checked
against the file of 26 Nov, sha1 `995935a5`, on cpu and cuda, 300 random steps with resets, three
compaction modes; `tests/test_sim.py` keeps a fingerprint of that version).  The maps do not depend
on the switch: the attack model draws its parameters from a random stream of its own.

The model runs once per macro step, after the factory has advanced, on the whole batch; the
fight is computed only for the envs that have attackers.  Attack strength is measured in
**pollution worth**: the pollution the nests paid for the units (`pollution_cost`: 4 for a small
biter, 20 medium, 80 big).  Game data come from `spec` and `spec.gd.threat`; everything else is a
calibration parameter (table below).

1. **Pollution.**  `emitted += sum_k machine-seconds worked_k x kind_pollution_k / 60` (the
   machine-seconds are those of the sub-steps, so brown-outs, missing ingredients and full output
   stocks reduce pollution exactly as they reduce work; a pumpjack's pollution does not grow with
   its yield) `+ MJ burnt in the boilers x boiler pollution per MJ` (30 per minute at 1.8 MW).
2. **Evolution** `= 1 - 1 / (1 + time_factor t + pollution_factor emitted)`: the closed form of the
   game's `d evo = (time_factor dt + pollution_factor d emitted)(1 - evo)^2`, with the factors of
   the map settings (4e-6 per second, 9e-7 per unit).  Destroyed nests do not occur (no
   counter-attacks are modelled).
3. **Cloud.**  `d cloud / dt = emission - cloud / cloud_seconds`, integrated exactly per step.
   What leaves the cloud in a step is absorbed by the map up to `map_absorb` per minute; of the
   rest the nests absorb `nest_share` (`nest_bank`).  From the first enemy expansion on (the
   longest expansion cooldown of the map settings, one hour) `map_absorb` shrinks by
   `exp(-nest_approach x hours)`: settler parties found nests nearer to the factory.  A factory
   that pollutes less than the map absorbs is never attacked.
4. **Attack groups.**  Every `wave_seconds` the bank sets off as one group if it holds at least
   `wave_min`; it is at the factory in the same step (in the game: within a minute).  Its unit mix
   is the spawners' (`result_units`, piecewise linear in evolution, `spitter_share` of the nests
   being spitter spawners); the mix decides bullets per kill, nothing else.
5. **Turrets.**  The executor keeps `turret_magazines` magazines in every gun turret, best type
   first; they leave the stockpile when the turret is loaded (so `RawObs.stock` drops by ten per
   turret, as in the game), better magazines replace worse ones, and a destroyed turret takes its
   magazines with it.  Armed turrets = turrets x (magazines held / (turrets x turret_magazines)),
   plus flamethrower turrets while a turret fluid is in stock.  The share of an attack that armed
   turrets put under fire at once is `cover = armed / (armed + turret_cover x (machines / 100) ^
   cover_exponent)` (steeper with the opt-in `cover_hill`, 12.5); the others are *loose* and come under fire at the rate `cover /
   engage_seconds`.  Attackers under fire are killed at `armed gun turrets x turret_duty x shots per
   second x (1 + shooting-speed research)` bullets per second; a kill takes `ceil(hp / damage)`
   bullets, damage = `magazine damage x (1 + bullet-damage research)(1 + gun-turret-damage research)`
   after the unit's resistances (flat part subtracted, a hit below 1 does `1 / (flat - damage + 2)`,
   then the percentage), times `ammo_overkill`; the magazines come out of the turrets first, then
   straight out of the stockpile.  Against a medium biter that is 84 bullets of a firearm
   magazine, 21 piercing rounds, 27 / 12 with physical projectile damage 1 + 2.  Flamethrower
   turrets fire first (`flame_dps` x fluid modifier x research, fluid from the stockpile).
6. **Damage.**  Attackers under fire deal `fight_dps` per pollution worth and second, of which
   `turret_target` hits the turrets and the rest machines.  Loose attackers deal `raid_dps` per
   pollution worth and second, but no more than `raid_cap` per attack group (`raid_group` pollution
   worth make a group), and keep at it for `raid_seconds` on average unless turrets get at them.  While
   repair packs are in stock a share of the damage is undone (`repair_hp` per pack, turrets first):
   `repair_share` at most, and no more than the executor's `repair_rate` per building can restore
   against the `chew_dps` of the group that is at it.  The rest is
   spread over the kinds in proportion to machines x weight (district machines `1 - cover`, drills
   and pumpjacks `victim_outpost`; turrets by number) and carried per kind; every full
   `machine_hp` (turrets: their health from the game data) destroys one machine.
7. **Losses.**  `machines[kind]` drops by whole machines, the slot or well is free again
   (`spots_free` follows `machines`), a drill takes its share of its kind's reach with it, a
   destroyed silo its rocket parts, `losses` counts every machine and turret, `kills` the units
   killed.  `RawObs.evolution / kills / losses` are filled; the codec turns `losses` into the
   reward term `lost`.

### 12.1 Calibration parameters

All are `SimConfig` fields (a number, or a `(lo, hi)` range sampled per episode;
`SimConfig.deterministic()` takes the midpoints), settable from the training command line
(`--sim-cfg raid_cap=40 "turret_cover=(2,4)"`), per env at run time
(`sim.set_state(threat={"map_absorb": 300})`), readable with `sim.threat.params()`.  More hooks:
`set_state(evolution=, cloud=, nest_bank=, next_wave=, attack=, kills=, losses=)`,
`sim.threat.stats()` (everything a timeline needs) and `sim.threat.advance(emitted, ticks)`, which
replays a recorded pollution trace through steps 2-7 without a factory.

Sources: **G** game data of 2.1.25 that `spec.gd.threat` does not carry (requested), **M** fitted to
the measured games (docs/EXECUTOR.md section 11; `runs/real_threat_none.json`, three undefended
games; `runs/real_threat_turrets_s200.json`, six-hour games with 0 / 8 / 24 / 60 turrets handed
over; `runs/real_threat_waves_s200.json`, controlled waves against 85 machines), **E** a setting of
the executor, **?** a guess.

| parameter | default | source | fitted to / how to refit |
|---|---|---|---|
| `pollution_scale` | 1 | - | ratio of the game's pollution statistics to the simulator's `emitted` for the same machines (the game's first hour: 4.4 - 4.9 k in 30 min, 14.7 - 15.8 k in 60 min with 60 - 100 machines; the simulator's strategist builds faster and emits 16 k in 55 min with 100 - 117 machines) |
| `cloud_seconds` | 300 - 800 s (lower bound widened, see `map_absorb`) | M | pollution on the map / absorption per second while the factory runs: 500 - 740 s in the three games; replaying their emission with 675 s gives the measured pollution on the map within 5 - 12 % (minutes 10 - 67) |
| `map_absorb` | 120 - 420 /min (first fit: 320 - 420) | M | *Widened on 27 Nov:* the three fitted maps have their nearest nest at 243 - 259 tiles and were played by a strategist with 60 - 100 machines in the first hour.  The learned policies have 60 - 200 machines after 20 minutes, and in 24 real games on 8 maps their first enemy contact came after 18 - 67 minutes (median 29; seed 500: 18 minutes with 65 machines).  Original fit: | the nests began to absorb when the cloud held about 4.0 - 4.3 k (1.0 - 1.3 h): cloud / cloud_seconds = 330 - 380 per minute.  Game data agree: ground 1.8e-5 per tile and second over a disc of 250 tiles (the nearest nest: 243 - 259) is 210 per minute, trees took almost as much (45 %).  Refit: emission at which the first group sets off |
| `nest_approach` | 0.03 - 0.4 /h | M | nearest nest 259 -> 145 tiles at 1.0 h, 246 -> 222 -> 121 at 1.9 / 3.75 h, 243 -> 227 at 2.8 h; absorption goes with the distance squared.  Refit: `nearest_spawner` over time |
| `nest_share` | 0.08 - 0.25 | M (weak) | nests absorbed 0.2 - 1.8 % of all pollution of the small undefended factories (41 - 331 units, measured right at the threshold) and 2.6 - 8.2 % in the six-hour games at 300 - 1100 per minute.  Refit: `absorbed_by` spawners / (emitted - map_absorb x time) |
| `wave_seconds` | 300 - 540 s | M | 2 - 9 minutes between attack groups of the undefended games.  Late in the long games several groups set off per minute; the simulator sends one larger group instead |
| `wave_min` | 4 - 16 | M | the smallest groups were 1 - 6 small biters |
| `spitter_share` | 0.2 - 0.4 | ? | both spawner types absorbed pollution; only matters above evolution 0.25 |
| `turret_cover` | 3 - 6 | M (weak) | long games: 8, 24 and 47 placed turrets lost 3 - 14 machines per attack group at 300 - 500 machines, which the model gives with half of the groups under fire at once for 12 - 18 turrets.  It overstates the losses to small controlled waves, which 8 turrets always intercepted |
| `cover_exponent` | 1 | ? | - |
| `engage_seconds` | 20 - 60 s | M (weak) | with turrets 93 - 100 % of the attackers were killed in the end; refit together with `turret_cover` on machines lost per group |
| `turret_duty` | 0.15 - 0.4 | M | controlled waves: bullets per second really fired / (turrets x 10): 0.1 - 0.4 |
| `ammo_overkill` | 1.0 - 1.8 | M | magazines per kill: 0.25 - 0.55 measured against 0.3 (firearm) and 0.2 (piercing) needed for a small biter |
| `turret_magazines` | 10 | E | `turret_magazines` of the executor's config |
| `flame_dps` | 200 - 600 | ? | no measurement; the fluid used per second of fire is the prototype's consumption per shot |
| `raid_dps` | 1.5 - 2.5 | M | the first minutes of the undefended games: 6 - 10 health per second and small biter |
| `raid_cap` | 20 - 65 /s | M | undefended: 25 - 78 machines per five minutes whatever the size of the group; controlled waves of 5 to 160 small, medium or big biters: 4 - 22 machines in three minutes |
| `raid_group` | 80 - 160 | M | mean group of the long games: 29 - 36 small biters; losses grew with the number of groups, not of units |
| `raid_seconds` | 1800 - 3600 s | M | attackers that nothing shoots do not leave.  First fitted as 300 - 600 s to "a group stopped after 10 - 20 minutes" in the undefended games - but there it stopped because the factory was dead.  The real games of the first learned policy (27 Nov: 200 - 900 machines, 0 - 14 turrets without magazines, 60 - 400 repair packs) lost 190 - 440 machines to the first attack and went on losing them for hours |
| `fight_dps` | 0.4 - 0.8 | M | controlled waves that were killed: health destroyed / (pollution worth x seconds alive) = 0.3 - 0.55 for small, medium and big biters alike; raised because turret losses during a step do not weaken the fire of that step |
| `turret_target` | 0.4 - 0.7 | M | share of that damage taken by turrets: about half, very variable |
| `machine_hp` | 220 - 300 | G | mean health of what died (stone furnace 200, assembling machine 300 - 350, lab 150, drill 300); turrets use `spec.gd.threat` |
| `repair_hp` | 600 | G | repair pack: durability 300 x speed 2 (what the executor uses) |
| `repair_share` | 0.6 - 0.95 | ? | upper bound of the share of damage that repairs undo (a handful of attackers); no direct measurement (`scripts/real_threat.py --repair`) |
| `repair_rate` | 120 /s | E | the executor's `repair_hp_per_s`: health restored per second to one damaged building |
| `chew_dps` | 2 - 5 | G | damage per second and pollution worth of the group at a building: a small biter deals 7 per 0.35 s and costs 4 pollution (5), a medium one 15 per 0.35 s for 20 (2.1).  Repairs undo `min(repair_share, repair_rate / (chew_dps x group))` of the damage, the group being at most `raid_group`: full effect against five small biters, a quarter against thirty.  Added on 27 Nov after the same real games: with unbounded repairs a policy had learned to hold its factory with repair packs instead of magazines, which works only in the simulator |
| `victim_idle` | 0.05 - 0.25 | M | weight of an idle machine as a victim relative to one at work; machines at work weigh 1 + pollution per minute / 6 (the weights of the executor's turret placement).  Added on 27 Nov: with victims drawn in proportion to machine counts, a policy had learned to keep hundreds of idle copper and coal drills (up to 519 of one kind, 1 - 5 at work) that took the hits in the simulator; in the real game the attackers ate the iron drills, which were at work, and four of five surviving factories ended with 0 - 8 iron drills and no iron |
| `victim_outpost` | 0.1 - 0.3 | M | undefended: drills were 2 - 6 % of the losses and a quarter of the machines.  With turrets the district is covered (`1 - cover`) and drills become the main victims, as measured (209 - 505 of 322 - 751) |

What the replay of the three undefended games gives with the midpoints (`advance` driven by the
measured emission): evolution within 1e-5 of the measured values at every sample (0.0110 /
0.0269 / 0.0814 for seed 200); first attack group at 1.17 h (measured 1.27 h) on seed 202, none on
seed 200 in the first round and on seed 204 before 1.9 h (measured 1.14 h and 1.03 h: both games
were within 3 % of the threshold, and on seed 200 a settler party had just founded a nest at 145
tiles); with `map_absorb` 330 the groups set off at 1.05, 0.94 and 0.94 h.  The controlled waves
of small biters (`turret_cover` etc. at their midpoints): all attackers killed with 8, 24 or 60
turrets as measured (except the last wave against 8 turrets, which overran them), magazines
2 / 4 / 8 / 16 / 40 / 81 for 5 ... 160 biters against 8 turrets (measured 1 / 2 / 5 / 11 / 41 / 72),
machines lost 0 / 2 / 9 / 15 / 18 / 41 where 0 / 0 / 0 / 1 / 8 / 22 were measured, 0 - 12 against 24 and
60 turrets for up to 80 biters (measured 0 - 7); undefended 18 - 32 machines in three minutes where
the controlled waves destroyed 4 - 16 (the natural games: 15 - 47).

### 12.2 Not modelled

Unit types differ only in bullets per kill (their damage per pollution worth was the same within
a factor of two); spitters' range, worms and nests as targets, artillery, walls; poles and chests
destroyed with the machines (0.15 - 0.4 poles per machine lost in the game, re-bought by the
executor); items inside destroyed machines; builds refused because enemies stand on the site; the
position of turrets (the executor's guard posts) beyond `cover`; several attack groups per wave
period (the strength is right, the timing is coarser); fluid kept inside flamethrower turrets.
Turret deaths take effect at the end of a step, so one long step against a huge group
overstates the turrets' fire.  A drill slot that is freed gives the next drill a full slot's
worth of reach again (the ore in the ground still bounds what can be mined).

### 12.3 Tests and cost

`tests/test_sim.py` (section "enemies", 16 tests): peaceful fingerprint; defence spec with
enemies off or out of reach plays the same game, same maps; pollution of assemblers, boilers, idle
drain, burner machines, pumpjacks, brown-out against the tables; evolution against the formula and
the measured games; cloud, nest bank, wave timing and expansion against the closed forms; unit mix
and bullets per kill against an independent evaluation of the game data; an undefended factory
dies at the analytic rate, slots are freed, the survivors produce at their rate; armed turrets
hold and use magazines in proportion to kills; unarmed turrets change nothing; loading, upgrading
and losing magazines; piercing rounds and damage / speed research in a fight the turrets cannot
finish; repair packs; silo and drill losses; parameters by name and their ranges; two fuzz runs
with an attack group every minute (and one on cuda).  The opt-in fields of 12.5 have four more: the steep cover law and its half
point; `intake_scale` off by default, and a factor of exactly 1 playing the default game bit for bit; refused with `nests` on and
outside its domain; drawn log-uniform in its range at every episode, from its own stream.

Cost: the always-on part is about 40 small tensor operations per step, the fight about 120 more on
the envs that have attackers.  Measured on 27 Nov with a PPO run sharing the GPU (`sim.step` +
`sim.raw`, defence spec, mid-game states, two repetitions): cuda, 4096 envs: 324 - 368 k env-steps
per second with enemies off, 288 - 400 k with enemies on and nobody attacking (inside the noise),
238 - 335 k with attackers in 92 % of the envs (10 - 36 % more time per step); cpu, 1024 envs:
111 - 114 k, 88 - 101 k and 78 - 85 k.  The peaceful spec runs the same code as before.

### 12.5 Opt-in: a saturating cover and an attack intensity per map (`cover_hill`, `intake_scale`)

Measured against the 8 real B1-on biter games of #62 step 2 (scripted strategist with its own defence, `--defence --enemies`, maps
100-800), with simulator games on maps matched to them (drill slots, ore, oil wells, oil depletion).  The real factories either hold
(5 of 8: built machines never below 75 % of their running peak) or are wiped out (3 of 8: from 75 % to 25 % within 1 h, here 0.10 -
0.51 h).  The default model wears them down instead (below 75 % of the peak, but not wiped out within the hour), in 19 of 32 games
after the flame-time fix (PR #78; 30 of 32 before it).  Two `SimConfig` fields, both off by default; off, the default game is unchanged bit for
bit.

* **`cover_hill`** n (default 1): `cover = a^n / (a^n + h^n)` for `a` armed turrets and the half point `h` of step 5; n = 1 is the
  share law.  Under the share law a constant share of every attack stays loose however many turrets are armed: replaying the fights
  of the 5 real holding factories through `_fight`, the model loses 1.2 - 7.4 times their real rate of machines.  Fit by that replay
  (16 parameter draws, medians over the 5 maps): n = 1 / 2 / 3 / 4 / 6 give a loss-rate ratio model / real of 4.62 / 2.18 / 1.42 /
  1.30 / 1.21 and kills per machine lost of 15 / 30 / 49 / 54 / 58 (real 57).  Chosen n = 4: from there on the loose attackers do
  almost nothing (0.04 of the real rate without the fight damage), and it agrees with 12.1's controlled waves, where 8 turrets at 85
  machines intercepted every small wave (a / h 1.6 - 3.1: cover 0.86 - 0.99 under n = 4, 0.61 - 0.76 under the share law).
* **`intake_scale`** (lo, hi) (default None): a factor on `nest_share` per episode, drawn log-uniform in [lo, hi] from a random
  stream of its own (the threat draws keep their layout; the geometric midpoint without randomisation), kept per env in
  `ThreatModel.intake`; a single number is a fixed factor.  Refused with `SimConfig.nests` on (the opt-in nest model, #66, not yet on `master`), which owns the intake.
  The real attack intensity is a property of the map: kills per 1000 pollution emitted, up to the onset or the end, run from 11.9
  to 92.9 over the 8 games (median 30.6, p90 / p10 4.96), in the same order in all four real arms; the threat ranges alone give
  2.7x.  Fit by replaying the 8 real games' emission through the model (32 draws per map, n = 4), against three criteria fixed
  before the fit: p90 / p10 at least 4, at least 7 of the 8 real values inside the model's 5 - 95 % band, median within 0.5 - 2x
  real.  (0.5, 3.5): median 29.4, p90 / p10 5.14, 7 of 8 inside (band 10.1 - 82.9); on a second replay seed 34.2, 5.76, 7 of 8.

**Correction (2026-12-14).**  Both fits above used a replay that stepped at a fixed 10 s and copied the real trace's magazine stock,
which left newly built turrets without ammunition.  On simulator games with known losses it gave a median 1.41x those losses
(0.75 - 9.02).  A step per decision with the model's own ammunition stock gives 1.06x (1.00 - 1.26).  So n = 4 and (0.5, 3.5) are
fitted against inflated losses.  A refit with the corrected replay, on 40 real games (these 8, and 16 default and 16 Rail World games
of the map-presets test), found no (n, range) that reproduces the onset of the decline.  Its fallback, n = 2 with (0.25, 0.77), never
declines in the matched games (32 hold, 0 wiped out; 30 machines lost per hour against 66 - 263).  V1 declines too early out of
sample: onset 3.47 / 3.40 / 0.75 h against 4.51 / 4.81 / 3.76 h on 16 new maps per group (default / Rail World / Death World).  The
values above are kept as the better of the two, labelled as fitted on that replay; a per-map term in the attack model is a separate
item.

**Games (2026-12-13).**  V1 = `cover_hill` 4 + `intake_scale` (0.5, 3.5) against B0 = the default model after the flame-time fix, on
the 8 matched maps x 4 simulator seeds, scripted strategist, `--defence`, 14 h cap; criteria fixed before any of these games:

| | real B1 on (8) | B0 (32) | V1 (32) | criterion |
|---|---|---|---|---|
| hold / wiped out / worn down | 5 / 3 / 0 | 13 / 0 / 19 | 19 / 11 / 2 | at most 4 worn down; 4 - 22 wiped out |
| wipe-out, 75 % to 25 %, median | 0.20 h | | 0.06 h | at most 0.5 h |
| machines lost per hour, first loss to the onset or the end | 131 | 155 | 144 | 66 - 263 |
| machines lost by 3 h | 12.5 (3 - 368) | 136 | 66 | inside 3 - 368 |
| kills per machine lost, median over games | 39.8 | 20.7 | 38.2 | |
| launched | 5 | 32 | 21 | 10 - 28 |
| launch minus real, maps where both launch | | -0.78 h | -0.80 h | within 0.5 h |
| cumulative emission at the launch / real | | 0.91 | 0.92 | 0.85 - 1.15 |

Counts over all games; losses and launch times per map the median over its seeds, then the median over maps.  In V1 the class follows the drawn factor, not the map (held 0.53 -
2.75, wiped out 1.18 - 3.49, worn down 1.45 and 1.65).  The B2 games' policy (`sim_defence_v7`, real B2 on: 7 hold, 1 wiped out)
on the same maps and seeds, 20 000 decisions: worn down 0 of 32 (B0) and 1 of 32 (V1).

**Status.**  V1 meets every criterion on the attack: worn down, wiped out, machines lost, the B2 policy's games and the emission
at the launch.  It fails the launch time, so the calibration is not complete and V1 stays opt-in.  The launch time fails by the same
-0.8 h with either model, so it is not the attack model's: the simulator's factory is about 7 % (0.37 h) early without biters too
(default-game calibration on matched maps, summarised on #64), and the rest comes under attack; open.  Separately, the B2 policy
launches 31 - 32 of 32 simulator games at about 5 - 6 h, against 2 of 8 real games at 9.4 - 9.5 h: a gap of the policy, open.

## 13. The strategist's defence policy

`ScriptedStrategist` on a defence spec (`ScriptedConfig.defend`, default on; off = the peaceful
policy, which the measurements of docs/EXECUTOR.md section 11 used).  On the peaceful spec nothing
changes.  Table-driven additions:

* **Research.**  The gun-turret technology, `military` and `repair-pack` come first; `military-2`
  and the first damage / shooting-speed upgrades from evolution `upgrade_evolution` (0.05), the
  second ones from `upgrade2_evolution` (0.10).  Technologies that need military science packs,
  that pack and the wall are never researched.
* **Turrets wanted** = `turrets_min + turrets_per_machine x machines + turrets_per_attack x (kills +
  losses per minute, remembered over ten minutes)`, at most `turrets_max`, once `turrets_after`
  machines stand.  Missing turrets, magazines up to `ammo_stock` in the stockpile (firearm; piercing
  rounds from evolution `piercing_evolution`) and repair packs up to `repair_stock` enter the
  production plan as fixed demands, so the planner builds their assembling machines and the
  plates they need.  The first `turrets_by_hand` turrets and `magazines_by_hand` magazines are
  crafted by hand.  A turret in stock is placed before anything else except research and fuel.

Evaluation in the simulator (27 Nov, attack model as described above, randomised maps and attack
parameters, seeds 100 - 115, limit 9 game hours, the same maps in every row):

| | launched | game hours of the launch (min / median / max) | decisions (median) | machines lost (median, range) | enemies killed | turrets built (standing at the end) | magazines used | repair packs used |
|---|---|---|---|---|---|---|---|---|
| enemies, defending | 15 of 16 | 4.73 / 5.34 / 7.44 | 4596 | 791 (326 - 2685) | 15 416 | 336 (138) | 15 735 | 1 599 |
| no enemies, same policy | 16 of 16 | 4.53 / 4.82 / 5.49 | 3230 | 0 | 0 | 117 (117) | 0 | 0 |
| enemies, `defend=False` | 0 of 16 | - | 4942 | 1671 (343 - 2485) | 0 | 0 | 450 (science) | 0 |

On the median map (`scripts/sim_scripted.py --defence --deterministic --seeds 1`): launch after
4:55:49 and 4700 decisions (4:06 without the defence spec), 888 machines lost, 13 060 enemies
killed, 455 turrets built, 16 858 magazines and 1 613 repair packs used, evolution 0.37 at the end.
The policy does not know whether a map has enemies, so it builds its turrets on peaceful maps too
(0.3 game hours slower than the peaceful policy on the peaceful spec).

**History of the attack model** (a PPO run on the defence spec was started at 05:25 on 27 Nov on
the version of 00:56).  Changed afterwards, all fitted to the turret measurements that arrived
then: 05:29 `cover` became `armed / (armed + turret_cover (machines/100)^cover_exponent)` with
`turret_cover` 3 - 6 and exponent 1 (before: `1 - exp(-armed / scale)`, 4 - 10, exponent 0.5);
loose attackers' damage capped by `raid_cap`; attackers under fire deal `fight_dps`, split by
`turret_target` between turrets and machines (before: `raid_dps`, all on the turrets); district
machines weigh `1 - cover` as victims; `engage_seconds` 20 - 60 (30 - 120), `ammo_overkill` 1 - 1.8
(1 - 1.5).  05:44 the cap became per attack group (`raid_group` 80 - 160), `raid_cap` 20 - 65.
08:10 on 27 Nov, after the first learned policy had played eight real games with enemies (one
launch, four factories lost to the first attack): `raid_seconds` 1800 - 3600 (300 - 600) and repairs
bounded by `repair_rate` / `chew_dps` (before: `repair_share` of any damage).  On this model the
scripted strategist's defence launches in 7 of 8 simulated games (seeds 0 - 7; median 6.8 h, 2316
machines lost, 759 turrets built) where the table above, from the earlier model, has 15 of 16 at
5.3 h with 791 machines lost.
08:55 on 27 Nov, after 16 more real games of learned policies: victims weighted by work and
pollution (`victim_idle`), and attack onsets from `map_absorb` 120 - 420 and `cloud_seconds` 300 - 800.
The scripted strategist's defence then launches in 6 of 8 simulated games (seeds 0 - 7, median 7.7 h,
2305 machines lost, 956 turrets built).

## 14. Builder jobs with measured durations (`FactorySim(duration_table=...)`)

Slices M and M2 of wave 2 (`docs/SCRIPTED_EXECUTOR.md` sections 6 and 8).  **Off unless the spec says so: `MacroSpec(builder_jobs=True)`
and a table, one the other's condition** (the constructor refuses a table without the setting and the setting without a table, and
refuses `remove=True` and `bill=True` without the setting: REMOVE and the bill of a BUILD are played as jobs of the builder, never
without; since slice O `MacroSpec` refuses those two itself, so the simulator's own check is a second guard).  Without them nothing of this section exists (no tensor, no draw, no branch taken) and the simulator plays sections 1 to 13 bit
for bit (14.6).  With them a BUILD stops being a flat 120 ticks and becomes a *job* of the one builder, and the settings of slice N
(`docs/MACRO_SPEC.md` section 10) are played: the bill of a BUILD is the codec's plan (14.13), REMOVE pays its share of the bill (14.4),
CONNECT has a route and a run of pieces drawn from data (14.12), `RawObs.pending_job` names the job on the builder, and a job
completes inside the step in which it comes due (14.1).  Status of the numbers: **[designed]**.  The shipped table is a prior whose every
number is a guess with its source named (14.2); no real job log exists yet, so nothing here is calibrated.  Results under it are results
under the simulator's job model, not measurements of the executor.

### 14.1 The job and its clock

`FactorySim(spec, n, device, cfg, seed, codec, duration_table=table)`.  `DurationTable.load()` is the shipped prior,
`DurationTable.load(path)` a fitted table (14.2).  A variant spec without a table plays the flat `DUR_BUILD` and says so:
`job_meta()["flat_build_time"]` is true.

* **Start** (`_start_jobs`, in `_apply_actions`).  A BUILD that passes the simulator's own recheck of the mask (the default clauses, or
  under `bill` the codec's plan, plus "the builder is idle": the sim's side of the codec's builder-busy clause) takes its bill from the
  stock at once (without `bill`: the machine's item, a chest for a drill, the poles of the line; under `bill`: 14.13), draws its job
  from the bound table (below) and fills the one pending slot.  A BUILD while the slot is full changes nothing, takes the step's
  time, and is counted in `invalid_count`.  So does a MINE: hand mining is the character's work, the codec masks it while the builder
  is busy (`builder_busy > 0`), and the simulator's recheck refuses it the same way (it did not before slice D2).
* **The step** lasts the action's own `spec.action_durations` entry: `DUR_ISSUE` = 30 ticks under `builder_jobs`.  It is the
  *issue time*; the job runs beside the strategist.  A job drawn shorter than that is over inside its own step.
* **Completion inside the step** (slice M2; `_plan_completion` at the start of the step, `_job_edge` at the sub-step boundary,
  `_complete_jobs` at the end).  A job comes due at `pend_due`; it completes at the first *sub-step boundary* at or after it
  (`cb = ceil((pend_due - tick) / h)` with `h` = `substep_seconds` x 60 = 300 ticks), at most one sub-step (5 s) late, and a machine that
  was placed there works for the rest of the step.  Before slice M2 it appeared at the end of the step: the output of up to one action's
  duration (3600 ticks of a WAIT_LONG) was lost.  How it is done without a Python branch on the batch: one env has one pending job, started
  at the start of the step or before, so at most one job completes inside a step.  `_plan_completion` (end of `_prepare`, full batch, a
  few gathers) finds the boundary `cb` of every env (the sub-step count after which the job is done; `n_max` = never; a job whose
  boundary is the end of the step, `cb >= nsub`, is done by `_complete_jobs` as before), resolves the outcome of the job (`_job_resolve`:
  success, standing machine, whose bill goes back, the ore of its slot) from the state that cannot change inside the step, and writes
  into extra columns of `C` the *packet*: `JB` (the boundary), the stock effects, the ore effect and its pool column, and `C2`, the whole
  block of the step's constants for the machine counts after the job (`_fill_constants`, the same function that fills `C`).
  Every sub-step then calls `_job_edge` first: the envs with `JB == i` receive the packet's stock and ore effects, and every env whose
  `JB <= i` reads `C2` instead of `C`.  This is stateless in the sub-step index, so the gathered sub-batch of long actions
  (`compact_fraction`) needs no extra bookkeeping (a test runs both schemes and compares the states).  `_complete_jobs` at the end then
  does for every finished job the rest (machine counts, `electrified`, `connected`, skill record) and the stock / ore effects only for
  jobs that did not complete inside the step (`~_mid`).  The cost is one `torch.where` over `[n, WC]` and a gather and a scatter on
  `[n]` per sub-step, and one more `_fill_constants` per step (14.8); no host synchronisation.  `FactorySim.working` reads the labs from
  the constants of the LAST sub-step (`C2` where the job completed inside the step): the first lab of a base that appears at a boundary
  works for the rest of the step, and `working` used to report 0 labs for it (slice D2).
* **Observed** as `RawObs.builder_busy` = `max(pend_due - tick, 0)` in seconds (zero when no job), `RawObs.skill_record` (below) and
  `RawObs.pending_job` (14.4).  All are zero / not reported in every other simulator, as in wave 1.

Pending-job tensors (all `[B]` unless noted, allocated only with `builder_jobs`): `pend_active`, `pend_cls` (0 build, 1 connect, 2 remove,
3 housekeeping), `pend_aid` (the action id that started the job), `pend_row` (row of the bound table), `pend_k` (kind), `pend_start`,
`pend_due` (absolute ticks), `pend_ok` (the success draw, made at the start), `pend_plc`, `pend_items [B, I]` (build and connect: what the
job took, back to the stock on a failure; remove: the refund paid on success), `pend_gain [B, I]` (build and connect: the surplus of the
hand crafts of the plan, added on a success).
Counters: `hk_backlog_ticks` (14.3), `occ_ticks` (builder time committed to jobs), `hk_ticks` (of it housekeeping), `connected`, `borrowed_draws`.
`builder_busy_share()` = `occ_ticks / tick`, clipped to 1 (a job's ticks count when it starts).

**Draws.**  A separate CPU generator, `Generator().manual_seed(seed ^ 0x6A6F62)`, so the maps' stream (`_gen`) is not shifted.  Every
step draws `torch.rand(B, 6)` for every env whether or not it builds: column 0 is the duration, column 1 the success.  Columns 2 to 5
(once the housekeeping arrival, its kind, its start and its duration) are still drawn, so that the stream keeps its length, and no longer
read: housekeeping takes its own numbers from the same generator after them (`torch.poisson` for the number of arrivals, `torch.rand(B, 16)`
for the class and the length of each, 14.3).  The generator is shared by the batch and `torch.poisson` (14.3) takes a number of
values from it that depends on the machine counts, so what an env draws at a step depends on the earlier steps AND on the machines of the
other envs (checked: env 0's draws from the third step on differ when env 1 has 400 furnaces instead of 5).  The same seed and the same
actions repeat exactly; a draw is not a function of (step, env) alone (the first review of slice D2 found this section saying it was).  `reset` draws `[n, 2]`
for the two `SimConfig` scales below (nothing with `randomize=False`: the midpoint).  The tests replay this stream and check the
sampled durations against the table's quantile function (within one tick: the interpolation is float32).

**Bound table.**  `BoundDurations(table, spec, device)` resolves the table against the spec once: a row per spec kind (the kind's own
row, else `role:<its role>`, else the pooled `*`) followed by the rows `connect`, `remove`, `haul`, `refuel`, `rebuild` (a missing
class row stands in as the pooled one and is listed in `report`; a missing housekeeping rate means none is drawn).  `bucket` =
`torch.bucketize(machines.sum(1), edges, right=True)` (the number of edges at or below the machine count, all kinds together, as
`machines_at_start` of the log).  Duration = `quantile_at(ticks_q[row, bucket], u0) * job_time_scale`, rounded, at least 1 tick:
linear interpolation between the 33 knots at `u0 x 32` (a gather and a lerp).  Success = `u1 < p_success[row, bucket] x
job_success_scale`.  A bucket borrows each quantity on the count behind THAT quantity: three populations, the table is in 14.2 ("Three populations").  `borrowed_draws`
counts the draws that used a borrowed quantity, `report["borrowed"]` the (row, bucket) cells per quantity, `report["borrowed_buckets"]` their union.
What a class row says about itself is its own even where its durations are borrowed from the pooled row: a housekeeping row with 21 jobs
and a measured rate of 5 per machine-hour draws at rate 5 (it drew none, the pooled row having no rate), a `remove` row with 21 jobs and
`return_share` 0.5 pays half (it paid all).  The `items_mean` of the pooled BUILD row is never used for a job class that has no usable
row of its own: its bills are no run of belts (`connect` falls back to the drawn route, 14.12).  Every row is validated when the table
is read AND when it is bound (`Row.validate`, `DurationTable.validate`): finite numbers, `return_share` in [0, 1] (above 1 a remove would
mint items), `rate_per_machine_hour` >= 0 (a negative rate crashed the first step's Poisson draw), `p_success` and `p_partial` in [0, 1] and their sum
at most 1 (a job that connected did not end partial), every quantile function of the shape `[buckets, 33]`, non-decreasing and (but `eta_q`) >= 0,
a duration of a quantile function at most `MAX_TICKS` = 10^9 ticks (193 days of game time; the simulator rounds a float32 to int64 and from 9.2e18 on
that conversion wraps to the smallest integer, which `clamp(min=1)` turned into a job of ONE tick: refused, issue 24 D8), `n_jobs`, `n_ticks` and
`n_timeout` of the shape `[buckets]` and >= 0 with `n_ticks <= n_jobs`; `bucket_edges` a list of finite numbers, strictly ascending (a scalar, a string
or a nested list is a `DurationError`, not a `TypeError`), `min_jobs` a whole number >= 1 (0 would call every empty bucket populated); every row named
for the pooled row, a job class, or a kind or `role:<role>` of the GAME DATA (a typo is refused; a row for a kind this spec's variant lacks, such as the
turret builds of a defence game bound to the default spec, is accepted, never read, and listed in `report["unused_rows"]`).
A NaN passed every `< 0` / `> 1` test before.

### 14.2 The table: data with a hash

`factorio_rl/sim/durations.py`; file format `factorio-durations/2` (a file of `factorio-durations/1` is read with its old meaning, see **Timeouts cost
what they cost** below; the shipped prior stays format 1, so its hash `812b17de7b3c` and its bound arrays do not change) (JSON, `hash` = the first 12 hex digits of the sha256 of the
canonical JSON without the key; a file edited by hand fails to load).  Header: where it came from (`jobs_hash`, executor commit,
executor parameters, piece table, job count); `label` is `prior` or `measured` and is printed with the hash.  Per row and bucket:
`ticks_q` (33 knots, minimum to maximum), `p_success` (share of jobs that ended `connected`), `placements_mean`, `items_mean` per item,
`n_jobs`, an optional `eta_q` (carried for the evaluation, not drawn); per row `rate_per_machine_hour` (housekeeping only; `null`
until the exposure is known) and `return_share` (`remove` only).  `bucket_edges` are quantiles of the `machines_at_start` of the jobs that FINISHED, plus at most two edges above them for the region where jobs time
out (the lowest machine count of a timeout above every finished job, and the median of those).  Edges over every job let timeouts at large machine
counts crowd the duration buckets out (first version of this fix); the check, 600 jobs, finished at 1 to 49 machines, timeouts at 100 to 300, 6 buckets,
seeded (`tests/test_durations_table.py`), counting the buckets that hold a finished job:

| share of timeouts | edges over every job | edges of the finished jobs + at most two above |
|---|---|---|
| 20 % | 5 of 6 | 6 (of 8: the two above hold only timeouts) |
| 50 % | 4 of 6 | 6 (of 8) |
| 80 % | 2 of 6 | 6 (of 8) |

**Statuses in the fit.**  A job that `timeout`s has no placements or items; it is counted in `n_timeout`, it counts against `p_success` and
`p_partial` (it did not connect: a row that mostly times out is not reliable), it is an arrival of a housekeeping rate, and (format 2) it is a
FAILURE of the ticks its record says (the cap of the game that logged it, not a number of this code): see **Timeouts cost what they cost**.  Jobs that ended `connected` give `ticks_q`; the others (`partial`, `failed`,
`entity_destroyed`, `character_died`) give `ticks_q_fail`, because a failed job is not a short successful one; a job draws from the failed
quantiles when its success draw fails.  `p_success` = connected / (all jobs of the bucket, the timed-out ones too).  `n_jobs` counts the
jobs that did not time out, `n_ticks` those that connected (behind `ticks_q`; `n_jobs - n_ticks` are behind `ticks_q_fail`).  A bucket with no job of
one population has no measured quantile function of it: its knots are zeros (never read: the counts say so, and a table fitted before this rule that
held the failed jobs' ticks in `ticks_q` where none connected is read as having no success durations there).  A kind or class whose jobs ALL timed out has
a row: `p_success` 0 with `n_timeout` its jobs (it used to have none and bind the pool's rate, 1.0 where 0.0 was measured; the pooled row still needs one
finished build).  In the `connect` row `items_mean` is the mean pieces of the runs of the
item's own target class that use it (a record names no target, so the class is read from what the run spent: a run that spent belts is
a belt run, one that spent pipes a pipe run, one that spent only poles a power run): 180 belt runs that put up 2 poles and 20 power runs
of 12 fit 12 poles for a power run (the mean over the runs that spend poles was 3), and a bucket without a power run has 0 poles, so the
simulator draws that run (14.12).  A run that did not connect is never classed as a power run: a belt run that failed after putting up its poles
looks like one and would pull the pole count down, and a failed or partial run spent a part of its pieces: the pieces of EVERY class (belts, pipes, poles)
come from connected runs alone.  The proper fix is for the `logi-job`
record of a `connect` job to carry its target (a `target` field: the CONNECT target name, an item or `power`, as `MacroSpec.connect_items`
names it; `trace.py`, the mod and `fit_table` would read it); until then the class is inferred from the bill.  `partial` is kept as `p_partial` and the simulator counts it as not
connected (its bill returns); a partial machine is not modelled.  (The cap as a failed duration was left out in
format 1 for the reason that it makes the top knot of the failure durations the cap; format 2 puts it in, because leaving it out made a timed-out job
cost the simulator a fraction of what it cost the game, see below.)  In the `connect` row `items_mean[item]` is
the mean over the runs that USE the item (180 belt runs and 20 pipe runs of 20 pipes fit `pipe = 20`; the mean over all 200 jobs was 2).

**Three populations (issue 24).**  Every quantity of a bucket stands on the count of the jobs that produced it, needs `min_jobs` of that count,
and borrows on that count alone.  A bucket of 100 jobs of which 3 connected has 100 jobs behind its success rate, 3 behind its success durations and
97 behind its failure durations; a bucket of timeouts alone has a rate (0) and nothing else.  "The row" is the row of the kind or class, "the pool" the
pooled `*` row of the builds (never for the items of a class row: the bills of builds are no run).

| quantity | stands on (per bucket) | borrows from |
|---|---|---|
| `p_success`, `p_partial` | every job: `n_jobs + n_timeout` (the POOLED row for other kinds: only where `min_jobs` finished jobs `n_jobs` stand behind it, so one kind's timeouts set no pooled rate) | the nearest bucket of the row with `min_jobs` of it (the lower on a tie); else the row's own jobs of ALL its buckets summed, if they number `min_jobs` (rate, success durations, placements and items alike: 80 removes over three buckets of 27 bind their own 0.96, not the pooled BUILD row's 0.7); else the pool's |
| success durations `ticks_q` | the jobs that connected: `n_ticks` | the nearest bucket of the row with `min_jobs` that CONNECTED, else the row's connected jobs of all its buckets (mixed), if they number `min_jobs`, else the pool's; never a failure duration |
| failure durations `ticks_q_fail` | the jobs that ended without connecting and did not time out: `n_jobs - n_ticks`; stands on whatever failures it has (a bucket with `min_fail`, default 5, in the file's header, is counted as its own; thinner ones as borrowed), not on `min_jobs` | see the tier list below |
| placements `placements_mean`, items `items_mean` | the jobs that ended: `n_jobs` (a timeout has none) | as the rate; a class row without such a bucket has no items (the simulator then draws the run, 14.12) |
| `rate_per_machine_hour`, `return_share` | the row itself | never |

**The failure durations, tier by tier** (issue 41, `BoundDurations._failq`; a failure is rare in a row that mostly succeeds, so it has a smaller floor `min_fail` than `min_jobs`; 5, chosen by measurement: with 8 a log of 5 failures per bucket that grow x1, x3, x9 over three buckets bound 3.5 to 4.6 times the mean of the first bucket, with 5 it binds 0.8 to 1.1).  A bucket of a kind or class row reads, in this order, the first that exists:
1. its OWN failures, if it has any (the seventh review, 7-D1: with (4, 4, 5) failures growing x1, x3, x9 the previous rung 2 gave the first two buckets the fifth's, 8.1 to 9.8 and 2.7 to 3.3 of their law in the simulator; a bucket with 1 to `min_fail - 1` failures is counted as borrowed, because it is thin, and nothing else is);
2. no failure here: the nearest bucket of the same row with at least `min_fail` failures, else with any (nothing is drawn from this bucket's failures where `p_success` is 1);
3. the pooled row's nearest bucket with at least `min_fail`, for a row with NO failure of its own that can still fail (a hand-built table: a fitted row with `p_success` below 1 has failures or timeouts); the cell is counted as borrowed (`borrowed` marks every cell that reads another bucket of its row, the row's jobs summed or the pool; tier 1 with `min_fail` or more is not borrowed);
4. the success durations that the success rule picked (counted as borrowed), where there is no failure anywhere.
(The tier "the nearest own bucket with `min_jobs`" of the first version of this fix could not happen for a kind row, and the order was wrong: a pool of 3000-tick failures made a kind with 400 removes bind 1.4 to 2.5 times its own mean.)  Blending a thin bucket's own failures with the row's mixture, the pool's nearest bucket or the nearest bucket with `min_fail`, weight `n / min_fail`, was measured against the bucket's own alone (5 seeds, simulator in the loop, failure mean over the law, lowest to highest bucket of the lowest to highest seed): for failures x1, x3, x9 with (4, 4, 5) the own alone gives 0.84-1.05 / 0.82-1.38 / 0.90-1.09, the row's mixture 1.48-1.76 / 0.94-1.42, the pool's 0.91-1.07 / 0.73-1.19 (by luck: the pool's law is close to the first bucket's; the third bucket's law is 9x: 0.51-0.69 for (1,0,3)), the nearest bucket with `min_fail` 2.16-2.92 / 1.21-1.65; for the same law in every bucket with (3, 3, 3) the own alone scatters 0.74-1.09 / 0.92-1.46 / 0.65-1.17 and the best blend 0.84-1.12 / 1.01-1.33 / 0.84-1.19.  The blends buy a little variance on the same law and cost a bias on any other, so the bucket's own failures stand alone.  The pooled row itself has tiers 1, 2 and 4 (its own, nearest, success durations).  A small log: a bucket with any failure stands on them; only a row with no failure at all that can fail borrows from the pool.  Measured with the simulator in the loop (`FactorySim.step` starting the jobs, mean `pend_due` over the log's mean, 5 seeds; `tests/test_durations_table.py::test_f1_*` pin the order and the mixture): mean ticks over the log's, lowest to highest across the 5 seeds (removes: 3 buckets, 5 % fail at 450 ticks next to a pool whose failures take 3000 / 9000), `acbae1d` / master `e995dd6` / `a1309c5` (the first review fixes) / this fix:

| case | `acbae1d` | `e995dd6` | `a1309c5` | fix |
|---|---|---|---|---|
| 400 removes, pool 3000 / 9000 | 0.98-1.02 | 1.23-1.53 / 1.76-2.72 | 0.98-1.02 | 0.98-1.02 |
| 120 removes (4 to 6 failures in all), pool 3000 / 9000 | 0.96-1.02 | 1.13-1.70 / 1.40-3.23 | 0.96-1.13 / 0.96-1.40 | 0.96-1.02 |
| 80 removes (about 4 failures), pool 3000 / 9000 | 0.95-1.01 | 0.95-1.79 / 0.95-3.53 | 0.95-1.49 / 0.95-2.64 | 0.95-1.01 |
| failures x1, x3, x9 over 3 buckets, 20 each (per bucket) | 0.90-0.99 / 0.89-1.02 / 0.93-1.08 | 1.11-1.17 / 0.42 / 0.17-0.19 | same as acbae1d | same as acbae1d |
| the same, 5 each | 0.83-1.02 / 0.80-1.11 / 0.73-1.05 | 1.08-1.21 / 0.38-0.40 / 0.13-0.16 | same as acbae1d | same as acbae1d |

(`acbae1d` and the fix agree because both bind a bucket's own failures when it has enough of them.)

The seventh review's cases, simulator in the loop (5 seeds; failure mean over the law, lowest to highest seed, per bucket; removes: mean ticks over the law and success rate over the law), `5d6a5d2` (the table above's "fix") against `e995dd6` and the rules 3 of this branch.  Failures x1, x3, x9 over three buckets:

| failures per bucket | `e995dd6` | `5d6a5d2` | rules 3 |
|---|---|---|---|
| (4, 4, 5) | 1.08-1.22 / 0.37-0.40 / 0.12-0.16 | 8.05-9.76 / 2.68-3.25 / 0.90-1.09 | 0.84-1.05 / 0.82-1.38 / 0.90-1.09 |
| (5, 5, 5) | 1.08-1.21 / 0.38-0.40 / 0.13-0.16 | 0.83-1.02 / 0.80-1.11 / 0.73-1.05 | same |
| (20, 20, 20) | 1.11-1.17 / 0.42 / 0.17-0.19 | 0.90-0.99 / 0.89-1.02 / 0.93-1.08 | same |
| (1, 0, 3) | 1.00-1.23 / none / 0.12-0.16 | 5.08-7.66 / none / 0.59-0.80 | 0.67-1.15 / none / 0.77-1.05 |
| flat law, (3, 3, 3) | 1.07-1.22 / 1.09-1.19 / 1.04-1.26 | 0.84-1.09 (each) | 0.74-1.09 / 0.92-1.46 / 0.65-1.17 |
| flat law, (1, 2, 4) | 1.00-1.23 / 1.08-1.21 / 1.05-1.25 | 0.98-1.11 / 0.98-1.13 / 0.98-1.12 | 0.67-1.15 / 0.80-1.12 / 0.98-1.23 |

| removes of a row under the pool's failures 3000 / 9000 | `e995dd6` | `5d6a5d2` | rules 3 |
|---|---|---|---|
| 400, ticks | 1.35-1.52 / 2.23-2.70 | 0.97-1.02 | 0.97-1.02 |
| 120, ticks | 1.32-1.37 / 2.11-2.28 | 0.96-1.01 | 0.96-1.01 |
| 80 (27, 27, 26 in three buckets), ticks | 4.71-4.85 / 10.35-10.99 | 2.16-2.33 | 0.93-1.04 |
| 80, success rate | 0.72-0.75 | 0.72-0.75 | 0.98-1.04 |

What this costs: where the law is the same in every bucket (the two flat rows) the mixture of the row's failures that `5d6a5d2` bound in a thin bucket was the better estimator (0.84-1.09 against 0.65-1.46 for three failures read alone); with a sample of three the own failures are noisy, and a neighbour that follows another law is worse (the first block of rows).  The blends measured against the own failures alone (weights `n / min_fail`; the numbers are in the paragraph above) cut the flat rows' spread and added bias to the review's cases, so the rule stays: a bucket binds what it measured.

**Binding rules.**  A table file keeps its hash whatever rules bind it, so a format 1 measured file fitted by `acbae1d` kept its meta (and its checkpoint warning) after the rules changed.  `durations.BIND_RULES` (3 for the seventh review, 2 for issue 41, 1 = `acbae1d` / `e995dd6`) is now in `DurationTable.meta()` as `binding_rules` for every table except the shipped prior (which binds as it always did and carries none), and `mismatch_warnings` / `warn_on_mismatch` warn when a saved meta and the current one differ in it ("the same table file binds some of its cells differently").  `train_macro.py` calls `warn_on_mismatch` on a resume and on `--eval-only` (`_check_job_meta`), stores `job_meta` in `run.json` and the checkpoint and keeps a `job_meta_history`, so a table fitted under rules 1 or 2 and bound under 3 warns ("trained under rules 1, now 3").

**The abort string is pinned.**  `fit_table` reads a `timeout` record as cut by the end of the game by the `fail_reason` that the mod writes (`mod/factorio_rl_bridge/scripts/macro_skill.lua`, `skill.abort()`); `tests/test_durations_table.py::test_f8_the_abort_string_of_the_mod_...` reads the Lua file and fails if its string and `durations.GAME_END_REASON` differ, so a reworded string cannot silently turn aborts into failures at the cut ticks.

**Malformed table files.**  A file that is not a table is refused with a `DurationError` and nothing else (a seeded fuzz of 400 single-field corruptions of a valid file with the hash recomputed: on `5d6a5d2` 165 of them ended in a `KeyError`, `TypeError`, `ValueError` or `AttributeError` or loaded and failed at the binding; now none does: 5 to 17 of the 400 still load and bind, each a valid number in a valid place): wrong types, ragged arrays, strings and booleans where numbers go, a header or rows that are no objects, NaN or fractional counts, a measured format 2 row without its counts, `ticks_q_fail`, `p_partial` or `timeout_ticks`.  A `timeout_ticks` under 1 tick is refused too (a timeout costs a tick at least), and so is a count (`n_jobs`, `n_ticks`, `n_timeout`, `max_kind`) above `MAX_COUNT` = 10^9 jobs (a log of that many records is some 100 GB) and a `placements_mean` or `items_mean` above `MAX_PER_JOB` = 10^6 per job (the largest planned job places some thousands): the other finite numbers are bounded by `MAX_TICKS` or by 0 to 1, so a 1e12 no longer binds.  A knot under 1 tick in a bucket that holds jobs is refused (it played a one-tick job).  A format 1 file that carries `min_fail`, `timeout_ticks` or `max_kind` is refused as relabelled: a format 2 file labelled format 1 would bind without the timeouts it charges.

**Known limits.**  (1) The end knots are mean-preserving for samples of some size, not for every sample: the trapezoid mean of the knots over the sample's, median (lowest) of 20 seeds, lognormal sigma 1.5: n = 20 0.90 (0.66), 100 0.95 (0.81), 300 0.97 (0.94), 3000 1.00 (0.99); sigma 2.0: n = 20 0.83 (0.61), 100 0.91 (0.68), 300 0.94 (0.87), 3000 0.98 (0.95); a log of 95 % short jobs (1 to 3 ticks) and 5 % long ones comes out 4 to 49 % under.  The knots are 33; a heavy tail in a small sample lives in the one end cell.  (2) The pooled rate is still dominated by the pool's largest kind where the jobs outside it stand (`max_kind`): 1000 timeouts of one kind and 30 successes of another bind a pooled success share of 0.029 to every kind without a row (30 / 1030).  (3) The Aalen-Johansen estimate cannot see past the longest game (above).

**Jobs cut by the end of the game are right-censored observations (the seventh review, 7-D3).**  `skill.abort()` records a job as `timeout` with its ticks cut where the game ended (the time it had run) and `fail_reason` "the game ended while the job was running".  Leaving such jobs out (the first version) keeps the jobs short enough to have ended and drops the long ones: length-biased.  Lognormal jobs of median 2000 ticks started uniformly over a game, 3000 jobs, simulator mean ticks over the law's (5 seeds): game of 5000 ticks 0.79-0.82 (sigma 0.5) and 0.41-0.44 (sigma 1.0); the reviewer's setting 0.52.  A cut job now enters `fit_table` as a censoring time and the duration distribution of each bucket is the **Aalen-Johansen estimator** (the Kaplan-Meier product-limit estimate of the survival, with the mass of each outcome at an event time `S(t-) * d_outcome / at_risk`): outcomes are connected, partial, other failure and timeout, so the success shares `p_success` and `p_partial`, the success durations and the failure durations are the estimated ones (a Kaplan-Meier of the duration alone would mix the outcomes' durations; a plain weighted sample would have to assume the outcome does not depend on the duration).  It is the standard estimator for competing outcomes under right-censoring and needs no model of the law; it is consistent where the time a job is cut (the game's end minus its start) does not depend on how long the job lasts, which a log of games of one length with starts spread over them satisfies.  The survival left beyond the longest observation (jobs that no game was long enough to see end) is put at that observation, shared between the outcomes as their masses so far: the estimate cannot see past the longest game, so a distribution with a heavy tail beyond it is still underestimated (sigma 1.0 in a game of 5000 ticks: 0.73-0.76).  Simulator mean ticks over the law's, 5 seeds, after the fix: game 5000 ticks 0.97-1.00 (sigma 0.5) and 0.73-0.76 (sigma 1.0); 20000 ticks 1.00-1.02 and 0.94-1.01; 100000 ticks 0.99-1.02 and 0.99-1.04; success rate 0.89-0.91 throughout (before the fix 0.79-0.82 / 0.96-0.98 / 0.99-1.00 at sigma 0.5 in the same three games).  Counts (`n_jobs`, `n_ticks`, `n_timeout`) stay the jobs that ended; the cut jobs count as arrivals of a housekeeping rate (they started); the timeout share of the failures is the raw count's (the cap point mass is not re-weighted).  `header["game_end_aborts"]` holds how many were cut and `scripts/fit_durations.py` prints it; a log of nothing else is refused.

**What the censoring fix does not remove, and what the own-bucket rule costs (Opus review of 9d695cb).**  (1) Sigma 1.0 in a short game is still biased low: mean ticks over the law 0.73-0.76 at 5000 ticks in this slice's runs (0.77-0.82 in the reviewer's), 0.94-1.01 at 20000 (0.89-1.01 in the reviewer's): the tail beyond the end of the game is unseen, and no estimator can put it back.  (2) The timeout share is not corrected for censoring: it is the raw count's, so the success rate is pushed up by about the share of the cut jobs that would have timed out (1 to 5 % in the reviewer's runs).  (3) The own-bucket rule trades variance for bias: in a flat law the mean failure duration of a bucket with 3 failures spreads over 0.11-0.23 of the law (relative range of the 5 seeds, the reviewer's runs) where the row's mixture spread 0.08-0.13, and in a growing law (x1, x3, x9) it spreads 0.11-0.23 where the mixture was 0.84-1.12 off the law (the bias).  The reviewer's comparison over flat, mild and growing laws, mean |log error| of the failure mean at sigma 0.3 / 0.6: own bucket 0.147 / 0.308, pooled across the row 0.433 / 0.479; on the case of the seventh review (x1/x3/x9, (4,4,5), 30 successes a bucket) 0.91-1.10 in all three buckets against 1.89-2.29 and 1.51-1.82 for the first buckets of `5d6a5d2`.  An empirical-Bayes shrinkage (a bucket's failures toward the row's by their variances) was estimated to gain 4 to 7 % more (0.141 / 0.286): not built, a later idea (LEDGER).

**The pooled rate with timeouts of several kinds.**  The pooled row's rate and failure populations (what the kinds without a row of their own bind) stand where finished jobs stand behind them (`min_jobs`), or where the jobs OUTSIDE the pool's largest single kind (`Row.max_kind`, stored on the pooled row only) number at least `min_jobs`: so when every logged kind times out at 600 and 900 machines, the kinds without a row bind 0 there (the evidence is two kinds or more), while 160 timeouts of ONE kind still give the others the rate of the other buckets (0.6 to 0.67 in the test).

A table is refused at binding when the pool has no bucket with `min_jobs` jobs that connected (there is no success duration to lend), unless it
was fitted in the **degraded mode** (`fit_table(prior_successes=True)`, `scripts/fit_durations.py --prior-successes`, for the first real logs, which
are this case): its header then names the shipped prior's hash (`pool_successes_from_prior`, which must be the shipped one), the success durations of the
pool are the prior's pooled ones (the prior bucket of each bucket's lowest machine count), only the pool's rate and placements are its thinnest
measured buckets (any job); its failure durations follow the normal `min_jobs` rule and, with no bucket of failures, fall back to the success durations
(the prior's).  Every draw that used any of it is counted as borrowed, `report["prior_successes"]` names the hash, and `DurationTable.meta()` (so
`FactorySim.job_meta()` and the checkpoints) carries `pool_successes_from_prior` for such a table and for no other: the meta of the prior and of every
other table is unchanged.  Where the pool has
a bucket of successes the flag is inert and the fit does not even mark the table: `--prior-successes` marks a table degraded only when something is
borrowed from the prior.  The fit script binds the table to the job specs (`--specs`, default inserters, full, belts) BEFORE it writes
it, prints what each borrows, and fails with the bind error (exit 2, no file) where training would refuse it.  **Old table files** are read without a
version bump: `n_ticks` counts the jobs behind `ticks_q` and, in a file fitted before this rule (where it held the failed jobs' ticks if none
connected), the successes are `n_ticks` where `p_success > 0` and 0 where it is 0; a row without `n_ticks` uses `n_jobs` for both durations.  Bound
again, a file fitted by `acbae1d` (format 1) differs from its binding on `acbae1d` in the cells of these classes and nowhere else (checked array by array,
`compat2.py` of the fix, three seeded kind-rich logs of 26 kinds and 5 classes, 6 buckets, 762 cells = 127 rows x 6 buckets, a table fitted by `acbae1d`
bound on `acbae1d` and on this branch).  `acbae1d` read the failure durations from the bucket its SUCCESS durations came from (the nearest bucket with
`min_jobs` jobs that connected); a cell changes where this reads another bucket or another row.  The classes, with the counts of the three files (rules 3):
(a) `tqf`, a bucket with at least `min_fail` failures and fewer than `min_jobs` finished jobs: another bucket or row before, its own now: 11, 6, 9;
(b) the same with `min_jobs` finished jobs or more: 7, 6, 2;
(c) `tqf`, a bucket with 1 to `min_fail - 1` failures and fewer than `min_jobs` finished jobs: another bucket or row before, its own now (the seventh review, 7-D1): 42, 40, 39;
(c') the same bucket with no failure of its own (it can still time out or end partial): another bucket or row before, the nearest bucket that has some now: 35, 34, 37;
(d) 1 to `min_fail - 1` failures and `min_jobs` finished jobs or more: another bucket or row before, its own now: 4, 4, 2;
(e) the same with no failure: its own bucket before (nothing measured), the nearest bucket with failures now: 2, 8, 9;
(f) the `borrowed` flag follows the failure source: 107, 102, 116 of these cells;
(g) the housekeeping rows (`haul`, `refuel`, `rebuild`) with `p_success` below 1: `tq`, `tqf`, `mean_ticks` and `borrowed` are the mixture of all outcomes (18 cells, issue 41);
(h) a row with no bucket of `min_jobs` of its count but `min_jobs` in all (the seventh review, 7-D2): the pool before, the row's own jobs of every bucket summed now, for the success rate (78, 72, 84 cells), the success durations (30, 48, 48) and `mean_ticks` (30, 48, 48).
The union of every array is 164, 155 and 159 of 762 cells; `pok` (outside (h)), `plc`, `items`, `ppart`, `rate` and `ret` are byte-identical (a row whose placements or partial share come from its summed jobs would change the same way; none of the three files has one).  The co-owner's count of 51 changed cells on his file is of these kinds (a
file with a bucket grid of 127 rows x 6 buckets has 762 cells; one cell is one row and one bucket).  Master `e995dd6` read the POOLED failure durations for every thin row (the regression of the fifth review).  The report
of a bound table says, per quantity, how many (row, bucket) cells read another bucket or another row (`report["borrowed"]`), which rows read a quantity
wholly from the pool (`report["row_fallbacks_by"]`; `row_fallbacks` is their union) and `borrowed_by[q]` the cells as tensors; a success duration counts as
borrowed only where a job can connect (`p_success > 0`) and a failure duration only where it can fail (`p_success < 1`), and the union is what
`borrowed_draws` counts per draw.  A kind with no row of its own at all is bound to the pool by design and is not a borrower (it is listed in
`report["pooled_rows"]`); a row that exists and is too thin to stand is.  The prior counts nothing: every quantity is populated, nothing is borrowed, and it
binds as before: every bound array of three job specs was compared array by array with master `e995dd6` (and `acbae1d`) and is identical; a test
compares the bound arrays with the table's own rows BY VALUE (no pinned digest).

**Timeouts cost what they cost (issue 41).**  A job that times out takes the cap of the game that logged it, and the simulator must charge it.
Format 2 keeps the timeouts as an exact POINT MASS at the cap: a bucket stores `timeout_ticks` (the mean cap of its timeouts) and `n_timeout`;
`ticks_q_fail` holds the other failures only.  A failure draws the cap with probability `s = n_timeout / (failures + n_timeout)` and the quantile
function of the other failures otherwise (`BoundDurations.ticks`, the top `s` of the uniform draw is the cap; `tshare` and `tcap` are bound tensors); the
draw is still `ok = u < p_success`, and `factory_sim.py` is unchanged.  (A first version put the timeouts among the 33 knots: 33 knots drew 3.1 % at the cap where 5 % of the failures timed out, 0 % where 0.3 % did.)  Share of the failures that timed out, drawn share at the cap, drawn mean over the log's mean (5 seeds): 0.3 %: 0.0028 against 0.0028, mean 1.001; 5 %: 0.0481 against 0.0480, mean 1.001; 50 %: 0.5003 against 0.4987, mean 1.003.  The old value (the branch of 4e32c22): 0.0, 0.031, 0.491.  Housekeeping arrivals draw only from `tq` and
`mean_ticks`: for a housekeeping row with `p_success < 1` the bound `tq` and `tqf` are the mixture of the two by `p_success`, so a haul that
times out one time in five costs a fifth of the cap on average.  A mixture of quantile functions is taken on a fine grid (2048 points) and read
at 33 knots; a housekeeping row is drawn from `tq` alone (`factory_sim.py` reads its 33 knots), so there the cap is a run of top knots: `BoundDurations._hk_knots` sets `round(share * 32) + 1` of them to the cap (the drawn share at the cap is a multiple of 1/32, never `0.156` for `0.187`) and the knot just below carries the mixture's exact mean where it can; where it cannot, the share nearest to the log's that costs least in mean is taken.  A haul with 5 / 20 / 50 % timeouts, bound mean over the log's mean: 1.000 / 1.012 / 1.000 (4e32c22: 0.966 / 1.012 / 0.995); drawn share at the cap 0.031 / 0.188 / 0.469 for 0.05 / 0.2 / 0.5 in the log (the grid of 1/32; 4e32c22: 0.031 / 0.188 / 0.469).  Mean ticks per job, simulator over the log's own mean (`tests/test_durations_table.py`, generator with a known
law, 3 seeds): timeouts only 0.177 -> 1.000, 30 % timeouts 0.31 -> 0.97 to 1.06, 50 % censored 0.23 -> 0.97 to 1.03, a haul with 20 % timeouts
(ticks per machine-hour) 0.16 -> 1.01.  **Format 1 files are read as they were** (timeouts not in the failure durations, the failure count
without them); the table's `version` is 2 for a fitted file, 1 for the prior and old files, and a file of an unknown format is refused.  The end knots of a
quantile function are MEAN-PRESERVING, not clipped: each end knot is twice the mean of its end cell minus its neighbour, held between the neighbour and the
sample extreme, so the trapezoid mean of the knots is the sample mean and a heavy tail is not cut (the first version clipped at 0.5 % / 99.5 %, which
took 1.5 % off the mean at sigma 1.0 and 3.5 to 5 % at sigma 1.5 of a log-normal).  The mean of a fitted function does not grow with the size of the log.  Drawn
mean over the sample mean (over the true mean), log-normal successes, 300 / 3000 / 30000 jobs: sigma 0.5: 0.997 (0.993), 1.000 (0.995), 1.001 (1.001);
sigma 1.0: 0.985 (0.983), 1.001 (0.987), 1.004 (1.001); sigma 1.5: 0.957 (0.964), 0.997 (0.966), 1.006 (0.999).  The old clip, sigma 1.5: 0.963, 0.989, 0.976
against a true mean 0.958 to 0.969 (the old drawn mean fell below the sample mean by the clipped tail).  A knot of 0 ticks in a bucket that holds jobs of that population is refused (zeros stand only for buckets without
them).

**One executor per table.**  A job record may carry `executor` (absent = `standin`, the stand-in executor's); the real builder's durations (real
walking and mining) are not the stand-in's, so `scripts/fit_durations.py` fits the records of ONE value (`select_executor`), refuses a log with more
than one and names them (exit 2, no file), takes `--executor VALUE` to choose, and writes the chosen value into the header (`header["executor"]`) and
prints it.

**Per-phase durations (open, not built).**  `fit_table` reads only the fields it names and ignores the rest of a record (a test adds `phases` and
`planned_ticks` fields and gets the same table).  When the builder's records carry planned-against-actual ticks per phase (walk, craft, place), they enter
in `fit_table.make` beside `ticks_q`: one quantile family per phase under the same three populations (the jobs that connected for a phase of a success),
and `BoundDurations` would add one tensor per phase; nothing draws them yet.

**Fitting** (`scripts/fit_durations.py`, `durations.fit_table`): `logi-job/2` files (`trace.load_jobs`; a record may carry `job_type`,
absent = build) go in, a table comes out; `--machine-hours` is the exposure that turns housekeeping job counts into rates (without it
those rates stay unknown and no housekeeping is drawn).  `--check FILE` verifies a file.  A test fits 12 000 synthetic jobs drawn from
a known log-normal law in three machine-count regimes and recovers its quantiles to within 7 % (knots 2 to 30), the success shares
to 0.04 (0.05 in the last bucket) and the edges to 8 machines.  The fit has no rows for the kinds the log lacks (they fall back to the pool) and cannot
yet separate the executor's job types: `logi-job/3` with a job type is slice P's (`docs/SCRIPTED_EXECUTOR.md` section 8).

**The prior** (`factorio_rl/sim/data/duration_prior.json`, hash `812b17de7b3c`, label `prior`, regenerated by `fit_durations.py --prior`,
a test fails if the file and the generator differ).  ticks = (placements x `place_ticks` + trips x 2 x radius / running speed) x spread,
radius of a disc with `tiles_per_machine` per machine at the geometric middle of the bucket, spread a log-normal of median 1.  Four
buckets (edges 16, 64, 256 machines).  Every parameter and its source (`PRIOR_PARAMS`, repeated in every row's `source`):

| parameter | value | source |
|---|---|---|
| running speed | 0.15 tiles/tick | **[measured]** the dump, `GameData.character` (read when the file is generated; recorded in its header) |
| `place_ticks` | 120 per placement | read from `spec.DUR_BUILD` (not typed), the default MDP's flat guess; `docs/SCRIPTED_EXECUTOR.md` open question 2 |
| `tiles_per_machine` | 16 | **[designed]** guess (the planner fills blocks around the spawn) |
| `trips` | 1 | **[designed]** guess (one carry and back per job) |
| `spread_sigma` | 0.35 | **[designed]** guess, no measurement |
| `p_success` | 0.9 (housekeeping 1.0) | **[designed]** guess |
| placements | `*` 5, miner 3, boiler 3, generator 3, pumpjack 3, offshore 2, lab 4, silo 8; connect 12, remove 1, haul 0, refuel 0, rebuild 2 | **[designed]** guess: the machine with its inserters, poles or chest; slice K's cell plans replace it |
| housekeeping rates per machine and hour | haul 0.05, refuel 0.05, rebuild 0.01 | **[designed]** guess |
| `return_share` (remove) | 1.0 | **[unverified]** that a removed entity gives back its item whole |
| `min_jobs` | 30 | **[designed]** floor |

Median ticks of the pooled build row over the four buckets: 660, 770, 940, 1173 (knots 1 and 31, about the 3rd and 97th percentile:
344 - 1267 in the first, 611 - 2250 in the last); a silo's medians run 1020 to 1533, a miner's 420 to 933.  They are what the formula gives,
not what a game does.  Slice K's `duration()` will replace the formula (same inputs), and real logs the table.

### 14.3 Housekeeping occupies the builder

Hauling, refuelling and rebuilding are jobs the executor creates (`docs/SCRIPTED_EXECUTOR.md` section 5), so the strategist sees them
only as a busy builder.  The simulator keeps them as work that arrives and waits, a per-env backlog `hk_backlog_ticks`:

* **Arrivals** (`_housekeeping_draw`, every step, whatever the builder or the strategist is doing): the number of arrivals in the
  step's window is `Poisson(lambda)`, `lambda` = (sum of the three rows' rates per machine and hour) x (machines of all kinds) x
  (window / 3600 s), drawn with `torch.poisson` on the job generator.  Each arrival is one of the three classes in proportion to the
  rates, with a duration drawn from that row and the machine count's bucket; the first 8 arrivals of a step are drawn one by one, any
  beyond them enter at the shares' mean duration, so the total stays right.  Their ticks are added to the backlog.  No arrival is
  lost, however many come in one step, and none is dropped because the builder is busy.
* **Service** (`_housekeeping_take`, end of every step): when the pending slot is free and the strategist started no job in this
  step, the whole backlog becomes one job of class 3 from the end of the step (so `builder_busy` rises by the backlog) and the
  backlog is zero.  A job never preempts: while the strategist keeps the builder busy the backlog stands and grows.  That is the
  design's rule ("when the builder is idle and the strategist started no job in its last step"); it means a policy that builds back to
  back gets no housekeeping and builds up a debt, which is real work the executor would also owe.  The backlog has no `RawObs` field
  (slice N's `pending_job` carries -2 only while a housekeeping job runs); `hk_backlog_ticks` is the hook to read it.
* **Housekeeping from the backlog starts only at a step end** (`_housekeeping_take` runs once per step), never in the middle of one: a strategist that
  issues a job and then a long WAIT sees the backlog served after the WAIT, not during it.
* **Busy share**: `occ_ticks` and `hk_ticks` count a housekeeping job when it starts.  With the strategist idle the long-run share is
  `lambda x mean ticks / window ticks`; a test checks 1/6 at lambda = 2 arrivals of 300 ticks per one-minute step against the Poisson
  closed form (the earlier one-arrival-per-step draw gave 0.144).  A test with a strategist building every step checks the backlog
  against the sum of the per-step arrivals and that none of it ran, and a long job (3000 ticks) holds the arrivals without dropping them.
* The real backend's `builder_busy` agrees in distribution only if the executor reports housekeeping the same way (slice E3).  The
  rates come from the job log (jobs per machine-hour), a prior until then.  Arrivals of a step are served after it, a lag of at most
  one step.

### 14.4 REMOVE, CONNECT and `pending_job`

Both are accepted only while the builder is idle and take the pending slot like a BUILD.  Their actions are read from the spec
(`spec.remove_slice`, `spec.connect_slice`, `spec.decode_action`; an assertion says that `remove` / the belts stage imply non-empty
slices; there is no `getattr` seam any more).  A spec with `remove` or `bill` and no `builder_jobs` is refused at construction (since slice O by `MacroSpec` itself, `docs/MACRO_SPEC.md` 10.1).  A spec
with belts and no `builder_jobs` has CONNECT actions that no mask offers (nothing is reported, 14.12) and that the simulator refuses
as invalid if they are forced, rather than playing them as no-ops.

* **REMOVE(kind)**: valid when a machine of the kind stands and `spec.kind_removable[kind]` (the rocket silo is never removable: the
  mask does not offer it and the simulator refuses it).  Draws from the row `remove`.  On success, at completion and only if a
  machine of the kind still stands (the enemy model can destroy it meanwhile; without that gate the refund would create an item): the machine
  count of the kind drops by one, the stock gets `floor(return_share x spec.kind_bill[kind] + 1e-4)` of every item of the kind's bill
  (whole items, floored; machine, inserters, chests; poles stay in the world), and a drill's reach loses its share of what is left in it: 1 / the drills of the kind
  (the reach is pooled per kind, so two drills with 100 ore left in reach leave 50 after one is removed, the same rule as `threat.py`'s
  destroyed drill; it took one whole slot's worth capped by what was left, so a pair that had mined its patch down lost all of it).  **Without `bill`** a BUILD takes the machine's item (and a chest, poles) and no inserters, so the refund is the share of
  the machine's item alone: the bill is returned only where it was taken (an inserter would otherwise be minted by a build and a remove).  **Under `bill` (v5)** a BUILD is not charged a part that
  cannot be obtained yet or that a bootstrap cell (a plate furnace) is not charged while no standing cell makes the plate it lacks (`MacroCodec.bill_counts(stock, tech_done, *, machines, pole_need, power_sat)`,
  MACRO_SPEC 10.3; `MacroCodec.bill_waived` is what it leaves out).  The simulator reads the machine counts of its own state, `self.machines`, the power satisfaction `self.p_sat` (bill v5: an electric cell that stands with no power does not end the waiver) and the poles of `_pole_need()` at the moment of the
  BUILD in `_apply_actions`, the same two tensors for `build_execute` (the charge) and `bill_waived` (what is not charged), after the last step's events (an attack, a REMOVE that finished) and before this
  step changes anything, so the mask a policy saw (computed from `RawObs.machines` at the end of the last step) and the execution see the same counts; if a state is set by hand between them, the charge
  follows the execution-time counts, `bill_waived` reads the same ones, and what was charged plus what was waived is the bill (`tests/test_bill_v2.py`).  The REMOVE returns its share of what
  was charged: `unpaid [B, K, W]` holds, for the W items a bill can waive, the parts the standing cells of each kind were not charged (added when a build
  succeeds, `pend_waived`), and a REMOVE leaves `min(bill, unpaid)` of them out of its refund and takes them off the record when it succeeds, so the
  uncharged cells of a kind go first.  The technologies at the time of the REMOVE play no part.  The record is clamped to what the standing cells can hold
  (a cell the enemy destroys takes its parts with it), cleared by a reset, and zero for machines that `set_state` places.
  On a failed draw nothing changes.
* **CONNECT(target)**: 14.12.
* **`RawObs.pending_job`**: the action id of the job on the builder (`build_slice.start + kind`, `remove_slice.start + kind`,
  `connect_slice.start + target`, i.e. the action that started it, CONNECT's target included), `PENDING_HOUSEKEEPING` (-2) for the
  executor's own work of 14.3, `PENDING_NONE` (-1) when the builder is idle; the spec's constants.

### 14.5 Ranges, skill record, what a header records

* `SimConfig.job_time_scale` and `job_success_scale`: a number or `(lo, hi)`, multiplicative, sampled per episode at reset.  Defaults
  1.0, the neutral element.  Their limits are to come from the spread between maps and executors in the logs, not a typed number
  (`docs/SCRIPTED_EXECUTOR.md` section 6), so none is shipped.  The success scale clips the product at 1.
* `SimConfig.skill_alpha` (0.25, **[designed]**): the record `skill_record[env, kind] = (success, placements, items, ticks, jobs)` of
  the finished builds is an exponential average with this weight on the newest job (the first sets it), jobs a count.  `placements` is
  the table's mean for the bucket, `items` the sum of the bill, `ticks` the drawn job time.
* `FactorySim.job_meta()` is what a checkpoint or a result header SHOULD record (`train_macro.py` stores it in the checkpoint, `run.json` and `eval.json`, keeps a `job_meta_history` over resumes and calls `warn_on_mismatch` on `--resume` and `--eval-only`): the table's `hash`, `label`, `format`, `min_jobs`, the
  bucket count, the ranges, `flat_build_time`.  **The table is not part of `MacroSpec.fingerprint`** (ruling of
  `docs/SCRIPTED_EXECUTOR.md` section 10.1: it is simulator data; the semantics, BUILD returning at issue and the builder-busy mask, are
  the variant's and belong to its fingerprint, slice N).  `durations.mismatch_warnings(saved, current)` and `warn_on_mismatch` give the
  warnings a checkpoint loader shows on a hash, range or binding-rules mismatch.  Wired in `train_macro.py` (`_check_job_meta`); the hash in the header of `logi_eval` is not.
* `RawObs.builder_busy` and `skill_record` carry the simulator's values only under a table.  The default observation is unaffected;
  the variant's `logistics_dim` features read them (`MacroCodec._logistics_features`).

### 14.6 The default is untouched

Verified, not assumed, and on every platform: `tests/test_sim_durations.py` plays seeded games (16 envs, 90 steps, cpu float32, random
valid actions picked from the mask by numpy's PCG64, not `torch.multinomial`, whose stream is not the same on every platform and torch
version) through `MacroVecEnv` for the default spec, `defence`, `logistics="inserters"` (reference recorded on a separate checkout of the
origin commit `6026e5f`, before slice M) and for `research_switch`, `defence+research_switch`, `force_research+force_launch+action_cost
0.002` and `belts` (reference recorded on `12e48ca`, the start of slice M2).  The reference is `tests/data/sim_durations_reference.json`
(its `meta` says where each half was recorded).  Two layers:

1. **Portable (always runs).**
   * *Integer state, exact.*  One sha256 over the mask of every step, the done flags, the chosen actions and every integer or boolean
     field of `RawObs`.  It agrees byte for byte between Windows (torch 2.11) and Linux (torch 2.15) and with both origin checkouts: the
     game is float32 adds and compares, and since an action is drawn from the mask a different flag sends the game elsewhere.
   * *Floats, at every step, to `rtol` 6e-7.*  The observations, rewards and float `RawObs` fields as their sum over the batch at EVERY
     step (10 significant digits in the file), compared at `rtol = 6e-7` plus 6e-8 of the series' scale.  Measured between Windows and
     Linux: at most 1.7e-7 of a value and 1.0e-8 of the scale; the worst share of the tolerance that any series of the 11 reference games uses
     (1.0 is the edge of a pass; slice D3, `tolerance_share` in the test file): Windows CPU with AVX-512 0.0015 (the 10 digits of the
     file), Windows with the generic kernels (`ATEN_CPU_CAPABILITY=default`) 0.03, Linux CPU (torch 2.15, AVX-512) 0.25, CUDA (RTX 4080) 0.46
     with the reward at most 0.37.  The reward is a difference of potentials, so its noise scales with the potential and not with the reward of a step:
     its tolerance is a share (`REWARD_ATOL` 1e-7) of the progress the series pays (the sum of its positive terms plus the time
     potential), taken from the reference.  (With the old rule, a share of the largest reward, `defence+research_switch` failed on CUDA at
     step 38 by 13 times the tolerance with the integer layer equal.)  `raw.stock` is the stock rounded down to whole items, and a stock of
     4e4 has a float32 spacing of 0.004: another implementation can put one on the other side of a whole number (one unit in 657 381 at
     step 74 of `late-start` on CUDA), so its tolerance is two whole items (`STOCK_FLIPS` = 2), not a part in 1e7 of the sum.  What the games catch (mutations made in memory
     in slice D3 and run on the 11 games; the table of 28 is below): any rate change down to x1.00001 is caught by all 11; the `working`
     clamp of the generators 1.0 -> 0.9999 by all 11, that of the boilers by 7 (not by `inserters`, `belts` and the two job games); reward
     coefficients: research x1.001 by 3 games (`force`, `late-start`, `belts+remove+bill+jobs`) and x1.003 by 4, time cost x1.001 by 10, rocket
     part x1.001 by 6, machine lost x1.001 by 1 (`defence+attack`), an action cost + 1e-4 by 1 (`force`); the time cost x1.0001, a change of
     1e-8 per second, by none.  Catching smaller reward errors needs each reward term compared on its own, and `MacroVecEnv.step` does not
     give the terms back (`MacroCodec.step_state` does): that would be a change to `macro_vec.py` or a second shaping state in the test.
     (An earlier version of this section compared every 15th step at 1e-5 and let the first two through.)
2. **No byte-for-byte layer.**  There was one (a sha256 of every float byte, asserted where `sys.platform` and the torch version were those
   recorded): it is gone, with its nine digests, because the bytes of a float32 game also depend on the number of threads and on the CPU's
   vector width.  On one Linux machine the defence game gave `55242ac9deb5a2d1` with 1, 4, 8, 9 or 12 threads and `07c1d7cb3f2c03a1` with 16, and
   the default game `3e99e4ff088d18fa` normally and `cbd39a9fbff11a36` with `ATEN_CPU_CAPABILITY=default`, the simulator unchanged (on the
   Windows PC of the recording the scripted defence game of `tests/test_scripted_jobs.py` is the same with 1, 4, 8 and 16 threads, 7458 and 8208
   decisions, and with `ATEN_CPU_CAPABILITY=default` it is not: 7292 and 8208, first difference at decision 5354): a PC
   with another thread count would have failed nine tests for nothing (issue 14; `CLAUDE.md`: new tests must not pin byte digests).  What
   protects "the default path is unchanged" now is layer 1, the origin games recorded from the origin checkouts, and the comparisons
   WITHIN one run (a table-less simulator against `duration_table=None`, an opt-in set to `False` against the default spec), which need no
   recorded number.

Where each half of the reference was recorded (`meta` of the file says so): the origin cases on Windows (torch 2.11.0+cu128) from archives
of `6026e5f` and `12e48ca` (checked: the series of the current tree are bit for bit those of the origin archives on that machine), the
two job cases from this implementation by `python tests/test_sim_durations.py --record-jobs` (`meta.job_cases_recorded_on`), the two
games below by `--record-new` on Windows, CPU, float32 (`meta.new_cases_recorded_on`).  All eleven pass on Linux with the CPU build of torch.

The digests of the first version of this section hashed every float byte and a game picked by `torch.multinomial`, so they held on the
machine that recorded them and failed on Linux (finding 9 of the second review of the branch); they were replaced by a portable layer, and
the byte layer that stayed for the recording platform was dropped in slice D3 (above).
Same-process references need no recorded number and are in the file too: the simulator built with `duration_table=None` plays the same
bits as the default, and the default spec written with every opt-in set to `False` is the same spec and plays the same bits.  The spec
fingerprints are the origin's (`55897a13be6c`, `b6eec2a0d3cf`, `cf2b31eaa26b`; the other six of `docs/MACRO_SPEC.md` are untouched because
`spec.py` is untouched).

**Slice M2 (settings off, against `12e48ca`)**: the same function (90 steps, `all_fields` for the job settings) was run on an archive of
`12e48ca` and on this tree; the games are equal and asserted for `research_switch`, `defence+research_switch`,
`force_research+force_launch+action_cost` and `belts`.  The settings that play the job path have no origin to compare with; their games
pin this implementation (`inserters+remove+bill+jobs`, `belts+remove+bill+jobs`, stub prior `812b17de7b3c`) with the same layers.  The
slice D2 fixes (MINE while busy, REMOVE of a drill, `working`, the table's rows) do not move them: those paths are not in the seeded games.

**Known limits of the reference (slice D3).**  The scripted defence strategist's decisions are no longer pinned to a recording (the
platform-gated pin of `tests/test_scripted_jobs.py` is gone: those decisions change with the CPU's vector kernels); only the same-run guard
remains, that the job settings left off do not change them.  The defence mutations of the table that need a fight rest on the `defence+attack`
game (it starts with repair packs and uses them, so the `repaired` counter and the two repair mutations of the fourth review are seen by it), into which the attacks are
injected.  The path from pollution to an attack group is played by a third game, `defence+waves` (issue 25, D6; `python tests/test_sim_durations.py --record-waves`):
nothing is injected, the factory pollutes, and the 16 envs differ in `map_absorb`, `nest_approach`, `nest_share`, `wave_seconds`, `wave_min`, `cloud_seconds` and
`pollution_scale`, with turrets from none to 30.  Its first episode lasts 170 decisions (about 1.5 game hours, so the nests' approach after the first expansion is
played) and sends 381 groups, every env at least one; then every env starts anew for 50 decisions, which shows that a reset clears what the nests had absorbed.  Its
`events` carry the count of groups (state `RawObs` does not have).  Of 23 one-line mistakes planted in `sim/threat.py` (cloud, absorption, approach, the nests' bank,
the timing and size of a group, the emission, the evolution, the reset) the two origin defence games and `defence+attack` see 6 and `defence+waves` 21; the two it
misses are an injected attack carried over (seen by `defence+attack`) and `due` as `late > 0`, which no env of the game reaches.  `raw.evolution` has its own
tolerance (eight float32 spacings below 1: the value is `1 - 1/u` near `u = 1`).  The unit tests of `tests/test_sim.py` cover the same path.  The changes of the job
path (a removed drill taking 1/(n+1) of the reach, the MINE gate, the housekeeping rate) are checked by unit tests only.

**Two more layers (issue 25, 2026-12-04).**  A plain sum of a field over the batch and its columns cannot see a value that lands in the wrong env or the
wrong column, and two whole items of tolerance on `raw.stock` cannot see an item that appears or vanishes once.  Measured in the fourth review: the ore
of every resource reported under its neighbour's name, and the power of env e reported for env e + 1, passed all 11 games; so did one battery less in
one env at one step.  Every case of the reference now also has (a) `wsums`: the sum of every float field weighted by position (`position_weights`:
weights in [1, 2) that differ by more than 0.3 between neighbours), compared at twice the plain sum's tolerance; and (b) `stock_env`: the simulator's own
stock of every env, fractions included, summed over the items, at every step, with the float tolerance of a sum (it has no whole number to fall on the
other side of).  One item is 10 to 50 times the tolerance of an env's stock.  They were recorded on Linux (torch 2.15) from games that match the recorded
layers, the origin cases included, so for those they are the origin's to the tolerance of the plain sums.  Share of the tolerance used against that
recording: CPU with 1, 4 and 16 threads and `ATEN_CPU_CAPABILITY=default` at most 0.013 (weighted) and 0.001 (stock); CUDA (RTX 4070 SUPER) 0.48 and 0.31.
The reference file grows from 250 kB to 730 kB.  Still not seen by any game: a float error below about 1e-6 of a sum.

**What the origin games never do, and the two games that do (slice D3, issue 14).**  The nine origin and job games of 16 random envs for 90
steps complete no research and no lab works at all in the default and research-switch cases (doubling the lab speed passed those two),
no rocket is ready and nothing launches, neither defence game meets an attacker (`kills` and `losses` stay 0, so `floor(wound + 0.5)`,
doubled machine damage and turrets that kill nothing passed), 39 of 61 item caps never bind and no ore reach runs dry.  Two reference
games built with `set_state` alone (`late-start`, `defence+attack` in `tests/test_sim_durations.py`; `trace(init=, prefer=, per_step=)`)
cover most of it:

* `late-start` (default spec): every technology but two done, 6 to 15 labs, a silo, 30 to 95 rocket parts and the ingredients for the rest,
  power; a quarter of the envs have their drills' reach nearly spent, another quarter their stock at 97 % of every cap and another a
  poor patch (30 ore a slot) for the drills the game builds.  The strategist
  of the game chooses with probability 1/2 among the valid research, launch and long-wait actions.  Its recorded counts (exact, in the file as `events`) are 5 launches and 17 research completions; its 16 envs last 200 decisions.
* `defence+attack` (defence spec): 0 to 8 gun turrets and 0 to 2 flamethrowers, ammunition and fluids, an attack of 0 to 5 000 pollution
  worth at the start and two more at steps 15 and 30 (`set_state(attack=...)`).  Its batch sums end at about 4 800 kills and 1 800 machines
  lost.

Which changes the reference games catch, before and after (slice D3: 28 deliberate changes of the simulator, made in memory over the
source of `factory_sim.py` and `threat.py` and played on the nine games that existed and on the eleven that exist; the games that
fail, out of nine and out of eleven; 0 means missed):

| change | caught by (of 9) before | caught by (of 11) after |
|---|---|---|
| lab speed x2 | 7 | 9 |
| research-speed bonus dropped | 7 | 8 |
| launch threshold 100 -> 90 | 0 | 1 |
| research needs 1 more unit | 0 | 1 |
| trigger tech 3 items early | 9 | 10 |
| machine speed x1.01 | 9 | 11 |
| machine speed x1.00001 | 9 | 11 |
| electric draw x1.01 | 9 | 11 |
| fuel burn x1.01 | 9 | 11 |
| cap iron-plate x0.5 | 0 | 2 |
| cap stone-brick x0.5 | 0 | 2 |
| cap electronic-circuit x0.5 | 0 | 1 |
| cap firearm-magazine x0.5 | 7 | 8 |
| cap rocket-fuel x0.5 | 0 | 1 |
| BUILD ore reach x0.9 | 0 | 1 |
| drills draw 1% more ore from reach | 0 | 1 |
| power needs no offshore pump | 6 | 7 |
| hand-craft gain x0.99 | 9 | 11 |
| labs at work reported x0.5 | 7 | 9 |
| wound rounding floor(w + 0.5) | 0 | 1 |
| machine damage x2 | 0 | 1 |
| gun turrets shoot nothing | 0 | 1 |
| kills counted x0.9 | 0 | 1 |
| turret target share x0.5 | 0 | 1 |
| pollution x1.01 | 2 | 3 |
| ammo moved to turrets rounds up | 2 | 3 |
| fight damage x1.01 | 0 | 1 |
| destroyed silo keeps its rocket | 0 | 1 |

Caught: 13 of 28 before, 28 of 28 after.  The run without a change fails none.  The changes of the job path
(a removed drill taking 1/(n+1) of the reach, the MINE gate, the housekeeping rate x 1.01) are not among them: they have unit tests of
their own in the same file.  An attack that destroys a silo is covered by one env of four of `defence+attack`.


### 14.7 The seam to slice N (closed by slice M2)

Slice N (merged, `docs/MACRO_SPEC.md` section 10) owns `spec.py` and the mask; slice M2 made the simulator speak its contract.  What the
simulator reads, directly (no `getattr` with a default, no stand-in spec): `spec.builder_jobs`, `spec.remove`, `spec.bill`,
`spec.connect`, `spec.remove_slice`, `spec.connect_slice`, `spec.decode_action`, `spec.kind_bill`, `spec.kind_removable`,
`spec.connect_items`, `spec.connect_mover`; from the codec `build_execute`, `connect_execute`, `caps` and `connect_mover`.

1. **BUILD's issue time** is `spec.action_durations`: `DUR_ISSUE` (30 ticks) under `builder_jobs`; the job runs beside it.
2. **The mask**: the codec clears MINE, BUILD, REMOVE and CONNECT while `raw.builder_busy > 0`; the simulator rechecks "the builder is
   idle" for BUILD, REMOVE and CONNECT, and with the same planner the rest of the mask's clauses.  The tests play the codec's own mask
   through `MacroVecEnv` and require that every action it allows is accepted (`last_valid`, `invalid_count == 0`).
3. **The fingerprint** carries the setting (`builder_jobs: v1`), so a job-model run no longer has semantics its fingerprint does not say;
   the table is not part of it (14.5), the header carries `job_meta()`.

### 14.8 Cost

The default path adds `if self._jobs` tests (a Python bool) and nothing else; throughput below.  With a table a step adds, per env, one
`torch.rand(B, 6)`, about a dozen gathers over `[B, K]` or `[B, I]` and the skill-record update on `[B, K, 5]`.  No loop over envs, no
`.item()`, `nonzero` or host copy in any of the job functions (`test_no_job_code_loops_over_environments_or_syncs_with_the_host` parses
them), with one exception: `_housekeeping_draw` copies the `[B]` arrival rates to the host and the counts and uniforms back, because `torch.poisson` and the draws use the CPU job generator (14.1; the test names this exception).  Measured with `python tests/test_sim_durations.py --envs N --device D` (env-steps per second of `step` + `raw`, random valid
actions from the rich start, 60 steps after 15 warm-up; the machine was shared with other jobs, so these are noisy):

| env-steps per second of `step` + `raw` | default spec | variant, flat BUILD | variant, prior table |
|---|---|---|---|
| cuda, 4096 envs (two runs) | 172 343 / 193 336 | 177 435 / 196 579 | 156 696 / 170 738 |
| cpu, 1024 envs (one run) | 47 304 | 55 964 | 34 794 |

With the table a step takes 1.13 and 1.15 times as long as the flat variant's on cuda at 4096 envs, 1.61 times on cpu at 1024 (the
random walks of the two differ: with the table BUILD is masked while the builder is busy, so the action mix is not the same).  One
run each, on a machine that also ran a training job and other test suites: read them as an order of magnitude.

**The default path against the origin** (`scripts/sim_bench.py --scenarios rich`, number (a) `sim_sps`, three to five alternating
rounds of the origin checkout `6026e5f` and this one, same machine and load, 8 rounds in all per cell, medians):

| | origin | this slice |
|---|---|---|
| cuda, 4096 envs, `sim_sps` (median / best) | 143 303 / 163 080 | 137 822 / 153 329 |
| cuda, 4096 envs, `full_sps` (median / best) | 104 315 / 113 924 | 106 535 / 119 101 |
| cpu, 1024 envs, `sim_sps` (median / best) | 30 163 / 54 868 | 37 627 / 55 791 |

The rounds of one cell differ by +-15 % (the GPU belonged to a running training job; the cpu to other test runs), more than any
difference between the two trees, so no slowdown is detectable; the one cell where this slice is lower (cuda `sim_sps`, 4 %) is
inside that spread, and the whole-step cell (`full_sps`) is higher.  What the default path gained is about ten `if self._jobs` tests of
a Python bool per step (well under a microsecond against 20 ms).

**Slice M2, cpu, 1024 envs, `tests/test_sim_durations.py --envs 1024 --device cpu --steps 40`** (env-steps per second; four alternating
rounds of the `12e48ca` archive and this tree, medians; the machine was shared with a GPU training run, rounds differ by up to +-25 %):

| | `12e48ca` | slice M2 |
|---|---|---|
| default spec | 40 986 | 43 238 |
| inserters, flat BUILD | 40 192 | 41 953 |
| inserters, prior table (M2: with `builder_jobs`, mid-step completion) | 27 374 | 23 686 |
| belts + remove + bill + table | (not playable) | 17 392 |

`scripts/sim_bench.py --scenarios rich` (`sim_sps` / `full_sps`, same rounds): 39 683 / 19 268 on the origin, 41 189 / 19 817 here, so
the default path is not slower.  The job path with the table is 0.87 times as fast as the origin's table path (the extra
`_fill_constants`, `_job_edge` per sub-step and the codec's bill plan); the bill and the belts stage cost the rest of the last row.
The actions mix differs between the columns (the mask changes what is played), so these are orders of magnitude.

### 14.9 Approximations and known differences

* A machine appears at the first sub-step boundary at or after the due tick (14.1), up to `substep_seconds` (5 s) late and working from
  there; the real executor places it at the due tick.  Hand-crafted and refunded items arrive at the same boundary.  The boundary is a
  property of the integration step: a `substep_seconds` of 1 s halves nothing but the lag.
* Housekeeping arrives as a Poisson count per step and is served as one job after the step (14.3); 8 arrivals per step are drawn
  individually, the rest at the mean.  Rates and durations are the prior's guesses until a job log with job types exists.  An earlier
  version drew at most one arrival per step and dropped it when the builder was busy or the strategist had started a job, which lost
  a large share of the arrivals at high rates (23 % at 3 arrivals per step) and let a policy that kept the builder busy avoid
  housekeeping entirely; the backlog replaces it.
* The job time depends on the machine count only (the buckets), not on geometry.  A table fitted from a few games has few jobs per
  bucket; `min_jobs` and `borrowed_draws` show how often it is borrowed.
* CONNECT changes nothing but the stock and a counter (14.12); a REMOVE returns whole items of its share of the bill (14.4).  The hand
  crafts of a bill or a run (14.13) are not counted in `produced` / `consumed` (a BUILD moves items out of the stockpile without
  "consuming" them, as in the default); a failed job undoes them (the whole consumption comes back).
* A partial job is a failed one; a timeout counts against `p_success` and, in a format 2 table, is a failure that lasts the ticks its record says (14.2).
* No comparison with the real executor exists yet (the calibration loop of `docs/LEARNED_LOGISTICS.md` section 5.3 needs real logs).

### 14.10 Tests

`tests/test_sim_durations.py` (slice M2 moved it onto the settings of slice N; no skips): bit-identity of the default simulator to the origin
(seven specs, 14.6; the integer state exactly, the floats to 6e-7 of the series' scale, on any platform), the two late-start and
defended reference games, the reward's tolerance by the scale of its potential, the eight fingerprints; the table file (hash, tampered and decreasing quantiles refused, the prior regenerates, `place_ticks` is
`spec.DUR_BUILD`, interpolation exact at the knots); borrowing (nearest bucket, pooled row, exact edge, counted draws); sampled
durations equal the quantile function; the machine appears at the due time, `builder_busy` equals `pend_due - t`, a second build is
refused; failed draws return the bill; REMOVE (whole-item refund, empty kind refused, a machine destroyed meanwhile); CONNECT;
housekeeping (Poisson arrivals against the closed form, class mix, more arrivals than slots, backlog under a back-to-back strategist and
under a long job, none without rates); the fit (recovers a known distribution, counts timeouts against `p_success`, keeps failed jobs
apart, `n_ticks`, the connect row's per-run mean); `tests/test_durations_table.py` (issue 24: rows of timeouts, the three populations and what each borrows,
the per-quantity report, the validation, the connect pieces, the prior's digest, and a randomized property over 120 random job logs checked against an oracle
written from the log); thin rows keep their rate and return share; the pooled row's bills are never a
run; refused tables (return share, rate, NaN); MINE refused while busy; REMOVE of a drill; `working` with a lab placed inside the step; `job_meta`
and mismatch warnings; a fuzz of 300 steps; no loop over envs in the job functions and in every `if self._jobs` branch of step,
`_apply_actions`, `_finish`, `raw` and `reset` (parsed); a cost bound.  Mutations that make each fail were run by hand (busy gate, bill
return, issue-time due, remove refund, its floor and standing gate, bucket edge side, one arrival per step, dropping the backlog while busy).

Slice M2 added: the table rules (a table without `builder_jobs`, the setting without a table, `remove` / `bill` without it, all refused); the
layout read from the spec; REMOVE (floored share of `kind_bill`, the silo refused, a machine destroyed meanwhile); the bill plan
(`consume` out, `gain` on success only, `seconds` in the job time); exact item conservation over random games with every setting on;
CONNECT through the codec's mask and `pending_job`, and the route and run model; full games on the inserters and belts variants in which
BUILD, REMOVE and CONNECT occur and the codec's mask is never refused; mid-step output (a machine whose job is due at 300 / 900 / 5100
ticks makes 55 s / 45 s / 0 s of output in a WAIT of 3600 ticks, against 0 / 0 / 0 before; a job that falls in the next step); compact
against masked integration (equal integers, `allclose` floats); a burner drill and a REMOVE mid-step; `caps_off`; the digests of 14.6.
The AST test covers `_job_resolve`, `_plan_completion`, `_job_edge`, `_pending_job`, `_connect_view` and the job branches of
`_prepare` and `_substep`.

### 14.12 CONNECT: the route and the run of pieces  **[designed]**

Under `logistics="belts"` and `builder_jobs`, `CONNECT(target)` links the machines that make an item to the ones that use it.  Nothing
about the geometry is simulated; two numbers are produced, in the form slice N's contract names.

* **`RawObs.connect_ok[target]`**: a route exists.  `(machines @ cn_src[:, target] > 0) & (machines @ cn_dst[:, target] > 0)`: at least
  one machine that makes the target's item stands, and at least one that uses it.  `cn_src`, `cn_dst` are `[K, C]` 0/1 tables derived
  once from the game data already in the spec (`kind_out`, `kind_in`; the lab's science packs, a turret's ammo, the fluids, the fuel of
  a burner or a boiler, the water of a boiler, and for the power target generators on one side and electric kinds on the other).  A
  simplification: it is a source-and-consumer check, not a path search.
* **`RawObs.connect_need[target]`**: the pieces of the mover (`spec.connect_mover`, the item a run is made of) the run costs.  Where the
  duration table's `connect` row has a figure (`items_mean[mover]` in the machine-count bucket: the mean over the runs that use the
  item, 14.2; a missing or thin `connect` row has none, the pooled BUILD row's bills are not used) it is that figure times a per-env,
  per-target spread; otherwise it is the ceiling of a log-uniform draw of tiles (power: a pole count from `SimConfig.pole_line`).  The
  ranges are `SimConfig.connect_tiles = (8.0, 89.0)` (the 89 is the farthest patch in `slot_survey`; 8 is a guess) and
  `connect_spread = (0.5, 2.0)`, both **[designed]**, not fitted.  The draw `cn_u [B, C]` is made at `reset` from its own generator
  (`seed ^ 0x636F6E`), so it never moves the job stream (the draws of 14.2 are the same with and without belts).
* **The charge**: `codec.connect_execute(whole, tech_done, target, need)`, which plans with the same `_bill_plan` that `connect_feasible`
  calls, so the mask and the charge cannot disagree; whatever the stock lacks of the mover is hand-crafted (14.13).  A failed job returns the consumption, and the hand
  crafts are undone with it.
* **Effect**: a counter (`connected`), nothing else.  The run does not change the job's duration (only a table row does).  What a
  connection moves in the factory is not in the simulator (belts are a later wave).
* A spec with belts and no `builder_jobs` reports `connect_ok` all false and never offers CONNECT.

### 14.13 The bill of a BUILD under `bill`

With `MacroSpec(bill=True)` a BUILD takes `codec.build_execute(stock, tech_done, kind, pole_need=, machines=, power_sat=)`: the whole bill of the kind
(`spec.kind_bill`: the machine, its inserters, a chest for a drill, the poles) is charged, with what the stock lacks hand-crafted by the
codec's planner (`consume`: raw items to take now; `gain`: surplus intermediates; `seconds`: hand-crafting time).

* `consume` leaves the stock at the start; `seconds` x 60 is added to the job's ticks, so the build is later by the crafts.
* `gain` is added to the stock **on success only**; a failed job returns `consume` exactly and `gain` is never granted, so a failure
  is a no-op on items (a test checks the stock bit for bit over random games).
* Under `bill` the simulator does not apply the default clauses for machine, chest and poles; the codec's plan is the only source (one
  contract, two backends).
* Bill flows are not counted in `produced` / `consumed` (as the flat BUILD).
* Conservation, exactly: over random games with all settings on, `stock + machines' bills + pending + produced - consumed` closes to
  the item (the offshore pump, which makes water with no power, is excluded from the check).

### 14.14 `caps_off`

`MacroSpec(caps_off=True)` lifts the stock caps (`spec.CAPS_OFF` = 1e20 = the simulator's own `_BIG`).  The simulator takes its caps
from `codec.caps` and nowhere else, so with the setting the stockpile is not clipped (float32 1.00000002e20 in the tests).  Anything
outside (`scripted.py` repeats a 120 s cap) must read `codec.caps` too.

### 14.11 Open (written down, not built)

* **Closed by slice M2**: mid-step completion (14.1), `pending_job`, the CONNECT fields and charge in pieces of the mover (14.12), the
  bill by the codec's plan (14.13), the REMOVE refund as a share of the bill (14.4), the job path gated on `builder_jobs`, the `getattr`
  seam replaced by the spec's attributes, `caps_off` (14.14).
* **`connect_execute` is public** (`MacroCodec.connect_execute(stock, tech_done, target, need)`, the analogue of `build_execute`): the
  simulator charges a CONNECT with it, and the real backend can share it by name.
* **Checkpoint metadata and header wiring**: done in `train_macro.py` (`job_meta()` in the checkpoint, `run.json` and `eval.json`, `warn_on_mismatch` on `--resume` and `--eval-only`); the hash in the header of `logi_eval` is not printed.
* The backlog is not an observation; whether the strategist should see it is for the variant's observation (N).
