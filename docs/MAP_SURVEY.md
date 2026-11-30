# What a default freeplay map looks like around the spawn

Measured with `scripts/map_survey.py` on Factorio 2.1.25 (default map generation, enemies and
cliffs off).  Values are p10 / median / p90 over the surveyed maps.  Raw data:
`runs/map_survey.json` (16 seeds, 384-tile radius) and `runs/map_survey_r32.json`
(8 seeds, 1024-tile radius).

| resource | nearest patch: distance (tiles) | ore in it (k) | ore tiles | patches within 1024 tiles |
|---|---|---|---|---|
| iron ore | 23 / 39 / 52 | 226 / 335 / 434 | 462 / 672 / 802 | 7 / 10 / 11 |
| copper ore | 30 / 47 / 63 | 219 / 340 / 458 | 330 / 450 / 500 | 6 / 10 / 12 |
| coal | 28 / 35 / 46 | 202 / 283 / 382 | 243 / 325 / 386 | 8 / 10 / 15 |
| stone | 30 / 44 / 63 | 85 / 136 / 198 | 153 / 210 / 250 | 6 / 12 / 14 |

* **Crude oil is far away and sparse.**  Within 384 tiles only 11 of 16 maps have any well
  (median 2 wells).  Within 1024 tiles every map has oil: nearest well at 208 / 427 / 503
  tiles, the nearest field has a median of 6 wells with a summed yield of ≈ 7.6 (= 76 crude
  oil/s at the start); single wells yield 0.86 / 1.51 / 2.71 (× 10 crude/s).
  The rocket needs ≈ 530 k crude oil, so oil throughput is a real constraint: a 2-well field
  takes five hours to deliver it.
* Water: the nearest lake is 40–60 tiles from the spawn on every surveyed map.
* Trees are scarce near the spawn (median ≈ 15 within 60 tiles) but plentiful further out
  (thousands within 384 tiles).
* The first iron patch (≈ 335 k) is barely enough for a whole game (≈ 250 k for science and
  the rocket plus the factory itself); a second patch is typically 150–200 tiles away.
* `--map-gen-seed N` and `N + 1` (N even) generate the same map: only every second seed is
  distinct, so episode seeds must step by 2.
* Generating a 384-tile radius takes ≈ 2 s, a 1024-tile radius ≈ 8 s (4 maps in parallel).

Consequences for the design: the executor must be able to look for oil up to ~1000 tiles
away and run pole lines of 30–70 poles to it; the simulator's domain randomisation
(`SimConfig`) is centred on the ranges above.
