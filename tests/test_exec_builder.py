"""The planner side of the real builder (factorio_rl/exec_world.py, exec_builder.py; docs/EXECUTOR.md section 15).  Pure tests: a fake game
answers ``macro_world`` and ``macro_builder_prepare`` from a text map; the solvers are the real ones, the prototypes come from the local dump."""
import pytest

from factorio_rl import paths
from factorio_rl.exec_builder import BuilderConfig, RealBuilder
from factorio_rl.exec_world import ascii_of, grid_from_reply
from factorio_rl.gamedata.model import GameData
from factorio_rl.solvers.grid import Own, Terrain

KIND = "stone-furnace:iron-plate"


@pytest.fixture(scope="module")
def spec():
    if not (paths.GAMEDATA_CACHE / "data-raw-dump.json").exists():
        pytest.skip("no local data dump")
    from factorio_rl.spec import MacroSpec
    return MacroSpec(GameData.load(), logistics="inserters", builder_jobs=True)


def reply(rows, x0=100, y0=200, trees=(), rocks=(), own=()):
    return {"ok": True, "x0": x0, "y0": y0, "w": len(rows[0]), "h": len(rows), "rows": rows, "trees": list(trees), "rocks": list(rocks), "own": list(own)}


class FakeGame:
    """Answers the three ops the builder uses; remembers what it was sent."""

    def __init__(self, rows, hint, home, char, x0=100, y0=200, trees=(), own=(), stock=None):
        self.rows, self.hint, self.home, self.char, self.x0, self.y0, self.trees, self.own = rows, hint, home, char, x0, y0, trees, own
        self.stock = stock or {}
        self.sent: list = []

    def call(self, op, **kw):
        if op == "macro_builder_prepare":
            return {"ok": True, "hint": self.hint, "home": self.home, "char": self.char, "stock": self.stock, "tick": 1, "origin": [0, 0], "reach": 10}
        if op == "macro_world":
            x, y, w, h = kw["x0"], kw["y0"], kw["w"], kw["h"]
            def tile(i, j):
                a, b = i - self.x0, j - self.y0
                return self.rows[b][a] if 0 <= b < len(self.rows) and 0 <= a < len(self.rows[0]) else '.'
            rows = [''.join(tile(i, j) for i in range(x, x + w)) for j in range(y, y + h)]
            return reply(rows, x, y, [t for t in self.trees if x <= t[1] < x + w and y <= t[2] < y + h], (), self.own)
        if op == "macro_builder_plan":
            self.sent.append(kw)
            return {"ok": True}
        raise AssertionError(op)


def open_map(w=80, h=60):
    return ["." * w for _ in range(h)]


def test_grid_from_reply_reads_classes_trees_and_own_entities():
    rows = ["..T~", "#R?X", "...o"]
    g = grid_from_reply(reply(rows, 10, 20, trees=[("tree-01", 12.5, 20.5)],
                              own=[("small-electric-pole", "electric-pole", 10, 22, 10, 22, 0)]))
    assert g.origin == (10, 20) and (g.W, g.H) == (4, 3)
    assert g.terrain[0, 2] == int(Terrain.TREE) and g.proto_name(2, 0) == "tree-01"
    assert g.terrain[0, 3] == int(Terrain.WATER) and g.terrain[1, 0] == int(Terrain.CLIFF) and g.terrain[1, 1] == int(Terrain.ROCK)
    assert g.terrain[1, 2] == int(Terrain.UNEXPLORED) and g.terrain[1, 3] == int(Terrain.FOREIGN) and g.terrain[2, 3] == int(Terrain.ORE)
    assert g.own[2, 0] == int(Own.POLE)
    assert ascii_of(g)[2] == "P..o"


def test_a_cell_is_planned_and_the_job_is_sent_in_world_coordinates(spec):
    rows = open_map()
    pole = ("small-electric-pole", "electric-pole", 118, 215, 118, 215, 0)
    game = FakeGame(rows, hint=[130, 220, 135, 226], home=[120.0, 215.0], char=[120.0, 215.0], own=[pole],
                    stock={"stone-furnace": 5, "inserter": 5, "wooden-chest": 5, "small-electric-pole": 5})
    rb = RealBuilder(spec, BuilderConfig())
    rec = rb.prepare(game, KIND)
    assert rec["ok"], rec["why"]
    sent = game.sent[0]["plan"]
    assert game.sent[0]["kind"] == KIND and sent["hint"] == [130, 220, 135, 226]
    places = [s for s in sent["steps"] if s["k"] == "place"]
    assert places[0]["role"] == "machine" and {s["role"] for s in places} >= {"machine", "input", "output", "chest-in", "chest-out"}
    assert all(100 <= s["x"] < 180 and 200 <= s["y"] < 260 for s in places)
    walks = [s for s in sent["steps"] if s["k"] == "walk"]
    assert walks and all(len(w["via"]) >= 2 for w in walks)
    assert sum(s["ticks"] for s in sent["steps"]) >= sent["planned"]["ticks"] - 1
    assert sent["bill"]["stone-furnace"] == 1 and sent["bill"]["inserter"] == 2 and sent["bill"]["wooden-chest"] == 2


def test_trees_on_the_site_are_mined_before_the_placing(spec):
    rows = open_map()
    trees = []
    for y in range(219, 228):
        for x in range(129, 137):
            rows[y - 200] = rows[y - 200][:x - 100] + "T" + rows[y - 200][x - 100 + 1:]
            trees.append(("tree-01", x + 0.5, y + 0.5))
    pole = ("small-electric-pole", "electric-pole", 118, 215, 118, 215, 0)
    game = FakeGame(rows, hint=[130, 220, 135, 226], home=[120.0, 215.0], char=[120.0, 215.0], trees=trees, own=[pole])
    rec = RealBuilder(spec, BuilderConfig(radius=0)).prepare(game, KIND)
    assert rec["ok"], rec["why"]
    steps = game.sent[0]["plan"]["steps"]
    kinds = [s["k"] for s in steps]
    assert "mine" in kinds and kinds.index("mine") < kinds.index("place")
    assert all(s["name"] == "tree-01" for s in steps if s["k"] == "mine")
    assert rec["planned"]["phases"]["clear"] >= 66


def test_a_cell_that_cannot_stand_is_sent_as_a_failure_with_its_reason(spec):
    rows = ["~" * 80 for _ in range(60)]
    game = FakeGame(rows, hint=[130, 220, 135, 226], home=[120.0, 215.0], char=[120.0, 215.0])
    rec = RealBuilder(spec, BuilderConfig()).prepare(game, KIND)
    assert not rec["ok"] and rec["why"]
    assert game.sent[0]["fail"] == rec["why"] and "plan" not in game.sent[0]


def test_a_busy_builder_or_a_flat_kind_is_left_to_the_mod(spec):
    class Busy(FakeGame):
        def call(self, op, **kw):
            if op == "macro_builder_prepare":
                return {"ok": False, "why": "builder_busy"}
            return super().call(op, **kw)
    g = Busy(open_map(), [130, 220, 135, 226], [120.0, 215.0], [120.0, 215.0])
    rec = RealBuilder(spec).prepare(g, KIND)
    assert rec["skipped"] and not g.sent


def test_the_job_record_passes_the_builders_extras_through_and_only_then(spec):
    from factorio_rl.skills import job_record
    raw = {"job": 3, "kind": KIND, "t_start": 10.0, "t_end": 40.0, "ticks": 1800, "anchor": [4.0, 5.0], "anchor_dist": 6.0, "store_dist": 6.0, "machines_at_start": 2,
           "walk_ticks": 40, "walk_tiles": 6.0, "trips": 1, "placements": 5, "removed": 0, "invalid": 0, "status": "connected"}
    plain = job_record(spec, raw)
    assert not {"executor", "planned", "actual", "steplog"} & set(plain)           # an R1 record is as it was
    extra = {"executor": "e3", "planned": {"ticks": 212, "phases": {"walk": 12, "place": 150, "other": 30}}, "actual": {"walk": 20, "place": 150, "other": 30},
             "counts": {"walk": 1, "place": 5}, "steplog": [[1, "take", 30, 30, "take"]], "builder_ticks": 219, "adjust_steps": 2, "unstuck": 0}
    rec = job_record(spec, {**raw, **extra})
    assert all(rec[k] == v for k, v in extra.items())
    assert {k: v for k, v in rec.items() if k not in extra} == plain                # nothing else changes


def test_the_lua_config_carries_the_specs_bill(spec):
    cfg = RealBuilder(spec).cfg_for_lua()
    assert cfg["bills"][KIND] == {"stone-furnace": 1.0, "inserter": 2.0, "wooden-chest": 2.0}


def test_a_real_builder_game_is_labelled_scripted_not_learned():
    """A job skill whose hash starts `solver:` is a scripted solver (the real builder, `solver:e3`): the piece table keeps `cells` scripted and logi_eval
    prints no learned piece for it; a checkpoint hash still makes `cells` learned."""
    from test_logi_eval import _game, le
    from factorio_rl.spec import MacroSpec
    from factorio_rl.skills import job_record
    from factorio_rl.trace import is_scripted_skill, scripted_pieces

    sp = MacroSpec(logistics="inserters")
    raw = {"job": 1, "kind": KIND, "t_start": 10.0, "t_end": 40.0, "ticks": 1800, "anchor": [4.0, 5.0], "anchor_dist": 6.0, "store_dist": 6.0, "machines_at_start": 2,
           "walk_ticks": 40, "walk_tiles": 6.0, "trips": 1, "placements": 5, "removed": 0, "invalid": 0, "status": "connected", "executor": "e3"}
    jobs = [job_record(sp, raw, skill_hash="solver:e3")]
    assert is_scripted_skill("oracle") and is_scripted_skill("solver:e3") and not is_scripted_skill("ab12cd34") and not is_scripted_skill("unknown")
    pieces = scripted_pieces(jobs)
    assert set(pieces.values()) == {"scripted"}
    assert scripted_pieces(jobs + [job_record(sp, raw, skill_hash="ab12cd34")])["cells"] == "learned:ab12cd34"
    tr = _game(sp, 0.6)
    res = le.evaluate_trace(tr, sp, with_eta=False, jobs=jobs, settings={"executor_step": "R1", "pieces": pieces})
    text = le.format_results([{**res, "trace": "rb.jsonl"}])
    assert "learned pieces" not in text and "every recorded piece scripted" in text
    assert not any("table is wrong" in w for w in res.get("warnings", []) + res["header"].get("warnings", []))


def test_the_return_walk_ends_within_reach_of_the_home_chests_true_centre(spec):
    """Issue 21 (T4): the mod's home is a game position; the planner's ``home`` is a tile number whose centre is the chest.  Passing the position as the tile
    put the planned stand up to 0.7 tiles too far from the real chest."""
    rows = open_map()
    home = [120.5, 215.5]                      # the centre of the tile (120, 215)
    pole = ("small-electric-pole", "electric-pole", 138, 215, 138, 215, 0)
    game = FakeGame(rows, hint=[150, 220, 155, 226], home=home, char=[120.5, 215.5], own=[pole],
                    stock={"stone-furnace": 5, "inserter": 5, "wooden-chest": 5, "small-electric-pole": 5})
    rec = RealBuilder(spec, BuilderConfig()).prepare(game, KIND)
    assert rec["ok"], rec["why"]
    walks = [s for s in game.sent[0]["plan"]["steps"] if s["k"] == "walk" and s.get("home")]
    assert walks
    ex, ey = walks[-1]["via"][-1]
    assert ((ex - home[0]) ** 2 + (ey - home[1]) ** 2) ** 0.5 <= 10.0 + 1e-9


# ------------------------------------------------------------------------------------------------------------------------------ issue 44
def _well_map(centres):
    """An open map with every well's 3 x 3 footprint marked ore (what the game's read says: the resource's box) and the wells listed."""
    rows = open_map()
    for wx, wy in centres:
        for y in range(wy - 1, wy + 2):
            for x in range(wx - 1, wx + 2):
                rows[y - 200] = rows[y - 200][:x - 100] + "o" + rows[y - 200][x - 100 + 1:]
    return rows


class WellGame(FakeGame):
    def __init__(self, *a, wells=(), **kw):
        super().__init__(*a, **kw)
        self.wells = wells

    def call(self, op, **kw):
        out = super().call(op, **kw)
        if op == "macro_world":
            out = {**out, "wells": [list(w) for w in self.wells]}
        return out


def test_no_pole_chest_or_inserter_stands_on_the_footprint_of_a_well_of_oil(spec):
    """Issue 44 E2 (the well rule of issue 30): the cell planner's free-tile map marks the footprint of every well; wells all over the planner's block leave no cell
    there, wells beside it leave one that keeps off them.  On open ground the cell's poles are at (124, 214) and (128, 220), its chests at (130, 218) and (130, 223)."""
    pole = ("small-electric-pole", "electric-pole", 118, 215, 118, 215, 0)
    wells = [(128, 220), (130, 223)]      # on the pole and the output chest of the cell that the planner lays out here on open ground (without the rule)
    game = WellGame(_well_map(wells), [130, 220, 135, 226], [120.0, 215.0], [120.0, 215.0], wells=wells, own=[pole],
                    stock={"stone-furnace": 5, "inserter": 5, "wooden-chest": 5, "small-electric-pole": 5})
    rec = RealBuilder(spec, BuilderConfig()).prepare(game, KIND)
    feet = {(wx + dx, wy + dy) for wx, wy in wells for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
    assert rec["ok"] or rec["why"]
    if rec["ok"]:
        bad = [(s["name"], s["x"], s["y"]) for s in game.sent[0]["plan"]["steps"] if s["k"] == "place" and (int(s["x"] // 1), int(s["y"] // 1)) in feet]
        assert not bad, bad
    else:
        assert rec["why"] and "plan" not in game.sent[0]
    dense = [(x, y) for x in range(124, 141, 3) for y in range(214, 233, 3)]     # ore everywhere in reach of the cell: the planner may price ore, it may not build on a well
    g3 = WellGame(_well_map(dense), [130, 220, 135, 226], [120.0, 215.0], [120.0, 215.0], wells=dense, own=[pole],
                  stock={"stone-furnace": 5, "inserter": 5, "wooden-chest": 5, "small-electric-pole": 5})
    r3 = RealBuilder(spec, BuilderConfig()).prepare(g3, KIND)
    assert not r3["ok"] and "plan" not in g3.sent[0], r3
    one = [(120, 232)]    # a well beside the block: the cell is made, off the footprint
    g2 = WellGame(_well_map(one), [130, 220, 135, 226], [120.0, 215.0], [120.0, 215.0], wells=one, own=[pole],
                  stock={"stone-furnace": 5, "inserter": 5, "wooden-chest": 5, "small-electric-pole": 5})
    assert RealBuilder(spec, BuilderConfig()).prepare(g2, KIND)["ok"]


def test_the_grid_carries_the_wells_and_the_cell_grid_blocks_their_footprints():
    from factorio_rl.exec_world import with_wells_blocked
    g = grid_from_reply({**reply(open_map(10, 10), 0, 0), "wells": [[4, 4]]})
    assert g.wells == ((4, 4),)
    c = with_wells_blocked(g)
    assert int(c.terrain[3, 3]) == int(Terrain.FOREIGN) and int(c.terrain[5, 5]) == int(Terrain.FOREIGN) and int(c.terrain[2, 2]) == int(Terrain.FREE)
    assert int(g.terrain[4, 4]) == int(Terrain.FREE)          # the walk planner's grid is untouched


@pytest.mark.parametrize("name", ["PlanInvalid", "InventoryError", "NoRoute", "FluidError", "NotImplementedError", "BridgeError", "RuntimeError"])
def test_any_exception_of_the_planning_side_is_an_error_entry_and_never_reaches_the_game_loop(spec, monkeypatch, name):
    """Issue 44 E4: the solver stack raises more than the five classes that prepare used to catch; every one is a counted planning error with the reason sent to the mod."""
    from factorio_rl.instance import BridgeError
    from factorio_rl.solvers import cells, fluids, router, trips
    cls = {"PlanInvalid": trips.PlanInvalid, "InventoryError": trips.InventoryError, "NoRoute": lambda m: router.NoRoute("no_path", m), "FluidError": lambda m: fluids.FluidError("invalid", m),
           "NotImplementedError": NotImplementedError, "BridgeError": BridgeError, "RuntimeError": RuntimeError}[name]
    rb = RealBuilder(spec, BuilderConfig())

    def boom(*a, **k):
        raise cls("injected")
    monkeypatch.setattr(RealBuilder, "_plan", boom)
    game = FakeGame(open_map(), [130, 220, 135, 226], [120.0, 215.0], [120.0, 215.0])
    rec = rb.prepare(game, KIND)
    assert rec["ok"] is False and rec["error"] is True and "injected" in rec["why"]
    assert game.sent[0]["fail"].startswith("planning error: ")
    assert rb.summary()["errors"] and not rb.summary()["refused"]


def test_the_log_is_kept_per_env_and_reset_per_episode_while_the_game_counts_go_on(spec):
    rb = RealBuilder(spec, BuilderConfig())
    g = FakeGame(["~" * 80 for _ in range(60)], [130, 220, 135, 226], [120.0, 215.0], [120.0, 215.0])
    rb.prepare(g, KIND, 0)
    rb.prepare(g, KIND, 0)
    rb.prepare(g, KIND, 1)
    assert len(rb.logs[0]) == 2 and len(rb.logs[1]) == 1
    rb.reset(0)
    assert rb.logs[0] == [] and len(rb.logs[1]) == 1
    assert rb.summary()["prepared"] == 3 and rb.summary(0)["prepared"] == 0 and rb.summary(1)["prepared"] == 1


def test_the_rcon_calls_of_the_builder_name_their_timeouts(spec):
    seen = {}

    class G(FakeGame):
        def call(self, op, **kw):
            seen[op] = kw.get("timeout")
            return super().call(op, **kw)
    RealBuilder(spec, BuilderConfig()).prepare(G(open_map(), [130, 220, 135, 226], [120.0, 215.0], [120.0, 215.0]), KIND)
    assert seen == {"macro_builder_prepare": 30.0, "macro_world": 60.0, "macro_builder_plan": 30.0}


def test_the_solver_stack_is_not_imported_until_a_builder_is_made():
    """Issue 44 E5: every real game imports exec_builder (BUILDER_HASH) in its poll; with the builder off that must not load numpy and the solvers."""
    import subprocess
    import sys
    code = ("import sys; import factorio_rl.exec_builder as e; assert e.BUILDER_HASH.startswith('solver:e3'); "
            "bad = [m for m in sys.modules if m.startswith('factorio_rl.solvers')]; assert not bad, bad")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(paths.PROJECT_ROOT))
    assert out.returncode == 0, out.stderr[-600:]


@pytest.mark.parametrize("op", ["macro_builder_prepare", "macro_builder_plan"])
def test_a_bridge_error_of_a_builder_op_is_a_counted_planning_error_not_a_crash(spec, op):
    """Review of issue 44: the mod's own Lua error in a builder op reaches Python as a BridgeError; prepare counts it and the game goes on."""
    from factorio_rl.instance import BridgeError

    class Bad(FakeGame):
        n = 0

        def call(self, name, **kw):
            if name == op and (op == "macro_builder_prepare" or "plan" in kw):
                raise BridgeError(f"bridge error for op='{name}': boom")
            return super().call(name, **kw)
    g = Bad(open_map(), [130, 220, 135, 226], [120.0, 215.0], [120.0, 215.0],
            own=[("small-electric-pole", "electric-pole", 118, 215, 118, 215, 0)], stock={"stone-furnace": 5, "inserter": 5, "wooden-chest": 5, "small-electric-pole": 5})
    rb = RealBuilder(spec, BuilderConfig())
    rec = rb.prepare(g, KIND)
    assert rec["ok"] is False and rec["error"] is True and "BridgeError" in rec["why"]
    assert rb.summary()["errors"]


def test_the_wells_blocked_copy_keeps_the_trees_and_rocks_tables_consistent():
    """Integration of issue 44 E2 with the trips validator (issue 42): the cell grid is a copy whose tables follow its terrain; the walk grid is untouched."""
    from factorio_rl.exec_world import with_wells_blocked
    rows = ["." * 12 for _ in range(12)]
    rows[4] = "...T........"
    rows[8] = "........R..."
    g = grid_from_reply({**reply(rows, 0, 0, trees=[("tree-01", 3.5, 4.5), ("tree-01", 9.5, 1.5)], rocks=[("rock-big", 8.5, 8.5, 8, 8, 8, 8)]), "wells": [[4, 4], [8, 8]]})
    assert len(g.trees) == 2 and len(g.rocks) == 1
    c = with_wells_blocked(g)
    assert len(c.trees) == 1 and c.trees[0][2] > 9 and len(c.rocks) == 0           # the tree at (3, 4) and the rock at (8, 8) lie on a footprint
    assert int(c.terrain[4, 3]) == int(Terrain.FOREIGN) and int(c.terrain[8, 8]) == int(Terrain.FOREIGN)
    assert len(g.trees) == 2 and len(g.rocks) == 1 and int(g.terrain[4, 3]) == int(Terrain.TREE)    # the original is untouched
