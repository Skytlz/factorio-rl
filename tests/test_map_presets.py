"""The game's map presets on the real backend (factorio_rl/map_presets.py): read from the dump, applied over this project's map
generator, the map settings passed whole; without a preset the map is exactly the one created before presets existed."""
import json

import pytest

from factorio_rl import paths
from factorio_rl.gamedata.model import GameData
from factorio_rl.instance import FactorioInstance, map_gen_settings
from factorio_rl.map_presets import merge, preset_names, resolve

GAME_INSTANCE = 93  # one of the game tests' ids (90-97); used here after test_instance.py's tests, never at the same time


@pytest.fixture(scope="module")
def gd():
    return GameData.load()


@pytest.fixture(scope="module")
def raw():
    return json.loads((paths.GAMEDATA_CACHE / "data-raw-dump.json").read_text())


def test_the_presets_and_the_default_map_settings_come_from_the_dump(gd, raw):
    presets = {k: v for k, v in raw["map-gen-presets"]["default"].items() if isinstance(v, dict)}
    assert gd.map_presets == presets and {"death-world", "rail-world"} <= set(preset_names(gd))
    ms = next(iter(raw["map-settings"].values()))
    assert gd.map_settings == {k: v for k, v in ms.items() if k not in ("type", "name")}
    assert {"pollution", "enemy_evolution", "enemy_expansion"} <= set(gd.map_settings)


def test_without_a_preset_the_map_is_the_one_created_before(gd):
    for enemies in (False, True):
        assert resolve(gd, {"enemies": enemies}, enemies=False) == (map_gen_settings(enemies=enemies), None)
        assert resolve(gd, {}, enemies=enemies) == (map_gen_settings(enemies=enemies), None)
        assert resolve(gd, {"enemies": enemies}, enemies=False, preset="default") == (map_gen_settings(enemies=enemies), None)
    full = map_gen_settings(enemies=True, cliffs=True, water=0.5)
    assert resolve(gd, full, enemies=True) == (full, None)


def test_a_preset_changes_only_what_it_sets_and_the_map_settings_are_whole(gd):
    p = gd.map_presets["death-world"]
    basic, adv = p["basic_settings"], p["advanced_settings"]
    base = map_gen_settings(enemies=True)
    mg, ms = resolve(gd, {"enemies": True}, enemies=False, preset="death-world")
    for k, ctl in base["autoplace_controls"].items():
        assert mg["autoplace_controls"][k] == ({**ctl, **basic["autoplace_controls"][k]} if k in basic["autoplace_controls"] else ctl)
    assert mg["starting_area"] == basic["starting_area"]
    assert {k: v for k, v in mg.items() if k not in ("autoplace_controls", "starting_area")} == \
           {k: v for k, v in base.items() if k not in ("autoplace_controls", "starting_area")}  # cliffs stay off, as on our maps
    assert set(ms) == set(gd.map_settings) and ms == merge(gd.map_settings, adv)  # the game refuses a partial file
    for sec, fields in adv.items():
        for k, v in fields.items():
            assert ms[sec][k] == v
    assert ms["enemy_evolution"]["time_factor"] != gd.map_settings["enemy_evolution"]["time_factor"]


def test_a_peaceful_map_takes_the_presets_resources_but_no_enemy_bases(gd):
    rail = gd.map_presets["rail-world"]["basic_settings"]["autoplace_controls"]
    mg, ms = resolve(gd, {"enemies": False}, enemies=False, preset="rail-world")
    assert mg["peaceful_mode"] is True
    assert mg["autoplace_controls"]["enemy-base"] == map_gen_settings(enemies=False)["autoplace_controls"]["enemy-base"]
    for k in ("iron-ore", "crude-oil", "water"):
        for f, v in rail[k].items():
            assert mg["autoplace_controls"][k][f] == v
    assert ms["enemy_expansion"]["enabled"] is False


def test_map_settings_fields_go_over_the_preset(gd):
    mg, ms = resolve(gd, {"enemies": True}, enemies=False, preset="death-world", map_settings={"enemy_evolution": {"time_factor": 1e-5}})
    assert ms["enemy_evolution"]["time_factor"] == 1e-5
    assert ms["enemy_evolution"]["pollution_factor"] == gd.map_presets["death-world"]["advanced_settings"]["enemy_evolution"]["pollution_factor"]
    _, ms0 = resolve(gd, {"enemies": True}, enemies=False, map_settings={"pollution": {"ageing": 0.75}})
    assert ms0 == merge(gd.map_settings, {"pollution": {"ageing": 0.75}})


def test_unknown_presets_and_presets_that_change_prices_are_refused(gd):
    with pytest.raises(ValueError, match="unknown map preset"):
        resolve(gd, {"enemies": True}, enemies=False, preset="no-such-world")
    priced = [n for n, p in gd.map_presets.items() if "difficulty_settings" in (p.get("advanced_settings") or {})]
    assert priced  # marathon and death-world-marathon in 2.1
    for n in priced:
        with pytest.raises(ValueError, match="difficulty settings"):
            resolve(gd, {"enemies": True}, enemies=False, preset=n)


READ = r"""local s=game.surfaces.nauvis; local m=game.map_settings; local g=s.map_gen_settings
rcon.print(helpers.table_to_json({time_factor=m.enemy_evolution.time_factor, pollution_factor=m.enemy_evolution.pollution_factor,
  ageing=m.pollution.ageing, consumption=m.pollution.enemy_attack_pollution_consumption_modifier, expansion=m.enemy_expansion.enabled,
  dispatch=m.enemy_expansion.build_base_unit_dispatch_cooldown, starting_area=g.starting_area, enemy=g.autoplace_controls["enemy-base"],
  iron=g.autoplace_controls["iron-ore"], water=g.autoplace_controls["water"], cliffs=g.cliff_settings.richness, peaceful=g.peaceful_mode}))"""


@pytest.mark.factorio
def test_the_game_creates_the_preset_maps_with_these_settings(gd):
    """Death World and Rail World maps as the real backend creates them read back the preset's map settings; the named sizes come
    back as numbers (bigger, smaller), cliffs stay off."""
    with FactorioInstance(instance_id=GAME_INSTANCE) as inst:
        got = {}
        for name in ("death-world", "rail-world"):
            mg, ms = resolve(gd, {"enemies": True}, enemies=False, preset=name)
            inst.start(inst.create_map("preset", seed=8000, map_gen_settings=mg, map_settings=ms))
            try:
                got[name] = json.loads(inst.lua(READ))
            finally:
                inst.stop()
    d, r = got["death-world"], got["rail-world"]
    adv = gd.map_presets["death-world"]["advanced_settings"]
    assert d["time_factor"] == pytest.approx(adv["enemy_evolution"]["time_factor"])
    assert d["pollution_factor"] == pytest.approx(adv["enemy_evolution"]["pollution_factor"])
    assert d["ageing"] == pytest.approx(adv["pollution"]["ageing"])
    assert d["consumption"] == pytest.approx(adv["pollution"]["enemy_attack_pollution_consumption_modifier"])
    assert d["dispatch"] == adv["enemy_expansion"]["build_base_unit_dispatch_cooldown"]
    assert d["enemy"]["frequency"] > 1 and d["enemy"]["size"] > 1 and d["starting_area"] < 1
    assert d["peaceful"] is False and d["cliffs"] == 0
    rail = gd.map_presets["rail-world"]
    assert r["time_factor"] == pytest.approx(rail["advanced_settings"]["enemy_evolution"]["time_factor"]) and r["expansion"] is False
    assert r["iron"]["frequency"] == pytest.approx(rail["basic_settings"]["autoplace_controls"]["iron-ore"]["frequency"], rel=1e-6)
    assert r["water"]["size"] == pytest.approx(rail["basic_settings"]["autoplace_controls"]["water"]["size"])
