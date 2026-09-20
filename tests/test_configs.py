"""Every committed config loads under miao, and every one has a recipe that produces it.

The first test is the one the previous layout most needed: five of its seven committed eval
configs raised on load, because they carried task / metric / split keys and miao sets
extra="forbid". They sat in the same directory, with the same extension, as the two that
worked.

The second catches a config nobody can regenerate -- including one written to the wrong
directory, which is how the previous `--check` came to report MISSING for files that existed.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from lmd.recipe import discover

REPO = Path(__file__).resolve().parents[1]
CONFIGS = sorted(p for p in (REPO / "configs").glob("**/*.yaml")
                 if p.relative_to(REPO / "configs").parts[0] != "scratch")
RECIPES = discover()


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda p: p.name)
def test_config_loads_under_miao(cfg):
    from miao.config import MiaoConfig

    MiaoConfig(**yaml.safe_load(cfg.read_text()))


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda p: p.name)
def test_config_has_a_recipe(cfg):
    claimed = {r.out_path.resolve() for r in RECIPES}
    assert cfg.resolve() in claimed, (
        f"{cfg.name} is not produced by any recipe, so nobody can regenerate or verify it")


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda p: p.name)
def test_config_header_names_its_recipe(cfg):
    """The rebuild command in the header must be the one that actually rebuilds this file."""
    recipe = next(r for r in RECIPES if r.out_path.resolve() == cfg.resolve())
    head = "\n".join(cfg.read_text().splitlines()[:30])
    assert f"build.py {recipe.path.relative_to(REPO)}" in head


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda p: p.name)
def test_config_paths_exist(cfg):
    """A dangling path is a crash at step 0 of a training run."""
    vols = yaml.safe_load(cfg.read_text()).get("volumes", [])
    missing = [v["name"] for v in vols if not Path(v["path"]).is_dir()]
    assert not missing, f"{len(missing)} dangling path(s), e.g. {missing[:3]}"


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda p: p.name)
def test_eval_configs_carry_bounding_boxes(cfg):
    """Two eval volumes have 0.0% GT in their own central block. Without the measured box an
    eval scores unannotated space as background and returns a plausible, meaningless number."""
    if cfg.parent.name != "eval":
        pytest.skip("pretraining config")
    vols = yaml.safe_load(cfg.read_text()).get("volumes", [])
    assert vols, "eval config has no volumes"
    missing = [v["name"] for v in vols if "bounding_box" not in v]
    assert not missing, f"eval volumes with no bounding_box: {missing}"


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda p: p.name)
def test_pretraining_header_accounts_for_every_eval_volume(cfg):
    """A pretraining config either holds out every store an eval recipe scores, or names each
    one it contains in its header. Silence about an overlap is the failure mode."""
    from lmd.corpus import eval_holdout

    recipe = next(r for r in RECIPES if r.out_path.resolve() == cfg.resolve())
    if recipe.kind != "pretraining":
        pytest.skip("eval config")
    scored = eval_holdout(RECIPES)
    text = cfg.read_text()
    header = "\n".join(ln for ln in text.splitlines() if ln.startswith("#"))
    present = [v["name"] for v in yaml.safe_load(text)["volumes"] if v["name"] in scored]
    if recipe.hold_out_eval_volumes:
        assert not present, f"held-out config still contains eval volumes: {present[:3]}"
        return
    unreported = [n for n in present if n[:50] not in header]
    assert not unreported, (
        f"{len(unreported)} eval-scored volume(s) in {cfg.name} are not named in its header, "
        f"e.g. {unreported[:3]}")
    if present:
        assert "ALSO SCORED" in header


def test_index_is_current():
    """configs/INDEX.md is generated with the configs and must describe exactly what is committed:
    with hundreds of configs it is how anyone finds one, so a stale row is a wrong answer."""
    from lmd import index

    assert index.INDEX.is_file(), "configs/INDEX.md is missing; run `python build.py`"
    assert not index.stale(RECIPES), "configs/INDEX.md is stale; run `python build.py`"


def test_configs_mirror_recipe_families():
    """Every config sits in the configs/ directory that mirrors its recipe's directory."""
    for r in RECIPES:
        rel_recipe = r.path.resolve().relative_to(REPO / "recipes").parent
        rel_config = r.out_path.resolve().relative_to(REPO / "configs").parent
        assert rel_recipe == rel_config, f"{r.path} builds into {r.out_path}"
