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

from lmd.probe import is_url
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
    """A dangling path is a crash at step 0 of a training run. A volume in a bucket is not looked
    for: this test opens no connection."""
    vols = yaml.safe_load(cfg.read_text()).get("volumes", [])
    missing = [v["name"] for v in vols if not is_url(v["path"]) and not Path(v["path"]).is_dir()]
    assert not missing, f"{len(missing)} dangling path(s), e.g. {missing[:3]}"


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda p: p.name)
def test_normalize_clip_matches_the_recipe(cfg):
    """A recipe's `normalize_clip: false` is written on every volume, beside its window, and on no
    volume of a config whose recipe clips. A config holding both kinds would hand a model clipped
    and unclipped images side by side."""
    recipe = next((r for r in RECIPES if r.out_path.resolve() == cfg.resolve()), None)
    if recipe is None:
        pytest.skip("no recipe produces this config (reported by test_config_has_a_recipe)")
    vols = yaml.safe_load(cfg.read_text()).get("volumes", [])
    if recipe.normalize_clip:
        stray = [v["name"] for v in vols if "normalize_clip" in v]
        assert not stray, f"the recipe clips, but these volumes set normalize_clip: {stray[:3]}"
    else:
        bad = [v["name"] for v in vols
               if v.get("normalize_clip") is not False or "normalize_min" not in v]
        assert not bad, f"the recipe is unclipped, but these volumes are not: {bad[:3]}"


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda p: p.name)
def test_labeled_configs_carry_bounding_boxes(cfg):
    """Two eval volumes have 0.0% GT in their own central block. Without the measured box an
    eval scores unannotated space as background and returns a plausible, meaningless number.
    A volume with `label_fill` is the exception a recipe asks for by name: its windows are held to
    the label array by their centres, and what they read beyond it takes the fill value."""
    # By the recipe's kind, not the path: since 2026-11-01 configs/ starts with the experiment,
    # and a test of parts[0] == "labeled" skipped every config.
    recipe = next((r for r in RECIPES if r.out_path.resolve() == cfg.resolve()), None)
    if recipe is None or recipe.kind != "labeled":
        pytest.skip("not a labeled config")
    vols = yaml.safe_load(cfg.read_text()).get("volumes", [])
    assert vols, "labeled config has no volumes"
    missing = [v["name"] for v in vols if "bounding_box" not in v and "label_fill" not in v]
    assert not missing, f"labeled volumes with no bounding_box: {missing}"
    both = [v["name"] for v in vols if "bounding_box" in v and "label_fill" in v]
    assert not both, f"labeled volumes with a bounding_box and label_fill: {both}"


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


def test_external_volumes_only_where_the_recipe_takes_them():
    """A config holds volumes outside data/ exactly when its recipe sets `external: true`. Where a
    volume is entered as several tissue boxes, their weights make them count as one volume: each
    is (its share of the boxes' voxels) ** (1 - size_weighting_exponent), so the shares add to 1."""
    from lmd.corpus import DATA

    for r in RECIPES:
        if r.kind != "unlabeled" or not r.out_path.is_file():
            continue
        vols = yaml.safe_load(r.out_path.read_text())["volumes"]
        outside = [v["name"] for v in vols if not v["path"].startswith(f"{DATA}/")]
        assert bool(outside) == r.external, f"{r.out_path.name}: {len(outside)} volumes outside data/"
        weights: dict[str, list[float]] = {}
        for v in vols:
            if "weight" in v:
                weights.setdefault(v["path"], []).append(v["weight"])
        for path, ws in weights.items():
            shares = sum(w ** (1.0 / (1.0 - r.size_weighting_exponent)) for w in ws)
            assert len(ws) > 1 and shares == pytest.approx(1.0, abs=1e-4), f"{r.out_path.name}: {path}"
