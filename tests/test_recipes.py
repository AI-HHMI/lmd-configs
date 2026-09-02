"""Every recipe parses, and every claim it makes about the corpus is true.

Fast: no store is opened and miao is never constructed. This is the layer that catches the
mistakes a build would otherwise take tens of minutes to discover, or worse, not discover.
"""
from __future__ import annotations

import pytest

from lmd.corpus import eval_holdout, load_census, load_quarantine
from lmd.recipe import RecipeError, discover, load

RECIPES = discover()


def test_at_least_one_recipe():
    assert RECIPES, "no recipes under recipes/"


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda r: r.name)
def test_recipe_reloads(recipe):
    assert load(recipe.path).out_path == recipe.out_path


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda r: r.name)
def test_output_paths_are_unique(recipe):
    same = [r for r in RECIPES if r.out_path == recipe.out_path]
    assert len(same) == 1, f"{[str(r.path) for r in same]} all write {recipe.out_path}"


@pytest.mark.parametrize("recipe", [r for r in RECIPES if r.kind == "eval"],
                         ids=lambda r: r.name)
def test_eval_stores_exist_in_census(recipe):
    """A store an eval recipe names must be in the census it pins -- otherwise the volume is
    silently skipped at build time and the eval quietly shrinks."""
    known = load_census(recipe.corpus).by_name()
    missing = [v.store for v in recipe.volumes if v.store not in known]
    assert not missing, f"not in {recipe.corpus}: {missing}"


@pytest.mark.parametrize("recipe", [r for r in RECIPES if r.kind == "eval"],
                         ids=lambda r: r.name)
def test_eval_labels_exist_on_disk(recipe):
    """The named label group must exist. Cheap: the census lists every store's label groups."""
    known = load_census(recipe.corpus).by_name()
    bad = [(v.store, v.label) for v in recipe.volumes
           if v.store in known and known[v.store].labels and v.label not in known[v.store].labels]
    assert not bad, f"label group not present on the store: {bad}"


@pytest.mark.parametrize("recipe", [r for r in RECIPES if r.kind == "eval"],
                         ids=lambda r: r.name)
def test_eval_labels_are_ground_truth(recipe):
    """`auto_pred-*` is model output. Scoring against it measures agreement with another
    segmentation rather than with an annotator."""
    bad = [v.label for v in recipe.volumes if v.label.startswith("auto_pred")]
    assert not bad, f"model output used as ground truth: {bad}"


def test_holdout_covers_every_eval_volume():
    """A pretraining config must never be able to contain a volume an eval scores."""
    held = eval_holdout(RECIPES)
    for r in RECIPES:
        if r.kind == "eval":
            for v in r.volumes:
                assert v.store in held, f"{v.store} is evaluated but not held out"


def test_quarantine_entries_are_justified():
    for q in load_quarantine():
        assert q.reason and q.since, f"{q.match} says neither why nor since when"
        if not q.permanent:
            assert q.ask, f"{q.match} is a pause with nobody named who can lift it"


@pytest.mark.parametrize("recipe", [r for r in RECIPES if r.kind == "eval"],
                         ids=lambda r: r.name)
def test_eval_volumes_are_not_quarantined(recipe):
    """A quarantined store is skipped at build time, so an eval naming one silently shrinks --
    and an eval that changes size is an eval whose scores stop being comparable."""
    q = load_quarantine()
    bad = [v.store for v in recipe.volumes if any(e.hits(v.store) for e in q)]
    assert not bad, f"eval names quarantined store(s): {bad}"


def test_bad_recipe_is_rejected(tmp_path):
    f = tmp_path / "bad.yaml"
    f.write_text("kind: pretraining\ntitle: t\ncorpus: census-20260901\n"
                 "ladder_nm: [8, 12]\npatch: 256\nsize_weighting_exponent: 0.4\n")
    with pytest.raises(RecipeError, match="octave"):
        load(f)


def test_no_size_floor_is_legal(tmp_path):
    """Omitting min_voxels means no size constraint -- not every config wants a floor."""
    f = tmp_path / "nofloor.yaml"
    f.write_text("kind: pretraining\ntitle: t\ncorpus: census-20260901\n"
                 "ladder_nm: [8]\npatch: 256\nsize_weighting_exponent: 0.4\n")
    r = load(f)
    assert r.min_voxels == 0 and not r.has_size_floor
