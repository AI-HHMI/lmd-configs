"""Every recipe parses, and every claim it makes about the corpus is true.

Fast: no store is opened and miao is never constructed. This is the layer that catches the
mistakes a build would otherwise take tens of minutes to discover, or worse, not discover.
"""
from __future__ import annotations

import pytest

from lmd.corpus import eval_holdout, load_census, load_quarantine
from lmd.recipe import RecipeError, Selection, discover, load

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


# --- select: -----------------------------------------------------------------------------

PRETRAIN = ("kind: pretraining\ntitle: t\ncorpus: census-20260901\n"
            "ladder_nm: [8]\npatch: 256\nsize_weighting_exponent: 0.4\n")


def _recipe(tmp_path, text):
    f = tmp_path / "r.yaml"
    f.write_text(text)
    return f


def test_select_matches_taxonomy_and_globs():
    """modality / species / source are the first three '-' tokens of the parent; the globs see
    the whole "<parent>/<crop>" name; every stated key must hold."""
    liconn = Selection(source=("liconn", "flyliconn"))
    assert liconn.matches("exm-mouse-liconn-ExPID150/crop-001")
    assert liconn.matches("exm-drosophila-flyliconn-FlyID49-mirrorscope-lobe-20260702/crop-001")
    assert not liconn.matches("em-mouse-CellMap-jrc-mus-liver/crop-001")
    # keys AND together
    assert not Selection(source=("liconn",), species=("drosophila",)).matches(
        "exm-mouse-liconn-ExPID150/crop-001")
    # exclude drops; include requires
    exm = Selection(modality=("exm",), exclude=("*-unstitched/*",))
    assert exm.matches("exm-mouse-liconn-ExPID150/crop-001")
    assert not exm.matches(
        "exm-mouse-mirrorscope-hippocampus-3ch-20250902-unstitched/crop-001_setup1")
    assert Selection(include=("*liconn*",)).matches("exm-drosophila-flyliconn-x/crop-001")
    assert not Selection(include=("*liconn*",)).matches(
        "em-mouse-Kasthuri15-ac3ac4-cortex/crop-001")


def test_select_loads_and_stays_out_of_miao_globals(tmp_path):
    r = load(_recipe(tmp_path, PRETRAIN + "select:\n  source: [liconn, flyliconn]\n"
                                          "  exclude: ['*/crop-001_raw']\n"))
    assert r.select == Selection(source=("liconn", "flyliconn"), exclude=("*/crop-001_raw",))
    assert "select" not in r.globals(), "select is a builder input, not a miao setting"
    assert load(_recipe(tmp_path, PRETRAIN)).select is None


@pytest.mark.parametrize("block, needle", [
    ("select: {}\n", "at least one"),
    ("select:\n  lab: [liconn]\n", "unknown"),
    ("select:\n  source: liconn\n", "list"),
    ("select:\n  source: []\n", "list"),
    ("select:\n  source: [liconn, liconn]\n", "twice"),
    ("select:\n  source: [flyem-cns]\n", "contains"),
])
def test_select_rejects_malformed_blocks(tmp_path, block, needle):
    with pytest.raises(RecipeError, match=needle):
        load(_recipe(tmp_path, PRETRAIN + block))


def test_select_is_pretraining_only(tmp_path):
    f = _recipe(tmp_path, "kind: eval\ntitle: t\ncorpus: census-20260901\nladder_nm: [8]\n"
                          "patch: 256\ngates:\n  min_gt_density: 0.3\n  budget_gvox: 25\n"
                          "volumes:\n  - {store: a/b, name: n, label: l}\n"
                          "select:\n  source: [liconn]\n")
    with pytest.raises(RecipeError, match="enumerates"):
        load(f)


def test_select_check_names_what_is_missing():
    names = ["exm-mouse-liconn-ExPID150/crop-001", "em-mouse-CellMap-jrc-mus-liver/crop-001"]
    assert Selection(source=("liconn",)).check(names) == []
    bad = Selection(species=("mice",)).check(names)
    assert len(bad) == 1 and "mice" in bad[0] and "mouse" in bad[0]
    assert any("matches no store" in p for p in Selection(include=("*nothing*",)).check(names))
    bad = Selection(modality=("exm",), source=("CellMap",)).check(names)
    assert len(bad) == 1 and "at once" in bad[0]


def test_select_against_the_pinned_census():
    """The real census: LICONN is spelt two ways, and every match says so in its name."""
    stores = load_census("census-20260901").stores
    liconn = Selection(source=("liconn", "flyliconn"))
    assert liconn.check(s.name for s in stores) == []
    picked = [s.name for s in stores if liconn.matches(s.name)]
    assert picked and all("liconn" in n for n in picked)
    assert Selection(species=("mice",)).check(s.name for s in stores)
