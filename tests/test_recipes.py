"""Every recipe parses, and every claim it makes about the corpus is true.

Fast: no store is opened and miao is never constructed. This is the layer that catches the
mistakes a build would otherwise take tens of minutes to discover, or worse, not discover.
"""
from __future__ import annotations

import pytest
import yaml

from lmd.corpus import DEFAULT_WINDOW, WINDOWS, load_census, load_quarantine, window_label
from lmd.recipe import Gates, RecipeError, Selection, discover, load, select_by_labels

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


@pytest.mark.parametrize("recipe", [r for r in RECIPES if r.kind == "labeled"],
                         ids=lambda r: r.name)
def test_labeled_stores_exist_in_census(recipe):
    """A store a labeled recipe names must be in the census it pins -- otherwise the volume is
    silently skipped at build time and the eval quietly shrinks."""
    known = load_census(recipe.corpus).by_name()
    missing = [v.store for v in recipe.volumes if v.store not in known]
    assert not missing, f"not in {recipe.corpus}: {missing}"


@pytest.mark.parametrize("recipe", [r for r in RECIPES if r.kind == "labeled"],
                         ids=lambda r: r.name)
def test_labeled_label_groups_exist_on_disk(recipe):
    """The named label group must exist. Cheap: the census lists every store's label groups."""
    known = load_census(recipe.corpus).by_name()
    bad = [(v.store, v.label) for v in recipe.volumes
           if v.store in known and known[v.store].labels and v.label not in known[v.store].labels]
    assert not bad, f"label group not present on the store: {bad}"


@pytest.mark.parametrize("recipe", [r for r in RECIPES if r.kind == "labeled"],
                         ids=lambda r: r.name)
def test_labeled_labels_are_ground_truth(recipe):
    """`auto_pred-*` is model output. Scoring against it measures agreement with another
    segmentation rather than with an annotator."""
    bad = [v.label for v in recipe.volumes if v.label.startswith("auto_pred")]
    assert not bad, f"model output used as ground truth: {bad}"


def test_quarantine_entries_are_justified():
    for q in load_quarantine():
        assert q.reason and q.since, f"{q.match} says neither why nor since when"
        if not q.permanent:
            assert q.ask, f"{q.match} is a pause with nobody named who can lift it"


@pytest.mark.parametrize("recipe", [r for r in RECIPES if r.kind == "labeled"],
                         ids=lambda r: r.name)
def test_labeled_volumes_are_not_quarantined(recipe):
    """A quarantined store is skipped at build time, so an eval naming one silently shrinks --
    and an eval that changes size is an eval whose scores stop being comparable."""
    q = load_quarantine()
    bad = [v.store for v in recipe.volumes if any(e.hits(v.store) for e in q)]
    assert not bad, f"eval names quarantined store(s): {bad}"


def test_bad_recipe_is_rejected(tmp_path):
    f = tmp_path / "bad.yaml"
    f.write_text("kind: unlabeled\ntitle: t\ncorpus: census-20260901\n"
                 "ladder_nm: [8, 12]\npatch: 256\nsize_weighting_exponent: 0.4\n")
    with pytest.raises(RecipeError, match="octave"):
        load(f)


def test_no_size_floor_is_legal(tmp_path):
    """Omitting min_voxels means no size constraint -- not every config wants a floor."""
    f = tmp_path / "nofloor.yaml"
    f.write_text("kind: unlabeled\ntitle: t\ncorpus: census-20260901\n"
                 "ladder_nm: [8]\npatch: 256\nsize_weighting_exponent: 0.4\n")
    r = load(f)
    assert r.min_voxels == 0 and not r.has_size_floor


# --- select: -----------------------------------------------------------------------------

UNLABELED = ("kind: unlabeled\ntitle: t\ncorpus: census-20260901\n"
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
    r = load(_recipe(tmp_path, UNLABELED + "tag: no-raw\nselect:\n  source: [liconn, flyliconn]\n"
                                          "  exclude: ['*/crop-001_raw']\n"))
    assert r.select == Selection(source=("liconn", "flyliconn"), exclude=("*/crop-001_raw",))
    assert r.derived_name.startswith("sel-liconn-flyliconn_glob-no-raw_")
    for key in ("select", "tag"):
        assert key not in r.globals(), f"{key} is a builder input, not a miao setting"
    assert load(_recipe(tmp_path, UNLABELED)).select is None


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
        load(_recipe(tmp_path, UNLABELED + block))


LABELED_TWO = ("kind: labeled\ntitle: t\ncorpus: census-20260901\nladder_nm: [8]\npatch: 256\n"
               "size_weighting_exponent: 0.4\ngates:\n  min_gt_density: 0.3\n  budget_gvox: 25\n"
               "volumes:\n"
               "  - {store: em-mouse-lab-brain/crop-001, name: em_one, label: l}\n"
               "  - {store: exm-mouse-liconn-ExPID150/crop-001, name: exm_one, label: l}\n"
               "  - {store: exm-mouse-liconn-ExPID150/crop-002, name: exm_two, label: l}\n")


def test_a_labeled_recipe_takes_select(tmp_path):
    """As in an unlabeled recipe: the selection is part of the name, and it keeps the listed
    volumes whose store matches, in the recipe's order."""
    r = load(_recipe(tmp_path, LABELED_TWO + "select:\n  modality: [exm]\n"))
    assert r.select == Selection(modality=("exm",))
    assert r.derived_name == "sel-exm_8nm_p256_swe0.4"
    assert "select" not in r.globals()
    kept, problems = r.selected(r.volumes)
    assert [v.name for v in kept] == ["exm_one", "exm_two"] and problems == []
    # Without the key every listed volume is kept, and the name has no selection part.
    plain = load(_recipe(tmp_path, LABELED_TWO))
    assert plain.select is None and plain.derived_name == "8nm_p256_swe0.4"
    assert plain.selected(plain.volumes) == (list(plain.volumes), [])


def test_a_labeled_selection_that_fits_none_of_its_volumes_is_a_problem(tmp_path):
    """A value that matches none of the recipe's volumes is a misspelling, not a smaller set."""
    r = load(_recipe(tmp_path, LABELED_TWO + "select:\n  modality: [lm]\n"))
    kept, problems = r.selected(r.volumes)
    assert kept == [] and len(problems) == 1 and "'lm'" in problems[0] and "em, exm" in problems[0]
    r = load(_recipe(tmp_path, LABELED_TWO + "tag: second\nselect:\n  include: ['*/crop-002']\n"))
    assert r.derived_name == "glob-second_8nm_p256_swe0.4"
    assert [v.name for v in r.selected(r.volumes)[0]] == ["exm_two"]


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


# --- max_upsample -------------------------------------------------------------------------

def test_resolution_cap_default_off(tmp_path):
    """The key defaults to what every recipe meant before it existed: no cap."""
    r = load(_recipe(tmp_path, UNLABELED))
    assert r.max_upsample is None
    assert "max_upsample" not in r.globals(), "a builder input, not a miao setting"


def test_resolution_cap_scalar_and_per_axis(tmp_path):
    assert load(_recipe(tmp_path, UNLABELED + "max_upsample: 8\n")).max_upsample == (8.0, 8.0, 8.0)
    assert load(_recipe(tmp_path, UNLABELED + "max_upsample: [4, 4, 8]\n")).max_upsample == (4.0, 4.0, 8.0)
    assert load(_recipe(tmp_path, UNLABELED + "max_upsample: 0.5\n")).max_upsample == (0.5,) * 3


@pytest.mark.parametrize("value", ["0", "-2", "[4, 4]", "[4, 4, 4, 4]", "[4, 0, 4]", "eight",
                                   "true", "[4, 4, x]"])
def test_resolution_cap_rejects_malformed(tmp_path, value):
    with pytest.raises(RecipeError, match="max_upsample"):
        load(_recipe(tmp_path, UNLABELED + f"max_upsample: {value}\n"))


def test_too_coarse_is_judged_per_axis_on_the_actual_ladder():
    """The cap compares native voxel with the finest rung on each of x, y, z after mapping the
    store's own axis order to xyz, and names the axis that fails worst."""
    from lmd.build_unlabeled import too_coarse, voxel_xyz
    from lmd.corpus import Store

    def store(spatial_axes, voxel_nm):
        return Store(name="p/c", path=None, image_key="raw", format="zarr3", dtype="uint8",
                     axes=spatial_axes, voxels=1, n_channels=1, spatial_axes=spatial_axes,
                     shape=(1,) * 3, voxel_nm=voxel_nm, labels=())

    bvem = store("zyx", (264.0, 256.0, 256.0))        # stored zyx: z is the first entry
    assert voxel_xyz(bvem) == [256.0, 256.0, 264.0]
    assert too_coarse(bvem, [8, 8, 8], (8, 8, 8)) == "264 nm z vs 8 nm rung = 33.0x (cap 8x)"
    fanc = store("xyz", (4.3, 4.3, 45.0))
    assert too_coarse(fanc, [8, 8, 8], (8, 8, 8)) is None            # 5.6x in z clears 8
    assert too_coarse(fanc, [8, 8, 8], (4, 4, 4)) == "45 nm z vs 8 nm rung = 5.6x (cap 4x)"
    assert too_coarse(fanc, [8, 8, 8], (4, 4, 6)) is None            # per-axis cap
    # the same store on a finer (override) ladder is upsampled further
    assert too_coarse(fanc, [4, 4, 4], (8, 8, 8)) == "45 nm z vs 4 nm rung = 11.2x (cap 8x)"


# --- window ---------------------------------------------------------------------------------

def test_window_default_and_registry(tmp_path):
    """Omitted, the window is the default pair and comes from corpus/windows.yaml; [1, 99] comes
    from a registry of its own. Neither is a miao setting: miao gets the per-volume numbers."""
    r = load(_recipe(tmp_path, UNLABELED))
    assert r.window == DEFAULT_WINDOW and r.windows_path == WINDOWS
    r = load(_recipe(tmp_path, UNLABELED + "window: [1, 99]\n"))
    assert r.window == (1.0, 99.0) and r.windows_path.name == "windows_p1-99.yaml"
    assert "window" not in r.globals()


@pytest.mark.parametrize("value", ["[99, 1]", "[1]", "1", "[-1, 99]", "[1, 101]", "[true, 99]",
                                   "[1, 99, 100]", "p1-99"])
def test_window_rejects_malformed(tmp_path, value):
    with pytest.raises(RecipeError, match="window must be"):
        load(_recipe(tmp_path, UNLABELED + f"window: {value}\n"))


def test_window_needs_a_measured_registry(tmp_path):
    """A pair nobody has measured is refused when the recipe loads, with the command that measures it."""
    with pytest.raises(RecipeError, match="measure.py --windows --window 2 98"):
        load(_recipe(tmp_path, UNLABELED + "window: [2, 98]\n"))


def test_window_variants_match_their_default_sibling():
    """A `_win<lo>-<hi>` recipe beside one without that part is the same recipe at another window:
    every other setting is equal, so comparing their configs compares the window alone."""
    for r in RECIPES:
        if r.window == DEFAULT_WINDOW:
            continue
        sibling = r.path.with_name(r.path.name.replace("_win" + window_label(r.window)[1:], ""))
        if not sibling.is_file():
            continue
        mine, theirs = (yaml.safe_load(p.read_text()) for p in (r.path, sibling))
        for d in (mine, theirs):
            for key in ("window", "title", "notes"):
                d.pop(key, None)
        assert mine == theirs, f"{r.path} differs from {sibling.name} in more than its window"


# --- normalize_clip -------------------------------------------------------------------------

def test_normalize_clip_defaults_to_clipping(tmp_path):
    """Omitted, the window clips, as in miao. false is written on every volume by the builders, so
    it is not a miao global, and the header line says that nothing is clipped."""
    r = load(_recipe(tmp_path, UNLABELED))
    assert r.normalize_clip is True and r.window_text.endswith("-> [0, 1]")
    r = load(_recipe(tmp_path, UNLABELED + "normalize_clip: false\n"))
    assert r.normalize_clip is False and "NOT clipped" in r.window_text
    assert "normalize_clip" not in r.globals()


@pytest.mark.parametrize("value", ["0", "'false'", "[false]", "unclipped"])
def test_normalize_clip_rejects_non_booleans(tmp_path, value):
    with pytest.raises(RecipeError, match="normalize_clip must be"):
        load(_recipe(tmp_path, UNLABELED + f"normalize_clip: {value}\n"))


# --- derived, enforced names ----------------------------------------------------------------

def test_committed_recipes_are_named_by_their_settings():
    """The filename of every recipe in the tree is the one its settings dictate, so a listing of
    recipes/ reads as a table and no name can contradict its contents."""
    for r in RECIPES:
        assert r.name_problem() is None, r.name_problem()
        assert r.path.stem == r.derived_name


@pytest.mark.parametrize("extra, expected", [
    ("", "8nm_p256_swe0.4_nofloor_upany"),
    ("min_voxels: 1e8\nmax_upsample: 8\n", "8nm_p256_swe0.4_min1e8_up8"),
    ("min_voxels: 2.5e8\nmax_upsample: [4, 4, 8]\n"
     "on_missing_window: drop\nsearch_margin: 1.5\n",
     "8nm_p256_swe0.4_min2.5e8_up4x4x8_provisional_margin1.5"),
    ("select:\n  source: [liconn, flyliconn]\n", "sel-liconn-flyliconn_8nm_p256_swe0.4_nofloor_upany"),
    ("select:\n  modality: [exm]\n  species: [mouse]\n  source: [liconn]\n",
     "sel-exm-mouse-liconn_8nm_p256_swe0.4_nofloor_upany"),
    ("tag: em-only\nselect:\n  include: ['em-*/*']\n", "glob-em-only_8nm_p256_swe0.4_nofloor_upany"),
    ("tag: no-crop1\nselect:\n  source: [liconn]\n  exclude: ['*/crop-001*']\n",
     "sel-liconn_glob-no-crop1_8nm_p256_swe0.4_nofloor_upany"),
    ("min_voxels: 1e8\nmax_upsample: 8\nwindow: [1, 99]\n", "8nm_p256_swe0.4_min1e8_up8_win1-99"),
    ("window: [0.1, 99.9]\n", "8nm_p256_swe0.4_nofloor_upany"),       # the default, spelled out
    ("min_voxels: 1e8\nmax_upsample: 8\nwindow: [1, 99]\nnormalize_clip: false\n",
     "8nm_p256_swe0.4_min1e8_up8_win1-99_noclip"),
    ("normalize_clip: false\n", "8nm_p256_swe0.4_nofloor_upany_noclip"),
    ("normalize_clip: true\n", "8nm_p256_swe0.4_nofloor_upany"),      # the default, spelled out
])
def test_unlabeled_names_are_derived_in_a_fixed_order(tmp_path, extra, expected):
    assert load(_recipe(tmp_path, UNLABELED + extra)).derived_name == expected


def test_multiscale_and_labeled_names(tmp_path):
    ms = UNLABELED.replace("ladder_nm: [8]", "ladder_nm: [8, 16, 32]") + "min_voxels: 1e8\nmax_upsample: 16\n"
    assert load(_recipe(tmp_path, ms)).derived_name == "8-16-32nm_p256_swe0.4_min1e8_up16"
    ev = ("kind: labeled\ntitle: t\ncorpus: census-20260901\nladder_nm: [8]\npatch: 256\n"
          "gates:\n  min_gt_density: 0.3\n  budget_gvox: 25\n"
          "volumes:\n  - {store: a/b, name: n, label: l}\n")
    assert load(_recipe(tmp_path, ev)).derived_name == "8nm_p256"
    assert load(_recipe(tmp_path, ev + "crop_regions_to: [512, 512, 512]\n")).derived_name == "8nm_p256_crop512"
    assert load(_recipe(tmp_path, ev + "crop_regions_to: [512, 512, 256]\n")).derived_name == "8nm_p256_crop512x512x256"
    assert load(_recipe(tmp_path, ev + "window: [1, 99]\n")).derived_name == "8nm_p256_win1-99"
    assert (load(_recipe(tmp_path, ev + "crop_regions_to: [512, 512, 512]\nwindow: [1, 99]\n")).derived_name
            == "8nm_p256_crop512_win1-99")
    assert (load(_recipe(tmp_path, ev + "window: [1, 99]\nnormalize_clip: false\n")).derived_name
            == "8nm_p256_win1-99_noclip")


def test_tag_only_where_nothing_could_be_derived(tmp_path):
    """The tag is the one human-written part of a name, so it is allowed exactly where a glob
    selection makes it necessary and refused everywhere a name can be derived instead."""
    with pytest.raises(RecipeError, match="needs a `tag:`"):
        load(_recipe(tmp_path, UNLABELED + "select:\n  include: ['em-*/*']\n"))
    with pytest.raises(RecipeError, match="not allowed here"):        # tokens name themselves
        load(_recipe(tmp_path, UNLABELED + "tag: liconn\nselect:\n  source: [liconn]\n"))
    with pytest.raises(RecipeError, match="not allowed here"):        # nothing to name
        load(_recipe(tmp_path, UNLABELED + "tag: foo\n"))
    with pytest.raises(RecipeError, match="tag must be"):
        load(_recipe(tmp_path, UNLABELED + "tag: Bad_Tag\nselect:\n  include: ['em-*/*']\n"))
    # The same in a labeled recipe: a tag only with a glob selection.
    ev = ("kind: labeled\ntitle: t\ncorpus: census-20260901\nladder_nm: [8]\npatch: 256\ntag: x\n"
          "gates:\n  min_gt_density: 0.3\n  budget_gvox: 25\n"
          "volumes:\n  - {store: a/b, name: n, label: l}\n")
    with pytest.raises(RecipeError, match="not allowed here"):
        load(_recipe(tmp_path, ev))
    with pytest.raises(RecipeError, match="needs a `tag:`"):
        load(_recipe(tmp_path, ev.replace("tag: x\n", "") + "select:\n  include: ['a/*']\n"))


def test_discover_refuses_a_misnamed_recipe(tmp_path):
    """`load` reads a recipe from anywhere; `discover` holds it to its name and says which."""
    d = tmp_path / "unlabeled"
    d.mkdir()
    wrong = d / "singlescale.yaml"
    wrong.write_text(UNLABELED + "min_voxels: 1e8\nmax_upsample: 8\n")
    with pytest.raises(RecipeError, match="8nm_p256_swe0.4_min1e8_up8"):
        discover([wrong])
    right = d / "8nm_p256_swe0.4_min1e8_up8.yaml"
    right.write_text(wrong.read_text())
    assert discover([right])[0].derived_name == "8nm_p256_swe0.4_min1e8_up8"


def test_recipe_directory_is_experiment_then_kind(tmp_path, monkeypatch):
    """Recipes live under recipes/<experiment>/<kind>/ (since 2026-11-01): discover() refuses one whose
    second directory is not its kind, and its config mirrors that directory under configs/."""
    import lmd.recipe as lr

    root = tmp_path / "recipes"
    monkeypatch.setattr(lr, "RECIPE_ROOT", str(root))    # absolute, so tmp_path's tree is recipes/
    name = "8nm_p256_swe0.4_nofloor_upany.yaml"
    for where in ("exp/labeled", "unlabeled/singlescale", "exp"):
        f = root / where / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(UNLABELED)
        with pytest.raises(RecipeError, match="recipes/<experiment>/<kind>"):
            discover([f])
    f = root / "exp" / "unlabeled" / name
    f.parent.mkdir(parents=True)
    f.write_text(UNLABELED)
    r = discover([f])[0]
    assert r.rel_dir.parts == ("exp", "unlabeled")
    assert r.out_path.parent == lr.REPO / lr.OUTPUT_ROOT / "exp" / "unlabeled"
    # outside the tree the directory is not checked, and the output goes to the scratch lane
    outside = tmp_path / "elsewhere" / name
    outside.parent.mkdir()
    outside.write_text(UNLABELED)
    assert discover([outside])[0].rel_dir.parts == ("scratch", "unlabeled")
    # the real tree, which discover() has already held to the rule
    for r in RECIPES:
        assert r.rel_dir.parts[1] == r.kind, f"{r.path} is filed under the wrong kind"


# --- labeled recipes: labels:, box:, size_weighting_exponent ------------------------------------

LABELED = ("kind: labeled\ntitle: t\ncorpus: census-20260901\nladder_nm: [8]\npatch: 256\n"
           "gates:\n  min_gt_density: 0.3\n  budget_gvox: 25\n")


def test_labeled_recipe_takes_volumes_labels_or_both(tmp_path):
    r = load(_recipe(tmp_path, LABELED + "labels: ['*-cell-final', '*-cell-*']\n"))
    assert r.labels == ("*-cell-final", "*-cell-*") and r.volumes == []
    r = load(_recipe(tmp_path, LABELED + "volumes:\n  - {store: a/b, name: n, label: l}\n"
                                         "labels: ['*-cell-*']\n"))
    assert len(r.volumes) == 1 and r.labels == ("*-cell-*",)
    with pytest.raises(RecipeError, match="needs `volumes:`"):
        load(_recipe(tmp_path, LABELED))


@pytest.mark.parametrize("value, needle", [
    ("'*-cell-*'", "non-empty list"), ("[]", "non-empty list"), ("[1]", "non-empty list"),
    ("['*-cell-*', '*-cell-*']", "twice"), ("['*/crop-001']", "no '/'"),
])
def test_labels_rejects_malformed(tmp_path, value, needle):
    with pytest.raises(RecipeError, match=needle):
        load(_recipe(tmp_path, LABELED + f"labels: {value}\n"))


def test_box_and_sampling_exponent_are_optional_and_named(tmp_path):
    """Both change what a config contains, so both are in the name -- and only when set, which
    keeps every existing labeled config's name unchanged."""
    base = LABELED + "labels: ['*-mitochondria-*']\n"
    r = load(_recipe(tmp_path, base))
    assert r.box == "nonzero" and r.size_weighting_exponent is None
    assert r.derived_name == "8nm_p256" and "size_weighting_exponent" not in r.globals()
    r = load(_recipe(tmp_path, base + "box: label_array\nsize_weighting_exponent: 0.4\n"))
    assert r.derived_name == "8nm_p256_swe0.4_arraybox"
    assert list(r.globals())[0] == "size_weighting_exponent"
    assert r.globals()["size_weighting_exponent"] == 0.4
    with pytest.raises(RecipeError, match="box must be one of"):
        load(_recipe(tmp_path, base + "box: array\n"))
    with pytest.raises(RecipeError, match="size_weighting_exponent"):
        load(_recipe(tmp_path, base + "size_weighting_exponent: 3\n"))


def _census(*stores):
    """A synthetic census of (store name, label groups)."""
    from lmd.corpus import Census, Store
    return Census(name="census-test", path=None, stores=[
        Store(name=n, path=None, image_key="raw", format="zarr3", dtype="uint8", axes="zyx",
              voxels=1, n_channels=1, spatial_axes="zyx", shape=(1, 1, 1),
              voxel_nm=(8.0, 8.0, 8.0), labels=tuple(labels))
        for n, labels in stores])


CENSUS = _census(
    ("liconn-dg/crop-001", ["manual_gt-cell-final", "manual_gt-cell-snap_07072026"]),
    ("em-fish/crop-001", ["proofread-cell-seg"]),
    ("em-fly/crop-001", ["auto_pred-cell-model", "proofread-cell-v1"]),
    ("em-fly/crop-002", ["auto_pred-cell-model"]),
    ("em-odd/crop-001", ["output"]),
    ("exm-fly10/crop-001", ["manual_gt-cell-a", "manual_gt-cell-b"]),
    ("em-mito/crop-001", ["public_gt-mitochondria-v6"]),
)


def test_the_earliest_matching_pattern_decides_and_only_ground_truth_is_matched(tmp_path):
    r = load(_recipe(tmp_path, LABELED + "labels: ['*-cell-final', '*-cell-*']\n"
                     "rejected:\n  - {what: fly10, why: two annotators, specimens: [exm-fly10]}\n"))
    sel = select_by_labels(r, CENSUS)
    assert [(v.store, v.label, v.pattern) for v in sel.volumes] == [
        ("liconn-dg/crop-001", "manual_gt-cell-final", "*-cell-final"),
        ("em-fish/crop-001", "proofread-cell-seg", "*-cell-*"),
        ("em-fly/crop-001", "proofread-cell-v1", "*-cell-*"),       # auto_pred ignored
    ]
    assert all(v.name == v.store and not v.is_subbox for v in sel.volumes)
    assert sel.rejected == ["exm-fly10/crop-001"] and sel.problems == []


def test_two_matches_under_the_deciding_pattern_stop_the_build(tmp_path):
    sel = select_by_labels(load(_recipe(tmp_path, LABELED + "labels: ['*-cell-*']\n")), CENSUS)
    assert len(sel.problems) == 1
    assert "liconn-dg/crop-001" in sel.problems[0] and "exm-fly10/crop-001" in sel.problems[0]


def test_a_pattern_matching_no_ground_truth_is_a_problem(tmp_path):
    """A typo, or a pattern for model output: the census is pinned, so it can never match."""
    r = load(_recipe(tmp_path, LABELED + "labels: ['*-cell-final', '*-cell-model', 'output']\n"))
    assert select_by_labels(r, CENSUS).problems == [
        "labels: '*-cell-model' matches no ground-truth label group in census-test",
        "labels: 'output' matches no ground-truth label group in census-test"]


def test_listed_stores_keep_their_entry_and_quarantine_is_respected(tmp_path):
    """A listed store is never pattern-matched, even when its specimen is rejected: the listing is
    the explicit choice. Quarantine applies to what the patterns select."""
    from lmd.corpus import Quarantined
    r = load(_recipe(tmp_path, LABELED
                     + "volumes:\n  - {store: exm-fly10/crop-001, name: fly10, label: manual_gt-cell-a}\n"
                     + "labels: ['*-cell-final', '*-cell-seg', '*-cell-v1']\n"
                     + "rejected:\n  - {what: fly10, why: listed instead, specimens: [exm-fly10]}\n"))
    q = [Quarantined(match="em-fly/*", reason="mid-ingest", since="2026-09-28", ask="x")]
    sel = select_by_labels(r, CENSUS, q)
    assert [v.store for v in sel.volumes] == ["liconn-dg/crop-001", "em-fish/crop-001"]
    assert sel.quarantined == ["em-fly/crop-001"] and sel.rejected == [] and sel.problems == []
    assert [v.name for v in r.volumes] == ["fly10"]


def test_a_listed_name_that_clashes_with_a_selected_store_is_a_problem(tmp_path):
    r = load(_recipe(tmp_path, LABELED
                     + "volumes:\n  - {store: liconn-dg/crop-001, name: em-fish/crop-001, "
                       "label: manual_gt-cell-final}\n"
                     + "labels: ['*-cell-seg']\n"))
    assert "em-fish/crop-001" in select_by_labels(r, CENSUS).problems[0]


def test_patch_probes_defaults_to_the_gates_default(tmp_path):
    """A recipe that omits patch_probes gets Gates' default. The loader once kept its own default
    of 4 after Gates moved to 16, so every v3 labeled config was gated on 4 patches."""
    r = load(_recipe(tmp_path, LABELED + "labels: ['*-cell-*']\n"))
    assert r.gates.patch_probes == Gates.patch_probes == 16


def test_fit_patch_is_a_strict_boolean_gate(tmp_path):
    base = LABELED.replace("  budget_gvox: 25\n", "  budget_gvox: 25\n  fit_patch: {}\n") + "labels: ['*-cell-*']\n"
    assert load(_recipe(tmp_path, base.format("true"))).gates.fit_patch is True
    assert load(_recipe(tmp_path, LABELED + "labels: ['*-cell-*']\n")).gates.fit_patch is False
    with pytest.raises(RecipeError, match="fit_patch"):
        load(_recipe(tmp_path, base.format("yes please")))


# --- external -------------------------------------------------------------------------------

def test_external_defaults_to_the_stores_of_data(tmp_path):
    """Omitted, a recipe takes LMD's stores only, as every recipe did before the key existed. true
    is a choice of data: it leads the name, and it is not a miao global."""
    r = load(_recipe(tmp_path, UNLABELED))
    assert r.external is False and r.derived_name == "8nm_p256_swe0.4_nofloor_upany"
    r = load(_recipe(tmp_path, UNLABELED + "external: true\n"))
    assert r.external is True and "external" not in r.globals()
    assert r.derived_name == "ext_8nm_p256_swe0.4_nofloor_upany"
    r = load(_recipe(tmp_path, UNLABELED + "external: true\nselect:\n  modality: [em]\n"
                                         "window: [1, 99]\nnormalize_clip: false\n"))
    assert r.derived_name == "ext_sel-em_8nm_p256_swe0.4_nofloor_upany_win1-99_noclip"


@pytest.mark.parametrize("value", ["1", "'true'", "[true]", "all"])
def test_external_rejects_non_booleans(tmp_path, value):
    with pytest.raises(RecipeError, match="external must be"):
        load(_recipe(tmp_path, UNLABELED + f"external: {value}\n"))


def test_external_is_unlabeled_only(tmp_path):
    with pytest.raises(RecipeError, match="unknown key"):
        load(_recipe(tmp_path, LABELED + "volumes:\n  - {store: a/b, name: n, label: l}\n"
                                         "external: true\n"))


def test_cache_bytes_is_no_longer_a_recipe_key(tmp_path):
    """miao 0.6.0 moved the setting into `tensorstore_context` and refuses a config that carries
    `cache_bytes`, so a recipe that sets it is told so rather than building an unloadable config."""
    with pytest.raises(RecipeError, match="no longer a recipe key"):
        load(_recipe(tmp_path, UNLABELED + "cache_bytes: 1073741824\n"))
