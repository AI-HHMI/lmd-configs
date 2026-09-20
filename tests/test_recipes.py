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
    """Every volume an eval scores is known to the pretraining builder. It either reports the
    volume as an overlap in the config header or, under `hold_out_eval_volumes: true`, drops
    it -- but it can never simply not know about it."""
    held = eval_holdout(RECIPES)
    for r in RECIPES:
        if r.kind == "eval":
            for v in r.volumes:
                assert v.store in held, f"{v.store} is evaluated but unknown to the builder"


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
    r = load(_recipe(tmp_path, PRETRAIN + "tag: no-raw\nselect:\n  source: [liconn, flyliconn]\n"
                                          "  exclude: ['*/crop-001_raw']\n"))
    assert r.select == Selection(source=("liconn", "flyliconn"), exclude=("*/crop-001_raw",))
    assert r.derived_name.startswith("sel-liconn-flyliconn_glob-no-raw_")
    for key in ("select", "tag"):
        assert key not in r.globals(), f"{key} is a builder input, not a miao setting"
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


# --- max_upsample / hold_out_eval_volumes -------------------------------------------------

def test_resolution_cap_and_holdout_default_off(tmp_path):
    """Both keys default to what every recipe meant before they existed: no cap, no holdout."""
    r = load(_recipe(tmp_path, PRETRAIN))
    assert r.max_upsample is None and r.hold_out_eval_volumes is False
    assert "max_upsample" not in r.globals() and "hold_out_eval_volumes" not in r.globals(), (
        "these are builder inputs, not miao settings")


def test_resolution_cap_scalar_and_per_axis(tmp_path):
    assert load(_recipe(tmp_path, PRETRAIN + "max_upsample: 8\n")).max_upsample == (8.0, 8.0, 8.0)
    assert load(_recipe(tmp_path, PRETRAIN + "max_upsample: [4, 4, 8]\n")).max_upsample == (4.0, 4.0, 8.0)
    assert load(_recipe(tmp_path, PRETRAIN + "max_upsample: 0.5\n")).max_upsample == (0.5,) * 3


@pytest.mark.parametrize("value", ["0", "-2", "[4, 4]", "[4, 4, 4, 4]", "[4, 0, 4]", "eight",
                                   "true", "[4, 4, x]"])
def test_resolution_cap_rejects_malformed(tmp_path, value):
    with pytest.raises(RecipeError, match="max_upsample"):
        load(_recipe(tmp_path, PRETRAIN + f"max_upsample: {value}\n"))


def test_holdout_flag_parses_and_is_strictly_boolean(tmp_path):
    assert load(_recipe(tmp_path, PRETRAIN + "hold_out_eval_volumes: true\n")).hold_out_eval_volumes
    with pytest.raises(RecipeError, match="hold_out_eval_volumes"):
        load(_recipe(tmp_path, PRETRAIN + "hold_out_eval_volumes: yes please\n"))


def test_too_coarse_is_judged_per_axis_on_the_actual_ladder():
    """The cap compares native voxel with the finest rung on each of x, y, z after mapping the
    store's own axis order to xyz, and names the axis that fails worst."""
    from lmd.build_pretraining import too_coarse, voxel_xyz
    from lmd.corpus import Store

    def store(spatial_axes, voxel_nm):
        return Store(name="p/c", path=None, image_key="raw", zarr_version="zarr3", dtype="uint8",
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
    ("min_voxels: 2.5e8\nmax_upsample: [4, 4, 8]\nhold_out_eval_volumes: true\n"
     "on_missing_window: drop\nsearch_margin: 1.5\n",
     "8nm_p256_swe0.4_min2.5e8_up4x4x8_heldout_provisional_margin1.5"),
    ("select:\n  source: [liconn, flyliconn]\n", "sel-liconn-flyliconn_8nm_p256_swe0.4_nofloor_upany"),
    ("select:\n  modality: [exm]\n  species: [mouse]\n  source: [liconn]\n",
     "sel-exm-mouse-liconn_8nm_p256_swe0.4_nofloor_upany"),
    ("tag: em-only\nselect:\n  include: ['em-*/*']\n", "glob-em-only_8nm_p256_swe0.4_nofloor_upany"),
    ("tag: no-crop1\nselect:\n  source: [liconn]\n  exclude: ['*/crop-001*']\n",
     "sel-liconn_glob-no-crop1_8nm_p256_swe0.4_nofloor_upany"),
])
def test_pretraining_names_are_derived_in_a_fixed_order(tmp_path, extra, expected):
    assert load(_recipe(tmp_path, PRETRAIN + extra)).derived_name == expected


def test_multiscale_and_eval_names(tmp_path):
    ms = PRETRAIN.replace("ladder_nm: [8]", "ladder_nm: [8, 16, 32]") + "min_voxels: 1e8\nmax_upsample: 16\n"
    assert load(_recipe(tmp_path, ms)).derived_name == "8-16-32nm_p256_swe0.4_min1e8_up16"
    ev = ("kind: eval\ntitle: t\ncorpus: census-20260901\nladder_nm: [8]\npatch: 256\n"
          "gates:\n  min_gt_density: 0.3\n  budget_gvox: 25\n"
          "volumes:\n  - {store: a/b, name: n, label: l}\n")
    assert load(_recipe(tmp_path, ev)).derived_name == "8nm_p256"
    assert load(_recipe(tmp_path, ev + "crop_regions_to: [512, 512, 512]\n")).derived_name == "8nm_p256_crop512"
    assert load(_recipe(tmp_path, ev + "crop_regions_to: [512, 512, 256]\n")).derived_name == "8nm_p256_crop512x512x256"


def test_tag_only_where_nothing_could_be_derived(tmp_path):
    """The tag is the one human-written part of a name, so it is allowed exactly where a glob
    selection makes it necessary and refused everywhere a name can be derived instead."""
    with pytest.raises(RecipeError, match="needs a `tag:`"):
        load(_recipe(tmp_path, PRETRAIN + "select:\n  include: ['em-*/*']\n"))
    with pytest.raises(RecipeError, match="not allowed here"):        # tokens name themselves
        load(_recipe(tmp_path, PRETRAIN + "tag: liconn\nselect:\n  source: [liconn]\n"))
    with pytest.raises(RecipeError, match="not allowed here"):        # nothing to name
        load(_recipe(tmp_path, PRETRAIN + "tag: foo\n"))
    with pytest.raises(RecipeError, match="tag must be"):
        load(_recipe(tmp_path, PRETRAIN + "tag: Bad_Tag\nselect:\n  include: ['em-*/*']\n"))
    ev = ("kind: eval\ntitle: t\ncorpus: census-20260901\nladder_nm: [8]\npatch: 256\ntag: x\n"
          "gates:\n  min_gt_density: 0.3\n  budget_gvox: 25\n"
          "volumes:\n  - {store: a/b, name: n, label: l}\n")
    with pytest.raises(RecipeError, match="not an eval key"):
        load(_recipe(tmp_path, ev))


def test_discover_refuses_a_misnamed_recipe(tmp_path):
    """`load` reads a recipe from anywhere; `discover` holds it to its name and says which."""
    d = tmp_path / "pretraining"
    d.mkdir()
    wrong = d / "singlescale.yaml"
    wrong.write_text(PRETRAIN + "min_voxels: 1e8\nmax_upsample: 8\n")
    with pytest.raises(RecipeError, match="8nm_p256_swe0.4_min1e8_up8"):
        discover([wrong])
    right = d / "8nm_p256_swe0.4_min1e8_up8.yaml"
    right.write_text(wrong.read_text())
    assert discover([right])[0].derived_name == "8nm_p256_swe0.4_min1e8_up8"


def test_recipe_directory_agrees_with_kind(tmp_path):
    d = tmp_path / "recipes" / "eval"
    d.mkdir(parents=True)
    f = d / "8nm_p256_swe0.4_nofloor_upany.yaml"
    f.write_text(PRETRAIN)
    # outside the repo tree the directory is not checked (rel_dir falls back to the kind) ...
    assert discover([f])[0].kind == "pretraining"
    # ... inside it, the top-level directory must be the kind and the second the scale class:
    # exercised on the real tree, where discover() has already enforced both
    for r in RECIPES:
        assert r.rel_dir.parts[0] == r.kind, f"{r.path} is filed under the wrong kind"
        assert r.rel_dir.parts[1] == r.scale_class, f"{r.path} is filed under the wrong scale class"
        assert r.scale_class == ("singlescale" if len(r.ladder_nm) == 1 else "multiscale")


def test_single_and_multi_scale_never_share_a_directory():
    """A single-scale and a multi-scale model have incompatible input contracts, so their recipes
    and configs are kept apart at the second directory level, for both kinds."""
    dirs = {}
    for r in RECIPES:
        dirs.setdefault(r.path.parent, set()).add(r.scale_class)
    mixed = {str(d): sorted(v) for d, v in dirs.items() if len(v) > 1}
    assert not mixed, f"directories holding both scale classes: {mixed}"
    assert {r.scale_class for r in RECIPES} == {"singlescale", "multiscale"}
