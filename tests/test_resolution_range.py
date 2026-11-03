"""Recipes with `resolution_range_nm`: one voxel size drawn per patch, clipped per volume.

Fast: no store is opened. The coarse-end search is tested in test_probe.py.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from lmd.build_unlabeled import fine_end
from lmd.describe import band_share
from lmd.recipe import RecipeError, load

UNLABELED = ("kind: unlabeled\ntitle: t\ncorpus: census-20260901\n"
             "resolution_range_nm: [4, 16]\npatch: 256\nsize_weighting_exponent: 0.4\n")
LABELED = ("kind: labeled\ntitle: t\ncorpus: census-20260901\nresolution_range_nm: [4, 16]\n"
           "patch: 256\ngates:\n  min_gt_density: 0.3\n  budget_gvox: 25\nlabels: ['*-cell-*']\n")


def _recipe(tmp_path, text):
    f = tmp_path / "r.yaml"
    f.write_text(text)
    return f


def test_a_range_is_named_and_emitted_as_resolution_sampling(tmp_path):
    r = load(_recipe(tmp_path, UNLABELED + "min_voxels: 1e8\nmax_upsample: 8\n"))
    assert r.derived_name == "4to16nm_p256_swe0.4_min1e8_up8"
    assert r.scale_class == "sampled" and r.ladder_nm == []
    g = r.globals()
    assert "resolutions" not in g
    assert g["resolution_sampling"] == {"strategy": "log_uniform", "ranges": [[[4.0], [16.0]]],
                                        "n_scales": 1}


def test_a_labeled_range_names_its_cap_only_when_set(tmp_path):
    assert load(_recipe(tmp_path, LABELED)).derived_name == "4to16nm_p256"
    r = load(_recipe(tmp_path, LABELED + "max_upsample: 8\n"))
    assert r.derived_name == "4to16nm_p256_up8" and r.max_upsample == (8.0, 8.0, 8.0)


@pytest.mark.parametrize("text, needle", [
    (UNLABELED + "ladder_nm: [8]\n", "exactly one"),
    (UNLABELED.replace("resolution_range_nm: [4, 16]\n", ""), "exactly one"),
    (UNLABELED.replace("[4, 16]", "[16, 4]"), "0 < lo < hi"),
    (UNLABELED.replace("[4, 16]", "[8, 8]"), "0 < lo < hi"),
    (UNLABELED.replace("[4, 16]", "[0, 16]"), "0 < lo < hi"),
    (UNLABELED.replace("[4, 16]", "[4]"), "0 < lo < hi"),
    (LABELED.replace("resolution_range_nm: [4, 16]", "ladder_nm: [8]") + "max_upsample: 8\n",
     "needs resolution_range_nm"),
    (LABELED.replace("  budget_gvox: 25\n", "  budget_gvox: 25\n  fit_patch: true\n"),
     "do not combine"),
    (LABELED + "crop_regions_to: [512, 512, 512]\n", "not implemented"),
])
def test_bad_range_recipes_are_refused(tmp_path, text, needle):
    with pytest.raises(RecipeError, match=needle):
        load(_recipe(tmp_path, text))


def _store(voxel_zyx):
    return SimpleNamespace(spatial_axes="zyx", voxel_nm=list(voxel_zyx))


@pytest.mark.parametrize("voxel_zyx, cap, want", [
    ((8, 8, 8), (8, 8, 8), 4.0),          # fine enough: the recipe's own fine end
    ((40, 4, 4), (8, 8, 8), 5.0),         # 40 nm z under a cap of 8 cannot go below 5 nm
    ((35, 4, 4), (8, 8, 8), 4.375),
    ((100, 4, 4), (8, 8, 8), 12.5),
    ((40, 4, 4), (8, 8, 16), 4.0),        # the cap is per axis, x y z
    ((40, 4, 4), None, 4.0),              # no cap, no clipping
])
def test_fine_end_rises_to_native_over_cap(voxel_zyx, cap, want):
    assert fine_end(_store(voxel_zyx), 4.0, 16.0, cap) == want


def test_fine_end_never_breaks_the_cap_by_rounding():
    fine = fine_end(_store((10.000001, 1, 1)), 0.5, 16.0, (3, 3, 3))
    assert 10.000001 / fine <= 3 and fine == math.ceil(10.000001 / 3 * 1e6) / 1e6


def test_band_shares_of_a_log_uniform_draw():
    edges = [4 * 4 ** (k / 4) for k in range(5)]
    whole = [band_share((4.0, 16.0), a, b, closed=k == 3)
             for k, (a, b) in enumerate(zip(edges, edges[1:]))]
    assert whole == pytest.approx([0.25] * 4)
    assert band_share((8.0, 16.0), 4.0, 8.0) == 0.0
    assert band_share((8.0, 16.0), 8.0, 16.0) == pytest.approx(1.0)
    assert band_share((16.0, 16.0), 8.0, 16.0) == 0.0               # half-open ...
    assert band_share((16.0, 16.0), 8.0, 16.0, closed=True) == 1.0  # ... except the last band
