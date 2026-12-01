"""lmd.gt's box mapping and measurement, on synthetic metadata and arrays: no store is opened.

Each mapping case is a metadata convention found in the corpus. The mapping has got every one of
them wrong at some point: coarse-level translations without the outer transform (ExM, 2026-09-23),
and an image origin ignored (cns-mito-gt-v6 crops, 2026-09-28). The measurement cases are for the
level that is counted on: until 2026-12-01 it was the coarse level that locates the labels.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from lmd import gt
from lmd.gt import label_box_to_image, level_transform, refine, scan


def _ms(levels, outer=None, axes="zyx"):
    """A minimal OME-NGFF multiscales: `levels` is [(scale, translation or None), ...]."""
    ds = []
    for i, (s, t) in enumerate(levels):
        ct = [{"type": "scale", "scale": list(s)}]
        if t is not None:
            ct.append({"type": "translation", "translation": list(t)})
        ds.append({"path": f"s{i}", "coordinateTransformations": ct})
    ms = {"axes": [{"name": a, "type": "space"} for a in axes], "datasets": ds}
    if outer:
        ms["coordinateTransformations"] = outer
    return ms


def box(lo, hi, read_shape, lab0_shape, lab0, img_shape, img0):
    lo0, hi0, how = label_box_to_image(lo, hi, read_shape, lab0_shape, lab0, img_shape, img0)
    return [list(map(int, lo0)), list(map(int, hi0))], how


def test_outer_transform_composes_into_the_translation_too():
    """physical = outer_scale * (scale * i + translation) + outer_translation."""
    ms = _ms([([16, 16, 16], [4, 4, 4])],
             outer=[{"type": "scale", "scale": [0.0625] * 3},
                    {"type": "translation", "translation": [10, 20, 30]}])
    scale, trans = level_transform(ms, 0)
    assert scale == [1.0, 1.0, 1.0]
    assert trans == [10.25, 20.25, 30.25]


def test_no_translation_anywhere_is_none():
    assert level_transform(_ms([([8, 8, 8], None)]), 0) == ([8.0, 8.0, 8.0], None)


def test_label_spanning_its_image_uses_the_shape_ratio():
    """Read at level 2 (4x coarser): the box scales by shapes, whatever the scales say."""
    got, how = box([10, 20, 5], [30, 40, 15], [100, 100, 25], [400, 400, 100],
                   ([8, 8, 8], None), [400, 400, 100], ([8, 8, 8], None))
    assert how == "shape-ratio"
    assert got == [[40, 80, 20], [120, 160, 60]]


def test_a_wrong_scale_on_a_spanning_label_does_not_matter():
    """Trap 1: a label level 0 that claims the coarser level's scale must not shrink the box."""
    got, _ = box([10, 20, 5], [30, 40, 15], [100, 100, 25], [400, 400, 100],
                 ([32, 32, 32], None), [400, 400, 100], ([8, 8, 8], None))
    assert got == [[40, 80, 20], [120, 160, 60]]


def test_crop_of_a_larger_volume_that_says_so_in_both_image_and_label():
    """Trap 4, the cns-mito-gt-v6 convention: image and label level 0 both record the crop's
    offset in the whole CNS. The label spans the store, so the box stays inside it."""
    offset = [70656.0, 264192.0, 301056.0]
    got, how = box([5, 6, 7], [300, 400, 380], [384, 512, 384], [384, 512, 384],
                   ([8, 8, 8], offset), [384, 512, 384], ([8, 8, 8], offset))
    assert how == "shape-ratio"
    assert got == [[5, 6, 7], [300, 400, 380]]


def test_expansion_factor_in_the_outer_transform():
    """Trap 3, the ExM convention: the outer scale holds 1/32 and coarse levels carry half-voxel
    translations. Only level 0 locates the label, so the box is the level-3 box times 8."""
    outer = [{"type": "scale", "scale": [0.03125] * 3}]
    lab = _ms([([150, 150, 400], None), ([1200, 1200, 3200], [525, 525, 1400])], outer=outer)
    img = _ms([([150, 150, 400], None)], outer=outer)
    got, how = box([114, 114, 44], [174, 174, 59], [288, 288, 60], [2304, 2304, 480],
                   level_transform(lab, 0), [2304, 2304, 480], level_transform(img, 0))
    assert how == "shape-ratio"
    assert got == [[912, 912, 352], [1392, 1392, 472]]


def test_annotated_crop_at_an_offset_maps_through_physical_coordinates():
    """The CellMap convention: a 2 nm label crop at an offset inside a 4 nm image. Its first
    voxel's lower edge is at 999 nm, inside image voxel 250 (998-1002 nm); its last voxel's upper
    edge is at 1799 nm, inside image voxel 450 -- so the box is [250, 451)."""
    got, how = box([0, 0, 0], [400, 400, 400], [400, 400, 400], [400, 400, 400],
                   ([2, 2, 2], [1000, 2000, 3000]), [5000, 5000, 5000], ([4, 4, 4], None))
    assert how == "translation"
    assert got == [[250, 500, 750], [451, 701, 951]]


def test_an_offset_crop_read_at_a_coarse_level_goes_through_its_own_level_zero():
    """Read at level 1 (2x coarser than the crop's level 0): the pyramid step uses shapes."""
    full, _ = box([0, 0, 0], [400, 400, 400], [400, 400, 400], [400, 400, 400],
                  ([2, 2, 2], [1000, 2000, 3000]), [5000, 5000, 5000], ([4, 4, 4], None))
    coarse, _ = box([0, 0, 0], [200, 200, 200], [200, 200, 200], [400, 400, 400],
                    ([2, 2, 2], [1000, 2000, 3000]), [5000, 5000, 5000], ([4, 4, 4], None))
    assert coarse == full


def test_box_is_clipped_to_the_image():
    got, _ = box([0, 0, 0], [400, 400, 400], [400, 400, 400], [400, 400, 400],
                 ([2, 2, 2], [9000, 9000, 9000]), [2400, 2400, 2400], ([4, 4, 4], None))
    assert got == [[2250, 2250, 2250], [2400, 2400, 2400]]
    assert np.all(np.array(got[1]) <= 2400)


# --- what is counted, and on which level ----------------------------------------------------------

def _thick_and_thin():
    """A 64^3 label array (zyx): a thick cube that every level of a strided pyramid keeps, and
    three one-voxel lines on odd coordinates that drop out of every coarser level. The lines pass
    through the cube and reach well past it, as neurites leave a cell body."""
    a = np.zeros((64, 64, 64), np.uint64)
    a[16:32, 16:32, 16:32] = 1
    a[5:60, 21, 21] = 2
    a[21, 3:55, 23] = 3
    a[25, 27, 2:62] = 4
    return a


TRUE_LO, TRUE_HI, TRUE_NONZERO = [5, 3, 2], [60, 55, 62], 16 ** 3 + 39 + 36 + 44


def test_scan_gives_the_extent_the_count_and_the_ids_of_a_box():
    a = _thick_and_thin()
    lo, hi, n, ids = scan(a, [0, 0, 0], a.shape)
    assert (list(lo), list(hi), n, ids) == (TRUE_LO, TRUE_HI, TRUE_NONZERO, {1, 2, 3, 4})
    lo, hi, n, ids = scan(a, [16, 16, 16], [20, 21, 21])        # a corner of the cube, no line in it
    assert (list(lo), list(hi), n, ids) == ([16, 16, 16], [20, 21, 21], 4 * 5 * 5, {1})
    lo, hi, n, ids = scan(a, [61, 0, 0], [64, 64, 64])          # no label
    assert (list(lo), list(hi), n, ids) == ([0, 0, 0], [0, 0, 0], 0, set())


def test_scan_reads_in_slabs_without_changing_the_answer(monkeypatch):
    rng = np.random.default_rng(0)
    a = rng.integers(1, 6, (33, 17, 9)).astype(np.uint64) * (rng.random((33, 17, 9)) < 0.3)
    lo, hi, n, ids = scan(a, [2, 1, 0], [31, 17, 8])
    monkeypatch.setattr(gt, "SLAB", 200)                        # one plane of 16 x 8 at a time
    lo1, hi1, n1, ids1 = scan(a, [2, 1, 0], [31, 17, 8])
    assert (list(lo), list(hi), n, ids) == (list(lo1), list(hi1), n1, ids1)
    part = a[2:31, 1:17, 0:8]
    assert n == np.count_nonzero(part) and ids == set(np.unique(part[part != 0]).tolist())


def test_refine_follows_labels_past_the_box_a_coarse_level_showed():
    """The coarse level saw the cube only. The lines touch the edge of what is read around it, so
    each side they leave by is extended until they end."""
    a = _thick_and_thin()
    lo, hi, n, ids = refine(a, [16, 16, 16], [32, 32, 32], [4, 4, 4])
    assert (list(lo), list(hi), n, ids) == (TRUE_LO, TRUE_HI, TRUE_NONZERO, {1, 2, 3, 4})


def _pyramid(monkeypatch, level0):
    """measure_whole on a strided three-level pyramid of `level0`, located on its coarsest level."""
    ms = _ms([([8, 8, 8], None), ([16, 16, 16], None), ([32, 32, 32], None)])
    levels = {"s0": level0, "s1": level0[::2, ::2, ::2], "s2": level0[::4, ::4, ::4]}
    frame = gt._Frame(store=Path("store"), grp=Path("store/labels/x"), ms=ms, lab_axes="zyx",
                      lab0=level_transform(ms, 0), img_shape=[64, 64, 64], img0=([8, 8, 8], None),
                      image_axes="zyx", image_shape=[64, 64, 64])
    monkeypatch.setattr(gt, "_label_frame", lambda store_name, label: frame)
    monkeypatch.setattr(gt, "open_rel", lambda store, grp, rel: levels[rel])
    monkeypatch.setattr(gt, "MAX_ELEMENTS", 16 ** 3)            # only s2 is small enough to read whole


def test_measure_whole_measures_on_level_zero_what_a_coarse_level_located(monkeypatch):
    """The coarse level holds the cube alone: one object, 100% dense, in a 16^3 box. Level 0 holds
    four objects in a box that reaches as far as the lines do."""
    _pyramid(monkeypatch, _thick_and_thin())
    rec = gt.measure_whole("store", "x")
    assert (rec["level"], rec["located_level"], rec["located_by"]) == (0, 2, "shape-ratio")
    assert rec["bbox_xyz"] == [[2, 62], [3, 55], [5, 60]]
    assert rec["instances"] == 4
    assert rec["fg"] == TRUE_NONZERO / (55 * 52 * 60)


def test_measure_whole_falls_back_to_the_finest_level_whose_box_fits(monkeypatch):
    """A box of more than MAX_COUNTED voxels on level 0 is measured on the next level that holds
    it; here that is s1, which has lost the lines as well."""
    _pyramid(monkeypatch, _thick_and_thin())
    monkeypatch.setattr(gt, "MAX_COUNTED", 1000)                # the 16^3 box: 4096 on s0, 512 on s1
    rec = gt.measure_whole("store", "x")
    assert (rec["level"], rec["located_level"]) == (1, 2)
    assert rec["bbox_xyz"] == [[16, 32], [16, 32], [16, 32]]
    assert (rec["instances"], rec["fg"]) == (1, 1.0)


def test_measure_whole_of_an_empty_label_is_an_empty_box(monkeypatch):
    _pyramid(monkeypatch, np.zeros((64, 64, 64), np.uint64))
    rec = gt.measure_whole("store", "x")
    assert (rec["bbox_xyz"], rec["fg"], rec["instances"]) == ([[0, 0], [0, 0], [0, 0]], 0.0, 0)
