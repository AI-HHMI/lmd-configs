"""lmd.gt's box mapping, on synthetic metadata: no store is opened.

Each case is a metadata convention found in the corpus. The mapping has got every one of them wrong
at some point: coarse-level translations without the outer transform (ExM, 2026-09-23), and an image
origin ignored (cns-mito-gt-v6 crops, 2026-09-28).
"""
from __future__ import annotations

import numpy as np

from lmd.gt import label_box_to_image, level_transform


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
