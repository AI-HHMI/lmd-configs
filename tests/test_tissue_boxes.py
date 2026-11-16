"""corpus/tissue_boxes.yaml: well formed, inside its stores, and written in each config's axis order.

Fast: no store is opened. A box is checked against the shape the census recorded for its store.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from lmd.build_unlabeled import tissue_region
from lmd.corpus import REPO, Store, load_census, load_tissue_boxes

NEWEST = sorted(p.stem for p in (REPO / "corpus").glob("census-*.csv"))[-1]
BOX = {"x": (10, 20), "y": (30, 50), "z": (60, 90)}


def _store(shape=(100, 200, 300), voxel_nm=(8.0, 8.0, 8.0)):
    """A census row's store, stored zyx: shape and voxel size are in that order, as the census has them."""
    return Store(name="em-test-store/crop-001", path=Path("/nonexistent"), image_key="raw",
                 zarr_version="zarr3", dtype="uint8", axes="zyx", voxels=int(np.prod(shape)),
                 n_channels=1, spatial_axes="zyx", shape=shape, voxel_nm=voxel_nm, labels=())


def test_committed_boxes_are_well_formed():
    assert load_tissue_boxes(), "corpus/tissue_boxes.yaml holds no box"


def test_committed_boxes_lie_inside_their_stores():
    """Against the newest census, the one the next bump builds from."""
    stores = load_census(NEWEST).by_name()
    for name, boxes in load_tissue_boxes().items():
        assert name in stores, f"{name} is not in {NEWEST}"
        for box in boxes:
            tissue_region(stores[name], box, "xyz")      # refuses a box that leaves its store


def test_box_is_written_in_the_configs_axis_order():
    """miao reads a bounding_box in output_axes order: lcxyz here, lczyx in mia-evals."""
    assert tissue_region(_store(), BOX, "xyz")[0] == [[10, 20], [30, 50], [60, 90]]
    assert tissue_region(_store(), BOX, "zyx")[0] == [[60, 90], [30, 50], [10, 20]]


def test_box_is_sized_by_itself_not_by_its_store():
    """The size floor and the ladder search judge the box: its voxels, and its extent per x, y, z."""
    _, voxels, extent = tissue_region(_store(voxel_nm=(31.25, 4.9, 4.9)), BOX, "xyz")
    assert voxels == 10 * 20 * 30
    assert extent.tolist() == pytest.approx([10 * 4.9, 20 * 4.9, 30 * 31.25])


def test_box_leaving_its_store_is_refused():
    with pytest.raises(SystemExit, match="leaves the store"):
        tissue_region(_store(), {**BOX, "x": (10, 301)}, "xyz")


ENTRY = {"x": [10, 20], "y": [30, 50], "z": [60, 90], "since": "2026-10-23", "how": "measured"}


@pytest.mark.parametrize("entry, needle", [
    ([[10, 20], [30, 50], [60, 90]], "expected a mapping"),     # axes unnamed: order is ambiguous
    ({k: v for k, v in ENTRY.items() if k != "z"}, "z must be"),
    ({**ENTRY, "z": [90, 60]}, "z must be"),
    ({**ENTRY, "z": [60.0, 90.0]}, "z must be"),
    ({k: v for k, v in ENTRY.items() if k != "how"}, "`how` is required"),
    ({**ENTRY, "t": [0, 1]}, "unknown key"),
])
def test_malformed_entries_are_refused(tmp_path, entry, needle):
    path = tmp_path / "tissue_boxes.yaml"
    path.write_text(yaml.safe_dump({"em-test-store/crop-001": entry}))
    with pytest.raises(SystemExit, match=needle):
        load_tissue_boxes(path)


SEVERAL = {"boxes": [{"x": [0, 10], "y": [0, 10], "z": [0, 10]},
                     {"x": [10, 30], "y": [0, 10], "z": [0, 10]}],
           "since": "2026-11-16", "how": "measured"}


def test_an_entry_may_hold_several_boxes(tmp_path):
    """One box goes on the entry; a volume whose tissue no single box covers lists two or more
    under `boxes:`. Either way the loader returns a list, so a caller has one case to handle."""
    path = tmp_path / "tissue_boxes.yaml"
    path.write_text(yaml.safe_dump({"em-test-store/crop-001": ENTRY, "em-test-store/full": SEVERAL}))
    boxes = load_tissue_boxes(path)
    assert boxes["em-test-store/crop-001"] == [BOX]
    assert boxes["em-test-store/full"] == [{"x": (0, 10), "y": (0, 10), "z": (0, 10)},
                                           {"x": (10, 30), "y": (0, 10), "z": (0, 10)}]


@pytest.mark.parametrize("entry, needle", [
    ({**SEVERAL, "boxes": SEVERAL["boxes"][:1]}, "two or more"),            # one box: on the entry
    ({**SEVERAL, "x": [0, 10]}, "unknown key 'x'"),                          # both forms at once
    ({**SEVERAL, "boxes": [SEVERAL["boxes"][0], {"x": [5, 30], "y": [0, 10], "z": [0, 10]}]},
     "intersect"),                                                           # shared tissue, drawn twice
    ({**SEVERAL, "boxes": [SEVERAL["boxes"][0], {"x": [10, 30], "y": [0, 10]}]}, r"boxes\[1\]: z must be"),
    ({**SEVERAL, "boxes": [SEVERAL["boxes"][0], {**SEVERAL["boxes"][1], "how": "x"}]},
     r"boxes\[1\]: unknown key"),
])
def test_malformed_box_lists_are_refused(tmp_path, entry, needle):
    path = tmp_path / "tissue_boxes.yaml"
    path.write_text(yaml.safe_dump({"em-test-store/full": entry}))
    with pytest.raises(SystemExit, match=needle):
        load_tissue_boxes(path)
