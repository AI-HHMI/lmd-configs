"""Labeled volumes outside data/, boxes given by their position, and `label_fill`.

What a labeled recipe can say since 2026-12-15: name a volume of corpus/external.yaml that declares
its label, give a `region:` as a box, and set `label_fill`. Fast: no store is opened.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from lmd import build_labeled as bl
from lmd import census as census_mod
from lmd import describe as dsc
from lmd import gt
from lmd.corpus import External, load_external
from lmd.gt import image_box_to_label, label_box_to_image, level_transform
from lmd.recipe import LabeledVolume, RecipeError, load

# --- corpus/external.yaml: labels -----------------------------------------------------------

ENTRY = {"path": "/nrs/lab/volume/image", "format": "precomputed"}
NAME = "em-fly-lab-brain/full"


def test_an_entry_may_list_its_labels(tmp_path):
    path = tmp_path / "external.yaml"
    path.write_text(yaml.safe_dump({NAME: {**ENTRY, "labels": {
        "proofread-cell-v1.1": "/nrs/lab/volume/seg-v1.1", "public_gt-cell-old": "/nrs/lab/old"}}}))
    e = load_external(path)[NAME]
    assert e.labels == (("proofread-cell-v1.1", Path("/nrs/lab/volume/seg-v1.1")),
                        ("public_gt-cell-old", Path("/nrs/lab/old")))
    assert e.label_path("proofread-cell-v1.1") == Path("/nrs/lab/volume/seg-v1.1")
    assert e.label_path("manual_gt-cell-final") is None


@pytest.mark.parametrize("labels", [
    ["/nrs/lab/volume/seg"],                                   # not a mapping
    {"proofread-cell-v1": "volume/seg"},                       # not an absolute path
    {"labels/seg": "/nrs/lab/volume/seg"},                     # a path, not a label name
    {"seg": "/nrs/lab/volume/seg"},                            # not <provenance>-<class>-<name>
])
def test_malformed_labels_are_refused(tmp_path, labels):
    path = tmp_path / "external.yaml"
    path.write_text(yaml.safe_dump({NAME: {**ENTRY, "labels": labels}}))
    with pytest.raises(SystemExit, match="`labels` must map"):
        load_external(path)


def _meta(order="xyz", unit="nanometer"):
    return SimpleNamespace(axis_names=list(order), axes=[{"name": a, "unit": unit} for a in order])


def test_the_census_records_the_labels_that_read_with_the_image():
    """A label is usable when it opens in the volume's format with the image's axis order, in nm.
    One that does not is named in the row's note and leaves the image usable."""
    entry = External(NAME, Path("/nrs/lab/volume/image"), "precomputed", labels=(
        ("proofread-cell-good", Path("/good")), ("proofread-cell-turned", Path("/turned")),
        ("proofread-cell-microns", Path("/um")), ("proofread-cell-other-format", Path("/n5"))))

    def read(path, key, fmt):
        assert key == "" and fmt == "precomputed"              # the volume's own format, as miao reads it
        if str(path) == "/n5":
            raise ValueError("No Neuroglancer precomputed `info` with scales")
        return {"/good": _meta(), "/turned": _meta("zyx"), "/um": _meta(unit="micrometer")}[str(path)]

    good, bad = census_mod._external_labels(entry, "xyz", read)
    assert good == ["proofread-cell-good"]
    assert [b.split(" cannot")[0] for b in bad] == [
        "label proofread-cell-turned", "label proofread-cell-microns", "label proofread-cell-other-format"]
    assert "spatial axes are 'zyx'" in bad[0] and "not nm" in bad[1] and "precomputed" in bad[2]


# --- the recipe: region as a box, label_fill ------------------------------------------------

LABELED = ("kind: labeled\ntitle: t\ncorpus: census-20260901\nladder_nm: [8]\npatch: 256\n"
           "gates: {min_gt_density: 0.3, budget_gvox: 100}\nvolumes:\n")
VOLUME = "  - {store: p/c, name: %s, label: proofread-cell-x%s}\n"


def _recipe(tmp_path, volumes: str) -> Path:
    path = tmp_path / "r.yaml"
    path.write_text(LABELED + volumes)
    return path


def test_a_region_is_whole_a_centred_edge_or_a_box(tmp_path):
    r = load(_recipe(tmp_path, VOLUME % ("whole", "")
                     + VOLUME % ("centred", ", region: [1024, 1024, 512]")
                     + VOLUME % ("box", ", region: {x: [300, 2333], y: [393, 9070], z: [158, 1254]}")
                     + VOLUME % ("filled", ", label_fill: -1")))
    whole, centred, box, filled = r.volumes
    assert not whole.is_box and not whole.is_subbox and whole.box_xyz is None and whole.label_fill is None
    assert centred.is_subbox and not centred.is_box and centred.region == [1024, 1024, 512]
    assert box.is_box and not box.is_subbox
    assert box.box_xyz == [[300, 2333], [393, 9070], [158, 1254]]
    assert filled.label_fill == -1 and filled.region == "whole"


@pytest.mark.parametrize("extra, needle", [
    (", region: {x: [0, 10], y: [0, 10]}", "as a box"),                           # no z
    (", region: {x: [5, 5], y: [0, 10], z: [0, 10]}", "as a box"),                # empty
    (", region: {x: [0, 10], y: [0, 10], z: [0, 10], t: [0, 1]}", "unknown key 't'"),
    (", region: [10, 10]", "centred sub-box edge"),
    (", label_fill: 1.5", "label_fill must be an integer"),
    (", label_fill: true", "label_fill must be an integer"),
    (", label_fill: -1, region: {x: [0, 10], y: [0, 10], z: [0, 10]}", "goes with region: whole"),
])
def test_malformed_regions_and_fills_are_refused(tmp_path, extra, needle):
    with pytest.raises(RecipeError, match=needle):
        load(_recipe(tmp_path, VOLUME % ("v", extra)))


# --- measurement keys and boxes -------------------------------------------------------------

def test_a_box_has_a_record_of_its_own():
    """Several boxes of one label -- two test boxes, a fit box, what is left for training -- each
    keep a record; a whole region and the older centred box are keyed by store and label alone."""
    whole = LabeledVolume(store="p/c", name="a", label="lab")
    centred = LabeledVolume(store="p/c", name="b", label="lab", region=[64, 64, 64])
    one = LabeledVolume(store="p/c", name="c", label="lab", region={"x": [1, 2], "y": [3, 4], "z": [5, 6]})
    two = LabeledVolume(store="p/c", name="d", label="lab", region={"x": [7, 9], "y": [3, 4], "z": [5, 6]})
    assert gt.entry_key(whole) == gt.entry_key(centred) == "p/c::lab"
    assert gt.entry_key(one) == "p/c::lab::x1-2,y3-4,z5-6" != gt.entry_key(two)
    assert [gt.in_subboxes(v) for v in (whole, centred, one)] == [False, True, True]
    # A file read back keeps the longer keys as they are.
    assert set(gt._migrate({gt.entry_key(one): {"label": "lab"}, "p/c": {"label": "lab"}})) == {
        "p/c::lab::x1-2,y3-4,z5-6", "p/c::lab"}


def test_an_image_box_maps_onto_a_label_that_spans_its_image():
    """A label with voxels twice the image's, spanning it (ExPID82): by the shapes."""
    lab0, img0 = ([16.0, 16.0, 16.0], [4.0, 4.0, 4.0]), ([8.0, 8.0, 8.0], None)
    lo, hi = image_box_to_label([10, 0, 31], [21, 64, 33], [32, 32, 32], lab0, [64, 64, 64], img0)
    assert (list(lo), list(hi)) == ([5, 0, 15], [11, 32, 17])
    # ... and those label voxels, mapped back, hold the box.
    lo0, hi0, how = label_box_to_image(lo, hi, [32, 32, 32], [32, 32, 32], lab0, [64, 64, 64], img0)
    assert how == "shape-ratio" and (list(lo0), list(hi0)) == ([10, 0, 30], [22, 64, 34])


def test_an_image_box_maps_onto_a_label_crop_at_an_offset():
    """A label crop that starts 100 image voxels in: through both transforms, clipped to the crop."""
    lab0, img0 = ([8.0, 8.0, 8.0], [800.0, 800.0, 800.0]), ([8.0, 8.0, 8.0], [0.0, 0.0, 0.0])
    lo, hi = image_box_to_label([90, 100, 120], [120, 110, 400], [50, 50, 50], lab0, [500, 500, 500], img0)
    assert (list(lo), list(hi)) == ([0, 0, 20], [20, 10, 50])


def _thick_and_thin():
    """As in test_gt: a cube every level of a strided pyramid keeps, and three one-voxel lines on
    odd coordinates that every coarser level drops (zyx)."""
    a = np.zeros((64, 64, 64), np.uint64)
    a[16:32, 16:32, 16:32] = 1
    a[5:60, 21, 21] = 2
    a[21, 3:55, 23] = 3
    a[25, 27, 2:62] = 4
    return a


def _pyramid(monkeypatch):
    level0 = _thick_and_thin()
    ms = {"axes": [{"name": c, "type": "space"} for c in "zyx"],
          "datasets": [{"path": f"s{k}", "coordinateTransformations": [
              {"type": "scale", "scale": [8.0 * 2 ** k] * 3}]} for k in range(3)]}
    levels = {"s0": level0, "s1": level0[::2, ::2, ::2], "s2": level0[::4, ::4, ::4]}
    frame = gt._Frame(store=Path("store"), grp=Path("store/labels/x"), ms=ms, lab_axes="zyx",
                      lab0=level_transform(ms, 0), img_shape=[64, 64, 64], img0=([8, 8, 8], None),
                      image_axes="zyx", image_shape=[64, 64, 64])
    monkeypatch.setattr(gt, "_external", lambda store_name: None)
    monkeypatch.setattr(gt, "_label_frame", lambda store_name, label: frame)
    monkeypatch.setattr(gt, "open_rel", lambda store, grp, rel: levels[rel])
    return level0


def test_measure_box_counts_inside_the_box_it_is_given(monkeypatch):
    level0 = _pyramid(monkeypatch)
    # x 16-21, y 16-21, z 16-20: a corner of the cube that no line crosses.
    rec = gt.measure_box("store", "x", [[16, 21], [16, 21], [16, 20]])
    assert rec["bbox_xyz"] == [[16, 21], [16, 21], [16, 20]] and rec["located_by"] == "given"
    assert (rec["fg"], rec["instances"], rec["level"]) == (1.0, 1, 0)
    assert rec["gvox"] == pytest.approx(5 * 5 * 4 / 1e9)
    # The whole array: every object, at the density of the array.
    rec = gt.measure_box("store", "x", [[0, 64]] * 3)
    assert rec["instances"] == 4 and rec["fg"] == pytest.approx(np.count_nonzero(level0) / 64 ** 3)


def test_measure_box_falls_back_to_the_finest_level_whose_box_fits(monkeypatch):
    _pyramid(monkeypatch)
    monkeypatch.setattr(gt, "MAX_COUNTED", 40_000)               # the whole array: 262,144 on s0, 32,768 on s1
    rec = gt.measure_box("store", "x", [[0, 64]] * 3)
    assert rec["level"] == 1 and rec["instances"] == 1           # the lines are not on s1
    assert rec["fg"] == pytest.approx(8 ** 3 / 32 ** 3)
    assert rec["bbox_xyz"] == [[0, 64]] * 3                      # the record keeps the box as given


def test_measure_box_refuses_a_box_outside_the_image(monkeypatch):
    _pyramid(monkeypatch)
    with pytest.raises(ValueError, match="does not lie inside the image"):
        gt.measure_box("store", "x", [[0, 65], [0, 64], [0, 64]])


# --- the builder ----------------------------------------------------------------------------

def test_an_image_and_its_label_hang_off_the_folder_that_holds_both():
    """miao opens a label at path / label_key, so the entry's path is the deepest common folder."""
    side_by_side = bl.split_root(Path("/nrs/flyem/optic-lobe/optic-lobe-grayscale"),
                                 Path("/nrs/flyem/optic-lobe/optic-lobe-precomputed-seg-v1.1"))
    assert side_by_side == ("/nrs/flyem/optic-lobe", "optic-lobe-grayscale",
                            "optic-lobe-precomputed-seg-v1.1")
    wrapper = bl.split_root(Path("/w/cube.zarr/raw"), Path("/w/cube.zarr/labels/neuron_ids"))
    assert wrapper == ("/w/cube.zarr", "raw", "labels/neuron_ids")
    nested = bl.split_root(Path("/w/volume"), Path("/w/volume/labels/seg"))
    assert nested == ("/w/volume", "", "labels/seg")


# --- describe -------------------------------------------------------------------------------

def _vol(**kw):
    base = dict(name="v", path="/data/p/c.zarr", parent="p", crop="c", modality="", species="",
                source="", ladder=[[8.0] * 3], ladder_overridden=False, patch_xyz=[256] * 3,
                window=None, label_key="labels/lab", bbox_xyz=None, label="lab")
    return dsc.Vol(**{**base, **kw})


def test_describe_finds_a_record_by_store_label_and_box():
    box = [[1, 2], [3, 4], [5, 6]]
    regions = {"p/c::lab": {"bbox_xyz": [[0, 9]] * 3, "fg": 0.5, "instances": 7},
               "p/c::other": {"bbox_xyz": box, "fg": 0.1, "instances": 1}}
    subboxes = {"p/c::lab::x1-2,y3-4,z5-6": {"bbox_xyz": box, "fg": 0.9, "instances": 3}}
    assert dsc.gt_meta(_vol(bbox_xyz=box), regions, subboxes) == (subboxes["p/c::lab::x1-2,y3-4,z5-6"], True)
    assert dsc.gt_meta(_vol(bbox_xyz=[[0, 9]] * 3), regions, subboxes) == (regions["p/c::lab"], True)
    # A box nobody measured is not passed off as the whole region's.
    assert dsc.gt_meta(_vol(bbox_xyz=[[0, 5]] * 3), regions, subboxes) == (regions["p/c::lab"], False)
    # label_fill: no box of its own, the whole region's record.
    assert dsc.gt_meta(_vol(label_fill=-1), regions, subboxes) == (regions["p/c::lab"], True)
    assert dsc.gt_meta(_vol(label="absent"), regions, subboxes) == ({}, False)


def test_describe_knows_an_outside_volume_by_where_its_image_is(monkeypatch):
    """A labeled config names a volume outside data/ freely and gives the folder that holds its
    image and its label as `path`: the registry says which volume and which label they are."""
    entry = External(NAME, Path("/nrs/lab/volume/image"), "precomputed",
                     labels=(("proofread-cell-v1.1", Path("/nrs/lab/volume/seg-v1.1")),))
    monkeypatch.setattr(dsc, "_REGISTRY", {"/nrs/lab/volume/image": entry})
    labeled = {"name": "lab_brain_box1", "path": "/nrs/lab/volume", "image_key": "image",
               "label_key": "seg-v1.1", "format": "precomputed"}
    unlabeled = {"name": f"{NAME}_box2", "path": "/nrs/lab/volume/image", "image_key": "",
                 "format": "precomputed"}
    for vc in (labeled, unlabeled):
        assert dsc.is_external(vc) and dsc.volume_key(vc) == ("em-fly-lab-brain", "full")
    assert dsc.label_name(labeled) == "proofread-cell-v1.1" and dsc.label_name(unlabeled) == ""
    store = {"name": "kasthuri", "path": "/data/em-mouse-k/crop-001.zarr", "image_key": "raw",
             "label_key": "labels/public_gt-cell-k", "format": "zarr3"}
    assert not dsc.is_external(store) and dsc.volume_key(store) == ("em-mouse-k", "crop-001")
    assert dsc.label_name(store) == "public_gt-cell-k"


def test_a_label_fill_volume_is_sized_by_its_label_array():
    """With label_fill a window's centre lies on the label array: the reachable size is that
    array plus one window, not the whole image."""
    plain = _vol(measured=True, shape_xyz=[656, 656, 328], voxel_xyz=[8.0, 8.0, 8.0],
                 level_ratios=[[1.0, 1.0, 1.0]])
    dsc.derive(plain)
    filled = _vol(measured=True, shape_xyz=[656, 656, 328], voxel_xyz=[8.0, 8.0, 8.0],
                  level_ratios=[[1.0, 1.0, 1.0]], label_fill=-1,
                  fill_centres_xyz=[[200.0, 455.0], [200.0, 455.0], [100.0, 227.0]])
    dsc.derive(filled)
    assert plain.size == 656 * 656 * 328                         # centres 128 .. 528, plus a window
    # x and y: centres 200 .. 455, the label array, plus a window = 511 of the image's 656;
    # z: the image is narrower than label + window, so the whole of it.
    assert filled.size == 511 * 511 * 328
    assert filled.region_box == [[200, 456], [200, 456], [100, 228]]


# --- a volume in a bucket -------------------------------------------------------------------
#
# Since 2026-12-16 a volume's `path` and its labels may be addresses (gs://, s3://, https://).
# These tests open no connection: the last one reads a small volume through a file:// address,
# which goes through the same code as a bucket.

IMAGE_URL = "gs://flyem-male-cns/em/em-clahe-jpeg"
LABEL_URL = "gs://flyem-male-cns/v1.0/segmentation"


def test_an_entry_may_be_in_a_bucket(tmp_path):
    """The addresses stay strings: a Path would turn gs://bucket into gs:/bucket."""
    path = tmp_path / "external.yaml"
    path.write_text(yaml.safe_dump({NAME: {"path": IMAGE_URL + "/", "format": "precomputed",
                                           "labels": {"proofread-cell-v1.0": LABEL_URL}}}))
    e = load_external(path)[NAME]
    assert e.path == IMAGE_URL and e.label_path("proofread-cell-v1.0") == LABEL_URL


@pytest.mark.parametrize("image, label", [
    ("/nrs/lab/volume/image", LABEL_URL),                      # the image on disk, the label not
    (IMAGE_URL, "/nrs/lab/volume/seg"),                        # the label on disk, the image not
    (IMAGE_URL, "gs://another-bucket/v1.0/segmentation"),      # two buckets
])
def test_a_label_is_stored_with_its_image(tmp_path, image, label):
    """miao opens an image and its label below one `path`."""
    path = tmp_path / "external.yaml"
    path.write_text(yaml.safe_dump({NAME: {"path": image, "format": "precomputed",
                                           "labels": {"proofread-cell-v1.0": label}}}))
    with pytest.raises(SystemExit, match="not stored with the image"):
        load_external(path)


def test_a_census_row_keeps_a_bucket_address():
    from lmd.corpus import _row_to_store
    row = dict(parent="em-fly-lab-brain", crop="full", zarr_version="", n_levels="11", axes="xyz",
               spatial_axes="xyz", image_key="", dtype="uint8", shape="2048x1024x512",
               voxel_nm="8,8,8", voxels=str(2048 * 1024 * 512), n_channels="1",
               labels="proofread-cell-v1.0", error="", note="", path=IMAGE_URL, format="precomputed")
    s = _row_to_store(row)
    assert s.external and s.path == IMAGE_URL
    assert s.stub() == {"name": NAME, "path": IMAGE_URL, "image_key": "", "format": "precomputed"}


def test_an_image_and_its_label_in_a_bucket_hang_off_the_address_they_share():
    assert bl.split_root(IMAGE_URL, LABEL_URL) == (
        "gs://flyem-male-cns", "em/em-clahe-jpeg", "v1.0/segmentation")
    assert bl.split_root("gs://b/volume", "gs://b/volume/labels/seg") == (
        "gs://b/volume", "", "labels/seg")


def test_describe_knows_a_volume_in_a_bucket(monkeypatch):
    """As for a volume on disk, with the addresses left as they are written."""
    entry = External(NAME, IMAGE_URL, "precomputed", labels=(("proofread-cell-v1.0", LABEL_URL),))
    monkeypatch.setattr(dsc, "_REGISTRY", {IMAGE_URL: entry})
    labeled = {"name": "lab_brain_box1", "path": "gs://flyem-male-cns", "image_key": "em/em-clahe-jpeg",
               "label_key": "v1.0/segmentation", "format": "precomputed"}
    assert dsc.image_path(labeled) == IMAGE_URL
    assert dsc.is_external(labeled) and dsc.volume_key(labeled) == ("em-fly-lab-brain", "full")
    assert dsc.label_name(labeled) == "proofread-cell-v1.0"


def _zarr3_volume(root: Path, data: np.ndarray) -> None:
    """A one-level OME-Zarr 0.5 group at `root`, axes z, y, x at 8 nm, holding `data`."""
    import json

    import tensorstore as ts

    root.mkdir()
    ms = {"axes": [{"name": a, "type": "space", "unit": "nanometer"} for a in "zyx"],
          "datasets": [{"path": "s0", "coordinateTransformations": [{"type": "scale", "scale": [8.0] * 3}]}]}
    (root / "zarr.json").write_text(json.dumps({
        "zarr_format": 3, "node_type": "group",
        "attributes": {"ome": {"version": "0.5", "multiscales": [ms]}}}))
    array = ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": str(root / "s0")}},
                    create=True, dtype=data.dtype, shape=data.shape,
                    chunk_layout=ts.ChunkLayout(chunk_shape=[32, 32, 32])).result()
    array[...] = data


def test_a_volume_behind_an_address_is_read_end_to_end(tmp_path, monkeypatch):
    """The census, the label measurement, the intensity window and miao itself read a volume
    whose location is an address: here file://, which takes the code path of a bucket."""
    pytest.importorskip("miao")
    from miao.config import MiaoConfig
    from miao.dataset import VolumeDataset

    from lmd import windows

    rng = np.random.default_rng(0)
    image = rng.integers(40, 200, (64, 64, 64), dtype=np.uint8)
    labels = np.zeros((64, 64, 64), np.uint64)
    labels[8:40, 8:40, 8:40] = 1 + np.arange(8, dtype=np.uint64).reshape(2, 2, 2).repeat(16, 0).repeat(16, 1).repeat(16, 2)
    _zarr3_volume(tmp_path / "image", image)
    _zarr3_volume(tmp_path / "seg", labels)
    root = f"file://{tmp_path}"
    entry = External(NAME, f"{root}/image", "zarr3", labels=(("manual_gt-cell-test", f"{root}/seg"),))

    monkeypatch.setattr(census_mod, "load_external", lambda: {NAME: entry})
    (row,) = census_mod.scan_external()
    assert row["error"] == "" and row["path"] == f"{root}/image" and row["labels"] == "manual_gt-cell-test"
    assert row["shape"] == "64x64x64" and row["voxel_nm"] == "8,8,8"

    monkeypatch.setattr(gt, "_EXTERNAL", {NAME: entry})
    whole = gt.measure_whole(NAME, "manual_gt-cell-test")
    assert whole["bbox_xyz"] == [[8, 40]] * 3 and whole["fg"] == 1.0 and whole["instances"] == 8
    inside = gt.measure_box(NAME, "manual_gt-cell-test", [[0, 32], [0, 64], [0, 64]])
    assert inside["instances"] == 8 and inside["fg"] == pytest.approx(24 * 32 * 32 / (32 * 64 * 64))

    store, meta = windows.level0_store({"path": f"{root}/image", "image_key": "", "format": "zarr3"})
    assert tuple(store.shape) == (64, 64, 64) and list(meta.axis_names) == ["z", "y", "x"]

    path, image_key, label_key = bl.split_root(entry.path, entry.label_path("manual_gt-cell-test"))
    assert (path, image_key, label_key) == (root, "image", "seg")
    config = MiaoConfig(resolutions=[[8, 8, 8]], patch_size=[16, 16, 16], output_axes="lcxyz", volumes=[{
        "name": "v", "path": path, "image_key": image_key, "label_key": label_key, "format": "zarr3",
        "bounding_box": whole["bbox_xyz"]}])
    sample = VolumeDataset(config)[0]
    assert tuple(sample["img"].shape[-3:]) == (16, 16, 16) and tuple(sample["label"].shape[-3:]) == (16, 16, 16)
    assert set(np.unique(np.asarray(sample["label"])).tolist()) <= set(range(1, 9))


# --- a volume's weight ----------------------------------------------------------------------

def test_a_volume_may_carry_a_weight(tmp_path):
    """miao's `weight` of an entry: 1 when the recipe does not give one."""
    r = load(_recipe(tmp_path, VOLUME % ("plain", "") + VOLUME % ("half", ", weight: 0.5")
                     + VOLUME % ("double", ", weight: 2")))
    assert [v.weight for v in r.volumes] == [None, 0.5, 2.0]


@pytest.mark.parametrize("value", ["0", "-1", "true", "heavy"])
def test_a_weight_is_a_positive_number(tmp_path, value):
    with pytest.raises(RecipeError, match="weight must be a positive number"):
        load(_recipe(tmp_path, VOLUME % ("v", f", weight: {value}")))
