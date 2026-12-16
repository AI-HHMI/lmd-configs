"""Volumes outside data/: corpus/external.yaml, their census rows, and what a build does with them.

Fast: no store is opened. The builder runs on a made-up census with miao's construction probe
replaced, which is enough to check which stores a recipe sees, which are left out as covered, and
how a volume held to several tissue boxes is entered.
"""
from __future__ import annotations

import dataclasses
import fnmatch
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from lmd import build_unlabeled as bu
from lmd.corpus import (DATA, REPO, Census, External, Quarantined, Store, _row_to_store,
                        load_census, load_external)
from lmd.probe import ProbeResult
from lmd.recipe import load

NEWEST = sorted(p.stem for p in (REPO / "corpus").glob("census-*.csv"))[-1]


# --- corpus/external.yaml -------------------------------------------------------------------

def test_committed_entries_are_in_the_newest_census():
    """Every listed volume has a row in the newest census, at the path the file gives it: a
    recipe pins the census, so an entry the census has not seen reaches no config."""
    entries = load_external()
    rows = {s.name: s for s in load_census(NEWEST).external_stores}
    for name, e in entries.items():
        assert name in rows, f"{name} is not in {NEWEST}: take a new census"
        assert rows[name].path == e.path, f"{name} moved since {NEWEST}"


def test_committed_covers_match_stores_of_data():
    """A `covers:` glob that matches no store is a typo or a store that was renamed: the crop it
    was written for would stay in the configs beside the volume it was cut from. A crop may itself
    be a volume outside data/ (a labeled cube kept in its owner's folder)."""
    names = [s.name for s in load_census(NEWEST).stores]
    for e in load_external().values():
        for glob in e.covers:
            assert fnmatch.filter(names, glob), f"{e.name}: covers {glob!r} matches no store"
        assert not e.covers_store(e.name), f"{e.name} covers itself"


ENTRY = {"path": "/nrs/lab/volume.n5/raw", "format": "n5"}


@pytest.mark.parametrize("name, entry, needle", [
    ("em-fly-lab-brain/full", ["/nrs/lab/volume.n5/raw", "n5"], "expected a mapping"),
    ("em-fly-lab-brain/full", {"format": "n5"}, "`path` must be"),
    ("em-fly-lab-brain/full", {**ENTRY, "path": "volume.n5/raw"}, "`path` must be"),
    ("em-fly-lab-brain/full", {**ENTRY, "format": "hdf5"}, "`format` must be"),
    ("em-fly-lab-brain/full", {**ENTRY, "covers": "em-fly-lab-brain/crop-*"}, "`covers` must be"),
    ("em-fly-lab-brain/full", {**ENTRY, "channel": 0}, "unknown key"),
    ("em-fly-lab-brain", ENTRY, "the name must read"),          # no crop
    ("brain/full", ENTRY, "the name must read"),                # no modality-species-source
])
def test_malformed_entries_are_refused(tmp_path, name, entry, needle):
    path = tmp_path / "external.yaml"
    path.write_text(yaml.safe_dump({name: entry}))
    with pytest.raises(SystemExit, match=needle):
        load_external(path)


def test_an_entry_loads(tmp_path):
    path = tmp_path / "external.yaml"
    path.write_text(yaml.safe_dump({"em-fly-lab-brain/full": {
        **ENTRY, "covers": ["em-fly-lab-brain/crop-*"], "note": "the whole\n  brain"}}))
    e = load_external(path)["em-fly-lab-brain/full"]
    assert e == External(name="em-fly-lab-brain/full", path=Path("/nrs/lab/volume.n5/raw"),
                         format="n5", covers=("em-fly-lab-brain/crop-*",), note="the whole brain")
    assert e.covers_store("em-fly-lab-brain/crop-003_x1") and not e.covers_store("em-fly-lab/crop-1")
    assert load_external(tmp_path / "absent.yaml") == {}


# --- census rows ----------------------------------------------------------------------------

ROW = dict(parent="em-zebrafish-fish2", crop="full", zarr_version="", n_levels="11", axes="xyz",
           spatial_axes="xyz", image_key="", dtype="uint8", shape="2048x1024x512", voxel_nm="8,8,30",
           voxels=str(2048 * 1024 * 512), n_channels="1", labels="", error="", note="",
           path="/nrs/lab/fish2", format="precomputed")


def test_an_external_row_keeps_its_path_and_format():
    s = _row_to_store(ROW)
    assert s.external and s.path == Path("/nrs/lab/fish2") and s.format == "precomputed"
    assert s.stub() == {"name": "em-zebrafish-fish2/full", "path": "/nrs/lab/fish2",
                        "image_key": "", "format": "precomputed"}
    # A zarr group outside data/ has its zarr version in the row, like a store, but is named directly.
    z = _row_to_store({**ROW, "zarr_version": "2", "format": "", "path": "/nrs/lab/v.zarr/em/raw"})
    assert z.external and z.stub() == {"name": "em-zebrafish-fish2/full",
                                       "path": "/nrs/lab/v.zarr/em/raw", "image_key": "",
                                       "format": "zarr2"}


def test_a_store_row_reads_as_before():
    """A row without `path` -- every row of a census taken before the column existed -- is a store
    of data/, and its stub is the four keys in the order every committed config has them."""
    row = {k: v for k, v in ROW.items() if k not in ("path", "format")}
    s = _row_to_store({**row, "crop": "crop-001", "zarr_version": "3", "image_key": "raw"})
    assert not s.external and s.format == "zarr3"
    assert s.path == DATA / "em-zebrafish-fish2" / "crop-001.zarr"
    assert list(s.stub().items()) == [("name", "em-zebrafish-fish2/crop-001"), ("path", str(s.path)),
                                      ("image_key", "raw"), ("format", "zarr3")]


def _ome_zarr3(root: Path, scales: list[list[float]], outer: list[float], shape=(64, 128, 128)):
    """A zarr3 OME group with metadata only: one array per scale and a multiscale-level scale."""
    root.mkdir()
    for k, _ in enumerate(scales):
        (root / str(k)).mkdir()
        (root / str(k) / "zarr.json").write_text(json.dumps({
            "zarr_format": 3, "node_type": "array", "shape": [n >> k for n in shape],
            "data_type": "uint16", "fill_value": 0,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [32, 32, 32]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]}))
    ms = {"axes": [{"name": a, "type": "space", "unit": "nanometer"} for a in "zyx"],
          "datasets": [{"path": str(k), "coordinateTransformations": [{"type": "scale", "scale": s}]}
                       for k, s in enumerate(scales)],
          "coordinateTransformations": [{"type": "scale", "scale": outer}]}
    (root / "zarr.json").write_text(json.dumps({
        "zarr_format": 3, "node_type": "group",
        "attributes": {"ome": {"version": "0.5", "multiscales": [ms]}}}))


def test_an_expansion_factor_is_applied_once(tmp_path, monkeypatch):
    """miao folds a multiscale-level (outer) scale, e.g. 1 / expansion factor, into the level scales
    it returns. The census row and describe.py's probe applied it a second time until 2026-11-16,
    and a LICONN volume at 40x came out at 0.098 nm instead of 3.9 nm."""
    pytest.importorskip("miao")
    from lmd import census, describe
    root = tmp_path / "view.zarr"
    _ome_zarr3(root, [[1000.0, 157.0, 157.0], [1000.0, 314.0, 314.0]], [1 / 40] * 3)
    entry = External(name="exm-fly-lab-vnc/full", path=root, format="zarr3", covers=(), note="")
    monkeypatch.setattr(census, "load_external", lambda: {entry.name: entry})
    (row,) = census.scan_external()
    assert row["error"] == "" and row["spatial_axes"] == "zyx"
    assert [float(v) for v in row["voxel_nm"].split(",")] == pytest.approx([25.0, 3.925, 3.925])
    probe = describe.probe_external({"path": str(root), "image_key": "", "format": "zarr3"})
    assert probe["voxel_xyz"] == pytest.approx([3.925, 3.925, 25.0])


# --- a build --------------------------------------------------------------------------------

def _store(name, shape=(2048, 2048, 2048), **kw):
    parent, crop = name.split("/")
    external = kw.pop("external", False)
    return Store(name=name, path=Path(f"/outside/{parent}") if external else DATA / parent / f"{crop}.zarr",
                 image_key="" if external else "raw", format=kw.pop("format", "zarr3"), dtype="uint8",
                 axes="xyz", voxels=int(np.prod(shape)), n_channels=1, spatial_axes="xyz",
                 shape=shape, voxel_nm=(8.0, 8.0, 8.0), labels=(), external=external, **kw)


CROP, OTHER = "em-zebrafish-fish2/crop-001", "em-mouse-other/crop-001"
FISH, FAFB = "em-zebrafish-fish2/full", "em-drosophila-fafb-v14/full"
BOXES = [{"x": (0, 1024), "y": (0, 1024), "z": (0, 1024)},
         {"x": (1024, 2048), "y": (0, 2048), "z": (0, 2048)}]          # 1 : 4 by voxels
RECIPE = ("kind: unlabeled\ntitle: t\ncorpus: census-20260901\nladder_nm: [8]\npatch: 256\n"
          "size_weighting_exponent: 0.4\n")


def _build(tmp_path, monkeypatch, text, stores, *, quarantine=(), listed=(FISH, FAFB), more=()):
    """Build `text` against a census of `stores`: every volume constructs, has a window, and FAFB
    is held to two boxes. `more` are further entries of corpus/external.yaml, listed after those."""
    path = tmp_path / "r.yaml"
    path.write_text(text)
    external = {FISH: External(FISH, Path("/outside/em-zebrafish-fish2"), "precomputed",
                               covers=("em-zebrafish-fish2/crop-*",)),
                FAFB: External(FAFB, Path("/outside/em-drosophila-fafb-v14"), "n5")}
    external.update({e.name: e for e in more})
    listed = tuple(listed) + tuple(e.name for e in more)
    monkeypatch.setattr(bu, "probe", lambda vol, g: ProbeResult(ok=True, dtype="uint8"))
    monkeypatch.setattr(bu, "load_windows",
                        lambda p: {s.name: {"normalize_max": 200, "normalize_min": 10} for s in stores})
    monkeypatch.setattr(bu, "load_tissue_boxes", lambda: {FAFB: BOXES})
    monkeypatch.setattr(bu, "load_quarantine", lambda: list(quarantine))
    monkeypatch.setattr(bu, "load_external", lambda: {n: external[n] for n in listed})
    monkeypatch.setattr(bu.hdr, "provenance", lambda *a, **k: ["# header"])
    monkeypatch.setattr(bu, "miao_version", lambda: "test")
    text, stats = bu.build(load(path), Census(name="census-test", path=tmp_path / "c.csv",
                                             stores=stores))
    return yaml.safe_load(text)["volumes"], stats, text


def _census():
    return [_store(CROP), _store(OTHER), _store(FISH, external=True, format="precomputed"),
            _store(FAFB, external=True, format="n5")]


def test_a_recipe_without_the_key_sees_only_the_stores_of_data(tmp_path, monkeypatch):
    vols, stats, text = _build(tmp_path, monkeypatch, RECIPE, _census())
    assert [v["name"] for v in vols] == [CROP, OTHER]
    assert stats["external"] == 0 and stats["covered"] == 0
    # It reads the census as one taken before the external volumes existed, row for row.
    assert "external" not in text and "0 of 2 censused stores were dropped" in text


def test_external_volumes_join_and_cover_their_crops(tmp_path, monkeypatch):
    vols, stats, text = _build(tmp_path, monkeypatch, RECIPE + "external: true\n", _census())
    # The stores of data/ first, then the external volumes, each in the census's order.
    assert [v["name"] for v in vols] == [OTHER, FISH, f"{FAFB}_box1", f"{FAFB}_box2"]
    assert (CROP, "covered", FISH) in stats["dropped"]
    assert stats["external"] == 3 and stats["covered"] == 1
    fish, box1, box2 = vols[1:]
    assert fish == {"name": FISH, "path": "/outside/em-zebrafish-fish2", "image_key": "",
                    "format": "precomputed", "normalize_max": 200, "normalize_min": 10}
    assert "zarr_version" not in box1 and box1["format"] == "n5"
    assert box1["path"] == box2["path"] == "/outside/em-drosophila-fafb-v14"
    assert box1["bounding_box"] == [[0, 1024]] * 3
    assert box2["bounding_box"] == [[1024, 2048], [0, 2048], [0, 2048]]
    # Together the two boxes count as one volume of their total size, each by its own.
    assert box1["weight"] == pytest.approx(0.2 ** 0.6, abs=1e-6)
    assert box2["weight"] == pytest.approx(0.8 ** 0.6, abs=1e-6)
    assert "weight" not in fish
    assert "1 store(s) of data/ are left out as \"covered\"" in text


def test_a_crop_outside_data_is_covered_too(tmp_path, monkeypatch):
    """A labeled cube kept outside data/ is a crop of the volume it was cut from, like a store of
    data/: a config that holds the volume leaves the cube's image out."""
    cube = "em-zebrafish-fish2/crop-900"
    stores = _census() + [_store(cube, external=True)]
    vols, stats, text = _build(tmp_path, monkeypatch, RECIPE + "external: true\n", stores,
                               more=[External(cube, Path("/outside/em-zebrafish-fish2"), "zarr3")])
    assert cube not in [v["name"] for v in vols]
    assert (cube, "covered", FISH) in stats["dropped"] and stats["covered"] == 2
    assert "1 store(s) of data/ and 1 volume(s) outside it are left out as \"covered\"" in text


def test_a_crop_stays_when_its_volume_is_not_held(tmp_path, monkeypatch):
    """Covered means covered by a volume this config holds: one that is quarantined, or taken out
    of corpus/external.yaml, leaves its crops where they were."""
    pause = Quarantined(match=FISH, reason="r", since="2026-11-16", ask="someone")
    vols, stats, _ = _build(tmp_path, monkeypatch, RECIPE + "external: true\n", _census(),
                            quarantine=[pause])
    assert [v["name"] for v in vols][:2] == [CROP, OTHER] and stats["covered"] == 0
    vols, stats, _ = _build(tmp_path, monkeypatch, RECIPE + "external: true\n", _census(),
                            listed=(FAFB,))
    assert [v["name"] for v in vols][:2] == [CROP, OTHER]
    assert (FISH, "not listed", "no longer in corpus/external.yaml") in stats["dropped"]


def test_a_selection_applies_to_external_volumes(tmp_path, monkeypatch):
    vols, stats, _ = _build(tmp_path, monkeypatch,
                            RECIPE + "external: true\nselect:\n  species: [zebrafish]\n", _census())
    assert [v["name"] for v in vols] == [FISH] and stats["covered"] == 1


def test_external_needs_a_census_that_has_them(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="holds no external volume"):
        _build(tmp_path, monkeypatch, RECIPE + "external: true\n", [_store(CROP), _store(OTHER)])


def test_a_moved_volume_needs_a_new_census(tmp_path, monkeypatch):
    stores = _census()
    stores[2] = dataclasses.replace(stores[2], path=Path("/elsewhere/fish2"))
    with pytest.raises(SystemExit, match="needs a new one"):
        _build(tmp_path, monkeypatch, RECIPE + "external: true\n", stores)


def test_box_weights_make_several_boxes_count_as_one_volume():
    sizes = [8, 1, 1]
    w = bu.box_weights(sizes, 0.4)
    p = [wi * s ** 0.4 for wi, s in zip(w, sizes)]
    assert sum(p) == pytest.approx(10 ** 0.4, rel=1e-5)          # one volume of 10
    assert p[0] / p[1] == pytest.approx(8.0, rel=1e-5)           # each box by its size
    assert bu.box_weights([5, 5], 1.0) == [1.0, 1.0]             # by size already: nothing to undo
