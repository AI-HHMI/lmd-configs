"""overlap.py: what a pretraining config and an eval config share.

All but the last test are synthetic and read no store. The last runs the tool on the committed
single-scale pair, reading store metadata only.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from lmd import overlap
from lmd.corpus import External
from lmd.overlap import Entry, compare, covered, entries, main
from lmd.recipe import discover


def _e(name, store, box=None, shape=(100, 100, 100)):
    parent, crop = store.split("/")
    return Entry(name=name, path=f"/data/{store}.zarr", parent=parent, crop=crop, box=box,
                 shape=list(shape))


def test_a_whole_store_in_pretraining_covers_the_eval_box():
    (s,), specimen = compare([_e("a", "p/a")], [_e("ev", "p/a", box=[[10, 20], [10, 20], [0, 5]])])
    assert s.scored == s.readable == 500
    assert specimen == []


def test_a_boxed_pretraining_volume_covers_only_the_intersection():
    train = [_e("b", "q/b", box=[[0, 15], [0, 100], [0, 100]])]
    (s,), _ = compare(train, [_e("ev", "q/b", box=[[10, 20], [0, 10], [0, 10]])])
    assert (s.scored, s.readable) == (1000, 500)


def test_one_store_named_twice_is_not_counted_twice():
    boxes = [[[0, 6], [0, 10], [0, 10]], [[4, 10], [0, 10], [0, 10]]]
    assert covered([[0, 10], [0, 10], [0, 10]], boxes) == 1000     # not 600 + 600


def test_another_crop_of_the_same_specimen_is_listed_not_measured():
    train = [_e("full", "spec/crop-001_fullvol"), _e("other", "elsewhere/x")]
    shared, ((e, others),) = compare(train, [_e("ev", "spec/crop-002_sub", box=[[0, 5]] * 3)])
    assert shared == [] and e.name == "ev" and [t.name for t in others] == ["full"]


def test_nothing_in_common_is_no_overlap():
    assert compare([_e("a", "p/a")], [_e("ev", "q/b")]) == ([], [])


def test_bounding_box_is_read_in_the_config_output_axes():
    cfg = {"output_axes": "lczyx",
           "volumes": [{"name": "v", "path": "/data/p/c.zarr",
                        "bounding_box": [[0, 1], [0, 2], [0, 3]]}]}
    (e,) = entries(cfg)
    assert e.box == [[0, 3], [0, 2], [0, 1]]           # z, y, x in the config -> x, y, z


def test_committed_single_scale_pair(capsys):
    """End to end on real configs: the eval volumes reported as shared are exactly those whose
    store the pretraining config also names."""
    recipes = discover()
    pre = next(r.out_path for r in recipes
               if r.kind == "unlabeled" and r.scale_class == "singlescale" and r.select is None)
    ev = next((r.out_path for r in recipes
               if r.kind == "labeled" and r.scale_class == "singlescale" and not r.crop_regions_to), None)
    if ev is None:
        pytest.skip("no committed single-scale labeled config to compare with")
    pre_cfg, ev_cfg = yaml.safe_load(pre.read_text()), yaml.safe_load(ev.read_text())

    def image(v):          # where the image is: a labeled entry outside data/ names the folder above it
        return os.path.realpath(os.path.join(v["path"], v.get("image_key") or ""))

    in_pre = {image(v) for v in pre_cfg["volumes"]}
    expected = {v["name"] for v in ev_cfg["volumes"] if image(v) in in_pre}

    shared, _ = compare(entries(pre_cfg), entries(ev_cfg))
    assert {s.eval.name for s in shared} == expected
    assert all(s.readable == s.scored > 0 for s in shared), "baseline pretraining reads whole stores"

    assert main([str(pre), str(ev)]) == 0
    assert "Total:" in capsys.readouterr().out


def test_an_external_volume_is_the_specimen_its_name_spells():
    """A volume outside data/ sits in a folder of another lab, so its path says nothing about what
    it is: its name does, and every box of a volume held to several is that one volume."""
    cfg = {"volumes": [{"name": "em-fly-lab-brain/full_box2", "path": "/nrs/lab/brain.n5/raw",
                        "image_key": "", "format": "n5", "bounding_box": [[0, 1], [0, 2], [0, 3]]},
                       {"name": "anything", "path": "/data/em-fly-lab-brain/crop-001.zarr",
                        "image_key": "raw"}]}
    whole, crop = entries(cfg)
    assert (whole.parent, whole.crop, whole.store) == ("em-fly-lab-brain", "full", "em-fly-lab-brain/full")
    assert crop.store == "em-fly-lab-brain/crop-001" and crop.volume is None


def test_a_crop_covered_by_an_external_volume_is_listed(monkeypatch):
    """An unlabeled config that holds an external volume leaves its crops out, so the eval's store is
    no longer in it by path. The eval is still listed against the volume it was cut from, also where
    the two are filed under different parents (CREMI and FAFB)."""
    fafb = External("em-fly-fafb-v14/full", Path("/x"), "n5", covers=("em-fly-cremi/crop-*",))
    monkeypatch.setattr(overlap, "load_external", lambda: {fafb.name: fafb})
    train = [_e("box1", "em-fly-fafb-v14/full"), _e("box2", "em-fly-fafb-v14/full"),
             _e("other", "elsewhere/x")]
    ev = [_e("ev", "em-fly-cremi/crop-001_a", box=[[0, 5]] * 3)]
    shared, ((e, others),) = compare(train, ev)
    assert shared == [] and e.name == "ev" and {t.name for t in others} == {"box1", "box2"}
    text = overlap.report(Path("pre.yaml"), Path("ev.yaml"), train, ev)
    assert "pretraining also reads 1 store(s)" in text and "full [covers it]" in text
