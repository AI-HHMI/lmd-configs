"""lmd.probe.probe on a fake miao dataset: no store is opened.

Until 2026-11-01 the probe drew its patches unseeded and turned any exception into a skip, so a
labeled build could drop a volume at random (a label-poor volume failing the delivered-id gate by
luck) and say nothing about why.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from lmd import probe as lp

VOL = {"name": "v/1", "path": "/x/v/1.zarr", "label_key": "labels/l", "bounding_box": [[0, 10]] * 3}


class FakeDataset:
    """Draws like miao: each patch's label count comes from numpy's global RNG."""

    raise_on_draw: Exception | None = None

    def __init__(self, cfg):
        self._volumes = [SimpleNamespace(image_dtype="uint8", min_center=np.zeros(3),
                                         max_center=np.full(3, 10.0))]

    def __getitem__(self, i):
        if self.raise_on_draw is not None:
            raise self.raise_on_draw
        return {"label": np.arange(np.random.randint(1, 60))}


@pytest.fixture
def fake_miao(monkeypatch):
    monkeypatch.setattr("miao.config.MiaoConfig", lambda **kw: kw)
    monkeypatch.setattr("miao.dataset.VolumeDataset", FakeDataset)
    FakeDataset.raise_on_draw = None
    return FakeDataset


def test_draws_are_seeded_by_the_volume_and_leave_numpy_alone(fake_miao):
    before = np.random.get_state()[1].copy()
    a = lp.probe(VOL, {}, patch_probes=16)
    b = lp.probe(VOL, {}, patch_probes=16)
    assert a.ok and a.delivered == b.delivered
    assert np.array_equal(np.random.get_state()[1], before)
    assert lp.probe_seed(VOL) != lp.probe_seed(dict(VOL, name="v/2"))


def test_an_error_while_drawing_stops_the_build(fake_miao):
    fake_miao.raise_on_draw = OSError("read failed")
    with pytest.raises(RuntimeError, match="probe of 'v/1': drawing patch 1 of 16 failed: OSError"):
        lp.probe(VOL, {}, patch_probes=16)


def test_only_a_value_error_at_construction_reads_as_does_not_fit(monkeypatch):
    monkeypatch.setattr("miao.config.MiaoConfig", lambda **kw: kw)

    def refuse(cfg):
        raise ValueError("Valid center range collapsed")

    monkeypatch.setattr("miao.dataset.VolumeDataset", refuse)
    res = lp.probe(VOL, {})
    assert not res.ok and "collapsed" in res.error

    def broken(cfg):
        raise OSError("store unreachable")

    monkeypatch.setattr("miao.dataset.VolumeDataset", broken)
    with pytest.raises(OSError):
        lp.probe(VOL, {})


# --- fit_range: the coarse end of a volume's resolution range ---------------------------------


def _fits_up_to(monkeypatch, limit_nm):
    """A probe that constructs whenever the voxel size is at most `limit_nm`; records each try."""
    tried = []

    def fake_probe(vol, globals_, *, patch_probes=0):
        r = vol["resolutions"][0][0]
        tried.append(r)
        return lp.ProbeResult(ok=r <= limit_nm, error="" if r <= limit_nm else f"no fit at {r}")

    monkeypatch.setattr(lp, "probe", fake_probe)
    return tried


def test_fit_range_backs_off_from_the_coarse_end(monkeypatch):
    tried = _fits_up_to(monkeypatch, 10.0)
    coarse, res = lp.fit_range(VOL, {}, 4.0, 16.0)
    assert res.ok and coarse == 8.192
    assert tried == [16.0, 12.8, 10.24, 8.192]


def test_fit_range_starts_at_a_finer_seed(monkeypatch):
    tried = _fits_up_to(monkeypatch, 10.0)
    assert lp.fit_range(VOL, {}, 4.0, 16.0, seed=7.0)[0] == 7.0
    assert tried == [7.0]


def test_fit_range_always_tries_the_fine_end(monkeypatch):
    """The 1.25x steps go 5.24 -> 4.19 and would jump over a box that fits at exactly 5 nm."""
    tried = _fits_up_to(monkeypatch, 5.0)
    assert lp.fit_range(VOL, {}, 5.0, 16.0)[0] == 5.0
    assert tried[-2:] == [5.24288, 5.0]


def test_fit_range_gives_up_below_the_fine_end(monkeypatch):
    tried = _fits_up_to(monkeypatch, 3.0)
    coarse, res = lp.fit_range(VOL, {}, 4.0, 16.0)
    assert coarse is None and not res.ok
    assert min(tried) == 4.0 and tried.count(4.0) == 1
