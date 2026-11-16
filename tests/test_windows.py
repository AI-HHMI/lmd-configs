"""lmd.windows' zero-padding strip and percentile window, on synthetic histograms, and its registries
(one per percentile pair): no store is opened.

The strip was a no-op for every unsigned volume until 2026-10-01: value 0 is the first bin of a
uint16 histogram, and a guard accepted only interior bins.
"""
from __future__ import annotations

import numpy as np
import yaml

from lmd import windows as lw
from lmd.corpus import DEFAULT_WINDOW, WINDOWS, measured_windows, windows_registry
from lmd.windows import strip_fill_spike, window


def _counts(samples, dtype):
    """The histogram `lmd.windows.histogram` builds: one bin per representable value, 0 at `offset`."""
    info = np.iinfo(dtype)
    offset = -int(info.min)
    counts = np.bincount(np.asarray(samples, dtype=np.int64) + offset,
                         minlength=int(info.max) - int(info.min) + 1)
    return counts, offset


def test_uint16_zero_padding_is_stripped():
    """Tissue in 500..1500 plus 20% exact zeros and nothing in 1..100: the zeros are padding."""
    tissue = np.random.default_rng(0).integers(500, 1501, 80_000)
    counts, offset = _counts(np.concatenate([tissue, np.zeros(20_000, int)]), np.uint16)
    assert offset == 0
    assert strip_fill_spike(counts, offset)
    assert counts[0] == 0
    lo, hi = window(counts, offset)
    assert 500 <= lo < 510 and 1490 < hi <= 1500


def test_int16_zero_spike_is_still_stripped():
    """The case the strip was written for: 0 is an interior bin of a signed histogram."""
    tissue = np.random.default_rng(1).integers(300, 1301, 90_000)
    counts, offset = _counts(np.concatenate([tissue, np.zeros(10_000, int)]), np.int16)
    assert strip_fill_spike(counts, offset)
    assert counts[offset] == 0
    lo, hi = window(counts, offset)
    assert 300 <= lo < 310 and 1290 < hi <= 1300


def test_uint16_zeros_inside_the_distribution_are_kept():
    """A dark background that reaches 0 continuously is data: 0 is one of 200 equally likely values."""
    counts, offset = _counts(np.random.default_rng(2).integers(0, 200, 100_000), np.uint16)
    before = counts.copy()
    assert not strip_fill_spike(counts, offset)
    assert (counts == before).all()


def test_uint8_narrow_band_gets_its_own_window():
    """uint8 is windowed like every dtype since 2026-10-23: a band of 41 grey levels plus 10% zero
    padding gives the band's window, not miao's 0-255 (the CellMap sum159-4 case: 153-191)."""
    tissue = np.random.default_rng(3).integers(150, 191, 90_000)
    counts, offset = _counts(np.concatenate([tissue, np.zeros(10_000, int)]), np.uint8)
    assert offset == 0 and counts.size == 256
    assert strip_fill_spike(counts, offset)
    lo, hi = window(counts, offset)
    assert 150 <= lo < 152 and 188 < hi <= 190


def test_each_pair_has_its_own_registry():
    """The default pair keeps corpus/windows.yaml and every other pair has a file of its own, so a
    measurement at one pair can never land among another's."""
    assert windows_registry(DEFAULT_WINDOW) == WINDOWS
    assert windows_registry((1, 99)).name == "windows_p1-99.yaml"
    assert windows_registry((0.5, 99.5)).name == "windows_p0.5-99.5.yaml"
    assert measured_windows()[0] == DEFAULT_WINDOW and (1.0, 99.0) in measured_windows()


def test_one_histogram_cut_at_two_pairs():
    """The narrower pair of the same histogram gives a window inside the wider pair's."""
    counts, offset = _counts(np.random.default_rng(4).integers(100, 4000, 200_000), np.uint16)
    lo_wide, hi_wide = window(counts, offset, 0.1, 99.9)
    lo, hi = window(counts, offset, 1, 99)
    assert lo_wide <= lo < hi <= hi_wide


def test_derive_fills_each_registry_and_only_compares_the_rest(tmp_path, monkeypatch):
    """One read per volume, entered in every registry that lacks it; an entry a registry already
    holds is kept, and a measurement that disagrees with it is reported, not written."""
    measured = {"a/1": {(0.1, 99.9): (10, 200), (1.0, 99.0): (20, 180)},
                "b/1": {(0.1, 99.9): (5, 90), (1.0, 99.0): (8, 80)}}
    reads = []

    def fake_measure(vol, n_blocks, seed, pairs, box=None):
        reads.append(vol["name"])
        return {p: measured[vol["name"]][p] for p in pairs}, "uint8", False

    class Store:
        def __init__(self, name):
            self.name = name

        def stub(self):
            return {"name": self.name}

    class Census:
        name = "census-test"

        def by_name(self):
            return {n: Store(n) for n in measured}

    monkeypatch.setattr(lw, "measure", fake_measure)
    default, other = tmp_path / "windows.yaml", tmp_path / "windows_p1-99.yaml"
    default.write_text("# the default's header\n\na/1:\n  normalize_max: 200\n  normalize_min: 10\n"
                       "b/1:\n  normalize_max: 91\n  normalize_min: 5\n")
    derived, disagree = lw.derive(["a/1", "b/1"], Census(), pairs=[(0.1, 99.9), (1, 99)],
                                  registries={(0.1, 99.9): default, (1.0, 99.0): other}, boxes={})
    assert sorted(reads) == ["a/1", "b/1"]
    assert derived[(0.1, 99.9)] == {}
    assert yaml.safe_load(default.read_text())["b/1"] == {"normalize_min": 5, "normalize_max": 91}
    assert disagree[(0.1, 99.9)] == [("b/1", {"normalize_min": 5, "normalize_max": 91},
                                       {"normalize_min": 5, "normalize_max": 90})]
    assert yaml.safe_load(other.read_text()) == {"a/1": {"normalize_min": 20, "normalize_max": 180},
                                                 "b/1": {"normalize_min": 8, "normalize_max": 80}}
    assert other.read_text().startswith("# Per-volume intensity windows at p1-99")


def test_blocks_stay_inside_a_tissue_box():
    """With a tissue box (named axes, here on a zyx store) every block lies inside it, cut at a face
    the box is narrower than a block at; without one the lattice is the whole array, as before."""
    from types import SimpleNamespace
    store, meta = SimpleNamespace(shape=(1000, 900, 800)), SimpleNamespace(axis_names=["z", "y", "x"])
    box = {"x": (100, 700), "y": (250, 300), "z": (0, 1000)}
    blocks = lw.block_slices(store, meta, 150, 7, box=box)
    assert blocks
    for z, y, x in blocks:
        for s, axis in ((z, "z"), (y, "y"), (x, "x")):
            assert box[axis][0] <= s.start < s.stop <= box[axis][1]
        assert (y.start, y.stop) == (250, 300)
    whole = lw.block_slices(store, meta, 150, 7)
    assert all(s.start % lw.BLOCK == 0 for b in whole for s in b)
    assert any(b[2].start < 100 for b in whole) and any(b[1].start > 300 for b in whole)


def test_derive_measures_a_boxed_store_inside_its_box(tmp_path, monkeypatch):
    """`derive` hands each store its own tissue box, and none to a store without one."""
    seen = {}

    def fake_measure(vol, n_blocks, seed, pairs, box=None):
        seen[vol["name"]] = box
        return {p: (1, 2) for p in pairs}, "uint8", False

    class Store:
        def __init__(self, name):
            self.name = name

        def stub(self):
            return {"name": self.name}

    class Census:
        name = "census-test"

        def by_name(self):
            return {n: Store(n) for n in ("boxed/1", "plain/1")}

    monkeypatch.setattr(lw, "measure", fake_measure)
    box = {"x": (0, 10), "y": (0, 20), "z": (5, 30)}
    lw.derive(["boxed/1", "plain/1"], Census(), registries={(0.1, 99.9): tmp_path / "windows.yaml"},
              boxes={"boxed/1": [box]})
    assert seen == {"boxed/1": [box], "plain/1": None}


def test_blocks_of_several_boxes_are_pooled():
    """A volume held to several tissue boxes is sampled in all of them, each by its size: their
    lattice blocks are pooled before the draw. One box draws the same blocks alone or as a list."""
    from types import SimpleNamespace
    store, meta = SimpleNamespace(shape=(4000, 4000, 4000)), SimpleNamespace(axis_names=["x", "y", "z"])
    big = {"x": (0, 2048), "y": (0, 2048), "z": (0, 2048)}                    # 4096 lattice blocks
    small = {"x": (2560, 3584), "y": (2560, 3584), "z": (2560, 3584)}         # 512

    def inside(block, box):
        return all(box[a][0] <= s.start < s.stop <= box[a][1] for s, a in zip(block, "xyz"))

    blocks = lw.block_slices(store, meta, 180, 7, box=[big, small])
    n_big, n_small = sum(inside(b, big) for b in blocks), sum(inside(b, small) for b in blocks)
    assert n_big + n_small == len(blocks) == 180
    assert 0 < n_small and 4 * n_small < n_big
    assert lw.block_slices(store, meta, 50, 7, box=[big]) == lw.block_slices(store, meta, 50, 7, box=big)


def test_uint8_zero_fill_beside_tissue_that_fills_the_range_is_stripped():
    """Tissue spread over 20..230 plus 4% zero padding: 100 neighbours of 0 are the tissue itself, so
    the padding is judged against its 4 nearest values (empty here), and the window is the
    tissue's. Until 2026-11-16 it was kept, and such a window started at 0."""
    tissue = np.random.default_rng(4).integers(20, 231, 96_000)
    counts, offset = _counts(np.concatenate([tissue, np.zeros(4_000, int)]), np.uint8)
    assert strip_fill_spike(counts, offset) and counts[0] == 0
    lo, hi = window(counts, offset, 1, 99)
    assert 20 <= lo <= 24 and 226 <= hi <= 230


def test_uint8_white_fill_is_stripped_too():
    """Padding at the resin's brightness: 5% of the sample at 255, nothing at 251..254."""
    tissue = np.random.default_rng(5).integers(140, 211, 95_000)
    counts, offset = _counts(np.concatenate([tissue, np.full(5_000, 255)]), np.uint8)
    assert strip_fill_spike(counts, offset) and counts[255] == 0
    lo, hi = window(counts, offset, 1, 99)
    assert 140 <= lo <= 142 and 208 <= hi <= 210


def test_uint8_data_that_reaches_its_ends_keeps_them():
    """An equalised volume uses every value about equally, and a detector saturates: 0 and 255
    then hold a few times what their neighbours do, which is data. (Measured 2026-11-16: at most
    7 times, against 25 and up for fill.)"""
    flat = np.random.default_rng(6).integers(0, 256, 200_000)
    edges = np.concatenate([flat, np.zeros(3_000, int), np.full(3_000, 255)])     # ~5x a neighbour
    counts, offset = _counts(edges, np.uint8)
    before = counts.copy()
    assert not strip_fill_spike(counts, offset)
    assert (counts == before).all()


def test_blocks_are_read_in_order_whatever_the_batch():
    """`read_blocks` fetches several blocks at once and still yields them in the order asked for,
    so a histogram and a float sample see the same voxels as before."""
    class Future:
        def __init__(self, value):
            self.value = value

        def result(self):
            return self.value

    class Store:
        def __getitem__(self, sl):
            return type("Lazy", (), {"read": lambda self_: Future(np.array([sl]))})()

    got = [int(b[0]) for b in lw.read_blocks(Store(), list(range(37)), batch=8)]
    assert got == list(range(37))
