"""lmd.windows' zero-padding strip and percentile window, on synthetic histograms: no store is opened.

The strip was a no-op for every unsigned volume until 2026-10-01: value 0 is the first bin of a
uint16 histogram, and a guard accepted only interior bins.
"""
from __future__ import annotations

import numpy as np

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
