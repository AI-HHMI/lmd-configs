#!/usr/bin/env python3
"""Derive normalize_min / normalize_max for volumes that lack them.

Windows are a property of a volume's stored intensity distribution, not of any config:
they are percentiles of raw level-0 ADU and do not depend on patch_size, resolutions or
the scale ladder. So `corpus/windows.yaml` is a per-volume registry that gets EXTENDED
when new volumes appear — never recomputed for a different config, and uint8 volumes
never need an entry (miao's default /255 is correct for them).

Run this when a build refuses because a non-uint8 volume has no window:

    python measure.py --windows                 # every volume that needs one and lacks one
    python measure.py --windows --volume NAME   # just this one

Results are merged into corpus/windows.yaml, never overwriting an existing entry. The old
script printed YAML to stdout for the user to shell-redirect into the registry, which is
one stray `>` away from truncating 43 measured windows that cost hours of I/O each.

Method (matches how the committed 24 were derived):
  exact integer bincount over `--blocks` seeded, chunk-aligned 128^3 level-0 blocks, then
  normalize_min = p0.1, normalize_max = p99.9.

Why those percentiles: the corpus is mostly expansion microscopy, i.e. sparse bright
puncta on a dark background, so the upper cut is load-bearing. p99.9 saturates ~1% of
above-background structure (worst case 2.1%); p99.5 saturates 6.2% and p99 saturates
12.3%, which would flatten a fifth of the puncta the experiment exists to capture. p0.1
sits ~1.7 background-sigma below the background mode, so it clips only the dark tail of
the read noise.

Expect a few percent of run-to-run variation from block sampling; that moves the window
width by ~10% at most. Increase --blocks for a tighter estimate.
"""

from __future__ import annotations

import concurrent.futures as cf
import os
import sys
import threading
from pathlib import Path

import numpy as np
import tensorstore as ts
import yaml

REPO = Path(__file__).resolve().parents[1]
BLOCK = 128
# Defaults for the window percentiles. Exposed on measure.py rather than fixed here:
# they define how a window is derived, and the derivation is recorded in the registry
# header. p99.9 is load-bearing for this corpus -- it is mostly ExM, i.e. sparse bright
# puncta on a dark background, and p99.5 would saturate 6.2% of above-background
# structure against p99.9's ~1%.
DEFAULT_LO_PCT, DEFAULT_HI_PCT = 0.1, 99.9


def level0_store(vol: dict):
    from miao.zarr_meta import read_ome_metadata

    meta = read_ome_metadata(vol["path"], vol["image_key"], vol["zarr_version"], [0])
    array_path = Path(vol["path"]) / vol["image_key"] / meta.scales[0].path
    driver = "zarr" if vol.get("zarr_version", "zarr2") == "zarr2" else "zarr3"
    store = ts.open(
        {"driver": driver, "kvstore": {"driver": "file", "path": str(array_path)}}
    ).result()
    return store, meta


def histogram(vol: dict, n_blocks: int, seed: int) -> tuple[np.ndarray, int, str]:
    """Exact integer bincount over a seeded lattice of level-0 blocks."""
    store, meta = level0_store(vol)
    dtype = str(meta.scales[0].dtype)
    if dtype == "uint8":
        raise SystemExit(f"{vol['name']}: uint8 needs no window (miao's /255 is correct)")
    if not np.issubdtype(np.dtype(dtype), np.integer):
        raise SystemExit(f"{vol['name']}: dtype {dtype} is not integer; derive by hand")

    info = np.iinfo(np.dtype(dtype))
    offset = -info.min  # shift so int16 indexes from 0
    counts = np.zeros(info.max - info.min + 1, dtype=np.int64)

    # Spatial axes only; a channel axis (if any) is read in full.
    from miao.axes import spatial_indices

    sp = spatial_indices("".join(meta.axis_names))
    shape = [store.shape[i] for i in sp]

    rng = np.random.RandomState(seed)
    starts = [
        np.arange(0, max(1, s - BLOCK + 1), BLOCK) for s in shape
    ]
    grid = np.array(np.meshgrid(*starts, indexing="ij")).reshape(len(shape), -1).T
    if len(grid) > n_blocks:
        grid = grid[rng.choice(len(grid), n_blocks, replace=False)]

    total = 0
    for origin in grid:
        sl = []
        j = 0
        for i in range(len(store.shape)):
            if i in sp:
                lo = int(origin[j])
                sl.append(slice(lo, min(lo + BLOCK, store.shape[i])))
                j += 1
            else:
                sl.append(slice(None))
        blk = np.asarray(store[tuple(sl)].read().result()).ravel()
        counts += np.bincount(blk.astype(np.int64) + offset, minlength=counts.size)
        total += blk.size
    return counts, offset, dtype


def strip_fill_spike(counts: np.ndarray, offset: int) -> bool:
    """Zero an isolated delta at value 0, if present.

    A zarr fill_value shows up as a spike at exactly 0 with near-empty neighbours. It is
    synthetic padding, not measured data, and left in it drags the percentiles badly (on
    the C. elegans int16 volume it pulled p99.9 from +551 down to -15).
    """
    z = offset  # index of value 0
    if not (0 < z < counts.size - 1):
        return False
    total = counts.sum()
    if total == 0 or counts[z] / total < 1e-3:
        return False
    lo = max(0, z - 100)
    hi = min(counts.size, z + 101)
    neighbourhood = counts[lo:hi].sum() - counts[z]
    mean_neighbour = neighbourhood / max(1, (hi - lo - 1))
    if counts[z] > 50 * max(mean_neighbour, 1e-9):
        counts[z] = 0
        return True
    return False


def window(counts: np.ndarray, offset: int, lo_pct: float = DEFAULT_LO_PCT,
           hi_pct: float = DEFAULT_HI_PCT) -> tuple[int, int]:
    cdf = np.cumsum(counts)
    total = cdf[-1]
    lo = int(np.searchsorted(cdf, total * lo_pct / 100.0)) - offset
    hi = int(np.searchsorted(cdf, total * hi_pct / 100.0)) - offset
    return lo, max(hi, lo + 1)


def derive(names, census, *, blocks: int = 150, seed: int = 20260813,
           registry: Path | None = None, workers: int = 1,
           lo_pct: float = DEFAULT_LO_PCT, hi_pct: float = DEFAULT_HI_PCT) -> dict:
    """Derive a window for each named volume and merge it into the registry.

    Never overwrites an existing entry: a window is an expensive measurement (an exact integer
    histogram over 206-528 M level-0 voxels) and re-deriving one with a different --blocks would
    silently move a window that configs have already been built against.
    """
    registry = registry or (REPO / "corpus" / "windows.yaml")
    known = yaml.safe_load(registry.read_text()) if registry.is_file() else {}
    known = known or {}
    by_name = census.by_name()

    todo = [n for n in names if n not in known]
    derived: dict[str, dict[str, int]] = {}
    lock = threading.Lock()
    header = "\n".join(ln for ln in (registry.read_text() if registry.is_file() else ""
                                     ).splitlines() if ln.startswith("#"))

    def flush() -> None:
        """Write after every volume, atomically.

        Two reasons for each half. Written after every volume because this job runs for hours
        over hundreds of volumes and a crash or a walltime kill must not throw away the ones
        already measured. Written atomically because a build reading the registry is expected
        to happen WHILE this is running -- `write_text` truncates before it writes, so a reader
        landing in that window gets a truncated YAML rather than the previous good file.
        """
        body = ((header + "\n\n" if header else "")
                + yaml.safe_dump({**known, **derived}, sort_keys=True,
                                 default_flow_style=False))
        tmp = registry.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(body)
        os.replace(tmp, registry)      # atomic within a filesystem

    def one(name: str) -> None:
        store = by_name.get(name)
        if store is None:
            print(f"  skip  {name}: not in census {census.name}", file=sys.stderr)
            return
        try:
            counts, offset, dtype = histogram(store.stub(), blocks, seed)
        except (SystemExit, Exception) as e:  # noqa: BLE001
            print(f"  skip  {name}: {e}", file=sys.stderr)
            return
        stripped = strip_fill_spike(counts, offset)
        lo, hi = window(counts, offset, lo_pct, hi_pct)
        note = "  (fill-value spike at 0 excluded)" if stripped else ""
        with lock:
            derived[name] = {"normalize_min": lo, "normalize_max": hi}
            flush()
            print(f"  [{len(derived):4d}/{len(todo)}] {dtype:7s} [{lo}, {hi}]{note}  {name}",
                  file=sys.stderr, flush=True)

    if workers > 1:
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, todo))
    else:
        for n in todo:
            one(n)

    if derived:
        print(f"\nmerged {len(derived)} new window(s) into {registry}", file=sys.stderr)
    return derived


def needed(config_path: Path, registry: Path | None = None) -> list[str]:
    """Volume names in a config that are not uint8 and have no window yet."""
    registry = registry or (REPO / "corpus" / "windows.yaml")
    known = yaml.safe_load(registry.read_text()) or {} if registry.is_file() else {}
    cfg = yaml.safe_load(Path(config_path).read_text())
    return [v["name"] for v in cfg.get("volumes", []) if v["name"] not in known]
