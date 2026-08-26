#!/usr/bin/env python3
"""Derive normalize_min / normalize_max for volumes that lack them.

Windows are a property of a volume's stored intensity distribution, not of any config:
they are percentiles of raw level-0 ADU and do not depend on patch_size, resolutions or
the scale ladder. So `source/normalize_windows.yaml` is a per-volume registry that gets
EXTENDED when new volumes appear — it is never recomputed for a different config, and
uint8 volumes never need an entry (miao's default /255 is correct for them).

Run this only when `build_configs.py` refuses because a non-uint8 volume has no window.

    python generators/derive_windows.py --config lmd_pretraining_singlescale_min1Gvox_patch256_sizeexp0.4.yaml
    python generators/derive_windows.py --volume <name> [--volume <name> ...]
    python generators/derive_windows.py --config <cfg> --blocks 250 >> source/normalize_windows.yaml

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

import argparse
import sys
from pathlib import Path

import numpy as np
import tensorstore as ts
import yaml

REPO = Path(__file__).resolve().parents[1]
BLOCK = 128
LO_PCT, HI_PCT = 0.1, 99.9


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


def window(counts: np.ndarray, offset: int) -> tuple[int, int]:
    cdf = np.cumsum(counts)
    total = cdf[-1]
    lo = int(np.searchsorted(cdf, total * LO_PCT / 100.0)) - offset
    hi = int(np.searchsorted(cdf, total * HI_PCT / 100.0)) - offset
    return lo, max(hi, lo + 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path,
                    help="config whose volumes to check; derives only the missing ones")
    ap.add_argument("--volume", action="append", default=[],
                    help="volume name from the source config (repeatable)")
    ap.add_argument("--source", type=Path, default=REPO / "source" / "lmd_all_source.yaml")
    ap.add_argument("--windows", type=Path, default=REPO / "source" / "normalize_windows.yaml")
    ap.add_argument("--blocks", type=int, default=150, help="128^3 blocks to sample")
    ap.add_argument("--seed", type=int, default=20260813)
    args = ap.parse_args()

    known = yaml.safe_load(args.windows.read_text()) or {}
    by_name = {v["name"]: v for v in yaml.safe_load(args.source.read_text())["volumes"]}

    if args.config:
        cfg = yaml.safe_load(args.config.read_text())
        wanted = [v["name"] for v in cfg["volumes"] if v["name"] not in known]
    else:
        wanted = args.volume
    if not wanted:
        print("nothing to derive — every volume already has a window or is uint8",
              file=sys.stderr)
        return 0

    out: dict[str, dict[str, int]] = {}
    for name in wanted:
        vol = by_name.get(name)
        if vol is None:
            print(f"  skip  {name}: not in {args.source.name}", file=sys.stderr)
            continue
        vol = {k: v for k, v in vol.items() if k != "exp_factor"}
        try:
            counts, offset, dtype = histogram(vol, args.blocks, args.seed)
        except SystemExit as e:
            print(f"  skip  {name}: {e}", file=sys.stderr)
            continue
        stripped = strip_fill_spike(counts, offset)
        lo, hi = window(counts, offset)
        out[name] = {"normalize_min": lo, "normalize_max": hi}
        note = "  (fill-value spike at 0 excluded)" if stripped else ""
        print(f"  {dtype:7s} [{lo}, {hi}]{note}  {name}", file=sys.stderr)

    if out:
        print(yaml.safe_dump(out, sort_keys=False, default_flow_style=False), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
