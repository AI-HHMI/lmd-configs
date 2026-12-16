#!/usr/bin/env python3
"""Derive normalize_min / normalize_max for volumes that lack them.

Windows are a property of a volume's stored intensity distribution, not of any config:
they are percentiles of raw level-0 ADU and do not depend on patch_size, resolutions or
the scale ladder. So `corpus/windows.yaml` (and each sibling registry, one per percentile pair) is
a per-volume registry that gets EXTENDED when new volumes appear — never recomputed for a
different config.

Every volume needs an entry, uint8 included. miao's default divides by the dtype maximum, which
is right only for a volume that fills its container: until 2026-10-23 uint8 volumes were
exempt on that assumption, and measured that day, 9 of the 180 uint8 volumes in the 8 nm
pretraining corpus used only 38-122 of their 256 grey levels (4.3% of its draws), five of them
under 64. A window stretches each to the same percentile range as every other volume.

Run this when a build refuses because a volume has no window:

    python measure.py --windows                 # every volume missing from any registry
    python measure.py --windows --volume NAME   # just this one
    python measure.py --windows --window 1 99   # one percentile pair; a new pair starts its file

Each percentile pair has a registry of its own: corpus/windows.yaml for the default p0.1 / p99.9,
corpus/windows_p<lo>-<hi>.yaml for any other, which a recipe picks with `window: [lo, hi]`. One
read of a volume serves every pair. Results are merged in, never overwriting an existing entry;
a volume a registry already holds is re-measured only to compare. The old script printed YAML to
stdout for the user to shell-redirect into the registry, which is one stray `>` away from
truncating 43 measured windows that cost hours of I/O each.

Method: exact integer bincount over `--blocks` seeded, chunk-aligned 128^3 level-0 blocks, then
normalize_min = p_lo, normalize_max = p_hi (p0.1 and p99.9 for the default pair). The blocks of a
store with a tissue box (corpus/tissue_boxes.yaml) are drawn inside the box, since 2026-11-01. Re-measured on
2026-10-23, every committed window reproduces exactly except the first 24 (2026-08-13), which an
earlier script took from 98-252 blocks per volume; their widths differ by up to 13%.

Float volumes (float32 ExM exports, first seen 2026-09-20) take the same blocks and the same
percentiles, computed exactly over the sampled values rather than through a bincount, and are
written to the registry as floats. This matters more for them than for the 16-bit volumes:
miao's fallback for a float dtype is NO scaling at all (`_normalize_image_tensor` divides by
the dtype maximum only for integer types), so a float32 volume holding values in the hundreds
to tens of thousands would reach the model unnormalized. A zarr fill value shows up in float
data as an isolated spike at exactly 0.0 (1.6% of one iSIM volume) and is stripped the same way
the integer path strips its zero spike, by comparing it with its immediate neighbourhood.

Why those percentiles: the corpus is mostly expansion microscopy, i.e. sparse bright
puncta on a dark background, so the upper cut is load-bearing. p99.9 saturates ~1% of
above-background structure (worst case 2.1%); p99.5 saturates 6.2% and p99 saturates
12.3%, which would flatten a fifth of the puncta the experiment exists to capture. p0.1
sits ~1.7 background-sigma below the background mode, so it clips only the dark tail of
the read noise. p1 / p99 (corpus/windows_p1-99.yaml, 2026-10-23) is there to test that choice.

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

from .corpus import DEFAULT_WINDOW, load_tissue_boxes, window_label, windows_registry

REPO = Path(__file__).resolve().parents[1]
BLOCK = 128
# The default window percentiles (lmd.corpus.DEFAULT_WINDOW). A recipe may pick another pair with
# `window:`, measured into its own registry; the derivation is recorded in each registry's header.
# p99.9 is load-bearing for this corpus -- it is mostly ExM, i.e. sparse bright puncta on a dark
# background, and p99.5 would saturate 6.2% of above-background structure against p99.9's ~1%.
DEFAULT_LO_PCT, DEFAULT_HI_PCT = DEFAULT_WINDOW


def finest(meta):
    """The metadata of a volume's finest level: level 0, or the first one written (an N5 pyramid
    whose `s0` was never exported starts at `s1`)."""
    return meta.scales[min(meta.scales)]


def level0_store(vol: dict):
    """A volume's finest level, opened with tensorstore, and its pyramid metadata. An N5 or
    precomputed volume goes through miao's readers for those, and so does any volume in a bucket,
    whose `path` is an address."""
    from miao.store import is_url, join_path

    if vol["format"] in ("n5", "precomputed") or is_url(vol["path"]):
        from miao.formats import read_metadata
        from miao.store import open_store

        meta = read_metadata(vol["path"], vol["image_key"], vol["format"])
        return open_store(join_path(vol["path"], vol["image_key"], finest(meta).path),
                          vol["format"]), meta

    from miao.zarr_meta import read_ome_metadata

    meta = read_ome_metadata(vol["path"], vol["image_key"], vol["format"], [0])
    array_path = Path(vol["path"]) / vol["image_key"] / meta.scales[0].path
    driver = "zarr" if vol["format"] == "zarr2" else "zarr3"
    store = ts.open(
        {"driver": driver, "kvstore": {"driver": "file", "path": str(array_path)}}
    ).result()
    return store, meta


def block_slices(store, meta, n_blocks: int, seed: int, box: dict | list | None = None
                 ) -> list[tuple]:
    """A seeded lattice of chunk-aligned 128^3 level-0 blocks, as index tuples over every axis.

    Spatial axes only are tiled; a channel axis (if any) is read in full. Shared by the integer
    and float paths so that the two sample exactly the same voxels for the same seed. With `box`
    (a tissue box, {"x": (lo, hi), ...} in level-0 voxels) only lattice blocks inside it are drawn,
    cut at its faces on an axis where it is narrower than a block; without one the lattice covers
    the whole array, exactly as before boxes existed. A list of boxes (a volume held to several)
    pools their lattice blocks and draws from the pool, so each box is sampled by its size.
    """
    from miao.axes import spatial_indices

    sp = spatial_indices("".join(meta.axis_names))
    shape = [store.shape[i] for i in sp]
    boxes = [] if box is None else [box] if isinstance(box, dict) else list(box)
    bounds_of = [[(0, s) for s in shape]] if not boxes else [
        [b[meta.axis_names[i]] for i in sp] for b in boxes]

    rng = np.random.RandomState(seed)
    grids = []
    for bounds in bounds_of:
        if not boxes:
            starts = [
                np.arange(0, max(1, s - BLOCK + 1), BLOCK) for s in shape
            ]
        else:
            starts = []
            for lo, hi in bounds:
                inside = np.arange(-(-lo // BLOCK) * BLOCK, hi - BLOCK + 1, BLOCK)
                starts.append(inside if inside.size else np.array([lo]))
        grids.append(np.array(np.meshgrid(*starts, indexing="ij")).reshape(len(shape), -1).T)
    grid = np.concatenate(grids)
    which = np.concatenate([np.full(len(g), k) for k, g in enumerate(grids)])
    if len(grid) > n_blocks:
        pick = rng.choice(len(grid), n_blocks, replace=False)
        grid, which = grid[pick], which[pick]

    out = []
    for origin, k in zip(grid, which):
        bounds = bounds_of[k]
        sl = []
        j = 0
        for i in range(len(store.shape)):
            if i in sp:
                lo = int(origin[j])
                sl.append(slice(lo, min(lo + BLOCK, store.shape[i], bounds[j][1])))
                j += 1
            else:
                sl.append(slice(None))
        out.append(tuple(sl))
    return out


def read_blocks(store, slices: list[tuple], batch: int = 16):
    """The blocks at `slices`, in order, fetched `batch` at a time.

    tensorstore reads a batch concurrently, which changes nothing about what is read and a great
    deal about how long it takes where a block is expensive: a volume stored in 1024^3 gzip
    blocks (the two cuttlefish N5 volumes) pays a 1 GB decompression for every 128^3 block, and
    150 of them one after the other took more than ten minutes. 16 at a time bounds what is held
    in memory to 16 chunks.
    """
    for i in range(0, len(slices), batch):
        pending = [store[sl].read() for sl in slices[i:i + batch]]
        for future in pending:
            yield np.asarray(future.result())


def histogram(vol: dict, n_blocks: int, seed: int, box: dict | list | None = None
              ) -> tuple[np.ndarray, int, str]:
    """Exact integer bincount over a seeded lattice of level-0 blocks (inside `box`, if given)."""
    store, meta = level0_store(vol)
    dtype = str(finest(meta).dtype)
    if not np.issubdtype(np.dtype(dtype), np.integer):
        raise SystemExit(f"{vol['name']}: dtype {dtype} is not integer; use float_samples")

    info = np.iinfo(np.dtype(dtype))
    offset = -info.min  # shift so int16 indexes from 0
    counts = np.zeros(info.max - info.min + 1, dtype=np.int64)

    for blk in read_blocks(store, block_slices(store, meta, n_blocks, seed, box)):
        counts += np.bincount(blk.ravel().astype(np.int64) + offset, minlength=counts.size)
    return counts, offset, dtype


def float_samples(vol: dict, n_blocks: int, seed: int, box: dict | list | None = None
                  ) -> tuple[np.ndarray, str]:
    """Every finite value of the same seeded lattice of level-0 blocks, for a float volume.

    150 blocks of 128^3 float32 is 1.26 GB in memory, which is what it costs to make the
    percentiles exact rather than binned; a bin fine enough for the dark tail of a volume whose
    maximum is a few hot voxels would need more.
    """
    store, meta = level0_store(vol)
    dtype = str(finest(meta).dtype)
    if np.issubdtype(np.dtype(dtype), np.integer):
        raise SystemExit(f"{vol['name']}: dtype {dtype} is integer; use histogram")
    parts = [blk.ravel()
             for blk in read_blocks(store, block_slices(store, meta, n_blocks, seed, box))]
    vals = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    return vals[np.isfinite(vals)], dtype


def _is_spike(counts: np.ndarray, v: int, total: int, width: int, factor: float) -> bool:
    """True when bin `v` holds at least 0.1% of `total` and more than `factor` times the mean of
    the bins within `width` of it."""
    if total == 0 or counts[v] / total < 1e-3:
        return False
    lo, hi = max(0, v - width), min(counts.size, v + width + 1)
    mean_neighbour = (counts[lo:hi].sum() - counts[v]) / max(1, hi - lo - 1)
    return bool(counts[v] > factor * max(mean_neighbour, 1e-9))


def strip_fill_spike(counts: np.ndarray, offset: int) -> bool:
    """Zero an isolated delta of fill, if present: at value 0, and in an 8-bit volume also at its
    top value.

    A zarr fill_value shows up as a spike at exactly 0 with near-empty neighbours. It is
    synthetic padding, not measured data, and left in it drags the percentiles badly (on
    the C. elegans int16 volume it pulled p99.9 from +551 down to -15).

    For an unsigned dtype value 0 is the first bin, so the neighbourhood is the 100 bins above
    it only. Until 2026-10-01 a guard required 0 to be an interior bin, which skipped every
    unsigned volume: no uint16 window derived before then had its zero padding stripped (on
    C. elegans comma-1 ch0, 23% padding gave [0, 33742] for tissue spanning 31895-33752).

    An 8-bit volume is judged differently, since 2026-11-16, for two reasons. Its tissue spreads
    over most of the 256 values, so 100 neighbours of 0 are the tissue itself and a spike of zero
    padding is never 50 times their mean; and its fill is as often white as black (255: volumes
    padded at the resin's brightness). Measured that day on the 54 volumes outside data/, inside
    their tissue boxes: 1-7% of a sample sat at exactly 0 with 0.000-0.02% at each of 1-4, and 20
    windows started at 0 where LMD's all-tissue crops of the same datasets start at 30-60; three
    more ended at 255 (0.7-5% of the sample, 0.000-0.002% at 251-254). So for 8 bits the spike is
    tested at both ends, against the mean of its 4 nearest values, with a factor of 20: the fill
    spikes measured were 25 to several thousand times their neighbours, and the dark or bright
    edge of real data (equalised FlyEM volumes, a saturated detector) at most 7 times.
    """
    z = offset  # index of value 0
    if not (0 <= z < counts.size):
        return False
    total = counts.sum()
    if counts.size > 256:
        if _is_spike(counts, z, total, 100, 50):
            counts[z] = 0
            return True
        return False
    stripped = False
    for v in (z, counts.size - 1):
        if _is_spike(counts, v, total, 4, 20):
            counts[v] = 0
            stripped = True
    return stripped


def window(counts: np.ndarray, offset: int, lo_pct: float = DEFAULT_LO_PCT,
           hi_pct: float = DEFAULT_HI_PCT) -> tuple[int, int]:
    cdf = np.cumsum(counts)
    total = cdf[-1]
    lo = int(np.searchsorted(cdf, total * lo_pct / 100.0)) - offset
    hi = int(np.searchsorted(cdf, total * hi_pct / 100.0)) - offset
    return lo, max(hi, lo + 1)


def strip_zero_spike(vals: np.ndarray) -> tuple[np.ndarray, bool]:
    """Float analogue of `strip_fill_spike`: drop exact 0.0 when it is an isolated delta.

    Same two tests as the integer path. The spike must hold at least 1e-3 of the sample, and it
    must stand 50x above the MEAN of its neighbourhood. The integer path averages over the 200
    one-ADU bins on either side of zero; a float histogram has no natural bin, so the
    neighbourhood is the values within 1e-4 of the sampled range on either side of zero,
    treated as 200 equal slices -- i.e. the spike must exceed a quarter of everything in it.
    Measured 2026-09-20 on the iSIM volumes: 1.58% and 0.18% exact zeros against non-zero
    values starting at 0.003 and 4.7 and a p0.1 of 16 and 39, i.e. padding, not signal.
    """
    n = vals.size
    if n == 0:
        return vals, False
    zeros = int(np.count_nonzero(vals == 0))
    if zeros / n < 1e-3:
        return vals, False
    delta = 1e-4 * float(vals.max() - vals.min())
    near = int(np.count_nonzero((vals != 0) & (np.abs(vals) <= delta)))
    if zeros > 50 * max(near / 200.0, 1e-9):
        return vals[vals != 0], True
    return vals, False


def float_window(vals: np.ndarray, lo_pct: float = DEFAULT_LO_PCT,
                 hi_pct: float = DEFAULT_HI_PCT) -> tuple[float, float]:
    """Exact percentiles of the sampled values, to 6 significant digits."""
    lo, hi = (float(x) for x in np.percentile(vals, [lo_pct, hi_pct]))
    lo = float(f"{lo:.6g}")
    hi = float(f"{hi:.6g}")
    if hi <= lo:
        hi = float(np.nextafter(np.float32(lo), np.float32(np.inf)))
    return lo, hi


def measure(vol: dict, n_blocks: int, seed: int, pairs=(DEFAULT_WINDOW,),
            box: dict | list | None = None
            ) -> tuple[dict, str, bool]:
    """({pair: (normalize_min, normalize_max)}, dtype, fill-spike stripped) for one volume, by
    dtype: one read of its blocks (inside its tissue box, if given), cut at every percentile pair
    asked for."""
    _, meta = level0_store(vol)
    dtype = str(finest(meta).dtype)
    if np.issubdtype(np.dtype(dtype), np.integer):
        counts, offset, dtype = histogram(vol, n_blocks, seed, box)
        stripped = strip_fill_spike(counts, offset)
        return {p: window(counts, offset, *p) for p in pairs}, dtype, stripped
    vals, dtype = float_samples(vol, n_blocks, seed, box)
    vals, stripped = strip_zero_spike(vals)
    if vals.size == 0:
        raise SystemExit(f"{vol['name']}: no finite non-fill values in the sampled blocks")
    return {p: float_window(vals, *p) for p in pairs}, dtype, stripped


def _new_header(pct: tuple[float, float]) -> str:
    """The header of a registry that does not exist yet."""
    return "\n".join([
        f"# Per-volume intensity windows at {window_label(pct)}: normalize_min = p{pct[0]:g}, "
        f"normalize_max = p{pct[1]:g}",
        "# of each volume's stored values, by the blocks, seed and method that corpus/windows.yaml",
        "# (the default pair) documents. Written by `measure.py --windows`; a recipe reads it with",
        f"# `window: [{pct[0]:g}, {pct[1]:g}]`."])


def derive(names, census, *, blocks: int = 150, seed: int = 20260813, workers: int = 1,
           pairs=(DEFAULT_WINDOW,), registries: dict | None = None, boxes: dict | None = None
           ) -> tuple[dict, dict]:
    """Derive each named volume's window at every percentile pair, merging each pair into its own
    registry (`lmd.corpus.windows_registry`; `registries` replaces that mapping, for tests).

    A store with a tissue box (corpus/tissue_boxes.yaml; `boxes` replaces it, for tests) is measured
    inside its box, since 2026-11-01: every config samples it there, so what lies outside -- zero
    margins, resin -- must not set its window. The 12 boxed stores whose windows predate this keep
    whole-store windows; re-measuring one now reports a disagreement, as for any changed method.

    One read of a volume serves every pair. A volume already in a pair's registry is never
    re-entered there: a window is an expensive measurement (an exact integer histogram over
    206-528 M level-0 voxels) and re-deriving one with a different --blocks would silently move a
    window that configs have already been built against. The new measurement is compared with
    the entry instead: the same blocks and seed reproduce a window exactly, so a disagreement
    means the store or the method has changed since, and it is reported, not written.

    Integer volumes get integer window bounds, float volumes float ones (see `measure`).
    Returns ({pair: {name: new entry}}, {pair: [(name, registry entry, measured entry)]}).
    """
    pairs = [(float(lo), float(hi)) for lo, hi in pairs]
    registries = registries or {p: windows_registry(p) for p in pairs}
    known, headers = {}, {}
    for p in pairs:
        text = registries[p].read_text() if registries[p].is_file() else ""
        known[p] = yaml.safe_load(text) or {}
        headers[p] = ("\n".join(ln for ln in text.splitlines() if ln.startswith("#"))
                      or _new_header(p))
    by_name = census.by_name()
    boxes = load_tissue_boxes() if boxes is None else boxes

    todo = [n for n in names if any(n not in known[p] for p in pairs)]
    derived: dict = {p: {} for p in pairs}
    compared: dict = {p: 0 for p in pairs}
    disagree: dict = {p: [] for p in pairs}
    finished: list[str] = []
    lock = threading.Lock()

    def flush(p) -> None:
        """Write after every volume, atomically.

        Two reasons for each half. Written after every volume because this job runs for hours
        over hundreds of volumes and a crash or a walltime kill must not throw away the ones
        already measured. Written atomically because a build reading the registry is expected
        to happen WHILE this is running -- `write_text` truncates before it writes, so a reader
        landing in that window gets a truncated YAML rather than the previous good file.
        """
        body = (headers[p] + "\n\n"
                + yaml.safe_dump({**known[p], **derived[p]}, sort_keys=True,
                                 default_flow_style=False))
        tmp = registries[p].with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(body)
        os.replace(tmp, registries[p])      # atomic within a filesystem

    def one(name: str) -> None:
        store = by_name.get(name)
        if store is None:
            print(f"  skip  {name}: not in census {census.name}", file=sys.stderr)
            return
        try:
            wins, dtype, stripped = measure(store.stub(), blocks, seed, pairs, box=boxes.get(name))
        except (SystemExit, Exception) as e:  # noqa: BLE001
            print(f"  skip  {name}: {e}", file=sys.stderr)
            return
        note = "  (fill spike excluded)" if stripped else ""
        note += ("" if name not in boxes else "  (inside its tissue box)"
                 if len(boxes[name]) == 1 else f"  (inside its {len(boxes[name])} tissue boxes)")
        with lock:
            for p, (lo, hi) in wins.items():
                entry = {"normalize_min": lo, "normalize_max": hi}
                if name in known[p]:
                    compared[p] += 1
                    if known[p][name] != entry:
                        disagree[p].append((name, known[p][name], entry))
                else:
                    derived[p][name] = entry
                    flush(p)
            finished.append(name)
            shown = "  ".join(f"{window_label(p)} [{lo}, {hi}]" for p, (lo, hi) in wins.items())
            print(f"  [{len(finished):4d}/{len(todo)}] {dtype:7s} {shown}{note}  {name}",
                  file=sys.stderr, flush=True)

    if workers > 1:
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, todo))
    else:
        for n in todo:
            one(n)

    for p in pairs:
        reg = registries[p]
        if derived[p]:
            print(f"\nmerged {len(derived[p])} new window(s) into {reg}", file=sys.stderr)
        if compared[p]:
            print(f"\nre-measured {compared[p]} volume(s) already in {reg.name}: "
                  f"{compared[p] - len(disagree[p])} agree exactly", file=sys.stderr)
        for name, kept, now in disagree[p]:
            print(f"    differs (registry kept): {name}  registry "
                  f"[{kept['normalize_min']}, {kept['normalize_max']}], measured "
                  f"[{now['normalize_min']}, {now['normalize_max']}]", file=sys.stderr)
    return derived, disagree


def needed(config_path: Path, registry: Path | None = None) -> list[str]:
    """Volume names in a config that have no window yet."""
    registry = registry or (REPO / "corpus" / "windows.yaml")
    known = yaml.safe_load(registry.read_text()) or {} if registry.is_file() else {}
    cfg = yaml.safe_load(Path(config_path).read_text())
    return [v["name"] for v in cfg.get("volumes", []) if v["name"] not in known]
