#!/usr/bin/env python3
"""Measure the annotated region behind each volume a labeled recipe names.

What gets measured is read from the labeled recipes, so there is no second list to keep in sync.
The repo this replaces had two: a `CANDS` list here holding (volume, label) and an `ENTRIES`
list in the labeled-config builder holding (volume, short name, blurb), hand-synced across two files.

Results are MERGED into corpus/gt_{regions,subboxes}.json, never rewritten wholesale. The old
scripts rebuilt the file from whatever their run produced, so a candidate that raised was
silently absent afterwards -- and the builder then reported "no measurement in gt_regions.json"
rather than the error that actually happened.

Two coordinate traps, both of which a first version got wrong:

  1. The ratio between a label pyramid level and image level 0 must come from the SHAPES, not
     from the OME `scale` transforms. Some label groups carry a scale on their level 0 that
     already equals the level being read, which silently yields ratio 1.0 and a bbox 2-4x too
     small.
  2. A label's axis order is not the config's. Several stores are `zyx` while the config asks
     for `lcxyz`, so the box has to be permuted to xyz on the way out, not just relabelled.

MEMORY. An earlier version called np.nonzero() on a ~1.07e9-voxel label array and was killed at
73.3 GB. `nonzero` costs ndim x 8 bytes x n_nonzero and `unique` sorts a full copy, so both are
avoided: the level is chosen by element count, the extent comes from 1-D any() projections, and
instances are a bounded set union over blocks. Submit this as a job regardless.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import zarr

from .corpus import DATA, REPO

REGIONS = REPO / "corpus" / "gt_regions.json"
SUBBOXES = REPO / "corpus" / "gt_subboxes.json"
MAX_ELEMENTS = 120_000_000     # cap on the label level read whole
BLOCK = 64                     # z-block for the bounded instance-id union


def _migrate(table: dict) -> dict:
    """Bring a store-keyed measurement file up to the store::label key."""
    out = {}
    for k, rec in table.items():
        out[k if "::" in k else key(k, rec["label"])] = rec
    return out


def read_group(node: Path) -> dict:
    f = node / "zarr.json"
    attrs = (json.loads(f.read_text()).get("attributes", {}) if f.is_file()
             else json.loads((node / ".zattrs").read_text()))
    return attrs.get("ome", attrs)


def open_rel(store: Path, grp: Path, rel: str):
    """Pyramid levels are addressed relative to their group in some stores, the root in others."""
    p = grp / rel
    if not ((p / "zarr.json").is_file() or (p / ".zarray").is_file()):
        p = store / rel
    return zarr.open_array(store=str(p), mode="r")


def squeezed(shape) -> tuple:
    return tuple(int(s) for s in shape if s != 1)


def image_level0_shape(store: Path) -> tuple[tuple, str]:
    """Spatial level-0 shape of the IMAGE pyramid, which is the frame bounding_box lives in."""
    ome = read_group(store)
    ms = ome["multiscales"][0]
    if ms["datasets"][0]["path"].startswith("labels/"):    # clobbered root; real pyramid in raw/
        ome = read_group(store / "raw")
        ms = ome["multiscales"][0]
        a = open_rel(store, store / "raw", ms["datasets"][0]["path"])
    else:
        a = open_rel(store, store, ms["datasets"][0]["path"])
    axes = "".join(ax["name"] for ax in ms["axes"])
    keep = [i for i, ax in enumerate(ms["axes"]) if ax.get("type", "space") == "space"]
    return squeezed(a.shape), "".join(axes[i] for i in keep)


def _spatial(ms) -> list[int]:
    return [i for i, a in enumerate(ms["axes"]) if a.get("type", "space") == "space"]


def level_transform(ms, level: int) -> tuple[list[float], list[float] | None]:
    """(scale, translation) of one pyramid level, spatial axes only, outer transform applied.

    Translation is what locates an annotated crop inside its volume. CellMap label groups sit at
    offsets of tens of thousands of nm -- thousands of image voxels -- so a measurement that
    ignores it does not merely lose precision, it reports the wrong tissue.
    """
    idx = _spatial(ms)
    ct = ms["datasets"][level].get("coordinateTransformations") or []
    outer = ms.get("coordinateTransformations") or []
    scale = next((c["scale"] for c in ct if c.get("type") == "scale"), None)
    trans = next((c["translation"] for c in ct if c.get("type") == "translation"), None)
    oscale = next((c["scale"] for c in outer if c.get("type") == "scale"), None)
    if scale and oscale and len(scale) == len(oscale):
        scale = [a * b for a, b in zip(scale, oscale)]
    return ([scale[i] for i in idx] if scale else None,
            [trans[i] for i in idx] if trans else None)


def image_level0_frame(store: Path):
    """(spatial shape, spatial axis string, spatial scale) of the IMAGE pyramid."""
    ome = read_group(store)
    ms = ome["multiscales"][0]
    prefix = store
    if ms["datasets"][0]["path"].startswith("labels/"):
        ome = read_group(store / "raw"); ms = ome["multiscales"][0]; prefix = store / "raw"
    a = open_rel(store, prefix, ms["datasets"][0]["path"])
    axes = "".join(x["name"] for x in ms["axes"])
    idx = _spatial(ms)
    scale, _ = level_transform(ms, 0)
    return squeezed(a.shape), "".join(axes[i] for i in idx), scale


def pick_level(store: Path, grp: Path, ds: list) -> int:
    for i, entry in enumerate(ds):
        a = open_rel(store, grp, entry["path"])
        if int(np.prod(a.shape)) <= MAX_ELEMENTS:
            return i
    return len(ds) - 1


def extent_and_stats(a):
    """(lo, hi, fg fraction in box, instance count) in the read level's own voxels."""
    sh = squeezed(a.shape)
    ndim = len(sh)
    fg = np.asarray(a[:]).reshape(sh) != 0
    if not fg.any():
        return np.zeros(ndim, int), np.zeros(ndim, int), 0.0, 0
    lo, hi = np.zeros(ndim, int), np.zeros(ndim, int)
    for ax in range(ndim):
        idx = np.flatnonzero(fg.any(axis=tuple(i for i in range(ndim) if i != ax)))
        lo[ax], hi[ax] = int(idx[0]), int(idx[-1]) + 1
    del fg

    ids: set[int] = set()
    inbox_nz = 0
    lead = a.ndim - ndim
    rest = tuple(slice(int(lo[i]), int(hi[i])) for i in range(1, ndim))
    for start in range(int(lo[0]), int(hi[0]), BLOCK):
        stop = min(start + BLOCK, int(hi[0]))
        blk = np.asarray(a[(slice(None),) * lead + (slice(start, stop),) + rest])
        ids.update(np.unique(blk).tolist())
        inbox_nz += int((blk != 0).sum())
        del blk
    ids.discard(0)
    inbox_n = int(np.prod(hi - lo))
    return lo, hi, inbox_nz / inbox_n, len(ids)


def measure_whole(store_name: str, label: str) -> dict:
    """The label's non-zero extent, as miao's `bounding_box` wants it: [[min, max], ...] in the
    IMAGE's finest-scale voxels, xyz order.

    Two ways to map label voxels into the image frame, and which one is correct depends on the
    store:

    * **Translation present** -- the label is an annotated CROP sitting at an offset inside a
      much larger volume, as every CellMap `public_gt-all_organelles-cropNNN` group is. Map
      through physical coordinates: image_voxel = (translation + label_voxel * label_scale) /
      image_scale. Ignoring the offset places the box at the origin, in the wrong tissue
      entirely -- CellMap offsets run to ~20,000 nm, thousands of image voxels.

    * **No translation** -- the label spans the whole image, and the ratio comes from the
      SHAPES rather than the scale transforms. That is deliberate and load-bearing: some label
      groups here carry a level-0 scale that already equals the level being read, which
      silently yields ratio 1.0 and a box 2-4x too small. Every currently measured volume takes
      this path, so it stays the validated default.
    """
    store = DATA / f"{store_name}.zarr"
    img_shape, img_axes, img_scale = image_level0_frame(store)
    grp = store / "labels" / label
    ms = read_group(grp)["multiscales"][0]
    ds = ms["datasets"]
    ci = pick_level(store, grp, ds)
    a = open_rel(store, grp, ds[ci]["path"])
    lo, hi, fg, ninst = extent_and_stats(a)

    lab_axes = "".join(x["name"] for x in ms["axes"] if x.get("type", "space") == "space")
    lab_scale, lab_trans = level_transform(ms, ci)
    img_in_lab_order = np.array([img_shape[img_axes.index(c)] for c in lab_axes], float)

    if lab_trans is not None and any(abs(t) > 1e-9 for t in lab_trans):
        img_scale_in_lab = np.array([img_scale[img_axes.index(c)] for c in lab_axes], float)
        t = np.array(lab_trans, float)
        ls = np.array(lab_scale, float)
        lo0 = np.floor((t + lo * ls) / img_scale_in_lab).astype(int)
        hi0 = np.ceil((t + hi * ls) / img_scale_in_lab).astype(int)
        how = "translation"
    else:
        ratio = img_in_lab_order / np.array(squeezed(a.shape), float)
        lo0 = np.floor(lo * ratio).astype(int)
        hi0 = np.ceil(hi * ratio).astype(int)
        how = "shape-ratio"

    lo0 = np.maximum(lo0, 0)
    hi0 = np.minimum(hi0, img_in_lab_order.astype(int))
    box_xyz = [[int(lo0[lab_axes.index(c)]), int(hi0[lab_axes.index(c)])] for c in "xyz"]
    nv = float(np.prod([b - a_ for a_, b in box_xyz]))
    return dict(label=label, bbox_xyz=box_xyz, fg=fg, gvox=nv / 1e9, instances=ninst,
                level=ci, label_axes=lab_axes, image_axes=img_axes,
                image_shape=list(img_shape), located_by=how)


def measure_subbox(store_name: str, label: str, edge: list[int]) -> dict:
    """A centred sub-box of a volume too large to score whole, measured at level 0 in the box
    actually proposed rather than trusting a whole-volume average."""
    store = DATA / f"{store_name}.zarr"
    grp = store / "labels" / label
    ms = read_group(grp)["multiscales"][0]
    axes = "".join(a["name"] for a in ms["axes"] if a.get("type", "space") == "space")
    a0 = open_rel(store, grp, ms["datasets"][0]["path"])
    shape = tuple(int(s) for s in a0.shape if s != 1)

    edge_lab = [edge["xyz".index(c)] for c in axes]
    lo = [max(0, s // 2 - e // 2) for s, e in zip(shape, edge_lab)]
    hi = [min(s, l + e) for s, l, e in zip(shape, lo, edge_lab)]
    lead = a0.ndim - len(shape)
    blk = np.asarray(a0[(slice(None),) * lead + tuple(slice(l, h) for l, h in zip(lo, hi))])
    u = np.unique(blk)
    ninst = len(u) - (1 if 0 in u else 0)
    fg = float((blk != 0).mean())
    box_xyz = [[int(lo[axes.index(c)]), int(hi[axes.index(c)])] for c in "xyz"]
    nv = float(np.prod([b - a_ for a_, b in box_xyz]))
    return dict(label=label, bbox_xyz=box_xyz, fg=fg, gvox=nv / 1e9, instances=ninst)


def key(store: str, label: str) -> str:
    """Measurement key. Must include the label, not just the store.

    A CellMap volume carries 18-42 separate `public_gt-all_organelles-cropNNN` groups, each a
    different annotated crop of the same store. Keying by store alone silently gave them all
    one measurement -- the first one written.
    """
    return f"{store}::{label}"


def run(recipes, *, force: bool = False) -> dict:
    """Measure everything the labeled recipes ask for that is not measured yet."""
    regions = _migrate(json.loads(REGIONS.read_text()) if REGIONS.is_file() else {})
    subboxes = _migrate(json.loads(SUBBOXES.read_text()) if SUBBOXES.is_file() else {})

    wanted = {}
    for r in recipes:
        if r.kind != "labeled":
            continue
        for v in r.volumes:
            wanted[(key(v.store, v.label), v.is_subbox)] = v

    done, failed = 0, []
    for (k, is_subbox), ev in sorted(wanted.items()):
        table = subboxes if is_subbox else regions
        if k in table and not force:
            print(f"  have  {k}")
            continue
        try:
            rec = (measure_subbox(ev.store, ev.label, ev.region) if is_subbox
                   else measure_whole(ev.store, ev.label))
        except Exception as e:  # noqa: BLE001
            failed.append((k, f"{type(e).__name__}: {e}"))
            print(f"  FAIL  {k}: {type(e).__name__}: {e}")
            continue
        table[k] = rec
        done += 1
        print(f"  {100 * rec['fg']:5.1f}% GT  {rec['instances']:>7,} label(s)  "
              f"{rec['gvox']:7.3f} G  {k}")

    REGIONS.write_text(json.dumps(regions, indent=1))
    SUBBOXES.write_text(json.dumps(subboxes, indent=1))
    print(f"\n{done} measured, {len(failed)} failed, "
          f"{len(regions)} regions and {len(subboxes)} sub-boxes on record")
    if failed:
        print("\nFailures are NOT silently dropped from the json — the previous measurement, "
              "if any,\nis still there. Fix the cause and re-run; nothing else is re-measured.")
    return {"measured": done, "failed": failed}
