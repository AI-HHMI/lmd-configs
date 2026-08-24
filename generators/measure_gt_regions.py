#!/usr/bin/env python3
"""Locate the annotated sub-region of each instance-segmentation GT candidate.

Three of the LICONN volumes annotate an offset sub-box rather than the whole crop, so a config
naming the volume without a `bounding_box` would draw most of its eval patches from unannotated
space and score them as background. This finds each label's non-zero extent and expresses it the
way miao's `VolumeConfig.bounding_box` wants it: **[[min, max], ...] in the IMAGE's finest-scale
voxels, in output_axes spatial order (xyz)**.

Two coordinate traps, both of which a first version got wrong:

  1. The ratio between a label pyramid level and image level 0 must come from the SHAPES, not from
     the OME `scale` transforms. Some label groups here carry a scale on their level 0 that already
     equals the level being read, which silently yields ratio 1.0 and a bbox 2-4x too small.
  2. A label's axis order is not the config's. Several stores are `zyx` while the config asks for
     `lcxyz`, so the box has to be permuted to xyz on the way out, not just relabelled.

MEMORY. An earlier version did `np.nonzero()` on a ~1.07e9-voxel label array and killed the
interactive VS Code job (TERM_MEMLIMIT, 73.3 GB against 60 GB). `nonzero` costs
ndim x 8 bytes x n_nonzero and `unique` sorts a full copy, so both are avoided: the level is chosen
by element count, the extent comes from 1-D `any()` projections, and instances are a bounded set
union over blocks. Run as a submitted job regardless.
"""
import json
import numpy as np
import zarr
from pathlib import Path

D = Path("/groups/miaai/miaai/lmd-v0.0.1/data")
MAX_ELEMENTS = 120_000_000
BLOCK = 64
OUT = Path(__file__).resolve().parents[1] / "source" / "gt_regions.json"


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


def image_level0_shape(store: Path) -> tuple:
    """Spatial level-0 shape of the IMAGE pyramid, which is the frame bounding_box lives in."""
    ome = read_group(store)
    ms = ome["multiscales"][0]
    if ms["datasets"][0]["path"].startswith("labels/"):     # clobbered root; real pyramid under raw/
        ome = read_group(store / "raw")
        ms = ome["multiscales"][0]
        a = open_rel(store, store / "raw", ms["datasets"][0]["path"])
    else:
        a = open_rel(store, store, ms["datasets"][0]["path"])
    axes = "".join(ax["name"] for ax in ms["axes"])
    keep = [i for i, ax in enumerate(ms["axes"]) if ax.get("type", "space") == "space"]
    return squeezed(a.shape), "".join(axes[i] for i in keep)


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
    lead = a.ndim - ndim                                  # singleton axes zarr still stores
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


CANDS = [
    ("em-zebrafish-fish2/crop-003_quadcube1_x23908_y18314_z0", "proofread-cell-seg230927"),
    ("em-zebrafish-fish2/crop-001_doublecube1_x52000_y42500_z0", "proofread-cell-seg230927"),
    ("em-mouse-Kasthuri15-ac3ac4-cortex/crop-001_ac3_100slices", "public_gt-cell-kasthuri15"),
    ("em-mouse-Kasthuri15-ac3ac4-cortex/crop-002_ac4_100slices", "public_gt-cell-kasthuri15"),
    ("exm-mouse-liconn-cortex-20250822_ExPID09_2ndGel_30percentSucrose-Glycerol_40XW_003/crop-001",
     "manual_gt-cell-final"),
    ("exm-mouse-liconn-DG-20250809_ExPID19-02_2ndGel_C5_Atto488_40XW_002/crop-001",
     "manual_gt-cell-final"),
    ("exm-mouse-liconn-hippocampus-202507013_ExPID10-02_2percentAA_S2_Atto488_40XW_004/crop-001",
     "manual_gt-cell-final"),
    ("exm-drosophila-flyliconn-FlyID10-20250923_2ndGel_PBS_MES_B1_Atto488_40XW_002/crop-001_normalized",
     "manual_gt-cell-combined"),
    ("em-mouse-MICrONS-minnie65/crop-001", "proofread-cell-seg_m1300"),
    ("exm-mouse-liconn-ExPID82-1/crop-002_sub", "proofread-cell-agglom-dense-v20240123"),
]


def main() -> None:
    res = {}
    print(f"{'fg%':>6s} {'inst':>7s} {'Gvox_box':>9s} {'ofvol':>6s} {'lvl':>3s}  "
          f"bbox xyz (image level-0 voxels)                 volume")
    for name, lab in CANDS:
        store = D / f"{name}.zarr"
        try:
            img_shape, img_axes = image_level0_shape(store)
            grp = store / "labels" / lab
            ms = read_group(grp)["multiscales"][0]
            ds = ms["datasets"]
            ci = pick_level(store, grp, ds)
            a = open_rel(store, grp, ds[ci]["path"])
            lo, hi, fg, ninst = extent_and_stats(a)

            lab_axes = "".join(
                ax["name"] for ax in ms["axes"] if ax.get("type", "space") == "space")
            lvl_shape = np.array(squeezed(a.shape), float)

            # Ratio from SHAPES, in the label's axis order, mapped onto the image's axis order.
            img_in_lab_order = np.array(
                [img_shape[img_axes.index(c)] for c in lab_axes], float)
            ratio = img_in_lab_order / lvl_shape

            lo0 = np.floor(lo * ratio).astype(int)
            hi0 = np.minimum(np.ceil(hi * ratio).astype(int), img_in_lab_order.astype(int))

            # Permute to xyz, which is what output_axes 'lcxyz' makes bounding_box mean.
            box_xyz = [[int(lo0[lab_axes.index(c)]), int(hi0[lab_axes.index(c)])] for c in "xyz"]
            nv = float(np.prod([b - a_ for a_, b in box_xyz]))
            frac = nv / float(np.prod(img_in_lab_order))

            print(f"{100*fg:6.1f} {ninst:7d} {nv/1e9:9.3f} {100*frac:5.0f}% {ci:3d}  "
                  f"{str(box_xyz):46s}  {name.split('/')[0][:30]}")
            res[name] = dict(label=lab, bbox_xyz=box_xyz, fg=fg, gvox=nv / 1e9,
                             instances=ninst, level=ci, label_axes=lab_axes,
                             image_axes=img_axes, image_shape=list(img_shape))
        except Exception as e:  # noqa: BLE001
            print(f"{'ERR':>6s} {type(e).__name__}: {str(e)[:70]}  {name[:46]}")

    OUT.write_text(json.dumps(res, indent=1))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
