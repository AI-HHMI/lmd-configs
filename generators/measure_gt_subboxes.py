#!/usr/bin/env python3
"""Is a sub-box of one of the very large GT volumes dense enough to serve as an eval region?

Three candidates are far too big to evaluate whole (125-1331 G voxels), but all three carry
proofread instance GT over their full extent, so a sub-box is a legitimate eval region rather
than a compromise -- provided the GT there really is dense. This measures that directly at
level 0, in the sub-box actually proposed, rather than trusting a whole-volume average.

Drosophila is the specific gap: the corpus is Drosophila-heavy for pretraining, but the only
Drosophila instance GT small enough to score whole is FlyID10, which is 1.7% annotated.
"""
import json
import numpy as np
import zarr
from pathlib import Path

D = Path("/groups/miaai/miaai/lmd-v0.0.1/data")


def read_group(node: Path) -> dict:
    f = node / "zarr.json"
    attrs = (json.loads(f.read_text()).get("attributes", {}) if f.is_file()
             else json.loads((node / ".zattrs").read_text()))
    return attrs.get("ome", attrs)


def open_rel(store: Path, grp: Path, rel: str):
    p = grp / rel
    if not ((p / "zarr.json").is_file() or (p / ".zarray").is_file()):
        p = store / rel
    return zarr.open_array(store=str(p), mode="r")


# (volume, label, centred sub-box edge in level-0 voxels per axis, note)
CANDS = [
    ("em-drosophila-flyem-hemibrain/crop-001_EllipsoidBody_x24000_y23000_z17000",
     "proofread-cell-hemibrain-v1.2", (1024, 1024, 1024), "Drosophila EM, 8nm isotropic"),
    ("em-mouse-MICrONS-minnie65/crop-001",
     "proofread-cell-seg_m1300", (2048, 2048, 1024), "mouse cortex EM, 8x8x40nm"),
    ("exm-mouse-liconn-ExPID82-1/crop-002_sub",
     "proofread-cell-agglom-dense-v20240123", (1024, 1024, 1024), "mouse ExM at scale"),
]


def main() -> None:
    out = {}
    print(f"{'fg%':>6s} {'inst':>7s} {'Gvox':>7s}  sub-box xyz (level-0 voxels)                  volume")
    for name, lab, edge, note in CANDS:
        store = D / f"{name}.zarr"
        try:
            grp = store / "labels" / lab
            ms = read_group(grp)["multiscales"][0]
            axes = "".join(a["name"] for a in ms["axes"] if a.get("type", "space") == "space")
            a0 = open_rel(store, grp, ms["datasets"][0]["path"])
            shape = tuple(int(s) for s in a0.shape if s != 1)

            # centred box, clipped, expressed in the label's own axis order
            edge_lab = [edge["xyz".index(c)] for c in axes]
            lo = [max(0, s // 2 - e // 2) for s, e in zip(shape, edge_lab)]
            hi = [min(s, l + e) for s, l, e in zip(shape, lo, edge_lab)]
            lead = a0.ndim - len(shape)
            blk = np.asarray(a0[(slice(None),) * lead
                                + tuple(slice(l, h) for l, h in zip(lo, hi))])
            u = np.unique(blk)
            ninst = len(u) - (1 if 0 in u else 0)
            fg = float((blk != 0).mean())
            box_xyz = [[int(lo[axes.index(c)]), int(hi[axes.index(c)])] for c in "xyz"]
            nv = float(np.prod([b - a_ for a_, b in box_xyz]))
            print(f"{100*fg:6.1f} {ninst:7d} {nv/1e9:7.3f}  {str(box_xyz):46s}  "
                  f"{name.split('/')[0][:28]}  ({note})")
            out[name] = dict(label=lab, bbox_xyz=box_xyz, fg=fg, instances=ninst,
                             gvox=nv / 1e9, note=note)
        except Exception as e:  # noqa: BLE001
            print(f"{'ERR':>6s} {type(e).__name__}: {str(e)[:70]}  {name[:44]}")

    (Path(__file__).resolve().parents[1] / "source" / "gt_subboxes.json").write_text(
        json.dumps(out, indent=1))
    print("\nwrote subbox_probe.json")


if __name__ == "__main__":
    main()
