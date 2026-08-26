#!/usr/bin/env python3
"""Metadata-only census of every .zarr store under lmd-v0.0.1/data.

Reads OME-NGFF JSON directly rather than opening tensorstore handles: 430 stores x a few small
reads is seconds on NFS, where constructing miao VolumeDatasets would be many minutes and would
also fail on the stores that are the point of the census. The reading itself lives in
generators/ome_meta.py, shared with describe_config.py so the two cannot drift apart on the
corpus quirks (outer transform, OME 0.4/0.5, zarr2/zarr3, clobbered CellMap roots).

    python generators/census_data_tree.py                     # rewrite source/data_census.csv
    python generators/census_data_tree.py --out /tmp/x.csv    # write elsewhere, e.g. to diff

The output is a snapshot of a directory listing and goes stale the moment `data/` changes; it is
an input to make_source.py and a provenance record of what the corpus looked like when a config
was built, not a source of truth about a store that exists now. describe_config.py deliberately
reads the stores instead.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ome_meta import OmeError, read_store  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = Path("/groups/miaai/miaai/lmd-v0.0.1/data")
COLS = ["parent", "crop", "zarr_version", "n_levels", "axes", "spatial_axes", "dtype", "shape",
        "voxel_nm", "voxels", "n_channels", "labels", "error", "note"]


def census(data: Path) -> list[dict]:
    rows = []
    for store in sorted(data.glob("*/*.zarr")):
        parent, crop = store.parent.name, store.stem
        try:
            m = read_store(store)
        except OmeError as exc:
            rows.append(dict(parent=parent, crop=crop, error=str(exc)))
            continue
        vox = m.spatial_scale(0)
        rows.append(dict(
            parent=parent, crop=crop, zarr_version=m.zarr_version, n_levels=m.n_levels,
            axes="".join(m.axes), dtype=m.dtype,
            shape="x".join(str(v) for v in m.spatial_shape),
            spatial_axes="".join(m.spatial_axes),
            voxel_nm=",".join(f"{v:.4g}" if v is not None else "?" for v in vox),
            voxels=m.voxels, n_channels=m.n_channels,
            labels=";".join(m.labels), error="", note=m.note,
        ))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=DATA, help=f"tree to walk (default {DATA})")
    ap.add_argument("--out", type=Path, default=REPO / "source" / "data_census.csv",
                    help="CSV to write (default source/data_census.csv)")
    args = ap.parse_args()

    rows = census(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLS})

    ok = [r for r in rows if not r.get("error")]
    print(f"{len(rows)} stores, {len(ok)} with readable multiscales, {len(rows) - len(ok)} errors")
    print(f"total level-0 voxels: {sum(r['voxels'] for r in ok) / 1e12:.2f} T")
    print(f">=1e9 voxels: {sum(1 for r in ok if r['voxels'] >= 1e9)} stores")
    print(f"with labels : {sum(1 for r in ok if r['labels'])} stores")
    for r in rows:
        if r.get("error"):
            print(f"  ERROR {r['parent']}/{r['crop']}: {r['error']}")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
