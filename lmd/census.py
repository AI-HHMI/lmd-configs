#!/usr/bin/env python3
"""Take a dated snapshot of every .zarr store under data/.

Metadata only -- OME-NGFF JSON plus one array header per store, never the arrays -- so a full
pass over ~900 stores is seconds on NFS, where constructing miao VolumeDatasets would be many
minutes and would also fail on exactly the stores a census exists to record.

A snapshot is immutable once written. `build` pins one by name, so overwriting a snapshot in
place would silently change every config built from it -- which is the thing this repo is
arranged to prevent. Take a new dated one instead; they are ~150 KB.
"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

from .corpus import CENSUS_COLUMNS, DATA, REPO, require_data
from .ome import OmeError, read_store


def scan(data: Path = DATA) -> list[dict]:
    require_data()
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
            axes="".join(m.axes), spatial_axes="".join(m.spatial_axes), image_key=m.image_key,
            dtype=m.dtype, shape="x".join(str(v) for v in m.spatial_shape),
            voxel_nm=",".join(f"{v:.4g}" if v is not None else "?" for v in vox),
            voxels=m.voxels, n_channels=m.n_channels, labels=";".join(m.labels),
            error="", note=m.note,
        ))
    return rows


def default_path() -> Path:
    return REPO / "corpus" / f"census-{date.today():%Y%m%d}.csv"


def take(out: Path | None = None, *, data: Path = DATA, force: bool = False) -> tuple[Path, list[dict]]:
    out = out or default_path()
    if out.exists() and not force:
        raise SystemExit(
            f"{out.relative_to(REPO)} already exists.\n\n"
            "A census snapshot is immutable: recipes pin it by name, so overwriting it would "
            "silently change every config built from it. Either keep this one, or take a new "
            "dated snapshot and bump `corpus:` in the recipes that should adopt it.\n"
            "Pass --force only if you are certain nothing has been built from it yet.")
    rows = scan(data)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=CENSUS_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in CENSUS_COLUMNS})
    return out, rows


def summarize(rows: list[dict]) -> str:
    ok = [r for r in rows if not r.get("error")]
    lines = [
        f"{len(rows)} stores, {len(ok)} with readable multiscales, {len(rows) - len(ok)} errors",
        f"total level-0 voxels : {sum(r['voxels'] for r in ok) / 1e12:.2f} T",
        "size distribution    : " + "  ".join(
            f"{lo}+:{sum(1 for r in ok if r['voxels'] >= t)}"
            for lo, t in (("1M", 1e6), ("100M", 1e8), ("1G", 1e9), ("100G", 1e11))),
        f"carrying labels      : {sum(1 for r in ok if r['labels'])} stores",
        f"non-uint8            : {sum(1 for r in ok if r['dtype'] != 'uint8')} stores",
        f"multi-channel        : {sum(1 for r in ok if r['n_channels'] != 1)} stores",
    ]
    for r in rows:
        if r.get("error"):
            lines.append(f"  ERROR {r['parent']}/{r['crop']}: {r['error']}")
        elif r.get("note"):
            lines.append(f"  NOTE  {r['parent']}/{r['crop']}: {r['note']}")
    return "\n".join(lines)
