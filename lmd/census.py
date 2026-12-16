#!/usr/bin/env python3
"""Take a dated snapshot of every .zarr store under data/, and of every external volume.

Metadata only -- OME-NGFF JSON plus one array header per store, never the arrays -- so a full
pass over ~900 stores is seconds on NFS, where constructing miao VolumeDatasets would be many
minutes and would also fail on exactly the stores a census exists to record.

The volumes of corpus/external.yaml follow the stores of data/, one row each, with their `path`
and `format` filled in. They are N5 groups, precomputed volumes and zarr groups in other people's
folders, so their metadata is read with miao's own readers (`miao.formats`) rather than a second
set here; the walk of data/ still needs no miao.

A snapshot is immutable once written. `build` pins one by name, so overwriting a snapshot in
place would silently change every config built from it -- which is the thing this repo is
arranged to prevent. Take a new dated one instead; they are ~150 KB.
"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import numpy as np

from .corpus import CENSUS_COLUMNS, DATA, EXTERNAL, REPO, load_external, require_data
from .ome import OmeError, read_store

# Units an external volume's axes may carry. miao compares a store's voxel sizes with a config's
# resolutions as bare numbers, and every config here is written in nm, so a volume recorded in
# anything else would be read at the wrong scale: it is recorded as unreadable instead.
NM_UNITS = ("nanometer", "nanometers", "nm")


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
    lmd = {f"{r['parent']}/{r['crop']}" for r in rows}
    external = scan_external()
    clash = sorted(f"{r['parent']}/{r['crop']}" for r in external
                   if f"{r['parent']}/{r['crop']}" in lmd)
    if clash:
        raise SystemExit(f"{EXTERNAL.relative_to(REPO)} names {clash}, which data/ already holds "
                         "under the same name. Give the external volume another crop name.")
    return rows + external


def scan_external() -> list[dict]:
    """One row per volume of corpus/external.yaml, in the file's order.

    A row is what a store's row is, read at the volume's finest level, plus `path` and `format`
    (the latter only for N5 and precomputed; a zarr volume has its `zarr_version`). `image_key` is
    empty, because `path` is the multiscale group or volume directory itself. `labels` holds the
    names of the labels the entry declares that can be read with the image (`_external_labels`).
    A volume that cannot be read, or whose axes are not in nm, gets an `error` and is dropped by
    every build.
    """
    entries = load_external()
    if not entries:
        return []
    try:
        from miao.formats import read_metadata
    except ImportError as exc:
        raise SystemExit(
            f"{EXTERNAL.relative_to(REPO)} lists {len(entries)} volume(s), and reading them needs "
            f"miao's N5 / precomputed readers (miao 0.5.0 on): {exc}") from exc

    rows = []
    for e in entries.values():
        parent, _, crop = e.name.partition("/")
        row = dict(parent=parent, crop=crop, path=str(e.path),
                   format=e.format if e.format in ("n5", "precomputed") else "",
                   zarr_version={"zarr2": 2, "zarr3": 3}.get(e.format, ""))
        try:
            m = read_metadata(e.path, "", e.format)
            s0 = m.scales[min(m.scales)]
            names = list(m.axis_names)
            spatial = [i for i, a in enumerate(names) if a in "xyz"]
            units = sorted({str(m.axes[i].get("unit") or "") for i in spatial})
            if any(u not in NM_UNITS for u in units):
                raise ValueError(f"voxel sizes are in {units}, not nm; miao would read the "
                                 "numbers as nm")
            # miao has the multiscale-level (outer) scale in scale_factors already: for an expansion
            # volume these are tissue nm, imaged / expansion factor. Applying it here divides twice.
            vox = [float(s0.scale_factors[i]) for i in spatial]
            shape = [int(s0.shape[i]) for i in spatial]
            row.update(
                n_levels=len(m.scales), axes="".join(names),
                spatial_axes="".join(names[i] for i in spatial), image_key="",
                dtype=np.dtype(s0.dtype).name, shape="x".join(str(v) for v in shape),
                voxel_nm=",".join(f"{v:.4g}" for v in vox),
                voxels=int(np.prod(shape, dtype=np.int64)),
                n_channels=int(s0.shape[names.index("c")]) if "c" in names else 1,
                labels="", error="", note="",
            )
            good, bad = _external_labels(e, row["spatial_axes"], read_metadata)
            row.update(labels=";".join(good), note="; ".join(bad))
        except Exception as exc:  # noqa: BLE001  (whatever a foreign store can raise is the finding)
            row.update(error=" ".join(f"{type(exc).__name__}: {exc}".split())[:300])
        rows.append(row)
    return rows


def _external_labels(entry, image_spatial: str, read_metadata) -> tuple[list[str], list[str]]:
    """(names of the entry's labels a labeled recipe can use, what is wrong with the others).

    A label is usable when it opens in the volume's own format, which is how miao reads it, with
    the image's spatial axes in the image's order and voxel sizes in nm. A label that fails is not
    an error of the volume, whose image still goes into unlabeled configs: the row's note says why
    no labeled recipe can name that label.
    """
    good, bad = [], []
    for label, lpath in entry.labels:
        try:
            m = read_metadata(lpath, "", entry.format)
            names = list(m.axis_names)
            spatial = [i for i, a in enumerate(names) if a in "xyz"]
            order = "".join(names[i] for i in spatial)
            if order != image_spatial:
                raise ValueError(f"its spatial axes are {order!r}, the image's {image_spatial!r}")
            units = sorted({str(m.axes[i].get("unit") or "") for i in spatial})
            if any(u not in NM_UNITS for u in units):
                raise ValueError(f"its voxel sizes are in {units}, not nm")
            good.append(label)
        except Exception as exc:  # noqa: BLE001  (whatever a foreign store can raise is the finding)
            why = f"label {label} cannot be used ({type(exc).__name__}: {exc})"
            bad.append(" ".join(why.split())[:240])
    return good, bad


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
    external = [r for r in rows if r.get("path")]
    rows = [r for r in rows if not r.get("path")]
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
    if external:
        ext_ok = [r for r in external if not r.get("error")]
        lines.append(
            f"external volumes     : {len(external)} ({EXTERNAL.relative_to(REPO)}), "
            f"{len(ext_ok)} readable, {sum(r['voxels'] for r in ext_ok) / 1e12:.2f} T voxels at "
            "their finest level")
    for r in rows + external:
        if r.get("error"):
            lines.append(f"  ERROR {r['parent']}/{r['crop']}: {r['error']}")
        elif r.get("note"):
            lines.append(f"  NOTE  {r['parent']}/{r['crop']}: {r['note']}")
    return "\n".join(lines)
