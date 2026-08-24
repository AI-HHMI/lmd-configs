#!/usr/bin/env python3
"""Metadata-only census of every .zarr store under lmd-v0.0.1/data.

Reads OME-NGFF JSON directly rather than opening tensorstore handles: 440 stores x a few small
reads is seconds on NFS, where constructing miao VolumeDatasets would be many minutes and would
also fail on the stores that are the point of the census.
"""
import json, csv, sys
from pathlib import Path

DATA = Path("/groups/miaai/miaai/lmd-v0.0.1/data")

def load_attrs(store: Path):
    """(attributes, zarr_version) for a group, tolerating zarr2 and zarr3."""
    zj = store / "zarr.json"
    if zj.is_file():
        return json.loads(zj.read_text()).get("attributes", {}), 3
    za = store / ".zattrs"
    if za.is_file():
        return json.loads(za.read_text()), 2
    return None, None

def ome_block(attrs):
    """The multiscales list plus any group-level transform, from either OME 0.4 or 0.5 layout."""
    if attrs is None:
        return None
    ome = attrs.get("ome", attrs)          # 0.5 nests under "ome"; 0.4 is flat
    ms = ome.get("multiscales")
    return (ms[0], ome) if ms else None

def array_meta(store: Path, rel: str):
    """(shape, dtype) of an array node, zarr2 or zarr3."""
    p = store / rel
    zj = p / "zarr.json"
    if zj.is_file():
        d = json.loads(zj.read_text())
        return tuple(d["shape"]), str(d["data_type"])
    za = p / ".zarray"
    if za.is_file():
        d = json.loads(za.read_text())
        return tuple(d["shape"]), str(d["dtype"])
    return None, None

def spatial(axes, values):
    """Drop non-spatial axes, returning values in the axes' own order plus their names."""
    keep = [(a.get("name"), v) for a, v in zip(axes, values) if a.get("type", "space") == "space"]
    return [n for n, _ in keep], [v for _, v in keep]

rows = []
for store in sorted(DATA.glob("*/*.zarr")):
    parent, crop = store.parent.name, store.stem
    attrs, zver = load_attrs(store)
    blk = ome_block(attrs)
    if blk is None:
        rows.append(dict(parent=parent, crop=crop, error="no multiscales")); continue
    ms, ome = blk
    # Four CellMap stores have a root `multiscales` clobbered by a temp label write: it is named
    # "<label>.tmp", has one dataset pointing into labels/, and that array does not exist. The raw
    # pyramid is intact under raw/ with its own metadata, so fall back to it and flag the store --
    # miao reads the ROOT group, so these cannot be used until the root is repaired.
    root_broken = ""
    if ms["datasets"][0]["path"].startswith("labels/") or str(ms.get("name","")).endswith(".tmp"):
        rattrs, _ = load_attrs(store / "raw")
        rblk = ome_block(rattrs)
        if rblk is not None:
            root_broken = f"root multiscales clobbered by {ms.get('name')!r}; read from raw/"
            ms, ome = rblk
            ds_prefix = "raw/"
        else:
            rows.append(dict(parent=parent, crop=crop, error="root multiscales clobbered, no raw/ fallback")); continue
    else:
        ds_prefix = ""
    axes = ms.get("axes", [])
    ds = ms.get("datasets", [])
    if not ds:
        rows.append(dict(parent=parent, crop=crop, error="no datasets")); continue

    # level-0 scale, then the group-level (outer) transform miao applies automatically -- this is
    # what encodes the ExM expansion, and ignoring it makes ExM voxels look 16x too coarse.
    def scale_of(cts):
        for ct in cts or []:
            if ct.get("type") == "scale":
                return list(ct["scale"])
        return None
    s0_scale = scale_of(ds[0].get("coordinateTransformations"))
    outer = scale_of(ms.get("coordinateTransformations"))
    if s0_scale and outer and len(outer) == len(s0_scale):
        s0_scale = [a * b for a, b in zip(s0_scale, outer)]

    path0 = ds_prefix + ds[0]["path"]
    shape, dtype = array_meta(store, path0)
    if shape is None:
        rows.append(dict(parent=parent, crop=crop, error=f"no array at {path0}")); continue

    names, sp_shape = spatial(axes, shape)
    _,     sp_vox   = spatial(axes, s0_scale) if s0_scale else (names, [None]*len(sp_shape))
    nvox = 1
    for v in sp_shape: nvox *= int(v)

    # label keys: every child group under labels/
    labels = []
    ldir = store / "labels"
    if ldir.is_dir():
        for child in sorted(ldir.iterdir()):
            if child.is_dir() and ((child/"zarr.json").is_file() or (child/".zattrs").is_file()):
                labels.append(child.name)

    rows.append(dict(
        parent=parent, crop=crop, zarr_version=zver, n_levels=len(ds),
        axes="".join(a.get("name","?") for a in axes), dtype=dtype,
        shape="x".join(str(v) for v in sp_shape),
        spatial_axes="".join(names),
        voxel_nm=",".join(f"{v:.4g}" if v is not None else "?" for v in sp_vox),
        voxels=nvox, n_channels=int([v for a,v in zip(axes,shape) if a.get("type")=="channel"][0])
                                 if any(a.get("type")=="channel" for a in axes) else 1,
        labels=";".join(labels), error="", note=root_broken,
    ))

out = Path(__file__).resolve().parents[1] / "source" / "data_census.csv"
cols = ["parent","crop","zarr_version","n_levels","axes","spatial_axes","dtype","shape",
        "voxel_nm","voxels","n_channels","labels","error","note"]
with out.open("w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=cols); w.writeheader()
    for r in rows: w.writerow({c: r.get(c, "") for c in cols})

ok = [r for r in rows if not r.get("error")]
print(f"{len(rows)} stores, {len(ok)} with readable multiscales, {len(rows)-len(ok)} errors")
print(f"total level-0 voxels: {sum(r['voxels'] for r in ok)/1e12:.2f} T")
print(f">=1e9 voxels: {sum(1 for r in ok if r['voxels']>=1e9)} stores")
print(f"with labels : {sum(1 for r in ok if r['labels'])} stores")
for r in rows:
    if r.get("error"): print(f"  ERROR {r['parent']}/{r['crop']}: {r['error']}")
print(f"\nwrote {out}")
