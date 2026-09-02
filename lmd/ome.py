#!/usr/bin/env python3
"""Read one OME-NGFF store's metadata. Shared by lmd.census and lmd.describe.

JSON only -- group attributes plus one array header -- never the arrays themselves. That is what
makes a full pass over `data/` seconds rather than the many minutes constructing miao
VolumeDatasets would take, and it is also the only way to see the stores that are the point of
the census: the ones miao cannot open.

It exists as a module because two tools need the same three corpus-specific quirks to agree, and
they disagreed once already:

  * the group-level (outer) `coordinateTransformations` scale, which is what encodes ExM
    expansion. Ignore it and ExM voxels read 16x too coarse;
  * OME 0.4 (attributes flat) vs 0.5 (nested under "ome"), and zarr2 (`.zattrs` / `.zarray`)
    vs zarr3 (`zarr.json`), all four of which occur in this corpus;
  * the CellMap stores whose root `multiscales` was overwritten by a `<label>.tmp` write. The
    raw pyramid under `raw/` is intact, so read that and flag the store -- miao reads the ROOT
    group, so these cannot be trained on until the root is repaired.

Reading the pyramid rather than assuming it is not optional either: these stores do not all halve
every axis. `em-hydra-zhang2025` holds z at 30 nm while xy goes 4 -> 8 -> 16, so a factor-2
assumption picks the wrong pyramid level for half the corpus.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


class OmeError(Exception):
    """This store cannot be described. The message is the census's `error` column."""


@dataclass(frozen=True)
class StoreMeta:
    """One store, as its own metadata describes it. Axis-order agnostic: `axes` names every
    axis, and the spatial_* helpers drop the rest without assuming zyx or xyz."""

    zarr_version: int | None
    axes: list[str]              # every axis name, in stored order
    axis_types: list[str]        # matching "space" / "channel" / "time" / ...
    shape: list[int]             # level-0 shape, every axis
    dtype: str
    level_scales: list[list[float]]   # per pyramid level, every axis, outer transform applied
    labels: list[str]            # child groups under labels/
    note: str = ""               # non-fatal defect, e.g. a clobbered root
    image_key: str = "raw"       # group holding the level-0 pyramid (miao's `image_key`)

    @property
    def n_levels(self) -> int:
        return len(self.level_scales)

    @property
    def n_channels(self) -> int:
        ch = [s for s, t in zip(self.shape, self.axis_types) if t == "channel"]
        return int(ch[0]) if ch else 1

    def _spatial(self, values: list) -> list:
        return [v for v, t in zip(values, self.axis_types) if t == "space"]

    @property
    def spatial_axes(self) -> list[str]:
        return self._spatial(self.axes)

    @property
    def spatial_shape(self) -> list[int]:
        return [int(v) for v in self._spatial(self.shape)]

    def spatial_scale(self, level: int = 0) -> list[float]:
        return [float(v) for v in self._spatial(self.level_scales[level])]

    @property
    def voxels(self) -> int:
        n = 1
        for v in self.spatial_shape:
            n *= v
        return n


def load_attrs(group: Path) -> tuple[dict | None, int | None]:
    """(attributes, zarr_version) for a group, tolerating zarr2 and zarr3."""
    zj = group / "zarr.json"
    if zj.is_file():
        try:
            return json.loads(zj.read_text()).get("attributes", {}), 3
        except (OSError, ValueError):
            return None, 3
    za = group / ".zattrs"
    if za.is_file():
        try:
            return json.loads(za.read_text()), 2
        except (OSError, ValueError):
            return None, 2
    return None, None


def multiscales(attrs: dict | None) -> dict | None:
    """The first multiscales block, from either the OME 0.4 (flat) or 0.5 (nested) layout."""
    if not attrs:
        return None
    ms = (attrs.get("ome", attrs) or {}).get("multiscales")
    return ms[0] if ms else None


def array_meta(node: Path) -> tuple[list[int], str] | None:
    """(shape, dtype) of an array node, zarr2 or zarr3."""
    zj = node / "zarr.json"
    if zj.is_file():
        try:
            d = json.loads(zj.read_text())
            return list(d["shape"]), str(d["data_type"])
        except (OSError, ValueError, KeyError):
            return None
    za = node / ".zarray"
    if za.is_file():
        try:
            d = json.loads(za.read_text())
            return list(d["shape"]), str(d["dtype"])
        except (OSError, ValueError, KeyError):
            return None
    return None


def _scale_of(transforms) -> list[float] | None:
    for ct in transforms or []:
        if ct.get("type") == "scale":
            return list(ct["scale"])
    return None


def read_store(store: Path | str) -> StoreMeta:
    """Describe one .zarr store. Raises OmeError with the reason if it cannot be described."""
    store = Path(store)
    attrs, zver = load_attrs(store)
    ms = multiscales(attrs)
    if ms is None:
        raise OmeError("no multiscales")

    # A root whose only dataset points into labels/, or whose name ends .tmp, is the clobbered
    # CellMap case: fall back to the intact raw/ pyramid and say so.
    note = ""
    prefix = ""
    if not ms.get("datasets"):
        raise OmeError("no datasets")
    if ms["datasets"][0]["path"].startswith("labels/") or str(ms.get("name", "")).endswith(".tmp"):
        raw = multiscales(load_attrs(store / "raw")[0])
        if raw is None:
            raise OmeError("root multiscales clobbered, no raw/ fallback")
        note = f"root multiscales clobbered by {ms.get('name')!r}; read from raw/"
        ms, prefix = raw, "raw/"
        if not ms.get("datasets"):
            raise OmeError("no datasets")

    axes = ms.get("axes", [])
    datasets = ms["datasets"]
    outer = _scale_of(ms.get("coordinateTransformations"))

    scales = []
    for ds in datasets:
        sc = _scale_of(ds.get("coordinateTransformations"))
        if sc is None:
            sc = [None] * len(axes)
        elif outer and len(outer) == len(sc):
            sc = [a * b for a, b in zip(sc, outer)]
        scales.append(sc)

    # The group holding the level-0 pyramid, which is what miao calls `image_key`. Derived
    # from the root multiscales' own dataset path ("raw/s0" -> "raw") rather than assumed,
    # so a store breaking the convention shows up in the census `note` column instead of
    # being silently mis-keyed. Every one of the 883 stores censused so far is "raw".
    p0 = datasets[0]["path"]
    if prefix:
        image_key = "raw"
    elif "/" in p0:
        image_key = p0.rsplit("/", 1)[0]
    else:
        image_key = "raw"
        note = note or (f"level-0 dataset {p0!r} sits at the store root rather than under a "
                        "group; assuming image_key 'raw'")

    path0 = prefix + datasets[0]["path"]
    arr = array_meta(store / path0)
    if arr is None:
        raise OmeError(f"no array at {path0}")
    shape, dtype = arr

    labels = []
    ldir = store / "labels"
    if ldir.is_dir():
        for child in sorted(ldir.iterdir()):
            if child.is_dir() and ((child / "zarr.json").is_file() or (child / ".zattrs").is_file()):
                labels.append(child.name)

    return StoreMeta(
        zarr_version=zver,
        axes=[a.get("name", "?") for a in axes],
        axis_types=[a.get("type", "space") for a in axes],
        shape=shape,
        dtype=dtype,
        level_scales=scales,
        labels=labels,
        note=note,
        image_key=image_key,
    )
