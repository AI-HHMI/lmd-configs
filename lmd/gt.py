#!/usr/bin/env python3
"""Measure the annotated region behind each volume a labeled recipe names.

What gets measured is read from the labeled recipes, so there is no second list to keep in sync.
The repo this replaces had two: a `CANDS` list here holding (volume, label) and an `ENTRIES`
list in the labeled-config builder holding (volume, short name, blurb), hand-synced across two files.

Results are MERGED into corpus/gt_{regions,subboxes}.json, never rewritten wholesale. The old
scripts rebuilt the file from whatever their run produced, so a candidate that raised was
silently absent afterwards -- and the builder then reported "no measurement in gt_regions.json"
rather than the error that actually happened.

Four coordinate traps, each of which a version of this file got wrong:

  1. The ratio between a label pyramid level and image level 0 must come from the SHAPES, not
     from the OME `scale` transforms. Some label groups carry a scale on their level 0 that
     already equals the level being read, which silently yields ratio 1.0 and a bbox 2-4x too
     small.
  2. A label's axis order is not the config's. Several stores are `zyx` while the config asks
     for `lcxyz`, so the box has to be permuted to xyz on the way out, not just relabelled.
  3. The outer multiscales transform applies to translations as well as scales. ExM stores keep
     their expansion factor there, so reading a translation without it placed ExM boxes 16-32x
     the pyramid's half-voxel offset away (FlyID49: ~110 voxels; found 2026-09-23).
  4. The IMAGE has an origin too. A store that is a crop of a larger volume records its offset
     in the level 0 of both its image and its labels -- the cns-mito-gt-v6 crops sit ~70-300 um
     into the male CNS -- so a label position must be taken relative to the image's, or the box
     starts thousands of voxels outside the store (156 of those 198 crops; found 2026-09-28).
     Coarser levels are no help: the same crops write the absolute offset on level 0 but only
     the half-voxel pyramid offset on level 1 and up, so only level-0 transforms locate a label.

MEMORY. An earlier version called np.nonzero() on a ~1.07e9-voxel label array and was killed at
73.3 GB. `nonzero` costs ndim x 8 bytes x n_nonzero and `unique` sorts a full copy, so both are
avoided: the level is chosen by element count, the extent comes from 1-D any() projections, and
instances are a bounded set union over blocks. Submit this as a job regardless.

LEVELS. A coarse pyramid level only LOCATES the labels. Box, density and instance count come from
the finest level on which that box holds at most MAX_COUNTED voxels: level 0 for every box in use.
Until 2026-12-01 all three came from the coarse level, where thin objects have dropped out:
densities read up to 7.3 points low (phDye20: 29.5% against 34.0%, across the 30% gate), and a
box was only good to one coarse voxel.

BOXES. An entry whose `region:` names a box by its position is measured inside that box
(`measure_box`) and recorded under the store, the label and the box, so one label can supply
several pieces. The older centred form (`measure_subbox`) keeps its key, the store and the label
alone, and its records.

OUTSIDE data/. A volume of corpus/external.yaml that declares the label is read through miao's own
readers (`_external_source`): an N5 group, a precomputed volume or a zarr group in another lab's
folder. Everything after the read is the same code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zarr

from .corpus import DATA, REPO, load_census, load_external, load_quarantine
from .recipe import select_by_labels

REGIONS = REPO / "corpus" / "gt_regions.json"
SUBBOXES = REPO / "corpus" / "gt_subboxes.json"
MAX_ELEMENTS = 120_000_000     # cap on the label level read whole, to locate the labels
MAX_COUNTED = 20_000_000_000   # cap on the box, in voxels of the level it is measured on
BLOCK = 64                     # most planes read at once
SLAB = 256_000_000             # most voxels read at once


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


def _spatial_axes(ms) -> str:
    return "".join(ms["axes"][i]["name"] for i in _spatial(ms))


def _spatial_shape(a, ms) -> list[int]:
    """An array's spatial shape, in the order its multiscales names the spatial axes."""
    if a.ndim == len(ms["axes"]):
        return [int(a.shape[i]) for i in _spatial(ms)]
    return list(squeezed(a.shape))


def level_transform(ms, level: int) -> tuple[list[float] | None, list[float] | None]:
    """(scale, translation) of one pyramid level, spatial axes only, with the outer multiscales
    transform composed in as OME-NGFF defines it:

        physical = outer_scale * (scale * index + translation) + outer_translation

    Translation is what locates an annotated crop inside its volume. CellMap label groups sit at
    offsets of tens of thousands of nm -- thousands of image voxels -- so a measurement that
    ignores it does not merely lose precision, it reports the wrong tissue. The translation is
    None when neither the level nor the outer transform declares one.
    """
    idx = _spatial(ms)
    n = len(ms["axes"])
    ct = ms["datasets"][level].get("coordinateTransformations") or []
    outer = ms.get("coordinateTransformations") or []

    def get(transforms, kind):
        v = next((c[kind] for c in transforms if c.get("type") == kind), None)
        return list(v) if v is not None and len(v) == n else None

    scale, trans = get(ct, "scale"), get(ct, "translation")
    oscale = get(outer, "scale") or [1.0] * n
    otrans = get(outer, "translation")
    if scale is not None:
        scale = [s * o for s, o in zip(scale, oscale)]
    if trans is not None or otrans is not None:
        trans = [t * o + ot for t, o, ot in zip(trans or [0.0] * n, oscale, otrans or [0.0] * n)]
    return ([scale[i] for i in idx] if scale else None,
            [trans[i] for i in idx] if trans else None)


def _image_multiscales(store: Path):
    """(multiscales, group path) of the IMAGE pyramid, which is the frame bounding_box lives in."""
    ms = read_group(store)["multiscales"][0]
    if ms["datasets"][0]["path"].startswith("labels/"):     # clobbered root; real pyramid in raw/
        return read_group(store / "raw")["multiscales"][0], store / "raw"
    return ms, store


def image_level0_frame(store: Path):
    """(spatial shape, spatial axis string, spatial scale, spatial translation) of the IMAGE's
    level 0, outer transform composed in."""
    ms, prefix = _image_multiscales(store)
    a = open_rel(store, prefix, ms["datasets"][0]["path"])
    scale, trans = level_transform(ms, 0)
    return _spatial_shape(a, ms), _spatial_axes(ms), scale, trans


def label_box_to_image(lo, hi, read_shape, lab0_shape, lab0, img_shape, img0):
    """Map a box on the label pyramid level that was read into the image's level-0 voxels.

    Every argument is per spatial axis, in the LABEL's axis order. `lo`/`hi` are in the voxels of
    the level read, whose shape is `read_shape`; `lab0` and `img0` are (scale, translation) of
    each pyramid's level 0 from `level_transform`. Returns (lo, hi, how), clipped to the image.

    Where the label begins is decided by comparing the two level-0 origins, never by a coarse
    level's own translation (trap 4):

    * **Shared origin** -- the label array spans the image, which is every label currently in use,
      offset crops of a larger volume included, since their image and label record the same
      offset. The ratio comes from the SHAPES (trap 1), exactly as it always has.
    * **Offset** -- the label is an annotated crop inside the image, as CellMap's per-crop groups
      are. Its edges go to its own level 0 by the pyramid's shape ratio, then through both level-0
      transforms to image voxels. Voxel k spans [k - 0.5, k + 0.5] in index units.
    """
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    read_shape, lab0_shape, img_shape = (np.asarray(x, float) for x in (read_shape, lab0_shape, img_shape))
    (l_scale, l_trans), (i_scale, i_trans) = lab0, img0
    l_scale = np.ones_like(lab0_shape) if l_scale is None else np.asarray(l_scale, float)
    i_scale = np.ones_like(img_shape) if i_scale is None else np.asarray(i_scale, float)
    l_trans = np.zeros_like(lab0_shape) if l_trans is None else np.asarray(l_trans, float)
    i_trans = np.zeros_like(img_shape) if i_trans is None else np.asarray(i_trans, float)
    origin = (l_trans - i_trans) / i_scale                # label level-0 origin, image voxels
    if np.all(np.abs(origin) < 1.0):
        ratio = img_shape / read_shape
        lo0, hi0, how = np.floor(lo * ratio), np.ceil(hi * ratio), "shape-ratio"
    else:
        f = lab0_shape / read_shape
        e_lo, e_hi = lo * f, np.minimum(hi * f, lab0_shape)
        r = l_scale / i_scale
        lo0 = np.floor(origin + (e_lo - 0.5) * r + 0.5)
        hi0 = np.ceil(origin + (e_hi - 0.5) * r + 0.5)
        how = "translation"
    lo0 = np.clip(lo0, 0, img_shape).astype(int)
    hi0 = np.clip(hi0, 0, img_shape).astype(int)
    return lo0, hi0, how


@dataclass(frozen=True)
class _Frame:
    """What mapping a label's box into its image needs. `img_shape` and `img0` are in the LABEL's
    axis order; `image_axes` and `image_shape` are the image's own, for the record. `store` and
    `grp` are where the image and the label are: paths, or addresses for a volume in a bucket."""
    store: Path | str
    grp: Path | str
    ms: dict
    lab_axes: str
    lab0: tuple
    img_shape: list
    img0: tuple
    image_axes: str
    image_shape: list


def _label_frame(store_name: str, label: str) -> _Frame:
    store = DATA / f"{store_name}.zarr"
    img_shape, img_axes, img_scale, img_trans = image_level0_frame(store)
    grp = store / "labels" / label
    ms = read_group(grp)["multiscales"][0]
    lab_axes = _spatial_axes(ms)
    order = [img_axes.index(c) for c in lab_axes]

    def pick(v):
        return None if v is None else [v[k] for k in order]

    return _Frame(store=store, grp=grp, ms=ms, lab_axes=lab_axes, lab0=level_transform(ms, 0),
                  img_shape=[img_shape[k] for k in order], img0=(pick(img_scale), pick(img_trans)),
                  image_axes=img_axes, image_shape=list(img_shape))


class _TsArray:
    """A tensorstore handle read like the zarr arrays `scan` indexes: `a[slices]` is a numpy array."""

    def __init__(self, handle):
        self._handle = handle
        self.shape = tuple(int(s) for s in handle.shape)
        self.ndim = len(self.shape)

    def __getitem__(self, index):
        return np.asarray(self._handle[index].read().result())


_EXTERNAL: dict | None = None


def _external(store_name: str):
    """The corpus/external.yaml entry of a volume outside data/; None for a store of data/."""
    global _EXTERNAL
    if _EXTERNAL is None:
        _EXTERNAL = load_external()
    return _EXTERNAL.get(store_name)


def _external_source(ext, label: str):
    """`_source` for a volume outside data/, through the readers miao itself uses (N5, precomputed,
    zarr). miao's per-level voxel sizes and origins hold the outer transform already."""
    import tensorstore as ts
    from miao.formats import read_metadata
    from miao.store import join_path, open_store

    lpath = ext.label_path(label)
    if lpath is None:
        raise ValueError(f"corpus/external.yaml lists no label {label!r} for {ext.name}")
    img, lab = read_metadata(ext.path, "", ext.format), read_metadata(lpath, "", ext.format)

    def level0(meta):
        names = list(meta.axis_names)
        idx = [i for i, a in enumerate(names) if a in "xyz"]
        s = meta.scales[min(meta.scales)]
        return ("".join(names[i] for i in idx), [int(s.shape[i]) for i in idx],
                [float(s.scale_factors[i]) for i in idx],
                [float(s.translation_or_zeros()[i]) for i in idx])

    img_axes, img_shape, img_scale, img_trans = level0(img)
    lab_axes, _, lab_scale, lab_trans = level0(lab)
    order = [img_axes.index(c) for c in lab_axes]
    # A label is measured once: nothing is worth caching. Built with tensorstore itself, because
    # miao renamed its own helper's arguments in 0.6.0.
    ctx = ts.Context({"cache_pool": {"total_bytes_limit": 0}})
    found = [lab.scales[k] for k in sorted(lab.scales)]
    # `join_path` and not `/`: the volume may be in a bucket, where its location is an address.
    levels = [_TsArray(open_store(join_path(lpath, s.path), ext.format, ctx, s.fixed_index))
              for s in found]
    ms = {"axes": [{"name": c, "type": "space"} for c in lab_axes],
          "datasets": [{"path": s.path} for s in found]}
    frame = _Frame(store=ext.path, grp=lpath, ms=ms, lab_axes=lab_axes,
                   lab0=(lab_scale, lab_trans), img_shape=[img_shape[k] for k in order],
                   img0=([img_scale[k] for k in order], [img_trans[k] for k in order]),
                   image_axes=img_axes, image_shape=img_shape)
    return frame, levels


def _source(store_name: str, label: str):
    """(frame, the label's pyramid levels, finest first) of one label: a store of data/ through its
    zarr metadata, a volume of corpus/external.yaml through miao's readers."""
    ext = _external(store_name)
    if ext is not None:
        return _external_source(ext, label)
    f = _label_frame(store_name, label)
    return f, [open_rel(f.store, f.grp, d["path"]) for d in f.ms["datasets"]]


def _to_xyz(lo, hi, axes: str) -> list[list[int]]:
    return [[int(lo[axes.index(c)]), int(hi[axes.index(c)])] for c in "xyz"]


def label_array_box(store_name: str, label: str) -> list[list[int]]:
    """The whole label ARRAY's box in the image's level-0 voxels, xyz order, zeros included.

    Metadata only. For a label that annotates its entire array -- a mitochondria mask, where every
    zero is annotated background -- this is the annotated region, and the non-zero extent that
    `measure_whole` records is too small: it trims labelled background and, on small crops, leaves
    a box that cannot hold the patch. A recipe opts in with `box: label_array`.
    """
    f, levels = _source(store_name, label)
    shape0 = _spatial_shape(levels[0], f.ms)
    lo0, hi0, _ = label_box_to_image([0] * len(shape0), shape0, shape0, shape0, f.lab0,
                                     f.img_shape, f.img0)
    return _to_xyz(lo0, hi0, f.lab_axes)


def image_box_to_label(lo, hi, lab0_shape, lab0, img_shape, img0):
    """The label level-0 voxels under a box of the image: `label_box_to_image` the other way.

    Every argument is per spatial axis, in the LABEL's axis order; `lo`/`hi` are image level-0
    voxels. The same two cases: a label that spans its image goes by the SHAPES (trap 1); one at
    an offset goes through both level-0 transforms, a label voxel belonging to the box when it
    holds the centre of one of the box's image voxels. Returns (lo, hi), clipped to the label.
    """
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    shape, img_shape = np.asarray(lab0_shape, float), np.asarray(img_shape, float)
    (l_scale, l_trans), (i_scale, i_trans) = lab0, img0
    l_scale = np.ones_like(shape) if l_scale is None else np.asarray(l_scale, float)
    i_scale = np.ones_like(shape) if i_scale is None else np.asarray(i_scale, float)
    l_trans = np.zeros_like(shape) if l_trans is None else np.asarray(l_trans, float)
    i_trans = np.zeros_like(shape) if i_trans is None else np.asarray(i_trans, float)
    origin = (l_trans - i_trans) / i_scale                # label level-0 origin, image voxels
    if np.all(np.abs(origin) < 1.0):
        ratio = img_shape / shape
        lo0, hi0 = np.floor(lo / ratio), np.ceil(hi / ratio)
    else:
        def under(index):                                 # the label voxel holding this image voxel's centre
            return np.floor((i_trans + index * i_scale - l_trans) / l_scale + 0.5 + 1e-6)

        lo0, hi0 = under(lo), under(hi - 1) + 1
    return np.clip(lo0, 0, shape).astype(int), np.clip(hi0, 0, shape).astype(int)


def scan(a, lo, hi):
    """One pass over the box [lo, hi) of a label array, a slab of planes at a time.

    Returns (lo, hi, n_nonzero, ids): the non-zero extent inside the box, in the array's own
    voxels (zeros when the box holds no label), the number of non-zero voxels and the ids. Every
    non-zero voxel lies inside that extent, so the density is n_nonzero over its volume.
    """
    ndim = len(squeezed(a.shape))
    lead = a.ndim - ndim
    lo, hi = [int(v) for v in lo], [int(v) for v in hi]
    size = [h - l for l, h in zip(lo, hi)]
    seen = [np.zeros(n, bool) for n in size]
    rest = tuple(slice(l, h) for l, h in zip(lo[1:], hi[1:]))
    step = max(1, min(BLOCK, SLAB // max(1, int(np.prod(size[1:])))))
    ids: set[int] = set()
    nonzero = 0
    for start in range(lo[0], hi[0], step):
        stop = min(start + step, hi[0])
        blk = np.asarray(a[(slice(None),) * lead + (slice(start, stop),) + rest])
        blk = blk.reshape([stop - start] + size[1:])
        fg = blk != 0
        n = int(np.count_nonzero(fg))
        if n:
            nonzero += n
            seen[0][start - lo[0]:stop - lo[0]] |= fg.any(axis=tuple(range(1, ndim)))
            for ax in range(1, ndim):
                seen[ax] |= fg.any(axis=tuple(i for i in range(ndim) if i != ax))
            # An id runs over many voxels of a row, so only the first voxel of each run is sorted.
            flat = blk.ravel()
            ids.add(int(flat[0]))
            ids.update(np.unique(flat[np.flatnonzero(flat[1:] != flat[:-1]) + 1]).tolist())
        del blk, fg
    ids.discard(0)
    if not nonzero:
        return np.zeros(ndim, int), np.zeros(ndim, int), 0, ids
    found = [np.flatnonzero(s) for s in seen]
    return (np.array([l + int(i[0]) for l, i in zip(lo, found)]),
            np.array([l + int(i[-1]) + 1 for l, i in zip(lo, found)]), nonzero, ids)


def refine(a, lo, hi, pad):
    """`scan` around a box that a coarser level located, where the labels can reach further than
    that level showed: `pad` voxels (one voxel of the coarser level) are read on every side, and a
    side on which labels still touch the edge of what was read is extended again, by twice as much
    each time, until none does or the array ends. An object that the coarser level dropped and
    that lies apart from the box by more than the padding is not found.
    """
    shape = np.asarray(squeezed(a.shape))
    pad = np.asarray(pad, int)
    lo = np.maximum(np.asarray(lo, int) - pad, 0)
    hi = np.minimum(np.asarray(hi, int) + pad, shape)
    while True:
        e_lo, e_hi, nonzero, ids = scan(a, lo, hi)
        more_lo = (e_lo == lo) & (lo > 0) & bool(nonzero)
        more_hi = (e_hi == hi) & (hi < shape) & bool(nonzero)
        if not (more_lo.any() or more_hi.any()):
            return e_lo, e_hi, nonzero, ids
        pad = pad * 2
        lo = np.where(more_lo, np.maximum(lo - pad, 0), lo)
        hi = np.where(more_hi, np.minimum(hi + pad, shape), hi)


def measure_whole(store_name: str, label: str) -> dict:
    """The label's non-zero extent, as miao's `bounding_box` wants it: [[min, max], ...] in the
    IMAGE's finest-scale voxels, xyz order, with the density and instance count inside it.

    The labels are located on the finest level small enough to read whole. Box, density and
    instance count then come from the finest level on which that box holds at most MAX_COUNTED
    voxels, read around the box only (LEVELS above): `level` in the record, `located_level` being
    the one that located it. The box is mapped into the image by `label_box_to_image`, which
    handles both a label that spans its image and one that is an annotated crop at an offset
    inside it.
    """
    f, levels = _source(store_name, label)
    ci = next((i for i, lv in enumerate(levels) if int(np.prod(lv.shape)) <= MAX_ELEMENTS),
              len(levels) - 1)
    a = levels[ci]
    coarse = np.asarray(squeezed(a.shape), float)
    lo, hi, nonzero, ids = scan(a, [0] * len(coarse), coarse)
    level = ci
    for k in range(ci if nonzero else 0):
        fine = levels[k]
        g = np.asarray(squeezed(fine.shape), float) / coarse
        if np.prod(np.ceil(hi * g) - np.floor(lo * g)) <= MAX_COUNTED:
            lo, hi, nonzero, ids = refine(fine, np.floor(lo * g), np.ceil(hi * g), np.ceil(g))
            a, level = fine, k
            break
    fg = nonzero / float(np.prod(hi - lo)) if nonzero else 0.0
    shape0 = _spatial_shape(levels[0], f.ms)
    lo0, hi0, how = label_box_to_image(lo, hi, _spatial_shape(a, f.ms), shape0, f.lab0,
                                       f.img_shape, f.img0)
    box_xyz = _to_xyz(lo0, hi0, f.lab_axes)
    nv = float(np.prod([b - a_ for a_, b in box_xyz]))
    return dict(label=label, bbox_xyz=box_xyz, fg=fg, gvox=nv / 1e9, instances=len(ids),
                level=level, located_level=ci, label_axes=f.lab_axes, image_axes=f.image_axes,
                image_shape=f.image_shape, located_by=how)


def measure_box(store_name: str, label: str, box_xyz: list[list[int]]) -> dict:
    """Density and instance count of a label inside a box given in the IMAGE's level-0 voxels, xyz
    order: the box of a recipe entry whose `region:` names one.

    The box is mapped onto the label's level 0 (`image_box_to_label`) and counted on the finest
    level on which it holds at most MAX_COUNTED voxels, as a whole region is (LEVELS above). The
    record keeps the box as it was given, because that is the box the config carries.
    """
    f, levels = _source(store_name, label)
    lo_img = [int(box_xyz["xyz".index(c)][0]) for c in f.lab_axes]
    hi_img = [int(box_xyz["xyz".index(c)][1]) for c in f.lab_axes]
    if any(l < 0 or h > s or l >= h for l, h, s in zip(lo_img, hi_img, f.img_shape)):
        raise ValueError(f"the box {box_xyz} (x, y, z) does not lie inside the image, whose "
                         f"level-0 shape is {f.image_shape} ({f.image_axes})")
    shape0 = np.asarray(_spatial_shape(levels[0], f.ms), float)
    lo0, hi0 = image_box_to_label(lo_img, hi_img, shape0, f.lab0, f.img_shape, f.img0)
    if np.any(hi0 <= lo0):
        raise ValueError(f"the box {box_xyz} (x, y, z) holds no voxel of the label {label!r}")
    for level, a in enumerate(levels):
        g = np.asarray(_spatial_shape(a, f.ms), float) / shape0
        lo, hi = np.floor(lo0 * g).astype(int), np.ceil(hi0 * g).astype(int)
        if float(np.prod((hi - lo).astype(float))) <= MAX_COUNTED:
            break
    _, _, nonzero, ids = scan(a, lo, hi)
    fg = nonzero / float(np.prod((hi - lo).astype(float)))
    nv = float(np.prod([b - a_ for a_, b in box_xyz]))
    return dict(label=label, bbox_xyz=[[int(a_), int(b)] for a_, b in box_xyz], fg=fg,
                gvox=nv / 1e9, instances=len(ids), level=level, label_axes=f.lab_axes,
                image_axes=f.image_axes, image_shape=f.image_shape, located_by="given")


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


def box_key(store: str, label: str, box_xyz) -> str:
    """Measurement key of a box given by its position: the store, the label and the box, so that
    several boxes of one label -- a test box, a fit box, what is left for training -- each keep a
    record of their own."""
    return key(store, label) + "::" + ",".join(
        f"{c}{int(lo)}-{int(hi)}" for c, (lo, hi) in zip("xyz", box_xyz))


def entry_key(v) -> str:
    """Measurement key of one recipe entry (`lmd.recipe.LabeledVolume`)."""
    return box_key(v.store, v.label, v.box_xyz) if v.is_box else key(v.store, v.label)


def in_subboxes(v) -> bool:
    """True when a recipe entry's record is in gt_subboxes.json (a box, either form) and not in
    gt_regions.json (a whole region)."""
    return v.is_subbox or v.is_box


def run(recipes, *, force: bool = False) -> dict:
    """Measure everything the labeled recipes ask for that is not measured yet: the volumes they
    list, and the ones their `labels:` patterns select from the census each recipe pins, or the
    part of them a recipe's `select:` keeps."""
    regions = _migrate(json.loads(REGIONS.read_text()) if REGIONS.is_file() else {})
    subboxes = _migrate(json.loads(SUBBOXES.read_text()) if SUBBOXES.is_file() else {})

    wanted, censuses, quarantine = {}, {}, load_quarantine()
    for r in recipes:
        if r.kind != "labeled":
            continue
        vols = list(r.volumes)
        if r.labels:
            if r.corpus not in censuses:
                censuses[r.corpus] = load_census(r.corpus)
            sel = select_by_labels(r, censuses[r.corpus], quarantine)
            if sel.problems:
                raise SystemExit(f"{r.path}: the labels: patterns cannot be resolved against "
                                 f"{r.corpus}:\n" + "\n".join(f"  {p}" for p in sel.problems))
            vols += sel.volumes
        vols, problems = r.selected(vols)
        if problems:
            raise SystemExit(f"{r.path}: the select: block cannot be satisfied by the volumes "
                             "the recipe lists:\n" + "\n".join(f"  {p}" for p in problems))
        for v in vols:
            wanted[(entry_key(v), in_subboxes(v))] = v

    done, failed = 0, []
    for (k, boxed), ev in sorted(wanted.items()):
        table = subboxes if boxed else regions
        if k in table and not force:
            print(f"  have  {k}")
            continue
        try:
            rec = (measure_subbox(ev.store, ev.label, ev.region) if ev.is_subbox
                   else measure_box(ev.store, ev.label, ev.box_xyz) if ev.is_box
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
