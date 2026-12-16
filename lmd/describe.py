#!/usr/bin/env python3
"""Describe a miao config: what data it holds, and what a model trained on it would see.

    python describe.py configs/unlabeled/singlescale/baseline/8nm_p256_swe0.4_min1e8_up8_census20260920.yaml
    python describe.py configs/labeled/*/instance_seg/v1/*.yaml --top 8
    python describe.py corpus/census-20260901.csv     # complete inventory, nothing excluded
    python describe.py CONFIG --json > stats.json

Read-only. Writes nothing, changes nothing, and needs no other generator run first: every
per-volume fact (shape, voxel size, pyramid, dtype, labels) is read from the store's own OME
metadata -- JSON only, never the arrays -- so a config naming a volume added to `data/` five
minutes ago describes it correctly. About a second for a 97-volume config.

It reads no other file in this repo except, for labeled configs, the measured GT statistics in
`corpus/gt_{regions,subboxes}.json` -- foreground density and instance counts, which take a pass
over the label arrays and so cannot be re-derived from metadata. `corpus/census-*.csv` is a
snapshot of a directory listing and is deliberately NOT used: 152 of its rows no longer exist on
disk. `--corpus` measures the same denominator live instead (~2 s for 430 stores).

Sampling probabilities reproduce miao's own: for the 94 readable volumes of
`lmd_pretraining_multiscale_min1Gvox_patch256_sizeexp0.4`, identical level choice and read cost
and reachable sizes within 0.5% of `--exact`. Pass --exact to construct every volume with miao
instead (minutes, opens every store -- run it as a cluster job).

Given a census instead of a config it reports the complete inventory of ../data: every store,
including the ones no config can contain, with a section saying what blocks each of them. A
config is a contract with miao and can hold only volumes miao opens, so an inventory is the only
place the rest are visible.

Nothing here is a substitute for the generated config header, which records why each volume
is present and why every rejected one is not. This answers the different question of what the
surviving set adds up to.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .ome import OmeError, read_store
from .probe import is_url

REPO = Path(__file__).resolve().parents[1]
GT_REGIONS = REPO / "corpus" / "gt_regions.json"
GT_SUBBOXES = REPO / "corpus" / "gt_subboxes.json"

# Store names are `<modality>-<species>-<source>-<rest>`, which is the only machine-readable
# provenance the corpus has. These maps expand the first three tokens; an unknown token is
# passed through verbatim rather than bucketed into "other", so a new one is visible.
MODALITY = {
    "em": "EM (electron microscopy)",
    "exm": "ExM (expansion microscopy)",
    "lm": "LM (light microscopy)",
}
SPECIES = {
    "celegans": "C. elegans",
    "drosophila": "Drosophila",
    "human": "human",
    "hydra": "Hydra",
    "mosquito": "mosquito",
    "mouse": "mouse",
    "salamander": "salamander (axolotl/amphiuma)",
    "various": "various (cell lines)",
    "zebrafish": "zebrafish",
}

W = 92  # output width


# --------------------------------------------------------------------------- formatting


def h_vox(n: float) -> str:
    """Voxel counts, in the unit that keeps 3-4 significant figures."""
    for unit, div in (("T", 1e12), ("G", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= div:
            return f"{n / div:,.3g} {unit}"
    return f"{n:,.0f} "


def h_bytes(n: float) -> str:
    for unit, div in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if abs(n) >= div:
            return f"{n / div:,.3g} {unit}"
    return f"{n:,.0f} B"


def h_nm(n: float) -> str:
    """Physical lengths. nm below a micron, µm below a millimetre, mm above."""
    if n >= 1e6:
        return f"{n / 1e6:,.3g} mm"
    if n >= 1e3:
        return f"{n / 1e3:,.4g} µm"
    return f"{n:,.4g} nm"


def short(name: str, width: int) -> str:
    """Truncate in the middle: store names differ at both ends, so neither can be dropped."""
    if len(name) <= width:
        return name
    head = (width - 1) // 3
    return name[:head] + "\u2026" + name[-(width - head - 1):]


def h_vol(nm3: float) -> str:
    """A physical volume given in nm^3."""
    if nm3 >= 1e15:
        return f"{nm3 / 1e18:,.4g} mm\u00b3"
    if nm3 >= 1e9:
        return f"{nm3 / 1e9:,.4g} \u00b5m\u00b3"
    return f"{nm3:,.4g} nm\u00b3"


def rule(title: str = "") -> str:
    if not title:
        return "-" * W
    return f"{title} " + "-" * max(0, W - len(title) - 1)


def vox_key(v: "Vol") -> str:
    """Native voxel size as a grouping key, at 4 significant figures: two stores exported at
    9.0277777 and 9.0277778 nm are the same microscope setting, not two."""
    return "×".join(f"{x:.4g}" for x in v.voxel_xyz)


def bar(frac: float, width: int = 18) -> str:
    filled = int(round(frac * width))
    return "#" * filled + "." * (width - filled)


def sha16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


# --------------------------------------------------------------------------- inputs


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def store_key(vol_path: str) -> tuple[str, str]:
    """`.../data/<parent>/<crop>.zarr` -> ('<parent>', '<crop>'), the dataset/crop identity."""
    p = Path(vol_path)
    return p.parent.name, p.name[:-5] if p.name.endswith(".zarr") else p.name


_REGISTRY: dict | None = None


def _joined(path, key: str = "") -> str:
    """`path` / `key` as one string, the same for every spelling of a location: a local path
    through os.path, a bucket address as it is written (os.path would make gs:/bucket of it)."""
    if is_url(path):
        return "/".join(p for p in (path.rstrip("/"), key.strip("/")) if p)
    return os.path.normpath(os.path.join(str(path), key))


def _registry() -> dict:
    """corpus/external.yaml as {image path: entry}, read once; empty when it cannot be read."""
    global _REGISTRY
    if _REGISTRY is None:
        try:
            from .corpus import load_external

            _REGISTRY = {_joined(e.path): e for e in load_external().values()}
        except (SystemExit, OSError, yaml.YAMLError):
            _REGISTRY = {}
    return _REGISTRY


def image_path(vc: dict) -> str:
    """Where a config volume's image pyramid is: its `path` and `image_key`, joined."""
    return _joined(vc["path"], vc.get("image_key") or "")


def registered(vc: dict):
    """The corpus/external.yaml entry whose image a config volume reads, or None. A labeled config
    names a volume outside data/ freely and gives as its `path` the folder that holds both its
    image and its label, so neither its name nor its path says which volume it is."""
    return _registry().get(image_path(vc))


def is_external(vc: dict) -> bool:
    """True for a config volume outside data/ (corpus/external.yaml): one the registry lists, an
    N5 or precomputed volume, or a zarr group named directly, with an empty image_key -- a store
    of data/ keeps its pyramid in a group of the store."""
    return (registered(vc) is not None or vc.get("format") in ("n5", "precomputed")
            or vc.get("image_key") == "")


def volume_key(vc: dict) -> tuple[str, str]:
    """A config volume's ('<parent>', '<crop>').

    From its path for a store of data/, whatever the entry is called: a labeled config names its
    volumes freely. For a volume outside data/, whose path is a folder of another lab, from the
    registry entry that has its image; failing that from its name: an unlabeled config names every
    entry `<parent>/<crop>`, and each box of a volume held to several tissue boxes
    `<parent>/<crop>_box<k>`.
    """
    entry = registered(vc)
    if entry is not None:
        parent, _, crop = entry.name.partition("/")
        return parent, crop
    if is_external(vc):
        parent, _, crop = vc["name"].partition("/")
        return parent, re.sub(r"_box\d+$", "", crop)
    return store_key(vc["path"])


def label_name(vc: dict) -> str:
    """The name of the label a config volume carries, as the measurement records spell it: the
    last part of `label_key` for a store of data/, the registry's name for a volume outside it."""
    key = vc.get("label_key")
    if not key:
        return ""
    entry = registered(vc)
    if entry is not None:
        where = _joined(vc["path"], key)
        for name, p in entry.labels:
            if _joined(p) == where:
                return name
    return key.split("/")[-1]


def label_centres_xyz(vc: dict) -> list[list[float]] | None:
    """Where the centre of a window may be in a volume with `label_fill`: on its label array. The
    range per axis, in the image's level-0 voxels, x, y, z, as miao's _center_bounds has it (first
    label voxel to last). From metadata, through miao's readers; None when they cannot be had."""
    try:
        from miao.formats import read_metadata

        img = read_metadata(vc["path"], vc.get("image_key") or "", vc["format"])
        lab = read_metadata(vc["path"], vc["label_key"], vc["format"])
    except Exception:  # noqa: BLE001  (no miao, or a label that does not open: say nothing)
        return None

    def level0(meta):
        names = list(meta.axis_names)
        s = meta.scales[min(meta.scales)]
        t = s.translation_or_zeros()
        return {a: (int(s.shape[names.index(a)]), float(s.scale_factors[names.index(a)]),
                    float(t[names.index(a)])) for a in "xyz" if a in names}

    i0, l0 = level0(img), level0(lab)
    if set(i0) != set("xyz") or set(l0) != set("xyz"):
        return None
    out = []
    for a in "xyz":
        (_, si, ti), (nl, sl, tl) = i0[a], l0[a]
        start = (tl - ti) / si
        out.append([start, start + (nl - 1) * sl / si])
    return out


def taxonomy(parent: str) -> tuple[str, str, str]:
    """Store parent -> (modality, species, source). Tokens beyond the third are the specimen."""
    bits = parent.split("-")
    mod = MODALITY.get(bits[0], bits[0]) if bits else "?"
    sp = SPECIES.get(bits[1], bits[1]) if len(bits) > 1 else "?"
    src = bits[2] if len(bits) > 2 else "?"
    return mod, sp, src


def probe_store(store: str) -> dict | None:
    """What this script needs about one volume, from the store's own metadata, in xyz order.

    A thin adapter over lmd.ome.read_store -- the same reader lmd.census
    uses, so the two agree on the outer transform, the OME 0.4/0.5 and zarr2/zarr3 layouts, and
    the CellMap stores with a clobbered root. None for anything this script cannot describe:
    an unreadable store, or one whose spatial axes are not exactly x, y and z.

    Deliberately not dependent on `corpus/census-*.csv`: a config can name a volume added to
    `data/` after the last census, and requiring whoever writes that config to re-run two
    generators first is a way to get wrong numbers, not fresh ones.
    """
    try:
        m = read_store(store)
    except OmeError:
        return None
    order = "".join(m.spatial_axes)
    if sorted(order) != ["x", "y", "z"] or len(m.shape) != len(m.axes):
        return None
    try:
        vox = [[float(x) for x in to_xyz(m.spatial_scale(l), order)] for l in range(m.n_levels)]
    except TypeError:                      # a level with no scale transform
        return None
    if any(x == 0 for x in vox[0]):
        return None
    return {
        "shape_xyz": [int(x) for x in to_xyz(m.spatial_shape, order)],
        "voxel_xyz": vox[0],
        "level_ratios": [[lv[k] / vox[0][k] for k in range(3)] for lv in vox],
        "n_levels": m.n_levels,
        "dtype": m.dtype,
        "axes": "".join(m.axes),
        "spatial_order": order,
        "n_channels": m.n_channels,
        "labels": m.labels,
    }


def probe_external(vc: dict) -> dict | None:
    """`probe_store` for a volume outside data/, read with the readers miao itself uses for an N5
    group, a precomputed volume or a zarr group. None when miao cannot be imported or the volume
    cannot be read. Levels are listed finest first, whatever the pyramid calls its first one."""
    try:
        from miao.formats import read_metadata

        m = read_metadata(vc["path"], vc.get("image_key") or "", vc["format"])
    except Exception:  # noqa: BLE001  (an unreadable volume is reported as one, not raised)
        return None
    names = list(m.axis_names)
    order = "".join(a for a in names if a in "xyz")
    if sorted(order) != ["x", "y", "z"] or not m.scales:
        return None
    idx = [names.index(a) for a in "xyz"]
    levels = [m.scales[k] for k in sorted(m.scales)]
    # miao's scale_factors hold the multiscale-level (outer) scale already (tissue nm for expansion volumes)
    vox = [[float(lv.scale_factors[i]) for i in idx] for lv in levels]
    if any(x == 0 for x in vox[0]):
        return None
    return {
        "shape_xyz": [int(levels[0].shape[i]) for i in idx],
        "voxel_xyz": vox[0],
        "level_ratios": [[lv[k] / vox[0][k] for k in range(3)] for lv in vox],
        "n_levels": len(levels),
        "dtype": np.dtype(levels[0].dtype).name,
        "axes": "".join(names),
        "spatial_order": order,
        "n_channels": int(levels[0].shape[names.index("c")]) if "c" in names else 1,
        "labels": [],
    }


def spatial_order(axes: str) -> str:
    return "".join(a for a in axes if a in "xyz")


def to_xyz(values, order: str) -> list:
    """Reorder a per-axis vector given in `order` into x, y, z."""
    idx = {a: i for i, a in enumerate(order)}
    return [values[idx[a]] for a in "xyz"]


# --------------------------------------------------------------------------- per volume


@dataclass
class Vol:
    name: str
    path: str
    parent: str
    crop: str
    modality: str
    species: str
    source: str
    # config
    ladder: list[list[float]]          # target resolutions, xyz nm, fine -> coarse
    ladder_overridden: bool
    patch_xyz: list[int]
    window: tuple | None               # (normalize_min, normalize_max)
    label_key: str | None
    bbox_xyz: list[list[int]] | None
    # read from the store's own metadata; absent when the store could not be read
    measured: bool = False
    origin: str = "unreadable"        # "store" | "unreadable"
    exact_error: str = ""
    level_ratios: list[list[float]] | None = None   # measured; None -> assume factor-2
    shape_xyz: list[int] = field(default_factory=list)
    voxel_xyz: list[float] = field(default_factory=list)
    voxels: float = 0.0
    dtype: str = ""
    itemsize: int = 1
    n_levels: int = 1
    axes: str = ""
    n_channels: int = 1
    labels: list[str] = field(default_factory=list)
    # derived
    size: float = 0.0                  # reachable stored voxels -> the sampling weight
    prob: float = 0.0
    read_voxels: float = 0.0           # stored voxels read per delivered sample, all rungs
    levels_used: list[int] = field(default_factory=list)
    exists: bool = True
    clip: bool = True                  # miao's normalize_clip; False = the window clips nothing
    weight: float = 1.0                # miao's per-volume `weight`: multiplies size ** exponent
    # (lo, hi) nm when each patch draws its voxel size from a range; `ladder` is then [lo],
    # the finest draw, on which miao measures size and upsampling is worst
    sampled: tuple[float, float] | None = None
    label: str = ""                    # the label's name, as the measurement records spell it
    # miao's `label_fill`: set, the entry has no bounding box and a window's centre lies on the
    # label array, whose range per axis (image level-0 voxels) is `fill_centres_xyz`
    label_fill: int | None = None
    fill_centres_xyz: list[list[float]] | None = None

    @property
    def coarsest(self) -> list[float]:
        """The largest voxel size a patch is read at: the window that has to fit."""
        return [self.sampled[1]] * 3 if self.sampled else self.ladder[-1]

    @property
    def region_box(self) -> list[list[int]]:
        """The box a labeled entry draws from, x, y, z: its bounding box; the label array of an
        entry with `label_fill`; the whole array of an entry with neither."""
        if self.bbox_xyz is not None:
            return self.bbox_xyz
        if self.fill_centres_xyz is not None:
            return [[int(round(lo)), int(round(hi)) + 1] for lo, hi in self.fill_centres_xyz]
        return [[0, s] for s in self.shape_xyz]

    @property
    def region_voxels(self) -> float:
        """Voxels the sampler can actually land in: the bounding box when one is set (a labeled
        entry has one, unless it has `label_fill`: then its label array), the whole array
        otherwise. This, not the store size, is what a config delivers."""
        if self.bbox_xyz is None and self.fill_centres_xyz is not None:
            return float(np.prod([hi - lo + 1 for lo, hi in self.fill_centres_xyz]))
        if self.bbox_xyz is None:
            return self.voxels
        return float(np.prod([hi - lo for lo, hi in self.bbox_xyz]))

    @property
    def extent_nm(self) -> list[float]:
        return [s * v for s, v in zip(self.shape_xyz, self.voxel_xyz)]

    @property
    def anisotropy(self) -> float:
        return max(self.voxel_xyz) / min(self.voxel_xyz) if self.voxel_xyz else 1.0

    @property
    def scale_factor(self) -> float:
        """Finest rung / native voxel, worst axis. >1 downsamples, <1 upsamples."""
        if not self.voxel_xyz:
            return 1.0
        return min(t / v for t, v in zip(self.ladder[0], self.voxel_xyz))


def level_voxel(v: "Vol", lvl: int) -> list[float]:
    if v.level_ratios is not None:
        return [v0 * r for v0, r in zip(v.voxel_xyz, v.level_ratios[lvl])]
    return [v0 * (2**lvl) for v0 in v.voxel_xyz]


def n_levels_of(v: "Vol") -> int:
    return len(v.level_ratios) if v.level_ratios is not None else v.n_levels


def select_level(v: "Vol", target: list[float]) -> int:
    """miao's rule: the coarsest level no coarser than the target on any axis, where
    an axis already coarser at the finest level is held to that level instead of the target."""
    levels = range(n_levels_of(v))
    finest = level_voxel(v, min(levels, key=lambda l: math.prod(level_voxel(v, l))))
    bound = [max(t, f) for t, f in zip(target, finest)]
    ok = [l for l in levels if all(a <= b + 1e-9 for a, b in zip(level_voxel(v, l), bound))]
    return max(ok, key=lambda l: math.prod(level_voxel(v, l)))


def read_window(v: "Vol", target: list[float]) -> float:
    """Stored voxels one patch at `target` nm reads, on the level miao picks for it."""
    lv = level_voxel(v, select_level(v, target))
    return float(np.prod([math.ceil(p * t / s) for p, t, s in zip(v.patch_xyz, target, lv)]))


# Quantiles averaged for the expected read of a patch whose voxel size is drawn from a range.
SAMPLED_QUANTILES = 16


def derive(v: Vol) -> None:
    """Reachable size, per-rung read cost and level choice, from metadata alone.

    A reimplementation of miao's VolumeDataset._resolve_volume / _center_bounds over the
    store's own metadata: the pyramid is read, not assumed to halve each level. Every
    rung constrains the valid patch centres (the coarsest usually binds); `size` is then the
    reachable centre range plus one read window, measured on the finest level any rung reads
    and clipped to that level's shape.

    Getting the window term right matters. When several rungs resolve to the same level, the
    widest of their read windows is added back, not the finest rung's -- that is the whole
    difference between "this volume contributes a quarter of its voxels" and "all of them"
    for a small volume whose ladder was shifted to fit it.
    """
    if not v.measured or not v.shape_xyz:
        return
    patch = v.patch_xyz
    v.levels_used = [select_level(v, r) for r in v.ladder]

    # Per-rung read window, in that rung's own level, and the level's voxel size relative to
    # level 0 (miao's `relative_scale_factors`).
    windows, rels, shapes = [], [], []
    for r, lvl in zip(v.ladder, v.levels_used):
        lv = level_voxel(v, lvl)
        windows.append([math.ceil(p * t / s) for p, t, s in zip(patch, r, lv)])
        rels.append([s / v0 for s, v0 in zip(lv, v.voxel_xyz)])
        shapes.append([math.floor(s / rel) for s, rel in zip(v.shape_xyz, rels[-1])])
    v.read_voxels = float(sum(np.prod(w) for w in windows))
    if v.sampled:
        # The expected read over the log-uniform draw, not the finest draw's alone: across a 4x
        # range one patch reads anything from a 128^3 to a 256^3 block of one level.
        a, b = (math.log(x) for x in v.sampled)
        qs = [math.exp(a + (k + 0.5) / SAMPLED_QUANTILES * (b - a)) for k in range(SAMPLED_QUANTILES)]
        v.read_voxels = float(np.mean([read_window(v, [q] * 3) for q in qs]))

    # Valid centre range in the level-0 frame, following miao's _center_bounds: every rung's
    # read extent has to stay inside the volume, and inside the bounding box when one is set.
    lo = [0.0, 0.0, 0.0]
    hi = list(map(float, v.shape_xyz))
    for win, rel, shp in zip(windows, rels, shapes):
        for i in range(3):
            half = math.floor(win[i] / 2)
            lo[i] = max(lo[i], rel[i] * half)
            hi[i] = min(hi[i], rel[i] * (shp[i] - win[i] + half))
            if v.bbox_xyz is not None:
                lo[i] = max(lo[i], v.bbox_xyz[i][0] + (half + 1.0) * rel[i])
                hi[i] = min(hi[i], v.bbox_xyz[i][1] - math.ceil(win[i] / 2) * rel[i])
            if v.fill_centres_xyz is not None:
                # label_fill: the centre lies on the label array, the window may reach past it.
                lo[i] = max(lo[i], v.fill_centres_xyz[i][0])
                hi[i] = min(hi[i], v.fill_centres_xyz[i][1])

    fine = min(v.levels_used)
    at_fine = [i for i, l in enumerate(v.levels_used) if l == fine]
    window = [max(windows[i][ax] for i in at_fine) for ax in range(3)]
    rel = rels[at_fine[0]]
    shp = shapes[at_fine[0]]
    reach = 1.0
    for i in range(3):
        r_i = max(0.0, hi[i] - lo[i]) / rel[i] + window[i]
        reach *= min(r_i, shp[i])
    v.size = max(reach, 0.0)


def sampled_range(spec: dict) -> tuple[float, float]:
    """(lo, hi) nm of a `resolution_sampling` -- one isotropic range drawn once per patch, the
    only form lmd emits (see `lmd.recipe.sampling_spec`)."""
    rng = spec["ranges"]
    if len(rng) != 1 or len(rng[0][0]) != 1 or spec.get("n_scales", 1) != 1:
        raise SystemExit(f"describe reads a resolution_sampling with one isotropic range and one "
                         f"scale, got {spec}")
    return float(rng[0][0][0]), float(rng[0][1][0])


def build(cfg: dict, check_paths: bool) -> list[Vol]:
    g_res = cfg.get("resolutions") or [[8.0, 8.0, 8.0]]
    g_samp = cfg.get("resolution_sampling")
    g_patch = cfg["patch_size"]
    out_sp = spatial_order(cfg.get("output_axes", "lcxyz"))
    vols = []
    for vc in cfg["volumes"]:
        parent, crop = volume_key(vc)
        mod, sp, src = taxonomy(parent)
        samp = vc.get("resolution_sampling") or (g_samp if "resolutions" not in vc else None)
        sampled = sampled_range(samp) if samp else None
        res = [[sampled[0]] * 3] if sampled else (vc.get("resolutions") or g_res)
        patch = vc.get("patch_size") or g_patch
        v = Vol(
            name=vc["name"],
            path=vc["path"],
            parent=parent,
            crop=crop,
            modality=mod,
            species=sp,
            source=src,
            ladder=[to_xyz(r, out_sp) for r in res],
            ladder_overridden="resolutions" in vc or "resolution_sampling" in vc,
            sampled=sampled,
            patch_xyz=to_xyz(patch, out_sp),
            window=(vc["normalize_min"], vc["normalize_max"]) if "normalize_min" in vc else None,
            clip=bool(vc.get("normalize_clip", True)),
            weight=float(vc.get("weight", 1.0)),
            label_key=vc.get("label_key"),
            label=label_name(vc),
            label_fill=vc.get("label_fill"),
            fill_centres_xyz=label_centres_xyz(vc) if vc.get("label_fill") is not None else None,
            bbox_xyz=[list(b) for b in to_xyz(vc["bounding_box"], out_sp)] if "bounding_box" in vc else None,
            # A volume in a bucket is not looked for here: the probe below reads it or fails.
            exists=Path(vc["path"]).exists() if check_paths and not is_url(vc["path"]) else True,
        )
        info = probe_external(vc) if is_external(vc) else probe_store(vc["path"])
        if info:
            v.measured, v.origin = True, "store"
            v.shape_xyz = info["shape_xyz"]
            v.voxel_xyz = info["voxel_xyz"]
            v.level_ratios = info["level_ratios"]
            v.n_levels = info["n_levels"]
            v.dtype = info["dtype"]
            v.axes = info["axes"]
            v.n_channels = info["n_channels"]
            v.labels = info["labels"]
            v.voxels = float(np.prod(v.shape_xyz))
        if v.measured:
            v.itemsize = np.dtype(v.dtype).itemsize
        derive(v)
        vols.append(v)
    return vols


def build_from_census(name: str, check_paths: bool) -> list[Vol]:
    """Every store in a census snapshot, as Vol records.

    A census is the complete inventory: it lists what exists under data/, including the stores
    no config can contain. That is the difference between this and describing a config. A config
    is a contract with miao, so it can only hold volumes miao can open; an inventory has to
    include the ones it cannot, because deciding whether to repair them is the reason to look.

    The config-shaped fields are left empty. There is no scale ladder and no patch, and so no
    sampling weight, and the sections that depend on them are skipped rather than filled with
    zeroes that would read as real numbers.
    """
    from .corpus import load_census

    vols = []
    for st in load_census(name).stores:
        parent, _, crop = st.name.partition("/")     # an external volume's path does not spell it
        mod, sp, src = taxonomy(parent)
        v = Vol(name=st.name, path=str(st.path), parent=parent, crop=crop,
                modality=mod, species=sp, source=src,
                ladder=[], ladder_overridden=False, patch_xyz=[], window=None,
                label_key=None, bbox_xyz=None,
                exists=st.path.exists() if check_paths and not is_url(st.path) else True)
        if st.readable and st.shape and st.spatial_axes:
            try:
                v.shape_xyz = [int(x) for x in to_xyz(list(st.shape), st.spatial_axes)]
                v.voxel_xyz = [float(x or 0.0) for x in to_xyz(list(st.voxel_nm), st.spatial_axes)]
            except (KeyError, IndexError):        # a layout to_xyz cannot map
                v.shape_xyz = list(st.shape)
                v.voxel_xyz = [x or 0.0 for x in st.voxel_nm]
            v.voxels = float(st.voxels)
            v.dtype, v.axes, v.n_channels = st.dtype, st.axes, st.n_channels
            v.labels = list(st.labels)
            v.measured, v.origin = True, "census"
            try:
                v.itemsize = np.dtype(st.dtype).itemsize
            except TypeError:
                v.itemsize = 1
        else:
            v.exact_error = st.error
        vols.append(v)
    return vols


def wrap_text(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


def sec_usability(vols: list[Vol]) -> list[str]:
    """Why each store can or cannot appear in a config.

    The census alone cannot answer this: it records channel counts and axis names, not what miao
    does with them. Both blocking causes are fixable in the data rather than here, so the voxels
    behind each one are the number worth knowing before deciding whether that work is worth
    doing.
    """
    causes = [
        ("multi-channel (C != 1)", lambda v: v.n_channels != 1,
         "a non-singleton channel axis breaks default_collate on any batch that mixes it with a "
         "single-channel volume; the fix is to re-export one store per channel"),
        ("time axis present", lambda v: "t" in (v.axes or ""),
         'miao\'s SPATIAL_CHARS is set("xyzt"), so t is taken for a fourth spatial axis and '
         "refused against an xyz output_axes; the fix is to drop the axis from the OME metadata"),
        ("metadata unreadable", lambda v: not v.measured,
         "the store's OME metadata could not be parsed at all"),
    ]
    o = [rule("USABILITY IN A CONFIG")]
    blocked, rows = set(), []
    for label, test, why in causes:
        hit = [v for v in vols if test(v)]
        if hit:
            blocked.update(id(v) for v in hit)
            rows.append((label, hit, why))
    ok = [v for v in vols if id(v) not in blocked]
    tot = sum(v.voxels for v in vols) or 1.0
    o.append(f"  loadable by miao       {len(ok):>5} of {len(vols)} stores   "
             f"{h_vox(sum(v.voxels for v in ok))}"
             f"  ({100 * sum(v.voxels for v in ok) / tot:.1f}% of voxels)")
    o.append("")
    o.append("  blocked, by cause (a store can appear under more than one)")
    for label, hit, why in rows:
        o.append(f"    {label:<24}{len(hit):>5} stores  {h_vox(sum(v.voxels for v in hit)):>9}"
                 f"  ({100 * sum(v.voxels for v in hit) / tot:.1f}% of voxels)")
        for ln in wrap_text(why, 84):
            o.append(f"      {ln}")
    o.append("")
    o.append("  Neither block is a policy choice and no config option lifts them. Quarantine and")
    o.append("  the size floor are the exclusions this repo controls; see the unlabeled recipes.")
    o.append("")
    return o


def apply_weights(vols: list[Vol], exponent: float) -> None:
    """miao's rule: an entry is drawn with probability proportional to weight * size ** exponent."""
    w = np.array([v.weight * v.size**exponent if v.size > 0 else 0.0 for v in vols], dtype=float)
    if w.sum() <= 0:
        w = np.ones(len(vols))
    p = w / w.sum()
    for v, pi in zip(vols, p):
        v.prob = float(pi)


def exact_sizes(cfg_path: Path, vols: list[Vol]) -> bool:
    """Replace the approximated `size` and per-rung reads with miao's own.

    Constructs one volume at a time, as the generators do. Constructing them all at once
    would be faster, but a single unreadable store aborts the whole config -- and a config
    with an unreadable store is exactly the case worth reporting per volume rather than
    failing on. Opens every store: metadata only, but that is still an NFS round trip each.
    """
    import contextlib
    import io

    try:
        from miao.config import MiaoConfig
        from miao.dataset import VolumeDataset
    except ImportError as exc:
        print(f"--exact unavailable, falling back to approximation: {exc}", file=sys.stderr)
        return False

    cfg = yaml.safe_load(cfg_path.read_text())
    raw = {v["name"]: v for v in cfg["volumes"]}
    globals_ = {k: v for k, v in cfg.items() if k != "volumes"}
    ok = 0
    for v in vols:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                ds = VolumeDataset(MiaoConfig(volumes=[raw[v.name]], **globals_))
            vi = ds._volumes[0]
        except Exception as exc:
            v.exact_error = f"{type(exc).__name__}: {exc}"
            continue
        ok += 1
        v.size = float(vi.size)
        if vi.scales is not None:
            v.levels_used = list(vi.scales.chosen_levels)
            v.read_voxels = float(sum(np.prod(rs) for rs in vi.scales.read_shapes))
    if not ok:
        print("--exact: no volume could be constructed; keeping the approximation", file=sys.stderr)
        return False
    return True


# --------------------------------------------------------------------------- sections


def breakdown(vols: list[Vol], key, title: str, top: int | None = None) -> list[str]:
    """One grouped table: volumes, level-0 voxels, and share of an epoch, per group."""
    groups: dict[str, list[Vol]] = defaultdict(list)
    for v in vols:
        groups[key(v)].append(v)
    tot_vox = sum(v.region_voxels for v in vols) or 1.0
    rows = sorted(groups.items(), key=lambda kv: -sum(x.region_voxels for x in kv[1]))
    # A census has no ladder and no patch, so no volume has a sampling weight. Printing an
    # epoch column of zeroes would read as a measurement rather than an absence.
    have_epoch = any(v.prob for v in vols)
    ehead = f"{'%epoch':>9}   share" if have_epoch else ""
    out = [rule(title),
           f"{'':<34}{'vols':>6}{'%vols':>8}{'level-0 vox':>14}{'%vox':>8}{ehead}"]
    shown = rows if top is None else rows[:top]
    for name, gs in shown:
        vox = sum(x.region_voxels for x in gs)
        pep = sum(x.prob for x in gs)
        ecell = f"{100 * pep:>8.1f}%   {bar(pep)}" if have_epoch else ""
        out.append(
            f"{short(name, 34):<34}{len(gs):>6}{100 * len(gs) / len(vols):>7.1f}%"
            f"{h_vox(vox):>14}{100 * vox / tot_vox:>7.1f}%{ecell}"
        )
    if top is not None and len(rows) > top:
        rest = [x for _, gs in rows[top:] for x in gs]
        vox = sum(x.region_voxels for x in rest)
        pep = sum(x.prob for x in rest)
        ecell = f"{100 * pep:>8.1f}%   {bar(pep)}" if have_epoch else ""
        out.append(
            f"{f'({len(rows) - top} more)':<34}{len(rest):>6}{100 * len(rest) / len(vols):>7.1f}%"
            f"{h_vox(vox):>14}{100 * vox / tot_vox:>7.1f}%{ecell}"
        )
    out.append("")
    return out


def n_scales(cfg: dict) -> int:
    """Scales stacked per sample: one per rung, or the one voxel size a sampled patch draws."""
    return len(cfg["resolutions"]) if cfg.get("resolutions") else 1


def sec_config(path: Path, cfg: dict, vols: list[Vol], exact: bool) -> list[str]:
    res = cfg.get("resolutions") or []
    kind = "labeled (a label per volume)" if any(v.label_key for v in vols) else "unlabeled (images only)"
    if cfg.get("resolution_sampling"):
        lo, hi = sampled_range(cfg["resolution_sampling"])
        n_clip = sum(1 for v in vols if v.sampled and v.sampled != (lo, hi))
        variant = "sampled (one voxel size drawn per patch)"
        ladder = f"log-uniform in [{lo:g}, {hi:g}]; {n_clip} volume(s) read a clipped range"
    else:
        variant = "single-scale" if len(res) == 1 else f"multi-scale ({len(res)} rungs)"
        ladder = " / ".join("×".join(f"{x:g}" for x in r) for r in res)
    o = [
        "=" * W,
        f"{path.name}",
        "=" * W,
        f"  sha256                   {sha16(path)}  ({path})",
        f"  kind                     {kind}",
        f"  variant                  {variant}",
        f"  ladder (nm)              {ladder}",
        f"  patch_size               {cfg['patch_size']}",   
        f"  output_axes              {cfg.get('output_axes')}",
        f"  samples/epoch            {cfg.get('samples_per_epoch', 1000):,}",
        f"  size_weighting_exponent  {cfg.get('size_weighting_exponent', 0.0)}"
        f"{'  (absent -> 0.0, uniform over volumes)' if 'size_weighting_exponent' not in cfg else ''}",
    ]
    if "cache_bytes" in cfg:                 # a config written for miao before 0.6.0
        o.append(f"  cache_bytes              {h_bytes(cfg['cache_bytes'])}")
    if cfg.get("tensorstore_context"):
        o.append(f"  tensorstore_context      {cfg['tensorstore_context']}")
    per_sample = n_scales(cfg) * float(np.prod(cfg["patch_size"])) * 4
    o.append(
        f"  sample tensor            ({n_scales(cfg)}, 1, {', '.join(str(p) for p in cfg['patch_size'])}) float32"
        f" = {h_bytes(per_sample)} per sample"
        + (", plus an int64 label of the same shape" if kind.startswith("instance") else "")
    )
    from_store = sum(1 for v in vols if v.origin == "store")
    fell_back = [v for v in vols if v.exact_error]
    src = f"read from {from_store} of {len(vols)} stores"
    if from_store < len(vols):
        src += f"; {len(vols) - from_store} unreadable -- see INTEGRITY"
    o.append("  volume stats             " + (
        f"EXACT (miao-constructed)" + (
            "" if not fell_back else
            f"; {len(fell_back)} volume(s) miao could not open kept the approximation"
        ) if exact else
        src))
    o.append("")
    return o


def scan_corpus(root: Path) -> tuple[int, float] | None:
    """(stores, level-0 voxels) for every readable .zarr under `root`. ~2 s for 430 stores.

    The denominator behind "share of data/". Measured live rather than read from
    `corpus/census-*.csv`, because a snapshot of a directory is wrong the moment the
    directory changes -- and this one is: 152 of its rows no longer exist on disk.
    """
    try:
        stores = sorted(root.glob("*/*.zarr"))
    except OSError:
        return None
    n, vox = 0, 0.0
    for st in stores:
        info = probe_store(str(st))
        if info:
            n += 1
            vox += float(np.prod(info["shape_xyz"]))
    return (n, vox) if n else None


def sec_size(vols: list[Vol], corpus: tuple[int, float] | None, top: int) -> list[str]:
    known = [v for v in vols if v.measured]
    boxed = any(v.bbox_xyz is not None for v in vols)
    vox = sorted(v.region_voxels for v in known)
    tot = sum(vox)
    stored = sum(v.region_voxels * v.itemsize for v in known)

    o = [rule("CORPUS SIZE")]
    o.append(f"  volumes                {len(vols)}" + ("" if len(known) == len(vols) else
             f"    ({len(vols) - len(known)} whose metadata could not be resolved, excluded below)"))
    o.append(f"  level-0 voxels         {h_vox(tot)}  (stored bytes: {h_bytes(stored)})"
             + ("   [sampled region: bounding_box, not the whole store]" if boxed else ""))
    if boxed:
        # Each store once: a volume held to several tissue boxes is several entries on one store.
        whole = sum({v.path: v.voxels for v in known}.values())
        o.append(f"  whole stores           {h_vox(whole)}"
                 f"   ({100 * tot / max(whole, 1):.1f}% of it is inside a bounding_box)")
    parents = Counter(v.parent for v in known)
    o.append(f"  distinct datasets      {len(parents)} store parents"
             f"   (median {statistics.median(parents.values()):.0f} crop each,"
             f" largest {max(parents.values())})")
    if corpus:
        n_stores, c_vox = corpus
        o.append(f"  share of the corpus    {100 * tot / c_vox:.1f}% of {h_vox(c_vox)}"
                 f" across {n_stores} readable stores  ({len(known)} of {n_stores} kept)"
                 "   [measured now, not from a snapshot]")
    if vox:
        o.append(f"  per volume             min {h_vox(vox[0])}   p25 {h_vox(np.percentile(vox, 25))}"
                 f"   median {h_vox(statistics.median(vox))}   p75 {h_vox(np.percentile(vox, 75))}   max {h_vox(vox[-1])}")
        o.append(f"                         mean {h_vox(tot / len(vox))}   the largest {min(5, len(vox))} hold"
                 f" {100 * sum(vox[-5:]) / tot:.0f}% of all voxels")
        phys = [float(np.prod(v.extent_nm)) * v.region_voxels / max(v.voxels, 1) for v in known]
        o.append(f"  physical volume        {h_vol(sum(phys))} total,"
                 f" median {h_vol(statistics.median(phys))} per volume")
    o.append("")
    o.append("  size distribution (level-0 voxels)")
    buckets = Counter()
    for v in known:
        buckets[int(math.floor(math.log10(max(v.region_voxels, 1))))] += 1
    for d in range(min(buckets), max(buckets) + 1):
        n = buckets.get(d, 0)
        o.append(f"    1e{d:<2d} - 1e{d + 1:<3d} {n:>4}  {'#' * n if n <= 60 else '#' * 60 + '+'}")
    o.append("")
    o.append(f"  largest {top} volumes")
    have_epoch = any(v.prob for v in vols)
    o.append(f"    {'volume':<52}{'level-0 vox':>13}"
             + (f"{'%epoch':>9}" if have_epoch else ""))
    for v in sorted(known, key=lambda x: -x.region_voxels)[:top]:
        ecell = f"{100 * v.prob:>8.2f}%" if have_epoch else ""
        o.append(f"    {short(v.name, 52):<52}{h_vox(v.region_voxels):>13}{ecell}")
    o.append("")
    return o


def sec_resolution(vols: list[Vol], cfg: dict) -> list[str]:
    known = [v for v in vols if v.measured]
    o = [rule("VOXEL SIZE, ANISOTROPY, RESAMPLING")]
    if not known:
        return o + ["  (no volume could be read)", ""]
    iso = [v for v in known if v.anisotropy < 1.01]
    o.append(f"  native voxel (nm, finest axis)  min {min(min(v.voxel_xyz) for v in known):g}"
             f"   median {statistics.median([min(v.voxel_xyz) for v in known]):g}"
             f"   max {max(min(v.voxel_xyz) for v in known):g}")
    o.append(f"  isotropic stores                {len(iso)} of {len(known)}"
             f" ({100 * len(iso) / len(known):.0f}%); worst anisotropy"
             f" {max(v.anisotropy for v in known):.2f}× "
             f"({short(max(known, key=lambda v: v.anisotropy).name, 40)})")
    o.append("")
    o.append("  native voxel sizes present (x,y,z nm)")
    c = Counter(vox_key(v) for v in known)
    for k, n in c.most_common(12):
        share = sum(v.prob for v in known if vox_key(v) == k)
        o.append(f"    {k:<24}{n:>4} vols   {100 * share:>5.1f}% of an epoch")
    if len(c) > 12:
        o.append(f"    ({len(c) - 12} more distinct voxel sizes)")
    o.append("")
    if cfg.get("resolution_sampling"):
        o.append("  resampling to each volume's fine end (its finest draw), classified by the "
                 "most-upsampled axis")
    else:
        finest = (cfg.get("resolutions") or [[8, 8, 8]])[0]
        o.append(f"  resampling to the finest rung ({'×'.join(f'{x:g}' for x in finest)} nm),"
                 " classified by the most-upsampled axis")
    up = [v for v in known if v.scale_factor < 0.999]
    down = [v for v in known if v.scale_factor > 1.001]
    same = len(known) - len(up) - len(down)
    o.append(f"    some axis upsampled           {len(up):>4} vols, {100 * sum(v.prob for v in up):>5.1f}% of an epoch"
             "   (interpolating detail that was never acquired)")
    o.append(f"    every axis downsampled        {len(down):>4} vols, {100 * sum(v.prob for v in down):>5.1f}% of an epoch")
    o.append(f"    at native resolution          {same:>4} vols")
    if up:
        o.append("    most-upsampled volumes:")
        for v in sorted(up, key=lambda v: v.scale_factor)[:5]:
            o.append(f"      {short(v.name, 46):<46} {1 / v.scale_factor:>6.1f}× up   native"
                     f" {vox_key(v)} nm")
    o.append("")
    return o


def band_share(rng: tuple[float, float], a: float, b: float, closed: bool = False) -> float:
    """Fraction of a log-uniform draw over `rng` that lands in [a, b) -- [a, b] when `closed`."""
    lo, hi = rng
    if hi <= lo:                                   # a degenerate range is one voxel size
        return 1.0 if a <= lo < b or (closed and lo == b) else 0.0
    return max(0.0, math.log(min(hi, b)) - math.log(max(lo, a))) / math.log(hi / lo)


def sec_sampled(vols: list[Vol], cfg: dict, top: int) -> list[str]:
    """What voxel sizes an epoch is read at, when each patch draws its own."""
    if not cfg.get("resolution_sampling"):
        return []
    lo, hi = sampled_range(cfg["resolution_sampling"])
    sv = [v for v in vols if v.sampled]
    o = [rule(f"RESOLUTION SAMPLING — one voxel size per patch, log-uniform in [{lo:g}, {hi:g}] nm")]
    for label, test in (("whole range", lambda r: r == (lo, hi)),
                        ("fine end raised (cap)", lambda r: r[0] > lo and r[1] == hi),
                        ("coarse end lowered (size)", lambda r: r[0] == lo and r[1] < hi),
                        ("both ends clipped", lambda r: r[0] > lo and r[1] < hi)):
        g = [v for v in sv if test(v.sampled)]
        o.append(f"  {label:<28}{len(g):>5} vols  {100 * sum(v.prob for v in g):>6.1f}% of an epoch")
    o.append("")
    o.append("  patches drawn per voxel-size band (each volume log-uniform over its own range)")
    edges = [lo * (hi / lo) ** (k / 4) for k in range(5)]
    for k, (a, b) in enumerate(zip(edges, edges[1:])):
        share = sum(v.prob * band_share(v.sampled, a, b, closed=k == 3) for v in sv)
        o.append(f"    {a:6.3g} - {b:<6.3g} nm   {100 * share:>6.1f}%   {bar(share)}")
    clipped = sorted((v for v in sv if v.sampled != (lo, hi)),
                     key=lambda v: (v.sampled[1] / v.sampled[0], v.name))
    if clipped:
        o.append("")
        o.append(f"  narrowest clipped ranges (top {min(top, len(clipped))} of {len(clipped)}; "
                 "the config header names every one)")
        for v in clipped[:top]:
            o.append(f"    {short(v.name, 46):<46}{v.sampled[0]:>8.4g} - {v.sampled[1]:<8.4g}nm"
                     f"{100 * v.prob:>7.2f}% of an epoch")
    o.append("")
    return o


def sec_sampling(vols: list[Vol], cfg: dict, top: int) -> list[str]:
    n_ep = cfg.get("samples_per_epoch", 1000)
    exp = cfg.get("size_weighting_exponent", 0.0)
    p = np.array([v.prob for v in vols])
    o = [rule("SAMPLING — what an epoch actually contains")]
    by = ("weight_i * reachable_voxels_i" if any(v.weight != 1.0 for v in vols)
          else "reachable_voxels_i")
    o.append(f"  size_weighting_exponent  {exp}   (p_i ∝ {by} ** {exp})")
    ess = 1.0 / float((p**2).sum()) if p.sum() else 0.0
    o.append(f"  effective #volumes (ESS) {ess:.1f} of {len(vols)}"
             f"   perplexity {math.exp(float(-(p[p > 0] * np.log(p[p > 0])).sum())):.1f}")
    o.append(f"  largest single share     {100 * p.max():.2f}%"
             f" ({short(vols[int(p.argmax())].name, 46)})")
    o.append(f"  top-5 / top-10 share     {100 * np.sort(p)[-5:].sum():.1f}% / {100 * np.sort(p)[-10:].sum():.1f}%")
    seen = float(sum(1 - (1 - pi) ** n_ep for pi in p))
    live = p[p > 0]
    dead = len(p) - len(live)
    o.append(f"  distinct volumes in a {n_ep:,}-sample epoch   {seen:.1f} of {len(vols)}"
             f"   (least-sampled: {n_ep * live.min():.2f} samples)"
             + (f"; {dead} volume(s) of unknown size are weighted 0 here and would in fact"
                " abort the run -- see INTEGRITY" if dead else ""))
    read = sum(v.prob * v.read_voxels * v.itemsize for v in vols)
    deliver = n_scales(cfg) * float(np.prod(cfg["patch_size"])) * 4
    o.append(f"  expected read per sample {h_bytes(read)} of stored voxels"
             f"  -> {h_bytes(read * n_ep)} per epoch")
    o.append(f"                           {read / deliver:.2f}× the delivered float32 tensor"
             f" ({h_bytes(deliver)})")
    heavy = sorted(vols, key=lambda v: -v.prob * v.read_voxels * v.itemsize)[:top]
    o.append("")
    o.append(f"  read cost concentration (top {top} by expected bytes/epoch)")
    o.append(f"    {'volume':<46}{'%epoch':>8}{'read/sample':>13}{'%bytes':>9}")
    for v in heavy:
        b = v.prob * v.read_voxels * v.itemsize
        o.append(f"    {short(v.name, 46):<46}{100 * v.prob:>7.2f}%{h_bytes(v.read_voxels * v.itemsize):>13}"
                 f"{100 * b / read if read else 0:>8.1f}%")
    o.append("")
    return o


def sec_storage(vols: list[Vol], cfg: dict, top: int) -> list[str]:
    known = [v for v in vols if v.measured]
    o = [rule("STORAGE & FORMAT")]
    for label, c in (
        ("dtype", Counter(v.dtype for v in known)),
        ("stored axes", Counter(v.axes for v in known)),
        ("pyramid levels", Counter(str(v.n_levels) for v in known)),
        ("channels", Counter(str(v.n_channels) for v in known)),
    ):
        items = "   ".join(f"{k}: {n}" for k, n in c.most_common())
        o.append(f"  {label:<16} {items}")
    ov = [v for v in vols if v.ladder_overridden and not v.sampled]
    clipped = [v for v in vols if v.ladder_overridden and v.sampled]
    if clipped:
        o.append(f"  {'clipped range':<16} {len(clipped)} of {len(vols)} volumes carry a per-volume"
                 " `resolution_sampling` (see RESOLUTION SAMPLING)")
    else:
        o.append(f"  {'ladder override':<16} {len(ov)} of {len(vols)} volumes carry a per-volume"
                 " `resolutions` (too small to hold the default ladder)")
    if ov:
        coarse = sorted(max(v.ladder[-1]) for v in ov)
        o.append(f"      coarsest rung    min {coarse[0]:g} nm   median {statistics.median(coarse):g} nm"
                 f"   max {coarse[-1]:g} nm   (config default {max((cfg.get('resolutions') or [[0]])[-1]):g} nm)")
        for v in sorted(ov, key=lambda v: max(v.ladder[-1]))[:top]:
            o.append(f"      {short(v.name, 46):<46} "
                     f"{' / '.join('×'.join(f'{x:.4g}' for x in r) for r in v.ladder)} nm")
        if len(ov) > top:
            o.append(f"      ({len(ov) - top} more; every one is named in the config header)")
    wins = [v for v in vols if v.window]
    unclipped = sum(1 for v in wins if not v.clip)
    how = (f"; {unclipped} unclipped (`normalize_clip: false`: values outside the window fall "
           "outside [0, 1])" if unclipped else "")
    o.append(f"  {'intensity window':<16} {len(wins)} of {len(vols)} volumes carry "
             f"normalize_min/max{how}")
    if wins:
        widths = [w[1] - w[0] for w in (v.window for v in wins)]
        o.append(f"      window width     min {min(widths):,}   median {statistics.median(widths):,.0f}   max {max(widths):,}")
    o.append("")
    return o


def sec_labels(vols: list[Vol]) -> list[str]:
    """What ground truth ships alongside the images. An unlabeled config ignores it; this says what
    is there, which is what decides whether a set can be reused for a supervised task."""
    known = [v for v in vols if v.measured]
    with_gt = [v for v in known if v.labels]
    o = [rule("GROUND TRUTH AVAILABLE IN THESE STORES")]
    epoch = (f", {100 * sum(v.prob for v in with_gt):.1f}% of an epoch"
             if any(v.prob for v in vols) else "")
    o.append(f"  volumes carrying any label   {len(with_gt)} of {len(known)}"
             f"  ({100 * len(with_gt) / max(len(known), 1):.0f}%){epoch}")
    prov, cls = Counter(), Counter()
    for v in with_gt:
        seen_c = set()
        for lab in v.labels:
            bits = lab.split("-")
            prov[bits[0]] += 1
            if len(bits) > 1 and bits[1] not in seen_c:
                seen_c.add(bits[1])
                cls[bits[1]] += 1
    if prov:
        o.append("  provenance (label arrays)    " + "   ".join(f"{k}: {n}" for k, n in prov.most_common()))
        o.append("  classes (volumes with each)")
        row = [f"{k}: {n}" for k, n in cls.most_common(18)]
        for i in range(0, len(row), 4):
            o.append("      " + "   ".join(f"{x:<24}" for x in row[i:i + 4]).rstrip())
    o.append("")
    return o


def gt_meta(v: Vol, regions: dict, subboxes: dict) -> tuple[dict, bool]:
    """The measured GT stats for this entry's box.

    Both JSONs can hold the same store: `gt_regions` measures a whole volume, `gt_subboxes`
    measures the smaller box an eval actually scores. Taking either blindly reports the wrong
    density and the wrong instance count (ExPID82: 39% / 54,047 whole-volume vs 57% / 5,839 in
    the box the config names), so match on the box and say so when nothing matches.

    Records are keyed by store and label, and a box given by its position by the box as well
    (`lmd.gt.key`, `lmd.gt.box_key`). An entry with `label_fill` has no box of its own: its record
    is the whole region's.
    """
    key = f"{v.parent}/{v.crop}::{v.label}"
    boxed = None
    if v.bbox_xyz is not None:
        boxed = subboxes.get(key + "::" + ",".join(
            f"{c}{lo}-{hi}" for c, (lo, hi) in zip("xyz", v.bbox_xyz)))
    cands = [d for d in (boxed, subboxes.get(key), regions.get(key)) if d]
    if not cands:
        return {}, False
    if v.bbox_xyz is not None:
        for d in cands:
            if [list(b) for b in d.get("bbox_xyz", [])] == v.bbox_xyz:
                return d, True
    elif v.label_fill is not None and regions.get(key):
        return regions[key], True
    return cands[0], False


def sec_labeled(vols: list[Vol], regions: dict, subboxes: dict) -> list[str]:
    """Labeled configs only: the annotated region, not the store, is what gets scored."""
    o = [rule("LABELED REGIONS (bounding_box / label)")]
    o.append(f"    {'volume':<28}{'label array':<30}{'bbox (x,y,z vox)':>20}{'GT vox':>9}{'fg':>7}{'inst':>8}")
    tot_inst, tot_gt, unmatched = 0, 0.0, []
    for v in vols:
        meta, matched = gt_meta(v, regions, subboxes)
        if meta and not matched:
            unmatched.append(v.name)
            meta = {}
        bb = v.region_box
        dims = [hi - lo for lo, hi in bb]
        gt = float(np.prod(dims))
        tot_gt += gt
        inst = meta.get("instances")
        tot_inst += inst or 0
        lab = v.label or (v.label_key or "").split("/")[-1]
        o.append(f"    {short(v.name, 28):<28}{short(lab, 30):<30}{'×'.join(str(d) for d in dims):>20}"
                 f"{h_vox(gt):>9}{(f'{100 * meta['fg']:.0f}%' if 'fg' in meta else '-'):>7}"
                 f"{(f'{inst:,}' if inst else '-'):>8}")
    o.append(f"    {'TOTAL':<28}{'':<30}{'':>20}{h_vox(tot_gt):>9}{'':>7}{tot_inst:>8,}")
    o.append("  fg / inst are measured values from corpus/gt_{regions,subboxes}.json, and are shown")
    o.append("  only where the measured box is the box this config scores.")
    if unmatched:
        o.append(f"  no measurement for this exact box: {', '.join(unmatched)}")
    o.append("")
    o.append("  region vs store, and whether the coarsest rung fits inside the box")
    o.append(f"    {'volume':<28}{'bbox / store':>13}{'phys extent (x,y,z)':>30}{'coarsest window':>17}")
    for v in vols:
        bb = v.region_box
        dims = [hi - lo for lo, hi in bb]
        frac = float(np.prod(dims)) / max(v.voxels, 1)
        phys = [d * s for d, s in zip(dims, v.voxel_xyz)]
        win = [p * r / s for p, r, s in zip(v.patch_xyz, v.coarsest, v.voxel_xyz)]
        fits = all(w <= d + 1e-6 for w, d in zip(win, dims))
        extent = " × ".join(h_nm(p) for p in phys)
        o.append(f"    {short(v.name, 28):<28}{100 * frac:>12.1f}%   {extent:>32}"
                 f"{('label_fill' if v.label_fill is not None else 'fits' if fits else 'DOES NOT FIT'):>17}")
    o.append("")
    o.append("  Score rung 0 only: a multi-scale eval returns one label per rung, and only the")
    o.append("  finest matches the stored GT. Coarser rungs are context. nERL and any")
    o.append("  extent-sensitive metric are comparable only across identical regions.")
    o.append("")
    return o


def sec_integrity(vols: list[Vol], check_paths: bool) -> list[str]:
    # Several checks below are statements about a volume RELATIVE TO A CONFIG: whether its
    # intensity window is missing for the normalisation this config would apply, whether the
    # coarsest rung fits. A census has neither ladder nor patch, so those questions do not
    # arise, and asking them would report several hundred volumes as defective for lacking a
    # window that nothing has asked them for.
    is_config = any(v.ladder for v in vols)
    o = [rule("INTEGRITY")]
    problems = []
    for v in vols:
        if check_paths and not v.exists:
            problems.append(f"  DANGLING PATH   {v.name}\n                  {v.path}")
        if v.exact_error:
            problems.append(f"  MIAO REFUSES IT {v.name}\n                  {v.exact_error}")
        if not v.measured:
            problems.append(f"  UNREADABLE      {v.name}  (no OME metadata at its path;"
                            " excluded from every statistic above)")
        if is_config and v.measured and v.window is None:
            problems.append(f"  NO WINDOW       {v.name}  ({v.dtype}; miao would divide by the dtype max)")
        if is_config and v.measured and v.n_channels != 1:
            problems.append(f"  MULTI-CHANNEL   {v.name}  (C={v.n_channels}; breaks default_collate when mixed)")
        if is_config and v.measured and v.shape_xyz and v.ladder and v.patch_xyz:
            span = [(hi - lo) for lo, hi in (v.bbox_xyz or [[0, s] for s in v.shape_xyz])]
            win = [p * r / s for p, r, s in zip(v.patch_xyz, v.coarsest, v.voxel_xyz)]
            if any(w > d + 1e-6 for w, d in zip(win, span)):
                problems.append(f"  WINDOW > EXTENT {v.name}  (coarsest rung needs "
                                f"{'×'.join(f'{w:.0f}' for w in win)} level-0 voxels, has "
                                f"{'×'.join(str(int(d)) for d in span)})")
    o.extend(problems if problems else ["  no problems found"])
    o.append("")
    return o


def as_json(path: Path, cfg: dict, vols: list[Vol]) -> dict:
    return {
        "config": str(path),
        "sha256_16": sha16(path),
        "globals": {k: v for k, v in cfg.items() if k != "volumes"},
        "n_volumes": len(vols),
        "level0_voxels": sum(v.voxels for v in vols),
        "volumes": [
            {
                "name": v.name, "path": v.path, "species": v.species, "modality": v.modality,
                "source": v.source, "voxels": v.voxels, "shape_xyz": v.shape_xyz,
                "voxel_nm_xyz": v.voxel_xyz, "dtype": v.dtype, "n_levels": v.n_levels,
                "ladder_nm_xyz": v.ladder, "ladder_overridden": v.ladder_overridden,
                "sampled_range_nm": v.sampled,
                "normalize_window": v.window, "normalize_clip": v.clip,
                "label_key": v.label_key, "bbox_xyz": v.bbox_xyz,
                "reachable_voxels": v.size, "weight": v.weight, "epoch_probability": v.prob,
                "read_voxels_per_sample": v.read_voxels, "levels_read": v.levels_used,
                "metadata_from": v.origin, "path_exists": v.exists, "labels": v.labels,
                "pyramid_measured": v.level_ratios is not None, "exact_error": v.exact_error,
            }
            for v in vols
        ],
    }


def is_census(path: Path) -> bool:
    """A census snapshot rather than a config: `corpus/census-20260901.csv`, or its bare name."""
    return path.suffix == ".csv" or path.name.startswith("census-")


def inventory(path: Path, args) -> dict:
    """Describe a whole census: every store under data/, including those no config can hold."""
    name = path.stem if path.suffix == ".csv" else path.name
    vols = build_from_census(name, not args.no_check_paths)

    lines = [rule(), f"{name}   COMPLETE INVENTORY of {len(vols)} stores under ../data", rule()]
    lines += [
        "  Every store the census recorded, with nothing excluded. This is deliberately not a",
        "  config: it includes volumes miao cannot open, because deciding whether to repair them",
        "  is the reason to look at an inventory at all. Sections that depend on a scale ladder",
        "  or a patch size are omitted, since a census has neither.",
        "",
    ]
    lines += sec_size(vols, None, args.top)
    lines += sec_usability(vols)
    lines += breakdown(vols, lambda v: v.species, "SPECIES")
    lines += breakdown(vols, lambda v: v.modality, "MODALITY")
    lines += breakdown(vols, lambda v: v.source, "SOURCE / LAB / PROJECT", top=args.top)
    lines += breakdown(vols, lambda v: v.parent, "DATASET (store parent)", top=args.top)
    lines += sec_labels(vols)
    lines += sec_integrity(vols, not args.no_check_paths)
    if not args.json:
        print("\n".join(lines))
    return as_json(path, {}, vols)


def describe(path: Path, args, regions, subboxes) -> dict:
    if is_census(path):
        return inventory(path, args)
    cfg = yaml.safe_load(path.read_text())
    vols = build(cfg, not args.no_check_paths)
    exact = exact_sizes(path, vols) if args.exact else False
    apply_weights(vols, cfg.get("size_weighting_exponent", 0.0))

    lines = sec_config(path, cfg, vols, exact)
    roots = {Path(v.path).parent.parent for v in vols}
    corpus = scan_corpus(roots.pop()) if (args.corpus and len(roots) == 1) else None
    lines += sec_size(vols, corpus, args.top)
    lines += breakdown(vols, lambda v: v.species, "SPECIES")
    lines += breakdown(vols, lambda v: v.modality, "MODALITY")
    lines += breakdown(vols, lambda v: v.source, "SOURCE / LAB / PROJECT", top=args.top)
    lines += breakdown(vols, lambda v: v.parent, "DATASET (store parent)", top=args.top)
    lines += sec_resolution(vols, cfg)
    lines += sec_sampled(vols, cfg, args.top)
    lines += sec_sampling(vols, cfg, args.top)
    lines += sec_storage(vols, cfg, args.top)
    if any(v.label_key for v in vols):
        lines += sec_labeled(vols, regions, subboxes)
    lines += sec_labels(vols)
    lines += sec_integrity(vols, not args.no_check_paths)
    if not args.json:
        print("\n".join(lines))
    return as_json(path, cfg, vols)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Print descriptive statistics for a miao data config.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("configs", nargs="+", type=Path)
    ap.add_argument("--top", type=int, default=10, help="rows in every truncated table (default 10)")
    ap.add_argument("--exact", action="store_true",
                    help="construct the volumes with miao for exact sizes; opens every store")
    ap.add_argument("--no-check-paths", action="store_true", help="skip the stat() of every store")
    ap.add_argument("--corpus", action="store_true",
                    help="also scan the whole data tree to report this config's share of it (~2 s)")
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON instead of a report")
    args = ap.parse_args()

    regions, subboxes = load_json(GT_REGIONS), load_json(GT_SUBBOXES)
    out = [describe(p, args, regions, subboxes) for p in args.configs]
    if args.json:
        json.dump(out if len(out) > 1 else out[0], sys.stdout, indent=2)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
