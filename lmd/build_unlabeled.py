#!/usr/bin/env python3
"""Turn an unlabeled recipe into a miao config.

The recipe says "this ladder, this patch, everything in this census above this floor" -- or,
with a `select:` block, the part of the census it names. Which volumes satisfy that, and what
per-volume ladder each needs, is the output of a search over the corpus -- not a template
substitution. Cheap gates come from the pinned census and touch no
store; every volume that survives them is then constructed in miao, and one that does not fit
gets the coarsest octave ladder that does.

One exclusion is a recipe choice rather than a fact about the corpus, and it defaults to the
permissive setting a recipe meant before the key existed:

  max_upsample           a per-axis cap on how far a volume is interpolated to reach the finest
                         rung. The ladder search only ever asks whether a volume is LARGE
                         enough, never whether it is FINE enough, so without the cap a 256 nm
                         blood-vessel EM volume enters an 8 nm config at 32x on every axis --
                         each 256^3 patch made from an 8^3 block of stored voxels.

A recipe with `resolution_range_nm: [lo, hi]` instead of a ladder reads each patch at one voxel
size drawn from the range. A volume that cannot supply the whole range gets it clipped: the fine
end rises to native voxel / max_upsample (`fine_end`), and the coarse end falls to the coarsest
voxel size at which it holds a patch (`lmd.probe.fit_range`). The clipped range is written as
the volume's own `resolution_sampling`, and a volume left with no range is dropped by name.

A store can also be held to the part of it that is tissue. corpus/tissue_boxes.yaml boxes the
stores whose array is mostly not -- an oval lobe in a rectangular mosaic, a worm in its embedding
resin -- and such a volume is sampled, held to the size floor, and weighted (by miao) inside its
box alone. Like a window, the box is a fact about the store, so every recipe gets it. A volume
with several boxes becomes one config entry per box, `<name>_box<k>`, each fitted like a volume of
its own and given a `weight` that makes the boxes together count as one volume (`box_weights`).

A recipe with `external: true` also takes the volumes outside data/: the rows of the pinned
census that corpus/external.yaml lists (whole volumes in other labs' folders, as N5, precomputed
or zarr). They pass the same gates as a store. A store of data/ that is a crop of an external volume
the config holds (the entry's `covers:`) is left out, so its tissue is not drawn twice; so is
another external volume that is such a crop.

Nothing here reads a labeled recipe: an unlabeled config may contain volumes a labeled one names.
`python overlap.py PRETRAIN EVAL` reports what two configs share.

Rejections are reported by cause. The mechanical, high-cardinality ones (below the size floor,
multi-channel) are counted; the ones a human might want to argue with are named, because the
header is usually the fastest answer to "why isn't volume X in here?".
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from . import header as hdr
from .corpus import (EXTERNAL, TISSUE_BOXES, Census, Quarantined, load_external, load_quarantine,
                     load_tissue_boxes, load_windows)
from .probe import fit_ladder, fit_range, miao_version, probe, require_normalize_clip
from .recipe import SELECT_KEYS, sampling_spec

REPO = Path(__file__).resolve().parents[1]
BUILDER = Path(__file__).resolve()

# Causes listed volume-by-volume in the header. The rest are counted: nobody needs 400 lines
# telling them their crop is under a size floor that the recipe states plainly.
NAMED_CAUSES = ("quarantined", "unreadable", "axes", "too coarse", "no feasible ladder",
                "no feasible range", "no intensity window", "not listed")


def voxel_xyz(store) -> list[float] | None:
    """Native level-0 voxel size in nm per x, y, z, from the census row (outer transform applied).

    The census records voxel sizes in the store's own axis order, and roughly half the corpus is
    stored zyx, so this is a permutation rather than a relabelling.
    """
    order = store.spatial_axes or ""
    out = []
    for axis in "xyz":
        try:
            v = store.voxel_nm[order.index(axis)]
        except (ValueError, IndexError):
            return None
        if v is None:
            return None
        out.append(float(v))
    return out


def too_coarse(store, finest_rung_xyz, cap) -> str | None:
    """Why this volume exceeds the recipe's resolution cap, or None if it does not.

    The factor is native voxel / finest rung on each axis: above 1 the volume is upsampled, i.e.
    miao interpolates detail that was never acquired. It is judged on the ladder the volume
    actually receives. The search only ever shifts a ladder finer, so a volume that fails on the
    recipe's own ladder can never pass and need not be opened, while one that passes there can
    still fail after an override -- which is how a 0.14 G 8x8x50 nm volume came to be upsampled
    10x in a config whose recipe says 8 nm.
    """
    vox = voxel_xyz(store)
    if vox is None:
        return None
    worst = None
    for axis, v, r, c in zip("xyz", vox, finest_rung_xyz, cap):
        f = v / float(r)
        if f > c and (worst is None or f / c > worst[0]):
            worst = (f / c, axis, v, float(r), f, c)
    if worst is None:
        return None
    _, axis, v, r, f, c = worst
    return f"{v:g} nm {axis} vs {r:g} nm rung = {f:.1f}x (cap {c:g}x)"


def fine_end(store, lo: float, hi: float, cap) -> float:
    """Fine end of a volume's resolution range: the recipe's `lo`, raised until no axis is
    upsampled past the cap (native voxel / voxel size <= cap on every axis).

    Rounded up at 1e-6 nm, so a written range never breaks the cap by a rounding error. The
    volume has passed `too_coarse` at `hi`, so the result never exceeds `hi`.
    """
    vox = voxel_xyz(store)
    if cap is None or vox is None:
        return float(lo)
    need = max(v / c for v, c in zip(vox, cap))
    return min(float(hi), max(float(lo), math.ceil(round(need * 1e6, 3)) / 1e6))


def tissue_region(store, box: dict, spatial_order: str) -> tuple[list, int, np.ndarray | None]:
    """A store's corpus/tissue_boxes.yaml box as miao's `bounding_box`, its voxels and extent.

    The box is written in `spatial_order`, the config's own axis order from its output_axes,
    because miao reads a bounding_box in that order. The count is in level-0 voxels and the
    extent in nm (x, y, z), so the size floor and the ladder search judge the box, not the store.
    A box that leaves the store is refused: the registry is keyed by name, and a store re-exported
    at a smaller shape under the same name would otherwise be sampled outside its array.
    """
    shape = dict(zip(store.spatial_axes or "", store.shape))
    outside = [f"{a} {list(box[a])} in {shape.get(a)}" for a in "xyz"
               if a not in shape or box[a][1] > shape[a]]
    if outside:
        raise SystemExit(f"corpus/tissue_boxes.yaml: the box of {store.name} leaves the store "
                         f"({'; '.join(outside)} voxels, per the pinned census). Fix the entry.")
    sides = np.array([box[a][1] - box[a][0] for a in "xyz"], float)
    voxel = voxel_xyz(store)
    extent = None if voxel is None else sides * np.array(voxel)
    return [list(box[a]) for a in spatial_order], int(np.prod(sides)), extent


def box_weights(voxels: list[int], exponent: float) -> list[float]:
    """miao `weight` of each box of a volume held to several, so that together they are drawn as
    often as one volume of their total size, and each in proportion to its own.

    miao draws a config entry with probability proportional to weight * size ** exponent, and
    every box is an entry. Left at weight 1, k equal boxes would be drawn k ** (1 - exponent)
    times as often as the same tissue in one box (2.6 times for 5 boxes at 0.4). With
    weight_i = (v_i / total) ** (1 - exponent), box i gets v_i * total ** (exponent - 1): the
    boxes add up to total ** exponent, the weight of one volume, shared by size. Sizes are taken
    in level-0 voxels, which is what miao measures up to the level a box is read at.
    """
    total = float(sum(voxels))
    return [round((v / total) ** (1.0 - exponent), 6) for v in voxels]


def build(recipe, census: Census) -> tuple[str, dict]:
    if not recipe.normalize_clip:
        require_normalize_clip()
    windows = load_windows(recipe.windows_path)
    boxes = load_tissue_boxes()
    quarantine = load_quarantine()
    # A recipe that does not ask for them never sees the external volumes: it reads the census as
    # one taken before they existed, row for row.
    stores = census.stores if recipe.external else census.lmd_stores
    external = load_external() if recipe.external else {}
    if recipe.external and not census.external_stores:
        raise SystemExit(
            f"{recipe.path.name} sets `external: true`, but {census.name} holds no external "
            "volume: it was taken before corpus/external.yaml had entries. Take a new census "
            "(python measure.py --census) and bump `corpus:` in the recipe.")
    globals_ = recipe.globals()
    spatial_order = "".join(a for a in recipe.output_axes if a in "xyz")

    # `resolutions` (a range's `resolution_sampling`) is the only global the per-volume search
    # varies; the rest stay fixed, and size_weighting_exponent is a sampling knob that must not
    # perturb a construction probe.
    probe_globals = {k: v for k, v in globals_.items() if k != "size_weighting_exponent"}
    cap = recipe.max_upsample
    sampling = recipe.samples_resolution
    if sampling:
        lo, hi = recipe.resolution_range_nm
        # A volume that breaks the cap at the coarse end breaks it everywhere in the range.
        judged_first = [hi] * 3
    else:
        n_rungs = len(recipe.ladder_nm)
        limit = float(max(recipe.ladder_nm))
        judged_first = recipe.resolutions()[0]

    # A recipe pins its census, so a select: value that matches nothing there can never match
    # anything for this recipe. Refuse now, before a single store is opened, rather than write
    # a config that is silently smaller -- or silently not narrowed -- than the recipe reads.
    select = recipe.select
    if select is not None:
        problems = select.check(s.name for s in stores)
        if problems:
            raise SystemExit(
                f"the select: block of {recipe.path.name} cannot be satisfied by "
                f"{census.name}:\n" + "\n".join(f"    {p}" for p in problems) + "\n\n"
                "A recipe pins its census, so a value that matches nothing there can never "
                "match anything for this recipe: fix the spelling, or drop the value. "
                f"`python describe.py corpus/{census.name}.csv` lists the modality, species "
                "and source tokens present.")

    kept: list[dict] = []
    owner: dict[str, str] = {}                    # config entry name -> the name of its store
    dropped: list[tuple[str, str, str]] = []      # (name, cause, detail)
    overridden: list[tuple[str, float]] = []      # (name, coarsest rung nm)
    clipped: list[tuple[str, float, float]] = []  # (name, fine end nm, coarse end nm)
    unwindowed: list[tuple[str, str]] = []
    box_share: dict[str, float] = {}              # name -> share of the store its tissue box keeps
    held_external: list[str] = []                 # external volumes this config holds

    def fit(store, vol: dict, extent):
        """Give one config entry the ladder or range it can hold, as `vol`'s own keys. Returns the
        probe of what it ends up with, or None when it is dropped (and recorded as such)."""
        entry = vol["name"]
        res = probe(vol, probe_globals)
        seed = (None if extent is None else
                float(extent.min()) / recipe.patch / recipe.search_margin)
        if sampling:
            fine, coarse = fine_end(store, lo, hi, cap), hi
            if not res.ok:
                coarse, res = fit_range(vol, probe_globals, fine, hi, seed=seed,
                                        margin=recipe.search_margin)
                if coarse is None:
                    dropped.append((entry, "no feasible range",
                                    f"holds no {recipe.patch}^3 patch at {fine:g} nm: {res.error}"))
                    return None
            if (fine, coarse) != (lo, hi):
                vol["resolution_sampling"] = sampling_spec(fine, coarse)
                res = probe(vol, probe_globals)
                if not res.ok:
                    raise RuntimeError(f"{entry} holds a patch at {coarse:g} nm, but its clipped "
                                       f"range [{fine:g}, {coarse:g}] does not construct: "
                                       f"{res.error}")
                clipped.append((entry, fine, coarse))
        elif not res.ok:
            ladder, res = fit_ladder(vol, probe_globals, n_rungs, limit, seed=seed,
                                     margin=recipe.search_margin)
            if ladder is None:
                dropped.append((entry, "no feasible ladder", res.error))
                return None
            if cap is not None:
                # Again on the ladder it was actually given: the override made the finest rung
                # finer, so the same native voxel is now upsampled further.
                detail = too_coarse(store, ladder[0], cap)
                if detail:
                    dropped.append((entry, "too coarse",
                                    f"{detail}, after its ladder was shifted finer to fit"))
                    return None
            vol["resolutions"] = ladder
            overridden.append((entry, float(ladder[-1][0])))
        return res

    # The external volumes first: an LMD store that is a crop of one this config holds is left
    # out, which can be decided only once the external volumes have been.
    order = [s for s in stores if s.external] + [s for s in stores if not s.external]
    for i, store in enumerate(order, 1):
        name = store.name
        if i % 50 == 0:
            print(f"  [{i}/{len(order)}] {len(kept)} kept", flush=True)
        if select is not None and not select.matches(name):
            dropped.append((name, "not selected", "outside the recipe's select: block"))
            continue
        if store.external:
            listed = external.get(name)
            if listed is None:
                # The file is the list of what may be used: an entry taken out of it leaves the
                # configs at the next build, without waiting for a census.
                dropped.append((name, "not listed", "no longer in corpus/external.yaml"))
                continue
            if listed.path != store.path:
                raise SystemExit(
                    f"corpus/external.yaml gives {name} the path {listed.path}, and "
                    f"{census.name} recorded it at {store.path}. The census pins what a volume "
                    "holds, so a volume that moved needs a new one (python measure.py --census).")
        # A crop of a volume this config holds is left out, whether it is a store of data/ or
        # itself a volume outside it (which the file lists after the volume it was cut from).
        by = next((e for e in held_external if external[e].covers_store(name)), None)
        if by is not None:
            dropped.append((name, "covered", by))
            continue
        if not store.readable:
            dropped.append((name, "unreadable", store.error))
            continue
        q = next((e for e in quarantine if e.hits(name)), None)
        if q is not None:
            dropped.append((name, "quarantined", f"{q.match} since {q.since}"))
            continue
        if store.n_channels != 1:
            # A non-singleton C returns (L, C, ...) where every other volume returns (L, 1, ...),
            # and any batch mixing them dies in default_collate -- at a random early training
            # step, pointing at the collate function rather than at the config.
            dropped.append((name, "multi-channel", f"C={store.n_channels}"))
            continue
        if "t" in store.axes:
            # miao's SPATIAL_CHARS is set("xyzt"), so ANY time axis -- singleton or not -- is
            # taken for a fourth spatial axis and compute_permutation then refuses it against
            # an xyz output_axes. This cannot be caught by looking at the OME axis *types*,
            # which correctly report t as time and xyz as space: the store looks fine and miao
            # still will not open it. Nothing in a config can override it (VolumeConfig has no
            # axes field), so it is a data-side fix -- drop the t axis from the OME metadata.
            dropped.append((name, "time axis", f"axes {store.axes!r}"))
            continue
        if set(store.spatial_axes) != set("xyz"):
            # miao's SPATIAL_CHARS is set("xyzt"), so a singleton OME time axis is treated as a
            # fourth spatial axis and compute_permutation then refuses it against an xyz
            # output_axes. Nothing in a config can override this: VolumeConfig has no axes
            # field. It is a data-side fix -- drop the length-1 t axis from the OME metadata.
            dropped.append((name, "axes", f"{store.spatial_axes!r}, not xyz"))
            continue
        # What of the store is sampled: all of it, its tissue box, or each of its tissue boxes --
        # (entry name, miao bounding_box, level-0 voxels, extent in nm).
        listed_boxes = boxes.get(name)
        if listed_boxes is None:
            regions = [(name, None, store.voxels, store.extent_nm())]
        elif len(listed_boxes) == 1:
            regions = [(name, *tissue_region(store, listed_boxes[0], spatial_order))]
        else:
            regions = [(f"{name}_box{k}", *tissue_region(store, b, spatial_order))
                       for k, b in enumerate(listed_boxes, 1)]
        voxels = sum(r[2] for r in regions)
        if recipe.has_size_floor and voxels < recipe.min_voxels:
            where = ("" if listed_boxes is None else
                     " in its tissue box" if len(listed_boxes) == 1 else " in its tissue boxes")
            dropped.append((name, "below floor", f"{voxels / 1e9:.3f} G voxels{where}"))
            continue
        if cap is not None:
            # On the recipe's own ladder first: a volume that is too coarse here is too coarse
            # on every ladder the search could give it, so there is nothing to open.
            detail = too_coarse(store, judged_first, cap)
            if detail:
                dropped.append((name, "too coarse",
                                f"{detail}, even at the range's coarse end" if sampling else detail))
                continue

        entries: list[tuple[dict, int]] = []      # (config entry, its level-0 voxels)
        for entry, bbox, region_voxels, extent in regions:
            vol = store.stub()
            vol["name"] = entry
            if bbox is not None:
                vol["bounding_box"] = bbox
            res = fit(store, vol, extent)
            if res is None:
                continue
            if bbox is not None:
                box_share[entry] = region_voxels / store.voxels if store.voxels else 1.0
            if name in windows:
                vol.update(windows[name])
                if not recipe.normalize_clip:
                    # Written only beside a window: miao refuses the key on a volume without one.
                    vol["normalize_clip"] = False
            elif res.dtype is not None and (name, res.dtype) not in unwindowed:
                unwindowed.append((name, res.dtype))
            entries.append((vol, region_voxels))
        if len(entries) > 1:
            weights = box_weights([v for _, v in entries], recipe.size_weighting_exponent)
            for (vol, _), w in zip(entries, weights):
                vol["weight"] = w
        for vol, _ in entries:
            owner[vol["name"]] = name
            kept.append(vol)
        if store.external and entries and name in windows:
            held_external.append(name)

    # Back into the census's order: the stores of data/, then the external volumes.
    rank = {s.name: i for i, s in enumerate(stores)}
    kept.sort(key=lambda v: rank[owner[v["name"]]])

    if unwindowed and recipe.on_missing_window == "drop":
        names = {n for n, _ in unwindowed}
        kept = [v for v in kept if owner[v["name"]] not in names]
        overridden = [(n, r) for n, r in overridden if owner.get(n, n) not in names]
        clipped = [c for c in clipped if owner.get(c[0], c[0]) not in names]
        for n, d in unwindowed:
            dropped.append((n, "no intensity window", f"{d}, on_missing_window: drop"))
    elif unwindowed:
        shown = "\n".join(f"    {n}  ({d})" for n, d in unwindowed[:10])
        more = (f"\n    ... and {len(unwindowed) - 10} more"
                if len(unwindowed) > 10 else "")
        raise SystemExit(
            f"{len(unwindowed)} volume(s) have no entry in "
            f"{recipe.windows_path.relative_to(REPO)}:\n{shown}{more}\n\n"
            "miao would normalize these by dividing by the dtype maximum, which is right only for "
            "a volume that fills its container: a 16-bit one holding ~9-13 bits of signal loses "
            "~100x of contrast, a uint8 one using a narrow band of grey levels several-fold, and "
            "a float volume is not scaled at all.\n\n"
            "Either derive the windows (a long job — an exact histogram per volume):\n"
            "    bsub -P miaai -n 12 -o windows.log 'jobs/measure.sh --windows --workers 12'\n"
            "or set `on_missing_window: drop` in the recipe to build from the windowed subset "
            "for now.")

    # The entries that come from outside data/, by the external volume each belongs to.
    outside: dict[str, int] = {}
    for v in kept:
        if owner[v["name"]] in external:
            outside[owner[v["name"]]] = outside.get(owner[v["name"]], 0) + 1
    text = _emit(recipe, census, kept, dropped, overridden, clipped, quarantine, box_share,
                 n_stores=len(stores), outside=outside)
    return text, {"kept": len(kept), "dropped": dropped, "overridden": len(overridden),
                  "clipped": len(clipped),
                  "windowed": sum(1 for v in kept if "normalize_min" in v),
                  "boxed": sum(1 for v in kept if "bounding_box" in v),
                  "external": sum(outside.values()),
                  "covered": sum(1 for _, c, _ in dropped if c == "covered"),
                  "not_selected": sum(1 for _, c, _ in dropped if c == "not selected"),
                  "too_coarse": sum(1 for _, c, _ in dropped if c == "too coarse")}


def _emit(recipe, census, kept, dropped, overridden, clipped, quarantine, box_share, *,
          n_stores: int, outside: dict[str, int]) -> str:
    by_cause: dict[str, list[tuple[str, str]]] = {}
    for name, cause, detail in dropped:
        by_cause.setdefault(cause, []).append((name, detail))
    held = [v["name"] for v in kept if "bounding_box" in v]

    inputs = [recipe.windows_path, REPO / "corpus" / "quarantine.yaml", TISSUE_BOXES]
    lines = hdr.provenance(recipe, census, miao_version(), BUILDER,
                           extra_inputs=inputs + ([EXTERNAL] if recipe.external else []),
                           n_external=len(census.external_stores) if recipe.external else 0)
    no_floor = ("every selected volume was considered regardless of size."
                if recipe.select is not None else "every volume in the census was considered.")

    # A `drop` build is the one case where a rebuild can change this file without anyone
    # editing a recipe. A window registry is append-only, not a dated pin like
    # the census, so deriving the missing windows later makes the same recipe produce a larger
    # config under the same name. Under the default `refuse` this cannot happen: a successful
    # build implies every qualifying volume already had a window, so later additions cannot
    # add volumes. Say so loudly rather than leave it implied.
    no_window = [n for n, cause, _ in dropped if cause == "no intensity window"]
    if no_window:
        lines += [
            "#",
            "# " + "=" * 74,
            f"# PROVISIONAL: {len(no_window)} volume(s) dropped for having no intensity window,",
            "# because this recipe sets `on_missing_window: drop`. This file is NOT reproducible:",
            "# deriving those windows (python measure.py --windows) and rebuilding produces a",
            "# LARGER config under this same name. Do not train a comparison arm against it",
            "# without pinning its sha256. Switch to `on_missing_window: refuse` once the",
            "# registry is complete.",
            "# " + "=" * 74,
        ]
    n_coarse = len(by_cause.get("too coarse", []))
    finest = "fine end of its range" if recipe.samples_resolution else "finest rung"
    if recipe.max_upsample is None:
        cap_line = ("# resolution cap none — a volume may be upsampled without limit to reach "
                    f"the {finest}.")
    else:
        cap_str = "x".join(f"{c:g}" for c in recipe.max_upsample)
        cap_line = (f"# resolution cap max_upsample {cap_str} (x, y, z): native voxel / {finest} "
                    f"may not exceed this; {n_coarse} volume(s) dropped as \"too coarse\", "
                    "named below.")
    if recipe.samples_resolution:
        lo, hi = recipe.resolution_range_nm
        resolution_lines = [
            f"# resolution    one isotropic voxel size per patch, log-uniform in [{lo:g}, {hi:g}] nm"
            " (`resolution_sampling`).",
            "#               A volume that cannot supply the whole range has it clipped and "
            "written per volume:",
            "#               the fine end rises to native voxel / max_upsample, the coarse end "
            "falls to the coarsest",
            f"#               voxel size at which it holds a {recipe.patch}^3 patch.",
        ]
        override = f"{len(clipped)} with a clipped range (per-volume `resolution_sampling`)"
    else:
        resolution_lines = []
        override = f"{len(overridden)} with a per-volume `resolutions` override"
    lines += [
        "#",
        f"# {len(kept)} volumes: {override}, "
        f"{sum(1 for v in kept if 'normalize_min' in v)} with an intensity window, "
        f"{len(held)} held to a tissue box.",
        f"# {len(dropped)} of {n_stores} censused stores were dropped.",
        (f"# size floor    none — {no_floor}"
         if not recipe.has_size_floor else
         f"# size floor    {recipe.min_voxels:,} level-0 spatial voxels "
         f"({recipe.min_voxels / 1e9:g} G)"),
        *resolution_lines,
        cap_line,
        f"# window        {recipe.window_text}; from {recipe.windows_path.relative_to(REPO)}",
        "#",
        "# `python describe.py <this file>` reports what the surviving set adds up to: size "
        "distribution,",
        "# species / modality mix, sampling concentration, and bytes read per epoch.",
    ]

    if recipe.select is not None:
        n_out = sum(1 for _, c, _ in dropped if c == "not selected")
        lines += ["#", "# selection    this recipe draws from PART of the census:"]
        for key in SELECT_KEYS:
            vals = getattr(recipe.select, key)
            if vals:
                lines.append(f"#   {key:12s} {', '.join(vals)}")
        lines += [
            f"#              {n_stores - n_out} of {n_stores} censused "
            f"stores match; the other {n_out} are dropped as \"not selected\".",
            "#              modality / species / source are the first three tokens of the "
            "parent name.",
            "#              A selection is this recipe's choice of data, not a judgement about "
            "the data:",
            "#              a store no recipe should use belongs in corpus/quarantine.yaml.",
        ]

    if recipe.external:
        several = sum(1 for n in outside.values() if n > 1)
        lines += [
            "#",
            f"# external      {sum(outside.values())} of the {len(kept)} entries are outside data/: "
            f"{len(outside)} volume(s) of corpus/external.yaml,",
            f"#               {several} of them as several tissue boxes, one entry per box "
            "(`<name>_box<k>`), with a `weight`",
            "#               that makes its boxes together count as one volume of their total "
            "size.",
        ]
        covered = by_cause.get("covered", [])
        if covered:
            by_volume: dict[str, int] = {}
            for _, vol in covered:
                by_volume[vol] = by_volume.get(vol, 0) + 1
            outside_names = {s.name for s in census.external_stores}
            n_out = sum(1 for name, _ in covered if name in outside_names)
            what = (f"{len(covered)} store(s) of data/ are" if not n_out else
                    f"{len(covered) - n_out} store(s) of data/ and {n_out} volume(s) outside it are")
            lines += [
                "#",
                f"# {what} left out as \"covered\": each is a crop of "
                "an external volume this",
                "# config holds (`covers:` in corpus/external.yaml), so its tissue would be drawn "
                "twice. Stores per volume:",
            ]
            lines += [f"#   {n:4d}  {vol[:80]}" for vol, n in sorted(by_volume.items())]

    if quarantine:
        lines += ["#", "# Quarantined by corpus/quarantine.yaml:"]
        for q in quarantine:
            n = sum(1 for _, c, d in dropped if c == "quarantined" and d.startswith(q.match))
            tag = ("PERMANENT — never lifted" if q.permanent
                   else f"paused since {q.since}; ask {q.ask}")
            lines.append(f"#   {q.match}  ({n} volumes, {tag})")
            lines += [f"#     {ln}" for ln in hdr.wrap(q.reason, 88)]

    if held:
        lines += ["#", f"# {len(held)} volume(s) held to a box by corpus/tissue_boxes.yaml, where "
                       "the rest of the store is not tissue:",
                  "# sampled, sized and weighted inside it. Share of the store each box keeps:"]
        for name in sorted(held, key=lambda n: box_share[n]):
            lines.append(f"#   {100 * box_share[name]:5.1f}%  {name[:78]}")

    if overridden:
        coarse = sorted(r for _, r in overridden)
        med = coarse[len(coarse) // 2]
        lines += [
            "#",
            f"# {len(overridden)} volume(s) are too small to hold a {recipe.patch}-voxel patch "
            f"at {max(recipe.ladder_nm):g} nm",
            f"# and were given a finer ladder (median coarsest rung {med:g} nm). Named below.",
        ]
    if clipped:
        lo, hi = recipe.resolution_range_nm
        at_fine = sum(1 for _, f, c in clipped if f > lo and c == hi)
        at_coarse = sum(1 for _, f, c in clipped if f == lo and c < hi)
        lines += [
            "#",
            f"# {len(clipped)} volume(s) cannot supply the whole [{lo:g}, {hi:g}] nm range and "
            "read a clipped one:",
            f"#   {at_fine} at the fine end only (native voxel / max_upsample is coarser than "
            f"{lo:g} nm),",
            f"#   {at_coarse} at the coarse end only (too small to hold a {recipe.patch}^3 patch "
            f"at {hi:g} nm),",
            f"#   {len(clipped) - at_fine - at_coarse} at both. Named below.",
        ]

    lines += ["#", "# Dropped, by cause:"]
    for cause in sorted(by_cause, key=lambda c: -len(by_cause[c])):
        entries = by_cause[cause]
        lines.append(f"#   {cause:20s} {len(entries):4d}")
    lines += ["#",
              "# Counted-only causes are mechanical and stated in the recipe. These are named:"]
    for cause in NAMED_CAUSES:
        for name, detail in by_cause.get(cause, []):
            lines.append(f"#   {cause:20s} {name[:60]:62s} {detail[:60]}")

    if overridden:
        lines += ["#", "# Ladder overrides (coarsest rung, nm):"]
        for name, r in sorted(overridden, key=lambda x: x[1]):
            lines.append(f"#   {r:9.4g}  {name[:78]}")
    if clipped:
        lines += ["#", "# Clipped ranges (nm, fine end to coarse end):"]
        for name, f, c in sorted(clipped, key=lambda x: (x[2] / x[1], x[0])):
            lines.append(f"#   {f:7.4g} - {c:<7.4g}  {name[:76]}")

    body = (
        "\n".join(lines) + "\n\n"
        + hdr.RULE + "\n"
        + "# Global settings — apply to every volume unless overridden per volume below.\n"
        + hdr.RULE + "\n"
        + yaml.safe_dump(recipe.globals(), sort_keys=False, default_flow_style=False)
        + "\n" + hdr.RULE + "\n"
        + f"# Volumes ({len(kept)}). Per-volume keys override the globals above.\n"
        + hdr.RULE + "\n"
        + yaml.safe_dump({"volumes": kept}, sort_keys=False, default_flow_style=False)
    )
    return body
