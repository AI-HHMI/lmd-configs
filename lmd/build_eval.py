#!/usr/bin/env python3
"""Turn an eval recipe into a miao config.

An eval recipe *enumerates* its volumes rather than selecting them. Enumeration is not what
holds the set fixed -- `corpus:` pins a dated census for pretraining and eval recipes alike, and
neither kind changes until somebody edits a committed input. A set that moved under you would
invalidate every comparison against every previously scored model, and that is as true of a
training set as of an eval set.

Enumeration is here for a different reason: an eval set is a curated judgement about which
annotated volumes are worth scoring, and no rule expresses it. A pretraining set is defined by a
property, so it is selected by rule instead.

Enumerated does not mean unchecked. Every named volume still has to clear four gates, and each
one exists because a plausible-looking candidate failed it:

  measured region   several volumes annotate an offset sub-box. LICONN DG and hippocampus have
                    0.0% GT foreground in their own central 256^3 block, so a config naming
                    them without a `bounding_box` would score unannotated space as background
                    and return a number that means nothing.
  density           an eval region that is mostly unannotated cannot be scored without a
                    validity mask, and nothing in this corpus ships one.
  delivered ids     a box can be well formed and dense while miao still returns one instance
                    per patch -- see lmd.probe.probe.
  budget            whole-cube affinity prediction runs ~1-2 h per 12 G voxels on one H100.

`min_distinct_labels` is optional in the recipe: omit it and the delivered-id gate is skipped, which
is what a semantic-segmentation eval wants.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import yaml

from . import header as hdr
from .corpus import Census, load_quarantine, load_windows
from .gt import key as gt_key
from .probe import fit_ladder, miao_version, probe

REPO = Path(__file__).resolve().parents[1]
BUILDER = Path(__file__).resolve()
REGIONS = REPO / "corpus" / "gt_regions.json"
SUBBOXES = REPO / "corpus" / "gt_subboxes.json"


def crop_floor(store, patch: int, coarsest_nm: float, margin: float) -> list[int]:
    """Smallest crop, per xyz axis in voxels, that still holds a patch at the recipe's ladder.

    A crop is specified in voxels but what constrains the ladder is physical extent, and voxel
    sizes across this set run from 4 nm to 40 nm. A 512-voxel crop is 4096 nm of hemibrain and
    2048 nm of CREMI, and the latter is below the 2560 nm a 256-voxel patch needs at the 8 nm
    rung -- so cropping alone silently pushed three CREMI volumes onto a 6.4 nm ladder. That
    would have made a fast eval resample volumes the full eval does not, which is precisely the
    difference it must not introduce.
    """
    need_nm = patch * coarsest_nm * margin
    order = store.spatial_axes or "xyz"
    out = []
    for axis in "xyz":
        try:
            vox = float(store.voxel_nm[order.index(axis)] or 0.0)
        except (ValueError, IndexError):
            vox = 0.0
        out.append(int(np.ceil(need_nm / vox)) if vox > 0 else 0)
    return out


def crop_bbox(bbox: list[list[int]], edge: list[int],
              floor: list[int] | None = None) -> list[list[int]]:
    """A centred box of at most `edge` inside a measured bounding box.

    Crops the MEASURED REGION rather than the store. That distinction is the whole point: a
    centred sub-box of the store misses the annotation entirely on the volumes whose GT sits in
    an offset corner, and two entries here have 0% ground truth in their own central block. The
    recipe's `region:` field does centre on the store, correctly, because it exists for volumes
    whose GT spans everything and which are simply too large to score whole.

    An axis shorter than the requested edge is left alone rather than padded, so a thin volume
    keeps all of the tissue it has.
    """
    floor = floor or [0, 0, 0]
    out = []
    for (lo, hi), e, f in zip(bbox, edge, floor):
        e = max(e, f)                     # never crop below what the ladder needs
        span = hi - lo
        if span <= e:
            out.append([lo, hi])
            continue
        centre = (lo + hi) // 2
        start = max(lo, centre - e // 2)
        out.append([start, start + e])
    return out


def _measurements() -> tuple[dict, dict]:
    regions = json.loads(REGIONS.read_text()) if REGIONS.is_file() else {}
    subboxes = json.loads(SUBBOXES.read_text()) if SUBBOXES.is_file() else {}
    return regions, subboxes


def build(recipe, census: Census, *, all_recipes=None) -> tuple[str, dict]:
    regions, subboxes = _measurements()
    windows = load_windows()
    quarantine = load_quarantine()
    by_name = census.by_name()
    globals_ = recipe.globals()
    gates = recipe.gates
    n_rungs = len(recipe.ladder_nm)
    limit = float(max(recipe.ladder_nm))

    kept: list[dict] = []
    skipped: list[tuple[str, str]] = []
    overridden: list[tuple[str, list[float]]] = []
    notes: dict[str, tuple] = {}
    total_g = 0.0

    for i, ev in enumerate(recipe.volumes, 1):
        print(f"  [{i}/{len(recipe.volumes)}] {ev.name}", flush=True)
        table = subboxes if ev.is_subbox else regions
        which = "subboxes" if ev.is_subbox else "regions"
        rec = table.get(gt_key(ev.store, ev.label))
        if rec is None:
            skipped.append((ev.name, f"not measured yet — no entry in corpus/gt_{which}.json. "
                                     f"Run: python measure.py --gt"))
            continue
        store = by_name.get(ev.store)
        if store is None:
            skipped.append((ev.name, f"{ev.store!r} is not in census {census.name}"))
            continue
        q = next((e for e in quarantine if e.hits(ev.store)), None)
        if q is not None:
            skipped.append((ev.name, f"quarantined by {q.match!r} since {q.since} (ask {q.ask})"))
            continue
        if rec["gvox"] < gates.min_region_gvox:
            skipped.append((ev.name, f"annotated region is only {rec['gvox']:.3f} G level-0 "
                                     f"voxels (gate {gates.min_region_gvox:g} G)"))
            continue
        if rec["fg"] < gates.min_gt_density:
            skipped.append((ev.name, f"GT only {100 * rec['fg']:.1f}% dense inside the region "
                                     f"(gate {100 * gates.min_gt_density:.0f}%)"))
            continue
        # Budget is checked before the ladder is known, so this bounds the emitted size using
        # the recipe's own ladder. A volume whose ladder is later shifted finer gets a smaller
        # floor and so a smaller box, never a larger one, which keeps this an upper bound.
        emitted_g = (rec["gvox"] if recipe.crop_regions_to is None else
                     float(np.prod([hi - lo for lo, hi in crop_bbox(
                         rec["bbox_xyz"], recipe.crop_regions_to,
                         crop_floor(store, recipe.patch, limit, recipe.search_margin))])) / 1e9)
        if total_g + emitted_g > gates.budget_gvox:
            skipped.append((ev.name, f"{emitted_g:.1f} G voxels would exceed the "
                                     f"{gates.budget_gvox:.0f} G budget"))
            continue

        vol = store.stub()
        vol["name"] = ev.name                       # short, stable name; miao keys on it
        vol["label_key"] = f"labels/{rec['label']}"
        vol["bounding_box"] = rec["bbox_xyz"]
        if ev.store in windows:
            vol.update(windows[ev.store])

        # The ladder is decided on the FULL measured region, exactly as an uncropped eval
        # decides it, and only then is the region cropped. Doing it the other way round lets a
        # crop change which ladder a volume gets -- cropping CREMI to 512 voxels of 4 nm data
        # leaves 2048 nm, under the 2560 nm a 256 patch needs at 8 nm, and the search rescues it
        # onto a 6.4 nm ladder. A cropped eval exists to reproduce the ranking of the full one,
        # so it must not resample volumes the full one does not.
        res = probe(vol, globals_)
        if not res.ok:
            ladder, res = fit_ladder(vol, globals_, n_rungs, limit,
                                     margin=recipe.search_margin)
            if ladder is None:
                skipped.append((ev.name, res.error))
                continue
            vol["resolutions"] = ladder
            overridden.append((ev.name, [r[0] for r in ladder]))

        bbox = rec["bbox_xyz"]
        if recipe.crop_regions_to is not None:
            settled = vol.get("resolutions") or recipe.resolutions()
            floor = crop_floor(store, recipe.patch, float(max(settled[-1])),
                               recipe.search_margin)
            bbox = crop_bbox(bbox, recipe.crop_regions_to, floor)
            vol["bounding_box"] = bbox
        gvox = float(np.prod([hi - lo for lo, hi in bbox])) / 1e9

        # Patches are drawn once, on the settled ladder: this is the expensive read, and the
        # delivered-id count is only meaningful for the ladder actually emitted.
        res = probe(vol, globals_, patch_probes=gates.patch_probes)
        if not res.ok:
            skipped.append((ev.name, res.error))
            continue
        if res.dtype is not None and res.dtype != "uint8" and ev.store not in windows:
            skipped.append((ev.name, f"{res.dtype} with no intensity window; "
                                     "run `python measure.py --windows`"))
            continue
        if gates.min_distinct_labels is not None and res.delivered < gates.min_distinct_labels:
            skipped.append((ev.name,
                            f"miao delivers a median of {res.delivered} instance(s) per patch "
                            f"(gate {gates.min_distinct_labels}) despite {rec['instances']:,} measured "
                            f"in the region — labels are being destroyed in transit, not missing "
                            f"from the store; see lmd/probe.py"))
            continue

        notes[ev.name] = (ev.note, float(rec["fg"]), int(rec["instances"]), gvox, res.delivered)
        kept.append(vol)
        total_g += gvox

    text = _emit(recipe, census, kept, skipped, overridden, notes, total_g)
    return text, {"kept": len(kept), "skipped": skipped, "gvox": total_g,
                  "overridden": len(overridden)}


def _emit(recipe, census, kept, skipped, overridden, notes, total_g) -> str:
    lines = hdr.provenance(recipe, census, miao_version(), BUILDER,
                           extra_inputs=[REGIONS, SUBBOXES, REPO / "corpus" / "windows.yaml"])
    lines += [
        "#",
        f"# {len(kept)} volumes, {total_g:.1f} G level-0 voxels total, "
        f"{len(overridden)} with a ladder override.",]
    if recipe.crop_regions_to is not None:
        lines += [
            "#",
            "# " + "=" * 74,
            f"# CROPPED EVAL: every bounding_box below is a centred "
            f"{'x'.join(map(str, recipe.crop_regions_to))} crop of the",
            "# measured annotated region, not the region itself. This exists to be cheap enough",
            "# to run between experiments: scoring cost is dominated by mutex watershed, which is",
            "# roughly linear in voxels and needed 1.70 TB resident for one 7 G voxel volume.",
            "#",
            "# Its scores are NOT comparable with the uncropped eval, or with any published",
            "# number. Panoptic quality and nERL both move with the extent scored -- the same",
            "# model on the same data gives 0.30 whole-cube against 0.42 on a 512^3 block. Use it",
            "# to rank checkpoints against each other, and confirm the ranking on the full eval",
            "# before drawing a conclusion from it.",
            "#",
            "# The GT density and instance counts listed below are for the FULL measured region,",
            "# because that is what was measured. The delivered-labels figure is not: it comes",
            "# from patches drawn inside the cropped box, so it describes what is actually scored.",
            "# " + "=" * 74,
        ]
    lines += [
        "#",
        "# Every entry carries a `bounding_box`: the MEASURED non-zero extent of the label, in",
        "# image level-0 voxels, xyz order. It is not a crop for speed. Several volumes annotate",
        "# an offset sub-box, and two have 0.0% GT foreground in their own central block — drop",
        "# the box and the eval scores unannotated space as background.",
        "#",
        "# Scoring: take rung 0. A multi-scale eval returns one label PER SCALE, not one shared",
        "# label. Rung 0 is the finest and matches the stored GT; coarser rungs cover a larger",
        "# physical extent and are context, not targets. nERL is not comparable across extents.",
        "#",
        "# There are deliberately NO task / metric / split keys: miao sets extra=\"forbid\", so a",
        "# config carrying them raises on load rather than having them ignored.",
        "#",
        "# Contents:",
    ]
    for v in kept:
        note, dens, inst, gv, deliv = notes[v["name"]]
        lines.append(f"#   {v['name']:28s} {gv:7.3f} G  {100 * dens:5.1f}% GT  "
                     f"{inst:>7,} instances  ~{deliv} delivered per patch")
        if note:
            lines += [f"#     {ln}" for ln in hdr.wrap(note, 88)]
        if "resolutions" in v:
            lad = [r[0] for r in v["resolutions"]]
            lines.append(f"#     ladder shifted to {lad} nm — its bounding box cannot hold the "
                         f"default coarsest rung")
    if skipped:
        lines += ["#", "# Named in the recipe but excluded by a gate:"]
        for n, why in skipped:
            lines.append(f"#   {n:28s} {why[:88]}")
            for ln in hdr.wrap(why[88:], 88):
                lines.append(f"#     {ln}")
    if recipe.rejected:
        lines += ["#", "# Considered and rejected by hand, recorded so the reason is not "
                       "re-derived:"]
        for r in recipe.rejected:
            lines.append(f"#   {r.get('what', '?')}")
            for ln in hdr.wrap(str(r.get("why", "")), 88):
                lines.append(f"#     {ln}")

    body = (
        "\n".join(lines) + "\n\n"
        + hdr.RULE + "\n"
        + "# Global settings — apply to every volume unless overridden per volume below.\n"
        + hdr.RULE + "\n"
        + yaml.safe_dump(recipe.globals(), sort_keys=False, default_flow_style=False)
        + "\n" + hdr.RULE + "\n"
        + f"# Volumes ({len(kept)}).\n"
        + hdr.RULE + "\n"
        + yaml.safe_dump({"volumes": kept}, sort_keys=False, default_flow_style=False)
    )
    return body
