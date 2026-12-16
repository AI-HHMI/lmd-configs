#!/usr/bin/env python3
"""Turn a labeled recipe into a miao config.

A labeled recipe lists volumes by hand under `volumes:`, selects them by label name under
`labels:`, or both (see `lmd.recipe.select_by_labels`). Neither is what holds the set fixed --
`corpus:` pins a dated census for unlabeled and labeled recipes alike, and no config changes
until somebody edits a committed input. A set that moved under you would invalidate every
comparison against every previously scored model, and that is as true of a training set as of an
eval set.

Listing is for a curated judgement no rule expresses, such as which annotated volumes an eval set
is worth scoring. Label patterns are for a set defined by the kind of label, such as every
mitochondria mask in the corpus; the earliest matching pattern picks among a store's labels.
A `select:` block then keeps the part of them it names -- one modality, say -- as it keeps a part
of the census for an unlabeled recipe (`lmd.recipe.Recipe.selected`).

A listed volume is a store of data/ or a volume of corpus/external.yaml that declares the label:
another lab's N5 group, precomputed volume or zarr group. Its `region:` is the label's whole
measured extent or a box the recipe gives, and an entry with `label_fill` carries no box at all
(`lmd.recipe.LabeledVolume`).

Either way a volume is not taken on trust. Every one has to be measured, and then clear four
gates, each of which exists because a plausible-looking candidate failed it:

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
is what a semantic-segmentation set wants.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import yaml

from . import header as hdr
from .build_unlabeled import fine_end, too_coarse, voxel_xyz
from .corpus import EXTERNAL, Census, load_external, load_quarantine, load_windows
from .gt import entry_key, in_subboxes, label_array_box
from .probe import fit_ladder, fit_range, is_url, miao_version, probe, require_normalize_clip
from .recipe import SELECT_KEYS, sampling_spec, select_by_labels

REPO = Path(__file__).resolve().parents[1]
BUILDER = Path(__file__).resolve()
REGIONS = REPO / "corpus" / "gt_regions.json"
SUBBOXES = REPO / "corpus" / "gt_subboxes.json"


def split_root(image: Path | str, label: Path | str) -> tuple[str, str, str]:
    """(path, image_key, label_key) for an image and a label that are stored in different places.

    miao opens a label at `path / label_key`, in the image's format, so the two have to hang off
    one root: the deepest folder that holds both. A store of data/ is its own root. For a volume
    outside data/ the image and its label are two volumes of their owner, side by side
    (/nrs/flyem/optic-lobe/optic-lobe-grayscale and .../optic-lobe-precomputed-seg-v1.1) or two
    groups of one wrapper. For a volume in a bucket the root is the longest address both start
    with (gs://flyem-male-cns for em/em-clahe-jpeg and v1.0/segmentation); corpus/external.yaml
    only takes a label that is in its image's bucket.
    """
    if is_url(image):
        a, b = image.split("/"), label.split("/")
        n = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        return "/".join(a[:n]), "/".join(a[n:]), "/".join(b[n:])
    root = Path(os.path.commonpath([str(image), str(label)]))

    def below(p: Path) -> str:
        return "" if p == root else str(p.relative_to(root))

    return str(root), below(image), below(label)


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


def build(recipe, census: Census) -> tuple[str, dict]:
    if not recipe.normalize_clip:
        require_normalize_clip()
    regions, subboxes = _measurements()
    windows = load_windows(recipe.windows_path)
    quarantine = load_quarantine()
    by_name = census.by_name()
    globals_ = recipe.globals()
    # size_weighting_exponent is a sampling knob that must not perturb a construction probe.
    probe_globals = {k: v for k, v in globals_.items() if k != "size_weighting_exponent"}
    gates = recipe.gates
    cap = recipe.max_upsample
    sampling = recipe.samples_resolution
    if sampling:
        r_lo, r_hi = recipe.resolution_range_nm     # lo / hi name box corners below
    else:
        n_rungs = len(recipe.ladder_nm)
        limit = float(max(recipe.ladder_nm))

    # Listed volumes first, in recipe order, then the ones the label patterns select, in census
    # order. A recipe whose patterns cannot be resolved against its census does not build.
    sel = select_by_labels(recipe, census, quarantine)
    if sel.problems:
        raise SystemExit(f"the labels: patterns of {recipe.path.name} cannot be resolved against "
                         f"{census.name}:\n" + "\n".join(f"    {p}" for p in sel.problems))
    volumes = list(recipe.volumes) + sel.volumes

    # `select:` keeps the part of them it names, as it keeps a part of the census for an unlabeled
    # recipe. A value that matches none of the recipe's volumes is a misspelling, not a smaller set.
    n_listed = len(volumes)
    volumes, problems = recipe.selected(volumes)
    if problems:
        raise SystemExit(f"the select: block of {recipe.path.name} cannot be satisfied by the "
                         "volumes the recipe lists:\n" + "\n".join(f"    {p}" for p in problems))

    # Every volume must be measured before anything is built. An unmeasured one used to be skipped
    # with exit 0, which let a config silently lose volumes -- and a label pattern can select
    # hundreds of volumes that nothing has measured yet.
    unmeasured = [entry_key(v) for v in volumes
                  if entry_key(v) not in (subboxes if in_subboxes(v) else regions)]
    if unmeasured:
        shown = "\n".join(f"    {k}" for k in unmeasured[:10])
        more = f"\n    ... and {len(unmeasured) - 10} more" if len(unmeasured) > 10 else ""
        raise SystemExit(f"{len(unmeasured)} volume(s) of {recipe.path.name} are not measured "
                         f"yet:\n{shown}{more}\n\nMeasure them first; only what is missing is "
                         "measured:\n    bsub -P miaai -n 4 -o measure.log 'jobs/measure.sh --gt'")

    kept: list[dict] = []
    skipped: list[tuple[str, str]] = []
    overridden: list[tuple[str, list[float]]] = []
    clipped: dict[str, tuple[float, float]] = {}    # name -> (fine end, coarse end) nm
    notes: dict[str, tuple] = {}
    total_g = 0.0
    external = load_external()
    outside: set[str] = set()                       # names of the entries outside data/
    given: set[str] = set()                         # ... whose box the recipe gives

    for i, ev in enumerate(volumes, 1):
        print(f"  [{i}/{len(volumes)}] {ev.name}", flush=True)
        rec = (subboxes if in_subboxes(ev) else regions)[entry_key(ev)]
        store = by_name.get(ev.store)
        if store is None:
            skipped.append((ev.name, f"{ev.store!r} is not in census {census.name}"))
            continue
        q = next((e for e in quarantine if e.hits(ev.store)), None)
        if q is not None:
            skipped.append((ev.name, f"quarantined by {q.match!r} since {q.since} (ask {q.ask})"))
            continue
        # A volume outside data/: where its label is comes from corpus/external.yaml, and the
        # census a recipe pins must have seen that label on it.
        label_path = None
        if store.external:
            listed = external.get(ev.store)
            if listed is None:
                skipped.append((ev.name, f"{ev.store!r} is no longer in corpus/external.yaml"))
                continue
            label_path = listed.label_path(rec["label"])
            if listed.path != store.path or label_path is None or rec["label"] not in store.labels:
                raise SystemExit(
                    f"{recipe.path.name}: {ev.name} names the label {rec['label']!r} of {ev.store}, "
                    f"a volume outside data/. corpus/external.yaml must list that label for it and "
                    f"{census.name} must have recorded it, at the path the file gives the volume "
                    f"(the file: path {listed.path}, labels {[n for n, _ in listed.labels]}; the "
                    f"census: path {store.path}, labels {list(store.labels)}). The census pins what "
                    "a volume holds, so a new or moved entry needs a new one "
                    "(python measure.py --census).")
        # The region: the measured non-zero extent, the box the recipe gives, or -- when the
        # recipe says its labels annotate their whole array -- that array, with the density
        # recomputed over it.
        bbox, fg, region_g = rec["bbox_xyz"], float(rec["fg"]), float(rec["gvox"])
        if recipe.box == "label_array" and ev.region == "whole":
            bbox = label_array_box(ev.store, ev.label)
            array_g = float(np.prod([hi - lo for lo, hi in bbox])) / 1e9
            fg = fg * region_g / array_g if array_g > 0 else 0.0
            region_g = array_g
        if region_g < gates.min_region_gvox:
            skipped.append((ev.name, f"annotated region is only {region_g:.3f} G level-0 "
                                     f"voxels (gate {gates.min_region_gvox:g} G)"))
            continue
        if fg < gates.min_gt_density:
            skipped.append((ev.name, f"GT only {100 * fg:.1f}% dense inside the region "
                                     f"(gate {100 * gates.min_gt_density:.0f}%)"))
            continue
        # Budget is checked before the ladder is known, so this bounds the emitted size using
        # the recipe's own ladder. A volume whose ladder is later shifted finer gets a smaller
        # floor and so a smaller box, never a larger one, which keeps this an upper bound.
        emitted_g = (region_g if recipe.crop_regions_to is None else
                     float(np.prod([hi - lo for lo, hi in crop_bbox(
                         bbox, recipe.crop_regions_to,
                         crop_floor(store, recipe.patch, limit, recipe.search_margin))])) / 1e9)
        if total_g + emitted_g > gates.budget_gvox:
            skipped.append((ev.name, f"{emitted_g:.1f} G voxels would exceed the "
                                     f"{gates.budget_gvox:.0f} G budget"))
            continue

        vol = store.stub()
        vol["name"] = ev.name                       # short, stable name; miao keys on it
        if label_path is None:
            vol["label_key"] = f"labels/{rec['label']}"
        else:
            vol["path"], vol["image_key"], vol["label_key"] = split_root(store.path, label_path)
        if ev.label_fill is None:
            vol["bounding_box"] = bbox
        else:
            # No box: a window is centred anywhere on the label array and may reach past it.
            vol["label_fill"] = ev.label_fill
        if ev.store in windows:
            vol.update(windows[ev.store])
            if not recipe.normalize_clip:
                # Written only beside a window: miao refuses the key on a volume without one.
                vol["normalize_clip"] = False

        # The ladder is decided on the FULL measured region, exactly as an uncropped eval
        # decides it, and only then is the region cropped. Doing it the other way round lets a
        # crop change which ladder a volume gets -- cropping CREMI to 512 voxels of 4 nm data
        # leaves 2048 nm, under the 2560 nm a 256 patch needs at 8 nm, and the search rescues it
        # onto a 6.4 nm ladder. A cropped eval exists to reproduce the ranking of the full one,
        # so it must not resample volumes the full one does not.
        if sampling:
            # As in an unlabeled build: the fine end rises to native voxel / max_upsample, the
            # coarse end falls to the coarsest voxel size at which the box holds the patch.
            detail = too_coarse(store, [r_hi] * 3, cap) if cap is not None else None
            if detail:
                skipped.append((ev.name, f"too coarse: {detail}, even at the range's coarse end"))
                continue
            fine, coarse = fine_end(store, r_lo, r_hi, cap), r_hi
            res = probe(vol, probe_globals)
            if not res.ok:
                vox = voxel_xyz(store)
                seed = (None if vox is None else min((b - a) * v for (a, b), v in zip(bbox, vox))
                        / recipe.patch / recipe.search_margin)
                coarse, res = fit_range(vol, probe_globals, fine, r_hi, seed=seed,
                                        margin=recipe.search_margin)
                if coarse is None:
                    skipped.append((ev.name, f"its box holds no {recipe.patch}^3 patch at "
                                             f"{fine:g} nm: {res.error}"))
                    continue
            if (fine, coarse) != (r_lo, r_hi):
                vol["resolution_sampling"] = sampling_spec(fine, coarse)
                clipped[ev.name] = (fine, coarse)
        else:
            res = probe(vol, probe_globals)
            if not res.ok and gates.fit_patch:
                dims = "x".join(str(hi - lo) for lo, hi in bbox)
                skipped.append((ev.name, f"its {dims} box cannot hold a {recipe.patch}^3 patch at "
                                         f"{'/'.join(f'{r:g}' for r in recipe.ladder_nm)} nm "
                                         f"(fit_patch drops it rather than moving it to a finer "
                                         f"ladder): {res.error}"))
                continue
            if not res.ok:
                ladder, res = fit_ladder(vol, probe_globals, n_rungs, limit,
                                         margin=recipe.search_margin)
                if ladder is None:
                    skipped.append((ev.name, res.error))
                    continue
                vol["resolutions"] = ladder
                overridden.append((ev.name, [r[0] for r in ladder]))

        if recipe.crop_regions_to is not None and ev.label_fill is None:
            settled = vol.get("resolutions") or recipe.resolutions()
            floor = crop_floor(store, recipe.patch, float(max(settled[-1])),
                               recipe.search_margin)
            bbox = crop_bbox(bbox, recipe.crop_regions_to, floor)
            vol["bounding_box"] = bbox
        gvox = float(np.prod([hi - lo for lo, hi in bbox])) / 1e9

        # Patches are drawn once, on the settled ladder: this is the expensive read, and the
        # delivered-id count is only meaningful for the ladder actually emitted.
        res = probe(vol, probe_globals, patch_probes=gates.patch_probes)
        if not res.ok and ev.name in clipped:
            fine, coarse = clipped[ev.name]
            raise RuntimeError(f"{ev.name} holds a patch at {coarse:g} nm, but its clipped range "
                               f"[{fine:g}, {coarse:g}] fails: {res.error}")
        if not res.ok:
            skipped.append((ev.name, res.error))
            continue
        if res.dtype is not None and ev.store not in windows:
            skipped.append((ev.name, f"{res.dtype} with no intensity window in "
                                     f"{recipe.windows_path.relative_to(REPO)}; "
                                     "run `python measure.py --windows`"))
            continue
        if gates.min_distinct_labels is not None and res.delivered < gates.min_distinct_labels:
            skipped.append((ev.name,
                            f"miao delivers a median of {res.delivered} instance(s) per patch "
                            f"(gate {gates.min_distinct_labels}) despite {rec['instances']:,} measured "
                            f"in the region — labels are being destroyed in transit, not missing "
                            f"from the store; see lmd/probe.py"))
            continue

        notes[ev.name] = (ev.note, fg, int(rec["instances"]), gvox, res.delivered)
        if ev.weight is not None:
            vol["weight"] = ev.weight               # after the probes, which it does not concern
        kept.append(vol)
        total_g += gvox
        if store.external:
            outside.add(ev.name)
        if ev.is_box:
            given.add(ev.name)

    clipped = {v["name"]: clipped[v["name"]] for v in kept if v["name"] in clipped}
    text = _emit(recipe, census, kept, skipped, overridden, clipped, notes, total_g, sel,
                 outside, given, listed=(n_listed, len(volumes)))
    stats = {"kept": len(kept), "skipped": skipped, "gvox": total_g,
             "overridden": len(overridden), "clipped": len(clipped)}
    if outside:
        stats["external"] = len(outside)
    if recipe.select is not None:
        stats["not_selected"] = n_listed - len(volumes)
    return text, stats


def _emit(recipe, census, kept, skipped, overridden, clipped, notes, total_g, sel,
          outside=frozenset(), given=frozenset(), listed=(0, 0)) -> str:
    # A config that holds no volume outside data/ says nothing about them, as before they existed.
    lines = hdr.provenance(recipe, census, miao_version(), BUILDER,
                           extra_inputs=[REGIONS, SUBBOXES, recipe.windows_path]
                           + ([EXTERNAL] if outside else []),
                           n_external=len(census.external_stores) if outside else 0)
    fitted = (f"{len(clipped)} with a clipped resolution range" if recipe.samples_resolution
              else f"{len(overridden)} with a ladder override")
    filled = [v["name"] for v in kept if "label_fill" in v]
    lines += [
        "#",
        f"# {len(kept)} volumes, {total_g:.1f} G level-0 voxels total, {fitted}.",
        f"# window: {recipe.window_text}; from {recipe.windows_path.relative_to(REPO)}",]
    if recipe.select is not None:
        n_listed, n_selected = listed
        lines += ["#", "# selection    this recipe keeps PART of the volumes it lists:"]
        for key in SELECT_KEYS:
            vals = getattr(recipe.select, key)
            if vals:
                lines.append(f"#   {key:12s} {', '.join(vals)}")
        lines += [
            f"#              {n_selected} of its {n_listed} volumes match; the other "
            f"{n_listed - n_selected} are left out as not selected.",
            "#              modality / species / source are the first three tokens of a volume's "
            "name in the census.",
            "#",
        ]
    if outside:
        lines += [
            f"# external      {len(outside)} of the {len(kept)} entries are volumes outside data/, with "
            "the labels that",
            "#               corpus/external.yaml lists for them. Such an entry's `path` is the "
            "folder that holds",
            "#               both its image and its label, which `image_key` and `label_key` name.",
        ]
    remote = [v["name"] for v in kept if is_url(v["path"])]
    if remote:
        lines += [
            f"# bucket        {len(remote)} of the {len(kept)} entries are read from a bucket: their "
            "`path` is an address, and",
            "#               every window drawn from them is fetched over the network. tensorstore gives "
            "up on a",
            "#               failing request after about 15 minutes; a run sets a longer budget in its",
            "#               `tensorstore_context` (gcs_request_retries / http_request_retries: "
            "{max_retries: n}).",
        ]
    if recipe.samples_resolution:
        r_lo, r_hi = recipe.resolution_range_nm
        cap = ("none" if recipe.max_upsample is None else
               "x".join(f"{c:g}" for c in recipe.max_upsample) + " (x, y, z)")
        lines += [
            f"# resolution: one isotropic voxel size per patch, log-uniform in [{r_lo:g}, {r_hi:g}] "
            "nm (`resolution_sampling`).",
            f"# resolution cap: max_upsample {cap}.",
            "# A volume that cannot supply the whole range has it clipped and written per volume: "
            "the fine",
            "# end rises to native voxel / max_upsample, the coarse end falls to the coarsest voxel "
            "size at",
            f"# which its box holds a {recipe.patch}^3 patch. The delivered-id gate draws its "
            "patches at seeded",
            "# random voxel sizes in each volume's own range.",
        ]
    if recipe.labels:
        by_pattern = {p: sum(1 for v in sel.volumes if v.pattern == p) for p in recipe.labels}
        lines += [
            "#",
            f"# {len(sel.volumes)} volume(s) selected by label pattern"
            + (f", after the {len(recipe.volumes)} listed in the recipe." if recipe.volumes
               else "."),
            "# Per store, the earliest pattern that matches one of its ground-truth label groups",
            "# (public_gt / manual_gt / proofread; never auto_pred) decides which label is used:",
        ]
        lines += [f"#   {n:4d}  {p}" for p, n in by_pattern.items()]
        if sel.rejected or sel.quarantined:
            lines.append(f"# Matched but left out: {len(sel.rejected)} in rejected specimens, "
                         f"{len(sel.quarantined)} quarantined"
                         + (f" ({', '.join(sel.quarantined[:3])}"
                            + (" ..." if len(sel.quarantined) > 3 else "") + ")"
                            if sel.quarantined else "") + ".")
    if recipe.size_weighting_exponent is not None:
        lines += ["#", f"# size_weighting_exponent {recipe.size_weighting_exponent:g}: a volume is "
                       "drawn with probability proportional to its reachable size to this power."]
    weighted = [v["name"] for v in kept if "weight" in v]
    if weighted:
        if recipe.size_weighting_exponent is None:
            lines += ["#"]
        lines += [
            f"# {len(weighted)} of the entries carry a `weight` the recipe gives them: miao draws an "
            "entry with probability",
            "# proportional to its weight times its size to the exponent (weight 1 where none is "
            "given). The",
            "# weights are in the list of contents below.",
        ]
    if recipe.gates.fit_patch:
        lines += ["#", f"# Size filter (gates.fit_patch): every volume holds a {recipe.patch}^3 patch "
                       "on the recipe's own ladder; one that cannot",
                  "# is excluded below rather than moved onto a finer ladder."]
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
    if recipe.box == "label_array":
        lines += [
            "#",
            "# Every whole-region entry carries a `bounding_box` covering its WHOLE LABEL ARRAY, in",
            "# image level-0 voxels, xyz order (`box: label_array`): these labels annotate all of",
            "# their array, so a zero is annotated background, and the non-zero extent would trim",
            "# labelled background and shrink small crops below the patch. The GT density listed",
            "# below is over that array.",
            "#",
        ]
    else:
        lines += [
            "#",
            "# Every entry carries a `bounding_box`: the MEASURED non-zero extent of the label, in",
            "# image level-0 voxels, xyz order. It is not a crop for speed. Several volumes annotate",
            "# an offset sub-box, and two have 0.0% GT foreground in their own central block — drop",
            "# the box and the eval scores unannotated space as background.",
            "#",
        ]
    if given:
        lines += [
            f"# {len(given)} of the entries carry a box the recipe gives instead (`region: {{x, y, z}}`): "
            "one piece of a",
            "# label that supplies several, so that only its position sets it apart. Their GT "
            "density and",
            "# instance counts below are measured inside that box.",
            "#",
        ]
    if filled:
        lines += [
            f"# {len(filled)} of the entries carry `label_fill` and NO bounding_box: a window is "
            "centred anywhere on",
            "# the label array and may reach past it into the image around it. The label voxels it "
            "reads",
            "# outside the array take the fill value, which the loss has to ignore.",
            "#",
        ]
    if recipe.samples_resolution:
        lines += [
            "# Training only: each patch is read at a random voxel size, so this config cannot be",
            "# scored reproducibly. Evaluate on a fixed-ladder config.",
            "#",
        ]
    else:
        lines += [
            "# Scoring: take rung 0. A multi-scale eval returns one label PER SCALE, not one shared",
            "# label. Rung 0 is the finest and matches the stored GT; coarser rungs cover a larger",
            "# physical extent and are context, not targets. nERL is not comparable across extents.",
            "#",
        ]
    lines += [
        "# There are deliberately NO task / metric / split keys: miao sets extra=\"forbid\", so a",
        "# config carrying them raises on load rather than having them ignored.",
        "#",
        f"# Contents (delivered = median distinct label ids over {recipe.gates.patch_probes} "
        "seeded patches):",
    ]
    for v in kept:
        note, dens, inst, gv, deliv = notes[v["name"]]
        lines.append(f"#   {v['name']:28s} {gv:7.3f} G  {100 * dens:5.1f}% GT  "
                     f"{inst:>7,} instances  ~{deliv} delivered per patch"
                     + (f"  weight {v['weight']:g}" if "weight" in v else ""))
        if note:
            lines += [f"#     {ln}" for ln in hdr.wrap(note, 88)]
        if v["name"] in given:
            lines.append("#     box given in the recipe")
        if "label_fill" in v:
            lines.append(f"#     label_fill {v['label_fill']}, no bounding box")
        if "resolutions" in v:
            lad = [r[0] for r in v["resolutions"]]
            lines.append(f"#     ladder shifted to {lad} nm — its bounding box cannot hold the "
                         f"default coarsest rung")
        if v["name"] in clipped:
            fine, coarse = clipped[v["name"]]
            lines.append(f"#     range clipped to [{fine:g}, {coarse:g}] nm")
    if skipped:
        lines += ["#", "# Considered but excluded by a gate:"]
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
