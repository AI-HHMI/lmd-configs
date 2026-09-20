#!/usr/bin/env python3
"""Turn a pretraining recipe into a miao config.

The recipe says "this ladder, this patch, everything in this census above this floor" -- or,
with a `select:` block, the part of the census it names. Which volumes satisfy that, and what
per-volume ladder each needs, is the output of a search over the corpus -- not a template
substitution. Cheap gates come from the pinned census and touch no
store; every volume that survives them is then constructed in miao, and one that does not fit
gets the coarsest octave ladder that does.

Two of the exclusions are recipe choices rather than facts about the corpus, and both default
to the permissive setting a recipe meant before the key existed:

  max_upsample           a per-axis cap on how far a volume is interpolated to reach the finest
                         rung. The ladder search only ever asks whether a volume is LARGE
                         enough, never whether it is FINE enough, so without the cap a 256 nm
                         blood-vessel EM volume enters an 8 nm config at 32x on every axis --
                         each 256^3 patch made from an 8^3 block of stored voxels.
  hold_out_eval_volumes  whether the stores an eval recipe scores are dropped. Off, they are
                         kept and every overlap is written into the header with the fraction of
                         the store the eval actually scores; on, they are dropped as before. The
                         unconditional rule this replaces removed whole stores to protect the 3%
                         of their voxels an eval scores, and with them six specimens outright
                         (measured 2026-09-20; see NOTES.md).

Rejections are reported by cause. The mechanical, high-cardinality ones (below the size floor,
multi-channel) are counted; the ones a human might want to argue with are named, because the
header is usually the fastest answer to "why isn't volume X in here?".
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from . import header as hdr
from .corpus import Census, Quarantined, eval_holdout, load_quarantine, load_windows
from .gt import REGIONS, SUBBOXES, key as gt_key
from .probe import fit_ladder, miao_version, probe
from .recipe import SELECT_KEYS

REPO = Path(__file__).resolve().parents[1]
BUILDER = Path(__file__).resolve()

# Causes listed volume-by-volume in the header. The rest are counted: nobody needs 400 lines
# telling them their crop is under a size floor that the recipe states plainly.
NAMED_CAUSES = ("held out", "quarantined", "unreadable", "axes", "too coarse",
                "no feasible ladder", "no intensity window")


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


def eval_claims(recipes) -> dict[str, list]:
    """Store name -> [(eval recipe name, EvalVolume), ...] for every store an eval recipe names.

    The same store is usually claimed by several eval recipes (the single- and multi-scale
    variants and their fast siblings), so this keeps all of them; `eval_holdout` keeps one.
    """
    out: dict[str, list] = {}
    for r in recipes or []:
        if r.kind == "eval":
            for v in r.volumes:
                out.setdefault(v.store, []).append((r.name, v))
    return out


def _gt_tables() -> tuple[dict, dict]:
    regions = json.loads(REGIONS.read_text()) if REGIONS.is_file() else {}
    subboxes = json.loads(SUBBOXES.read_text()) if SUBBOXES.is_file() else {}
    return regions, subboxes


def build(recipe, census: Census, *, all_recipes=None) -> tuple[str, dict]:
    windows = load_windows()
    quarantine = load_quarantine()
    holdout = eval_holdout(all_recipes or [])
    claims = eval_claims(all_recipes or [])
    globals_ = recipe.globals()

    # `resolutions` is the only global the per-volume search varies; the rest stay fixed, and
    # size_weighting_exponent is a sampling knob that must not perturb a construction probe.
    probe_globals = {k: v for k, v in globals_.items() if k != "size_weighting_exponent"}
    n_rungs = len(recipe.ladder_nm)
    limit = float(max(recipe.ladder_nm))
    cap = recipe.max_upsample
    default_finest = recipe.resolutions()[0]

    # A recipe pins its census, so a select: value that matches nothing there can never match
    # anything for this recipe. Refuse now, before a single store is opened, rather than write
    # a config that is silently smaller -- or silently not narrowed -- than the recipe reads.
    select = recipe.select
    if select is not None:
        problems = select.check(s.name for s in census.stores)
        if problems:
            raise SystemExit(
                f"the select: block of {recipe.path.name} cannot be satisfied by "
                f"{census.name}:\n" + "\n".join(f"    {p}" for p in problems) + "\n\n"
                "A recipe pins its census, so a value that matches nothing there can never "
                "match anything for this recipe: fix the spelling, or drop the value. "
                f"`python describe.py corpus/{census.name}.csv` lists the modality, species "
                "and source tokens present.")

    kept: list[dict] = []
    dropped: list[tuple[str, str, str]] = []      # (name, cause, detail)
    overridden: list[tuple[str, float]] = []      # (name, coarsest rung nm)
    unwindowed: list[tuple[str, str]] = []
    overlap: list[tuple] = []                     # (store, [(eval recipe, EvalVolume)])

    for i, store in enumerate(census.stores, 1):
        name = store.name
        if i % 50 == 0:
            print(f"  [{i}/{len(census.stores)}] {len(kept)} kept", flush=True)
        if select is not None and not select.matches(name):
            dropped.append((name, "not selected", "outside the recipe's select: block"))
            continue
        if not store.readable:
            dropped.append((name, "unreadable", store.error))
            continue
        if name in holdout and recipe.hold_out_eval_volumes:
            dropped.append((name, "held out", f"eval set {holdout[name]}"))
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
        if recipe.has_size_floor and store.voxels < recipe.min_voxels:
            dropped.append((name, "below floor", f"{store.voxels / 1e9:.3f} G voxels"))
            continue
        if cap is not None:
            # On the recipe's own ladder first: a volume that is too coarse here is too coarse
            # on every ladder the search could give it, so there is nothing to open.
            detail = too_coarse(store, default_finest, cap)
            if detail:
                dropped.append((name, "too coarse", detail))
                continue

        vol = store.stub()
        res = probe(vol, probe_globals)
        if not res.ok:
            ext = store.extent_nm()
            seed = (None if ext is None else
                    float(ext.min()) / recipe.patch / recipe.search_margin)
            ladder, res = fit_ladder(vol, probe_globals, n_rungs, limit, seed=seed,
                                     margin=recipe.search_margin)
            if ladder is None:
                dropped.append((name, "no feasible ladder", res.error))
                continue
            if cap is not None:
                # Again on the ladder it was actually given: the override made the finest rung
                # finer, so the same native voxel is now upsampled further.
                detail = too_coarse(store, ladder[0], cap)
                if detail:
                    dropped.append((name, "too coarse",
                                    f"{detail}, after its ladder was shifted finer to fit"))
                    continue
            vol["resolutions"] = ladder
            overridden.append((name, float(ladder[-1][0])))

        if name in windows:
            vol.update(windows[name])
        elif res.dtype is not None and res.dtype != "uint8":
            unwindowed.append((name, res.dtype))
        if name in claims:
            overlap.append((name, claims[name]))
        kept.append(vol)

    if unwindowed and recipe.on_missing_window == "drop":
        names = {n for n, _ in unwindowed}
        kept = [v for v in kept if v["name"] not in names]
        overridden = [(n, r) for n, r in overridden if n not in names]
        overlap = [(n, c) for n, c in overlap if n not in names]
        for n, d in unwindowed:
            dropped.append((n, "no intensity window", f"{d}, on_missing_window: drop"))
    elif unwindowed:
        shown = "\n".join(f"    {n}  ({d})" for n, d in unwindowed[:10])
        more = (f"\n    ... and {len(unwindowed) - 10} more"
                if len(unwindowed) > 10 else "")
        raise SystemExit(
            f"{len(unwindowed)} volume(s) are not uint8 and have no entry in "
            f"corpus/windows.yaml:\n{shown}{more}\n\n"
            "miao would normalize these by dividing by the dtype maximum, which for a 16-bit "
            "container holding ~9-13 bits of signal crushes contrast by ~100x relative to the "
            "uint8 volumes -- and would not scale a float volume at all.\n\n"
            "Either derive the windows (a long job — an exact histogram per volume):\n"
            "    bsub -P miaai -n 12 -o windows.log 'jobs/measure.sh --windows --workers 12'\n"
            "or set `on_missing_window: drop` in the recipe to build from the windowed subset "
            "for now.")

    text = _emit(recipe, census, kept, dropped, overridden, quarantine, holdout, claims, overlap)
    return text, {"kept": len(kept), "dropped": dropped, "overridden": len(overridden),
                  "windowed": sum(1 for v in kept if "normalize_min" in v),
                  "not_selected": sum(1 for _, c, _ in dropped if c == "not selected"),
                  "too_coarse": sum(1 for _, c, _ in dropped if c == "too coarse"),
                  "overlap": len(overlap)}


def _emit(recipe, census, kept, dropped, overridden, quarantine, holdout, claims,
          overlap) -> str:
    by_cause: dict[str, list[tuple[str, str]]] = {}
    for name, cause, detail in dropped:
        by_cause.setdefault(cause, []).append((name, detail))
    by_name = census.by_name()

    lines = hdr.provenance(recipe, census, miao_version(), BUILDER,
                           extra_inputs=[REPO / "corpus" / "windows.yaml",
                                         REPO / "corpus" / "quarantine.yaml"])
    no_floor = ("every selected volume was considered regardless of size."
                if recipe.select is not None else "every volume in the census was considered.")

    # A `drop` build is the one case where a rebuild can change this file without anyone
    # editing a recipe. corpus/windows.yaml is an append-only registry, not a dated pin like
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
    if recipe.max_upsample is None:
        cap_line = ("# resolution cap none — a volume may be upsampled without limit to reach "
                    "the finest rung.")
    else:
        cap_str = "x".join(f"{c:g}" for c in recipe.max_upsample)
        cap_line = (f"# resolution cap max_upsample {cap_str} (x, y, z): native voxel / finest "
                    f"rung may not exceed this; {n_coarse} volume(s) dropped as \"too coarse\", "
                    "named below.")
    lines += [
        "#",
        f"# {len(kept)} volumes: {len(overridden)} with a per-volume `resolutions` override, "
        f"{sum(1 for v in kept if 'normalize_min' in v)} with an intensity window.",
        f"# {len(dropped)} of {len(census.stores)} censused stores were dropped.",
        (f"# size floor    none — {no_floor}"
         if not recipe.has_size_floor else
         f"# size floor    {recipe.min_voxels:,} level-0 spatial voxels "
         f"({recipe.min_voxels / 1e9:g} G)"),
        cap_line,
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
            f"#              {len(census.stores) - n_out} of {len(census.stores)} censused "
            f"stores match; the other {n_out} are dropped as \"not selected\".",
            "#              modality / species / source are the first three tokens of the "
            "parent name.",
            "#              A selection is this recipe's choice of data, not a judgement about "
            "the data:",
            "#              a store no recipe should use belongs in corpus/quarantine.yaml.",
        ]

    if recipe.hold_out_eval_volumes and holdout:
        lines += [
            "#",
            f"# {len(holdout)} volume(s) named by eval recipes are HELD OUT because this recipe "
            "sets",
            "# `hold_out_eval_volumes: true`, so a model pretrained here has never seen the data "
            "it",
            "# will be scored on. The list is derived from the eval recipes, not maintained by "
            "hand.",
        ]
        if recipe.select is not None:
            # Most held-out volumes never reach the holdout check under a selection: they are
            # dropped as "not selected" first. Say so, or the count above and the "held out"
            # row in the table below look like they disagree.
            n_in = sum(1 for _, c, _ in dropped if c == "held out")
            lines.append(f"# {n_in} of the {len(holdout)} are inside this selection; the rest "
                         "were dropped as \"not selected\" first.")
    elif overlap:
        regions, subboxes = _gt_tables()
        lines += [
            "#",
            "# " + "=" * 74,
            f"# {len(overlap)} volume(s) below are ALSO SCORED by an eval recipe. This recipe "
            "keeps them",
            "# (`hold_out_eval_volumes: false`, the default): pretraining reads no labels, and "
            "an eval",
            "# scores only a box of most of them. A model pretrained here HAS SEEN these images, "
            "so a",
            "# comparison against a model that has not -- a published one, one trained from "
            "scratch, or",
            "# one built with `hold_out_eval_volumes: true` -- is confounded to the extent "
            "listed here.",
            "#",
            f"#   {'volume':50s} {'scored by the eval':>27s}   eval recipe(s)",
        ]
        for name, cl in overlap:
            rnames = sorted({r for r, _ in cl})
            ev = cl[0][1]
            table = subboxes if ev.is_subbox else regions
            rec = table.get(gt_key(ev.store, ev.label))
            total = by_name[name].voxels / 1e9 if name in by_name else 0.0
            if rec is None:
                scored = "not measured yet"
            else:
                gv = float(rec["gvox"])
                pct = 100 * gv / total if total else float("nan")
                scored = f"{gv:.2f} G of {total:.1f} G ({pct:.1f}%)"
            more = f" +{len(rnames) - 1}" if len(rnames) > 1 else ""
            lines.append(f"#   {name[:50]:50s} {scored:>27s}   {rnames[0]}{more}")
        lines.append("# " + "=" * 74)
    elif claims:
        lines += [
            "#",
            f"# None of the {len(claims)} volume(s) named by eval recipes is in this config: "
            "each was not",
            "# selected, below the floor, or dropped for another cause listed below.",
        ]
    if quarantine:
        lines += ["#", "# Quarantined by corpus/quarantine.yaml:"]
        for q in quarantine:
            n = sum(1 for _, c, d in dropped if c == "quarantined" and d.startswith(q.match))
            tag = ("PERMANENT — never lifted" if q.permanent
                   else f"paused since {q.since}; ask {q.ask}")
            lines.append(f"#   {q.match}  ({n} volumes, {tag})")
            lines += [f"#     {ln}" for ln in hdr.wrap(q.reason, 88)]

    if overridden:
        coarse = sorted(r for _, r in overridden)
        med = coarse[len(coarse) // 2]
        lines += [
            "#",
            f"# {len(overridden)} volume(s) are too small to hold a {recipe.patch}-voxel patch "
            f"at {max(recipe.ladder_nm):g} nm",
            f"# and were given a finer ladder (median coarsest rung {med:g} nm). Named below.",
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
