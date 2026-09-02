#!/usr/bin/env python3
"""Turn a pretraining recipe into a miao config.

The recipe says "this ladder, this patch, everything in this census above this floor". Which
volumes satisfy that, and what per-volume ladder each needs, is the output of a search over the
corpus -- not a template substitution. Cheap gates come from the pinned census and touch no
store; every volume that survives them is then constructed in miao, and one that does not fit
gets the coarsest octave ladder that does.

Rejections are reported by cause. The mechanical, high-cardinality ones (below the size floor,
multi-channel) are counted; the ones a human might want to argue with are named, because the
header is usually the fastest answer to "why isn't volume X in here?".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from . import header as hdr
from .corpus import Census, Quarantined, eval_holdout, load_quarantine, load_windows
from .probe import fit_ladder, miao_version, probe

REPO = Path(__file__).resolve().parents[1]
BUILDER = Path(__file__).resolve()

# Causes listed volume-by-volume in the header. The rest are counted: nobody needs 400 lines
# telling them their crop is under a size floor that the recipe states plainly.
NAMED_CAUSES = ("held out", "quarantined", "unreadable", "axes", "no feasible ladder",
                "no intensity window")


def build(recipe, census: Census, *, all_recipes=None) -> tuple[str, dict]:
    windows = load_windows()
    quarantine = load_quarantine() if recipe.apply_quarantine else []
    overridden_quarantine = load_quarantine() if not recipe.apply_quarantine else []
    holdout = eval_holdout(all_recipes or [])
    globals_ = recipe.globals()

    # `resolutions` is the only global the per-volume search varies; the rest stay fixed, and
    # size_weighting_exponent is a sampling knob that must not perturb a construction probe.
    probe_globals = {k: v for k, v in globals_.items() if k != "size_weighting_exponent"}
    n_rungs = len(recipe.ladder_nm)
    limit = float(max(recipe.ladder_nm))

    kept: list[dict] = []
    dropped: list[tuple[str, str, str]] = []      # (name, cause, detail)
    overridden: list[tuple[str, float]] = []      # (name, coarsest rung nm)
    unwindowed: list[tuple[str, str]] = []

    for i, store in enumerate(census.stores, 1):
        name = store.name
        if i % 50 == 0:
            print(f"  [{i}/{len(census.stores)}] {len(kept)} kept", flush=True)
        if not store.readable:
            dropped.append((name, "unreadable", store.error))
            continue
        if name in holdout:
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
            vol["resolutions"] = ladder
            overridden.append((name, float(ladder[-1][0])))

        if name in windows:
            vol.update(windows[name])
        elif res.dtype is not None and res.dtype != "uint8":
            unwindowed.append((name, res.dtype))
        kept.append(vol)

    if unwindowed and recipe.on_missing_window == "drop":
        names = {n for n, _ in unwindowed}
        kept = [v for v in kept if v["name"] not in names]
        overridden = [(n, r) for n, r in overridden if n not in names]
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
            "uint8 volumes.\n\n"
            "Either derive the windows (a long job — an exact integer histogram per volume):\n"
            "    bsub -P miaai -n 12 -o windows.log 'jobs/measure.sh --windows --workers 12'\n"
            "or set `on_missing_window: drop` in the recipe to build from the windowed subset "
            "for now.")

    text = _emit(recipe, census, kept, dropped, overridden, quarantine, holdout,
                 overridden_quarantine)
    return text, {"kept": len(kept), "dropped": dropped, "overridden": len(overridden),
                  "windowed": sum(1 for v in kept if "normalize_min" in v)}


def _emit(recipe, census, kept, dropped, overridden, quarantine, holdout,
          overridden_quarantine=()) -> str:
    by_cause: dict[str, list[tuple[str, str]]] = {}
    for name, cause, detail in dropped:
        by_cause.setdefault(cause, []).append((name, detail))

    lines = hdr.provenance(recipe, census, miao_version(), BUILDER,
                           extra_inputs=[REPO / "corpus" / "windows.yaml",
                                         REPO / "corpus" / "quarantine.yaml"])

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
    lines += [
        "#",
        f"# {len(kept)} volumes: {len(overridden)} with a per-volume `resolutions` override, "
        f"{sum(1 for v in kept if 'normalize_min' in v)} with an intensity window.",
        f"# {len(dropped)} of {len(census.stores)} censused stores were dropped.",
        ("# size floor    none — every volume in the census was considered."
         if not recipe.has_size_floor else
         f"# size floor    {recipe.min_voxels:,} level-0 spatial voxels "
         f"({recipe.min_voxels / 1e9:g} G)"),
        "#",
        "# `python describe.py <this file>` reports what the surviving set adds up to: size "
        "distribution,",
        "# species / modality mix, sampling concentration, and bytes read per epoch.",
    ]

    if holdout:
        lines += [
            "#",
            f"# {len(holdout)} volume(s) are HELD OUT because an eval recipe names them, so a "
            "model",
            "# pretrained here has never seen the data it will be scored on. This is derived "
            "from",
            "# the eval recipes, not maintained by hand.",
        ]
    if overridden_quarantine:
        lines += ["#", "# " + "=" * 74,
                  "# QUARANTINE IGNORED: this recipe sets `apply_quarantine: false`, so the",
                  "# following entries of corpus/quarantine.yaml were NOT applied and the volumes",
                  "# they exclude are present in this config. Each was written as a considered",
                  "# judgement; read them before using this file for anything comparative."]
        for q in overridden_quarantine:
            n = sum(1 for s_ in census.stores if q.hits(s_.name))
            tag = "PERMANENT" if q.permanent else f"paused since {q.since}"
            lines.append(f"#   {q.match}  ({n} volumes, {tag})")
            lines += [f"#     {ln}" for ln in hdr.wrap(q.reason, 88)]
        lines.append("# " + "=" * 74)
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
