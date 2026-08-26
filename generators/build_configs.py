#!/usr/bin/env python3
"""Generate the lmd-v0.0.1 miao pretraining configs from their inputs.

Produces both variants from one rule set:

  lmd_pretraining_multiscale_min1Gvox_patch<N>_sizeexp<A>.yaml    8/16/32 nm  — MAE / MUViT
  lmd_pretraining_singlescale_min1Gvox_patch<N>_sizeexp<A>.yaml   8 nm        — SimMIM / DINOv3

The filename encodes every setting that changes what a model trains on, so a config can
be identified without opening it.

Inputs (all repo-relative; nothing outside this repo is read or written):

  source/lmd_all_source.yaml            every .zarr store under data/, from make_source.py
  source/normalize_windows.yaml         per-volume intensity windows

The normalize windows are NOT derived here. They come from an exact integer-histogram
pass over 206-528 M level-0 voxels per volume, which takes hours of I/O; they are
committed as an input. See the README for their derivation.

Usage
    python generators/build_configs.py                     # write both, at the defaults
    python generators/build_configs.py --variant multiscale
    python generators/build_configs.py --patch 128
    python generators/build_configs.py --size-weighting-exponent 0.5
    python generators/build_configs.py --check             # CI: regenerate and diff, never write

`--check` exits non-zero if the committed configs differ semantically from a fresh
generation, which is the guard against a config drifting away from its generator.

Requires miao >= 0.3.0 on the import path (pip install miao-io, or PYTHONPATH=<miao>/src).
This is asserted at startup: an older miao would silently emit a wrong config rather than
fail, because it ignores the group-level OME transform and drops size_weighting_exponent.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import sys
import warnings
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "source" / "lmd_all_source.yaml"
WINDOWS = REPO / "source" / "normalize_windows.yaml"

# --- rules -----------------------------------------------------------------

# Stored czyx with C=3, so they return (L, 3, ...) while every other volume returns
# (L, 1, ...). Any batch mixing them fails in default_collate. The channels are
# unrelated stains, so they cannot be averaged; they need re-exporting per channel.
DROP_CHANNEL = {
    "exm-mouse-liconn-ExPID71-synapse-20260407_GFAP_CnX43_Pan/crop-001_40XW001",
    "exm-mouse-liconn-ExPID71-synapse-20260407_GFAP_CnX43_Pan/crop-002_40XW002",
    "exm-mouse-liconn-ExPID72-synapse-20260407_RIM12_Homer1_Pan/crop-001_40XW008",
    "exm-mouse-liconn-ExPID72-synapse-20260407_RIM12_Homer1_Pan/crop-002_40XW009",
    "exm-mouse-liconn-ExPID72-synapse-20260407_RIM12_Homer1_Pan/crop-003_40XW010",
}

# 20 z-slices x 29 nm = 580 nm. Cannot hold an isotropic patch at the multi-scale ladder
# in any meaningful sense. It does fit at a single scale, so it is kept there.
DROP_THIN = {"em-mouse-Kasthuri15-ac3ac4-cortex/crop-004_ac4val_20slices"}

# CellMap datasets confirmed ingested and ready to use, 2026-08-24. Everything else under a
# `*-CellMap-*` parent is mid-ingestion and must not be trained on yet.
#
# This gate is not paranoia: presence on disk is NOT evidence of completion. In the two hours these
# configs were first built, data/ went 440 -> 450 -> 492 stores; three CellMap `crop-001_fullvol`
# volumes (374 G voxels) were deleted and replaced by 55 small GT crops; and one config generated
# mid-way acquired a dangling path. A volume can also be complete-looking and wrong -- the four
# stores whose root `multiscales` was overwritten by a `<label>.tmp` entry all turned out to be
# either mid-migration or awaiting it, and the only one still standing (jrc-fly-vnc-1) is excluded
# by this list.
#
# Update by asking the data owners, never by looking at the filesystem.
CELLMAP_READY = frozenset({
    "jrc-hela-2",
    "jrc-hela-3",
    "jrc-cos7-1a",
    "jrc-cos7-1b",
    "jrc-macrophage-2",
    "jrc-mus-nacc-1",
})


def cellmap_id(volume_name: str) -> str | None:
    """'em-human-CellMap-jrc-hela-2/crop-001' -> 'jrc-hela-2'. None if not a CellMap volume."""
    parent = volume_name.split("/", 1)[0]
    return parent.split("CellMap-", 1)[1] if "CellMap-" in parent else None


# Search margin. Used both to seed the coarsest resolution and as the step when backing
# off, so every axis ends strictly wider than the patch and no volume is left with a
# single valid patch centre (which would return one identical patch forever).
MARGIN = 1.25

# Default volume-sampling exponent. It changes no volume and no ladder, but it changes the
# distribution the model sees more than almost anything else here (the largest dataset goes
# from 73% of an epoch at 0.0 to 17% at 0.4), so it is encoded in the filename.
DEFAULT_SIZE_WEIGHTING_EXPONENT = 0.4

# Default output patch, overriding whatever the source config carried. Override with
# --patch. This is the single most consequential knob for which volumes survive: the
# coarsest rung needs patch * coarsest_resolution nm of extent on every axis, so doubling
# the patch doubles the size a volume must be to qualify, and halves the ladders assigned
# to those that fall short. It is encoded in the output filename.
DEFAULT_PATCH = 256

VARIANTS = {
    "multiscale": {
        "resolutions": [[8, 8, 8], [16, 16, 16], [32, 32, 32]],
        "drop_thin": True,
        "blurb": "multi-scale (8/16/32 nm) — MAE / MUViT",
    },
    "singlescale": {
        "resolutions": [[8.0, 8.0, 8.0]],
        "drop_thin": False,
        "blurb": "single scale (8 nm) — SimMIM / DINOv3",
    },
}

# Global keys emitted before the volume list, most-consulted first.
GLOBAL_ORDER = [
    "size_weighting_exponent", "resolutions", "resolution_sampling", "patch_size",
    "output_axes", "samples_per_epoch", "sampling", "overlap", "sample_windows",
    "chunk_aligned", "bbox_mode", "image_dtype", "cache_bytes", "file_io_concurrency",
]


def out_name(variant: str, patch: int, size_exp: float, *,
             prefix: str = "lmd_pretraining", min_voxels: int = 0, tag: str = "") -> str:
    """Output filename.

    Encodes every setting that changes what a model trains on, so that grabbing a config
    by name tells you what you are getting: the scale ladder (variant), the patch size
    (which volumes fit and what ladder the rest get), and the sampling exponent (which
    shifts the largest dataset's share of an epoch from 73% at 0.0 to 17% at 0.4).

    Deliberately NOT encoded: samples_per_epoch and cache_bytes, which are bookkeeping and
    infrastructure and change nothing about the distribution the model sees.

    "sizeexp" rather than "exp" because `exp_factor` means expansion factor throughout
    this corpus and the two must not be confused.

    `prefix` and `min_voxels` default to the values that reproduce the original two configs
    verbatim, so adding them did not rename anything already committed.
    """
    floor = f"_min{min_voxels / 1e9:g}Gvox" if min_voxels else ""
    extra = f"_{tag}" if tag else ""
    return f"{prefix}_{variant}{floor}{extra}_patch{patch}_sizeexp{size_exp:g}.yaml"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def miao_version() -> str:
    """Version of the miao that is actually imported.

    Deliberately prefers the pyproject.toml next to the imported package over
    importlib.metadata, because miao is commonly used from a source checkout via
    PYTHONPATH while an older copy is pip-installed — in which case the installed
    metadata reports the wrong version.
    """
    import re

    import miao

    root = Path(miao.__file__).resolve().parents[2]
    pyproject = root / "pyproject.toml"
    if pyproject.exists():
        m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(), re.M)
        if m:
            return m.group(1)
    try:
        from importlib.metadata import version

        return version("miao-io")
    except Exception:  # noqa: BLE001
        return "unknown"


def require_miao() -> str:
    """Fail fast unless the imported miao can produce a correct config.

    An old miao does not error on this corpus -- it silently ignores the group-level
    OME transform (so every ExM volume resolves 15-32x too coarse and gets a different
    ladder) and drops `size_weighting_exponent` as an unknown key. The result is a
    plausible, wrong config.

    This is easy to hit by accident: Python silently ignores a PYTHONPATH entry that
    does not exist, so pointing at a checkout on another machine, a deleted directory,
    or node-local /tmp falls back to whatever is pip-installed, with no warning.

    `size_weighting_exponent` landed after outer-transform support, so its presence
    implies both.
    """
    import miao
    from miao.config import MiaoConfig

    version = miao_version()
    if "size_weighting_exponent" not in MiaoConfig.model_fields:
        raise SystemExit(
            f"miao at {miao.__file__} (version {version}) is too old to generate these "
            "configs: MiaoConfig has no `size_weighting_exponent`, which means it also "
            "predates group-level OME transform support.\n\n"
            "Generating anyway would silently produce a wrong config -- every ExM volume "
            "would resolve 15-32x too coarse and be given a different ladder.\n\n"
            "Install miao >= 0.3.0, or point PYTHONPATH at a 0.3.0+ checkout. Note that "
            "Python ignores a PYTHONPATH entry that does not exist, so check that the "
            "path above is the one you intended."
        )
    return version


def try_build(vol: dict, globals_: dict) -> tuple[bool, np.ndarray | None, str | None]:
    """Construct one volume alone. Returns (ok, per-axis centre span, stored dtype)."""
    from miao.config import MiaoConfig
    from miao.dataset import VolumeDataset

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ds = VolumeDataset(MiaoConfig(volumes=[vol], **globals_))
    except Exception:  # noqa: BLE001 — any failure means "does not fit"
        return False, None, None
    vi = ds._volumes[0]
    return True, vi.max_center - vi.min_center, str(vi.image_dtype)


def volume_metrics(vol: dict) -> tuple[int, int, str] | None:
    """(level-0 spatial voxel count, channel count, spatial-axis string) from OME metadata.

    Measured rather than looked up in a name list. The hand-maintained DROP_CHANNEL set below
    predates this and only covers the volumes that were known in August 2026; a source file that
    widens to the whole of data/ brings in stores nobody enumerated, and a 3-channel one slipping
    through does not fail at config time -- it fails at a random early training step inside
    default_collate, pointing at the collate function rather than the config.
    """
    from miao.axes import spatial_indices
    from miao.zarr_meta import read_ome_metadata

    try:
        m = read_ome_metadata(vol["path"], vol["image_key"], vol["zarr_version"], None)
    except Exception:  # noqa: BLE001
        return None
    axes = "".join(m.axis_names)
    shape = list(m.scales[0].shape)
    idx = spatial_indices(axes)
    nvox = 1
    for i in idx:
        nvox *= int(shape[i])
    nch = int(shape[axes.index("c")]) if "c" in axes else 1
    return nvox, nch, "".join(axes[i] for i in idx)


def effective_extent(vol: dict) -> np.ndarray | None:
    """Level-0 physical extent per spatial axis in nm, as miao resolves it.

    Only a seed for the search below; the search itself is what decides.
    """
    from miao.axes import spatial_indices
    from miao.zarr_meta import read_ome_metadata

    try:
        m = read_ome_metadata(vol["path"], vol["image_key"], vol["zarr_version"], None)
    except Exception:  # noqa: BLE001
        return None
    idx = spatial_indices("".join(m.axis_names))
    shape = np.array(m.scales[0].shape, dtype=np.float64)[idx]
    voxel = np.array(m.scales[0].scale_factors, dtype=np.float64)[idx]
    return shape * voxel


def ladder(coarsest: float, n_scales: int) -> list[list[float]]:
    """Octave ladder ending at `coarsest`: [r/2^(n-1), ..., r/2, r], isotropic."""
    return [[round(coarsest / 2 ** (n_scales - 1 - i), 6)] * 3 for i in range(n_scales)]


def ladder_for(vol: dict, globals_: dict, patch: int) -> list[list[float]] | None:
    """Coarsest octave ladder that fits with a strictly positive centre span everywhere."""
    n = len(globals_["resolutions"])
    limit = float(max(max(r) for r in globals_["resolutions"]))
    ext = effective_extent(vol)
    r = limit if ext is None else min(limit, float(ext.min()) / patch / MARGIN)
    for _ in range(60):
        if r <= 1e-6:
            return None
        cand = ladder(r, n)
        ok, span, _ = try_build(dict(vol, resolutions=cand), globals_)
        if ok and np.all(span > 0):
            return cand
        r /= MARGIN
    return None


def exclude_names(path: Path | None) -> frozenset[str]:
    """Volume names to hold out, from a YAML `volumes:` list or a bare newline-separated list."""
    if path is None:
        return frozenset()
    raw = yaml.safe_load(path.read_text())
    if isinstance(raw, dict) and "volumes" in raw:
        return frozenset(v["name"] if isinstance(v, dict) else v for v in raw["volumes"])
    if isinstance(raw, list):
        return frozenset(raw)
    return frozenset(line.strip() for line in path.read_text().splitlines() if line.strip())


def build(variant: str, patch_size: int, size_weighting_exponent: float,
          source: Path = SOURCE, windows_path: Path = WINDOWS,
          min_voxels: int = 0, exclude: frozenset[str] = frozenset()) -> tuple[str, dict]:
    """Return (yaml text, stats) for one variant."""
    spec = VARIANTS[variant]
    cfg = yaml.safe_load(source.read_text())
    windows = yaml.safe_load(windows_path.read_text())

    globals_ = {k: v for k, v in cfg.items() if k != "volumes"}
    globals_["resolutions"] = spec["resolutions"]
    globals_["size_weighting_exponent"] = size_weighting_exponent
    globals_["patch_size"] = [patch_size] * 3
    patch = int(globals_["patch_size"][0])

    # `resolutions` is the only global the per-volume search varies; keep the rest fixed.
    probe_globals = {k: v for k, v in globals_.items() if k != "size_weighting_exponent"}

    kept: list[dict] = []
    dropped: list[tuple[str, str]] = []
    overridden: list[str] = []
    unwindowed: list[tuple[str, str]] = []

    for src_vol in cfg["volumes"]:
        # exp_factor: the zarrs encode the expansion in their group-level OME transform,
        # which miao >= 0.3.0 applies itself. Keeping it here would apply it twice.
        vol = {k: v for k, v in src_vol.items() if k != "exp_factor"}

        # Cheap gates before the metadata probe, which opens the store.
        if vol["name"] in exclude:
            dropped.append((vol["name"], "held out (evaluation set)"))
            continue
        cm = cellmap_id(vol["name"])
        if cm is not None and cm not in CELLMAP_READY:
            dropped.append((vol["name"], f"CellMap dataset {cm!r} not ingested yet"))
            continue

        metrics = volume_metrics(vol)
        if metrics is None:
            dropped.append((vol["name"], "OME metadata unreadable"))
            continue
        nvox, nch, sp_axes = metrics

        if nch != 1 or vol["name"] in DROP_CHANNEL:
            dropped.append((vol["name"], f"{nch}-channel (C={nch}), breaks default_collate"))
            continue
        if set(sp_axes) != set("xyz"):
            # miao's SPATIAL_CHARS is set("xyzt"), so a singleton OME time axis is treated as a
            # fourth spatial axis and `compute_permutation` then refuses it against an xyz
            # output_axes. Nothing in the config can override this -- VolumeConfig has no axes
            # field -- so it is a data-side fix (drop the length-1 t axis from the OME metadata).
            dropped.append((vol["name"], f"spatial axes {sp_axes!r}, not xyz -- miao cannot map it"))
            continue
        if nvox < min_voxels:
            dropped.append((vol["name"], f"{nvox / 1e9:.3f} G voxels < floor"))
            continue
        if spec["drop_thin"] and vol["name"] in DROP_THIN:
            dropped.append((vol["name"], "too thin for an isotropic patch at this ladder"))
            continue

        ok, span, dtype = try_build(vol, probe_globals)
        if not (ok and np.all(span > 0)):
            lad = ladder_for(vol, probe_globals, patch)
            if lad is None:
                dropped.append((vol["name"], "no feasible ladder"))
                continue
            vol["resolutions"] = lad
            overridden.append(vol["name"])
            _, _, dtype = try_build(vol, probe_globals)

        if vol["name"] in windows:
            vol.update(windows[vol["name"]])
        elif dtype is not None and dtype != "uint8":
            # miao's default path divides by iinfo(dtype).max. That is only correct for
            # data that fills its container; 16-bit volumes here hold ~9-13 bits, so it
            # crushes them ~122x relative to the uint8 volumes. Refuse rather than ship
            # a silently mis-scaled volume.
            unwindowed.append((vol["name"], dtype))
        kept.append(vol)

    # Typo guard for CELLMAP_READY: a misspelt name drops a whole dataset silently, so say so.
    # A warning rather than an error, and skipped entirely when the source carries no CellMap
    # volumes at all -- the retired lmvd source was one such (it predated the CellMap ingest),
    # and making this fatal broke `--check` on two configs it had no bearing on.
    seen_cellmap = {cellmap_id(v["name"]) for v in cfg["volumes"]}
    seen_cellmap.discard(None)
    absent = CELLMAP_READY - seen_cellmap
    if seen_cellmap and absent:
        warnings.warn(
            f"CELLMAP_READY names {sorted(absent)} which do not appear in {source.name}. "
            f"If that is a typo the dataset is being dropped silently. Present: "
            f"{sorted(seen_cellmap)}",
            stacklevel=2,
        )

    if unwindowed:
        lines = "\n".join(f"    {n}  ({d})" for n, d in unwindowed)
        raise SystemExit(
            f"{len(unwindowed)} volume(s) are not uint8 but have no entry in "
            f"{WINDOWS.relative_to(REPO)}:\n{lines}\n\n"
            "miao would normalize these by dividing by the dtype maximum, which for a "
            "16-bit container holding ~9-13 bits of signal crushes contrast by ~100x "
            "relative to the uint8 volumes. Derive a [p0.1, p99.9] window for each (see "
            "README) and add it, or drop the volume."
        )

    ordered = {k: globals_[k] for k in GLOBAL_ORDER if k in globals_}
    ordered.update({k: v for k, v in globals_.items() if k not in ordered})

    held = [n for n, why in dropped if why == "held out (evaluation set)"]
    header = [
        f"# lmd-v0.0.1 miao pretraining config — {spec['blurb']}",
        "#",
        "# GENERATED FILE — do not edit by hand. Regenerate with:",
        f"#   python generators/build_configs.py --variant {variant} --patch {patch_size}"
        f" --size-weighting-exponent {size_weighting_exponent:g}",
        "# and verify a committed config still matches its generator with:",
        "#   python generators/build_configs.py --check",
        "#",
        f"# generator     generators/build_configs.py  sha256:{sha256(Path(__file__))}",
        f"# source        {source.relative_to(REPO) if REPO in source.parents else source}"
        f"  sha256:{sha256(source)}",
        f"# windows       {windows_path.relative_to(REPO) if REPO in windows_path.parents else windows_path}"
        f"  sha256:{sha256(windows_path)}",
        f"# size floor    {min_voxels / 1e9:g} G level-0 spatial voxels" if min_voxels else "# size floor    none",
        f"# miao          {miao_version()}",
        "#",
        (f"# {len(held)} volume(s) HELD OUT as an evaluation set, so a model pretrained here has"
         f" never seen them." if held else "# no volumes held out"),
        "#",
        f"# {len(kept)} volumes, {len(overridden)} with a per-volume `resolutions` override,",
        f"# {sum(1 for v in kept if 'normalize_min' in v)} with an intensity window,"
        f" {len(dropped)} dropped.",
        "# See README.md for what each transformation does and why.",
    ]
    body = (
        "\n".join(header) + "\n\n"
        + "# ---------------------------------------------------------------------------\n"
        + "# Global settings — apply to every volume unless overridden per volume below.\n"
        + "# ---------------------------------------------------------------------------\n"
        + yaml.safe_dump(ordered, sort_keys=False, default_flow_style=False)
        + "\n# ---------------------------------------------------------------------------\n"
        + f"# Volumes ({len(kept)}). Per-volume keys override the globals above.\n"
        + "# ---------------------------------------------------------------------------\n"
        + yaml.safe_dump({"volumes": kept}, sort_keys=False, default_flow_style=False)
    )
    return body, {"kept": len(kept), "dropped": dropped, "overridden": len(overridden)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", choices=[*VARIANTS, "all"], default="all")
    ap.add_argument("--patch", type=int, default=DEFAULT_PATCH,
                    help=f"cubic output patch size in voxels (default {DEFAULT_PATCH}). "
                         "Decides which volumes fit and what ladder the rest get, so it "
                         "is encoded in the output filename.")
    ap.add_argument("--size-weighting-exponent", type=float,
                    default=DEFAULT_SIZE_WEIGHTING_EXPONENT,
                    help=f"volume-sampling exponent (default {DEFAULT_SIZE_WEIGHTING_EXPONENT}). "
                         "Changes no volume or ladder, but strongly changes the sampled "
                         "distribution, so it is encoded in the output filename.")
    ap.add_argument("--source", type=Path, default=SOURCE,
                    help=f"volume list to select from (default {SOURCE.name})")
    ap.add_argument("--windows", type=Path, default=WINDOWS,
                    help=f"per-volume intensity window registry (default {WINDOWS.name})")
    ap.add_argument("--exclude", type=Path, default=None,
                    help="YAML/text file listing volume names to drop, one per line or as a "
                         "`volumes:` list. Use to hold an evaluation set out of pretraining.")
    ap.add_argument("--tag", default="",
                    help="extra token in the output filename, e.g. 'noeval'")
    ap.add_argument("--min-voxels", type=float, default=1e9,
                    help="drop volumes with fewer than this many level-0 spatial voxels. "
                         "Encoded in the output filename. The default reproduces the committed "
                         "configs, so a bare --check validates them.")
    ap.add_argument("--prefix", default="lmd_pretraining",
                    help="output filename prefix (default lmd_pretraining)")
    ap.add_argument("--outdir", type=Path, default=REPO)
    ap.add_argument("--check", action="store_true",
                    help="regenerate and compare against the committed files; write nothing")
    args = ap.parse_args()

    version = require_miao()
    if not args.check:
        print(f"miao {version}")

    variants = list(VARIANTS) if args.variant == "all" else [args.variant]
    failed = False

    for variant in variants:
        text, stats = build(variant, args.patch, args.size_weighting_exponent,
                            source=args.source, windows_path=args.windows,
                            min_voxels=int(args.min_voxels), exclude=exclude_names(args.exclude))
        out = args.outdir / out_name(variant, args.patch, args.size_weighting_exponent,
                                     prefix=args.prefix, min_voxels=int(args.min_voxels),
                                     tag=args.tag)

        if args.check:
            if not out.exists():
                print(f"MISSING  {out}")
                failed = True
                continue
            # Compare parsed content, so header/formatting churn is not a failure.
            same = yaml.safe_load(out.read_text()) == yaml.safe_load(text)
            print(f"{'OK      ' if same else 'DRIFTED '} {out.name}"
                  f"  ({stats['kept']} volumes, {stats['overridden']} overrides)")
            failed |= not same
        else:
            out.write_text(text)
            print(f"wrote {out}  ({stats['kept']} volumes, {stats['overridden']} overrides,"
                  f" {len(stats['dropped'])} dropped)")
            for name, why in stats["dropped"]:
                print(f"    dropped  {name[:64]:66s} {why}")

    if args.check and failed:
        print("\nA committed config no longer matches its generator.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
