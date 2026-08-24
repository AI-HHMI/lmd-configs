#!/usr/bin/env python3
"""Generate the instance-segmentation evaluation config for lmd-v0.0.1.

    python generators/build_eval_config.py            # write it
    python generators/build_eval_config.py --check    # regenerate and diff; write nothing

Output: evals/v1/instance_seg/lmd_instance_seg_eval_<variant>_patch<N>.yaml

Inputs, both committed and both produced by their own generator (never hand-edited):

    source/gt_regions.json    generators/measure_gt_regions.py    whole-volume GT extents
    source/gt_subboxes.json   generators/measure_gt_subboxes.py   centred sub-boxes of the
                                                                  volumes too large to score whole

What this config is for
-----------------------
Scoring an instance segmentation of *cells / neurons*. That constrains the volume list far more
than the pretraining config's size floor does, and in three ways that are easy to get wrong:

1. **Ground truth, not predictions.** `auto_pred-cell-*` labels exist on several volumes and are
   model output; using them would score a model against another model. Only `public_gt-*`,
   `manual_gt-*` and `proofread-*` qualify.

2. **Instances, not a semantic mask.** The CellMap `public_gt-cell-*_whole_cell_mask` labels sound
   right and are not: `jrc-cos7-1b` has exactly **one** connected label over 99.2% of the volume.
   That scores a foreground/background task, not an instance task.

3. **The annotated region, not the volume.** Several volumes annotate an offset sub-box. Measured
   GT foreground inside the *central* 256^3 block is 0.0% for both LICONN DG and hippocampus --
   their annotation sits elsewhere entirely. Naming those volumes without a `bounding_box` would
   fill the eval with unlabelled space scored as background, and the resulting number would look
   plausible while measuring almost nothing. Every entry here carries the measured box.

Selection rule
--------------
A volume is included when its GT region is (a) genuine instance GT, (b) at least MIN_FG dense
inside the region actually evaluated, and (c) affordable. Density is the load-bearing test: an
eval region that is mostly unannotated cannot be scored without a validity mask, and nothing in
this corpus ships one.

Budget. Whole-cube affinity prediction at patch 256 / stride 128 runs about 1-2 h per 12 G voxels
on one H100, plus CPU segmentation and scoring. Volumes are evaluated independently, so wall-clock
is the largest entry when run in parallel and the sum when run serially; BUDGET_GVOX caps the sum
so that even a serial run stays in the "a few hours" the eval was asked to fit.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parents[1]
REGIONS = REPO / "source" / "gt_regions.json"
SUBBOXES = REPO / "source" / "gt_subboxes.json"
# Not "neuron_instance_seg": the selection criterion is a CELL instance label
# (`*_gt-cell-*`, `proofread-cell-*`), not a neuron-specific one. Every volume that currently
# passes the gates happens to be neural tissue, but two rejected candidates (jrc-cos7-1b,
# jrc-mus-nacc-1) are not, and they were rejected for being semantic whole-cell masks rather than
# for their cell type. The narrower name would silently become wrong the first time a non-neuronal
# volume qualifies. chend's hand-written drafts remain under evals/v1/neuron_instance_seg/.
OUTDIR = REPO / "evals" / "v1" / "instance_seg"

DEFAULT_PATCH = 256

# Scale ladders, mirroring build_configs.py so an eval matches the pretraining config a model was
# trained under. A multiscale model consumes an L-scale stack, so the ladder is part of the model's
# input contract, not a preference -- MUViT cannot be evaluated by a single-scale loader at all.
#
# The label is NOT single-scale: miao returns one label per rung, so a 3-scale eval yields
# img (L, C, X, Y, Z) and label (L, X, Y, Z) with L=3. Measured, not assumed -- an earlier version
# of this comment claimed a single shared label and was wrong.
#
# Consequence for scoring: take **rung 0**, the finest, which is the one whose geometry matches the
# single-scale eval and the stored GT. The coarser label rungs cover a larger physical extent
# (which is why the per-patch instance count rises from ~102 to ~1526 on zebrafish) and are context
# for the model, not targets. Scoring rung 2 by accident would silently measure a different task on
# a different extent, and nERL is not comparable across extents.
VARIANTS = {
    "singlescale": {
        "resolutions": [[8.0, 8.0, 8.0]],
        "blurb": "single scale (8 nm) -- SimMIM / DINOv3",
    },
    "multiscale": {
        "resolutions": [[8.0, 8.0, 8.0], [16.0, 16.0, 16.0], [32.0, 32.0, 32.0]],
        "blurb": "multi-scale (8/16/32 nm) -- MAE / MUViT",
    },
}
MIN_FG = 0.30                          # GT foreground fraction required inside the eval region
BUDGET_GVOX = 25.0                     # total level-0 voxels across all entries
                                       # ~3 h of prediction run serially, ~1.5 h in
                                       # parallel (largest single entry is 8.4 G)

DATA = "/groups/miaai/miaai/lmd-v0.0.1/data"

# Curated entries. `key` indexes gt_regions.json (whole volume) or gt_subboxes.json (sub-box).
# Every one is here for a reason that is not "it was available": the set spans three imaging
# modalities, four specimens and 6-40 nm voxels, because an eval that is all one modality cannot
# distinguish a model that generalises from one that has memorised a preparation.
ENTRIES = [
    # key, source, short name, blurb
    ("em-mouse-Kasthuri15-ac3ac4-cortex/crop-001_ac3_100slices", "regions",
     "kasthuri15_ac3", "mouse cortex, ATUM-ssTEM 6x6x29 nm. The classic public benchmark."),
    ("em-mouse-Kasthuri15-ac3ac4-cortex/crop-002_ac4_100slices", "regions",
     "kasthuri15_ac4", "mouse cortex, ATUM-ssTEM 6x6x29 nm. Second Kasthuri block."),
    ("em-zebrafish-fish2/crop-003_quadcube1_x23908_y18314_z0", "regions",
     "zebrafish_fish2_quadcube1", "zebrafish brain EM, 8x8x7.5 nm, near-isotropic."),
    ("em-zebrafish-fish2/crop-001_doublecube1_x52000_y42500_z0", "regions",
     "zebrafish_fish2_doublecube1", "zebrafish brain EM, 8x8x7.5 nm. Densest instance count."),
    ("exm-mouse-liconn-cortex-20250822_ExPID09_2ndGel_30percentSucrose-Glycerol_40XW_003/crop-001",
     "regions", "liconn_mouse_cortex", "mouse cortex LICONN ExM, ~10x10x25 nm effective."),
    ("exm-mouse-liconn-DG-20250809_ExPID19-02_2ndGel_C5_Atto488_40XW_002/crop-001", "regions",
     "liconn_mouse_dg", "mouse dentate gyrus LICONN ExM. Annotation is an offset sub-box."),
    ("exm-mouse-liconn-hippocampus-202507013_ExPID10-02_2percentAA_S2_Atto488_40XW_004/crop-001",
     "regions", "liconn_mouse_hippocampus",
     "mouse hippocampus CA1 LICONN ExM. Annotation is an offset sub-box."),
    # Too large to score whole; a centred sub-box of the same proofread GT. Included only if the
    # probe found the sub-box dense enough -- see the MIN_FG gate below.
    ("em-drosophila-flyem-hemibrain/crop-001_EllipsoidBody_x24000_y23000_z17000", "subboxes",
     "hemibrain_ellipsoid_body",
     "Drosophila central brain EM, 8 nm isotropic. The corpus is Drosophila-heavy for "
     "pretraining, and this is the only Drosophila instance GT dense enough to score."),
    ("em-mouse-MICrONS-minnie65/crop-001", "subboxes", "microns_minnie65",
     "mouse visual cortex EM, 8x8x40 nm. Highest instance count in the corpus."),
    ("exm-mouse-liconn-ExPID82-1/crop-002_sub", "subboxes", "liconn_expid82",
     "mouse LICONN ExM at connectomic scale, dense agglomerated GT."),
]

# Volumes deliberately NOT included, recorded so the next person does not re-derive the reason.
REJECTED = [
    ("exm-drosophila-flyliconn-FlyID10-.../crop-001_normalized",
     "manual_gt-cell-combined is only 1.7% dense inside its own bounding box -- a handful of "
     "traced neurons in a large box, not a dense segmentation. Excellent for inter-annotator "
     "agreement (three independent annotators ship alongside), unusable for a dense instance "
     "score without a validity mask."),
    ("em-various-CellMap-jrc-cos7-1b, jrc-cos7-1a, jrc-mus-nacc-1",
     "public_gt-cell-*_whole_cell_mask is a semantic whole-cell mask: jrc-cos7-1b holds ONE "
     "label over 99.2% of the volume. Not an instance task."),
    ("em-hydra-zhang2025 (3 crops), em-drosophila-flyem-hemibrain crop-002/crop-003",
     "190-1331 G voxels each. Affordable only as sub-boxes; hemibrain is already represented by "
     "crop-001, and Hydra would add a fourth specimen at a cost the budget does not allow."),
    ("volumes carrying only auto_pred-cell-* labels",
     "model output, not ground truth: scoring against it measures agreement with another "
     "segmentation, not with an annotator."),
]


# Shared with build_configs.py so the two cannot drift: only these CellMap datasets are ingested.
# No entry below is currently CellMap, but ENTRIES is hand-curated and the next addition might be.
from build_configs import CELLMAP_READY, cellmap_id  # noqa: E402

MARGIN = 1.25   # same as build_configs.py: leave room to move, never a single valid centre


def ladder_for_region(vol: dict, globals_: dict, n_scales: int, coarsest: float):
    """Coarsest octave ladder this volume's *bounding box* can hold, or None.

    Same idea as build_configs.ladder_for, but the binding extent is the annotated region rather
    than the whole volume -- which is the whole difficulty of a multiscale eval. `bounding_box`
    must contain the coarsest window's read extent, not just the patch centre, so a 3-rung 8/16/32
    ladder at patch 256 demands 8192 nm on every axis. Measured against the real regions, six of
    eight fail that: Kasthuri is 100 z-slices x 29 nm = 2900 nm thick, and the LICONN boxes are
    ~4.8 um. Those are facts about the specimens, not about the config.

    Shifting the ladder finer keeps the volume and keeps the eval's volume list identical across
    variants -- which is the point, since an eval whose membership depends on the model's scale
    ladder cannot compare models across ladders. The cost is upsampling, reported per volume in the
    generated header so it is visible rather than implied.
    """
    r = coarsest
    for _ in range(60):
        if r <= 1e-6:
            return None
        cand = [[round(r / 2 ** (n_scales - 1 - i), 6)] * 3 for i in range(n_scales)]
        ok, _dtype, _delivered, _msg = try_build(dict(vol, resolutions=cand), globals_)
        if ok:
            return cand
        r /= MARGIN
    return None


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def miao_version() -> str:
    """Version of the miao actually imported. Same rule as build_configs.py: prefer the
    pyproject.toml beside the imported package, because miao is commonly used from a source
    checkout via PYTHONPATH while an older copy is pip-installed and reports the wrong version.
    `miao` has no __version__ attribute, so reading one gives "unknown" every time."""
    import re

    import miao

    pyproject = Path(miao.__file__).resolve().parents[2] / "pyproject.toml"
    if pyproject.exists():
        m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(), re.M)
        if m:
            return m.group(1)
    try:
        from importlib.metadata import version
        return version("miao-io")
    except Exception:  # noqa: BLE001
        return "unknown"


PATCH_PROBES = 4          # patches drawn per volume for the delivered-instances gate
MIN_INSTANCES = 5         # distinct ids a patch must carry to be scoreable


def try_build(vol: dict, globals_: dict):
    """Construct one volume and draw real patches from it.

    Returns (ok, dtype, median distinct instances per patch, message).

    Drawing patches is not belt-and-braces: a `bounding_box` can be well formed, inside the volume
    and measurably dense, and the volume can still deliver unusable labels. `microns_minnie65` did
    exactly that -- 50-120 distinct ids in an eval-sized window read straight from the store, but
    exactly ONE after miao returned it.

    The cause is worth stating because it will recur. miao resamples labels through a float32 path
    and casts back, so the returned tensor is torch.int64 and looks fine. float32 holds ~7
    significant decimal digits; MICrONS segment ids are ~8.6e17 and share their leading 9 digits,
    so every one of them lands on the same float32 and comes back as 864691128455135232. Verified
    independently: `np.array([864691135975739203, 864691136008422572, 864691135616769129],
    dtype=np.int64).astype(np.float32).astype(np.int64)` yields that value three times.

    So the gate is triggered by (labels need resampling) AND (ids exceed float32's exact-integer
    range, 2**24). Anisotropic connectomics volumes with 64-bit segment ids hit both. Checking the
    dtype cannot catch it; only counting delivered instances can.
    """
    from miao.config import MiaoConfig
    from miao.dataset import VolumeDataset
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ds = VolumeDataset(MiaoConfig(volumes=[vol], **globals_))
    except Exception as e:  # noqa: BLE001
        return False, None, 0, f"{type(e).__name__}: {e}"

    vi = ds._volumes[0]
    dtype = str(vi.image_dtype)
    if not np.all((vi.max_center - vi.min_center) > 0):
        return False, dtype, 0, "no room to move: the bounding box admits a single patch centre"

    counts = []
    try:
        for i in range(PATCH_PROBES):
            with contextlib.redirect_stdout(io.StringIO()):
                sample = ds[i]
            lab = sample.get("label")
            if lab is None:
                return False, dtype, 0, f"no label returned (keys {sorted(sample)})"
            arr = lab.numpy() if hasattr(lab, "numpy") else np.asarray(lab)
            uniq = np.unique(arr)
            counts.append(int(len(uniq) - (1 if 0 in uniq else 0)))
    except Exception as e:  # noqa: BLE001
        return False, dtype, 0, f"sampling failed: {type(e).__name__}: {e}"

    return True, dtype, int(np.median(counts)), ""


def build(patch: int, variant: str = "singlescale") -> tuple[str, dict]:
    regions = json.loads(REGIONS.read_text())
    subboxes = json.loads(SUBBOXES.read_text()) if SUBBOXES.is_file() else {}
    windows = yaml.safe_load((REPO / "source" / "normalize_windows.yaml").read_text())
    src = {v["name"]: v for v in
           yaml.safe_load((REPO / "source" / "lmd_all_source.yaml").read_text())["volumes"]}

    spec = VARIANTS[variant]
    globals_ = {
        "resolutions": spec["resolutions"],
        "patch_size": [patch] * 3,
        "output_axes": "lcxyz",
        "samples_per_epoch": 1000,
    }

    kept, skipped, overridden, total_g = [], [], [], 0.0
    for key, which, short, blurb in ENTRIES:
        table = regions if which == "regions" else subboxes
        rec = table.get(key)
        if rec is None:
            skipped.append((short, f"no measurement in source/gt_{which}.json"))
            continue
        if rec["fg"] < MIN_FG:
            skipped.append((short, f"GT only {100*rec['fg']:.1f}% dense inside the region "
                                   f"(threshold {100*MIN_FG:.0f}%)"))
            continue
        if total_g + rec["gvox"] > BUDGET_GVOX:
            skipped.append((short, f"{rec['gvox']:.1f} G voxels would exceed the "
                                   f"{BUDGET_GVOX:.0f} G budget"))
            continue

        cm = cellmap_id(key)
        if cm is not None and cm not in CELLMAP_READY:
            skipped.append((short, f"CellMap dataset {cm!r} not ingested yet"))
            continue

        base = src[key]
        vol = {
            "name": short,
            "path": base["path"],
            "image_key": base["image_key"],
            "label_key": f"labels/{rec['label']}",
            "zarr_version": base["zarr_version"],
            "bounding_box": rec["bbox_xyz"],
        }
        if key in windows:
            vol.update(windows[key])

        ok, dtype, delivered, msg = try_build(vol, globals_)
        if not ok:
            lad = ladder_for_region(vol, globals_, len(spec["resolutions"]),
                                    float(max(max(r) for r in spec["resolutions"])))
            if lad is None:
                skipped.append((short, msg))
                continue
            vol["resolutions"] = lad
            overridden.append(short)
            ok, dtype, delivered, msg = try_build(vol, globals_)
            if not ok:
                skipped.append((short, msg))
                continue
        if dtype is not None and dtype != "uint8" and key not in windows:
            skipped.append((short, f"{dtype} with no intensity window; derive one first"))
            continue
        if delivered < MIN_INSTANCES:
            skipped.append((short, f"miao delivers a median of {delivered} instance(s) per patch "
                                   f"(need {MIN_INSTANCES}) despite {rec['instances']:,} measured "
                                   f"in the region -- see try_build's docstring; labels are being "
                                   f"destroyed in transit, not missing from the store"))
            continue

        vol["_comment"] = blurb
        vol["_gt_density"] = round(float(rec["fg"]), 4)
        vol["_instances"] = int(rec["instances"])
        vol["_gvoxels"] = round(float(rec["gvox"]), 3)
        vol["_delivered"] = delivered
        kept.append(vol)
        total_g += rec["gvox"]

    # Strip the annotation keys into comments: miao 0.3.0 sets extra="forbid", so any key it does
    # not know raises. That is also why this config carries no task/metric/split fields, unlike the
    # hand-written drafts alongside it -- those do not load.
    notes = {v["name"]: (v.pop("_comment"), v.pop("_gt_density"), v.pop("_instances"),
                         v.pop("_gvoxels"), v.pop("_delivered")) for v in kept}

    header = [
        f"# lmd-v0.0.1 — instance-segmentation evaluation set (cells / neurons) — {spec['blurb']}",
        "#",
        "# GENERATED FILE — do not edit by hand. Regenerate with:",
        f"#   python generators/build_eval_config.py --variant {variant} --patch {patch}",
        "#   python generators/build_eval_config.py --check      # verify, write nothing",
        "#",
        f"# generator     generators/build_eval_config.py  sha256:{sha256(Path(__file__))}",
        f"# regions       source/gt_regions.json  sha256:{sha256(REGIONS)}",
        f"# subboxes      source/gt_subboxes.json  sha256:{sha256(SUBBOXES)}"
        if SUBBOXES.is_file() else "# subboxes      (absent)",
        f"# miao          {miao_version()}",
        "#",
        f"# {len(kept)} volumes, {total_g:.1f} G level-0 voxels total,"
        f" {len(overridden)} with a per-volume ladder override.",
        "#",
        "# Every entry carries a `bounding_box`: it is the MEASURED non-zero extent of the label,",
        "# in image level-0 voxels, xyz order. It is not a crop for speed — several volumes",
        "# annotate an offset sub-box, and LICONN DG and hippocampus have 0.0% GT foreground in",
        "# their own central 256^3 block. Without the box the eval scores unannotated space as",
        "# background and returns a plausible-looking number that means nothing.",
        "#",
        "# There are deliberately NO task / metric / split keys. miao 0.3.0 sets extra=\"forbid\",",
        "# so a config carrying them raises on load rather than being ignored.",
        "#",
        "# Contents:",
    ]
    for v in kept:
        blurb, dens, inst, gv, deliv = notes[v["name"]]
        header.append(f"#   {v['name']:28s} {gv:7.3f} G  {100*dens:5.1f}% GT  "
                      f"{inst:>7,} instances  ~{deliv} per patch")
        header.append(f"#     {blurb}")
        if "resolutions" in v:
            lad = [r[0] for r in v["resolutions"]]
            header.append(f"#     ladder shifted to {lad} nm -- its bounding box cannot hold the "
                          f"default coarsest rung")
    if skipped:
        header += ["#", "# Excluded by the generator's own gates:"]
        header += [f"#   {n:28s} {why}" for n, why in skipped]
    header += ["#", "# Excluded by hand, with cause:"]
    for what, why in REJECTED:
        header.append(f"#   {what}")
        for line in _wrap(why, 92):
            header.append(f"#     {line}")

    body = (
        "\n".join(header) + "\n\n"
        + yaml.safe_dump(globals_, sort_keys=False, default_flow_style=False)
        + "\n" + yaml.safe_dump({"volumes": kept}, sort_keys=False, default_flow_style=False)
    )
    return body, {"kept": len(kept), "skipped": skipped, "gvox": total_g}


def _wrap(text: str, width: int) -> list[str]:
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--patch", type=int, default=DEFAULT_PATCH)
    ap.add_argument("--variant", choices=[*VARIANTS, "all"], default="singlescale")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    variants = list(VARIANTS) if args.variant == "all" else [args.variant]
    failed = False
    for variant in variants:
        failed |= _one(variant, args)
    return 1 if failed else 0


def _one(variant: str, args) -> bool:
    text, stats = build(args.patch, variant)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    out = OUTDIR / f"lmd_instance_seg_eval_{variant}_patch{args.patch}.yaml"

    if args.check:
        if not out.exists():
            print(f"MISSING  {out}")
            return True
        same = yaml.safe_load(out.read_text()) == yaml.safe_load(text)
        print(f"{'OK      ' if same else 'DRIFTED '} {out.name}  "
              f"({stats['kept']} volumes, {stats['gvox']:.1f} G voxels)")
        return not same

    out.write_text(text)
    print(f"wrote {out}")
    print(f"  {stats['kept']} volumes, {stats['gvox']:.1f} G level-0 voxels")
    for n, why in stats["skipped"]:
        print(f"  skipped  {n:28s} {why}")
    return False


if __name__ == "__main__":
    sys.exit(main())
