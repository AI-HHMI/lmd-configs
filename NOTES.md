# lmd-configs — detailed notes

Background, measurements and investigation record. See [README.md](README.md) for what a user of
these configs needs. Nothing here is required reading to *use* the configs; it is here so the
reasoning behind them, and the defects found along the way, are not lost.


`miao` dataset configs for the `lmd-v0.0.1` corpus at `/groups/miaai/miaai/lmd-v0.0.1/data`.

Checked out in place at `/groups/miaai/miaai/lmd-v0.0.1/configs`, so paths inside the configs resolve
against the sibling `data/` directory.

> **The `lmvd_*` configs and `source/lmvd_pretraining_source.yaml` were removed on 2026-08-25**,
> superseded by the `lmd_*` configs below. Everything about them in this file is kept as the
> record of how today's configs came to be — the intensity windows, the global settings and the
> `exp_factor` decision are all inherited from them. Recover any of the files with
> `git show cc8e9cb:<path>`. Sections describing them are written in the past tense from here on.

| file | purpose | volumes |
| --- | --- | --- |
| `lmvd_pretraining_multiscale_patch256_sizeexp0.4.yaml` *(removed)* | multi-scale config: 8/16/32 nm, for MAE / MUViT | 269 |
| `lmvd_pretraining_singlescale_patch256_sizeexp0.4.yaml` *(removed)* | single-scale config: 8 nm scale, for SimMIM / DINOv3 | 270 |
| `source/lmvd_pretraining_source.yaml` *(removed)* | the original source config (generator input) | 275 |
| `source/normalize_windows.yaml` | per-volume intensity windows (generator input) | 24 |
| `generators/build_configs.py` | produces both configs from the two source files | — |
| `generators/derive_windows.py` | derives a window for a volume that lacks one | — |

The filename encodes the most important arguments in the config, so grabbing a config by
name tells you what you are getting:

    <prefix>_<variant>[_min<N>Gvox]_patch<N>_sizeexp<A>.yaml

- **variant:** the scale ladder: `multiscale` (8/16/32 nm) or `singlescale` (8 nm)
- **patch:** decides which volumes fit and what ladder the rest are given
- **sizeexp:** `size_weighting_exponent`; shifts the largest dataset's share of an epoch from
  73.6% at `0.0` to 17.5% at `0.4`

## The `lmd_*` configs (2026-08-24): everything in `data/`, filtered by size

The `lmvd_*` configs above were built from `source/lmvd_pretraining_source.yaml`, a 275-volume
list that predated much of `data/`. The `lmd_*` configs are built from `source/lmd_all_source.yaml`,
which is a census of **all 440 `.zarr` stores actually present**, and select from it by a size floor
rather than by a hand-maintained list.

| file | purpose | volumes |
| --- | --- | --- |
| `lmd_pretraining_singlescale_min1Gvox_patch256_sizeexp0.4.yaml` | 8 nm — SimMIM / DINOv3 | 97 |
| `lmd_pretraining_multiscale_min1Gvox_patch256_sizeexp0.4.yaml` | 8/16/32 nm — MAE / MUViT | 97 |
| `source/lmd_all_source.yaml` | superset: all 440 stores (generator input) | 440 |
| `source/data_census.csv` | per-store shape / dtype / voxel size / labels | 440 |
| `generators/census_data_tree.py` | metadata-only census of `data/` -> the CSV | — |
| `generators/make_source.py` | CSV -> `source/lmd_all_source.yaml` | — |

    python generators/build_configs.py --variant all

`--source`, `--windows`, `--min-voxels` and `--prefix` originally defaulted to the values that
reproduced the two `lmvd_*` configs byte-for-byte, so adding those flags renamed and changed
nothing. When the `lmvd_*` configs were removed the defaults moved to the `lmd_*` set
(`source/lmd_all_source.yaml`, `1e9`, `lmd_pretraining`), so a bare `--check` validates what is
actually committed.

### What the size floor buys

**97 volumes, 14.3 T level-0 voxels** (both variants; the size floor decides membership, the
ladder does not). The size floor itself is nearly free: of the 440 stores in
`data/`, the 328 below 1 G voxels hold 0.08% of the corpus between them. The 106 shipped are what
survives *after* the multi-channel and axis gates as well — in particular the two `tczyx`
mirrorscope volumes, which alone hold 35.4 T (67% of everything above the floor) and are described
under "Two data-side defects" below. Making those two loadable would take the set from 14.3 T to
49.7 T.

The floor is not mainly a size decision, though:

- **Zero per-volume `resolutions` overrides** in the single-scale variant and **31** in the
  multi-scale one, against 137 and 224 for the corresponding `lmvd_` configs. Those overrides existed because the small crops cannot hold a 256^3
  patch at 8 nm, so the generator shifted their ladders finer and upsampled heavily. Every volume
  above 1 G voxels fits natively, so that whole mechanism goes unused.
- **Sampling spreads out.** Volume ESS 52.8 of 106, top volume 4.3% of an epoch. The old config
  sent 17.5% of every epoch to one parent dataset at the same `size_weighting_exponent`, because
  198 of its 275 entries were crops of a single dataset holding 0.19% of the content.
- 96 of 106 volumes read pyramid level 0; 8 read level 1 and 2 read level 2.

Validated by construction, not by inspection: all 97 build in miao 0.3.0, and a sample returns
`(1, 1, 256, 256, 256)` float32 in `[0, 1]` with std 0.240 (single-scale) or `(3, 1, 256, 256, 256)`
with std 0.234 (multi-scale). The multi-scale overrides are modest: median coarsest rung 22 nm
against the 32 nm default, median finest 5.5 nm against 8 nm.

### Only six CellMap datasets are usable

`build_configs.py` carries a `CELLMAP_READY` allowlist, confirmed with the data owners on
2026-08-24. Any volume under a `*-CellMap-*` parent not named there is dropped:

    jrc-hela-2   jrc-hela-3   jrc-cos7-1a   jrc-cos7-1b   jrc-macrophage-2   jrc-mus-nacc-1

The remaining seven CellMap datasets are mid-ingestion and hold 2.60 T voxels between them —
`jrc-fly-mb-1a` (971 G), `jrc-ctl-id8-1` (710 G), `jrc-sum159-1` (342 G), `jrc-jurkat-1` (257 G),
`jrc-mus-kidney-glomerulus-2` (194 G), `jrc-sum159-4` (75 G), `jrc-fly-vnc-1` (47 G). Excluding them
costs 15.4% of the corpus and takes the config from 104 volumes to 97.

**Presence on disk is not evidence of completion, which is why this is a hand-maintained list and
not a filesystem test.** In the two hours these configs were first built, `data/` went
440 -> 450 -> 492 stores; three CellMap `crop-001_fullvol` volumes (374 G voxels) were deleted and
replaced by 55 small organelle-GT crops; and a config generated part-way through acquired a dangling
path. Separately, the four stores whose root `multiscales` had been overwritten by a `<label>.tmp`
entry all turned out to be either mid-migration or awaiting it — three have since been replaced, and
the one still standing (`jrc-fly-vnc-1`) is on the not-ready list. The corrupt root appears to be a
*marker* of an unfinished ingest, not damage to repair.

Update the list by asking the data owners. A misspelt entry drops a whole dataset silently, so the
generator warns when a listed dataset is absent from a source that contains CellMap volumes at all
(it stays quiet for a source containing none at all, as the retired `lmvd_pretraining_source.yaml`
did — it predated the CellMap ingest).

### Multi-channel volumes are now excluded by measurement

`build_configs.py` used to drop 3-channel volumes via a hand-listed `DROP_CHANNEL` set. It now
reads the channel count from OME metadata (`volume_metrics`), because a source widened to all of
`data/` brings in stores nobody enumerated. This independently reproduces the old 5-entry list
**and** catches **115 two-channel `lm-zebrafish-*` stores** it never covered. Same defect either
way: a non-singleton channel axis returns `(L, C, ...)`, ~10% of batches mix widths, and training
dies at a random early step inside `default_collate` pointing at the collate function rather than
at the config.

### Intensity windows: 24 -> 43

The 1 G floor admits 19 non-`uint8` volumes that had no window. They were derived with the
committed method (`generators/derive_windows.py`, exact integer bincount over 150 seeded,
chunk-aligned 128^3 level-0 blocks, `[p0.1, p99.9]`) and appended as "batch 2". Every non-`uint8`
volume in the config now has one; the generator still refuses to emit if that is ever untrue.

### Two data-side defects found by the census, not fixed here

**1. The two largest volumes in the corpus are unusable, for a one-line metadata reason.**

    exm-drosophila-flyliconn-FlyID49-mirrorscope-lobe-20260702/crop-001_lobe        28.7 T voxels
    exm-drosophila-flyliconn-FlyID49-mirrorscope-central-20260702/crop-001_central   6.7 T voxels

Both are stored `tczyx` with singleton `t` and `c`. `miao.axes.SPATIAL_CHARS` is `set("xyzt")`, so
the length-1 time axis is treated as a fourth *spatial* axis and `compute_permutation` refuses it
against an `xyz` `output_axes`:

    ValueError: input_axes 'xyz' and output_axes 'tzyx' must contain the same set of axis characters

`VolumeConfig` has no axes override, so no config can work around it. These two hold 35.4 T voxels — **67% of everything above the
1 G floor**, against 17.2 T for the 106 volumes actually shipped — and they are real data, not
padding: measured 77.6% and 58.5% non-zero at their coarsest pyramid level. Making them loadable
would take the pretraining set from 14.3 T to 49.7 T, a 3.5x increase. That is a write to shared data and is left to whoever owns it.

**2. Four CellMap stores have a clobbered root `multiscales`.**

    em-drosophila-CellMap-jrc-fly-vnc-1/crop-001_fullvol
    em-human-CellMap-jrc-hela-2/crop-001_fullvol
    em-human-CellMap-jrc-hela-3/crop-001_fullvol
    em-various-CellMap-jrc-cos7-1b/crop-001_fullvol

Their root group's `multiscales` was overwritten by a temporary label write: it is named
`"<label>.tmp"`, carries a single dataset pointing at `labels/<something>/s0`, and that array does
not exist. The raw pyramid is intact under `raw/` with its own metadata, and miao reads that, so
all four load and are in the config — but the root group is corrupt and should be repaired.

## The instance-segmentation eval set

`evals/v1/instance_seg/` — 8 volumes, 15.8 G level-0 voxels, in two variants generated by
`generators/build_eval_config.py` from two measured inputs:

| file | ladder | for |
| --- | --- | --- |
| `lmd_instance_seg_eval_singlescale_patch256.yaml` | 8 nm | SimMIM / DINOv3 |
| `lmd_instance_seg_eval_multiscale_patch256.yaml` | 8/16/32 nm | MAE / MUViT |

**`instance_seg/`, not `neuron_instance_seg/`.** The selection criterion is a *cell* instance label
(`*_gt-cell-*`, `proofread-cell-*`), not a neuron-specific one. Every volume that currently passes
happens to be neural tissue, but two rejected candidates (`jrc-cos7-1b`, `jrc-mus-nacc-1`) are not,
and they were rejected for being semantic whole-cell masks rather than for their cell type — so the
narrower name would become wrong the first time a non-neuronal volume qualifies. chend's
hand-written drafts stay under `evals/v1/neuron_instance_seg/`.

Inputs:

| file | produced by | what it holds |
| --- | --- | --- |
| `source/gt_regions.json` | `generators/measure_gt_regions.py` | non-zero extent + density of each candidate label, whole volume |
| `source/gt_subboxes.json` | `generators/measure_gt_subboxes.py` | the same for centred sub-boxes of volumes too big to score whole |

    python generators/build_eval_config.py --variant all           # write both
    python generators/build_eval_config.py --variant all --check   # verify, write nothing

### What is in it

| volume | modality | G vox | GT density | instances |
| --- | --- | ---: | ---: | ---: |
| `kasthuri15_ac3` | mouse cortex ATUM-ssTEM 6x6x29 nm | 0.105 | 92.4% | 333 |
| `kasthuri15_ac4` | mouse cortex ATUM-ssTEM 6x6x29 nm | 0.105 | 89.8% | 400 |
| `zebrafish_fish2_quadcube1` | zebrafish brain EM 8x8x7.5 nm | 5.456 | 58.5% | 5,363 |
| `zebrafish_fish2_doublecube1` | zebrafish brain EM 8x8x7.5 nm | 8.448 | 48.9% | 11,690 |
| `liconn_mouse_dg` | mouse DG LICONN ExM ~10x10x25 nm | 0.044 | 62.7% | 141 |
| `liconn_mouse_hippocampus` | mouse CA1 LICONN ExM ~10x10x25 nm | 0.044 | 55.7% | 266 |
| `hemibrain_ellipsoid_body` | Drosophila EM 8 nm isotropic | 1.074 | 97.2% | 4,186 |
| `liconn_expid82` | mouse LICONN ExM, dense agglomerated | 0.560 | 57.5% | 5,839 |

Three modalities (ssTEM, block-face/FIB EM, expansion microscopy), four specimens, 6-40 nm voxels.
An eval that is all one preparation cannot tell a model that generalises from one that has
memorised a stain.

**Runtime.** Whole-volume affinity prediction at patch 256 / stride 128 runs roughly 1-2 h per
12 G voxels on one H100, plus CPU segmentation and scoring. Volumes are independent, so the set is
~1.5 h wall-clock run in parallel (largest entry 8.4 G) and ~2.5 h serially. `BUDGET_GVOX = 25.0`
in the generator is what holds that.

### Why the multi-scale variant needs per-volume ladder overrides

Both variants hold the **same 8 volumes**, deliberately: an eval whose membership depends on the
model's scale ladder cannot compare a MUViT against a DINOv3. Holding the list fixed costs
per-volume ladder overrides on 6 of the 8, and that is worth understanding before reading a
multi-scale number.

`bounding_box` must contain the **coarsest** window's read extent, not just the patch centre. At
patch 256 the default 8/16/32 ladder therefore demands 8192 nm on every axis, and most annotated
regions are thinner than that. Generated without overrides, the multi-scale eval keeps **2 of 8
volumes** — only the two zebrafish crops:

    kasthuri15_ac3/ac4        100 z-slices x 29 nm = 2900 nm thick
    liconn_mouse_dg           ~4.8 um box
    liconn_mouse_hippocampus  ~4.8 um box
    hemibrain_ellipsoid_body  1024 x 8 nm = 8192 nm -- fails the 1.25x margin by 4 voxels
    liconn_expid82            534 z-voxels

Those are facts about the specimens, not about the config. So the generator shifts each such
volume's ladder finer until its box can hold it, exactly as `build_configs.py` does for pretraining:

    kasthuri15_ac3/ac4          [2.62,  5.24, 10.49] nm
    liconn_mouse_dg / hippo     [4.10,  8.19, 16.38] nm
    hemibrain / liconn_expid82  [6.40, 12.80, 25.60] nm

Each shifted volume therefore sees less physical context than 8/16/32 implies, and its finest rung
sits below the stored voxel size — Kasthuri's 2.62 nm rung against 6x6x29 nm data is heavy
interpolation in z. The header of the generated file names every override, so this is visible
rather than implied.

**The label is per-scale, not shared.** A 3-scale eval returns `img (3, 1, 256, 256, 256)` and
`label (3, 256, 256, 256)`. Score **rung 0**, the finest — the one whose geometry matches the
single-scale eval and the stored GT. The coarser rungs cover a larger physical extent (which is why
the per-patch instance count rises from ~102 to ~1526 on zebrafish) and are context for the model,
not targets. Scoring rung 2 by accident would measure a different task on a different extent, and
nERL is not comparable across extents.

### Every entry carries a measured `bounding_box`, and it is not an optimisation

Several volumes annotate an offset sub-box rather than the whole crop. Measured GT foreground
inside the volume's own **central 256^3 block**:

    exm-mouse-liconn-cortex/crop-001         26.0%
    exm-mouse-liconn-DG/crop-001              0.0%     <- annotation is elsewhere entirely
    exm-mouse-liconn-hippocampus/crop-001     0.0%     <- annotation is elsewhere entirely

The hippocampus box recovered here, `[[496, 976], [496, 976], [44, 236]]`, independently reproduces
the offset `[496, 495, 44]` recorded by hand in `mouse_liconn.yaml`. Naming those volumes without a
box would fill the eval with unannotated space scored as background and return a plausible-looking
number that measures almost nothing.

Boxes are in **image level-0 voxels, xyz order**, per `VolumeConfig.bounding_box`. Two coordinate
traps cost a rewrite and are worth stating: the label-level to image-level-0 ratio must come from
the **shapes**, not from the OME `scale` transforms (some label groups carry a level-0 scale equal
to the level being read, which silently yields ratio 1.0 and a box 2-4x too small); and a label's
axis order is often `zyx` while the config asks for `lcxyz`, so the box must be permuted, not
relabelled.

### What was excluded, and why

The generator applies three gates and records every rejection in the config header.

- **`microns_minnie65`** — excluded by the *delivered-instances* gate, and the reason is a miao
  bug rather than anything wrong with the data. Read straight from the store, an eval-sized level-0
  window holds **50-120 distinct ids**; the patch miao returns holds **1**. miao resamples labels
  through a **float32** path and casts back, so the tensor is `torch.int64` and looks fine while the
  values are already merged. float32 represents integers exactly only to 2**24; MICrONS ids are
  ~8.6e17 and share their leading 9 digits, so all of them land on `864691128455135232`. Verified
  independently of miao:

      np.array([864691135975739203, 864691136008422572, 864691135616769129], dtype=np.int64) \
        .astype(np.float32).astype(np.int64)
      -> [864691128455135232, 864691128455135232, 864691128455135232]

  The trigger is the conjunction of *labels need resampling* (any anisotropic volume at an isotropic
  target) and *ids > 2**24*. Kasthuri15 also resamples and is unharmed only because its ids are
  <= 582. **A dtype check cannot detect this**, which is why `build_eval_config.py` counts distinct
  ids in patches miao actually returns (`MIN_INSTANCES`) rather than trusting construction. Fixing
  it means nearest-neighbour label resampling in an integer dtype, or remapping ids to a dense small
  range on export; until then no 64-bit-id volume can be evaluated through miao.
- **`liconn_mouse_cortex`** — 10.8% GT density inside its own box, below the 30% floor. Its box
  spans 58% of the volume but the annotation within it is diffuse, unlike DG and hippocampus which
  are genuinely dense inside tight offset boxes.
- **`FlyID10`** — 1.7% dense: a handful of traced neurons in a large box, not a dense segmentation.
  It is the corpus's best *inter-annotator agreement* resource (three independent annotators plus a
  combined label) and remains useful for that; it is not a dense instance benchmark. Its exclusion
  is why the Drosophila slot is filled by a hemibrain sub-box instead.
- **CellMap `*_whole_cell_mask`** — a semantic mask, not instances: `jrc-cos7-1b` carries exactly
  **one** label over 99.2% of the volume. The name reads like instance GT and is not.
- **`auto_pred-cell-*` labels** — model output. Scoring against them measures agreement with
  another segmentation, not with an annotator.
- **Hydra (3 crops), hemibrain crop-002/crop-003** — 190-1331 G voxels each; affordable only as
  sub-boxes, and their specimens are already represented or out of budget.

### Relationship to the hand-written drafts alongside it

`ac3_ac4_mouse_atum.yaml`, `flyliconn_flyid10_exm.yaml` and `mouse_liconn.yaml` are earlier drafts
and were the starting point for the volume list here. They are **not loadable by miao 0.3.0**: they
carry `task`, `label_class`, `metric` and per-volume `split` keys, and 0.3.0 sets `extra="forbid"`
on its config models, so those raise rather than being ignored. They also name volumes without
bounding boxes, which for DG and hippocampus means sampling almost entirely unannotated space. They
are kept for their provenance notes (annotator names, expansion factors, citations), which are not
reproduced in the generated file.

## Regenerating

The two configs are generated. Do not edit them by hand. To regenerate or build new configs:

```bash
python generators/build_configs.py                        # both, at the defaults
python generators/build_configs.py --variant multiscale
python generators/build_configs.py --patch 128            # -> ..._patch128_sizeexp0.4.yaml
python generators/build_configs.py --size-weighting-exponent 0.5   # -> ..._sizeexp0.5.yaml
python generators/build_configs.py --check                # verify only, writes nothing
```

Every generated file carries a provenance header naming its generator, the sha256 of both inputs,
and the miao version used:

```
# generator     generators/build_configs.py  sha256:...
# source        source/lmd_all_source.yaml  sha256:...
# windows       source/normalize_windows.yaml  sha256:...
# miao          0.3.0
```

`--check` regenerates in memory and compares parsed content, so formatting churn is not a failure
but real drift is. It exits non-zero on mismatch.

`--check` compares against the filename implied by the flags that are passed, so a repo holding several
variants is checked one at a time.

Re-run `--check` after every miao upgrade. The per-volume `resolutions` overrides are decided by
actually constructing each volume, so a change in miao's level selection or centre bounds changes
the correct output. This is not a static text transform.

## Normalization windows

`source/normalize_windows.yaml` is a per-volume registry, not a per-config artifact. A window is
a property of a volume's stored intensity distribution (percentiles of raw level-0 ADU) and does
not depend on `patch_size`, `resolutions`, or the scale ladder. That is why the same 24 entries
serve both configs unchanged, and why they survived the move from 128³ to 256³ patches untouched.

For a different config you extend it, never recompute it:

- a config using a subset of these volumes needs no change; unlisted entries are simply unused
- `uint8` volumes never need an entry (`miao`'s default `/255` is correct for them)
- only volumes that are non-`uint8` and absent from the registry need work

It currently covers 24 volumes: the non-`uint8` members of the 275 in the source config. `data/`
currently holds 399 `.zarr` stores, so most of the corpus is uncovered (including the 5 dropped 3-channel
volumes), all `uint16`, which would need windows if re-exported single-channel and added back.

`build_configs.py` refuses to generate if a kept volume is non-`uint8` and has no window, rather
than silently emitting one that miao would divide by 65535. To satisfy it:

```bash
python generators/derive_windows.py --config lmd_pretraining_multiscale_min1Gvox_patch256_sizeexp0.4.yaml \
    >> source/normalize_windows.yaml
```

This samples seeded, chunk-aligned 256³ level-0 blocks, builds an exact integer histogram, and emits
`[p0.1, p99.9]`. Re-deriving a committed window reproduces it to within a few percent of window
width (except the C. elegans `int16` volume, whose upper percentile lands in bright stripe
artefacts and moves by tens of percent between runs). Raise `--blocks` for a tighter estimate.

## Validated against

`miao-v0.3.0` (`55730f4`). These configs are coupled to a miao version (see the `exp_factor`
change below for why). `v0.3.0` is the first release that (a) applies the group-level outer transform
automatically, (b) ships `size_weighting_exponent`, and (c) sets `extra="forbid"` on the config
models, so unknown or removed keys raise instead of being silently dropped.

These configs will not work meaningfully on miao < 0.3.0.

## Changes from the original config (`9b27e8d`)

The original did not construct (`VolumeDataset.__init__` raised on the 11th volume).

### 1. `exp_factor` removed from all 33 ExM volumes

The zarrs already encode the expansion in their OME-NGFF multiscale-level (group)
`coordinateTransformations` scale, which equals exactly `1/exp_factor` on every spatial axis of all
33 volumes. `miao` applies that automatically as of v0.3.0, so also setting `exp_factor` would apply the
expansion **twice**:

```
exm-mouse-liconn-ExPID124/crop-001, exp_factor 15.44
  dataset scale [149.9, 149.9, 400.0] x outer scale [0.06476684, ...]
    -> 9.7085 nm                                  <- correct, from metadata alone
  then exp_factor divides again -> 0.6288 nm      <- 15.44x too fine
```

### 2. Five 3-channel volumes dropped

`exm-mouse-liconn-ExPID71-synapse-*` (2 crops) and `ExPID72-synapse-*` (3 crops) are stored `czyx`
with `C=3`, so they return `(L, 3, ...)` while everything else returns `(L, 1, ...)`:

```
RuntimeError: stack expects each tensor to be equal size,
  but got [3, 1, 256, 256, 256] at entry 0 and [3, 3, 256, 256, 256] at entry 1
```

~10% of batches would mix them, so training dies at a random early step with an error pointing at
the collate function rather than the config. The channels are unrelated stains (GFAP / CnX43 /
pan-protein and RIM1/2 / Homer1 / pan-protein), not color, so they cannot be averaged.
`output_axes: lxyz` does not help (`miao` squeezes the channel axis only when singleton). Re-exporting
the pan-protein channel as single-channel zarrs would bring them back.

### 3. Per-volume `resolutions` overrides for undersized volumes

The coarsest rung needs `patch_size × coarsest_resolution` nm of extent on every axis: at 256³
and 32 nm that is 8192 nm. Volumes below that raise `no valid sampling region`.

Each such volume gets a ladder that keeps 1:2:4 octave spacing but is shifted finer until the patch
fits with room to move: `[r/4, r/2, r]` for the largest feasible `r`, with a 1.25× margin so no
volume is left with a single valid patch centre.

- multi-scale: **224** overrides
- single-scale: **137** overrides

Doubling the patch does not drop any volume here: the generator shifts ladders finer rather than
discarding. The cost shows up as read volume and interpolation instead (see Known issues below).

Affected volumes: `em-drosophila-flyem-cns-mito-gt-v6`, `em-zebrafish-fish1`, `em-mouse-Kasthuri15`.

### 4. Per-volume `normalize_min` / `normalize_max` for 24 volumes

`miao`'s default divides integer images by `iinfo(dtype).max`. The 245 `uint8` volumes land correctly
in `[0, 1]`; the 23 `uint16` and 1 `int16` volumes hold ~9–13 bits of signal in a 16-bit container,
so dividing by 65535 crushes them. Measured: median per-patch std **0.0020** vs **0.2405** for
`uint8`, a **122×** contrast gap, with the ExM half of the corpus arriving effectively black.

Windows are `[p0.1, p99.9]` of raw stored ADU from exact integer histograms over 206–528 M level-0
voxels per volume. The gap closes to **2.9×**, and the residual is real biology: ExM is 89–95%
background by voxel count.

`p99.9` saturates ~1% of above-background structure (worst case: 2.1%). `p99.5` would saturate 6.2%
and `p99` 12.3%, flattening a fifth of the puncta the experiment exists to capture. The clipped
voxels are not hot pixels. 89–99% sit in connected components of ≥27 voxels, so the interiors of
the brightest puncta do flatten. Fine for SSL texture, but wrong if a downstream task quantifies punctum
brightness, where `p99.99` would be needed.

`em-celegans-funceworm-jrc_HPF-TAOTO-ME-S2_6x6nm_RegAffine-flattened/crop-001` is the only `int16`
volume and the largest in the corpus. Its tissue is entirely negative (background mode −1048) and the
unclamped dtype-max path emitted negative values. Its window also excludes an isolated fill-value
spike at exactly 0. Its `normalize_max` is the one unstable window (re-derivations give 551 / 652 /
223).

### 5. `em-mouse-Kasthuri15-ac3ac4-cortex/crop-004_ac4val_20slices` dropped (multi-scale only)

20 z-slices × 29 nm = 580 nm. Retained in the single-scale config, where it still needs a heavy
override.

## `size_weighting_exponent`

Both shipped configs set `0.4`, and it appears in their filenames. `miao` draws a volume with probability ∝ `weight * size ** exponent`, where
`size` is the number of distinct stored voxels the sampler can reach. `size` is automatically computed by `miao`.

At the default `0.0` the draw is uniform, sending **~73%** of every epoch to the
`em-drosophila-flyem-cns-mito-gt-v6` crops, which hold **0.19%** of the corpus content.

| exponent | volume ESS | parent ESS (of 44) | top parent |
| --- | --- | --- | --- |
| 0.0 | 269.0 | 4.3 | 73.6% |
| 0.3 | 135.0 | 17.2 | 30.3% |
| **0.4** | **82.4** | **20.2** | **17.5%** |
| 0.5 | 52.6 | 20.1 | 13.7% |

## Known issues, not fixed here

- Read cost at 256³ is dominated by three volumes (see below).
- Interpolated detail is substantial at 256³: 192 of 269 multi-scale volumes have a finest rung
  below 4 nm on data stored at 8 nm (median finest 1.60 nm), i.e. ≥2× upsampling per axis. Doubling
  the patch halved the ladders. If that is not wanted, the alternative is dropping small volumes
  rather than shifting their ladders finer.
- `cache_bytes` is per DataLoader worker, not global. At 1 GiB and 8 workers that is ~8 GiB
  before transients. A measured A/B at 128³ (128 MiB + `file_io_concurrency: 16` +
  `MALLOC_ARENA_MAX=2`) gave 3× smaller RSS and ~10% more throughput.
- A fork-based DataLoader aborts: `VolumeDataset.__init__` opens tensorstore handles. Use
  `multiprocessing_context="forkserver"` or `"spawn"`.
- A few volumes carry 12–22% exact-zero padding: `bounding_box` is the right tool and is unset.
- `exm-drosophila-flyliconn-FlyID47-2ndgel-DUP-S7-B2-40XW-20260620/crop-001_raw` is near-blank
  relative to its same-prep sibling. Consider dropping or re-exporting.

## Read cost, and three volumes worth revisiting

At `patch 256³` the multi-scale config reads an expected 161 M voxels per sample, ~8× the 128³
figure. That cost is not spread evenly:

| read / sample | share of epoch | levels read | pyramid levels | level-0 voxel (nm) | volume |
| --- | --- | --- | --- | --- | --- |
| 1192 M | 2.80% | `[0, 0, 0]` | 8 | `[4.0, 4.0, 33.0]` | `em-human-H01-cortex/crop-001` |
| 759 M | 3.07% | `[0, 0, 0]` | 7 | `[4.3, 4.3, 45.0]` | `em-drosophila-FANC-vnc/crop-002` |
| 759 M | 3.07% | `[0, 0, 0]` | 7 | `[4.3, 4.3, 45.0]` | `em-drosophila-FANC-vnc/crop-001` |

Those three are 8.9% of the epoch but 49.6% of all bytes read. Excluding them drops the expected
read to 89 M voxels/sample, 1.8× cheaper, for 9% less sampling coverage.

The cause is not their size, it's z-anisotropy defeating pyramid selection.
`_select_level_for_resolution` only accepts a level whose voxel is ≤ the target on every axis, so
a z voxel of 33 or 45 nm disqualifies every level at the 32 nm target. All three therefore read
level 0 at all three scale despite having 7–8 levels available. `em-human-H01-cortex/crop-001`
reads a 1024×1024×250 block for its coarsest rung alone.

Measured cost of one sample from H01 (at 256³): 2.29 s and 9.6 GB peak RSS in the
worker, versus 0.22 s for a typical crop. That is host RAM in a DataLoader worker, not GPU memory.
`miao` interpolates down to 256³ on the CPU before the tensor reaches the model.

This will not OOM a well-resourced node (*e.g.* 753 GB; 16 workers all on H01-class volumes would
be ~154 GB). Two real risks remain:

1. The LSF reservation, not the node. LSF kills at `MEMLIMIT` regardless of free memory. Reserve
   for `num_workers × ~10 GB` plus the trainer, or exclude these three.
2. I/O throughput. 161 MB/sample at ~600 MB/s sustained from `/groups` implies roughly 4
   samples/s, which may starve 8×H200. This estimate is extrapolated from a 128³ measurement and has
   not been re-measured at 256³ under a multi-worker load.

Three ways to revisit, in increasing order of value:

- drop the three volumes from the config (cheapest, loses 9% of sampling coverage)
- lower `--patch` for the multi-scale variant only, keeping 256³ for single-scale
- add coarser pyramid levels to H01 and the two FANC crops (data-side; but fixes the cause rather
  than the symptom, and helps every future config)

## Provenance

`lmvd_pretraining.yaml` at commit `9b27e8d` is the original as received; it was also kept as
`source/lmvd_pretraining_source.yaml` until that was removed on 2026-08-25 (`git show
cc8e9cb:source/lmvd_pretraining_source.yaml`). Everything after that is documented above and reproducible
from `generators/`.

---

# Repo rewrite, 2026-09-01: recipes

The repo was restructured. Configs are now generated from **recipes** — one authored file per
config, holding every setting that decides content — by a single `build.py`. `measure.py`
refreshes the measured facts under `corpus/`; `describe.py` inspects any config.

What went away, and why:

| removed | replaced by |
| --- | --- |
| `generators/build_configs.py`, `build_eval_config.py` | `lmd/build_pretraining.py`, `lmd/build_eval.py`, driven by recipes |
| `generators/make_source.py`, `source/lmd_all_source.yaml` | the census carries `image_key`; miao globals moved into the recipe |
| `generators/census_data_tree.py`, `source/data_census.csv` | `lmd/census.py` → dated, immutable `corpus/census-YYYYMMDD.csv` |
| `generators/measure_gt_{regions,subboxes}.py` and their two `CANDS` lists | `lmd/gt.py`, which reads the eval recipes |
| `source/eval_holdout.yaml`, `source/pretraining_exclude.yaml` | holdout derived from the eval recipes; `corpus/quarantine.yaml` for data-state pauses |
| `CELLMAP_READY`, `DROP_CHANNEL`, `DROP_THIN` | a glob in `quarantine.yaml`; the other two were already dead (the channel check is measured, and the thin volume is 21 M voxels, far under any floor that was ever used) |
| the four `lmd_pretraining_*` configs and `evals/v1/` | `configs/pretraining/`, `configs/eval/`, one file per recipe |

The defects that motivated it, all verified before the rewrite:

- `--outdir` defaulted to the repo root while the configs lived in `pretraining/`, so the
  documented `build_configs.py --check` reported `MISSING` for files that existed.
- The two `noeval` configs' headers printed a rebuild command that did **not** rebuild them —
  it omitted the `--exclude` and `--tag` flags actually used. Header provenance could only
  record the flags it knew about.
- `source/pretraining_exclude.yaml` named `generators/make_pretraining_exclude.py`, which was
  never committed.
- Five of the seven committed eval configs raised on load (`extra_forbidden` on
  `task`/`metric`/`split`) while sitting in the same tree as the two that worked.
- Every committed config's recorded input hashes were already stale.
- The two configs the README advertised had 3 dangling paths each, from the CellMap re-ingest.
  The two it did not mention were clean.

## The hand-written eval drafts

`evals/v1/neuron_instance_seg/` and `evals/v1/organelle_semantic_seg/` held five hand-written
drafts by chend. They never loaded — miao sets `extra="forbid"` and they carried `task`,
`metric` and `split` keys — but they carried curatorial knowledge that is not recoverable from
the stores. Recorded here; the files are removed.

**AC3/AC4 mouse cortex** (`em-mouse-Kasthuri15-ac3ac4-cortex`) — ATUM-ssTEM, 6×6×29 nm,
`public_gt-cell-kasthuri15`, Kasthuri et al. 2015, Cell doi:10.1016/j.cell.2015.09.029.
Conventional split: `crop-003_ac4train_80slices` train, `crop-004_ac4val_20slices` val,
`crop-001_ac3_100slices` test; `crop-002_ac4_100slices` is the full AC4 and duplicates the two
AC4 crops.

**FlyLICONN FlyID10** (`exm-drosophila-flyliconn-FlyID10-20250923_...`) — ExM, spinning disk
40× water, 162.5×162.5×400 nm stored, ~10×10×25 nm effective at ef 16× (confirmed by Moe
Tavakoli, 2026-07-30; the inverse expansion is in the OME metadata and miao applies it). Four
labels on one store: `manual_gt-cell-BY_production_1` (Brie Yarbrough),
`manual_gt-cell-CM_FlyLICONN` (Cat Mori), `manual_gt-cell-Tiffany_Green` (Tiffany Tran), and
`manual_gt-cell-combined`. The three independent annotators make this the corpus's only
inter-annotator agreement material — which is its real value, since the combined label is 1.7%
dense and unusable for a dense instance score. `crop-001_normalized` is the usable crop; the raw
crop has a compressor problem.

**Mouse LICONN** (`exm-mouse-liconn-{DG,cortex,hippocampus}-*`) — ExM, 159.989×159.989×400 nm
stored, ~10×10×25 nm effective at ef 16×, `manual_gt-cell-final`, Paintera-annotated,
proofreading status expert_reviewed. Tavakoli et al. 2025, Nature
doi:10.1038/s41586-025-08226-5. DG: Brie Yarbrough, ~158 labels. Cortex: Tiffany Tran, ~303
labels, offset [0,0,0]. Hippocampus: Cat Mori, ~285 labels, offset XYZ [496,495,44] voxels —
which is why the measured `bounding_box` matters for that one.

**CellMap Challenge** (`em-celegans-funceworm-jrc-20250414`) — FIB-SEM, 6 nm isotropic,
`manual_gt-organelle-cellmap_crop1086_all`, 36-class organelle labels, one crop. `organelle` was
a proposed extension to the LMVD controlled vocabulary pending approval; the label directory
already uses it.

**FlyLICONN FlyID25 mitochondria** (`exm-drosophila-flyliconn-FlyID25-mitochondria-...`) — ExM,
162.5×162.5×400 nm stored, ~9×9×22 nm effective at ef 18× (confirmed 2026-08-05).
`manual_gt-mitochondria-crop001` is the single-channel annotation crop;
`manual_gt-mitochondria-combined` is 2-channel and cannot be used as-is.

The last two are the natural first `kind: eval` recipes for a semantic-segmentation eval: omit
`min_instances` from the gates and they need no new code.

## CellMap released from quarantine, 2026-09-01

The CellMap collection finished its re-ingest and was released, except for two stores. What the
re-ingest changed, measured rather than assumed:

- **153 small crop stores became 22 whole-volume stores**, one per dataset, named
  `crop-001_fullvol_tissuecrop`. The per-crop GT is now a set of `public_gt-all_organelles-cropNNN`
  label groups *inside* each volume rather than a store per crop.
- **Species prefixes were corrected**: `em-various-CellMap-jrc-cos7-1a/1b` are now
  `em-greenmonkey-CellMap-*`. Any path recorded before 2026-09-01 15:54 is dangling.
- All 22 are readable `uint8` with 4–8 pyramid levels and organelle GT. None carries the
  clobbered-root defect that affected four stores in August.
- The collection grew enormously: **39.6 T level-0 voxels**, of which `jrc-mus-liver-zon-2`
  (17.7 T) and `zon-1` (13.6 T) are 79%. Against the 101-volume pretraining config's 49.8 T,
  CellMap is 44% of voxels and — at `size_weighting_exponent: 0.4` — **33% of an epoch**.
  Worth revisiting the exponent, or capping those two, before treating this as a drop-in.

`jrc-cos7-1a` and `jrc-cos7-1b` stay paused. They were renamed at 15:54 on 2026-09-01 with 26
label-group directories touched at the same moment, i.e. hours after the rest had settled. This
is the exact hazard the original quarantine recorded: a census taken at 14:57 that afternoon
already held two paths that no longer existed, and a config built from it would have shipped
them. Lift once the owners confirm those two are final.

Note for anyone repeating this: the check that mattered was not "are the stores readable" — they
all were — but "does anything still have a recent mtime". Directory mtimes change on rename and
on add/remove of entries, which is what exposed the two unfinished stores when their contents
looked perfectly healthy.

### Were the unstitched volumes ever in use? No.

Checked before treating the permanent quarantine as settled, because "we used to train on these"
would have made it a very different decision:

- All four pre-rewrite pretraining configs (`lmd_pretraining_*`, 87 and 97 volumes) contain
  **zero** unstitched and zero mirrorscope volumes. `git show bb77fac:pretraining/<f>`.
- The census committed at `bb77fac` lists **570 stores, none unstitched**.
- All four unstitched acquisitions have a `data/` mtime of **2026-08-26**, i.e. they landed after
  those configs were built.

So no model has trained on them and no comparison depends on them. The quarantine prevents them
arriving *by default* on the next rebuild rather than removing something anyone chose. Under the
old machinery nothing would have caught it either: every one of the 347 clears a 1 G voxel floor,
and there was no quarantine mechanism at all.

### cos7-1a / cos7-1b released, 2026-09-01 16:45

The last two CellMap stores came out of quarantine the same afternoon they went in. The check
that settled it was **content, not mtime**: every crop ID that existed as a separate store in the
pre-re-ingest listing is present as a label group in the consolidated store.

    jrc-cos7-1a  11 expected {234,236,237,239,243,248,252,254,256,257,292}  11 present, exact match
    jrc-cos7-1b  11 expected {235,238,240,241,242,245,249,255,258,259,291}  11 present, exact match

The same test passes for all 12 CellMap datasets that have a prior per-crop count, which is what
makes it trustworthy here rather than a one-off. Both stores were also unchanged for ~50 minutes
after the 15:54 restructure, readable, `uint8`, with 5 and 6 pyramid levels.

Two traps worth recording:

- A first pass counted 12 expected crops for cos7-1a and reported one missing. The twelfth match
  came from *prose* in `pretraining_exclude.yaml` — the comment describing how
  `crop-010_crop257` was deleted underneath a running job. Parse list entries, not the file.
- Counting label groups is weaker than comparing their IDs. The counts happened to agree for
  every other dataset, but a store can hold the right number of the wrong crops.

`corpus/quarantine.yaml` now holds one entry: the permanent `*-unstitched/*` rule.

## Why there is no multi-class organelle eval (2026-09-01)

An organelle semantic-segmentation eval was attempted from the CellMap collection and withdrawn,
because the data cannot satisfy two requirements at once. The measurements are recorded here so
the next attempt does not repeat them.

A 256-voxel patch on the 8 nm rung needs 2048 nm of extent per axis, 2560 nm with the search
margin. Matching that patch matters because it is what the pretraining configs use, and a model
pretrained with 2048 nm of spatial context should not be scored with half of it.

Within a single CellMap volume the annotated crops divide cleanly into two kinds. Taking
`jrc-mus-kidney`, which carries 23 of them:

| largest axis of the crop | distinct organelle classes |
| --- | --- |
| 32000 nm | 1 |
| 6400 nm | 2 |
| 4800 nm | 1 |
| 2400 nm | 17 to 24 |
| 800 nm | 10 to 20 |

The dense multi-class annotation is in the small crops; the large crops annotate a single
organelle over a wide area. No crop is both large enough for a 256-voxel patch and multi-class.
Selecting the largest qualifying crop from each of 11 CellMap datasets and measuring them gave a
median of one delivered class, and only `jrc-sum159-4` cleared a three-class gate, so the build
produced a one-volume config.

Two ways forward, both viable and mutually exclusive:

1. **Mitochondria semantic segmentation at patch 256.** `em-drosophila-flyem-cns-mito-gt-v6`
   holds 198 volumes at 8 nm isotropic, of which 62 are large enough, and
   `em-mouse-MitoVerse-turner22-pinky-v1` adds 7 of 16. Both are native 8 nm, so nothing is
   resampled. This keeps the pretraining field of view and gives a single-class task.
2. **Multi-class organelle segmentation at patch 128 or smaller.** The 2400 nm CellMap crops
   carry 17 to 24 classes and clear a 128-voxel patch. This is the richer task, at half the
   spatial context of pretraining, so its scores would not be comparable with a patch-256 eval.

The engine changes made for the withdrawn recipe were kept, because they were bug fixes rather
than features: measurements are now keyed by store and label rather than store alone, and
`measure_whole` locates a translated crop through physical coordinates instead of assuming the
label spans the whole image.

# 2026-09-20: census-20260920, `max_upsample`, eval/pretraining independence

Three changes landed together, all requested after the 2026-09-20 census. The measurements behind
each are recorded here; the recipes and `recipes/TEMPLATE.yaml` carry the short version.

## The census

`census-20260920` holds 1003 stores (0901: 886, 0914: 994), 104.6 T level-0 voxels, 0 read errors,
800 loadable by miao (202 multi-channel and 116 time-axis stores blocked, unchanged since 0901).
Nine stores arrived after 0914: five hemibrain 1000^3 crops with `proofread-cell-hemibrain-v1.2`,
a human blood-vessel EM volume at 256x256x264 nm (`em-human-PyTC-bvem-temporallobe`), and three
float32 Drosophila ExM volumes. 202 existing stores gained label groups: all 198
`em-drosophila-flyem-cns-mito-gt-v6` crops got `proofread-cell-v1.0`, the three stitched FlyID49
stores got `manual_gt-cell-snap_09142026` / `_09182026`, and the rubinlab lobeTm1 volume got
`manual_gt-cell-assessment_Cat` / `_Tiff`. No store changed shape, dtype or axes since 0901.

Of the 120 stores added since 0901, 30 pass the pretraining filters (90 are below the 1e8 floor);
they add 124 G voxels. Four of them are not uint8 and had no window; see below.

## Before anything was edited: every committed config already drifted

`build.py --check` with the installed miao 0.4.1 (the configs said 0.4.0) reported all six
committed configs DRIFTED. A rebuild from a pristine `git archive HEAD`
(`/nrs/scicompsoft/orhane/probes/lmd_census/drift_probe/`) attributes all of it to the data, not
to miao:

- pretraining 189 -> 186: three stores were renamed on disk after census-0901 was taken
  (`em-UNKNOWN-lucchi-hippocampus` -> `em-rat-lucchi-hippocampus`,
  `exm-drosophila-nernlab-30X_lobeTm1...` -> `exm-drosophila-rubinlab-30X_lobeTm1...`), so their
  census-0901 paths dangle and the probe fails.
- eval 12 -> 9: the CREMI label group `public_gt-cell-neuron_ids` was renamed
  `proofread-cell-neuron_ids` on 2026-09-03 (labels/ mtime). The frozen v1 eval silently lost
  its three CREMI volumes; miao raised `FileNotFoundError` on the label's `zarr.json`. The eval
  recipes now name the new label; `measure.py --gt` re-measured the three regions under the new
  key and got the same 0.195 G, 100% density and 12,424 / 1,101 / 1,882 instances, with the box
  shifted by one voxel (912 -> 913).

Both are exactly what a census bump exists to surface, and both were invisible while the recipes
pinned 0901. The lesson for the next bump: run `--check` first and attribute drift before editing.

## Resolution cap: `max_upsample`

The builder had no notion of resolution. The ladder search asks whether a volume is LARGE enough
for the coarsest rung and, if not, shifts the ladder finer; it never asks whether a volume is FINE
enough for the finest rung, and miao upsamples without limit when the target is finer than level
0. So the 256 nm blood-vessel volume passed every gate and would have entered the 8 nm config with
each 256^3 patch interpolated from an 8^3 block of stored voxels. `describe.py` already reported
the symptom ("some axis upsampled: 105 of 189 volumes, 45.5% of an epoch" for the old
single-scale config; almost all of it 30-45 nm section thickness against the 8 nm rung), but
nothing acted on it. Note that this count is native voxel against rung, not the six explicit
per-volume `resolutions` overrides in the YAML; the two were conflated once.

`max_upsample` is a pretraining-recipe key: native voxel / finest rung may not exceed it on any
axis, as one number or three `[x, y, z]`. It is judged on the ladder the volume actually receives,
before the probe on the recipe's ladder (a volume too coarse there can never pass, so it is never
opened) and again after an override. Dropped volumes are named in the header as `too coarse`.

Choosing the value, measured on a 212-volume scratch build of the single-scale recipe at
census-20260920 (`.../probes/lmd_census/census_20260920/max_upsample_analysis.txt`):

| cap, single scale (8 nm) | volumes dropped | share of an epoch |
| --- | --- | --- |
| 2 | 88 | 39.6% |
| 4 | 35 | 13.5% |
| 6, 8, or [4, 4, 8] | 5 | 1.1% |
| 16 | 4 | 1.0% |

The corpus is empty between 6.3x and 22x. A cap of 4 (native voxel up to 32 nm) cuts through the
serial-section cluster: FANC and BANC at 45 nm (5.6x), PYR CA3, mosquito antennal lobe and CREMI
at 40 nm (5x), H01 at 33 nm (4.1x), the PyTC axonem and MitoVerse pinky / jiang25 crops -- about
12% of an epoch of ordinary connectomics data. Anything from 7 to 20 drops exactly the four
giant-voxel PyTC stores (bvem temporallobe 256x256x264 nm at 33x, bvem-stg 176x176x240 at 30x,
nucexm-brain 46x46x357 at 44.6x, two crops) plus the MitoVerse xiao18 8x8x50 nm volume, whose
override onto a 4.8 nm ladder puts it at 10.3x. **The single-scale recipe uses 8.** Lateral
factors below the giants top out at 2.5x, so `[4, 4, 8]` would give the same set today; it was
not used because the extra rule buys nothing yet.

**The multi-scale recipe uses 16, provisionally.** Its 8/16/32 ladder needs 10 um of extent at
patch 256, so the search shifts 120 of 212 volumes onto finer ladders, and judged on those the
picture changes: fish1's 12 crops (8x8x30 nm) sit on a 2.58 nm rung at 11.6x in z, the PyTC axonem
crops on 2.1-2.8 nm rungs at 14.2x, the spermatocyte volume (16 nm isotropic) on a 1.6 nm rung at
10x on every axis. A cap of 8 there drops 43 volumes (4.4% of an epoch), 39 of them for
upsampling the override itself created; a cap of 16 drops only the four giants and xiao18 (41x).
Whether override-induced upsampling should be capped -- i.e. whether a ladder shifted 3x finer to
rescue a small volume is a rescue or a fabrication -- was deliberately left open. The cap is
judged on the actual ladder either way, because a 1.6 nm rung on 16 nm data is invented detail no
matter how it arose.

## Eval and pretraining are independent by default: `hold_out_eval_volumes`

*Superseded 2026-09-24: the option is gone; see "No holdout at all" at the end.*

The old rule dropped every store any eval recipe named from every pretraining config. Measured
against census-20260920 and the v1 eval recipe:

| held-out store | store | scored by the eval | fraction |
| --- | --- | --- | --- |
| em-mouse-Jiefu-cerebellum/crop-001 | 311 G | 1.07 G | 0.3% |
| em-drosophila-flyem-hemibrain/crop-001 | 125 G | 1.07 G | 0.9% |
| exm-mouse-liconn-ExPID82-1/crop-002_sub | 64 G | 0.56 G | 0.9% |
| LICONN DG, LICONN hippocampus | 2.1 G, 5.6 G | 0.04 G each | 1-2% |
| CREMI A / B / C | 1.9 G each | 0.19 G each | 10% |
| Kasthuri ac3 / ac4, fish2 quadcube1 / doublecube1 | 0.1-8.5 G | whole | 100% |

The eval scores 17.5 G of the 530 G it removed (3.3%). Three more stores were held out although
the eval gates reject them, because the holdout derives from the recipe rather than the built
config: MICrONS minnie65 (69 G), PYR CA3 crop-001 (205 G) and the LICONN cortex crop. Six
specimens had no pretraining presence at all: Jiefu (the only isotropic mammalian volume),
Kasthuri, MICrONS and the three mouse LICONN crops. Restored, the twelve scored volumes take
about 4% of a single-scale epoch.

The risk was never label leakage -- pretraining reads no labels -- but image exposure: a model
pretrained on the voxels it is later scored on is evaluated transductively, which inflates its
score relative to a model that never saw them. At these fractions the effect is small and it does
not touch comparisons between arms trained under one config. It does touch comparisons against a
published model, a supervised-from-scratch baseline, a colleague's model, or the lmd_ssl_v1
leaderboard entries trained under the old rule, and any claim of generalisation to unseen
specimens. Hence the shape of the change: the structural guarantee became a reported fact plus an
option.

- `hold_out_eval_volumes: false` (default) keeps the volumes. The header of the config lists
  every one under "ALSO SCORED", with the eval recipe(s) and `scored G of store G (pct)` read from
  `corpus/gt_regions.json` / `gt_subboxes.json`.
- `hold_out_eval_volumes: true` restores the old behaviour, for a strict variant whose header and
  filename say so.
- `tests/test_configs.py::test_pretraining_header_accounts_for_every_eval_volume` fails on a
  pretraining config that contains an eval-scored volume without naming it, so the overlap can
  be permitted but never unstated.

Models trained before and after this change are distinguishable by config name alone, because the
census tag in the filename changed at the same time.

## Float32 volumes and their windows

Three of the four non-uint8 stores that census-20260920 adds to the eligible set are float32 ExM
exports (phDye19 optic lobes, two rubinlab iSIM acquisitions), and `windows.py` refused them: its
method is an exact integer bincount. They are also the volumes that need a window most, because
miao's fallback for a float dtype is no scaling at all (`_normalize_image_tensor` divides by the
dtype maximum only for integer types), so values in the hundreds to tens of thousands would reach
the model raw. `windows.py` now samples the same seeded 128^3 blocks and takes exact percentiles
over the values, stripping an exact-zero fill spike by the same two tests the integer path uses
(>= 1e-3 of the sample, 50x the mean of its neighbourhood). Derived at 150 blocks:

| volume | dtype | window |
| --- | --- | --- |
| exm-drosophila-flyliconn-matt-phDye19-Gel2-OpticLobes-60x/crop-001_fullvol | float32 | [503.4, 5281.5] |
| exm-drosophila-rubinlab-Valentina-iSIM-Hari-101626/crop-001_16X_fullvol | float32 | [8.0, 18179.7], 1.6% zero fill stripped |
| exm-drosophila-rubinlab-Valentina-iSIM-Hari-101626/crop-002_30X_fullvol | float32 | [35.6, 1479.9], 0.2% zero fill stripped |
| exm-drosophila-rubinlab-30X_lobeTm1_NHS546_687um_lower-laser_n2/crop-001_fullvol | uint16 | [336, 1585] |

## Ground truth the eval has not ruled on

Moving the eval recipes to census-20260920 turned `test_eval_coverage` back on for the new labels,
and five cell-instance specimens had no ruling: `em-drosophila-flyem-cns-mito-gt-v6` (198 crops,
`proofread-cell-v1.0`; 136 of them too small for a 256^3 patch with the margin, 37 of 512^3 and
above), the three FlyID49 stitched LICONN stores (dated `manual_gt-cell-snap_*` snapshots, three in
two weeks, extent and density unmeasured) and the rubinlab lobeTm1 volume (two annotators'
`assessment` labels, unmeasured). All five are recorded as `rejected:` entries in the four v1 eval
recipes with `specimens:` lists, each saying what would qualify it for v2. v1 stays frozen: same
volumes, same regions, new census tag.

## Under `data/` but not censused

`source_tmp/` (BvEM, Nuc3D_scope, VesicleEM_scope: HDF5 sources and HuggingFace caches staged
2026-09-14) and two `*-unstitched.tmp` directories holding only contact sheets (FlyID30, FlyID48,
Aug 20-21) sit under `data/` but contain no `<parent>/<crop>.zarr`, so the census does not see
them and nothing here depends on them.

## Naming and layout for hundreds of configs (same day)

The recipe stem used to be the config name and carried no settings, by design: a hand-written
`patch128` in a filename could contradict a `patch: 256` inside. With hundreds of recipes and
configs expected, "singlescale" is not a name anyone can work with, so the rule was inverted
rather than relaxed. The filename is now DERIVED from the settings that decide a config's
content and ENFORCED: `discover` refuses a recipe whose filename disagrees with its contents and
prints the name it must have. A computed name cannot lie, which removes the original objection.

    pretraining  [sel-<tokens>_][glob-<tag>_]<ladder>nm_p<patch>_swe<exp>_<min1e8|nofloor>_<up8|up4x4x8|upany>[_heldout][_provisional][_margin<m>]
    eval         <ladder>nm_p<patch>[_crop<edge>]

Settings that change no volume and no ladder (output_axes, samples_per_epoch, cache_bytes) are
not in the name. A selection by modality/species/source tokens is named `sel-<tokens>` from the
tokens, so that part cannot disagree with the recipe. A selection by include/exclude globs must
carry a `tag:` and appears as `glob-<tag>`: the one human-written part of any name, allowed only
there because nothing could derive it. A first version let a tag lead any name; it was tightened
the same day because a free label was the one place a name could still lie (`tag: liconn` on a
CellMap selection). Eval recipes take no tag: an eval set is its family directory (task and
version), and a different set is a new version.

Recipes live at any depth under `recipes/<kind>/<scale>/<family>/`, and `configs/` mirrors the
tree directory for directory. The scale level (`singlescale` | `multiscale`, from the number of
rungs, enforced) was added at the user's request the same afternoon: the two model families have
incompatible input contracts and are never trained or scored by one loader, so their recipes and
configs never share a directory. A family -- `baseline/`, one per sweep or experiment,
`instance_seg/v1/` for a frozen eval set -- is deleted or reviewed as a unit and the orphan check
keeps the two trees in step. `configs/INDEX.md` is generated by every build and compared by `--check`: one row per
config with its settings, census, volume count and recipe, which is how a config is found among
hundreds without opening any. Files starting with `_` are skipped and reserved for family-level
`_defaults.yaml` and sweep definitions (one file expanding into N recipes at build time); both
were designed for and deferred until the first real sweep.

Migration: `pretraining/singlescale.yaml` -> `pretraining/singlescale/baseline/8nm_p256_swe0.4_min1e8_up8.yaml`,
`pretraining/multiscale.yaml` -> `pretraining/multiscale/baseline/8-16-32nm_p256_swe0.4_min1e8_up16.yaml`,
`eval/instance_seg_v1_{singlescale,fast_singlescale}.yaml` -> `eval/singlescale/instance_seg/v1/{8nm_p256,8nm_p256_crop512}.yaml`,
`eval/instance_seg_v1_{multiscale,fast_multiscale}.yaml` -> `eval/multiscale/instance_seg/v1/{8-16-32nm_p256,8-16-32nm_p256_crop512}.yaml`.
Nothing outside this repo referenced the old paths (checked mia-train, mia-evals, banis and the
experiment job files on 2026-09-20).

## Result (2026-09-20, 13:47)

Built, checked and tested in one job (`/nrs/scicompsoft/orhane/probes/lmd_census/build_all_20260920.sh`,
LSF 154377316, 9 min): six configs written under the new layout plus `configs/INDEX.md`;
`build.py --check` reports every config OK; the test suite passes. The two baseline pretraining
configs hold 226 volumes each (was 189 at census-0901): +30 stores new since 0901, +15 stores that
the eval holdout used to remove, -5 too coarse, and the four newly windowed float32/uint16 volumes
in. The four v1 eval configs hold 12 volumes each, the same twelve as before, with CREMI under its
renamed label; the same three recipe volumes are excluded by the gates as before (LICONN cortex
density, MICrONS and PYR CA3 id collapse). Nothing was committed by this work; the census CSV was
committed separately as 7ee1fec.

## No holdout at all: `overlap.py` instead (2026-09-24)

Any recipe may now use any volume. Removed: the `hold_out_eval_volumes` option and its `_heldout`
name part, the ALSO SCORED section of pretraining headers, the code that fed both
(`eval_holdout`, `eval_claims`, and the GT tables the pretraining builder used to read), the
tests for them, and the INDEX column. The builders no longer receive the other recipes
at all, so a pretraining build cannot depend on what an eval recipe says. Neither committed
pretraining recipe set the option, so their configs are unchanged apart from the header.

What replaces it is a question you ask rather than a rule every build applies:
`python overlap.py PRETRAIN EVAL` reports the stores two configs share, the box the eval scores on
each and its share of the store, how much of that box the pretraining config can read, and the
eval volumes that share only a specimen: another crop of the same parent directory. The last case
is one a path comparison cannot see; ExPID82's `crop-002_sub` is a sub-volume of `crop-001_fullvol`,
and the baseline pretraining configs read the latter. The tool reads configs rather than recipes,
so it answers for configs kept outside this repo too, such as the lmd_ssl_v1 split in mia-evals.

It also answers more precisely than the header did. The header listed every store an eval
RECIPE named, 15 of them, including three (MICrONS minnie65, PYR CA3, the LICONN cortex crop)
that the eval's gates exclude and that are therefore never scored. The tool reads the built eval
config and reports the 12 that are.

## Kinds renamed: `pretraining` -> `unlabeled`, `eval` -> `labeled` (2026-09-24)

The two recipe kinds are now named for what their configs contain rather than for what they are
used for. An unlabeled config lists volumes as images only; the pretraining corpora are unlabeled
configs. A labeled config gives every volume a label and the box it is annotated in; the v1
instance-segmentation eval sets are labeled configs, and a supervised training set would be one
too. `recipes/` and `configs/` moved from `pretraining/` and `eval/` to `unlabeled/` and `labeled/`
(`git mv`, so history follows), as did the builders (`lmd/build_unlabeled.py`,
`lmd/build_labeled.py`) and `tests/test_labeled_coverage.py`. Every config's YAML body is
unchanged; only header comments (recipe paths, rebuild commands) differ. Words that describe a use
rather than a kind were kept: "the v1 eval set", "a fast eval", "pretraining reads no labels".

Nothing outside the repo was left pointing at the old paths. The only references were the gary
2a/2b SimMIM TOMLs in mia-train (and its unetr worktree), which now read a copy of the single-scale
config in `experiments/gary_comparison/data/`; no running job read an lmd-configs path.

Found on the way: `tests/test_configs.py::test_labeled_configs_carry_bounding_boxes` (was
`test_eval_...`) tested `cfg.parent.name != "eval"`, but since the 2026-09-20 layout a config's
parent is its family directory (`v1`, `baseline`), so it skipped every config and checked nothing
for four days. It now tests the top-level directory.

## Selecting labeled volumes by label name: `labels:`, `box:` (2026-09-28)

A labeled recipe can now select volumes by label-group name as well as, or instead of, listing
them. `labels:` is a list of globs in order of preference. For every store in the pinned census,
only ground-truth groups are considered (`public_gt-`, `manual_gt-`, `proofread-`; never
`auto_pred-` or an unconventional name such as a stray `labels/output`), and the earliest pattern
that matches one of them decides. Listed stores keep their listed entry. Specimens named in
`rejected: specimens:` and quarantined stores are left out. Two matches under the deciding
pattern, or a pattern that matches nothing, stop the build. `lmd.recipe.select_by_labels` does
this for the builder and for `measure.py --gt`. Two companion keys, both optional and named only
when set: `box: label_array` (`_arraybox`) and `size_weighting_exponent` (`_swe<x>`). One new
gate, `fit_patch`, defaults to off.

`box: label_array` exists because the measured region -- the label's non-zero extent -- is the
wrong region for labels that annotate their whole array. In a mitochondria mask a zero is
annotated background, so the non-zero box trims labelled background from every crop and shrinks
small crops further below the patch.

`gates.fit_patch` is a size filter per axis. A volume whose box cannot hold one patch at the
recipe's own ladder is dropped, where by default it is moved onto a finer ladder (upsampled). A
voxel-count floor cannot express this: a 512x512x256 crop has 67 M voxels and cannot hold a 256^3
patch, while a 384^3 crop has 57 M and can. The judgement is miao's own construction, which needs
the box to exceed the patch by at least a voxel, so a box exactly 256 wide does not hold 256.
Measured on the first builds below: without the filter, 163 of 256 neuron volumes and 63 of 245
mito volumes (at patch 128) had been moved to finer ladders. A dry run that counted an exact fit
as fitting had predicted ~89 and 4, which is why the numbers were only right once built.

An unmeasured volume now stops the build instead of being skipped with exit 0. Every v1 volume is
measured, so no existing config changes.

### Bug 3 in `lmd/gt.py`, and the mapping rewrite

Measuring the labels these patterns select exposed a third box-mapping bug beside the two of
2026-09-23. `measure_whole` never subtracted the IMAGE's level-0 translation. The cns-mito-gt-v6
crops record their position inside the male CNS in level 0 of both raw and label (e.g. 70656,
264192, 301056 nm), so 156 of the 198 crops measured a box starting 8,800-40,000 voxels into
stores 256-512 voxels wide: inverted, negative gvox. The build would have skipped them silently.
The other 42 escaped only because their labels exceed 120 M elements, so level 1 was read. That
crop family writes only the half-voxel pyramid offset on level 1 and up, so its translations are
not comparable across levels either.

The mapping is now one function, `label_box_to_image`:
- inside the label pyramid the ratio comes from shapes (trap 1);
- where the label begins is decided by comparing the two level-0 origins, each with its outer
  transform composed in (bug 2);
- a label that shares its image's origin -- all 510 labels in use, checked -- maps by the shape
  ratio, exactly as before;
- an annotated crop at an offset maps through physical coordinates (voxel-centre edges).

Regression, every recorded `gt_regions` entry re-measured in memory:
- 10 old-code records are reproduced exactly;
- the 3 CREMI records, written by the previous translation path, would move 1-2 voxels;
- 14 records name label groups renamed since (CREMI `public_gt-cell-neuron_ids`, 11 CellMap
  `public_gt-all_organelles-*`), which nothing reads.

Records are never re-measured without `--force`, so no existing config moves. Bug 1
(`measure_subbox`'s frame) is unchanged and belongs with a v2 eval. Unit tests:
`tests/test_gt.py`, one per metadata convention.

### The first two recipes (census-20260928)

`neuron_instance/all/8nm_p256` and `mitochondria/all/8nm_p256_arraybox` are training sets, not
evals. Both use patch 256 and `fit_patch`, and neither has a ladder override:
- **Neuron:** 265 stores selected after rejecting FlyID10 (four annotators' sparse tracings),
  rubinlab (two assessments), the Betzig LM time series (time axis) and Hydra (not only neurons).
  AxonEM is left out: axons only. The size filter drops 166 (the cns-mito crops narrower than 384
  voxels, 29 of 33 j0126 crops, one Kasthuri crop); the distinct-label gate drops MICrONS and PYR
  (3 crops), as in v1; density drops FlyID49 mirrorscope-central and LICONN cortex. 93 volumes,
  2974 G voxels, 12 specimens.
- **Mito:** 245 stores selected. The size filter drops 150, leaving 95 volumes, 60.3 of 64.1 G
  voxels, 14 specimens. The labels mix binary masks and instance ids; urocell is CC-BY-NC-SA.
- **Why so many small volumes:** the cns-mito-gt-v6 crops are annotation boxes cut in multiples
  of 128 voxels. Of 198, 59 are 128 wide on some axis and 77 more are 256 wide; with
  `box: label_array` every mito box is its whole store.
- **Sampling:** `size_weighting_exponent` is unset on both, by choice, so every volume is drawn
  equally often. The 62 cns-mito crops that remain are 67% (neuron) and 65% (mito) of volumes, so
  they take about that share of draws.

`manual_gt` cell labels, asked about the same day, exist on only 12 stores, all ExM or LM, and 5
of them are dense (0.31 G voxels). No config was made from them.
