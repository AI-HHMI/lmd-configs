# lmd-configs

`miao` dataset configs for the `lmd-v0.0.1` corpus in the sibling `../data` directory. Checked out
in place, so paths inside the configs resolve.

Everything here is **generated**. Don't edit a config by hand — change the generator or its inputs
and regenerate. Each file carries a provenance header with the sha256 of its inputs and the miao
version used.

## Which config do I want?

| file | ladder | volumes |
| --- | --- | --- |
| `lmd_pretraining_singlescale_min1Gvox_patch256_sizeexp0.4.yaml` | 8 nm | 97 |
| `lmd_pretraining_multiscale_min1Gvox_patch256_sizeexp0.4.yaml` | 8/16/32 nm | 97 |
| `evals/v1/instance_seg/lmd_instance_seg_eval_singlescale_patch256.yaml` | 8 nm | 8 |
| `evals/v1/instance_seg/lmd_instance_seg_eval_multiscale_patch256.yaml` | 8/16/32 nm | 8 |

Single-scale for SimMIM / DINOv3, multi-scale for MAE / MUViT. **Match the eval variant to the
pretraining variant** — a multi-scale model cannot be run by a single-scale loader at all.

Filenames encode everything that changes what a model sees:
`<prefix>_<variant>[_min<N>Gvox]_patch<N>_sizeexp<A>.yaml`.

The older `lmvd_pretraining_*` pair is built from a 275-volume list that predates most of `data/`.
Superseded by the `lmd_*` configs; kept because published runs used them.

## Pretraining set

**97 volumes, 14.3 T level-0 voxels:** every volume in `data/` at or above 1 G voxels that miao can
load. Both variants hold the same volumes; only the ladder differs.

- Samples: `(1, 1, 256, 256, 256)` or `(3, 1, 256, 256, 256)`, float32 in `[0, 1]`, std ~0.24.
- Ladder overrides: **0** single-scale, **31** multi-scale (median coarsest rung 22 nm against the
  32 nm default). The 1 G floor is what keeps this small — the `lmvd_` configs needed 137 and 224.
- Sampling at `size_weighting_exponent = 0.4`: volume ESS 48 of 97, largest volume 4.9% of an epoch.

Excluded, largest first:

| what | cost | why |
| --- | --- | --- |
| 2 `tczyx` ExM volumes | 35.4 T | miao cannot map a singleton OME time axis |
| 7 CellMap datasets | 2.60 T | not finished ingesting (see below) |
| 120 multi-channel stores | small | non-singleton `C` breaks `default_collate` |
| 264 stores under the floor | 0.08% | too small to hold a 256³ patch usefully |

The two `tczyx` volumes are the single biggest win available: they are real data (78% / 59%
non-zero) and dropping their length-1 `t` axis would take the corpus from 14.3 T to 49.7 T. See
[NOTES.md](NOTES.md).

## Instance-segmentation eval set

**8 volumes, 15.8 G voxels:** cell/neuron instance GT across 3 modalities, 4 specimens, 6–40 nm
voxels. ~1.5 h wall-clock in parallel, ~2.5 h serially.

| volume | modality | G vox | GT density | instances |
| --- | --- | ---: | ---: | ---: |
| `kasthuri15_ac3` / `_ac4` | mouse cortex ssTEM 6×6×29 nm | 0.105 ea | 92% / 89% | 333 / 400 |
| `zebrafish_fish2_quadcube1` | zebrafish brain EM 8×8×7.5 nm | 5.46 | 58% | 5,363 |
| `zebrafish_fish2_doublecube1` | zebrafish brain EM 8×8×7.5 nm | 8.45 | 49% | 11,690 |
| `liconn_mouse_dg` | mouse DG ExM ~10×10×25 nm | 0.044 | 63% | 141 |
| `liconn_mouse_hippocampus` | mouse CA1 ExM ~10×10×25 nm | 0.044 | 56% | 266 |
| `hemibrain_ellipsoid_body` | Drosophila EM 8 nm iso | 1.07 | 97% | 4,186 |
| `liconn_expid82` | mouse ExM, dense agglomerated | 0.56 | 58% | 5,839 |

Three things to get right when scoring:

- **Score rung 0.** A multi-scale eval returns `label (3, X, Y, Z)` — one label *per scale*, not one
  shared label. Rung 0 is the finest and matches the stored GT; coarser rungs cover a larger
  physical extent and are context, not targets.
- **Don't drop the `bounding_box`.** Every entry has one, measured from the label's non-zero extent.
  It isn't a speed crop: LICONN DG and hippocampus have **0% GT** in their own central 256³ block,
  so without the box the eval scores unannotated space as background and returns a plausible number
  that means nothing.
- **nERL is not comparable across extents.** Same model, same data: 0.30 whole-cube vs 0.42 on a
  512³ block. Compare only like-for-like regions.

The multi-scale variant needs ladder overrides on 6 of 8 volumes, because `bounding_box` must
contain the *coarsest* window and most annotated regions are thinner than 256 × 32 nm. Both variants
therefore keep the same 8 volumes — an eval whose membership depends on the ladder cannot compare
models across ladders — at the cost of some interpolated context. The overrides are named in the
generated file's header.

`evals/v1/neuron_instance_seg/` holds three earlier hand-written drafts. They do **not** load under
miao 0.3.0 (`task` / `metric` / `split` keys against `extra="forbid"`) and carry no bounding boxes.
Kept for their provenance notes only.

## Inspecting a config

```bash
python generators/describe_config.py lmd_pretraining_singlescale_min1Gvox_patch256_sizeexp0.4.yaml
python generators/describe_config.py evals/v1/instance_seg/*.yaml --top 8
python generators/describe_config.py CONFIG --json > stats.json
```

Prints what a config holds and what a model trained on it would see: size distribution, the
species / modality / lab breakdown by volume and by share of an epoch, native voxel sizes
and how far each is resampled, sampling concentration (ESS, top-volume share), expected bytes
read per epoch, storage defects, and (for eval configs) the annotated region behind each
`bounding_box`. It ends with an integrity pass: dangling paths, unreadable stores, non-`uint8`
volumes with no intensity window.

It's read-only, takes about a second, and needs no other generator run first: every
per-volume fact is read from the store's own OME metadata, never the arrays, so a config naming
a volume added to `data/` today describes it correctly. It does not read
`source/data_census.csv` at all, that file is a snapshot of a directory listing, and 152 of its
rows no longer exist on disk; `--corpus` measures the same denominator live instead (~2 s). It
reproduces `miao`'s own level choice and read cost exactly, and reachable sizes to within 0.5%.
`--exact` constructs each volume with `miao` instead, which takes minutes and is more
appropriate for a cluster job.

## Regenerating

```bash
# refresh the census of data/, then both pretraining variants
python generators/census_data_tree.py
python generators/make_source.py
python generators/build_configs.py --variant all \
    --source source/lmd_all_source.yaml --min-voxels 1e9 --prefix lmd_pretraining

# both eval variants
python generators/build_eval_config.py --variant all

# verify committed files still match their generators; writes nothing, non-zero exit on drift
python generators/build_configs.py --check
python generators/build_eval_config.py --variant all --check
```

Re-run `--check` after every miao upgrade: ladders and overrides are decided by *constructing* each
volume, so a change in miao's level selection changes the correct output. This is not a text
transform.

Run these as cluster jobs, not in an interactive session — they open every volume in the corpus.

`census_data_tree.py` and `describe_config.py` read stores through `generators/ome_meta.py`. The
corpus quirks live there — the group-level outer transform, OME 0.4 vs 0.5, zarr2 vs zarr3, the
CellMap stores with a clobbered root — so fix them there rather than in either caller.

## Before you extend this

- **`data/` is not stable.** It went 440 → 492 stores in two hours while these configs were being
  built, and a config generated mid-way acquired a dangling path. Regenerate and `--check` before
  trusting a stale config.
- **CellMap is allowlisted.** Only `jrc-hela-2`, `jrc-hela-3`, `jrc-cos7-1a`, `jrc-cos7-1b`,
  `jrc-macrophage-2`, `jrc-mus-nacc-1` are ingested. Update `CELLMAP_READY` in
  `generators/build_configs.py` by **asking the data owners** — presence on disk does not mean
  finished. Adding the remaining seven recovers 2.60 T.
- **Non-`uint8` volumes need an intensity window.** miao's default divides by the dtype maximum,
  which crushes a 16-bit container holding 9–13 bits by ~100×. The generator refuses to emit
  without one; derive with `generators/derive_windows.py` and append to
  `source/normalize_windows.yaml` (43 entries).
- **Check delivered instances, not the label dtype.** miao resamples labels through float32, so
  64-bit segment ids collapse. MICrONS minnie65 returns **1** instance per patch where the store has
  50–120, while the tensor is still `int64`. `build_eval_config.py` gates on distinct ids in patches
  miao actually returns.
- **Read cost is concentrated.** Three z-anisotropic volumes are ~9% of an epoch but half the bytes
  read, and one needs ~10 GB per dataloader worker. Size the LSF reservation for
  `num_workers × ~10 GB`, or exclude them.
- Use `multiprocessing_context="forkserver"` or `"spawn"`: a fork-based DataLoader aborts, because
  `VolumeDataset.__init__` opens tensorstore handles.

## Where the detail is

- **Generated config headers** — per-volume provenance, every override, and every rejection with its
  cause. Usually the fastest answer to "why isn't volume X in here?".
- **Generator docstrings** in `generators/` — the rules and the traps behind each one.
- **[NOTES.md](NOTES.md)** — measurements, corpus defects found, and the reasoning record.

Validated against **miao 0.3.0**. These configs will not work meaningfully on miao < 0.3.0.
