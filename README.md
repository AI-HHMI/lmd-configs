# lmd-configs

`miao` dataset configs for the `lmd-v0.0.1` corpus at `/groups/miaai/miaai/lmd-v0.0.1/data`.

Checked out in place at `/groups/miaai/miaai/lmd-v0.0.1/configs`, so paths inside the configs resolve
against the sibling `data/` directory.

| file | purpose | volumes |
| --- | --- | --- |
| `lmvd_pretraining_multiscale_patch256_sizeexp0.4.yaml` | multi-scale config: 8/16/32 nm, for MAE / MUViT | 269 |
| `lmvd_pretraining_singlescale_patch256_sizeexp0.4.yaml` | single-scale config: 8 nm scale, for SimMIM / DINOv3 | 270 |
| `source/lmvd_pretraining_source.yaml` | the original source config (generator input) | 275 |
| `source/normalize_windows.yaml` | per-volume intensity windows (generator input) | 24 |
| `generators/build_configs.py` | produces both configs from the two source files | — |
| `generators/derive_windows.py` | derives a window for a volume that lacks one | — |

**The filename encodes everything that changes what a model trains on**, so grabbing a config by
name tells you what you are getting:

    lmvd_pretraining_<variant>_patch<N>_sizeexp<A>.yaml

- **variant** — the scale ladder: `multiscale` (8/16/32 nm) or `singlescale` (8 nm)
- **patch** — decides which volumes fit and what ladder the rest are given
- **sizeexp** — `size_weighting_exponent`; shifts the largest dataset's share of an epoch from
  73.6% at `0.0` to 17.5% at `0.4`

Deliberately *not* in the name: `samples_per_epoch` and `cache_bytes`, which are bookkeeping and
infrastructure and change nothing about the distribution the model sees.

(`sizeexp`, not `exp` — `exp_factor` means *expansion factor* throughout this corpus and the two
must not be confused.)

## Regenerating

**The two configs are generated. Do not edit them by hand.**

```bash
python generators/build_configs.py                        # both, at the defaults
python generators/build_configs.py --variant multiscale
python generators/build_configs.py --patch 128            # -> ..._patch128_sizeexp0.4.yaml
python generators/build_configs.py --size-weighting-exponent 0.5   # -> ..._sizeexp0.5.yaml
python generators/build_configs.py --check                # verify only, writes nothing

```bash
```

Every generated file carries a provenance header naming its generator, the sha256 of both inputs,
and the miao version used:

```
# generator     generators/build_configs.py  sha256:...
# source        source/lmvd_pretraining_source.yaml  sha256:...
# windows       source/normalize_windows.yaml  sha256:...
# miao          0.3.0
```

`--check` regenerates in memory and compares *parsed* content, so formatting churn is not a failure
but real drift is. It exits non-zero on mismatch — use it in CI.

`--check` compares against the filename implied by the flags you pass, so a repo holding several
variants is checked one at a time.

**Re-run `--check` after every miao upgrade.** The per-volume `resolutions` overrides are decided by
actually constructing each volume, so a change in miao's level selection or centre bounds changes
the correct output. This is not a static text transform.

## Normalization windows

`source/normalize_windows.yaml` is a **per-volume registry, not a per-config artifact.** A window is
a property of a volume's stored intensity distribution — percentiles of raw level-0 ADU — and does
*not* depend on `patch_size`, `resolutions`, or the scale ladder. That is why the same 24 entries
serve both configs unchanged, and why they survived the move from 128³ to 256³ patches untouched.

For a different config you **extend it, never recompute it**:

- a config using a subset of these volumes needs no change; unlisted entries are simply unused
- `uint8` volumes never need an entry — miao's default `/255` is correct for them
- only volumes that are non-`uint8` **and** absent from the registry need work

It currently covers 24 volumes: the non-`uint8` members of the 275 in the source config. `data/`
holds 399 `.zarr` stores, so most of the corpus is uncovered — including the 5 dropped 3-channel
volumes, all `uint16`, which would need windows if re-exported single-channel and added back.

`build_configs.py` **refuses to generate** if a kept volume is non-`uint8` and has no window, rather
than silently emitting one that miao would divide by 65535. To satisfy it:

```bash
python generators/derive_windows.py --config lmvd_pretraining_multiscale_patch256_sizeexp0.4.yaml \
    >> source/normalize_windows.yaml
```

That samples seeded, chunk-aligned 128³ level-0 blocks, builds an exact integer histogram, and emits
`[p0.1, p99.9]`. Re-deriving a committed window reproduces it to within a few percent of window
width — except the C. elegans `int16` volume, whose upper percentile lands in bright stripe
artefacts and moves by tens of percent between runs. Raise `--blocks` for a tighter estimate.

## Validated against

miao **v0.3.0** (`55730f4`). **These configs are coupled to a miao version** — see the `exp_factor`
change below for why. v0.3.0 is the first release that (a) applies the group-level outer transform
automatically, (b) ships `size_weighting_exponent`, and (c) sets `extra="forbid"` on the config
models, so unknown or removed keys raise instead of being silently dropped.

That last change is the general fix for the class of bug described below, but note it does **not**
catch the `exp_factor` problem — `exp_factor` is still a valid field; it is the *combination* with
an outer transform that is wrong.

These configs will not work meaningfully on miao < 0.3.0: without outer-transform support every ExM
volume resolves 15–32× too coarse.

## Changes from the original config (`9b27e8d`)

The original did not construct — `VolumeDataset.__init__` raised on the 11th volume.

### 1. `exp_factor` removed from all 33 ExM volumes

The zarrs already encode the expansion in their OME-NGFF **multiscale-level (group)
`coordinateTransformations` scale**, which equals exactly `1/exp_factor` on every spatial axis of all
33 volumes. miao applies that automatically as of v0.3.0, so also setting `exp_factor` applied the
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
pan-protein and RIM1/2 / Homer1 / pan-protein), not colour, so they cannot be averaged.
`output_axes: lxyz` does not help — miao squeezes the channel axis only when singleton. Re-exporting
the pan-protein channel as single-channel zarrs would bring them back.

### 3. Per-volume `resolutions` overrides for undersized volumes

The coarsest rung needs `patch_size × coarsest_resolution` nm of extent on **every** axis — at 256³
and 32 nm that is **8192 nm**. Volumes below that raise `no valid sampling region`.

Each such volume gets a ladder that keeps 1:2:4 octave spacing but is shifted finer until the patch
fits with room to move: `[r/4, r/2, r]` for the largest feasible `r`, with a 1.25× margin so no
volume is left with a single valid patch centre.

- multi-scale: **224** overrides (was 192 at patch 128³)
- single-scale: **137** overrides (was 60) — one 8 nm scale needs only 2048 nm, so the constraint is
  weaker

Doubling the patch does not drop any volume here: the generator shifts ladders finer rather than
discarding. The cost shows up as read volume and interpolation instead — see Known issues.

Affected: `em-drosophila-flyem-cns-mito-gt-v6`, `em-zebrafish-fish1`, `em-mouse-Kasthuri15`.

### 4. Per-volume `normalize_min` / `normalize_max` for 24 volumes

miao's default divides integer images by `iinfo(dtype).max`. The 245 `uint8` volumes land correctly
in `[0, 1]`; the 23 `uint16` and 1 `int16` volumes hold ~9–13 bits of signal in a 16-bit container,
so dividing by 65535 crushes them. Measured: median per-patch std **0.0020** vs **0.2405** for
`uint8` — a **122×** contrast gap, with the ExM half of the corpus arriving effectively black.

Windows are `[p0.1, p99.9]` of raw stored ADU from exact integer histograms over 206–528 M level-0
voxels per volume. The gap closes to **2.9×**, and the residual is real biology: ExM is 89–95%
background by voxel count.

`p99.9` saturates ~1% of above-background structure (worst case 2.1%). `p99.5` would saturate 6.2%
and `p99` 12.3%, flattening a fifth of the puncta the experiment exists to capture. The clipped
voxels are **not** hot pixels — 89–99% sit in connected components of ≥27 voxels, so the interiors of
the brightest puncta do flatten. Fine for SSL texture; wrong if a downstream task quantifies punctum
brightness, where `p99.99` would be needed.

`em-celegans-funceworm-jrc_HPF-TAOTO-ME-S2_6x6nm_RegAffine-flattened/crop-001` is the only `int16`
volume and the largest in the corpus. Its tissue is entirely negative (background mode −1048) and the
unclamped dtype-max path emitted negative values. Its window also excludes an isolated fill-value
spike at exactly 0. Its `normalize_max` is the one unstable window (re-derivations give 551 / 652 /
223) — do not read precision into it.

### 5. `em-mouse-Kasthuri15-ac3ac4-cortex/crop-004_ac4val_20slices` dropped (multi-scale only)

20 z-slices × 29 nm = 580 nm. Retained in the single-scale config, where it still needs a heavy
override.

## `size_weighting_exponent`

Both shipped configs set `0.4`, and it appears in their filenames. miao draws a volume with probability ∝ `weight * size ** exponent`, where
`size` is the number of distinct stored voxels the sampler can reach. **`size` is computed by miao;
it is never specified per volume.**

At the default `0.0` the draw is uniform, sending **~73%** of every epoch to the
`em-drosophila-flyem-cns-mito-gt-v6` crops, which hold **0.19%** of the corpus content.

| exponent | volume ESS | parent ESS (of 44) | top parent |
| --- | --- | --- | --- |
| 0.0 | 269.0 | 4.3 | 73.6% |
| 0.3 | 135.0 | 17.2 | 30.3% |
| **0.4** | **82.4** | **20.2** | **17.5%** |
| 0.5 | 52.6 | 20.1 | 13.7% |

## Known issues, not fixed here

- **Read cost at 256³ is dominated by three volumes — see below.** Not a correctness problem, and
  not a GPU-memory one.
- **Interpolated detail is substantial at 256³.** 192 of 269 multi-scale volumes have a finest rung
  below 4 nm on data stored at 8 nm (median finest 1.60 nm), i.e. ≥2× upsampling per axis. Doubling
  the patch halved the ladders. If that is not wanted, the alternative is dropping small volumes
  rather than shifting their ladders finer.
- **`cache_bytes` is per DataLoader worker, not global.** At 1 GiB and 8 workers that is ~8 GiB
  before transients. A measured A/B at 128³ (128 MiB + `file_io_concurrency: 16` +
  `MALLOC_ARENA_MAX=2`) gave 3× smaller RSS and ~10% more throughput.
- **A fork-based DataLoader aborts** — `VolumeDataset.__init__` opens tensorstore handles. Use
  `multiprocessing_context="forkserver"` or `"spawn"`.
- A few volumes carry 12–22% exact-zero padding; `bounding_box` is the right tool and is unset.
- `exm-drosophila-flyliconn-FlyID47-2ndgel-DUP-S7-B2-40XW-20260620/crop-001_raw` is near-blank
  relative to its same-prep sibling. Consider dropping or re-exporting.

## Read cost, and three volumes worth revisiting

At `patch 256³` the multi-scale config reads an expected **161 M voxels per sample**, ~8× the 128³
figure. That cost is not spread evenly:

| read / sample | share of epoch | levels read | pyramid levels | level-0 voxel (nm) | volume |
| --- | --- | --- | --- | --- | --- |
| 1192 M | 2.80% | `[0, 0, 0]` | 8 | `[4.0, 4.0, 33.0]` | `em-human-H01-cortex/crop-001` |
| 759 M | 3.07% | `[0, 0, 0]` | 7 | `[4.3, 4.3, 45.0]` | `em-drosophila-FANC-vnc/crop-002` |
| 759 M | 3.07% | `[0, 0, 0]` | 7 | `[4.3, 4.3, 45.0]` | `em-drosophila-FANC-vnc/crop-001` |

**Those three are 8.9% of the epoch but 49.6% of all bytes read.** Excluding them drops the expected
read to 89 M voxels/sample, 1.8× cheaper, for 9% less sampling coverage.

The cause is not their size — it is z-anisotropy defeating pyramid selection.
`_select_level_for_resolution` only accepts a level whose voxel is ≤ the target on **every** axis, so
a z voxel of 33 or 45 nm disqualifies every level at the 32 nm target. All three therefore read
**level 0 at all three scales** despite having 7–8 levels available. `em-human-H01-cortex/crop-001`
reads a 1024×1024×250 block for its coarsest rung alone.

Measured cost of one sample from H01 (256³, this filesystem): **2.29 s and 9.6 GB peak RSS** in the
worker, versus 0.22 s for a typical crop. That is host RAM in a DataLoader worker, not GPU memory —
miao interpolates down to 256³ on the CPU before the tensor reaches the model.

**This does not OOM a well-resourced node** (753 GB here; 16 workers all on H01-class volumes would
be ~154 GB). Two real risks remain:

1. **The LSF reservation, not the node.** LSF kills at `MEMLIMIT` regardless of free memory. Reserve
   for `num_workers × ~10 GB` plus the trainer, or exclude these three.
2. **I/O throughput.** 161 MB/sample at ~600 MB/s sustained from `/groups` implies roughly 4
   samples/s, which may starve 8×H200. This estimate is extrapolated from a 128³ measurement and has
   not been re-measured at 256³ under a multi-worker load.

Three ways to revisit, in increasing order of value:

- drop the three volumes from the config (cheapest, loses 9% of sampling coverage)
- lower `--patch` for the multi-scale variant only, keeping 256³ for single-scale
- **add coarser pyramid levels to H01 and the two FANC crops** (data-side; fixes the cause rather
  than the symptom, and helps every future config)

## Provenance

`lmvd_pretraining.yaml` at commit `9b27e8d` is the original as received; it is also kept as
`source/lmvd_pretraining_source.yaml`. Everything after that is documented above and reproducible
from `generators/`.
