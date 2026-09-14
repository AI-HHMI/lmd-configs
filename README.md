# lmd-configs

This repository produces `miao` dataset configurations for the `lmd-v0.0.1` dataset.
It contains two kinds of configuration: pretraining configs, which describe a large collection
of unlabelled volumes for self-supervised training, and evaluation configs, which describe a 
small, deliberately chosen set of annotated volumes for scoring a trained model.

Configurations are not written or edited manually. Instead, you write a short file called a recipe 
and `build.py` produces the configuration from it. A recipe is typically eight
lines describing the basic features of a configuration, whereas the configuration file it produces is 
typically several hundred lines, because most of that file is the result of opening every candidate volume 
and working out which ones fit and what scale ladder each one needs.

## Installation

The repository needs Python 3.11 or newer. After cloning the repository, you can install it in editable mode:

```bash
pip install -e .
pip install -e ".[dev]"       # includes pytest for development
```

The corpus path is set in `corpus/data_path.yaml`, which ships with the correct value. 
If the corpus ever moves, you would need to edit just that one line.

## Structure

The repository is organised into six directories. You will normally only need to edit the first one.

| directory | contents |
| --- | --- |
| `recipes/` | the recipes you author, one per configuration |
| `configs/` | the generated configurations, under `pretraining/` and `eval/` |
| `corpus/` | measured facts about `../data` that a build depends on |
| `lmd/` | the code that turns a recipe into a configuration |
| `jobs/` | shell wrappers for submitting the slow commands to the cluster |
| `tests/` | fast checks that run in a few seconds |

There are three main commands. Most users only need the first two.
```bash
python describe.py CONFIG     # reports what is in a configuration; read-only and immediate
python build.py               # produces configurations from recipes; submit this to the cluster
python measure.py             # refreshes the contents of corpus/; needed only occasionally
```

## Pre-built configs
There are currently six pre-built configurations:

| file | scale ladder | intended use |
| --- | --- | --- |
| `configs/pretraining/singlescale_census20260901.yaml` | 8 nm | SimMIM, DINOv3 |
| `configs/pretraining/multiscale_census20260901.yaml` | 8, 16, 32 nm | MAE, MUViT |
| `configs/eval/instance_seg_v1_singlescale_census20260901.yaml` | 8 nm | scoring a single-scale model |
| `configs/eval/instance_seg_v1_multiscale_census20260901.yaml` | 8, 16, 32 nm | scoring a multi-scale model |
| `configs/eval/instance_seg_v1_fast_singlescale_census20260901.yaml` | 8 nm | faster single-scale eval config |
| `configs/eval/instance_seg_v1_fast_multiscale_census20260901.yaml` | 8, 16, 32 nm | faster multi-scale eval config |

The evaluation configuration must match the scale ladder of the pretraining configuration a model
was trained under, because the ladder is part of the model's input contract. A multi-scale model
consumes a three-rung stack and cannot be run by a single-scale loader.

Every volume named in an evaluation configuration is automatically excluded from every
pretraining configuration, so a model pretrained here has never seen the data it will be scored
on. You do not need to arrange this yourself and you cannot accidentally defeat it.

## Inspecting a config
`describe.py` takes either a config or a census file and describes its contents:

```bash
python describe.py configs/pretraining/singlescale_census20260901.yaml   # one config
python describe.py corpus/census-20260901.csv                            # the whole corpus
```

Given a config, it reports the size distribution, the species and modality mix, how far each volume is resampled, 
how concentrated the sampling is, and how many bytes an epoch reads.

Given a census, it reports the complete inventory of `../data` instead. Every store is included in the report,
even the ones no config can contain, and a short section says how many `miao` can load and what
blocks the rest.

Both are read-only, take about a second to run, and need nothing else to have been run first.

<!-- ## Using a config

```python
import yaml, torch
from miao.config import MiaoConfig
from miao.dataset import VolumeDataset

cfg = MiaoConfig(**yaml.safe_load(
    open("configs/pretraining/singlescale_census20260901.yaml")))
loader = torch.utils.data.DataLoader(
    VolumeDataset(cfg), batch_size=8, num_workers=8,
    multiprocessing_context="forkserver",
)
```

You should use the `forkserver` or `spawn`multiprocessing context, because a fork-based DataLoader 
aborts when `VolumeDataset` opens tensorstore handles. You should size the cluster reservation for 
roughly ten gigabytes per worker, because a few strongly anisotropic volumes account for a large 
share of the bytes read. When scoring a multi-scale evaluation, take rung zero: miao returns one 
label per scale, and only the finest matches the stored ground truth, while the coarser rungs cover
a larger physical extent and are context rather than targets. Finally, do not remove the `bounding_box` 
from an evaluation entry. It is a measured quantity, not a speed optimisation, and two volumes in the 
evaluation set have no annotation at all in their own central block, so dropping it would score empty 
space as background and return a plausible number that means nothing. -->

## Adding or changing a config

You can add or change a config by copying an existing recipe, editing the settings you want to change, and rebuilding:
```bash
cp recipes/pretraining/singlescale.yaml recipes/pretraining/singlescale_patch128.yaml
# e.g. edit the new file with: patch: 128
bsub -P miaai -n 8 -o build.log \
    'jobs/build.sh recipes/pretraining/singlescale_patch128.yaml'
```
`jobs/build.sh` passes its arguments through to `build.py`, so naming a recipe builds only that
one. Given no arguments, it builds every recipe under `recipes/`, which is the right default for a
rebuild after a `miao` upgrade or a corpus change, but wasteful when you have added a single recipe,
because the pretraining recipes open every candidate volume in the corpus. Building a subset never
gives a different result from building everything, since each configuration depends only on its
own recipe and the inputs that recipe pins.

`recipes/TEMPLATE.yaml` documents every field, what it controls, and what goes wrong if it is set
badly. A recipe is fully validated before any volume is opened, so a misspelt key or an illegal
value fails immediately and names the field, rather than producing a subtly wrong configuration
half an hour later.

Every setting that determines the contents of a configuration is set in its recipe. `build.py` has
no options that change what ends up in a file: not the patch size, not the scale ladder, not the
size floor, not the selection, not the corpus. Naming recipes on the command line only selects
which ones to build, and each one produces the same output either way. This is what makes a configuration reproducible
from committed files alone, and it is what allows `build.py --check` to distinguish a deliberate
setting from a mistake.

For an experiment you do not intend to keep, put the recipe in `recipes/scratch/`. That directory
is ignored by git and builds into `configs/scratch/`, so a throwaway cannot become a committed
configuration that nobody can account for.

Neither kind of configuration ever changes on its own. Both pin a dated snapshot of the corpus
through the `corpus:` field, so rebuilding reproduces the same file until somebody edits a
committed input. This matters equally on both sides: a pretraining set that grew silently would
invalidate comparisons between models just as thoroughly as an evaluation set that did.

What differs between them is how the volume list is expressed, and the reason is the nature of
the two sets rather than any difference in how strictly they are held fixed. A pretraining set is
defined by a property, so a pretraining recipe **selects**: it states a scale ladder, a patch
size, a sampling exponent, an optional size floor and, optionally, a `select:` block naming the
part of the corpus to draw from, and the builder finds every volume in the pinned snapshot that
satisfies them. It never enumerates volumes, which is why adopting newly ingested data is a
one-line change to the pin: a volume that arrives later satisfies the same rule as the ones
already there. An evaluation set is a curated judgement about which
annotated volumes are worth scoring and cannot be reduced to a rule, so an evaluation recipe
**enumerates** its volumes, and each entry carries a note saying why it belongs there.

To add a volume to an evaluation set, add four lines to the recipe naming the store, a short name,
the label group, and a note explaining why the volume belongs there. Then run
`jobs/measure.sh --gt` to measure the annotated region, and rebuild. The same list drives both the
measurement and the build, so there is nothing to keep in step.

If you revise an evaluation set that has already been used to produce published numbers, create a
new version rather than editing the existing one. The version is part of the filename, so
`instance_seg_v2` is a new file alongside `instance_seg_v1` and the older scores remain meaningful.

## Selecting a subset

To select a specific modality, species, lab, or any other subset that can be named with a pattern, 
you can add a `select:` block to the recipe:

```yaml
kind: pretraining
title: lmd-v0.0.1 pretraining — LICONN only — single scale (8 nm)
corpus: census-20260901
ladder_nm: [8]
patch: 256
size_weighting_exponent: 0.4
min_voxels: 1e8
select:
  source: [liconn, flyliconn]
```

`select:` takes any of five keys:
-  `modality`, `species` and `source` match the first three
`-`-separated tokens of a store's parent name, which follows the convention
`<modality>-<species>-<source>-<rest>`, so `exm-mouse-liconn-ExPID150` is ExM, mouse, LICONN.
- `include` and `exclude` are glob patterns over the full volume name `<parent>/<crop>`, matched the
same way `corpus/quarantine.yaml` matches. 

Every key you give must be satisfied, and within a key
any listed value counts, so `species: [mouse]` together with `source: [liconn, flyliconn]` gives
mouse LICONN only. The naming convention is the only machine-readable provenance the corpus has,
and `python describe.py corpus/census-20260901.csv` lists the modality, species and source tokens
present, which is where to look up a spelling.

A selection is a recipe's choice of what to train on, not a judgement about the data. A store that
no recipe should use, because it is mid-ingest or known bad, belongs in `corpus/quarantine.yaml`
with a reason and an owner, and is excluded from every configuration; a store that one recipe does
not want is excluded in that recipe, and every other recipe keeps it. Evaluation recipes have no
`select:`, because they enumerate their volumes.

## When new volumes appear in `../data`

Running `build.py` after new data arrives changes nothing, and this is deliberate. Each recipe
pins a dated snapshot of the corpus through its `corpus:` field, so a rebuild reproduces the
existing configurations exactly. A training set that grew silently would invalidate comparisons
against previously trained models in the same way that a changing evaluation set would.

Adopting new data is therefore an explicit decision, and it takes three steps:
```bash
bsub -P miaai -n 2 -o census.log 'jobs/measure.sh --census'
# edit the recipes that should move: corpus: census-20261015
bsub -P miaai -n 8 -o build.log jobs/build.sh
```
The census is a metadata-only pass over `../data` that takes a few seconds and writes a new dated
file into `corpus/`. Editing the `corpus:` field of a recipe is a one-line change. Because the
corpus date is part of the output filename, the rebuild writes a new configuration beside the old
one rather than overwriting it, so a run that is already using the previous configuration is
unaffected.

Afterwards, `python describe.py` on the old and new files will show what you have taken on. Pay
attention to more than the volume count: adding volumes redistributes every existing volume's
share of an epoch, so a model can end up seeing substantially less of a dataset whose entry in the
file has not changed at all.

Two situations require an extra step. If any of the new volumes are not `uint8` and have no
intensity window, the build will refuse and list them, because miao would otherwise normalize them
by dividing by the maximum of their data type, which crushes the contrast of a sixteen-bit volume
that only uses nine to thirteen bits. Run `jobs/measure.sh --windows` to derive the missing
windows; this reads a large sample of each volume and takes hours, so submit it as a job to the cluster. 
If some of the new volumes should not be used at all, for example because they are still being ingested, 
add an entry to `corpus/quarantine.yaml` giving a glob pattern, a reason, a date, and either a person who
can lift the exclusion or a note that it is permanent.

Finally, `build.py` and `describe.py` both report when the pinned census no longer matches what is
on disk, in the form `886 stores under data/ now; census-20260901 pinned 883`. Since a pinned
corpus means new data no longer arrives on its own, this message is the only thing that tells you
it is there.

## Verifying
```bash
python -m pytest                                         # a few seconds
bsub -P miaai -n 8 -o check.log 'jobs/build.sh --check'  # regenerates and compares
```
The test suite checks that every configuration loads under miao, that every configuration has a
recipe that produces it, that no evaluation recipe names a volume that is quarantined or does not
exist, and that no ground truth in the corpus has been overlooked.

`build.py --check` regenerates every configuration and compares it against what is committed,
without writing anything. It reports drift, a configuration that no recipe produces, and a recipe
that cannot be built, and it exits non-zero if any of these occur. Run it after every miao upgrade,
because scale ladders are decided by constructing each volume through miao rather than by
arithmetic, so a change in how miao selects levels changes the correct output.

## Things to know before extending this

Keep in mind that the `lmd` dataset is currently not stable. New volumes are added constantly and 
data paths might change silently. 

Unstitched volumes are permanently excluded and should stay that way. They are individual
acquisition tiles rather than assembled volumes, and measurement of their recorded positions shows
that the 105 tiles of one acquisition overlap each other by a median of 87 percent, so 14.8
teravoxels of apparent data represent roughly 0.31 teravoxels of distinct tissue. Weighting them
down does not help, because the redundancy is in the content rather than in how often they are
sampled. If a stitched version of one of these acquisitions is ingested later it will not match the
exclusion pattern and will be picked up automatically.

Labels can be destroyed in transit without any error being raised. miao resamples labels through
32-bit floating point, so 64-bit segment identifiers collapse onto each other, and a volume can
return a single instance per patch while the returned tensor is still of integer type and the
store itself holds tens of thousands. The evaluation builder therefore counts the distinct labels
miao actually delivers rather than trusting the data type, and two candidate volumes are excluded
on that basis.

There is currently no semantic segmentation evaluation. An organelle one was attempted and
withdrawn, because within the CellMap collection the densely annotated multi-class crops are too
small for a 256-voxel patch, while the crops large enough for that patch annotate only one or two
organelles. `NOTES.md` records the measurements and describes the two ways forward.

## Further reading

The header of each generated configuration records what it was built from, how to rebuild it, and
why every rejected volume was rejected. It is usually the quickest answer to the question of why a
particular volume is absent. The module docstrings in `lmd/` explain the rules and the failure
modes behind each step of a build. `NOTES.md` holds the measurements, the corpus defects found so
far, and the reasoning behind decisions that are not obvious from the code.
