#!/usr/bin/env python3
"""The recipe: the one file a user of this repo authors.

A recipe states *intent* -- which ladder, which patch, which corpus snapshot, and either a
selection rule (unlabeled: images only) or an enumerated volume list, each with its label
(labeled). `lmd.build_unlabeled` and `lmd.build_labeled` turn that intent into a miao config by
opening every candidate store and searching for a per-volume ladder that fits. The recipe is six
lines; the config it produces is several hundred, most of which is the result of that search.

Two rules give the recipe its whole value, and both are load-bearing:

1. **Everything that changes the content of a config lives here.** There are no CLI flags that
   change content -- not patch, not the ladder, not the size floor. A config that could be
   altered from the command line would not be reproducible from committed files, which is the
   defect this format exists to remove: two of the four configs that predate it record a
   regeneration command that does not reproduce them.

2. **The corpus snapshot is one of those settings.** `corpus:` pins a dated census, so `build`
   is a pure function of (recipe, census, miao version) and rebuilding never silently mutates a
   config someone has already trained on. Adopting new data is a one-line edit to this file.

3. **The recipe's filename is derived from its settings, and enforced** (since 2026-09-20). The
   name lists every setting that decides a config's content -- `8nm_p256_swe0.4_min1e8_up8` --
   so a directory of hundreds of recipes reads as a table, and `discover` refuses a recipe whose
   filename disagrees with its contents, printing the name it must have. A name that is computed
   cannot lie, which is the objection there was to informative names. The config is the recipe's
   name plus the census tag, in a `configs/` tree that mirrors `recipes/` directory for directory;
   the top directory is the experiment the configs are made for and the next one their kind --
   `lmd_ssl_v3/unlabeled/`, `lmd_ssl_v3/labeled/` -- and the experiment is the human-chosen part
   of the path.

Validation is deliberately noisy. An unknown key, a missing one, or a ladder that is not an
octave series fails here -- before any store is opened -- naming the file, the field and the
legal values. The failure this replaces was silent: a source file missing `output_axes` made
every construction probe fail, which the old generator reported as "no feasible ladder" for
every volume and then wrote a valid, empty config with exit code 0.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .corpus import DEFAULT_WINDOW, _read_box, taxonomy, window_label, windows_registry

REPO = Path(__file__).resolve().parents[1]

# What a config contains, not what it is used for: `unlabeled` configs hold images only, the
# kind the pretraining baselines are; `labeled` configs give every volume a label and the box it
# is annotated in, which is what an eval set is, and a supervised training set equally.
KINDS = ("unlabeled", "labeled")

# Generated configs live under one root, mirroring recipes/ at any depth:
# recipes/lmd_ssl_v3/labeled/x.yaml -> configs/lmd_ssl_v3/labeled/x_<corpus>.yaml. One
# directory holding every build artifact makes "this is generated" structural rather than
# something a reader has to know, and keeps the repo root to directories that each do one job.
OUTPUT_ROOT = "configs"
RECIPE_ROOT = "recipes"
# Since 2026-11-01 the top-level directory under recipes/ is the experiment the configs are made
# for, and the second says the kind (and must agree with `kind:`), so everything one experiment
# uses sits in one place. The gitignored scratch lane, recipes/scratch/, may hold either kind at
# any depth. The layout before (recipes/<kind>/<scale class>/<family>/) is kept under archived/.
SCRATCH_DIR = "scratch"
# Files whose name starts with "_" are not recipes. Reserved for family-level shared settings
# (`_defaults.yaml`) and sweep definitions, which will be expanded into recipes when the first
# sweep is needed; skipping them now means adding them later breaks nothing.
NON_RECIPE_PREFIX = "_"
DEFAULT_MARGIN = 1.25

# Keys every recipe may carry, with the defaults for those that are optional. These four are
# miao globals that do not change which volumes are selected or what ladder they get; they are
# here so that a recipe is a complete description of its output, and absent from the output
# filename because they change nothing about the distribution a model sees.
COMMON_REQUIRED = ("kind", "title", "corpus", "patch")
# Every recipe sets exactly one of these. `ladder_nm` fixes the voxel sizes every patch is read
# at; `resolution_range_nm: [lo, hi]` draws one isotropic voxel size per patch, log-uniform in
# [lo, hi] (miao's `resolution_sampling`), and each volume's range is clipped to what it can
# supply -- see `lmd.probe.fit_range` and `lmd.build_unlabeled.fine_end`.
RESOLUTION_KEYS = ("ladder_nm", "resolution_range_nm")
COMMON_OPTIONAL = {
    # The one human-written part of a name, and only where nothing could be derived: a selection
    # by include / exclude globs must be named by a tag, because nothing says what "*-liconn-*"
    # is meant to be, and it appears in the name as `glob-<tag>`. Anywhere else a tag is refused:
    # a selection by modality / species / source tokens is named `sel-<tokens>` from the tokens
    # themselves, so the name cannot disagree with the selection, and a labeled set is identified
    # by the experiment directory it lives in. Lowercase letters, digits and hyphens;
    # underscores are the separator between the parts of a derived name.
    "tag": "",
    # Which part to draw from: of the census for an unlabeled recipe, of the volumes it lists (or
    # its label patterns pick) for a labeled one. Absent means all of it, which is what every
    # recipe meant before this key existed. See `Selection`.
    "select": None,
    "output_axes": "lcxyz",
    "samples_per_epoch": 1000,
    "notes": "",
    # Advanced, rarely set. Changes how much room the ladder search leaves on each axis,
    # which changes which ladder a volume gets -- so it is here rather than a constant in
    # the builder, and it is recorded in the header whenever it is not the default.
    "search_margin": 1.25,
    # The intensity window: the percentiles [lo, hi] of each volume's stored values that miao
    # maps to 0 and 1. Each pair is measured into a registry of its own (corpus/windows.yaml for
    # the default, corpus/windows_p<lo>-<hi>.yaml otherwise), and a pair other than the default
    # is part of the name (`win1-99`): it changes every image a model sees.
    "window": list(DEFAULT_WINDOW),
    # Whether the window clips. true (miao's default): values outside the window are clipped to
    # it first, so every image lies in [0, 1]. false: the window is a plain linear map, lo -> 0
    # and hi -> 1, and values outside it fall outside [0, 1] (miao's `normalize_clip`, written
    # on every volume). Like the window it changes every image a model sees, so false is part
    # of the name (`noclip`).
    "normalize_clip": True,
}

UNLABELED_REQUIRED = ("size_weighting_exponent",)
# `min_voxels` is OPTIONAL and defaults to no constraint. A size floor is one recipe's
# opinion, not a property of this corpus: a recipe that wants every volume regardless of
# size simply omits it, and one that wants a floor states it in voxels.
UNLABELED_OPTIONAL: dict = {
    "min_voxels": 0,
    # What to do when a volume has no entry in the recipe's window registry.
    #   "refuse" (default) stop the build and list them. Correct when the set is expected
    #                      to be fully windowed: silently dropping volumes from a
    #                      pretraining corpus is as bad as silently mis-scaling them.
    #   "drop"             exclude them and say so loudly in the header. Correct when you
    #                      want a config now from the windowed subset and will widen later.
    # miao's default normalization divides by the dtype maximum, which for a 16-bit
    # container holding ~9-13 bits crushes contrast ~100x, and for a uint8 volume using a
    # narrow band of grey levels several-fold, so neither policy is "just use the default".
    "on_missing_window": "refuse",
    # Resolution cap: how far a volume may be UPSAMPLED to reach the finest rung, per axis.
    # A number applies the same cap on x, y and z; a three-list [x, y, z] sets each. None (the
    # default) is no cap, which is what every recipe meant before this key existed. Judged
    # against the ladder a volume actually receives, so a small volume whose ladder was shifted
    # finer is judged on the finer rung. See `lmd.build_unlabeled.too_coarse`. With a resolution
    # range it raises each volume's fine end instead (`lmd.build_unlabeled.fine_end`).
    "max_upsample": None,
    # Whether to take the volumes outside data/ as well: the entries of corpus/external.yaml, as
    # the pinned census recorded them (whole volumes in other labs' folders: N5, precomputed,
    # zarr). false, the default, is what every recipe meant before the key existed: LMD's stores
    # only. true is part of the name (`ext`), because it changes which volumes a model sees. An
    # LMD store that is a crop of an external volume the config holds is then left out (the
    # entry's `covers:`), so its tissue is not drawn twice.
    "external": False,
}

# Keys of a `select:` block. The first three are the taxonomy tokens of a store's parent name;
# the last two are globs over the full "<parent>/<crop>" name.
SELECT_KEYS = ("modality", "species", "source", "include", "exclude")

LABELED_REQUIRED = ("gates",)
# A labeled recipe names its volumes under `volumes:`, selects them by label name under `labels:`,
# or both; see `select_by_labels`. A `select:` block then keeps the part of them it names, by
# modality, species, source or name, as it does for an unlabeled recipe; see `Recipe.selected`.
# `box` decides what a whole-region volume's bounding box is: the
# label's measured non-zero extent (the default), or the whole label array for labels that
# annotate all of it, where every zero is annotated background. `size_weighting_exponent` is the
# unlabeled key, optional here; unset, miao samples every volume equally.
#
# `crop_regions_to` makes a cheap sibling of an eval: same volumes, same labels, same gates,
# but each measured region is cropped to a centred box of this size before it is emitted. It
# exists because scoring cost is dominated by mutex watershed, which is roughly linear in voxels
# and needed 1.70 TB resident for a single 7 G voxel volume. Cropping keeps every modality in the
# set, which is what a fast eval has to preserve if its rankings are to mean anything, and gives
# up absolute comparability, which it does not need.
#
# `max_upsample` is the unlabeled resolution cap, and here only with `resolution_range_nm`, where
# it raises the fine end of a volume's range. A labeled ladder does not apply it.
LABELED_OPTIONAL: dict = {"volumes": [], "labels": [], "box": "nonzero", "rejected": [],
                          "crop_regions_to": None, "size_weighting_exponent": None,
                          "max_upsample": None}
BOX_MODES = ("nonzero", "label_array")

# Label groups a `labels:` pattern may select. Ground truth follows `<provenance>-<class>-<name>`;
# `auto_pred-*` is model output, and a group outside the convention (a stray `labels/output`) is
# unknown, so a pattern never selects either.
GROUND_TRUTH_PREFIXES = ("public_gt-", "manual_gt-", "proofread-")

# Keys of one `rejected:` entry. `what` and `why` are prose for a reader. `specimens` is the
# machine-checkable part: the exact store parents this rejection accounts for, which is what
# the coverage audit matches against. Prose matching was tried and failed three times in one
# afternoon -- an entry written "exm-...-FlyID10-.../crop-001" or "em-human-CellMap jrc-hela-2"
# reads as covering a specimen while matching nothing. If a rejection is about specimens, list
# them; if it is about a kind of label, omit the field and it excuses no specimen.
REJECTION_KEYS = {"what", "why", "specimens"}

GATE_KEYS = {"min_gt_density", "budget_gvox", "min_distinct_labels", "patch_probes",
             "min_region_gvox", "fit_patch"}
VOLUME_REQUIRED = ("store", "name", "label")
VOLUME_OPTIONAL = {"region": "whole", "note": "", "label_fill": None, "weight": None}


class RecipeError(Exception):
    """A recipe is malformed. The message names the file, the field and what was expected."""


@dataclass(frozen=True)
class Gates:
    """Thresholds a labeled volume must clear. `min_distinct_labels` is optional because it is an
    instance-segmentation test: a semantic-segmentation set omits it and is scored on density
    alone."""

    min_gt_density: float
    budget_gvox: float
    min_distinct_labels: int | None = None   # distinct non-zero label values per patch
    patch_probes: int = 16       # patches per volume for the delivered-id gate (4 until 2026-11-01)
    min_region_gvox: float = 0.0  # smallest annotated region worth scoring
    # Size filter per axis: a volume whose box cannot hold one patch at the recipe's own ladder is
    # dropped, rather than moved onto a finer ladder (upsampled) as it is by default. Judged by
    # constructing it in miao, which needs the box to exceed the patch by at least a voxel.
    fit_patch: bool = False


@dataclass(frozen=True)
class LabeledVolume:
    """One enumerated labeled volume.

    `store` is a store of data/ or a volume of corpus/external.yaml that lists `label` among its
    labels. `region` says which part of the label is used:

      "whole"                         the label's full measured extent;
      {x: [lo, hi], y: ..., z: ...}   a box, in the image's level-0 voxels: for a volume that
                                      supplies several pieces (a test box, a fit box and what is
                                      left for training), which only their position tells apart;
      [x, y, z]                       a centred sub-box of this edge, the older form, kept for the
                                      sets that were measured with it.

    Which one it is decides what `lmd.gt` measures and under which key, so the recipe is also the
    input to the measurement pass -- there is no second list to keep in sync.

    `label_fill` is miao's volume option of that name: the entry then carries no bounding box, a
    window only has to have its centre on the label array, and the part of its label outside the
    array takes this value (one the loss ignores, such as -1). For a label smaller than the patch
    whose image extends past it.

    `weight` is miao's volume option of that name: an entry is drawn with probability proportional
    to weight x size ** size_weighting_exponent, and the weight is 1 when the key is left out. It
    is how the boxes of one large volume are made to count as one volume of their total size
    (`build_unlabeled.box_weights` gives those weights).
    """

    store: str
    name: str
    label: str
    region: str | list[int] | dict = "whole"
    note: str = ""
    pattern: str = ""            # the `labels:` pattern that selected it; "" if listed by hand
    label_fill: int | None = None
    weight: float | None = None

    @property
    def is_subbox(self) -> bool:
        """A centred sub-box, given by its edge."""
        return isinstance(self.region, list)

    @property
    def is_box(self) -> bool:
        """A box given by its position."""
        return isinstance(self.region, dict)

    @property
    def box_xyz(self) -> list[list[int]] | None:
        """The box of an `is_box` entry as [[lo, hi], [lo, hi], [lo, hi]] in x, y, z."""
        if not self.is_box:
            return None
        return [[int(self.region[a][0]), int(self.region[a][1])] for a in "xyz"]


@dataclass(frozen=True)
class Selection:
    """Which part a recipe draws from: of the census for an unlabeled recipe, of the volumes it
    lists and its label patterns pick for a labeled one (`Recipe.selected`).

    Absent from a recipe, the selection is the whole census, which is what every recipe meant
    before this existed. Stated, it narrows: every key given must be satisfied, and within a key
    any listed value matches. `modality`, `species` and `source` are the first three tokens of a
    store's parent name, `<modality>-<species>-<source>-<rest>`, the split `lmd.corpus.taxonomy`
    makes and `describe.py` reports by. `include` and `exclude` are globs over the full volume
    name "<parent>/<crop>", matched the way corpus/quarantine.yaml matches.

    This is one recipe's choice of what to train on, not a judgement about the data. A store no
    recipe should use -- mid-ingest, known bad -- belongs in quarantine.yaml with a reason and an
    owner, and is excluded from every config; a store this recipe merely does not want is
    excluded here, and every other recipe keeps it.
    """

    modality: tuple[str, ...] = ()
    species: tuple[str, ...] = ()
    source: tuple[str, ...] = ()
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()

    def matches(self, name: str) -> bool:
        """Does the volume "<parent>/<crop>" satisfy every stated key?"""
        mod, sp, src = taxonomy(name.split("/", 1)[0])
        if self.modality and mod not in self.modality:
            return False
        if self.species and sp not in self.species:
            return False
        if self.source and src not in self.source:
            return False
        if self.include and not any(fnmatch.fnmatch(name, g) for g in self.include):
            return False
        if self.exclude and any(fnmatch.fnmatch(name, g) for g in self.exclude):
            return False
        return True

    def check(self, names) -> list[str]:
        """Why these store names cannot satisfy the selection, or [] if they can.

        Run against the pinned census before a build. A recipe pins its census, so a value that
        matches nothing there can never match anything for that recipe: it is a misspelling, or
        a pattern meant for a future census, and either way the alternative is a config that is
        silently smaller -- or silently not narrowed at all -- than the recipe reads. The
        generator this repo replaced once wrote a valid, empty config with exit code 0.
        """
        names = list(names)
        axes = ("modality", "species", "source")
        present: dict[str, set[str]] = {a: set() for a in axes}
        for n in names:
            for axis, tok in zip(axes, taxonomy(n.split("/", 1)[0])):
                if tok:
                    present[axis].add(tok)
        problems = []
        for axis in axes:
            for tok in getattr(self, axis):
                if tok not in present[axis]:
                    have = ", ".join(sorted(present[axis], key=str.lower))
                    problems.append(f"select.{axis}: {tok!r} is the {axis} of no store. "
                                    f"Present: {have}")
        for key in ("include", "exclude"):
            for g in getattr(self, key):
                if not any(fnmatch.fnmatch(n, g) for n in names):
                    problems.append(f"select.{key}: {g!r} matches no store name")
        if not problems and not any(self.matches(n) for n in names):
            problems.append("every value matches some store, but no store satisfies all of "
                            "them at once")
        return problems


@dataclass(frozen=True)
class Recipe:
    path: Path
    kind: str
    title: str
    corpus: str
    ladder_nm: list[float]            # [] when the recipe samples from resolution_range_nm
    patch: int
    output_axes: str
    samples_per_epoch: int
    notes: str
    search_margin: float = 1.25
    on_missing_window: str = "refuse"
    size_weighting_exponent: float | None = None
    min_voxels: int = 0          # 0 == no size constraint
    select: Selection | None = None   # None == the whole census
    max_upsample: tuple[float, float, float] | None = None   # per xyz axis; None == no cap
    gates: Gates | None = None
    crop_regions_to: list[int] | None = None
    volumes: list[LabeledVolume] = field(default_factory=list)
    labels: tuple[str, ...] = ()      # label-name globs, in order of preference
    box: str = "nonzero"              # see BOX_MODES
    rejected: list[dict] = field(default_factory=list)
    tag: str = ""
    window: tuple[float, float] = DEFAULT_WINDOW   # percentiles mapped to 0 and 1
    normalize_clip: bool = True       # False: the window is a linear map and clips nothing
    resolution_range_nm: tuple[float, float] | None = None   # (lo, hi); None == a fixed ladder
    external: bool = False            # True: also the volumes of corpus/external.yaml

    # -- derived ------------------------------------------------------------

    @property
    def has_size_floor(self) -> bool:
        return bool(self.min_voxels)

    @property
    def samples_resolution(self) -> bool:
        """True when every patch is read at a voxel size drawn from `resolution_range_nm`."""
        return self.resolution_range_nm is not None

    @property
    def windows_path(self) -> Path:
        """The registry this recipe's windows come from (see `lmd.corpus.windows_registry`)."""
        return windows_registry(self.window)

    @property
    def window_text(self) -> str:
        """How a config header states the window: which percentiles, and whether it clips."""
        what = f"{window_label(self.window)} of each volume's stored values -> "
        if self.normalize_clip:
            return what + "[0, 1]"
        return what + ("0 and 1, NOT clipped (`normalize_clip: false` on every volume): values "
                       "outside the window fall outside [0, 1]")

    @property
    def scale_class(self) -> str:
        """`singlescale` for a one-rung ladder, `multiscale` for more, `sampled` for a range."""
        if self.samples_resolution:
            return "sampled"
        return "singlescale" if len(self.ladder_nm) == 1 else "multiscale"

    @property
    def rel_dir(self) -> Path:
        """The recipe's directory relative to recipes/: `lmd_ssl_v3/unlabeled`,
        `lmd_ssl_v3/labeled`, `scratch`. Mirrored under configs/."""
        try:
            return self.path.resolve().parent.relative_to((REPO / RECIPE_ROOT).resolve())
        except ValueError:
            # A recipe outside the repo's recipes/ tree (tests, ad-hoc paths): file its output
            # under the gitignored scratch lane, configs/scratch/<kind>/.
            return Path(SCRATCH_DIR) / self.kind

    @property
    def family(self) -> str:
        """The directories below the kind, if any: an optional grouping inside an experiment."""
        parts = self.rel_dir.parts
        return "/".join(parts[2:]) if len(parts) > 2 else ""

    @property
    def name(self) -> str:
        """The recipe's path under recipes/ without `.yaml`, e.g.
        `lmd_ssl_v3/unlabeled/8nm_p256_swe0.4_min1e8_up8_win1-99`. Unique across the repo (paths are)."""
        return "/".join([*self.rel_dir.parts, self.path.stem])

    @property
    def derived_name(self) -> str:
        """The filename stem this recipe's settings dictate.

        Every setting that changes what a config contains is in it, in a fixed order, so that a
        directory listing reads as a table and two recipes cannot differ invisibly. Settings that
        change no volume and no ladder (output_axes, samples_per_epoch) are not.
        Optional parts appear only when they are not the default, so the common case stays short.

            unlabeled    [ext_][sel-<tokens>_][glob-<tag>_]<ladder>nm_p<patch>_swe<exp>
                         _<min1e8|nofloor>_<up8|up4x4x8|upany>[_provisional][_margin<m>]
                         [_win<lo>-<hi>][_noclip]
            labeled      [sel-<tokens>_][glob-<tag>_]<ladder>nm_p<patch>[_swe<exp>][_up<cap>]
                         [_crop<edge>][_arraybox][_win<lo>-<hi>][_noclip]

        `<ladder>nm` is `8nm` or `8-16-32nm` for a ladder and `4to16nm` for a resolution range.
        `ext` says the recipe also takes the volumes outside data/ (`external: true`).
        `sel-<tokens>` is derived from a modality / species / source selection and so cannot
        disagree with it; `glob-<tag>` is the only human-written part, required when a recipe
        selects by include / exclude patterns, which nothing could name automatically.

        The directory carries the rest of the meaning (which experiment the config is made for)
        -- for a labeled recipe that includes which volumes it lists or which label
        patterns it selects by, which are too long for a name -- and the census tag is appended
        to the config filename by `out_path`.
        """
        parts: list[str] = []
        if self.external:
            parts.append("ext")
        if self.select is not None:
            toks = [*self.select.modality, *self.select.species, *self.select.source]
            if toks:
                parts.append("sel-" + "-".join(toks))          # derived: cannot disagree
            if self.select.include or self.select.exclude:
                parts.append(f"glob-{self.tag}")               # human-named: the tag is required
        if self.samples_resolution:
            lo, hi = self.resolution_range_nm
            parts.append(f"{lo:g}to{hi:g}nm")
        else:
            parts.append("-".join(f"{r:g}" for r in self.ladder_nm) + "nm")
        parts.append(f"p{self.patch}")
        if self.kind == "unlabeled":
            parts.append(f"swe{self.size_weighting_exponent:g}")
            parts.append(f"min{_short_number(self.min_voxels)}" if self.min_voxels else "nofloor")
            parts.append("up" + _cap_label(self.max_upsample) if self.max_upsample else "upany")
            if self.on_missing_window == "drop":
                parts.append("provisional")
            if abs(self.search_margin - DEFAULT_MARGIN) > 1e-9:
                parts.append(f"margin{self.search_margin:g}")
        else:
            if self.size_weighting_exponent is not None:
                parts.append(f"swe{self.size_weighting_exponent:g}")
            if self.max_upsample:
                parts.append("up" + _cap_label(self.max_upsample))
            if self.crop_regions_to:
                edge = self.crop_regions_to
                parts.append("crop" + (str(edge[0]) if len(set(edge)) == 1
                                       else "x".join(str(e) for e in edge)))
            if self.box == "label_array":
                parts.append("arraybox")
        if self.window != DEFAULT_WINDOW:
            parts.append("win" + window_label(self.window).removeprefix("p"))
        if not self.normalize_clip:
            parts.append("noclip")
        return "_".join(parts)

    def name_problem(self) -> str | None:
        """Why this recipe's filename is wrong, or None. Enforced by `discover`, not by `load`, so
        that a recipe can be read from anywhere (tests, a scratch copy) while every recipe in the
        repo tree is held to its name."""
        want = self.derived_name
        if self.path.stem == want:
            return None
        return (f"{self.path}: a recipe is named by its settings, and these settings spell"
                f"\n    {want}.yaml\n"
                "Rename the file (git mv) -- or, if the NAME is what you meant, change the "
                "settings to match it.")

    def selected(self, volumes) -> tuple[list, list[str]]:
        """(kept, problems) for a labeled recipe: the entries of `volumes` -- the ones it lists and
        the ones its label patterns pick -- that `select:` keeps, by the name of their store, and
        why the selection cannot be satisfied by them, if it cannot (`Selection.check`). Without
        `select:` every entry is kept. The builder and the label measurement both go through
        this, so that what is measured is what is built."""
        volumes = list(volumes)
        if self.select is None:
            return volumes, []
        return ([v for v in volumes if self.select.matches(v.store)],
                self.select.check(v.store for v in volumes))

    @property
    def corpus_tag(self) -> str:
        """`census-20260901` -> `census20260901`, for use in a filename."""
        return self.corpus.replace("-", "")

    @property
    def census_path(self) -> Path:
        return REPO / "corpus" / f"{self.corpus}.csv"

    @property
    def out_path(self) -> Path:
        """Output config path: the recipe's directory mirrored under configs/, the recipe's own
        (derived, enforced) filename, plus the corpus tag.

        The settings are in the name because the name is computed from them and checked, so it
        cannot contradict the contents -- the objection an earlier version of this repo had to
        informative names. The corpus tag is appended rather than derived with the rest because
        it is the one input that changes without a human renaming anything, which is what makes
        bumping `corpus:` produce a new file beside the old one rather than overwriting a config
        someone trained on.
        """
        return REPO / OUTPUT_ROOT / self.rel_dir / f"{self.path.stem}_{self.corpus_tag}.yaml"

    def resolutions(self) -> list[list[float]]:
        """The ladder as miao wants it: one isotropic [r, r, r] per rung, finest first."""
        return [[float(r)] * 3 for r in self.ladder_nm]

    def globals(self) -> dict:
        """miao global settings, in the order they are emitted. Per-volume keys override these."""
        g: dict = {}
        if self.size_weighting_exponent is not None:     # always, for an unlabeled recipe
            g["size_weighting_exponent"] = self.size_weighting_exponent
        if self.samples_resolution:
            g["resolution_sampling"] = sampling_spec(*self.resolution_range_nm)
        else:
            g["resolutions"] = self.resolutions()
        g["patch_size"] = [self.patch] * 3
        g["output_axes"] = self.output_axes
        g["samples_per_epoch"] = self.samples_per_epoch
        return g


@dataclass(frozen=True)
class LabelSelection:
    """What a recipe's `labels:` patterns select from one census. `volumes` are in census order;
    `rejected` and `quarantined` are stores a pattern matched but that were left out;
    `problems` must stop a build, because the recipe cannot be resolved against this census."""

    volumes: list[LabeledVolume]
    rejected: list[str]
    quarantined: list[str]
    problems: list[str]


def select_by_labels(recipe: Recipe, census, quarantine=()) -> LabelSelection:
    """The volumes a labeled recipe's `labels:` patterns select from `census`.

    For every store in the census, in order, only its ground-truth label groups are considered
    (GROUND_TRUTH_PREFIXES). The EARLIEST pattern that matches any of them decides the store, so a
    store carrying several candidate labels -- LICONN's `final` beside twelve dated snapshots -- is
    resolved by putting the specific pattern first. The store is then:

      skipped      if the recipe lists it under `volumes:`: the listed entry is used instead;
      rejected     if its specimen (store parent) is named in a `rejected:` entry's `specimens:`;
      a problem    if the deciding pattern matches two or more of its label groups;
      quarantined  if corpus/quarantine.yaml pauses it;
      selected     otherwise, named after the store and scored over the label's whole region.

    A pattern that matches no ground-truth label group anywhere in the census is also a problem:
    the census is pinned, so such a pattern is a typo, or written for a census not yet taken.
    """
    if not recipe.labels:
        return LabelSelection([], [], [], [])
    listed = {v.store for v in recipe.volumes}
    listed_names = {v.name for v in recipe.volumes}
    rejected_specimens = {sp for e in recipe.rejected for sp in (e.get("specimens") or [])}
    used: set[str] = set()
    volumes, rejected, quarantined, ambiguous, clashes = [], [], [], [], []
    for s in census.stores:
        groups = [g for g in s.labels if g.startswith(GROUND_TRUTH_PREFIXES)]
        matches = [(p, [g for g in groups if fnmatch.fnmatchcase(g, p)]) for p in recipe.labels]
        used.update(p for p, hits in matches if hits)
        if s.name in listed:
            continue
        decided = next(((p, hits) for p, hits in matches if hits), None)
        if decided is None:
            continue
        pattern, hits = decided
        if s.name.split("/")[0] in rejected_specimens:
            rejected.append(s.name)
        elif len(hits) > 1:
            ambiguous.append(f"{s.name}: {pattern!r} matches {hits}")
        elif any(q.hits(s.name) for q in quarantine):
            quarantined.append(s.name)
        elif s.name in listed_names:
            clashes.append(s.name)
        else:
            volumes.append(LabeledVolume(store=s.name, name=s.name, label=hits[0], pattern=pattern))
    problems = [f"labels: {p!r} matches no ground-truth label group in {census.name}"
                for p in recipe.labels if p not in used]
    if ambiguous:
        problems.append(
            "the deciding pattern matches more than one label group on these stores:\n      "
            + "\n      ".join(ambiguous)
            + "\n    Put a more specific pattern earlier in `labels:`, list the store under "
            "`volumes:` with the label you want, or name its specimen in `rejected:`.")
    if clashes:
        problems.append(f"a `volumes:` entry is named like a store that `labels:` selects: {clashes}")
    return LabelSelection(volumes, rejected, quarantined, problems)


def _short_number(v: float) -> str:
    """1e8 -> "1e8", 2.5e8 -> "2.5e8", 512 -> "512": the shortest exact-enough spelling for a name."""
    v = float(v)
    if v.is_integer() and v < 1e4:
        return str(int(v))
    return f"{v:.3g}".replace("e+0", "e").replace("e+", "e").replace("e-0", "e-")


def _cap_label(cap: tuple[float, float, float]) -> str:
    """(8, 8, 8) -> "8", (4, 4, 8) -> "4x4x8": a max_upsample as it appears in a name."""
    return f"{cap[0]:g}" if len(set(cap)) == 1 else "x".join(f"{c:g}" for c in cap)


def sampling_spec(lo: float, hi: float) -> dict:
    """miao's `resolution_sampling` for one isotropic voxel size per patch, log-uniform in
    [lo, hi] nm: the global of a range recipe, and the override of a volume whose range is
    clipped."""
    return {"strategy": "log_uniform", "ranges": [[[float(lo)], [float(hi)]]], "n_scales": 1}


# --- validation ------------------------------------------------------------


def _fail(path: Path, msg: str) -> None:
    raise RecipeError(f"{path}: {msg}")


def _check_keys(path: Path, raw: dict, allowed: set[str], required: tuple[str, ...]) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        _fail(path, f"unknown key(s) {unknown}. Legal keys for kind {raw.get('kind')!r}: "
                    f"{sorted(allowed)}")
    missing = [k for k in required if k not in raw]
    if missing:
        _fail(path, f"missing required key(s) {missing}")


def _check_ladder(path: Path, ladder) -> list[float]:
    """A ladder is an octave series in nm, finest first: [8], [8, 16], [8, 16, 32].

    Enforced rather than assumed because the generator only ever emits octave ladders -- the
    per-volume backoff search halves a coarsest rung -- so a non-octave request would be
    silently rewritten into something the recipe does not say.
    """
    if not isinstance(ladder, list) or not ladder:
        _fail(path, f"ladder_nm must be a non-empty list of voxel sizes in nm, got {ladder!r}")
    try:
        vals = [float(r) for r in ladder]
    except (TypeError, ValueError):
        _fail(path, f"ladder_nm must contain numbers, got {ladder!r}")
    if any(v <= 0 for v in vals):
        _fail(path, f"ladder_nm values must be positive, got {ladder!r}")
    for a, b in zip(vals, vals[1:]):
        if abs(b - 2 * a) > 1e-9:
            _fail(path, f"ladder_nm must be an octave series, finest first -- each rung twice "
                        f"the previous. Got {ladder!r}; {b:g} is not 2x{a:g}. "
                        f"Legal examples: [8], [8, 16], [8, 16, 32].")
    return vals


def _check_range(path: Path, raw) -> tuple[float, float]:
    """Two voxel sizes in nm, [lo, hi], 0 < lo < hi."""
    ok = (isinstance(raw, list) and len(raw) == 2
          and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw)
          and 0 < raw[0] < raw[1])
    if not ok:
        _fail(path, f"resolution_range_nm must be two voxel sizes in nm, [lo, hi] with "
                    f"0 < lo < hi, e.g. [4, 16]; got {raw!r}. For one fixed voxel size use "
                    "ladder_nm: [8] instead.")
    return float(raw[0]), float(raw[1])


def _check_gates(path: Path, raw) -> Gates:
    if not isinstance(raw, dict):
        _fail(path, f"gates must be a mapping, got {type(raw).__name__}")
    unknown = sorted(set(raw) - GATE_KEYS)
    if unknown:
        _fail(path, f"unknown gate(s) {unknown}. Legal gates: {sorted(GATE_KEYS)}")
    for k in ("min_gt_density", "budget_gvox"):
        if k not in raw:
            _fail(path, f"gates is missing required gate {k!r}")
    dens = float(raw["min_gt_density"])
    if not 0.0 <= dens <= 1.0:
        _fail(path, f"gates.min_gt_density is a fraction in [0, 1], got {dens!r} "
                    "(0.30 means 30% of the region must be annotated)")
    budget = float(raw["budget_gvox"])
    if budget <= 0:
        _fail(path, f"gates.budget_gvox must be positive, got {budget!r}")
    mi = raw.get("min_distinct_labels")
    if mi is not None:
        mi = int(mi)
        if mi < 1:
            _fail(path, f"gates.min_distinct_labels must be >= 1 if set, got {mi!r}. "
                        "Omit it entirely for a semantic-segmentation set.")
    probes = int(raw.get("patch_probes", Gates.patch_probes))
    if probes < 1:
        _fail(path, f"gates.patch_probes must be >= 1, got {probes!r}")
    floor = float(raw.get("min_region_gvox", 0.0))
    if floor < 0:
        _fail(path, f"gates.min_region_gvox must be >= 0, got {floor!r}")
    if floor >= budget:
        _fail(path, f"gates.min_region_gvox ({floor}) is not smaller than budget_gvox "
                    f"({budget}); nothing could ever be admitted")
    fit = raw.get("fit_patch", False)
    if not isinstance(fit, bool):
        _fail(path, f"gates.fit_patch must be true or false, got {fit!r}")
    return Gates(min_gt_density=dens, budget_gvox=budget, min_distinct_labels=mi,
                 patch_probes=probes, min_region_gvox=floor, fit_patch=fit)


def _check_volumes(path: Path, raw) -> list[LabeledVolume]:
    if not isinstance(raw, list) or not raw:
        _fail(path, "volumes must be a non-empty list of {store, name, label[, region, "
                    "label_fill, weight, note]} entries. Omit the key to select volumes by "
                    "`labels:` alone.")
    allowed = set(VOLUME_REQUIRED) | set(VOLUME_OPTIONAL)
    out: list[LabeledVolume] = []
    seen: set[str] = set()
    for i, v in enumerate(raw):
        where = f"volumes[{i}]"
        if not isinstance(v, dict):
            _fail(path, f"{where} must be a mapping, got {type(v).__name__}")
        unknown = sorted(set(v) - allowed)
        if unknown:
            _fail(path, f"{where} has unknown key(s) {unknown}. Legal: {sorted(allowed)}")
        for k in VOLUME_REQUIRED:
            if not v.get(k):
                _fail(path, f"{where} is missing required key {k!r}")
        name = str(v["name"])
        if name in seen:
            _fail(path, f"{where}: duplicate volume name {name!r}; names must be unique "
                        "because they become the miao volume names in the output")
        seen.add(name)
        region = v.get("region", "whole")
        if isinstance(region, dict):
            problems = [f"unknown key {k!r}" for k in sorted(set(map(str, region)) - set("xyz"))]
            box = _read_box(region, problems)
            if problems:
                _fail(path, f"{where}.region, as a box, must read {{x: [lo, hi], y: [lo, hi], "
                            "z: [lo, hi]}} in the image's level-0 voxels: " + "; ".join(problems))
            region = {a: [box[a][0], box[a][1]] for a in "xyz"}
        elif region != "whole":
            if (not isinstance(region, list) or len(region) != 3
                    or not all(isinstance(e, int) and e > 0 for e in region)):
                _fail(path, f"{where}.region must be \"whole\" or a centred sub-box edge as three "
                            f"positive integers [x, y, z] in level-0 voxels, got {region!r}. "
                            "(A box at a given position is {x: [lo, hi], y: [lo, hi], z: [lo, hi]}.)")
        fill = v.get("label_fill")
        if fill is not None:
            if isinstance(fill, bool) or not isinstance(fill, int):
                _fail(path, f"{where}.label_fill must be an integer, the label value of the voxels "
                            f"a window reads past the label array (e.g. -1), got {fill!r}")
            if region != "whole":
                _fail(path, f"{where}: label_fill goes with region: whole. The entry then carries "
                            "no bounding box, and a window is centred anywhere on the label array.")
        weight = v.get("weight")
        if weight is not None and (isinstance(weight, bool) or not isinstance(weight, (int, float))
                                   or not weight > 0):
            _fail(path, f"{where}.weight must be a positive number, miao's `weight` of the entry "
                        f"(1 when the key is left out), got {weight!r}")
        out.append(LabeledVolume(store=str(v["store"]), name=name, label=str(v["label"]),
                              region=region, note=str(v.get("note", "")), label_fill=fill,
                              weight=None if weight is None else float(weight)))
    return out


def _check_labels(path: Path, raw) -> tuple[str, ...]:
    """Label-name globs, in order of preference, e.g. ["*-cell-final", "*-cell-*"]."""
    if raw is None:
        return ()
    if not isinstance(raw, list) or not raw or not all(isinstance(p, str) and p for p in raw):
        _fail(path, f"labels must be a non-empty list of label-name patterns, in order of "
                    f"preference, e.g. [\"*-cell-final\", \"*-cell-*\"]; got {raw!r}")
    dup = sorted({p for p in raw if raw.count(p) > 1})
    if dup:
        _fail(path, f"labels lists a pattern twice: {dup}")
    slashed = [p for p in raw if "/" in p]
    if slashed:
        _fail(path, f"labels patterns match label-group names, which contain no '/': {slashed}. "
                    "Choose stores with `rejected:` or by listing them under `volumes:`.")
    return tuple(raw)


def _check_swe(path: Path, raw) -> float:
    swe = float(raw)
    if not 0.0 <= swe <= 2.0:
        _fail(path, f"size_weighting_exponent is out of the sane range [0, 2]: {swe!r}. "
                    "0 samples every volume equally, 1 samples in proportion to size.")
    return swe


def _check_rejected(path: Path, raw) -> list[dict]:
    if not isinstance(raw, list):
        _fail(path, "rejected must be a list of {what, why[, specimens]} entries")
    for i, e in enumerate(raw):
        if not isinstance(e, dict):
            _fail(path, f"rejected[{i}] must be a mapping, got {type(e).__name__}")
        unknown = sorted(set(e) - REJECTION_KEYS)
        if unknown:
            _fail(path, f"rejected[{i}] has unknown key(s) {unknown}. "
                        f"Legal: {sorted(REJECTION_KEYS)}")
        for k in ("what", "why"):
            if not e.get(k):
                _fail(path, f"rejected[{i}] is missing {k!r}")
        sp = e.get("specimens")
        if sp is not None and (not isinstance(sp, list)
                               or not all(isinstance(x, str) and x for x in sp)):
            _fail(path, f"rejected[{i}].specimens must be a list of exact store-parent names, "
                        f"got {sp!r}")
    return list(raw)


def _check_max_upsample(path: Path, raw) -> tuple[float, float, float] | None:
    """A positive number (same cap on every axis) or three positive numbers in x, y, z order."""
    if raw is None:
        return None
    vals = raw if isinstance(raw, list) else [raw, raw, raw]
    ok = (len(vals) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                 and v > 0 for v in vals))
    if not ok:
        _fail(path, f"max_upsample must be a positive number (the same cap on every axis) or "
                    f"three positive numbers [x, y, z], got {raw!r}. It is the largest factor "
                    "by which a volume's native voxel may exceed the finest rung (or the fine "
                    "end of a resolution range) on that axis: 8 admits 64 nm voxels under an "
                    "8 nm rung. Omit it for no cap.")
    return tuple(float(v) for v in vals)


def _check_window(path: Path, raw) -> tuple[float, float]:
    """Two percentiles [lo, hi], 0 <= lo < hi <= 100, whose registry exists."""
    if raw is None:
        return DEFAULT_WINDOW
    ok = (isinstance(raw, list) and len(raw) == 2
          and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw)
          and 0 <= raw[0] < raw[1] <= 100)
    if not ok:
        _fail(path, f"window must be two percentiles [lo, hi] with 0 <= lo < hi <= 100, e.g. "
                    f"[1, 99], got {raw!r}. Omit it for the default {list(DEFAULT_WINDOW)}.")
    pct = (float(raw[0]), float(raw[1]))
    registry = windows_registry(pct)
    if not registry.is_file():
        _fail(path, f"window {raw!r} has no registry: {registry.relative_to(REPO)} does not exist. "
                    f"Measure it first: `python measure.py --windows --window {pct[0]:g} "
                    f"{pct[1]:g}` (a job; see measure.py).")
    return pct


def _check_select(path: Path, raw) -> Selection:
    if not isinstance(raw, dict) or not raw:
        _fail(path, f"select must be a mapping with at least one of {list(SELECT_KEYS)}, got "
                    f"{raw!r}. Omit it entirely to draw from the whole census.")
    unknown = sorted(set(raw) - set(SELECT_KEYS))
    if unknown:
        _fail(path, f"select has unknown key(s) {unknown}. Legal: {list(SELECT_KEYS)}. "
                    "modality / species / source are the first three '-' tokens of a store's "
                    "parent name; include / exclude are globs over \"<parent>/<crop>\".")
    kw: dict = {}
    for key in SELECT_KEYS:
        if key not in raw:
            continue
        vals = raw[key]
        if (not isinstance(vals, list) or not vals
                or not all(isinstance(v, str) and v.strip() for v in vals)):
            _fail(path, f"select.{key} must be a non-empty list of strings, e.g. "
                        f"[liconn, flyliconn]; got {vals!r}")
        if len(set(vals)) != len(vals):
            _fail(path, f"select.{key} lists a value twice: {vals!r}")
        if key in ("modality", "species", "source"):
            for v in vals:
                if "-" in v or "/" in v:
                    _fail(path, f"select.{key}: {v!r} contains '-' or '/', but a {key} is one "
                                f"'-'-separated token of the parent name (\"exm-mouse-liconn-...\" "
                                f"-> modality exm, species mouse, source liconn). For a name "
                                f"pattern use include: [\"exm-mouse-liconn-*/*\"].")
        kw[key] = tuple(vals)
    return Selection(**kw)


def load(path: Path | str) -> Recipe:
    """Read and fully validate one recipe. Raises RecipeError with a message that names the
    file, the offending field, and what was expected."""
    path = Path(path)
    if not path.is_file():
        raise RecipeError(f"{path}: no such recipe")
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        raise RecipeError(f"{path}: not valid YAML: {e}") from e
    if not isinstance(raw, dict):
        _fail(path, f"a recipe is a mapping of settings, got {type(raw).__name__}")

    kind = raw.get("kind")
    if kind not in KINDS:
        _fail(path, f"kind must be one of {list(KINDS)}, got {kind!r}")
    if "cache_bytes" in raw:
        _fail(path, "cache_bytes is no longer a recipe key. miao 0.6.0 moved the setting into "
                    "`tensorstore_context` (cache_pool: {total_bytes_limit: <bytes>}) and refuses "
                    "a config that still carries `cache_bytes`. Remove the line; miao's default is "
                    "1 GB per worker.")
    per_kind_req = UNLABELED_REQUIRED if kind == "unlabeled" else LABELED_REQUIRED
    per_kind_opt = UNLABELED_OPTIONAL if kind == "unlabeled" else LABELED_OPTIONAL
    allowed = (set(COMMON_REQUIRED) | set(RESOLUTION_KEYS) | set(COMMON_OPTIONAL)
               | set(per_kind_req) | set(per_kind_opt))
    _check_keys(path, raw, allowed, COMMON_REQUIRED + per_kind_req)

    given = [k for k in RESOLUTION_KEYS if k in raw]
    if len(given) != 1:
        _fail(path, f"set exactly one of {list(RESOLUTION_KEYS)}, got {given or 'neither'}: "
                    "ladder_nm fixes the voxel sizes every patch is read at, resolution_range_nm "
                    "draws one per patch")
    if "ladder_nm" in raw:
        ladder, res_range = _check_ladder(path, raw["ladder_nm"]), None
    else:
        ladder, res_range = [], _check_range(path, raw["resolution_range_nm"])

    patch = raw["patch"]
    if not isinstance(patch, int) or patch <= 0:
        _fail(path, f"patch must be a positive integer number of voxels, got {patch!r}")

    corpus = str(raw["corpus"])
    census = REPO / "corpus" / f"{corpus}.csv"
    if not census.is_file():
        have = sorted(p.stem for p in (REPO / "corpus").glob("census-*.csv"))
        _fail(path, f"corpus {corpus!r} names {census.relative_to(REPO)}, which does not exist. "
                    f"Available snapshots: {have or '(none -- run `measure.py --census`)'}")

    margin = float(raw.get("search_margin", COMMON_OPTIONAL["search_margin"]))
    if margin <= 1.0:
        _fail(path, f"search_margin must be > 1.0 (it is a multiplicative headroom factor), "
                    f"got {margin!r}")

    omw = str(raw.get("on_missing_window", UNLABELED_OPTIONAL["on_missing_window"]))
    if omw not in ("refuse", "drop"):
        _fail(path, f"on_missing_window must be \"refuse\" or \"drop\", got {omw!r}")

    tag = str(raw.get("tag", "") or "")
    if tag and not re.fullmatch(r"[a-z0-9][a-z0-9-]*", tag):
        _fail(path, f"tag must be lowercase letters, digits and hyphens (it becomes the "
                    f"`glob-<tag>` part of the filename; underscores separate the parts), "
                    f"got {tag!r}")
    # `select:` means the same in both kinds: a part of the census for an unlabeled recipe, a part
    # of the volumes it lists (or its label patterns pick) for a labeled one.
    select = _check_select(path, raw["select"]) if "select" in raw else None
    has_glob = select is not None and bool(select.include or select.exclude)
    if has_glob and not tag:
        _fail(path, "a selection by include/exclude globs needs a `tag:` naming what the "
                    "pattern means (it appears in the filename as glob-<tag>); nothing "
                    "derivable can say what \"*-liconn-*\" is for")
    if tag and not has_glob:
        _fail(path, f"tag {tag!r} is not allowed here: a tag only names a glob selection. "
                    "A selection by modality/species/source is named sel-<tokens> from the "
                    "tokens themselves, and a recipe without select: has no free-text name "
                    "part -- the experiment directory is where a human names things.")

    clip = raw.get("normalize_clip", COMMON_OPTIONAL["normalize_clip"])
    if not isinstance(clip, bool):
        _fail(path, f"normalize_clip must be true or false, got {clip!r}. false leaves the "
                    "window unclipped, so values outside it fall outside [0, 1]; omit it for "
                    "the default, true.")

    kw: dict = dict(
        path=path, kind=kind, title=str(raw["title"]), corpus=corpus, tag=tag,
        ladder_nm=ladder, resolution_range_nm=res_range, patch=patch,
        output_axes=str(raw.get("output_axes", COMMON_OPTIONAL["output_axes"])),
        samples_per_epoch=int(raw.get("samples_per_epoch", COMMON_OPTIONAL["samples_per_epoch"])),
        notes=str(raw.get("notes", "")),
        search_margin=margin,
        on_missing_window=omw,
        window=_check_window(path, raw.get("window")),
        normalize_clip=clip,
    )

    if kind == "unlabeled":
        swe = _check_swe(path, raw["size_weighting_exponent"])
        mv = float(raw.get("min_voxels", UNLABELED_OPTIONAL["min_voxels"]))
        if mv < 0:
            _fail(path, f"min_voxels must be >= 0, got {mv!r}. Omit it, or set 0, for no "
                        "size constraint at all.")
        external = raw.get("external", UNLABELED_OPTIONAL["external"])
        if not isinstance(external, bool):
            _fail(path, f"external must be true or false, got {external!r}. true also takes the "
                        "volumes of corpus/external.yaml; omit it for the default, false.")
        kw.update(size_weighting_exponent=swe, min_voxels=int(mv), select=select,
                  max_upsample=_check_max_upsample(path, raw.get("max_upsample")),
                  external=external)
    else:
        crop = raw.get("crop_regions_to")
        if crop is not None and (not isinstance(crop, list) or len(crop) != 3
                                 or not all(isinstance(e, int) and e > 0 for e in crop)):
            _fail(path, f"crop_regions_to must be three positive integers [x, y, z] in level-0 "
                        f"voxels, got {crop!r}")
        volumes = _check_volumes(path, raw["volumes"]) if "volumes" in raw else []
        labels = _check_labels(path, raw.get("labels"))
        if not volumes and not labels:
            _fail(path, "a labeled recipe needs `volumes:` (entries listed by hand), `labels:` "
                        "(label-name patterns that select them from the census), or both")
        box = str(raw.get("box", LABELED_OPTIONAL["box"]))
        if box not in BOX_MODES:
            _fail(path, f"box must be one of {list(BOX_MODES)}, got {box!r}. \"nonzero\" boxes a "
                        "volume to its label's measured non-zero extent; \"label_array\" to the "
                        "whole label array, for labels whose zeros are annotated background.")
        swe = raw.get("size_weighting_exponent")
        gates = _check_gates(path, raw["gates"])
        cap = _check_max_upsample(path, raw.get("max_upsample"))
        # What a range replaces in a labeled build. Each would need its own meaning for a range,
        # and none is asked for yet, so the combination is refused rather than half-applied.
        if res_range is None and cap is not None:
            _fail(path, "max_upsample in a labeled recipe needs resolution_range_nm, where it "
                        "raises the fine end of each volume's range; a labeled ladder does not "
                        "apply it")
        if res_range is not None and gates.fit_patch:
            _fail(path, "gates.fit_patch drops a volume whose box cannot hold a patch at the "
                        "recipe's ladder; with resolution_range_nm a volume's range is clipped "
                        "to its box instead, so the two do not combine")
        if res_range is not None and crop is not None:
            _fail(path, "crop_regions_to is not implemented for resolution_range_nm: its crop "
                        "floor is sized from a fixed coarsest rung")
        kw.update(gates=gates, volumes=volumes, labels=labels, box=box, select=select,
                  rejected=_check_rejected(path, raw.get("rejected", [])),
                  crop_regions_to=crop, max_upsample=cap,
                  size_weighting_exponent=None if swe is None else _check_swe(path, swe))

    return Recipe(**kw)


def discover(paths: list[Path] | None = None, *, include_scratch: bool = False) -> list[Recipe]:
    """Every committed recipe, or just the ones named -- each held to its derived filename.

    Recipes live at any depth under recipes/<experiment>/<kind>/. `recipes/TEMPLATE.yaml` is not a
    recipe and sits at the top level, so only files at least one directory down are considered.
    Files starting with "_" are reserved (family defaults, sweeps) and skipped. `recipes/scratch/`
    is gitignored and skipped unless asked for explicitly by path; its recipes are held to the
    naming rule like any other, so a scratch config is also self-describing.
    """
    if paths:
        found = [Path(p) for p in paths]
    else:
        found = sorted(p for p in (REPO / RECIPE_ROOT).glob("*/**/*.yaml")
                       if not p.name.startswith(NON_RECIPE_PREFIX))
        if not include_scratch:
            found = [p for p in found if p.relative_to(REPO / RECIPE_ROOT).parts[0] != SCRATCH_DIR]
    recipes = [load(p) for p in found]
    for r in recipes:
        parts = r.rel_dir.parts
        if parts[:1] != (SCRATCH_DIR,) and (len(parts) < 2 or parts[1] != r.kind):
            raise RecipeError(
                f"{r.path}: recipes live under recipes/<experiment>/<kind>/..., where <kind> is "
                f"`unlabeled` or `labeled` and agrees with the recipe's `kind:`; this one declares "
                f"kind: {r.kind} and is under recipes/{'/'.join(parts)}/. Move it (git mv) to "
                f"recipes/{parts[0] if parts else '<experiment>'}/{r.kind}/")
        problem = r.name_problem()
        if problem:
            raise RecipeError(problem)
    return recipes
