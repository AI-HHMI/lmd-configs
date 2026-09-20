#!/usr/bin/env python3
"""The recipe: the one file a user of this repo authors.

A recipe states *intent* -- which ladder, which patch, which corpus snapshot, and either a
selection rule (pretraining) or an enumerated volume list (eval). `lmd.build_pretraining` and
`lmd.build_eval` turn that intent into a miao config by opening every candidate store and
searching for a per-volume ladder that fits. The recipe is six lines; the config it produces is
several hundred, most of which is the result of that search.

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
   the directories are FAMILIES -- `pretraining/baseline/`, `eval/instance_seg/v1/`, one per
   purpose, sweep or experiment -- and the family is the human-chosen part of the path.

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

from .corpus import taxonomy

REPO = Path(__file__).resolve().parents[1]

KINDS = ("pretraining", "eval")

# Generated configs live under one root, mirroring recipes/ at any depth:
# recipes/eval/singlescale/instance_seg/v1/x.yaml -> configs/eval/singlescale/instance_seg/v1/x_<corpus>.yaml. One
# directory holding every build artifact makes "this is generated" structural rather than
# something a reader has to know, and keeps the repo root to directories that each do one job.
OUTPUT_ROOT = "configs"
RECIPE_ROOT = "recipes"
# The top-level directory under recipes/ says the kind (and must agree with `kind:`), except
# the gitignored scratch lane, which may hold either. The second says the scale class -- a
# single-scale and a multi-scale model have incompatible input contracts and are never trained
# or scored by the same loader, so their recipes and configs never share a directory.
TOP_DIRS = ("pretraining", "eval", "scratch")
SCALE_DIRS = ("singlescale", "multiscale")
# Files whose name starts with "_" are not recipes. Reserved for family-level shared settings
# (`_defaults.yaml`) and sweep definitions, which will be expanded into recipes when the first
# sweep is needed; skipping them now means adding them later breaks nothing.
NON_RECIPE_PREFIX = "_"
DEFAULT_MARGIN = 1.25

# Keys every recipe may carry, with the defaults for those that are optional. These four are
# miao globals that do not change which volumes are selected or what ladder they get; they are
# here so that a recipe is a complete description of its output, and absent from the output
# filename because they change nothing about the distribution a model sees.
COMMON_REQUIRED = ("kind", "title", "corpus", "ladder_nm", "patch")
COMMON_OPTIONAL = {
    # The one human-written part of a name, and only where nothing could be derived: a selection
    # by include / exclude globs must be named by a tag, because nothing says what "*-liconn-*"
    # is meant to be, and it appears in the name as `glob-<tag>`. Anywhere else a tag is refused:
    # a selection by modality / species / source tokens is named `sel-<tokens>` from the tokens
    # themselves, so the name cannot disagree with the selection, and an eval set is identified
    # by its family directory (task and version). Lowercase letters, digits and hyphens;
    # underscores are the separator between the parts of a derived name.
    "tag": "",
    "output_axes": "lcxyz",
    "samples_per_epoch": 1000,
    "cache_bytes": None,
    "notes": "",
    # Advanced, rarely set. Changes how much room the ladder search leaves on each axis,
    # which changes which ladder a volume gets -- so it is here rather than a constant in
    # the builder, and it is recorded in the header whenever it is not the default.
    "search_margin": 1.25,
}

PRETRAINING_REQUIRED = ("size_weighting_exponent",)
# `min_voxels` is OPTIONAL and defaults to no constraint. A size floor is one recipe's
# opinion, not a property of this corpus: a recipe that wants every volume regardless of
# size simply omits it, and one that wants a floor states it in voxels.
PRETRAINING_OPTIONAL: dict = {
    "min_voxels": 0,
    # What to do when a non-uint8 volume has no entry in corpus/windows.yaml.
    #   "refuse" (default) stop the build and list them. Correct when the set is expected
    #                      to be fully windowed: silently dropping volumes from a
    #                      pretraining corpus is as bad as silently mis-scaling them.
    #   "drop"             exclude them and say so loudly in the header. Correct when you
    #                      want a config now from the windowed subset and will widen later.
    # miao's default normalization divides by the dtype maximum, which for a 16-bit
    # container holding ~9-13 bits crushes contrast ~100x relative to the uint8 volumes,
    # so neither policy is "just use the default".
    "on_missing_window": "refuse",
    # Which part of the census to draw from. Absent means all of it, which is what every recipe
    # meant before this key existed. See `Selection`.
    "select": None,
    # Resolution cap: how far a volume may be UPSAMPLED to reach the finest rung, per axis.
    # A number applies the same cap on x, y and z; a three-list [x, y, z] sets each. None (the
    # default) is no cap, which is what every recipe meant before this key existed. Judged
    # against the ladder a volume actually receives, so a small volume whose ladder was shifted
    # finer is judged on the finer rung. See `lmd.build_pretraining.too_coarse`.
    "max_upsample": None,
    # Whether the volumes an eval recipe scores are DROPPED from this config. False (the
    # default) keeps them and reports every overlap in the header: pretraining is label-free,
    # and the eval scores a small box of most of them (3% of the voxels it removed, measured
    # 2026-09-20). True is the strict variant for a claim about unseen specimens, or for a fair
    # comparison against a model that never saw them.
    "hold_out_eval_volumes": False,
}

# Keys of a `select:` block. The first three are the taxonomy tokens of a store's parent name;
# the last two are globs over the full "<parent>/<crop>" name.
SELECT_KEYS = ("modality", "species", "source", "include", "exclude")

EVAL_REQUIRED = ("gates", "volumes")
# `crop_regions_to` makes a cheap sibling of an eval: same volumes, same labels, same gates,
# but each measured region is cropped to a centred box of this size before it is emitted. It
# exists because scoring cost is dominated by mutex watershed, which is roughly linear in voxels
# and needed 1.70 TB resident for a single 7 G voxel volume. Cropping keeps every modality in the
# set, which is what a fast eval has to preserve if its rankings are to mean anything, and gives
# up absolute comparability, which it does not need.
EVAL_OPTIONAL: dict = {"rejected": [], "crop_regions_to": None}

# Keys of one `rejected:` entry. `what` and `why` are prose for a reader. `specimens` is the
# machine-checkable part: the exact store parents this rejection accounts for, which is what
# the coverage audit matches against. Prose matching was tried and failed three times in one
# afternoon -- an entry written "exm-...-FlyID10-.../crop-001" or "em-human-CellMap jrc-hela-2"
# reads as covering a specimen while matching nothing. If a rejection is about specimens, list
# them; if it is about a kind of label, omit the field and it excuses no specimen.
REJECTION_KEYS = {"what", "why", "specimens"}

GATE_KEYS = {"min_gt_density", "budget_gvox", "min_distinct_labels", "patch_probes",
             "min_region_gvox"}
VOLUME_REQUIRED = ("store", "name", "label")
VOLUME_OPTIONAL = {"region": "whole", "note": ""}


class RecipeError(Exception):
    """A recipe is malformed. The message names the file, the field and what was expected."""


@dataclass(frozen=True)
class Gates:
    """Thresholds an eval volume must clear. `min_distinct_labels` is optional because it is an
    instance-segmentation test: a semantic-segmentation eval omits it and is scored on density
    alone."""

    min_gt_density: float
    budget_gvox: float
    min_distinct_labels: int | None = None   # distinct non-zero label values per patch
    patch_probes: int = 4        # patches drawn per volume for the delivered-id gate
    min_region_gvox: float = 0.0  # smallest annotated region worth scoring


@dataclass(frozen=True)
class EvalVolume:
    """One enumerated eval volume.

    `region` is either "whole" (use the label's full measured extent) or a three-element
    [x, y, z] sub-box edge in level-0 voxels, centred, for a volume too large to score whole.
    Which one it is decides whether `lmd.gt` measures it into gt_regions.json or
    gt_subboxes.json, so the recipe is also the input to the measurement pass -- there is no
    second list to keep in sync.
    """

    store: str
    name: str
    label: str
    region: str | list[int] = "whole"
    note: str = ""

    @property
    def is_subbox(self) -> bool:
        return self.region != "whole"


@dataclass(frozen=True)
class Selection:
    """Which part of the census a pretraining recipe draws from.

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
    ladder_nm: list[float]
    patch: int
    output_axes: str
    samples_per_epoch: int
    cache_bytes: int | None
    notes: str
    search_margin: float = 1.25
    on_missing_window: str = "refuse"
    size_weighting_exponent: float | None = None
    min_voxels: int = 0          # 0 == no size constraint
    select: Selection | None = None   # None == the whole census
    max_upsample: tuple[float, float, float] | None = None   # per xyz axis; None == no cap
    hold_out_eval_volumes: bool = False
    gates: Gates | None = None
    crop_regions_to: list[int] | None = None
    volumes: list[EvalVolume] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    tag: str = ""

    # -- derived ------------------------------------------------------------

    @property
    def has_size_floor(self) -> bool:
        return bool(self.min_voxels)

    @property
    def scale_class(self) -> str:
        """`singlescale` for a one-rung ladder, `multiscale` otherwise: the second directory level."""
        return "singlescale" if len(self.ladder_nm) == 1 else "multiscale"

    @property
    def rel_dir(self) -> Path:
        """The recipe's directory relative to recipes/: `pretraining/singlescale/baseline`,
        `eval/multiscale/instance_seg/v1`, `scratch`. Mirrored under configs/."""
        try:
            return self.path.resolve().parent.relative_to((REPO / RECIPE_ROOT).resolve())
        except ValueError:
            # A recipe outside the repo's recipes/ tree (tests, ad-hoc paths): file its output
            # by kind and scale class, so it still lands under configs/<kind>/<scale>/.
            return Path(self.kind) / self.scale_class

    @property
    def family(self) -> str:
        """The directories between the scale class and the file: the human-chosen grouping."""
        parts = self.rel_dir.parts
        return "/".join(parts[2:]) if len(parts) > 2 else ""

    @property
    def name(self) -> str:
        """Scale class, family and filename stem, e.g. `singlescale/baseline/8nm_p256_swe0.4_min1e8_up8`,
        `multiscale/instance_seg/v1/8-16-32nm_p256_crop512`. Unique across the repo (paths are)."""
        parts = self.rel_dir.parts[1:]
        return "/".join([*parts, self.path.stem])

    @property
    def derived_name(self) -> str:
        """The filename stem this recipe's settings dictate.

        Every setting that changes what a config contains is in it, in a fixed order, so that a
        directory listing reads as a table and two recipes cannot differ invisibly. Settings that
        change no volume and no ladder (output_axes, samples_per_epoch, cache_bytes) are not.
        Optional parts appear only when they are not the default, so the common case stays short.

            pretraining  [sel-<tokens>_][glob-<tag>_]<ladder>nm_p<patch>_swe<exp>_<min1e8|nofloor>
                         _<up8|up4x4x8|upany>[_heldout][_provisional][_margin<m>]
            eval         <ladder>nm_p<patch>[_crop<edge>]

        `sel-<tokens>` is derived from a modality / species / source selection and so cannot
        disagree with it; `glob-<tag>` is the only human-written part, required when a recipe
        selects by include / exclude patterns, which nothing could name automatically.

        The family directory carries the rest of the meaning (which experiment, which eval task
        and version), and the census tag is appended to the config filename by `out_path`.
        """
        parts: list[str] = []
        if self.select is not None:
            toks = [*self.select.modality, *self.select.species, *self.select.source]
            if toks:
                parts.append("sel-" + "-".join(toks))          # derived: cannot disagree
            if self.select.include or self.select.exclude:
                parts.append(f"glob-{self.tag}")               # human-named: the tag is required
        parts.append("-".join(f"{r:g}" for r in self.ladder_nm) + "nm")
        parts.append(f"p{self.patch}")
        if self.kind == "pretraining":
            parts.append(f"swe{self.size_weighting_exponent:g}")
            parts.append(f"min{_short_number(self.min_voxels)}" if self.min_voxels else "nofloor")
            if self.max_upsample is None:
                parts.append("upany")
            elif len(set(self.max_upsample)) == 1:
                parts.append(f"up{self.max_upsample[0]:g}")
            else:
                parts.append("up" + "x".join(f"{c:g}" for c in self.max_upsample))
            if self.hold_out_eval_volumes:
                parts.append("heldout")
            if self.on_missing_window == "drop":
                parts.append("provisional")
            if abs(self.search_margin - DEFAULT_MARGIN) > 1e-9:
                parts.append(f"margin{self.search_margin:g}")
        elif self.crop_regions_to:
            edge = self.crop_regions_to
            parts.append("crop" + (str(edge[0]) if len(set(edge)) == 1
                                   else "x".join(str(e) for e in edge)))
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
        if self.kind == "pretraining":
            g["size_weighting_exponent"] = self.size_weighting_exponent
        g["resolutions"] = self.resolutions()
        g["patch_size"] = [self.patch] * 3
        g["output_axes"] = self.output_axes
        g["samples_per_epoch"] = self.samples_per_epoch
        if self.cache_bytes is not None:
            g["cache_bytes"] = self.cache_bytes
        return g


def _short_number(v: float) -> str:
    """1e8 -> "1e8", 2.5e8 -> "2.5e8", 512 -> "512": the shortest exact-enough spelling for a name."""
    v = float(v)
    if v.is_integer() and v < 1e4:
        return str(int(v))
    return f"{v:.3g}".replace("e+0", "e").replace("e+", "e").replace("e-0", "e-")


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
                    "(0.30 means 30% of the eval region must be annotated)")
    budget = float(raw["budget_gvox"])
    if budget <= 0:
        _fail(path, f"gates.budget_gvox must be positive, got {budget!r}")
    mi = raw.get("min_distinct_labels")
    if mi is not None:
        mi = int(mi)
        if mi < 1:
            _fail(path, f"gates.min_distinct_labels must be >= 1 if set, got {mi!r}. "
                        "Omit it entirely for a semantic-segmentation eval.")
    probes = int(raw.get("patch_probes", 4))
    if probes < 1:
        _fail(path, f"gates.patch_probes must be >= 1, got {probes!r}")
    floor = float(raw.get("min_region_gvox", 0.0))
    if floor < 0:
        _fail(path, f"gates.min_region_gvox must be >= 0, got {floor!r}")
    if floor >= budget:
        _fail(path, f"gates.min_region_gvox ({floor}) is not smaller than budget_gvox "
                    f"({budget}); nothing could ever be admitted")
    return Gates(min_gt_density=dens, budget_gvox=budget, min_distinct_labels=mi,
                 patch_probes=probes, min_region_gvox=floor)


def _check_volumes(path: Path, raw) -> list[EvalVolume]:
    if not isinstance(raw, list) or not raw:
        _fail(path, "volumes must be a non-empty list for an eval recipe")
    allowed = set(VOLUME_REQUIRED) | set(VOLUME_OPTIONAL)
    out: list[EvalVolume] = []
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
        if region != "whole":
            if (not isinstance(region, list) or len(region) != 3
                    or not all(isinstance(e, int) and e > 0 for e in region)):
                _fail(path, f"{where}.region must be \"whole\" or a centred sub-box edge as three "
                            f"positive integers [x, y, z] in level-0 voxels, got {region!r}")
        out.append(EvalVolume(store=str(v["store"]), name=name, label=str(v["label"]),
                              region=region, note=str(v.get("note", ""))))
    return out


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
                    "by which a volume's native voxel may exceed the finest rung on that axis: "
                    "8 admits 64 nm voxels under an 8 nm rung. Omit it for no cap.")
    return tuple(float(v) for v in vals)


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
    if kind == "eval" and "select" in raw:
        _fail(path, "select is a pretraining key. An eval recipe enumerates its volumes under "
                    "`volumes:`; there is nothing for a selection rule to narrow.")

    per_kind_req = PRETRAINING_REQUIRED if kind == "pretraining" else EVAL_REQUIRED
    per_kind_opt = PRETRAINING_OPTIONAL if kind == "pretraining" else EVAL_OPTIONAL
    allowed = set(COMMON_REQUIRED) | set(COMMON_OPTIONAL) | set(per_kind_req) | set(per_kind_opt)
    _check_keys(path, raw, allowed, COMMON_REQUIRED + per_kind_req)

    ladder = _check_ladder(path, raw["ladder_nm"])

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

    omw = str(raw.get("on_missing_window", PRETRAINING_OPTIONAL["on_missing_window"]))
    if omw not in ("refuse", "drop"):
        _fail(path, f"on_missing_window must be \"refuse\" or \"drop\", got {omw!r}")

    tag = str(raw.get("tag", "") or "")
    if tag and not re.fullmatch(r"[a-z0-9][a-z0-9-]*", tag):
        _fail(path, f"tag must be lowercase letters, digits and hyphens (it becomes the "
                    f"`glob-<tag>` part of the filename; underscores separate the parts), "
                    f"got {tag!r}")
    if tag and kind == "eval":
        _fail(path, "tag is not an eval key. An eval set is identified by its family directory "
                    "(task and version, e.g. recipes/eval/singlescale/instance_seg/v1/); a "
                    "different set is a new version, not a differently named file.")

    kw: dict = dict(
        path=path, kind=kind, title=str(raw["title"]), corpus=corpus, tag=tag,
        ladder_nm=ladder, patch=patch,
        output_axes=str(raw.get("output_axes", COMMON_OPTIONAL["output_axes"])),
        samples_per_epoch=int(raw.get("samples_per_epoch", COMMON_OPTIONAL["samples_per_epoch"])),
        cache_bytes=(int(raw["cache_bytes"]) if raw.get("cache_bytes") is not None else None),
        notes=str(raw.get("notes", "")),
        search_margin=margin,
        on_missing_window=omw,
    )

    if kind == "pretraining":
        swe = float(raw["size_weighting_exponent"])
        if not 0.0 <= swe <= 2.0:
            _fail(path, f"size_weighting_exponent is out of the sane range [0, 2]: {swe!r}. "
                        "0 samples every volume equally, 1 samples in proportion to size.")
        mv = float(raw.get("min_voxels", PRETRAINING_OPTIONAL["min_voxels"]))
        if mv < 0:
            _fail(path, f"min_voxels must be >= 0, got {mv!r}. Omit it, or set 0, for no "
                        "size constraint at all.")
        hold = raw.get("hold_out_eval_volumes", PRETRAINING_OPTIONAL["hold_out_eval_volumes"])
        if not isinstance(hold, bool):
            _fail(path, f"hold_out_eval_volumes must be true or false, got {hold!r}")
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
                        "part -- the family directory is where a human names things.")
        kw.update(size_weighting_exponent=swe, min_voxels=int(mv), select=select,
                  max_upsample=_check_max_upsample(path, raw.get("max_upsample")),
                  hold_out_eval_volumes=hold)
    else:
        crop = raw.get("crop_regions_to")
        if crop is not None and (not isinstance(crop, list) or len(crop) != 3
                                 or not all(isinstance(e, int) and e > 0 for e in crop)):
            _fail(path, f"crop_regions_to must be three positive integers [x, y, z] in level-0 "
                        f"voxels, got {crop!r}")
        kw.update(gates=_check_gates(path, raw["gates"]),
                  volumes=_check_volumes(path, raw["volumes"]),
                  rejected=_check_rejected(path, raw.get("rejected", [])),
                  crop_regions_to=crop)

    return Recipe(**kw)


def discover(paths: list[Path] | None = None, *, include_scratch: bool = False) -> list[Recipe]:
    """Every committed recipe, or just the ones named -- each held to its derived filename.

    Recipes live at any depth under recipes/<kind>/<scale class>/<family...>/. `recipes/TEMPLATE.yaml` is not a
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
            found = [p for p in found if p.relative_to(REPO / RECIPE_ROOT).parts[0] != "scratch"]
    recipes = [load(p) for p in found]
    for r in recipes:
        top = r.rel_dir.parts[0] if r.rel_dir.parts else ""
        if top not in TOP_DIRS:
            raise RecipeError(f"{r.path}: recipes live under recipes/<kind>/..., where <kind> is "
                              f"one of {list(TOP_DIRS)}; this one is under {top!r}")
        if top != "scratch" and top != r.kind:
            raise RecipeError(f"{r.path}: is under recipes/{top}/ but declares kind: {r.kind}")
        if top != "scratch":
            scale = r.rel_dir.parts[1] if len(r.rel_dir.parts) > 1 else ""
            if scale != r.scale_class:
                raise RecipeError(
                    f"{r.path}: a recipe lives under recipes/<kind>/<scale class>/..., and its "
                    f"ladder {r.ladder_nm} makes it {r.scale_class!r}; this one is under "
                    f"{scale!r}. Move it (git mv) to recipes/{r.kind}/{r.scale_class}/"
                    f"{'/'.join(r.rel_dir.parts[2:])}".rstrip("/") + "/")
        problem = r.name_problem()
        if problem:
            raise RecipeError(problem)
    return recipes
