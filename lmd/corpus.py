#!/usr/bin/env python3
"""The corpus side of a build: the pinned census, the quarantine, the windows, the tissue boxes,
the volumes outside data/ (corpus/external.yaml).

Everything here is *measured or declared*, never inferred at build time. That is what lets a
recipe pin `corpus: census-20260901` and get the same config back tomorrow. The one thing that
still touches a live store during a build is the miao construction probe in `lmd.probe`, which
has to -- the ladder a volume can hold is a fact about miao, not about the corpus.

Two kinds of exclusion, and keeping them apart is most of why this module is short:

  measured    the builder finds out by looking -- too small, multi-channel, non-xyz axes, no
              feasible ladder. No list. Nothing to maintain, nothing to go stale.
  quarantine  human knowledge the data cannot supply: a collection mid-ingest, a store known
              bad. corpus/quarantine.yaml, glob-matched, reason and date required.

Volumes a labeled recipe names are not excluded from any unlabeled config; `overlap.py`
reports what two configs share.

The old repo kept a name list for each kind. The `CELLMAP_READY` allowlist named 6 datasets;
the collection is 22 stores today. A glob survives that; a name list does not.
"""

from __future__ import annotations

import csv
import fnmatch
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .probe import address, is_url, same_root, sha256

REPO = Path(__file__).resolve().parents[1]

# The corpus is the repo's sibling: this checkout lives at <root>/configs and the data at
# <root>/data, which is why the absolute paths inside a generated config resolve. Derived
# rather than written out, so a second checkout elsewhere works, and overridable for tests.
DATA_PATH_FILE = REPO / "corpus" / "data_path.yaml"


def _declared_corpus() -> Path:
    """The corpus path declared in corpus/data_path.yaml.

    Read from a file rather than written into this module because where the data lives is a
    fact about the environment, not something this package should own. The file ships with the
    right value, so nothing has to be configured to use a fresh clone.
    """
    try:
        declared = (yaml.safe_load(DATA_PATH_FILE.read_text()) or {}).get("data")
    except (OSError, yaml.YAMLError) as exc:
        raise SystemExit(f"cannot read {DATA_PATH_FILE}: {exc}") from exc
    if not declared:
        raise SystemExit(
            f"{DATA_PATH_FILE} declares no corpus path. It needs one line:\n\n"
            "    data: /groups/miaai/miaai/lmd-v0.0.1/data")
    return Path(declared)


DATA = _declared_corpus()


def require_data() -> Path:
    """The corpus directory, or a clear failure.

    Without this the absence of the corpus is not an error at all: every store simply fails to
    open, each build reports zero volumes, and `--check` announces that every committed config
    has drifted. That reads as a corrupt repository rather than an unreachable filesystem.
    """
    if DATA.is_dir():
        return DATA
    raise SystemExit("\n".join([
        f"the corpus directory does not exist:\n    {DATA}",
        "",
        f"That path is declared in {DATA_PATH_FILE.relative_to(REPO)}. Either the filesystem is",
        "not mounted or you cannot read it, or the corpus has moved and that file needs updating.",
        "",
        "describe.py needs none of this and works on a committed config or census anywhere.",
    ]))


QUARANTINE = REPO / "corpus" / "quarantine.yaml"
WINDOWS = REPO / "corpus" / "windows.yaml"
TISSUE_BOXES = REPO / "corpus" / "tissue_boxes.yaml"
EXTERNAL = REPO / "corpus" / "external.yaml"

# The percentiles of a volume's stored values that a window maps to 0 and 1, unless a recipe's
# `window:` says otherwise. The default pair keeps the registry's original name; every other pair
# has a registry of its own, so no file ever holds two pairs.
DEFAULT_WINDOW = (0.1, 99.9)

# `path` and `format` are filled only for an external volume (corpus/external.yaml): a row with a
# `path` lives there instead of under data/, and `format` is "n5" or "precomputed" when it is not
# zarr. A snapshot taken before the two columns existed reads as all-LMD.
CENSUS_COLUMNS = ["parent", "crop", "zarr_version", "n_levels", "axes", "spatial_axes",
                  "image_key", "dtype", "shape", "voxel_nm", "voxels", "n_channels", "labels",
                  "error", "note", "path", "format"]


def taxonomy(parent: str) -> tuple[str, str, str]:
    """`<modality>-<species>-<source>-<rest>` -> (modality, species, source), as raw tokens.

    Store parents follow a naming convention -- `em-mouse-CellMap-jrc-mus-liver`,
    `exm-drosophila-flyliconn-FlyID49-mirrorscope-lobe-20260702` -- and its first three
    `-`-separated tokens are the only machine-readable provenance the corpus has: nothing inside
    a store says which species or lab it came from. `describe.py` reports the modality / species
    / source mix by this split, and an unlabeled recipe's `select:` block narrows by it, so the
    two cannot disagree about which volumes are LICONN. Tokens after the third are the specimen
    and are not interpreted. A missing token comes back as "", which matches nothing.
    """
    bits = parent.split("-") + ["", "", ""]
    return bits[0], bits[1], bits[2]


@dataclass(frozen=True)
class Store:
    """One .zarr store as the census recorded it."""

    name: str                      # "<parent>/<crop>"
    path: Path | str               # a string only for an external volume in a bucket (its address)
    image_key: str
    format: str                    # "zarr2" | "zarr3" | "n5" | "precomputed", as miao spells it
    dtype: str
    axes: str                      # every axis, stored order (e.g. "tczyx")
    voxels: int                    # level-0 spatial voxels
    n_channels: int
    spatial_axes: str
    shape: tuple[int, ...]         # spatial only, stored order
    voxel_nm: tuple[float, ...]    # spatial only, outer transform applied
    labels: tuple[str, ...]
    error: str = ""
    note: str = ""
    external: bool = False         # a volume of corpus/external.yaml, outside data/

    @property
    def readable(self) -> bool:
        return not self.error

    def extent_nm(self) -> np.ndarray | None:
        """Level-0 physical extent per spatial axis, in nm. Seeds the ladder search."""
        if len(self.shape) != len(self.voxel_nm) or any(v is None for v in self.voxel_nm):
            return None
        return np.array(self.shape, float) * np.array(self.voxel_nm, float)

    def stub(self) -> dict:
        """The four keys miao needs to open this store."""
        return {"name": self.name, "path": str(self.path), "image_key": self.image_key,
                "format": self.format}


@dataclass(frozen=True)
class Census:
    """A dated, immutable snapshot of what was under data/ when it was taken."""

    name: str
    path: Path
    stores: list[Store]

    @property
    def sha256(self) -> str:
        return sha256(self.path)

    def by_name(self) -> dict[str, Store]:
        return {s.name: s for s in self.stores}

    @property
    def lmd_stores(self) -> list[Store]:
        """The stores under data/: every row but the external volumes."""
        return [s for s in self.stores if not s.external]

    @property
    def external_stores(self) -> list[Store]:
        """The volumes of corpus/external.yaml as this snapshot recorded them."""
        return [s for s in self.stores if s.external]

    def drift(self) -> tuple[int, int]:
        """(stores live under data/ now, stores under data/ in this census). Cheap: a directory
        listing.

        A pinned census is what stops a rebuild from silently changing a config, but it also
        means new data no longer arrives on its own. This is the only thing that tells you it
        is there, so `build` and `describe` both report it. External volumes are not part of
        the comparison: they are listed by hand, not found by looking.
        """
        live = sum(1 for _ in DATA.glob("*/*.zarr"))
        return live, len(self.lmd_stores)


def _row_to_store(r: dict) -> Store:
    def ints(s):
        return tuple(int(v) for v in s.split("x")) if s else ()

    def floats(s):
        return tuple(float(v) if v not in ("", "?") else None for v in s.split(",")) if s else ()

    # An external volume's `path` is its multiscale group or volume directory itself, so its
    # image_key is empty; an LMD store's pyramid sits in a group of the store, "raw" by default.
    external = bool(r.get("path"))
    return Store(
        name=f"{r['parent']}/{r['crop']}",
        path=address(r["path"]) if external else DATA / r["parent"] / f"{r['crop']}.zarr",
        image_key=(r.get("image_key") or "") if external else (r.get("image_key") or "raw"),
        external=external,
        # A census row names an N5 or precomputed volume in `format` and a zarr store in
        # `zarr_version` (2 or 3).
        format=r.get("format") or ("zarr3" if str(r.get("zarr_version")) == "3" else "zarr2"),
        dtype=r.get("dtype", ""),
        axes=r.get("axes", ""),
        voxels=int(r["voxels"]) if r.get("voxels") else 0,
        n_channels=int(r["n_channels"]) if r.get("n_channels") else 1,
        spatial_axes=r.get("spatial_axes", ""),
        shape=ints(r.get("shape", "")),
        voxel_nm=floats(r.get("voxel_nm", "")),
        labels=tuple(x for x in (r.get("labels") or "").split(";") if x),
        error=r.get("error", ""),
        note=r.get("note", ""),
    )


def load_census(name: str) -> Census:
    """Load a dated census snapshot by name, e.g. "census-20260901"."""
    path = REPO / "corpus" / f"{name}.csv"
    if not path.is_file():
        have = sorted(p.stem for p in (REPO / "corpus").glob("census-*.csv"))
        raise SystemExit(f"no census {name!r} at {path}. Available: {have or '(none)'}\n"
                         "Take one with:  python measure.py --census")
    with path.open(newline="") as h:
        rows = list(csv.DictReader(h))
    if rows and "image_key" not in rows[0]:
        raise SystemExit(
            f"{path} predates the `image_key` column and cannot be used.\n"
            "Re-take it with:  python measure.py --census")
    return Census(name=name, path=path, stores=[_row_to_store(r) for r in rows])


@dataclass(frozen=True)
class Quarantined:
    """One exclusion rule.

    `kind` separates two things that must not be confused. A "pause" is temporary and names
    someone who can lift it -- a collection mid-ingest, a store being repaired. A "permanent"
    exclusion is a standing judgement about the data itself and has nobody to ask; it is not
    waiting on anything. Merging the two would put "ask the data owners" on an entry that
    should never be lifted, which is how a considered decision decays into folklore somebody
    quietly reverses.
    """

    match: str
    reason: str
    since: str
    kind: str = "pause"          # "pause" | "permanent"
    ask: str = ""                # required for a pause, meaningless for a permanent entry

    @property
    def permanent(self) -> bool:
        return self.kind == "permanent"

    def hits(self, name: str) -> bool:
        return fnmatch.fnmatch(name, self.match)


def load_quarantine(path: Path = QUARANTINE) -> list[Quarantined]:
    """Volumes that exist but must not be used yet, glob-matched on volume name.

    `reason`, `since` and `ask` are required, not decoration. A bare exclusion list decays into
    folklore within weeks: the entry nobody can justify is also the entry nobody dares delete.
    """
    if not path.is_file():
        return []
    raw = yaml.safe_load(path.read_text()) or {}
    out = []
    for i, e in enumerate(raw.get("entries", [])):
        kind = str(e.get("kind", "pause"))
        if kind not in ("pause", "permanent"):
            raise SystemExit(f"{path}: entries[{i}].kind must be \"pause\" or \"permanent\", "
                             f"got {kind!r}")
        required = ["match", "reason", "since"] + ([] if kind == "permanent" else ["ask"])
        missing = [k for k in required if not e.get(k)]
        if missing:
            raise SystemExit(
                f"{path}: entries[{i}] is missing {missing}. Every entry must say what it "
                "matches, why, and since when; a pause must also name who can lift it.")
        out.append(Quarantined(match=e["match"], reason=" ".join(e["reason"].split()),
                               since=str(e["since"]), kind=kind, ask=str(e.get("ask", ""))))
    return out


def load_windows(path: Path = WINDOWS) -> dict:
    """Per-volume intensity windows, keyed by volume name.

    miao's default normalization divides by the dtype maximum, which is only correct for data
    that fills its container. The 16-bit volumes here hold ~9-13 bits, so the default crushes
    them ~100x, and some uint8 volumes use a band of only 38-122 grey levels. A builder refuses
    to emit a volume of any dtype that has no entry here rather than ship one silently mis-scaled.
    A registry that holds only its header (a percentile pair not yet measured) is empty.
    """
    return (yaml.safe_load(path.read_text()) or {}) if path.is_file() else {}


def window_label(pct: tuple[float, float]) -> str:
    """(1, 99) -> "p1-99": how a percentile pair is spelled in registry names and headers."""
    return f"p{pct[0]:g}-{pct[1]:g}"


def windows_registry(pct: tuple[float, float] = DEFAULT_WINDOW) -> Path:
    """The registry holding one percentile pair's windows: corpus/windows.yaml for the default,
    corpus/windows_p<lo>-<hi>.yaml for any other."""
    if tuple(pct) == DEFAULT_WINDOW:
        return WINDOWS
    return REPO / "corpus" / f"windows_{window_label(pct)}.yaml"


def measured_windows() -> list[tuple[float, float]]:
    """Every percentile pair that has a registry: the default, then the others by file name."""
    pairs = [DEFAULT_WINDOW]
    for p in sorted((REPO / "corpus").glob("windows_p*-*.yaml")):
        lo, hi = p.stem.removeprefix("windows_p").split("-")
        pairs.append((float(lo), float(hi)))
    return pairs


def _read_box(entry: dict, problems: list[str], where: str = "") -> dict[str, tuple[int, int]]:
    """One box's x, y and z from a registry mapping; what is wrong with it goes to `problems`."""
    box = {}
    for axis in "xyz":
        v = entry.get(axis)
        if (isinstance(v, list) and len(v) == 2
                and all(isinstance(b, int) and not isinstance(b, bool) for b in v)
                and 0 <= v[0] < v[1]):
            box[axis] = (v[0], v[1])
        else:
            problems.append(f"{where}{axis} must be [lo, hi], integers with 0 <= lo < hi, "
                            f"got {v!r}")
    return box


def boxes_intersect(a: dict, b: dict) -> bool:
    """True when two boxes share a voxel: their [lo, hi) ranges overlap on x, y and z."""
    return all(a[ax][0] < b[ax][1] and b[ax][0] < a[ax][1] for ax in "xyz")


def load_tissue_boxes(path: Path = TISSUE_BOXES) -> dict[str, list[dict[str, tuple[int, int]]]]:
    """Per-volume sampling boxes, keyed by volume name: a list of {"x": (lo, hi), "y": ..., "z": ...}.

    Where the tissue is in a store whose array holds a lot that is not; the file's header says
    why and how. Most entries hold one box, as `x`, `y`, `z`. An entry with `boxes:` instead holds
    two or more, for a volume whose tissue no single box covers -- a brain far longer than the
    imaged field, a worm lying across its array -- and they may not intersect, or the tissue they
    share would be drawn twice. The axes are NAMED rather than listed, because configs do not
    share an axis order (lcxyz here, lczyx in mia-evals) and a bare list copied between them is
    transposed without a symptom. `since` and `how` are required for the reason a quarantine
    entry's `reason` is: a box nobody can account for is one nobody dares widen. Only the form is
    checked here. Whether a box fits its store is the builder's check, because only the builder
    has it.
    """
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text()) or {}
    out = {}
    for name, entry in raw.items():
        if not isinstance(entry, dict):
            raise SystemExit(f"{path}: {name}: expected a mapping with x, y, z (or boxes), since "
                             f"and how, got {entry!r}")
        several = "boxes" in entry
        known = {"boxes", "since", "how"} if several else {"x", "y", "z", "since", "how"}
        problems = [f"unknown key {k!r}" for k in sorted(set(entry) - known)]
        problems += [f"`{k}` is required" for k in ("since", "how") if not entry.get(k)]
        if several:
            listed = entry["boxes"]
            if (not isinstance(listed, list) or len(listed) < 2
                    or not all(isinstance(b, dict) for b in listed)):
                problems.append("`boxes` must be a list of two or more mappings with x, y and z "
                                "(a single box goes on the entry itself)")
                boxes = []
            else:
                boxes = [_read_box(b, problems, f"boxes[{i}]: ") for i, b in enumerate(listed)]
                problems += [f"boxes[{i}]: unknown key {k!r}" for i, b in enumerate(listed)
                             for k in sorted(set(b) - set("xyz"))]
            if not problems:
                problems += [f"boxes[{i}] and boxes[{j}] intersect"
                             for i in range(len(boxes)) for j in range(i + 1, len(boxes))
                             if boxes_intersect(boxes[i], boxes[j])]
        else:
            boxes = [_read_box(entry, problems)]
        if problems:
            raise SystemExit(f"{path}: {name}: " + "; ".join(problems))
        out[name] = boxes
    return out


# How an external volume is stored, as corpus/external.yaml and miao's `format` spell it. The
# first two are OME-NGFF zarr.
EXTERNAL_FORMATS = ("zarr2", "zarr3", "n5", "precomputed")
# A label name of an external volume, in LMD's scheme: <provenance>-<class>-<name>.
LABEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.]*(-[A-Za-z0-9_.]+)+")


@dataclass(frozen=True)
class External:
    """One volume outside data/, as corpus/external.yaml lists it."""

    name: str                      # "<parent>/<crop>", in LMD's naming scheme
    # Its multiscale group (zarr, N5) or volume directory (precomputed): a `Path` on disk, or the
    # address as a string for a volume in a bucket (gs://, s3://, https://), see `probe.address`.
    path: Path | str
    format: str                    # one of EXTERNAL_FORMATS
    covers: tuple[str, ...] = ()   # globs over the names of the volumes cut from this one
    note: str = ""
    # (label name, where the label's multiscale group or volume directory is), in the file's
    # order. A label is stored in the volume's own format, on disk or in the image's bucket: miao
    # reads it that way.
    labels: tuple[tuple[str, Path | str], ...] = ()

    def covers_store(self, name: str) -> bool:
        return any(fnmatch.fnmatch(name, g) for g in self.covers)

    def label_path(self, label: str) -> Path | str | None:
        """Where the label named `label` is, or None when the entry lists no such label."""
        return dict(self.labels).get(label)


def placed(value) -> bool:
    """True for what corpus/external.yaml may give as a location: an absolute path, or the address
    of a volume in a bucket."""
    return isinstance(value, str) and (value.startswith("/") or is_url(value))


def load_external(path: Path = EXTERNAL) -> dict[str, External]:
    """The volumes outside data/ that a recipe with `external: true` takes, keyed by name.

    The file's header says what belongs in it. An entry needs `path` and `format`; `path` is an
    absolute path, or the address of a volume in a bucket. `covers` lists
    the volumes that are crops of this one, which a config holding it leaves out. `labels` maps a
    label name to where that label is stored, in the volume's own format: it is what lets a labeled
    recipe name the volume. `note` is free text. A name follows LMD's
    `<modality>-<species>-<source>-<specimen>/<crop>`, so a recipe's `select:` and `describe.py`
    read it like any store's. Only the form is checked here: whether a volume and its labels open,
    and what they hold, is the census's finding.
    """
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text()) or {}
    out = {}
    for name, entry in raw.items():
        name = str(name)
        if not isinstance(entry, dict):
            raise SystemExit(f"{path}: {name}: expected a mapping with path and format, "
                             f"got {entry!r}")
        problems = [f"unknown key {k!r}"
                    for k in sorted(set(entry) - {"path", "format", "covers", "note", "labels"})]
        parent, _, crop = name.partition("/")
        if not crop or "/" in crop or not all(taxonomy(parent)):
            problems.append("the name must read <modality>-<species>-<source>-<specimen>/<crop>, "
                            "like an LMD store's")
        p = entry.get("path")
        if not placed(p):
            problems.append("`path` must be an absolute path or a bucket address (gs://, s3://, "
                            f"https://), got {p!r}")
        fmt = entry.get("format")
        if fmt not in EXTERNAL_FORMATS:
            problems.append(f"`format` must be one of {list(EXTERNAL_FORMATS)}, got {fmt!r}")
        covers = entry.get("covers", [])
        if not isinstance(covers, list) or not all(isinstance(g, str) and g for g in covers):
            problems.append(f"`covers` must be a list of store-name globs, got {covers!r}")
            covers = []
        labels = entry.get("labels", {})
        if not isinstance(labels, dict) or not all(
                isinstance(k, str) and LABEL_NAME.fullmatch(k) and placed(v)
                for k, v in labels.items()):
            problems.append("`labels` must map label names (<provenance>-<class>-<name>, as LMD "
                            "names its labels) to absolute paths or bucket addresses, got "
                            f"{labels!r}")
            labels = {}
        if placed(p):
            apart = [k for k, v in labels.items() if not same_root(address(p), address(v))]
            if apart:
                problems.append(f"the label(s) {apart} are not stored with the image: miao opens a "
                                "volume and its label below one `path`, so both are on disk or "
                                "both are in the same bucket")
        if problems:
            raise SystemExit(f"{path}: {name}: " + "; ".join(problems))
        out[name] = External(name=name, path=address(p), format=fmt, covers=tuple(covers),
                             note=" ".join(str(entry.get("note", "")).split()),
                             labels=tuple((k, address(v)) for k, v in labels.items()))
    return out
