#!/usr/bin/env python3
"""The corpus side of a build: the pinned census, the quarantine, the windows, the tissue boxes.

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
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .probe import sha256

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

# The percentiles of a volume's stored values that a window maps to 0 and 1, unless a recipe's
# `window:` says otherwise. The default pair keeps the registry's original name; every other pair
# has a registry of its own, so no file ever holds two pairs.
DEFAULT_WINDOW = (0.1, 99.9)

CENSUS_COLUMNS = ["parent", "crop", "zarr_version", "n_levels", "axes", "spatial_axes",
                  "image_key", "dtype", "shape", "voxel_nm", "voxels", "n_channels", "labels",
                  "error", "note"]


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
    path: Path
    image_key: str
    zarr_version: str              # "zarr2" | "zarr3", as miao spells it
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
        return {"name": self.name, "path": str(self.path),
                "image_key": self.image_key, "zarr_version": self.zarr_version}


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

    def drift(self) -> tuple[int, int]:
        """(stores live under data/ now, stores in this census). Cheap: a directory listing.

        A pinned census is what stops a rebuild from silently changing a config, but it also
        means new data no longer arrives on its own. This is the only thing that tells you it
        is there, so `build` and `describe` both report it.
        """
        live = sum(1 for _ in DATA.glob("*/*.zarr"))
        return live, len(self.stores)


def _row_to_store(r: dict) -> Store:
    def ints(s):
        return tuple(int(v) for v in s.split("x")) if s else ()

    def floats(s):
        return tuple(float(v) if v not in ("", "?") else None for v in s.split(",")) if s else ()

    return Store(
        name=f"{r['parent']}/{r['crop']}",
        path=DATA / r["parent"] / f"{r['crop']}.zarr",
        image_key=r.get("image_key") or "raw",
        zarr_version="zarr3" if str(r.get("zarr_version")) == "3" else "zarr2",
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


def load_tissue_boxes(path: Path = TISSUE_BOXES) -> dict[str, dict[str, tuple[int, int]]]:
    """Per-volume sampling boxes, keyed by volume name: {"x": (lo, hi), "y": ..., "z": ...}.

    Where the tissue is in a store whose array holds a lot that is not; the file's header says
    why and how. The axes are NAMED rather than listed, because configs do not share an axis
    order (lcxyz here, lczyx in mia-evals) and a bare list copied between them is transposed
    without a symptom. `since` and `how` are required for the reason a quarantine entry's
    `reason` is: a box nobody can account for is one nobody dares widen. Only the form is checked
    here. Whether a box fits its store is the builder's check, because only the builder has it.
    """
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text()) or {}
    out = {}
    for name, entry in raw.items():
        if not isinstance(entry, dict):
            raise SystemExit(f"{path}: {name}: expected a mapping with x, y, z, since and how, "
                             f"got {entry!r}")
        known = {"x", "y", "z", "since", "how"}
        problems = [f"unknown key {k!r}" for k in sorted(set(entry) - known)]
        problems += [f"`{k}` is required" for k in ("since", "how") if not entry.get(k)]
        box = {}
        for axis in "xyz":
            v = entry.get(axis)
            if (isinstance(v, list) and len(v) == 2
                    and all(isinstance(b, int) and not isinstance(b, bool) for b in v)
                    and 0 <= v[0] < v[1]):
                box[axis] = (v[0], v[1])
            else:
                problems.append(f"{axis} must be [lo, hi], integers with 0 <= lo < hi, "
                                f"got {v!r}")
        if problems:
            raise SystemExit(f"{path}: {name}: " + "; ".join(problems))
        out[name] = box
    return out
