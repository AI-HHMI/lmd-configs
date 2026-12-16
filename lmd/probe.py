#!/usr/bin/env python3
"""Everything that talks to miao: version gating, construction probes, and the ladder search.

This is the expensive half of a build and the only part that opens a store. Both builders share
it, which is the point -- the two generators it replaces carried an identical `sha256`, two
diverged copies of `miao_version`, two copies of `MARGIN`, and two versions of the same
back-off search that had already drifted apart.

Why a *construction* probe rather than arithmetic on the metadata: whether a volume can yield
more than one distinct patch at a given ladder depends on how miao resolves its pyramid, its
group-level transform and its own level selection. Reimplementing that here would be a second
implementation to keep in sync with the first, and the failure mode is a config that looks
right and trains on one repeated patch. So the rule is measured, not derived -- which is also
why a miao upgrade requires a rebuild.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Default search margin: leave 25% room, so every axis ends strictly wider than the patch and
# no volume is left with a single valid patch centre (which would return one identical patch
# forever). Used both to seed the coarsest resolution and as the back-off step.
#
# This changes which ladder a volume gets, and therefore what is in a config, so it is a
# recipe field (`search_margin`) and this is only its default. Nothing in a build reads this
# constant directly.
DEFAULT_MARGIN = 1.25

# Attempts before giving up on a volume. 60 steps of 1.25x spans a factor of ~1e6.
MAX_BACKOFF = 60


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def miao_version() -> str:
    """Version of the miao that is actually imported.

    Deliberately prefers the pyproject.toml next to the imported package over
    importlib.metadata, because miao is commonly used from a source checkout via PYTHONPATH
    while an older copy is pip-installed -- in which case the installed metadata reports the
    wrong version. `miao` exposes no __version__ attribute.
    """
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


MIN_MIAO = (0, 6, 0)


def require_miao() -> str:
    """Fail fast unless the imported miao can produce a correct config.

    An older miao does not error on a build. One before 0.5.0 refuses the `format` key of a zarr
    volume, and one before 0.6.0 refuses a volume whose `path` is a bucket address; the probe
    reads either refusal as "does not fit", and the build drops those volumes. The result is a
    plausible, wrong config.

    Easy to hit by accident: Python silently ignores a PYTHONPATH entry that does not exist, so
    pointing at a checkout on another machine or a deleted directory falls back to whatever is
    pip-installed, with no warning. Both the parsed version and the capability are checked --
    the version because it is what the config header records, the capability because a source
    checkout can report anything.
    """
    import miao
    import miao.store
    from miao.config import VolumeConfig

    version = miao_version()
    parsed = tuple(int(x) for x in re.findall(r"\d+", version)[:3]) or (0,)
    # Since 0.5.0 a volume says how it is stored with `format` alone (`zarr_version` is gone);
    # since 0.6.0 its `path` may be a bucket address, which `miao.store.is_url` recognises.
    too_old = (parsed < MIN_MIAO or "zarr_version" in VolumeConfig.model_fields
               or not hasattr(miao.store, "is_url"))
    if too_old:
        raise SystemExit(
            f"miao at {miao.__file__} (version {version}) is too old to generate these configs; "
            f"need >= {'.'.join(map(str, MIN_MIAO))}.\n\n"
            "Generating anyway would silently produce a wrong config -- an older miao refuses "
            "the `format` key of every zarr volume or a volume in a bucket, and the build would "
            "drop them.\n\n"
            "Install miao-io, or point PYTHONPATH at a recent checkout. Note that Python "
            "ignores a PYTHONPATH entry that does not exist, so check that the path above is "
            "the one you intended."
        )
    return version


def is_url(path) -> bool:
    """True when `path` is a bucket address (gs://, s3://, https://, file://) and not a local
    path. miao's own test, so that this repository and miao cannot disagree about which is
    which."""
    from miao.store import is_url as miao_is_url

    return miao_is_url(path)


def address(text: str) -> Path | str:
    """Where a volume is, as the code carries it: a `Path` for a local path, the string itself
    for a bucket address, which `Path` would mangle (gs://bucket becomes gs:/bucket)."""
    return text.rstrip("/") if is_url(text) else Path(text)


def same_root(image: Path | str, label: Path | str) -> bool:
    """True when miao can read `label` as the label of `image`: it opens both below one `path`,
    so they must both be local, or both sit in the same bucket."""
    if is_url(image) != is_url(label):
        return False
    return not is_url(image) or image.split("/")[:3] == label.split("/")[:3]


def require_normalize_clip() -> None:
    """Fail fast if a recipe sets `normalize_clip: false` and the imported miao predates the key.

    The unlabeled builder probes a volume before its window is attached, so an older miao would
    build the config without complaint and then refuse to load it: miao forbids unknown keys.
    """
    import miao
    from miao.config import VolumeConfig

    if "normalize_clip" not in VolumeConfig.model_fields:
        raise SystemExit(
            f"miao at {miao.__file__} (version {miao_version()}) has no `normalize_clip` volume "
            "option, which this recipe's `normalize_clip: false` needs. Point PYTHONPATH at a "
            "miao that has it (0.5.0 on).")


@dataclass
class ProbeResult:
    """What one construction attempt found out."""

    ok: bool
    dtype: str | None = None
    span: np.ndarray | None = None      # per-axis extent of valid patch centres
    delivered: int = 0                  # median distinct label ids per drawn patch
    error: str = ""


def probe_seed(vol: dict) -> int:
    """The seed a probe draws its patches with: a stable function of the volume entry.

    So the delivered-id gate, and the delivered figure a header reports, come out the same in
    every build, like everything else a build decides. Until 2026-11-01 the draws were unseeded,
    and a volume with a share of label-poor patches failed the gate at random: the median of 4
    draws fell under 5 in ~1% of builds for cns_mito_crop182 in the lmd_ssl_v3 crop512 set and
    ~3% for one cns-mito crop in neuron_instance/all, which dropped a volume from two builds.
    """
    key = repr(tuple(vol.get(k) for k in ("name", "path", "label_key", "bounding_box", "resolutions")))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")


def probe(vol: dict, globals_: dict, *, patch_probes: int = 0) -> ProbeResult:
    """Construct one volume alone and, optionally, draw real patches from it.

    `ok` means constructed AND with room to move: a volume whose valid-centre span is zero on
    any axis technically loads and then returns one identical patch forever.

    Drawing patches is not belt-and-braces. A bounding box can be well formed, inside the
    volume and measurably dense while the volume still delivers unusable labels: miao resamples
    labels through float32 and casts back, so the returned tensor is torch.int64 and looks
    fine, but ids above float32's exact-integer range (2**24) collapse onto each other.
    MICrONS minnie65 returns ONE instance per patch where the store holds 50-120. Checking the
    dtype cannot catch that; only counting delivered instances can.

    The patches are drawn under `probe_seed(vol)`, with numpy's global state restored after. Only
    a ValueError -- how miao refuses a window that does not fit, and how pydantic refuses a config
    -- reads as "does not fit". Anything else, at construction or while drawing, stops the build:
    a read error or a bug must not pass for a gate decision (until 2026-11-01 every exception did,
    and the volume vanished from the config without a word).
    """
    from miao.config import MiaoConfig
    from miao.dataset import VolumeDataset

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ds = VolumeDataset(MiaoConfig(volumes=[vol], **globals_))
    except ValueError as e:
        return ProbeResult(ok=False, error=f"{type(e).__name__}: {e}")

    vi = ds._volumes[0]
    dtype = str(vi.image_dtype)
    span = vi.max_center - vi.min_center
    if not np.all(span > 0):
        return ProbeResult(ok=False, dtype=dtype, span=span,
                           error="no room to move: admits a single patch centre")

    if not patch_probes:
        return ProbeResult(ok=True, dtype=dtype, span=span)

    counts = []
    state = np.random.get_state()
    np.random.seed(probe_seed(vol))          # miao draws its patch centres from numpy's global RNG
    try:
        for i in range(patch_probes):
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    sample = ds[i]
            except Exception as e:
                raise RuntimeError(f"probe of {vol.get('name')!r}: drawing patch {i + 1} of "
                                   f"{patch_probes} failed: {type(e).__name__}: {e}") from e
            lab = sample.get("label")
            if lab is None:
                return ProbeResult(ok=False, dtype=dtype, span=span,
                                   error=f"no label returned (keys {sorted(sample)})")
            arr = lab.numpy() if hasattr(lab, "numpy") else np.asarray(lab)
            uniq = np.unique(arr)
            # Neither background nor the value a `label_fill` volume gives the voxels a window
            # reads past its label array is an instance.
            not_ids = {0, vol.get("label_fill", 0)}
            counts.append(int(len(uniq) - sum(1 for v in not_ids if v in uniq)))
    finally:
        np.random.set_state(state)

    return ProbeResult(ok=True, dtype=dtype, span=span, delivered=int(np.median(counts)))


def octave_ladder(coarsest: float, n_rungs: int) -> list[list[float]]:
    """Isotropic octave ladder ending at `coarsest`: [r/2^(n-1), ..., r/2, r]."""
    return [[round(coarsest / 2 ** (n_rungs - 1 - i), 6)] * 3 for i in range(n_rungs)]


def fit_ladder(vol: dict, globals_: dict, n_rungs: int, limit: float, *,
               seed: float | None = None, patch_probes: int = 0,
               margin: float = DEFAULT_MARGIN
               ) -> tuple[list[list[float]] | None, ProbeResult]:
    """Coarsest octave ladder this volume can hold, or (None, last failure).

    Shifting the ladder finer keeps a volume that would otherwise be dropped, at the cost of
    upsampling -- which is reported per volume in the generated header so it is visible rather
    than implied.

    For an unlabeled config the binding extent is the whole volume, and `seed` starts the search
    near the answer. For a labeled one it is the annotated `bounding_box`, which is smaller and not
    derivable from the store's metadata, so the search starts at `limit` and walks down. That
    is the whole difficulty of a multiscale labeled config: a 3-rung 8/16/32 ladder at patch 256 demands
    8192 nm on every axis, and most annotated regions here are thinner than that.

    The search itself never draws patches -- `patch_probes` defaults to 0 -- because a rung
    that does not fit fails at construction, long before any label is read. The predecessor
    drew four patches on every one of up to 60 back-off attempts per volume, i.e. up to 240
    large reads to answer a question that construction alone answers. Draw patches once, on the
    ladder that wins.
    """
    r = limit if seed is None else min(limit, seed)
    last = ProbeResult(ok=False, error="no ladder attempted")
    for _ in range(MAX_BACKOFF):
        if r <= 1e-6:
            break
        cand = octave_ladder(r, n_rungs)
        last = probe(dict(vol, resolutions=cand), globals_, patch_probes=patch_probes)
        if last.ok:
            return cand, last
        r /= margin
    return None, last


def fit_range(vol: dict, globals_: dict, lo: float, hi: float, *,
              seed: float | None = None, margin: float = DEFAULT_MARGIN
              ) -> tuple[float | None, ProbeResult]:
    """Coarse end of a volume's resolution range: the coarsest voxel size in [lo, hi] at which
    it holds a patch, or (None, last failure) when even `lo` does not.

    The back-off of a one-rung `fit_ladder` -- start at `hi`, or at `seed` when that is finer,
    and divide by `margin` -- except that it stops at `lo`, which is always tried: a volume that
    holds the patch at the fine end keeps a range, however narrow, where the steps alone could
    jump past it. miao constructs a sampled volume on its coarsest draw, so a fixed-resolution
    probe at the coarse end answers for every draw in the range.
    """
    r = hi if seed is None else min(hi, seed)
    last = ProbeResult(ok=False, error="no resolution attempted")
    for _ in range(MAX_BACKOFF):
        cand = max(lo, round(r, 6))
        last = probe(dict(vol, resolutions=[[cand] * 3]), globals_)
        if last.ok:
            return cand, last
        if cand <= lo:
            break
        r /= margin
    return None, last
