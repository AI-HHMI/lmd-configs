#!/usr/bin/env python3
"""What a pretraining config and an eval config share.

    python overlap.py PRETRAIN.yaml EVAL.yaml

Any recipe may use any volume: nothing in this repo keeps the volumes an eval scores out of a
pretraining config. This answers the question that rule used to settle -- has a model trained
on PRETRAIN seen the images EVAL scores, and how much of them -- for any two miao configs,
including copies kept outside this repo.

Two kinds of overlap are reported:

  shared store     the same zarr in both configs. The eval scores inside its `bounding_box` (the
                   whole store if it has none) and the pretraining config reads inside its own
                   box, or the whole store. Reported: the eval box, its share of the store, and
                   how much of it the pretraining config can read.
  same specimen    different stores under one parent directory. Crops of one acquisition can
                   hold the same tissue -- exm-mouse-liconn-ExPID82-1/crop-002_sub is a
                   sub-volume of crop-001_fullvol -- which comparing paths cannot see. A volume
                   outside data/ counts as the specimen its name spells, and one that
                   corpus/external.yaml says `covers` the eval store is marked: the store is a
                   crop of it. Listed,
                   not measured.

This is image exposure, not label leakage: pretraining reads no labels.

Read-only. Store sizes come from each store's OME metadata (JSON only, the same reader as
describe.py), never from the arrays, so a run takes a few seconds.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .corpus import load_external
from .probe import is_url
from .describe import (
    h_vox,
    image_path,
    is_external,
    probe_external,
    probe_store,
    short,
    spatial_order,
    to_xyz,
    volume_key,
)

Box = list[list[int]]          # [[lo, hi], [lo, hi], [lo, hi]] in x, y, z, level-0 voxels


@dataclass
class Entry:
    """One volume of a config: which store it reads, and where."""
    name: str
    path: str                  # the store, symlinks resolved
    parent: str                # the specimen: the store's parent directory
    crop: str
    box: Box | None            # the config's bounding_box in xyz; None = the whole store
    shape: list[int] | None = None   # store level-0 shape in xyz; None = not read (yet)
    volume: dict | None = None       # the config entry, kept for a volume outside data/

    @property
    def store(self) -> str:
        return f"{self.parent}/{self.crop}"

    def region(self) -> Box | None:
        """Where this entry reads: its box, else the whole store, else unknown."""
        if self.box is not None:
            return self.box
        if self.shape is not None:
            return [[0, s] for s in self.shape]
        return None


def entries(cfg: dict) -> list[Entry]:
    """The volumes of a loaded config. Store metadata is not read here; see `with_shape`."""
    order = spatial_order(cfg.get("output_axes", "lcxyz"))
    out = []
    for v in cfg.get("volumes") or []:
        ext = is_external(v)
        # A volume outside data/ is known by where its IMAGE is: an unlabeled config gives that as
        # `path`, a labeled one gives the folder that holds the image and its label. A volume in
        # a bucket keeps its address: there are no symlinks to resolve.
        path = image_path(v) if ext else v["path"]
        if not is_url(path):
            path = os.path.realpath(path)
        # From the path for a store of data/; from the registry or the name for a volume outside
        # it, whose path is a folder of another lab (each box of one held to several is the same
        # volume).
        parent, crop = volume_key(v) if ext else volume_key({**v, "path": path})
        box = v.get("bounding_box")
        out.append(Entry(name=v["name"], path=path, parent=parent, crop=crop,
                         box=[list(b) for b in to_xyz(box, order)] if box else None,
                         volume=v if ext else None))
    return out


def with_shape(e: Entry) -> Entry:
    """Fill in the store's level-0 shape from its OME metadata, if it has not been."""
    if e.shape is None:
        info = probe_external(e.volume) if e.volume is not None else probe_store(e.path)
        e.shape = info["shape_xyz"] if info else None
    return e


def voxels(box: Box | None) -> float:
    return float(np.prod([max(0, hi - lo) for lo, hi in box])) if box is not None else float("nan")


def covered(target: Box, boxes: list[Box]) -> float:
    """Voxels of `target` inside the union of `boxes`, exactly.

    One config normally reads a store once, but nothing stops it naming the same store twice
    with different boxes, and summing their overlaps would count the shared part twice. The
    boundaries of all the boxes cut `target` into cells that are each wholly inside or outside
    every box, so counting cells is exact.
    """
    clipped = [[[max(a[0], b[0]), min(a[1], b[1])] for a, b in zip(target, box)] for box in boxes]
    clipped = [c for c in clipped if all(hi > lo for lo, hi in c)]
    if not clipped:
        return 0.0
    cuts = [sorted({x for c in clipped for x in c[ax]}) for ax in range(3)]
    total = 0.0
    for x0, x1 in zip(cuts[0], cuts[0][1:]):
        for y0, y1 in zip(cuts[1], cuts[1][1:]):
            for z0, z1 in zip(cuts[2], cuts[2][1:]):
                cell = ((x0, x1), (y0, y1), (z0, z1))
                if any(all(c[ax][0] <= lo and hi <= c[ax][1] for ax, (lo, hi) in enumerate(cell))
                       for c in clipped):
                    total += (x1 - x0) * (y1 - y0) * (z1 - z0)
    return total


@dataclass
class Shared:
    eval: Entry
    train: list[Entry]         # every pretraining entry on the same store
    scored: float              # voxels in the eval's box
    readable: float            # of those, voxels some pretraining entry can read


def compare(train: list[Entry], ev: list[Entry]) -> tuple[list[Shared],
                                                           list[tuple[Entry, list[Entry]]]]:
    """(shared stores, same-specimen pairs) of an eval config against a pretraining config.

    A pretraining entry without a box reads its whole store, so it can read everything the eval
    scores there without the store's size being known; store metadata is read only where a
    number in the report needs it.
    """
    by_path: dict[str, list[Entry]] = defaultdict(list)
    by_parent: dict[str, list[Entry]] = defaultdict(list)
    for t in train:
        by_path[t.path].append(t)
        by_parent[t.parent].append(t)
    external = load_external()     # the volumes outside data/, and the stores each was cut into

    shared, specimen = [], []
    for e in ev:
        region = with_shape(e).region()
        on_store = by_path.get(e.path, [])
        if on_store:
            if region is None:
                readable = float("nan")
            elif any(t.box is None for t in on_store):
                readable = voxels(region)
            else:
                readable = covered(region, [t.box for t in on_store])
            shared.append(Shared(eval=e, train=on_store, scored=voxels(region), readable=readable))
        others = [with_shape(t) for t in by_parent.get(e.parent, []) if t.path != e.path]
        # A crop of an external volume the pretraining config holds, filed under another parent
        # (CREMI was cut from FAFB): corpus/external.yaml says which stores a volume covers.
        others += [with_shape(t) for t in train
                   if t.path != e.path and t.parent != e.parent
                   and t.store in external and external[t.store].covers_store(e.store)]
        if others:
            specimen.append((e, others))
    return shared, specimen


def _known_sum(values) -> float:
    return float(sum(v for v in values if v == v))          # NaN (unknown) contributes nothing


def _pct(part: float, whole: float) -> str:
    if not whole > 0 or part != part:
        return "?"
    f = 100 * part / whole
    return f"{f:.0f}%" if f >= 1 else f"{f:.2g}%"


def report(train_path: Path, eval_path: Path, train: list[Entry], ev: list[Entry]) -> str:
    shared, specimen = compare(train, ev)
    lines = [f"pretraining  {train_path}  ({len(train)} volumes)",
             f"eval         {eval_path}  ({len(ev)} volumes)", ""]

    if shared:
        lines += [f"Shared stores: {len(shared)} of the {len(ev)} eval volumes",
                  f"  {'eval volume':28s} {'store':44s} {'eval box':>9s} {'of store':>9s} "
                  f"{'readable by pretraining':>24s}"]
        for s in shared:
            store_vox = voxels([[0, n] for n in s.eval.shape]) if s.eval.shape else float("nan")
            twice = f" ({len(s.train)} entries)" if len(s.train) > 1 else ""
            lines.append(f"  {short(s.eval.name, 28):28s} {short(s.eval.store, 44):44s} "
                         f"{h_vox(s.scored):>9s} {_pct(s.scored, store_vox):>9s} "
                         f"{_pct(s.readable, s.scored) + twice:>24s}")
        lines.append("")

    if specimen:
        external = load_external()
        lines += [f"Same specimen, different store: {len(specimen)} eval volume(s). These may or "
                  "may not share tissue; the metadata cannot say -- except for a volume outside "
                  "data/ marked [covers it]: the eval's store is a crop of that volume, so the "
                  "pretraining config reads its tissue wherever the volume's tissue boxes reach."]
        for e, others in specimen:
            stores = {t.path: t for t in others}        # one per store: a volume may be several boxes
            size = (h_vox(_known_sum(voxels([[0, n] for n in t.shape])
                                     for t in stores.values())).strip()
                    if all(t.shape for t in stores.values()) else "size unknown")
            crops = ", ".join(sorted(
                t.crop + (" [covers it]" if t.store in external
                          and external[t.store].covers_store(e.store) else "")
                for t in stores.values()))
            lines.append(f"  {short(e.name, 28):28s} {short(e.parent, 44):44s} "
                         f"pretraining also reads {len(stores)} store(s), {size}: "
                         f"{short(crops, 60)}")
        lines.append("")

    if not shared and not specimen:
        lines.append("No overlap: no eval volume shares a store or a specimen with the "
                     "pretraining config.")
    else:
        readable = _known_sum(s.readable for s in shared)
        total = _known_sum(voxels(e.region()) for e in ev)
        lines.append(
            f"Total: {len(shared)} of {len(ev)} eval volumes share a store with the pretraining "
            f"config, which can read {h_vox(readable).strip()} of the {h_vox(total).strip()} "
            f"voxels the eval scores ({_pct(readable, total)})."
            + (f" {len(specimen)} share a specimen." if specimen else ""))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("pretrain", type=Path, help="the config a model is (pre)trained on")
    ap.add_argument("eval", type=Path, help="the config it is scored on")
    args = ap.parse_args(argv)
    for p in (args.pretrain, args.eval):
        if not p.is_file():
            print(f"no such config: {p}", file=sys.stderr)
            return 2
    train = entries(yaml.safe_load(args.pretrain.read_text()))
    ev = entries(yaml.safe_load(args.eval.read_text()))
    print(report(args.pretrain, args.eval, train, ev))
    return 0
