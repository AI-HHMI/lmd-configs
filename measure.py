#!/usr/bin/env python3
"""Refresh the measured facts about data/ that a build reads.

    python measure.py --census              # dated snapshot of every store (seconds)
    python measure.py --gt                  # GT regions for volumes labeled recipes name (slow)
    python measure.py --windows             # intensity windows for volumes that lack one (hours)
    python measure.py --windows --window 1 99   # ... at one percentile pair (its own registry)

None of these produce a config. They produce the inputs under corpus/ that recipes pin, which
is why running one never changes a config on its own: you adopt a new census by bumping
`corpus:` in a recipe.

--gt and --windows read every label / a large sample of every volume. Submit them:
    bsub -P miaai -n 4 -o measure.log 'python measure.py --gt'
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lmd import census as census_mod
from lmd import gt, windows
from lmd.corpus import load_census, load_windows, measured_windows, window_label, windows_registry
from lmd.recipe import discover


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--census", action="store_true", help="take a dated census snapshot")
    ap.add_argument("--gt", action="store_true",
                    help="measure GT regions for labeled-recipe volumes not yet measured")
    ap.add_argument("--windows", action="store_true",
                    help="derive intensity windows for volumes that lack one")
    ap.add_argument("--volume", action="append", default=[],
                    help="restrict --windows to these volume names (repeatable)")
    ap.add_argument("--corpus", default=None,
                    help="census to resolve volumes against (default: newest snapshot)")
    ap.add_argument("--blocks", type=int, default=150, help="--windows: 128^3 blocks to sample")
    ap.add_argument("--workers", type=int, default=1,
                    help="--windows: volumes to read concurrently (I/O bound)")
    ap.add_argument("--window", nargs=2, type=float, action="append", metavar=("LO", "HI"),
                    help="--windows: a percentile pair to measure, repeatable; a new pair starts "
                         "its own registry, corpus/windows_p<LO>-<HI>.yaml. Default: every pair "
                         "that has a registry")
    ap.add_argument("--out", type=Path, default=None,
                    help="--census: snapshot path (default corpus/census-<today>.csv). "
                         "Use when a second snapshot is needed on the same day.")
    ap.add_argument("--all", action="store_true",
                    help="--windows: include volumes no config can use "
                         "(multi-channel, non-xyz)")
    ap.add_argument("--force", action="store_true",
                    help="re-measure what is already measured / overwrite a census snapshot")
    args = ap.parse_args(argv)

    if not (args.census or args.gt or args.windows):
        ap.error("pick at least one of --census, --gt, --windows")

    if args.census:
        out, rows = census_mod.take(args.out, force=args.force)
        print(census_mod.summarize(rows))
        print(f"\nwrote {out}")
        print("This snapshot is not used by anything until a recipe pins it:\n"
              f"    corpus: {out.stem}")

    if args.gt:
        gt.run(discover(), force=args.force)

    if args.windows:
        name = args.corpus or sorted(
            p.stem for p in (Path(__file__).parent / "corpus").glob("census-*.csv"))[-1]
        cen = load_census(name)
        pairs = [(lo, hi) for lo, hi in args.window] if args.window else measured_windows()
        bad = [p for p in pairs if not 0 <= p[0] < p[1] <= 100]
        if bad:
            ap.error(f"--window takes percentiles LO HI with 0 <= LO < HI <= 100, got {bad}")
        names = args.volume
        if not names:
            known = {p: load_windows(windows_registry(p)) for p in pairs}
            # Only volumes that could actually end up in a config. A window is an expensive
            # measurement (an exact integer histogram over hundreds of M voxels), and a
            # multi-channel or non-xyz store is dropped by every builder before the window is
            # ever consulted -- so deriving one for it is pure waste. Measured, not guessed:
            # of 513 non-uint8 stores in census-20260901, 202 can never appear in a config.
            def usable(v):
                return v.n_channels == 1 and set(v.spatial_axes) == set("xyz")

            cands = [v for v in cen.stores
                     if v.readable and any(v.name not in known[p] for p in pairs)]
            names = [v.name for v in cands if args.all or usable(v)]
            skipped = len(cands) - len(names)
            for p in pairs:
                need = sum(1 for n in names if n not in known[p])
                print(f"{need} volume(s) in {name} need a {window_label(p)} window "
                      f"({windows_registry(p).name})")
            if skipped:
                print(f"  ({skipped} skipped: multi-channel or non-xyz, so no config can hold "
                      f"them. Use --all to include them anyway.)")
        windows.derive(names, cen, blocks=args.blocks, workers=args.workers, pairs=pairs)

    return 0


if __name__ == "__main__":
    sys.exit(main())
