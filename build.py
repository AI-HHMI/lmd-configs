#!/usr/bin/env python3
"""Build every config from its recipe.

    python build.py                       # every committed recipe
    python build.py recipes/lmd_ssl_v3/unlabeled/ext_8nm_p256_swe0.4_min1e8_up8.yaml
    python build.py --check               # regenerate, diff, write nothing, non-zero on drift

There are deliberately NO options that change what ends up in a config -- not the patch, not
the ladder, not the size floor, not the corpus. All of those live in the recipe, so a config is
reproducible from committed files alone and `--check` can tell an intentional setting from a
typo. Naming recipes on the command line only filters WHICH ones are built; each is byte-
identical either way.

To try something out, copy a recipe (it is a handful of lines) rather than reaching for a flag.
`recipes/scratch/` is gitignored and builds into `configs/scratch/`, so an experiment cannot
accidentally become a committed config. Elsewhere a recipe lives at recipes/<kind>/<family>/ and
is named by its settings (the build refuses a misnamed one and prints the right name); its config
mirrors that path under configs/ with the census tag appended, and configs/INDEX.md lists them all.

This opens every candidate store in the corpus and constructs it in miao. Submit it:
    bsub -P miaai -n 8 -o build.log 'python build.py'
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from lmd import build_labeled, build_unlabeled, index
from lmd.corpus import load_census, require_data
from lmd.probe import require_miao
from lmd.recipe import OUTPUT_ROOT, RecipeError, discover

REPO = Path(__file__).resolve().parent
BUILDERS = {"unlabeled": build_unlabeled.build, "labeled": build_labeled.build}


def orphans(recipes) -> list[Path]:
    """Configs in an output directory that no recipe claims.

    A config nobody can regenerate is exactly what this repo is arranged to prevent, and it is
    also how a stale file survives a rename: the previous layout had two configs whose recorded
    rebuild command produced a different file, and nothing noticed.
    """
    claimed = {r.out_path.resolve() for r in recipes}
    found = []
    for p in sorted((REPO / OUTPUT_ROOT).glob("**/*.yaml")):
        if p.relative_to(REPO / OUTPUT_ROOT).parts[0] == "scratch":   # gitignored experiment lane
            continue
        if p.resolve() not in claimed:
            found.append(p)
    return found


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("recipes", nargs="*", type=Path,
                    help="recipes to build (default: every recipe under recipes/)")
    ap.add_argument("--check", action="store_true",
                    help="regenerate and compare against what is committed; write nothing")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    version = require_miao()
    require_data()
    try:
        recipes = discover(args.recipes, include_scratch=bool(args.recipes))
    except RecipeError as e:
        print(f"\n{e}\n", file=sys.stderr)
        return 2
    if not recipes:
        print("no recipes found under recipes/", file=sys.stderr)
        return 2
    if not args.quiet:
        print(f"miao {version}, {len(recipes)} recipe(s)", flush=True)

    # One census may back several recipes; loading it once also means one drift report.
    censuses = {}
    all_recipes = discover() if args.recipes else recipes
    failed = False

    for r in recipes:
        if r.corpus not in censuses:
            censuses[r.corpus] = load_census(r.corpus)
        census = censuses[r.corpus]
        out = r.out_path

        # A recipe can legitimately refuse to build -- most often because a non-uint8 volume has
        # no intensity window yet. That is one recipe's problem, not the run's: a verification
        # pass that aborts on the first blocked recipe cannot tell you whether the others are
        # still correct, which is exactly when you most need to know.
        try:
            text, stats = BUILDERS[r.kind](r, census)
        except SystemExit as e:
            reason = str(e).strip().splitlines()
            print(f"BLOCKED  {out.relative_to(REPO)}   (recipe {r.path.name})")
            for line in (reason[:1] if args.check else reason):
                print(f"         {line}")
            if not args.check:
                print()
            failed = True
            continue

        if args.check:
            if not out.exists():
                print(f"MISSING  {out.relative_to(REPO)}   (recipe {r.path.name})")
                failed = True
                continue
            same = yaml.safe_load(out.read_text()) == yaml.safe_load(text)
            print(f"{'OK      ' if same else 'DRIFTED '} {out.relative_to(REPO)}"
                  f"   ({stats['kept']} volumes)", flush=True)
            failed |= not same
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text)
            extra = ""
            if stats.get("too_coarse"):
                extra += f", {stats['too_coarse']} too coarse"
            if stats.get("boxed"):
                extra += f", {stats['boxed']} held to a tissue box"
            if stats.get("external"):
                extra += f", {stats['external']} outside data/"
                if "covered" in stats:
                    extra += f", {stats['covered']} stores left out as covered"
            fitted = (f"{stats.get('clipped', 0)} clipped ranges" if r.samples_resolution
                      else f"{stats.get('overridden', 0)} ladder overrides")
            print(f"wrote {out.relative_to(REPO)}   ({stats['kept']} volumes, "
                  f"{fitted}{extra})", flush=True)

    for p in orphans(all_recipes):
        print(f"ORPHAN   {p.relative_to(REPO)}   no recipe produces this file")
        failed = True

    # configs/INDEX.md is generated like the configs: rewritten by a build, compared by --check.
    # It is built from every committed recipe, not just the ones named, so a partial build still
    # leaves a complete index.
    if args.check:
        if index.stale(all_recipes):
            print(f"STALE    {index.INDEX.relative_to(REPO)}   run `python build.py` to regenerate")
            failed = True
    elif not any(r.rel_dir.parts[:1] == ("scratch",) for r in recipes):
        out = index.write(all_recipes)
        print(f"wrote {out.relative_to(REPO)}   ({len(all_recipes)} configs)", flush=True)

    # Pinning the corpus is what stops a rebuild changing a config, but it also means newly
    # ingested data no longer arrives on its own. This is the only thing that says it is there.
    for cen in censuses.values():
        live, censused = cen.drift()
        if live != censused and not args.quiet:
            print(f"\nNote: {live} stores under data/ now; {cen.name} pinned {censused}. "
                  f"Configs are\nunaffected — that is what pinning is for. To adopt the newer "
                  f"corpus:\n    python measure.py --census, then bump `corpus:` in the recipes "
                  f"that should move.")

    if failed:
        print("\nA committed config no longer matches its recipe." if args.check
              else "\nSome recipes did not build.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
