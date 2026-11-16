#!/usr/bin/env python3
"""The provenance header every generated config carries.

The header states what the config was built from and how to rebuild it. In the repo this
replaces, that claim was false for half the configs: the regeneration command it printed
omitted the `--exclude` and `--tag` flags that had actually been used, so running it produced a
different file. That was not a typo -- the header could only print the flags it knew about, and
the flags were not the whole input.

It is correct here by construction. Everything that decides content lives in the recipe, so the
rebuild command is the recipe path and nothing else, and there is no second thing to forget.
"""

from __future__ import annotations

from pathlib import Path

from .corpus import Census
from .probe import sha256

REPO = Path(__file__).resolve().parents[1]

RULE = "# " + "-" * 75


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def provenance(recipe, census: Census, miao_version: str, builder: Path,
               extra_inputs: list[Path] | None = None, n_external: int = 0) -> list[str]:
    """`n_external`: the external volumes the census holds, for a recipe that takes them; a
    recipe that does not reads the census as its stores under data/ alone, and says only those."""
    live, censused = census.drift()
    stores = (f"{censused} stores" if not n_external
              else f"{censused} stores + {n_external} external volumes")
    lines = [
        f"# {recipe.title}",
        "#",
        "# GENERATED FILE — do not edit by hand. Every setting that decides what is in here",
        f"# lives in the recipe below; there are no command-line options that change content.",
        "#",
        f"#   rebuild   python build.py {_rel(recipe.path)}",
        f"#   verify    python build.py --check          # regenerates, diffs, writes nothing",
        "#",
        f"#   recipe    {_rel(recipe.path)}  sha256:{sha256(recipe.path)}",
        f"#   corpus    {_rel(census.path)}  sha256:{census.sha256}  ({stores})",
    ]
    for p in extra_inputs or []:
        if Path(p).is_file():
            lines.append(f"#   input     {_rel(p)}  sha256:{sha256(p)}")
    lines += [
        f"#   builder   {_rel(builder)}  sha256:{sha256(builder)}",
        f"#   miao      {miao_version}",
    ]
    if live != censused:
        lines += [
            "#",
            f"# NOTE: {live} stores are under data/ now; this census pinned {censused}. The "
            "config is",
            "# unaffected -- that is what pinning is for. To adopt the newer corpus, take a "
            "snapshot",
            "# (python measure.py --census) and bump `corpus:` in the recipe.",
        ]
    return lines


def wrap(text: str, width: int = 92) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines
