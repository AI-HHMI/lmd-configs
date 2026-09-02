"""Does the eval set know about every piece of ground truth the corpus offers?

An eval recipe enumerates its volumes, which is what makes an eval set stable: nothing landing
in data/ can join one, so scores stay comparable. The cost is that nothing tells you when new
ground truth arrives — and that cost was paid for real. CREMI, the canonical public benchmark
for exactly this task, sat in the corpus for weeks after the 440 -> 886 store growth without
anyone noticing, because the mechanism that keeps an eval stable is the same mechanism that
keeps it blind.

This closes that gap. Every store carrying a cell-instance label must be ACKNOWLEDGED — either
its specimen is represented in an eval, or a recipe's `rejected:` list says why not. Silence is
the failure mode, so silence is what fails.

Acknowledgement is at the specimen (store parent) level, not per crop, because the eval is
built to span modalities and specimens rather than to maximise entry count -- one Kasthuri crop
standing for the acquisition is the intended behaviour, not an oversight.

Census-only: no store is opened, so this belongs in the fast suite and runs on every commit.
"""
from __future__ import annotations

import re

import pytest

from lmd.corpus import load_census
from lmd.recipe import discover

# Label families an eval exists to score, and which this repo therefore must not lose track of.
# `auto_pred-*` is deliberately absent: it is model output, and scoring against it measures
# agreement with another segmentation rather than with an annotator.
FAMILIES = {
    "cell-instance": re.compile(r"^(public_gt|manual_gt|proofread)-cell-"),
    "organelle-multiclass": re.compile(r"^(public_gt|manual_gt)-all_organelles"),
}
REAL_GT = re.compile(r"^(public_gt|manual_gt|proofread)-")

RECIPES = discover()
EVALS = [r for r in RECIPES if r.kind == "eval"]


def _candidates(pattern):
    """{store parent -> stores under it carrying GT of this family}."""
    out: dict[str, list] = {}
    for s in load_census(EVALS[0].corpus).stores:
        if any(pattern.match(l) for l in s.labels):
            out.setdefault(s.name.split("/")[0], []).append(s)
    return out


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_every_gt_specimen_is_acknowledged(family):
    pattern = FAMILIES[family]
    # A family is only audited once some eval recipe scores it. Where no eval covers a task at
    # all, that is a known gap recorded in NOTES.md, not a hundred specimens each needing an
    # individual excuse. Adding a recipe for the task turns this check back on by itself.
    if not any(pattern.match(v.label) for r in EVALS for v in r.volumes):
        pytest.skip(f"no eval recipe scores {family} ground truth yet")
    represented = {v.store.split("/")[0] for r in EVALS for v in r.volumes}
    # Exact names only. A rejection that does not list `specimens:` is about a kind of label,
    # not a specimen, and excuses nothing -- prose matching silently let three specimens
    # through before this was tightened.
    excused = {sp for r in EVALS for e in r.rejected for sp in (e.get("specimens") or [])}

    unreviewed = {
        parent: stores for parent, stores in _candidates(pattern).items()
        if parent not in represented and parent not in excused
    }
    assert not unreviewed, (
        f"{family} ground truth nobody has ruled on:\n"
        + "\n".join(
            f"  {p}  ({len(v)} store(s), "
            f"{min(s.voxels for s in v) / 1e9:.3f}-{max(s.voxels for s in v) / 1e9:.3f} G, "
            f"labels {sorted({l for s in v for l in s.labels if pattern.match(l)})})"
            for p, v in sorted(unreviewed.items()))
        + "\n\nEither add a volume to an eval recipe, or add a `rejected:` entry whose"
        "\n`specimens:` list names it exactly."
        "\nDo not silence this by deleting the test: the whole point is that new ground truth"
        "\ncannot arrive unnoticed.")


def test_eval_volumes_use_real_ground_truth():
    """No eval entry may be scored against model output."""
    bad = [(v.name, v.label) for r in EVALS for v in r.volumes if not REAL_GT.match(v.label)]
    assert not bad, f"eval entries not scored against real ground truth: {bad}"
