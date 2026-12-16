"""Do the labeled recipes know about every piece of ground truth the corpus offers?

A labeled recipe enumerates its volumes, which is what makes an eval set stable: nothing landing
in data/ can join one, so scores stay comparable. The cost is that nothing tells you when new
ground truth arrives — and that cost was paid for real. CREMI, the canonical public benchmark
for exactly this task, sat in the corpus for weeks after the 440 -> 886 store growth without
anyone noticing, because the mechanism that keeps an eval stable is the same mechanism that
keeps it blind.

This closes that gap. Every store carrying a cell-instance label must be ACKNOWLEDGED — either
its specimen is represented in a labeled recipe (listed under `volumes:`, or selected by the
recipe's `labels:` patterns from the census it pins: a rule is a ruling too), or a recipe's
`rejected:` list says why not. Silence is the failure mode, so silence is what fails.

Acknowledgement is at the specimen (store parent) level, not per crop, because the eval is
built to span modalities and specimens rather than to maximise entry count -- one Kasthuri crop
standing for the acquisition is the intended behaviour, not an oversight.

Every census a labeled recipe pins is audited, not just the first recipe's: a new eval version pins
a newer census than the old ones, and that newer census is where unruled ground truth shows up.

Census-only: no store is opened, so this belongs in the fast suite and runs on every commit.
"""
from __future__ import annotations

import re

import pytest

from lmd.corpus import load_census, load_quarantine
from lmd.recipe import discover, select_by_labels

# Label families an eval exists to score, and which this repo therefore must not lose track of.
# `auto_pred-*` is deliberately absent: it is model output, and scoring against it measures
# agreement with another segmentation rather than with an annotator.
FAMILIES = {
    "cell-instance": re.compile(r"^(public_gt|manual_gt|proofread)-cell-"),
    "organelle-multiclass": re.compile(r"^(public_gt|manual_gt)-all_organelles"),
}
REAL_GT = re.compile(r"^(public_gt|manual_gt|proofread)-")

RECIPES = discover()
LABELED = [r for r in RECIPES if r.kind == "labeled"]
CENSUSES = sorted({r.corpus for r in LABELED})


def _candidates(pattern, census):
    """{store parent -> stores under it carrying GT of this family}, in one census."""
    out: dict[str, list] = {}
    for s in load_census(census).stores:
        if any(pattern.match(l) for l in s.labels):
            out.setdefault(s.name.split("/")[0], []).append(s)
    return out


def _represented():
    """Store parents some labeled recipe holds: listed under `volumes:`, or selected by its
    `labels:` patterns from the census that recipe pins, and kept by its `select:` if it has one."""
    out = set()
    quarantine = load_quarantine()
    for r in LABELED:
        volumes = list(r.volumes)
        if r.labels:
            volumes += select_by_labels(r, load_census(r.corpus), quarantine).volumes
        out |= {v.store.split("/")[0] for v in r.selected(volumes)[0]}
    return out


@pytest.mark.parametrize("census", CENSUSES)
@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_every_gt_specimen_is_acknowledged(family, census):
    pattern = FAMILIES[family]
    # A family is only audited once some labeled recipe scores it. Where no eval covers a task at
    # all, that is a known gap recorded in NOTES.md, not a hundred specimens each needing an
    # individual excuse. Adding a recipe for the task turns this check back on by itself.
    if not any(pattern.match(v.label) for r in LABELED for v in r.volumes):
        pytest.skip(f"no labeled recipe scores {family} ground truth yet")
    represented = _represented()
    # Exact names only. A rejection that does not list `specimens:` is about a kind of label,
    # not a specimen, and excuses nothing -- prose matching silently let three specimens
    # through before this was tightened.
    excused = {sp for r in LABELED for e in r.rejected for sp in (e.get("specimens") or [])}

    unreviewed = {
        parent: stores for parent, stores in _candidates(pattern, census).items()
        if parent not in represented and parent not in excused
    }
    assert not unreviewed, (
        f"{family} ground truth in {census} nobody has ruled on:\n"
        + "\n".join(
            f"  {p}  ({len(v)} store(s), "
            f"{min(s.voxels for s in v) / 1e9:.3f}-{max(s.voxels for s in v) / 1e9:.3f} G, "
            f"labels {sorted({l for s in v for l in s.labels if pattern.match(l)})})"
            for p, v in sorted(unreviewed.items()))
        + "\n\nEither add a volume to a labeled recipe, or add a `rejected:` entry whose"
        "\n`specimens:` list names it exactly."
        "\nDo not silence this by deleting the test: the whole point is that new ground truth"
        "\ncannot arrive unnoticed.")


def test_labeled_volumes_use_real_ground_truth():
    """No labeled entry may be scored against model output."""
    bad = [(v.name, v.label) for r in LABELED for v in r.volumes if not REAL_GT.match(v.label)]
    assert not bad, f"labeled entries not scored against real ground truth: {bad}"
