"""corpus/data_path.yaml is the one thing in this repository that must be edited by hand when
the environment changes, and everything that reads the corpus depends on it. A bad edit would
otherwise surface as a build reporting zero volumes, which reads as a corrupt repository rather
than a wrong path.

These checks are cheap: they parse one small file and stat one directory.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from lmd.corpus import DATA, DATA_PATH_FILE


def _declared() -> str:
    return (yaml.safe_load(DATA_PATH_FILE.read_text()) or {}).get("data")


def test_file_exists_and_parses():
    assert DATA_PATH_FILE.is_file(), f"{DATA_PATH_FILE} is missing"
    assert isinstance(yaml.safe_load(DATA_PATH_FILE.read_text()), dict), (
        f"{DATA_PATH_FILE.name} should be a mapping with a single `data:` key")


def test_declares_an_absolute_path():
    declared = _declared()
    assert declared, f"{DATA_PATH_FILE.name} declares no `data:` path"
    assert Path(declared).is_absolute(), (
        f"the corpus path must be absolute, got {declared!r}. A relative path would resolve "
        "differently depending on which directory a command was run from.")


def test_code_uses_the_declared_path():
    """Guards the wiring, not the value: DATA must come from the file and nowhere else."""
    assert DATA == Path(_declared())


def test_corpus_is_reachable():
    assert DATA.is_dir(), (
        f"the corpus declared in {DATA_PATH_FILE.name} does not exist:\n    {DATA}\n"
        "Either the filesystem is not mounted, or the corpus moved and that file is stale.")


def test_corpus_actually_holds_stores():
    """A directory that exists but holds no stores means the path is wrong, not that the corpus
    is empty. Caught here rather than as several hundred individual open failures."""
    assert next(DATA.glob("*/*.zarr"), None) is not None, (
        f"{DATA} exists but contains no <dataset>/<crop>.zarr stores, so it is not the corpus")
