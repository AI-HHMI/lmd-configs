"""lmd-configs: miao dataset configs for the lmd-v0.0.1 corpus, built from recipes.

    recipes/          the only files you author
    corpus/           measured facts about data/: dated census, windows, tissue boxes, GT regions
    configs/          generated configs: unlabeled/ (images only) and labeled/ (with labels)

    python build.py       recipes -> configs
    python measure.py     refresh the measured facts (cluster job)
    python describe.py    inspect any config, read-only
"""

__all__ = ["build_labeled", "build_unlabeled", "census", "corpus", "gt", "header", "ome",
           "overlap", "probe", "recipe", "windows"]
