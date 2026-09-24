#!/usr/bin/env python3
"""Describe a config: what data it holds, and what a model trained on it would see.

    python describe.py configs/unlabeled/singlescale/baseline/8nm_p256_swe0.4_min1e8_up8_census20260920.yaml
    python describe.py configs/labeled/*/instance_seg/v1/*.yaml --top 8
    python describe.py corpus/census-20260920.csv     # complete inventory, nothing excluded
    python describe.py CONFIG --json > stats.json

Read-only. Writes nothing, changes nothing, and needs no other command run first: every
per-volume fact is read from the store's own OME metadata -- JSON only, never the arrays -- so a
config naming a volume added to data/ five minutes ago is described correctly. About a second
for a 100-volume config.

This is the right first command for anyone handed a config path and asked what it is. Pointed at
a census under corpus/ instead, it reports the complete inventory of ../data, including the
stores no config can contain and why each is blocked.
"""

import sys

from lmd.describe import main

if __name__ == "__main__":
    sys.exit(main())
