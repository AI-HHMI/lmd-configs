#!/usr/bin/env python3
"""What a pretraining config and an eval config share.

    python overlap.py configs/unlabeled/singlescale/baseline/8nm_p256_swe0.4_min1e8_up8_census20260920.yaml \
                      configs/labeled/singlescale/instance_seg/v1/8nm_p256_census20260920.yaml

Lists every eval volume whose store the pretraining config also reads, how much of the store the
eval scores and how much of that pretraining can read, and the eval volumes that share only a
specimen. Works on any two miao configs, including copies kept outside this repo.

Read-only: the two config files and each store's OME metadata, never the arrays.
"""
import sys

from lmd.overlap import main

if __name__ == "__main__":
    sys.exit(main())
