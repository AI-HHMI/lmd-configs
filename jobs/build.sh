#!/bin/bash
# Build configs from their recipes. Arguments pass straight through to build.py, so this builds
# every recipe by default and only the named ones when given paths. It opens every candidate
# store and constructs it in miao, so submit it rather than running it interactively.
#
#   bsub -P miaai -J lmd-build -n 8 -o build.log jobs/build.sh
#   bsub -P miaai -J lmd-build -n 8 -o build.log 'jobs/build.sh recipes/pretraining/singlescale/baseline/8nm_p256_swe0.4_min1e8_up8.yaml'
#   bsub -P miaai -J lmd-check -n 8 -o check.log 'jobs/build.sh --check'
#
# Recipes under recipes/scratch/ are skipped unless named explicitly.
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PYTHON:-python}" build.py "$@"
