#!/bin/bash
# Refresh the measured facts under corpus/. None of these change a config on their own --
# a recipe adopts a new census by pinning it.
#
#   bsub -P miaai -J lmd-census  -n 2  -o census.log  'jobs/measure.sh --census'
#   bsub -P miaai -J lmd-gt      -n 4  -o gt.log      'jobs/measure.sh --gt'
#   bsub -P miaai -J lmd-windows -n 12 -o windows.log 'jobs/measure.sh --windows --workers 12'
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PYTHON:-python}" measure.py "$@"
