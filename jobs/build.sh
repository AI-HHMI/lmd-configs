#!/bin/bash
# Build every config from its recipe. Opens every candidate store and constructs it in miao,
# so this is a cluster job, not something to run in an interactive session.
#
#   bsub -P miaai -J lmd-build -n 8 -o build.log jobs/build.sh
#   bsub -P miaai -J lmd-check -n 8 -o check.log 'jobs/build.sh --check'
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PYTHON:-python}" build.py "$@"
