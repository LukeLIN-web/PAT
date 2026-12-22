#!/usr/bin/env bash
# For executor/train_droid.py: add openpi's RLDS packages to STACK/openpi and download DROID 1.0.1 (1.8 TB).
# Run after `bash scripts/setup.sh openpi`. Running it again resumes the download.
#
#   bash scripts/setup_droid.sh <droid dir>     # the data goes to <droid dir>/droid/1.0.1
set -euo pipefail
DROID="$(realpath -m "${1:?usage: scripts/setup_droid.sh <droid dir>}")/droid/1.0.1"
STACK="$(realpath -m "${STACK:-$(dirname "${BASH_SOURCE[0]}")/../envs}")"
(cd "$STACK/openpi" && GIT_LFS_SKIP_SMUDGE=1 uv sync --group rlds)
mkdir -p "$DROID"
uvx gsutil -m rsync -r gs://gresearch/robotics/droid/1.0.1 "$DROID"
