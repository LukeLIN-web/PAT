#!/usr/bin/env bash
# Install MolmoSpaces and its assets, after the services, openpi and weights parts of scripts/setup.sh:
#   PI05=molmospaces bash scripts/setup.sh services openpi weights && bash scripts/setup_molmospaces.sh
# Installs STACK/molmospaces and STACK/molmospaces_data (STACK: default envs/).
set -euo pipefail
STACK="$(realpath -m "${STACK:-$(dirname "${BASH_SOURCE[0]}")/../envs}")"
MS="$STACK/molmospaces" DATA="$STACK/molmospaces_data"
[ -d "$MS/.git" ] || git clone https://github.com/allenai/molmospaces.git "$MS"
git -C "$MS" checkout -q 735138876887eb64650742631b8dda841dd264bf   # v0.2.9
[ -x "$MS/.venv/bin/python" ] || uv venv --managed-python --python 3.11.13 "$MS/.venv"
uv pip install --python "$MS/.venv/bin/python" --exclude-newer 2026-10-28 -e "${MS}[mujoco]" -e "$STACK/openpi/packages/openpi-client"
mkdir -p "$DATA/assets" "$DATA/cache"
cd "$MS"
MLSPACES_ASSETS_DIR="$DATA/assets" MLSPACES_CACHE_DIR="$DATA/cache" .venv/bin/python -m molmo_spaces.molmo_spaces_constants
