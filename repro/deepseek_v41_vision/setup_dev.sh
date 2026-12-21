#!/bin/bash
# Assemble a dev folder that runs a production checkout's plugin from source on LAIF's base
# image (no image build): the plugin and serve.sh from the checkout, the dev-mode loader
# files from ../deepseek_v41_gfx90a, and the vision tools from here.
#   bash setup_dev.sh <prod checkout> <dev folder>
set -euo pipefail
PROD="$(cd "$1" && pwd)"; DEST="$2"
HERE="$(cd "$(dirname "$0")" && pwd)"; GFX="${HERE}/../deepseek_v41_gfx90a"
mkdir -p "${DEST}"
rsync -a --delete --exclude __pycache__ "${PROD}/lumi_dsv41" "${DEST}/"
cp "${PROD}/serve.sh" "${DEST}/"
git -C "${PROD}" rev-parse --short HEAD > "${DEST}/COMMIT"
# dist-info: register() runs only through the vllm.general_plugins entry point
rsync -a "${GFX}/lumi_dsv41-0.1.dist-info" "${DEST}/"
cp "${GFX}"/{sitecustomize.py,dev.sh,hold_gpu.sh,make_tiny_config.py} "${DEST}/"
cp "${HERE}"/*.py "${HERE}"/*.sh "${DEST}/"
rm -f "${DEST}/setup_dev.sh"
echo "dev folder ${DEST} with plugin $(cat "${DEST}/COMMIT")"
