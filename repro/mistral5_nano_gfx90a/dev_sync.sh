#!/bin/bash
# Ship the branch to its LUMI clone (GitHub is not reachable from LUMI): commit first.
# The first run clones the LUMI side from the bundle.
set -euo pipefail
BR=exp/mistral5-nano-gfx90a
ROOT=/scratch/project_462000131/anisrahm
DIR=${ROOT}/lumi-ai-assistant-demo-nano
B="${TMPDIR:-/tmp}/nano.bundle"
git bundle create -q "$B" "$BR"
scp -q "$B" lumi.csc.fi:${ROOT}/nano.bundle
ssh -o BatchMode=yes lumi.csc.fi "set -e
[ -d $DIR ] || git clone -q -b $BR ${ROOT}/nano.bundle $DIR
cd $DIR && git fetch -q ../nano.bundle $BR:refs/bundle/nano && git merge -q --ff-only refs/bundle/nano && rm ../nano.bundle && git log --oneline -1"
