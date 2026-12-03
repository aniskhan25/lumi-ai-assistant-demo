#!/bin/bash
# Ship the branch to the LUMI worktree (GitHub is not reachable from LUMI): commit first.
# The first run clones the LUMI side from the bundle.
set -euo pipefail
BR=exp/mistral-large4-gfx90a
ROOT=/scratch/project_462000131/anisrahm
DIR=${ROOT}/lumi-ai-assistant-demo-ml4
B="${TMPDIR:-/tmp}/ml4.bundle"
git bundle create -q "$B" "$BR"
scp -q "$B" lumi.csc.fi:${ROOT}/ml4.bundle
ssh -o BatchMode=yes lumi.csc.fi "set -e
[ -d $DIR ] || git clone -q -b $BR ${ROOT}/ml4.bundle $DIR
cd $DIR && git fetch -q ../ml4.bundle $BR:refs/bundle/ml4 && git merge -q --ff-only refs/bundle/ml4 && rm ../ml4.bundle && git log --oneline -1"
