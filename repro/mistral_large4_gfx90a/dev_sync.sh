#!/bin/bash
# Ship the current branch to its LUMI clone (GitHub is not reachable from LUMI): commit first.
# This branch (vLLM 0.30, LAIF 20261203) has its own clone, so the 0.26 one
# (exp/mistral-large4-gfx90a) stays runnable. The first run clones it from the bundle.
set -euo pipefail
BR="$(git branch --show-current)"
ROOT=/scratch/project_462000131/anisrahm
DIR="${LUMI_DIR:-${ROOT}/lumi-ai-assistant-demo-ml4-030}"
B="${TMPDIR:-/tmp}/ml4-030.bundle"
git bundle create -q "$B" "$BR"
scp -q "$B" lumi.csc.fi:${ROOT}/ml4-030.bundle
ssh -o BatchMode=yes lumi.csc.fi "set -e
[ -d $DIR ] || git clone -q -b $BR ${ROOT}/ml4-030.bundle $DIR
cd $DIR && git fetch -q ../ml4-030.bundle $BR:refs/bundle/ml4-030 && git merge -q --ff-only refs/bundle/ml4-030 && rm ../ml4-030.bundle && git log --oneline -1"
