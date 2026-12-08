#!/bin/bash
# Ship the current branch to its LUMI clone (GitHub is not reachable from LUMI): commit first.
# This branch (vLLM 0.30) has its own clone, so the 0.26 one (exp/deepseek-v41-gfx90a) stays runnable.
set -euo pipefail
BRANCH="$(git branch --show-current)"
LUMI_DIR="${LUMI_DIR:-/scratch/project_462000131/anisrahm/lumi-ai-assistant-demo-dsv41-030}"
B="${TMPDIR:-/tmp}/dsv41-030.bundle"
git bundle create -q "$B" "HEAD~20..${BRANCH}" 2>/dev/null || git bundle create -q "$B" "${BRANCH}"
scp -q "$B" lumi.csc.fi:/scratch/project_462000131/anisrahm/dsv41-030.bundle
ssh -o BatchMode=yes lumi.csc.fi "cd ${LUMI_DIR} && git fetch -q ../dsv41-030.bundle ${BRANCH}:refs/bundle/dsv41-030 && git merge -q --ff-only refs/bundle/dsv41-030 && rm ../dsv41-030.bundle && git log --oneline -1"
