#!/bin/bash
#SBATCH --job-name=nano-ref
#SBATCH --account=project_462000131
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=28
#SBATCH --mem=240G
#SBATCH --time=01:00:00
#SBATCH --output=nano-ref-%j.out
# The pure-torch reference on the real checkpoint (4 GCDs): plain-text and chat greedy
# generations, which must read as coherent text.
#   sbatch repro/mistral5_nano_gfx90a/tests/run_ref.sh      # from the repo root
set -uo pipefail
CONTAINER="${CONTAINER:-/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif}"
MODEL="${MODEL:-/flash/project_462000131/anisrahm/NemoChonk-Nano-95B-A7B-Preview}"
HERE="${SLURM_SUBMIT_DIR:-$(pwd)}/repro/mistral5_nano_gfx90a"
module load Local-LAIF lumi-aif-singularity-bindings
export HIP_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES}" OMP_NUM_THREADS=1
run() { singularity exec -B /pfs "${CONTAINER}" python "${HERE}/ref/nano_ref.py" "$(readlink -f "${MODEL}")" "$@" 2>&1 \
  | grep -vE 'amdsmi|raw_cnt|sysfs nodes|^W20'; }
run --prompt "The capital of France is" --tokens 24
run --prompt "List the first five prime numbers." --chat --effort low --tokens 64
