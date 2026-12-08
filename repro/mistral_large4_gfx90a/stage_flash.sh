#!/bin/bash
#SBATCH --job-name=ml4-stage
#SBATCH --account=project_462000131
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=ml4-stage-%j.out
# Download AMD's Quark MXFP4 Mistral Large 4 (54 shards, ~578 GB) straight to LUMI-F (/flash):
# from /scratch, every rank re-reading a checkpoint of this size goes back to Lustre (V4.1).
# Resumable: rerun after a timeout. Vision weights are fetched too (they share shards).
set -euo pipefail
REPO="${REPO:-amd/Mistral-Large-4-1T-A52B-Quark-MXFP4}"
DST="${DST:-/flash/${SLURM_JOB_ACCOUNT}/${USER}/Mistral-Large-4-1T-A52B-Quark-MXFP4}"
BASE=/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif
mkdir -p "${DST}" "${HF_HOME:-/scratch/${SLURM_JOB_ACCOUNT}/${USER}/hf-cache}"
module load Local-LAIF lumi-aif-singularity-bindings  # binds /scratch, /projappl
export HF_HUB_ENABLE_HF_TRANSFER=0  # Xet high-performance mode + 16 workers was OOM-killed at 32G
export HF_HOME="/scratch/${SLURM_JOB_ACCOUNT}/${USER}/hf-cache"
singularity exec -B "/flash/${SLURM_JOB_ACCOUNT}" "${BASE}" \
  hf download "${REPO}" --local-dir "${DST}" --max-workers 8
du -sh --apparent-size "${DST}"
ls "${DST}"/consolidated-*.safetensors | wc -l
echo STAGE_DONE "${DST}"
