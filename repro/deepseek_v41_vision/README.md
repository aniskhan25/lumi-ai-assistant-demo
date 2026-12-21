# DeepSeek-V4.1 vision on gfx90a: bring-up and checks

Tools used to add image input (`VISION=1`) to `prod/deepseek-v41-gfx90a` (17422e7). They
run the production plugin from source on LAIF's base image, without building the derived
image.

    bash setup_dev.sh <prod checkout> /scratch/<project>/$USER/dsv41-vision-dev
    cd /scratch/<project>/$USER/dsv41-vision-dev

| file | what |
|---|---|
| `tiny_vision_config.py` | `make_tiny_config.py`'s random-weight V4.1 plus a 2-layer copy of the real vision tower |
| `tiny_vision_serve.sh` | on one held GCD (`dev.sh`): serves the tiny model with `DSV41_VISION=1`, then `vision_smoke.py`; `EAGER=""` for graphs, `EXTRA=` for more flags |
| `vision_smoke.py` | text only, one, two and a large image, and a concurrent mix: every request answers and images add their span |
| `vision_eval.py` | prompt parity with the checkpoint's `encoding/encoding.py`, the model card's images, CV-Bench (2D + 3D), DocVQA validation (ANLS) |
| `vision_perf.py` | TTFT by image count, prefix cache with images, decode and DSpark acceptance on image prompts |
| `vision_node.sh` | sbatch, one node: serve with `VISION=1`, GSM8K, tool calls, `vision_eval.py` (400 items), decode at 32 / 64 users |
| `vision_perf_node.sh` | sbatch, one node: serve with `VISION=1`, `vision_perf.py` |
| `imgcheck.sh` | sbatch, one node: a checkout's built image through its serve.sh, `BRANCH_DIR=... [VISION=1]`; GSM8K, tool calls, and either `vision_eval.py` (100 items) or an image request that must be rejected |

Submit the sbatch scripts from the dev folder. `REPO` (a checkout of this branch, for
`probe.py` and `tool_call_check.py`), `MODEL` and `HF_HUB_CACHE` (CV-Bench:
`nyu-visionx/CV-Bench`; DocVQA: `lmms-lab/DocVQA`, validation shard 0) have defaults under
the user's project folders.

Results (2026-12-21):

| job | what | result |
|---|---|---|
| 24654353 | tiny model, eager; graphs + DSpark | 12/12 requests each; prompt parity 3/3 |
| 24654634 | `vision_node.sh` | parity 3/3, card images 3/3, CV-Bench 86.8 %, DocVQA ANLS 0.943, GSM8K 98 %, tools 19/19, 820 / 1064 tok/s at 32 / 64 |
| 24655144 | `vision_perf_node.sh` | TTFT 0.07 s text, ~0.4 s one page, 4.0 s eight pages; resent image 832/900 tokens cached; 379 tok/s on 64 page descriptions, acceptance 3.3-3.6 |
| 24658325 / 24658327 | `imgcheck.sh` on the built image, default / `VISION=1` | GSM8K 99 / 99.5 %, tools 19/19 both; image rejected (HTTP 400) / CV-Bench 86 %, DocVQA 0.921 (100 items) |

No new kernels were needed: the ViT's attention runs on LAIF's gfx90a `flash_attn`, vLLM
0.30's ROCm router applies the image routing bias, and V4.1 keeps the causal window for
image tokens.
