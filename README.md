# Mistral Large 4 on LUMI-G

A vLLM plugin (pip wheel) that serves AMD's MXFP4 build of Mistral Large 4,
`amd/Mistral-Large-4-1T-A52B-Quark-MXFP4` (~1T parameters, 52B active), on two LUMI-G
nodes (16 × MI250X GCDs). It runs in LAIF's `lumi-multitorch` container 20261203
(vLLM 0.30.0) with the fastest settings measured. Language model only.

## Serve it

1. **Clone** (on LUMI):
   ```bash
   git clone --branch prod/mistral-large4-gfx90a --single-branch \
       https://github.com/aniskhan25/lumi-ai-assistant-demo.git ml4 && cd ml4
   ```
2. **Get the model** (578 GB) onto `/flash`, which loads faster than `/scratch`. For
   example:
   ```bash
   BASE=/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif
   singularity exec $BASE hf download amd/Mistral-Large-4-1T-A52B-Quark-MXFP4 \
       --local-dir /flash/<project>/$USER/Mistral-Large-4-1T-A52B-Quark-MXFP4
   ```
3. **Set your project** in `#SBATCH --account` of `build.sh` and `serve.sh`.
4. **Build the image** once (27 min, 6.1 GB): `sbatch build.sh` → `lumi-ml4.sif`.
5. **Start the server** on two nodes:
   ```bash
   MODEL=/flash/<project>/$USER/Mistral-Large-4-1T-A52B-Quark-MXFP4 sbatch serve.sh
   ```
   It is ready after ~8 minutes, when `ml4-serve-<jobid>.out` shows
   `Application startup complete`. The first lines of that file name the API node.
6. **Use it** from your laptop through a tunnel:
   ```bash
   ssh -N -L 8000:<node>:8000 <user>@lumi.csc.fi
   curl http://localhost:8000/v1/models
   ```
   Any OpenAI client then works with `base_url="http://localhost:8000/v1"`, any `api_key`
   string, and `model="mistral-large-4"`.
7. **Stop it:** `scancel <jobid>`. Both nodes are billed while the job runs.

`IMAGE`, `MODEL` and `PORT` can be set in the environment. Arguments after `serve.sh` go to
`vllm serve`.

## Settings

| setting | value | why |
|---|---|---|
| parallelism | 2 nodes, TP 16 + expert parallel | 547 GB of MXFP4 experts need 16 GCDs; the model does not support pipeline parallelism |
| `--max-model-len` | 131072 | room for reasoning and long documents; validated to ~114k-token prompts |
| `--max-num-seqs` / `--max-num-batched-tokens` | 64 / 4096 | measured decode settings |
| `--gpu-memory-utilization` | 0.90 | +26 % KV over 0.85; graphs are counted in it |
| `--kv-cache-dtype` | auto (bf16) | `fp8` holds 1.9× the tokens, 3–7 % slower decode |
| `--moe-backend` | triton_unfused | the MXFP4 expert path that runs on gfx90a (bf16 activations) |
| CUDA graphs | PIECEWISE, breakable, sizes 1–64 | attention and indexer run as graph breaks |
| async scheduling | off | with graphs on two nodes it deadlocks under load (vLLM 0.26 and 0.30) |
| parsers | `--tool-call-parser mistral --reasoning-parser mistral --enable-auto-tool-choice` | tool calls and reasoning come back as their own fields; 4–7 % less decode at 64 users, none at 1 |
| structured outputs | guidance backend | the Mistral parser constrains tool calls with a lark grammar that xgrammar cannot compile |

## Performance

Through the packaged image and `serve.sh` as is (job 24782736):

| workload | result |
|---|---|
| decode, chat, 1k-token random prompts, 512 tokens out | 17.5 / 195 / 281 output tok/s at 1 / 32 / 64 users (55 / 135 / 187 ms a token) |
| decode, `/v1/completions` (no parsers), same prompts | 17.7 / 294 tok/s at 1 / 64 users (job 24778680) |
| cold prefill, one request | time to first token 9.0 / 18 / 43 / 96 s at 16k / 31k / 62k / 114k tokens |
| long-context retrieval | needles found 12/12 at ~16k / 31k / 62k / 114k tokens, 10 / 50 / 90 % depth |
| accuracy | GSM8K 96 % (200 questions, 4096-token budget; misses mostly ran out of budget while reasoning) |
| tools and reasoning | 13/13 checks: tool calls plain and streamed, parallel calls, answer after a tool result, `tool_choice` required and named, reasoning separated, `reasoning_effort` low / medium / high |
| KV cache | 204k tokens (latent MLA cache, replicated on every GCD): 1.56 requests at the full 131k |

Every benchmark phase uses fresh prompts (no prefix-cache hits). The earlier
18.0 / 212 / 334 tok/s (job 24516657) reused prompts across phases and was flattered by the
cache: the same image without parsers gives 293–301 tok/s at 64 users with fresh prompts
(job 24782290).
| start-up | ready in 8 min (weights 2.5 min from `/flash`, then compile and graphs) |

## Tuning

- **Many short sessions:** `--max-model-len 32768` ran 3–4 % faster at 32 / 64 users
  (development branch, job 24511909, before the parsers and with cache-flattered prompts).
- **No tools needed:** drop the three parser flags for the 4–7 % back at high load; the
  reasoning then arrives inline in `content`, between `[THINK]` and `[/THINK]`.
- **More KV cache:** `--kv-cache-dtype fp8` (1.9× the tokens; GSM8K 96.5 %, decode 3–7 %
  slower).
- **Full decode graphs:** `--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE",...}'`
  is correct but no faster (decode is GPU-bound); it frees the host.

The prompt plus output must fit in `--max-model-len`. The model reasons before it answers
by default, and the reasoning counts as output: GSM8K needs up to ~4k output tokens.

## Tools and reasoning

- The reasoning arrives in the message's `reasoning` field, the answer in `content`.
- `reasoning_effort`: `low`, `medium` or `high`. The checkpoint refuses `none` (400), so
  reasoning cannot be switched off.
- `tool_choice`: `auto` (default) lets the model choose; `required` gives one or more tool
  calls after optional thinking, never free text; a named tool gives exactly one call to that
  tool.
- `response_format` / structured outputs apply after the reasoning. On `/v1/completions`
  they wait for the end of reasoning too, which a raw prompt may never reach: use chat.

## What the plugin does

vLLM 0.30 does not have Mistral Large 4, and upstream's AMD path needs aiter kernels that
do not exist for gfx90a. The plugin:

- **loads upstream's Mistral Large 4 model code** (`lumi_ml4/vendor`, vLLM main 566de59)
  into 0.30;
- **adds a gfx90a sparse-MLA backend** in Triton for vLLM's core MLA layer (top-k 2048
  sparse attention, prefill and decode, any head count) and the indexer's logits;
- **serves Quark's MXFP4 experts** through vLLM's triton_unfused path with bf16
  activations, with expert GEMM tiles tuned for these shapes, and the block-FP8 dense
  layers as bf16 GEMMs (no FP8 units on gfx90a);
- **fixes cross-layer KV sharing** for MLA layers (layers 39–71 reading layer 35's cache)
  in vLLM's model runner;
- **keeps the router GEMM** on the fast bf16 path (0.30's fp32-output GEMM takes ~155 µs
  a layer on ROCm), and guards the router against NaN padding rows;
- **makes the Mistral tool parser work** with the container's mistral_common 1.13.1 (every
  chat request was a 400) and makes `tool_choice` required and named strict;
- **drops a decode-logits workspace** that only aiter needs (2 GiB a GCD at 131k): +10 % KV.

The wheel can also be installed with `pip install --no-deps` into any environment with
LAIF's vLLM 0.30.0. It must go into a real site-packages directory, where `lumi_ml4.pth`
starts the plugin with Python. LAIF's image is read-only, hence the derived image.

## Limitations

- Two nodes (16 GCDs); validated to 128k context.
- Language model only: no vision input.
- No speculative decoding: the DSpark drafter is not ported.
- gfx90a (MI250X) with this container only.

Development history, measurements and tests: branch `exp/mistral-large4-vllm030` (vLLM
0.30) and `exp/mistral-large4-gfx90a` (vLLM 0.26).
