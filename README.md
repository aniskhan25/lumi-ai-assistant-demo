# DeepSeek-V4.1-Flash on LUMI-G

A vLLM plugin (pip wheel) that serves `deepseek-ai/DeepSeek-V4.1-Flash` on one LUMI-G node
(8 × MI250X GCDs) in LAIF's `lumi-multitorch` container (vLLM 0.30.0), with the fastest
settings measured. Text by default; images too with `VISION=1` (see *Images*).

## Serve it

1. **Clone** (on LUMI):
   ```bash
   git clone --branch prod/deepseek-v41-gfx90a --single-branch \
       https://github.com/aniskhan25/lumi-ai-assistant-demo.git dsv41 && cd dsv41
   ```
2. **Get the model** (~475 GiB) onto `/flash`: it loads 9× faster than from `/scratch`
   (see *Start-up time*). For example:
   ```bash
   BASE=/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif
   singularity exec $BASE hf download deepseek-ai/DeepSeek-V4.1-Flash \
       --local-dir /flash/<project>/$USER/DeepSeek-V4.1-Flash
   ```
3. **Set your project** in `#SBATCH --account` of `build.sh` and `serve.sh`.
4. **Build the image** once (30 min, 6.5 GB): `sbatch build.sh` → `lumi-dsv41.sif`.
5. **Start the server:**
   ```bash
   MODEL=/flash/<project>/$USER/DeepSeek-V4.1-Flash sbatch serve.sh
   ```
   It is ready after ~9 minutes (from `/flash`), when `dsv41-serve-<jobid>.out` shows
   `Application startup complete`. `squeue --me` shows the node.
6. **Use it** from your laptop through a tunnel:
   ```bash
   ssh -N -L 8000:<node>:8000 <user>@lumi.csc.fi
   curl http://localhost:8000/v1/models
   ```
   Any OpenAI client then works with `base_url="http://localhost:8000/v1"`, any `api_key`
   string, and `model="deepseek-v4.1-flash"`.
7. **Stop it:** `scancel <jobid>`. The node is billed while the job runs.

`IMAGE`, `MODEL`, `PORT` and `VISION` can be set in the environment. Arguments after
`serve.sh` go to `vllm serve`.

## Images

`VISION=1 MODEL=... sbatch serve.sh` also loads the vision tower and accepts images in the
OpenAI format, up to 8 a prompt (`--limit-mm-per-prompt`):

```python
client.chat.completions.create(model="deepseek-v4.1-flash", messages=[{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
    {"type": "text", "text": "What does this chart show?"}]}])
```

An image becomes at most 1024 prompt tokens (a full document page ~900); larger images are
scaled down. Measured with `VISION=1` (jobs 24654634, 24655144):

| check | result |
|---|---|
| prompt format | token for token the model card's reference encoder (`encoding/encoding.py`), 3 message shapes |
| CV-Bench (400 items, 0-shot) | 86.8 % (count 76, relation 91, depth 91, distance 89) |
| DocVQA validation (400 items, 0-shot) | ANLS 0.943 |
| time to first token | 0.07 s text only; ~0.4 s one page image (1.5 s for the first image after start-up); 4.0 s for 8 pages (7.9k tokens) |
| resent image | prefix cache reuses 832 of 900 prompt tokens, same answer |
| 64 page descriptions, 32 at a time | 379 output tok/s; DSpark accepts 3.3–3.6 tokens a step (3.6 on text) |
| text with vision on | GSM8K 98 %, 19/19 tool checks, 820 / 1064 tok/s at 32 / 64 users |

The vision tower costs 1.5 % of the KV cache (4.27M tokens instead of 4.33M). The model
card reports CV-Bench 77.9 and DocVQA 95.6 with 4-shot prompts and an LLM judge, so the
numbers are not directly comparable. The DSpark drafter routes image tokens as text
(upstream does not support the drafter with images); this only affects how many drafts are
accepted, not the output.

## Start-up time

Loading the weights is most of the start-up, and the file system decides it. Same image,
checkpoint and node type, `serve.sh` unchanged (jobs 24600994, 24600995):

| checkpoint on | main weights | drafter weights | ready after |
|---|---|---|---|
| `/flash` | 176 s | 3 s | 9.4 min |
| `/scratch` (lustrep4, default 1 stripe) | 1635 s | 5 s | 33 min |

The rest (process start, memory profiling, KV cache, warm-up, graph capture) takes about
5 minutes either way. Before commit c5480c9 the DSpark drafter read all 48 shards again
for its 3: 22 s from `/flash`, where the shards were still in the page cache, but 30
minutes from `/scratch`, which doubled start-up to 61 minutes (job 24600997).

- Keep `OMP_NUM_THREADS` unset or at 1: the plugin warns otherwise (14 threads made loading
  from Lustre 5.6× slower: 998 s against 179 s).
- The RunAI streamer (`--load-format runai_streamer`) is not tested with this plugin.

## Settings

| setting | value | why |
|---|---|---|
| parallelism | TP 8 + expert parallel | tensor-parallel MoE does not fit (expert shards padded to 512) |
| `--max-model-len` | 131072 | room for thinking, agentic and long-document work; validated to ~114k-token prompts |
| `--max-num-seqs` / `--max-num-batched-tokens` | 64 / 2048 | best decode and agentic throughput |
| `--kv-cache-dtype` | fp8 | required by V4.1's cache layout |
| `--moe-backend` | triton_unfused | the MXFP4 expert path that runs on gfx90a |
| CUDA graphs | PIECEWISE, breakable | attention and indexer run as graph breaks |
| speculative decoding | DSpark, 5 drafts | V4.1's own drafter: 1.5–1.8× decode throughput |
| prefix caching | on | sliding-window retention 4096, set by the plugin |
| tool calls, reasoning | `deepseek_v41` parsers | OpenAI `tool_calls`; thinking in `reasoning`, not `content` |

## Performance (one node, natural-language prompts)

| workload | result |
|---|---|
| decode, 1k-token prompts | 71 / 814 / 1053 output tok/s at 1 / 32 / 64 users (1 user: ±10 % run to run) |
| agentic: 32 conversations resending 8–32k-token contexts | 171 output tok/s, 87 % of prompt tokens from the cache, median time to first token 4.5–7.8 s, 0 errors |
| resent 17k-token context¹ | first token in ~0.2 s, against 4.5 s uncached |
| cold prefill, one request | time to first token 1.1 / 3.9 / 7.2 / 15.2 / 31.3 s at 4k / 16k / 31k / 62k / 114k tokens |
| tool calls (OpenAI API, streamed and not) | 19/19 checks: arguments, parallel calls, answer after a tool result, `tool_choice` required / named, thinking on / off |
| long-context retrieval | needles found 9/9 at ~31k / 62k / 114k tokens, 10 / 50 / 90 % depth |
| accuracy | GSM8K 99 % (200 questions), no out-of-memory errors |
| KV cache | 4.33M tokens, room for 33 requests at the full 131k |

¹ The resent-context row and the prefill times below 31k come from the development branch,
with the same kernels; everything else is this image with `serve.sh` unchanged (job
24556512; needles job 24575743). A 135-minute run with 64 conversations held 165 tok/s
with no errors.

## Tuning

- **Many short sessions:** `--max-model-len 32768`. Decode is 2.7 / 3.5 % faster at
  32 / 64 users (802 / 1068 tok/s), because the decode indexer's score buffer is sized by
  the limit, not the actual context.
- **Interactive agents:** `--max-num-batched-tokens 8192` roughly halves time to first
  token under load; tokens stream 10–20 % slower.
- **Throughput:** `--max-num-seqs 128` gives 970 tok/s at 128 users.
- **Prefix caching** helps only while live contexts fit in the KV cache. Each request also
  holds a fixed sliding-window share, so 64 concurrent conversations fit about 36k tokens
  each.
- **Expert placement:** experts are spread over the GCDs by measured popularity (+4 % on
  agentic load, measured on GSM8K-style text). `DSV41_EXPERT_PLACEMENT=none` restores
  vLLM's default placement.

**Thinking and tools.** Thinking is on by default; turn it off per request with
`"chat_template_kwargs": {"thinking": false}`. The reasoning budget is
`"chat_template_kwargs": {"reasoning_effort": ...}`: `low` / `high` / `max` or 1–100, default
`high`. The plugin sets the budgets of the model card (50 / 75 / 100); vLLM 0.30's own
encoder uses 25 / 50 / 100. Tools follow the OpenAI API, including `tool_choice`
`required` and a named function.

The prompt plus output must fit in `--max-model-len`, and with thinking on the reasoning
counts as output. The model supports up to 1M tokens (YaRN ×16 over a 64k training window);
128k is the validated range.

## What the plugin does

vLLM 0.30's built-in V4.1 is older than the model code this plugin carries, and its ROCm
path needs aiter or TileLang kernels that do not run correctly on gfx90a (LAIF's image has
no aiter). The plugin:

- **loads upstream's V4.1 model code** (`lumi_dsv41/vendor`) into 0.30;
- **adds the missing gfx90a kernels** in Triton: sparse-attention decode, indexer logits,
  mHC and the query RoPE;
- **speeds up the dense layers and communication:** block-FP8 dense layers as bf16 GEMMs
  (no FP8 units on gfx90a), a coherent custom all-reduce, tuned MoE tiles;
- **fixes two upstream gfx90a bugs** (decode inverse RoPE, the tiled indexer-cache read)
  and guards the MoE router against NaN padding rows;
- **trims 0.30's start-up and memory:** one OpenMP thread while loading (0.30's default of
  14 makes weight loading from Lustre 5.6× slower), the drafter reads only its 3 of the 48
  checkpoint shards, and no decode workspace for aiter's kernel, which gfx90a does not run
  (6 GiB a GCD at 131k; dropping it nearly doubles the KV cache);
- **enables** prefix caching without replay, the DSpark drafter and the balanced expert
  placement;
- **serves images** with `DSV41_VISION=1` (set by `VISION=1`): upstream's vision-language
  wrapper around the plugin's language model, the ViT on LAIF's gfx90a `flash_attn`, and
  the image routing bias of the MoE router.

The wheel can also be installed with `pip install --no-deps` into any environment with
LAIF's vLLM 0.30.0. It must go into a real site-packages directory, where
`lumi_dsv41.pth` starts the plugin with Python. LAIF's image is read-only, hence the
derived image.

## Limitations

- One node; validated to 128k context.
- Images only with `VISION=1`; at most 8 a prompt, 1024 tokens each.
- gfx90a (MI250X) with this container only.
- DSpark is the only speculative method.

Development history, measurements and tests: branch `exp/deepseek-v41-gfx90a`.
