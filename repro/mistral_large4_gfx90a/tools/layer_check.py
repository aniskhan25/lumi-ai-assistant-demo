"""Per-sublayer numerics of the served model against plain torch, with the real weights.

GSM8K at 25 % with coherent text (job 24233281) means something computes wrong without
breaking decode-vs-prefill agreement. This runs vLLM (lumi_ml4, TP1, eager) on the first
N_LAYERS layers of the Quark checkpoint (dense layer 0, MoE, a NoPE layer), records each
self_attn and mlp input and output on one prompt, then recomputes each sublayer from the
raw safetensors in fp32: FP8 blocks dequantised with their scales, MXFP4 experts from
their nibbles and e8m0 scales, dense causal MLA (top-k 2048 > prompt, so sparse = dense),
SSMax, YaRN + LeRoPE interleaved rope, softmax top-4 routing with renormalisation.

    python tools/layer_check.py make  <ckpt> <out dir>       # truncated checkpoint (symlinks)
    python tools/layer_check.py capture <out dir> <file.pt>  # vLLM, one GCD
    python tools/layer_check.py ref <ckpt> <file.pt>         # reference + relative errors
"""

import json
import math
import os
import re
import sys

import torch

N_LAYERS = int(os.environ.get("LC_LAYERS", "4"))  # make: truncation depth
PROMPT = ("Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning "
          "and bakes muffins for her friends every day with four. She sells the remainder "
          "at the farmers' market daily for $2 per fresh duck egg. How much in dollars does "
          "she make every day at the farmers' market? Let's think step by step.")


# ------------------------------------------------------------------------- make


def make(ckpt: str, out: str) -> None:
    os.makedirs(out, exist_ok=True)
    p = json.load(open(f"{ckpt}/params.json"))
    p["n_layers"] = N_LAYERS
    p["kv_sharing"]["source_layers_str"] = ",".join(
        p["kv_sharing"]["source_layers_str"].split(",")[:N_LAYERS])
    p["dsa"]["sharing"] = ",".join(p["dsa"]["sharing"].split(",")[:N_LAYERS])
    p.pop("mtp", None)
    json.dump(p, open(f"{out}/params.json", "w"), indent=1)
    index = json.load(open(f"{ckpt}/consolidated.safetensors.index.json"))["weight_map"]
    shards = set()
    for name, shard in index.items():
        m = re.match(r"layers\.(\d+)\.", name)
        if (m and int(m.group(1)) < N_LAYERS) or (not m and not name.startswith(
                ("vision_", "patch_merger", "pre_mm", "mtp_"))):
            shards.add(shard)
    for f in sorted(shards) + ["tekken.json"]:
        dst = f"{out}/{f}"
        if not os.path.lexists(dst):
            os.symlink(f"{ckpt}/{f}", dst)
    print("shards:", sorted(shards))


# ---------------------------------------------------------------------- capture


def arm(model):
    model._lumi_cap = {}
    for i, layer in enumerate(model.model.layers):
        for part in ("self_attn", "mlp"):
            def hook(mod, args, kwargs, output, key=f"{i}.{part}"):
                if key in model._lumi_cap:
                    return
                a = list(args) + list(kwargs.values())
                model._lumi_cap[key] = {
                    "args": [t.detach().float().cpu() if isinstance(t, torch.Tensor)
                             else None for t in a],
                    "out": output.detach().float().cpu()}
            getattr(layer, part).register_forward_hook(hook, with_kwargs=True)
    return True


def captures(model):
    return model._lumi_cap



def capture(model_dir: str, out: str) -> None:
    tp = int(os.environ.get("LC_TP", "1"))  # >1: TP + EP, as served; rank 0's capture
    if tp == 1:
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # model in this process
    else:
        os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")  # hooks to workers
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_dir, tokenizer_mode="mistral", config_format="mistral",
              load_format="mistral", dtype="bfloat16", tensor_parallel_size=tp,
              enable_expert_parallel=tp > 1,
              max_model_len=4096, max_num_seqs=4, max_num_batched_tokens=4096,
              gpu_memory_utilization=0.85, moe_backend="triton_unfused", enforce_eager=True,
              enable_prefix_caching=False)
    ids = llm.get_tokenizer().encode(PROMPT)

    import tools.layer_check as lc  # importable in workers: pickled by reference

    llm.apply_model(lc.arm)
    res = llm.generate([{"prompt_token_ids": ids}],
                       SamplingParams(max_tokens=8, temperature=0.0))
    caps = llm.apply_model(lc.captures)[0]
    torch.save({"ids": ids, "caps": caps, "gen": list(res[0].outputs[0].token_ids)}, out)
    print("captured", sorted(caps), "prompt", len(ids), "gen", repr(res[0].outputs[0].text))


# -------------------------------------------------------------------------- ref


class Ckpt:
    def __init__(self, path):
        from safetensors import safe_open

        self.path = path
        self.index = json.load(open(f"{path}/consolidated.safetensors.index.json"))["weight_map"]
        self.files = {}
        self.open = safe_open

    def __call__(self, name, dev="cuda"):
        f = self.index[name]
        if f not in self.files:
            self.files[f] = self.open(f"{self.path}/{f}", "pt")
        return self.files[f].get_tensor(name).to(dev)

    def has(self, name):
        return name in self.index

    def linear(self, prefix):
        """fp32 weight [out, in]: bf16, FP8 [128, 128] blocks or MXFP4 group-32."""
        w = self(f"{prefix}.weight")
        if w.dtype == torch.float8_e4m3fn:
            s = self(f"{prefix}.weight_scale").float()
            s = s.repeat_interleave(128, 0).repeat_interleave(128, 1)
            return w.float() * s[: w.shape[0], : w.shape[1]]
        if w.dtype == torch.uint8:
            lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6],
                               device=w.device)
            v = torch.stack([lut[(w & 15).long()], lut[(w >> 4).long()]], -1)
            v = v.reshape(w.shape[0], -1)
            s = torch.pow(2.0, self(f"{prefix}.weight_scale").float() - 127)
            return v * s.repeat_interleave(32, 1)
        return w.float()


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_cache(p, alpha, n):
    """Interleaved YaRN (no magnitude scale) with LeRoPE, as upstream's MistralRotaryEmbedding."""
    from vllm.model_executor.layers.rotary_embedding.common import (
        yarn_find_correction_range, yarn_linear_ramp_mask)

    d, base, y = p["qk_rope_head_dim"], p["rope_theta"], p["yarn"]
    pos_freqs = base ** (torch.arange(0, d, 2, dtype=torch.float) / d)
    extra = 1.0 / pos_freqs * torch.exp(alpha.float().cpu())
    inter = 1.0 / (y["factor"] * pos_freqs) * torch.exp(alpha.float().cpu())
    low, high = yarn_find_correction_range(y["beta"], y["alpha"], d, base,
                                           y["original_max_position_embeddings"])
    mask = 1 - yarn_linear_ramp_mask(low, high, d // 2, dtype=torch.float)
    inv = inter * (1 - mask) + extra * mask
    f = torch.arange(n, dtype=torch.float)[:, None] * inv[None]
    return f.cos().cuda(), f.sin().cuda()


def rot(x, cos, sin):
    """GPT-J (interleaved pairs) rotation of x [T, H, d] at cos/sin [T, d/2]."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[:, None], sin[:, None]
    return torch.stack([x1 * c - x2 * s, x2 * c + x1 * s], -1).flatten(-2)


def ref_attn(ck, p, i, x, cos, sin):
    pre = f"layers.{i}.attention"
    nope_layer = p["nope"].split(",")[i % len(p["nope"].split(","))] == "nope"
    T, H, dr, dv = x.shape[0], p["n_heads"], p["qk_rope_head_dim"], p["v_head_dim"]
    dqk = p["qk_nope_head_dim"] + dr
    dn = dqk if nope_layer else p["qk_nope_head_dim"]
    q = (x @ ck.linear(f"{pre}.wq").T).view(T, H, dqk)
    kv = x @ ck.linear(f"{pre}.wkv_a_with_mqa").T
    c = rms(kv[:, :512], ck(f"{pre}.kv_a_norm.weight").float(), p["norm_eps"])
    wkv_b = ck.linear(f"{pre}.wkv_b").view(H, dn + dv, 512)
    k_nope = torch.einsum("tc,hdc->thd", c, wkv_b[:, :dn])
    v = torch.einsum("tc,hdc->thd", c, wkv_b[:, dn:])
    if nope_layer:
        k = k_nope
    else:
        q = torch.cat([q[..., :dn], rot(q[..., dn:], cos, sin)], -1)
        k_pe = rot(kv[:, None, 512:], cos, sin).expand(T, H, dr)
        k = torch.cat([k_nope, k_pe], -1)
    if p.get("ssmax_scaling"):
        lp = torch.log(torch.arange(T, device=x.device, dtype=torch.float) + 1)
        s = ck(f"{pre}.ssmax_scaling.s").float()
        b = ck(f"{pre}.ssmax_scaling.b").float()
        q = q * (lp[:, None] * s[None] + b[None])[..., None]
    scores = torch.einsum("thd,shd->hts", q, k) * dqk ** -0.5
    scores = scores.masked_fill(torch.ones(T, T, device=x.device).triu(1).bool(), -1e30)
    o = torch.einsum("hts,shd->thd", scores.softmax(-1), v).reshape(T, H * dv)
    return o @ ck.linear(f"{pre}.wo").T


def ref_mlp(ck, p, i, x):
    if i < p["moe"]["first_k_dense_replace"]:
        pre = f"layers.{i}.feed_forward"
        return (torch.nn.functional.silu(x @ ck.linear(f"{pre}.w1").T)
                * (x @ ck.linear(f"{pre}.w3").T)) @ ck.linear(f"{pre}.w2").T
    m = p["moe"]
    logits = x @ ck(f"layers.{i}.gate.weight").float().T
    w, idx = logits.softmax(-1).topk(m["num_experts_per_tok"], -1)
    w = w / w.sum(-1, keepdim=True) * m["routed_scale"]
    out = torch.zeros_like(x)
    for e in idx.unique().tolist():
        rows, slot = (idx == e).nonzero(as_tuple=True)
        pre = f"layers.{i}.experts.{e}"
        xe = x[rows]
        ye = (torch.nn.functional.silu(xe @ ck.linear(f"{pre}.w1").T)
              * (xe @ ck.linear(f"{pre}.w3").T)) @ ck.linear(f"{pre}.w2").T
        out.index_add_(0, rows, ye * w[rows, slot][:, None])
    pre = f"layers.{i}.shared_experts"
    shared = (torch.nn.functional.silu(x @ ck.linear(f"{pre}.w1").T)
              * (x @ ck.linear(f"{pre}.w3").T)) @ ck.linear(f"{pre}.w2").T
    return out + shared


def ref(ckpt: str, cap_file: str) -> None:
    d = torch.load(cap_file)
    caps, T = d["caps"], len(d["ids"])
    ck = Ckpt(ckpt)
    p = json.load(open(f"{ckpt}/params.json"))
    cos, sin = rope_cache(p, ck("lerope.alpha", "cpu"), T)

    def err(a, b):
        return (a - b).norm().item() / max(b.norm().item(), 1e-30)

    print(f"prompt {T} tokens; vLLM generated ids {d['gen']}")
    for i in range(N_LAYERS):
        a = caps[f"{i}.self_attn"]
        pos = a["args"][0].cuda().long()
        assert torch.equal(pos[:T].cpu(), torch.arange(T)), pos[:8]
        x = a["args"][1].cuda()[:T]
        r = ref_attn(ck, p, i, x, cos, sin)
        o = a["out"].cuda()[:T]
        cos_ = torch.nn.functional.cosine_similarity(o, r, dim=-1)
        print(f"layer {i} attn: rel err {err(o, r):.4f}  per-token cos min {cos_.min():.4f} "
              f"mean {cos_.mean():.4f}  |ref| {r.norm():.2f} |vllm| {o.norm():.2f}")
        m = caps[f"{i}.mlp"]
        x = m["args"][0].cuda()[:T]
        r = ref_mlp(ck, p, i, x)
        o = m["out"].cuda()[:T]
        cos_ = torch.nn.functional.cosine_similarity(o, r, dim=-1)
        print(f"layer {i} mlp : rel err {err(o, r):.4f}  per-token cos min {cos_.min():.4f} "
              f"mean {cos_.mean():.4f}  |ref| {r.norm():.2f} |vllm| {o.norm():.2f}")


if __name__ == "__main__":
    {"make": make, "capture": capture, "ref": ref}[sys.argv[1]](*sys.argv[2:])
