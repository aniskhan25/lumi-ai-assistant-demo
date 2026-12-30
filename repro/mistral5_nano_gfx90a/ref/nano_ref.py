"""Pure-torch reference of Mistral 5 Nano (ML5 architecture), language model only.

Written from the fork's model code (mistral/Mistral5-NemoChonk-Preview @ 16916ca,
vllm/models/mistral/mistral_large5/nvidia/) without vLLM: plain loops and dense masks,
one full-sequence forward without a cache. It is the ground truth that the plugin is
checked against, sublayer by sublayer (tools/layer_check.py), and it checks itself on the
real checkpoint by generating text (this file's __main__).

    python nano_ref.py <checkpoint> [--devices 4] [--prompt ...] [--tokens 48]

Semantics (fork file in brackets):
- 72 sublayers from `hybrid_layer_pattern`: a mixer (M = GDP, * = sparse MQA) and at most
  one FFN (- = dense, E = MoE) form a block [common/layer_pattern.py]. Checkpoint names use
  the sublayer index, except that a MoE's weights sit under its mixer's index.
- Wide residual: 3 streams start as copies of the embedding. A read is
  sum_s sigmoid(read_logit_s) x_s then RMSNorm; a write is
  x_s <- x_s (1 - max_forget sigmoid(-retention_logit_s)) + 2 sigmoid(write_logit_s) u
  [wide_residual.py, torch path].
- Block: read the mixer input (and, for a MoE block, the shortcut input) from the streams;
  run the mixer; write it; read the FFN input; run the FFN; write it [model.py].
- GDP: q/k/v and gate from one input; causal depthwise conv (kernel 4) + SiLU on q, k, v;
  per token: S *= exp(g), then 3 delta-rule updates S += b_j (v_j - S k_j) k_j^T with
  L2-normalised k, then o = S q * 128^-0.5 with L2-normalised q;
  g = -exp(A_log) softplus(decay + dt_bias), b = sigmoid(beta); out =
  o_proj(RMSNorm_per_head(o * silu(gate))) [gdp.py, gated_delta_net_prefill].
- Sparse MQA: 16 q heads x 256, one K and one V head, no RoPE, scale 256^-0.5, attending to
  the indexer's top-2048 earlier positions [sparse_mqa.py].
- Indexer: q = wq_b(LayerNorm(x)) (4 x 128), k = LayerNorm(wk(x)),
  w = weights_proj(x) / sqrt(128 * 4), score[t, s] = sum_h w[t, h] relu(q[t, h] . k[s])
  [indexer.py, bf16 path; upstream SparseAttnIndexer].
- MoE: routes on the shortcut read: p = sigmoid(gate(x) in fp32), top-10 of p + bias,
  weights p / sum * 3.16; experts (MXFP4) run in a 768-wide latent:
  up(RMSNorm(sum_e w_e W2_e relu2c(W1_e down(x)))) + shared(ffn input), where
  relu2c(x) = relu(bf16(16 tanh(x / 16)))^2 [moe.py].
"""

import argparse
import json
import math
import pathlib
import time

import torch
import torch.nn.functional as F

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def parse_pattern(pattern):
    """[(mixer_sublayer, mixer_kind, ffn_sublayer or None, ffn_kind or None)]."""
    blocks = []
    for i, c in enumerate(pattern):
        if c in "M*":
            blocks.append([i, c, None, None])
        elif c in "-E" and blocks and blocks[-1][2] is None:
            blocks[-1][2], blocks[-1][3] = i, c
        else:
            raise ValueError(f"bad pattern symbol {c!r} at {i}")
    return [tuple(b) for b in blocks]


class Weights:
    """Lazy tensors of a consolidated Mistral checkpoint, each on its sublayer's device."""

    def __init__(self, root, device_of=None):
        from safetensors import safe_open

        root = pathlib.Path(root)
        index = json.loads((root / "consolidated.safetensors.index.json").read_text())
        self.files = {f: safe_open(str(root / f), "pt") for f in set(index["weight_map"].values())}
        self.where = index["weight_map"]
        self.device_of = device_of or (lambda name: "cuda:0")
        self.cache = {}

    def __contains__(self, name):
        return name in self.where

    def __call__(self, name, keep=True):
        if name in self.cache:
            return self.cache[name]
        t = self.files[self.where[name]].get_tensor(name).to(self.device_of(name))
        if keep:
            self.cache[name] = t
        return t


def rms_norm(x, w, eps):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return y.to(x.dtype) * w


def layer_norm(x, w, b, eps):
    return F.layer_norm(x.float(), (x.shape[-1],), w.float(), b.float(), eps).to(x.dtype)


def linear(x, w):
    return x @ w.t()


def clamped_relu2(x, scale):
    c = (scale * torch.tanh(x.float() / scale)).to(x.dtype)
    return torch.relu(c).square()


def l2norm(x, eps=1e-6):
    return x / torch.sqrt(x.pow(2).sum(-1, keepdim=True) + eps)


def dequant_mxfp4(packed, scale, dtype=torch.bfloat16):
    lut = torch.tensor(E2M1, dtype=torch.float32, device=packed.device)
    raw = packed.view(torch.uint8)
    vals = torch.stack((lut[(raw & 0xF).long()], lut[(raw >> 4).long()]), -1)
    vals = vals.view(*scale.shape, 32) * scale.view(torch.float8_e8m0fnu).float().unsqueeze(-1)
    return vals.view(*raw.shape[:-1], -1).to(dtype)


class Nano:
    def __init__(self, ckpt, devices=1, num_blocks=None):
        self.p = json.loads((pathlib.Path(ckpt) / "params.json").read_text())
        p = self.p
        self.blocks = parse_pattern(p["hybrid_layer_pattern"])
        if num_blocks is not None:
            self.blocks = self.blocks[:num_blocks]
        self.eps = p["norm_eps"]
        self.max_forget = p["residual"]["wide_residual"]["retention"]["max_forget"]
        # Blocks spread over the devices by weight bytes (MoE blocks are the heavy ones).
        cost = [6 if b[3] == "E" else 1 for b in self.blocks]
        total, acc, dev_of_sub = sum(cost), 0, {}
        for b, c in zip(self.blocks, cost):
            dev = min(devices - 1, int(acc / total * devices))
            for s in (b[0], b[2]):
                if s is not None:
                    dev_of_sub[s] = f"cuda:{dev}"
            acc += c
        self.last_dev = f"cuda:{devices - 1}"

        def device_of(name):
            if name.startswith("layers."):
                return dev_of_sub[int(name.split(".")[1])]
            if name.startswith("tok_embeddings"):
                return "cuda:0"
            return self.last_dev

        self.w = Weights(ckpt, device_of)

    # -- wide residual ------------------------------------------------------------
    def read(self, streams, logit_name, norm_name):
        f = torch.sigmoid(self.w(logit_name).float())
        mix = torch.einsum("s,tsh->th", f, streams.float()).to(streams.dtype)
        return rms_norm(mix, self.w(norm_name), self.eps)

    def write(self, streams, update, prefix):
        wr = 2 * torch.sigmoid(self.w(f"{prefix}.write_logit").float())
        ret = 1 - self.max_forget * torch.sigmoid(-self.w(f"{prefix}.discount.retention_logit").float())
        new = streams.float() * ret[None, :, None] + update.float()[:, None, :] * wr[None, :, None]
        return new.to(streams.dtype)

    # -- mixers -------------------------------------------------------------------
    def gdp(self, x, i):
        g = self.p["gdp"]
        H, dk, dv, nh = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"]
        a = f"layers.{i}.attention"
        T = x.shape[0]
        q, k, v = (linear(x, self.w(f"{a}.w{n}.weight")) for n in "qkv")
        gate = linear(x, self.w(f"{a}.wo_gate.weight"))

        def conv(z, name):  # causal depthwise, weight [C, 4], last tap = current token
            wc = self.w(f"{a}.{name}.weight").float()
            zp = F.pad(z.float().t(), (wc.shape[1] - 1, 0))
            return F.silu(F.conv1d(zp[None], wc[:, None, :], groups=wc.shape[0])[0].t()).to(z.dtype)

        q, k, v = conv(q, "q_conv1d"), conv(k, "k_conv1d"), conv(v, "v_conv1d")
        q = l2norm(q.float().view(T, H, dk))
        k = l2norm(k.float().view(T, H, nh, dk))
        v = v.float().view(T, H, nh, dv)
        decay = linear(x, self.w(f"{a}.w_decay.weight")).float()
        beta = torch.sigmoid(linear(x, self.w(f"{a}.w_beta.weight")).float()).view(T, H, nh)
        A_log, dt_bias = self.w(f"{a}.decay.A_log").float(), self.w(f"{a}.decay.dt_bias").float()
        gl = -A_log.exp() * F.softplus(decay + dt_bias)  # [T, H]
        S = torch.zeros(H, dv, dk, dtype=torch.float32, device=x.device)
        out = torch.empty(T, H, dv, dtype=torch.float32, device=x.device)
        scale = dk ** -0.5
        for t in range(T):
            S = S * gl[t].exp()[:, None, None]
            for j in range(nh):
                kj = k[t, :, j]  # [H, dk]
                pred = torch.einsum("hvk,hk->hv", S, kj)
                S = S + beta[t, :, j, None, None] * torch.einsum("hv,hk->hvk", v[t, :, j] - pred, kj)
            out[t] = torch.einsum("hvk,hk->hv", S, q[t]) * scale
        o = out * F.silu(gate.float().view(T, H, dv))
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + self.eps)
        o = (o * self.w(f"{a}.o_norm.weight").float().view(H, dv)).to(x.dtype).view(T, H * dv)
        return linear(o, self.w(f"{a}.wo.weight"))

    def indexer_topk(self, x, i):
        d = self.p["dsa"]
        a = f"layers.{i}.attention.indexer"
        T, nh, hd, eps = x.shape[0], d["n_heads"], d["head_dim"], d["norm_eps"]
        q = linear(layer_norm(x, self.w(f"{a}.q_input_norm.weight"), self.w(f"{a}.q_input_norm.bias"), eps),
                   self.w(f"{a}.wq_b.weight")).float().view(T, nh, hd)
        k = layer_norm(linear(x, self.w(f"{a}.wk.weight")), self.w(f"{a}.k_norm.weight"),
                       self.w(f"{a}.k_norm.bias"), eps).float()
        wts = linear(x, self.w(f"{a}.weights_proj.weight")).float() * (hd ** -0.5 * nh ** -0.5)
        score = torch.einsum("th,ths->ts", wts, torch.relu(torch.einsum("thd,sd->ths", q, k)))
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        score = score.masked_fill(~causal, float("-inf"))
        keep = torch.zeros(T, T, dtype=torch.bool, device=x.device)
        top = min(d["topk"], T)
        keep.scatter_(1, score.topk(top, dim=-1).indices, True)
        return keep & causal

    def mqa(self, x, i):
        a = f"layers.{i}.attention"
        nq, hd = self.p["n_heads"], self.p["head_dim"]
        T = x.shape[0]
        q = linear(x, self.w(f"{a}.wq.weight")).float().view(T, nq, hd)
        k = linear(x, self.w(f"{a}.wk.weight")).float()
        v = linear(x, self.w(f"{a}.wv.weight")).float()
        keep = self.indexer_topk(x, i)
        s = torch.einsum("thd,sd->hts", q, k) * hd ** -0.5
        s = s.masked_fill(~keep[None], float("-inf"))
        o = torch.einsum("hts,sd->thd", s.softmax(-1), v).reshape(T, nq * hd).to(x.dtype)
        return linear(o, self.w(f"{a}.wo.weight"))

    # -- FFNs ---------------------------------------------------------------------
    def dense(self, x, prefix):
        c = self.p["squared_relu_tanh_clamp_scale"]
        return linear(clamped_relu2(linear(x, self.w(f"{prefix}.w1.weight")), c), self.w(f"{prefix}.w2.weight"))

    def moe(self, x_ffn, x_short, i):
        m, c = self.p["moe"], self.p["squared_relu_tanh_clamp_scale"]
        L = f"layers.{i}"
        logits = x_short.float() @ self.w(f"{L}.gate.weight").float().t()
        scores = torch.sigmoid(logits)
        keys = scores + self.w(f"{L}.router_biases").float()
        ids = keys.topk(m["num_experts_per_tok"], dim=-1).indices
        wts = scores.gather(1, ids)
        wts = wts / wts.sum(-1, keepdim=True) * m["routed_scale"]
        z = linear(x_short, self.w(f"{L}.routed_expert_down_proj.weight"))  # [T, 768]
        acc = torch.zeros(z.shape, dtype=torch.float32, device=z.device)
        for e in ids.unique().tolist():
            rows, slot = (ids == e).nonzero(as_tuple=True)
            E = f"{L}.experts.{e}"
            w1 = dequant_mxfp4(self.w(f"{E}.w1.weight"), self.w(f"{E}.w1.weight_scale"))
            w2 = dequant_mxfp4(self.w(f"{E}.w2.weight"), self.w(f"{E}.w2.weight_scale"))
            h = linear(clamped_relu2(linear(z[rows], w1), c), w2)
            acc.index_add_(0, rows, h.float() * wts[rows, slot, None])
        routed = linear(rms_norm(acc.to(z.dtype), self.w(f"{L}.routed_expert_norm.weight"), self.eps),
                        self.w(f"{L}.routed_expert_up_proj.weight"))
        return routed + self.dense(x_ffn, f"{L}.shared_experts")

    # -- trunk --------------------------------------------------------------------
    def block(self, streams, b, trace=None):
        im, mk, iff, fk = b
        # The checkpoint stores a MoE's weights under its mixer's sublayer index, a dense
        # FFN's under its own.
        if fk == "E":
            iff = im
        dev = self.w.device_of(f"layers.{im}.x")
        streams = streams.to(dev)
        xm = self.read(streams, f"layers.{im}.attention_connection.reader.read_logit",
                       f"layers.{im}.attention_norm.weight")
        xs = None
        if fk == "E":
            xs = self.read(streams, f"layers.{iff}.shortcut_moe_reader.read_logit",
                           f"layers.{iff}.shortcut_moe_pre_norm.weight")
        out = self.gdp(xm, im) if mk == "M" else self.mqa(xm, im)
        if trace is not None:
            trace[f"mixer{im}"] = out
        streams = self.write(streams, out, f"layers.{im}.attention_connection.writer")
        if iff is not None:
            xf = self.read(streams, f"layers.{iff}.ffn_connection.reader.read_logit",
                           f"layers.{iff}.ffn_norm.weight")
            upd = self.dense(xf, f"layers.{iff}.ffn.ffn") if fk == "-" else self.moe(xf, xs, iff)
            if trace is not None:
                trace[f"ffn{iff}"] = upd
            streams = self.write(streams, upd, f"layers.{iff}.ffn_connection.writer")
        return streams

    @torch.no_grad()
    def forward(self, ids, trace=None):
        x = self.w("tok_embeddings.weight")[ids.to("cuda:0")]
        streams = x[:, None, :].repeat(1, self.p["residual"]["wide_residual"]["num_residuals"], 1)
        for b in self.blocks:
            streams = self.block(streams, b, trace)
        streams = streams.to(self.last_dev)
        f = torch.sigmoid(self.w("wide_residual_readout.read_logit").float())
        h = torch.einsum("s,tsh->th", f, streams.float()).to(streams.dtype)
        h = rms_norm(h, self.w("norm.weight"), self.eps)
        return h.float() @ self.w("output.weight").float().t()  # fp32 logits


def encode(tekken, prompt, chat, effort):
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tok = MistralTokenizer.from_file(str(tekken))
    if chat:
        ids = tok.encode_chat_completion(
            ChatCompletionRequest(messages=[UserMessage(content=prompt)], reasoning_effort=effort)).tokens
    else:
        ids = tok.instruct_tokenizer.tokenizer.encode(prompt, bos=True, eos=False)
    return tok, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--devices", type=int, default=torch.cuda.device_count())
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--ids", help="comma-separated prompt token ids (instead of --prompt)")
    ap.add_argument("--repeat", type=int, default=1, help="repeat the prompt ids n times")
    ap.add_argument("--dump", help="write prompt ids, greedy ids and top-20 logprobs (JSON)")
    a = ap.parse_args()
    t0 = time.time()
    model = Nano(a.ckpt, a.devices)
    tok, ids = encode(pathlib.Path(a.ckpt) / "tekken.json", a.prompt, a.chat, a.effort)
    if a.ids:
        ids = [int(i) for i in a.ids.split(",")]
    ids = ids[:1] + ids[1:] * a.repeat  # keep a single BOS
    steps = []
    print(f"prompt {len(ids)} tokens, {a.devices} devices", flush=True)
    out = []
    for step in range(a.tokens):
        logits = model.forward(torch.tensor(ids + out))
        if step == 0:
            lp = logits[-1].log_softmax(-1)
            top = lp.topk(5)
            print("first-token top5:", [(tok.decode([int(i)]), round(float(v), 3))
                                        for v, i in zip(top.values, top.indices)],
                  f"({time.time() - t0:.0f} s incl. load)", flush=True)
        nxt = int(logits[-1].argmax())
        top = logits[-1].log_softmax(-1).topk(20)
        steps.append([[int(i), float(v)] for v, i in zip(top.values, top.indices)])
        out.append(nxt)
        if nxt == tok.instruct_tokenizer.tokenizer.eos_id:
            break
    print("GENERATED:", repr(tok.decode(out, special_token_policy="keep")))
    if a.dump:
        pathlib.Path(a.dump).write_text(json.dumps({"prompt": ids, "greedy": out,
                                                    "top20": steps}))
    print(f"REF DONE {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
