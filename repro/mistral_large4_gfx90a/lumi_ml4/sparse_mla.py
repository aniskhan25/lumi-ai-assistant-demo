"""Sparse MLA (DeepSeek-V3.2 DSA) attention on gfx90a, for vLLM 0.26's ROCm backend.

0.26's ROCM_AITER_MLA_SPARSE backend runs absorbed MLA as MQA over the 576-wide latent
cache (512 latent + 64 RoPE dims, one KV head) for prefill and decode alike: per query
token, the indexer's top-k positions become a list of global cache slots
(paged_kv_indptr / paged_kv_indices), and aiter's mla_decode_fwd attends over them. Its
metadata builder also plans aiter's persistent split. aiter is not in LAIF's container
and supports gfx942/950 only, so this module keeps the backend's slot lists and replaces
the two aiter calls: the builder drops the persistent plan, and the impl calls
sparse_mla_fwd below. Heads go in 16-row tiles, one per program: 4 heads per GCD at
TP16 are masked in one tile (aiter pads them to 16); 64 heads at TP1 take four.

sparse_mla_fwd: per (token, split) program, BLOCK_N slots per step, K rows gathered once
as [BLOCK_N, 512] latent + [BLOCK_N, 64] RoPE (bf16 cache, or FP8 with a per-tensor scale
decoded in software: gfx90a has no FP8 conversion), scores = q_lat . k_lat + q_rope .
k_rope, online softmax in fp32, output = P . k_lat (V is the latent). Split partials
(max, sum, acc) are merged by a second kernel. Invalid slots (< 0) are skipped.
"""

import torch

from vllm.triton_utils import tl, triton

LATENT, ROPE = 512, 64
HEAD = LATENT + ROPE


@triton.jit
def _load_kv(cache_ptr, idx_ptr, pos, end, k_scale, rows, BLOCK_N: tl.constexpr,
             KV_FP8: tl.constexpr, IS_FNUZ: tl.constexpr):
    inside = pos < end
    slot = tl.load(idx_ptr + pos, mask=inside, other=-1)
    valid = inside & (slot >= 0) & (slot < rows)
    row = tl.where(valid, slot, 0).to(tl.int64) * 576
    dl = tl.arange(0, 512)
    dr = tl.arange(0, 64)
    if KV_FP8:
        xl = tl.load(cache_ptr + row[:, None] + dl[None, :], mask=valid[:, None], other=0)
        xr = tl.load(cache_ptr + row[:, None] + 512 + dr[None, :], mask=valid[:, None],
                     other=0)
        if IS_FNUZ:
            kl = xl.to(tl.float8e4b8, bitcast=True).to(tl.float32)
            kr = xr.to(tl.float8e4b8, bitcast=True).to(tl.float32)
        else:
            kl = xl.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            kr = xr.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        kl = (kl * k_scale).to(tl.bfloat16)
        kr = (kr * k_scale).to(tl.bfloat16)
    else:
        kl = tl.load(cache_ptr + row[:, None] + dl[None, :], mask=valid[:, None], other=0.0)
        kr = tl.load(cache_ptr + row[:, None] + 512 + dr[None, :], mask=valid[:, None],
                     other=0.0)
    # NaN in a never-written row must not reach P . V through a zero weight.
    kl = tl.where(valid[:, None] & (kl == kl), kl, 0.0)
    kr = tl.where(valid[:, None] & (kr == kr), kr, 0.0)
    return kl, kr, valid


@triton.jit
def _partial_kernel(q_ptr, cache_ptr, indptr_ptr, idx_ptr, pm_ptr, pl_ptr, pacc_ptr,
                    q_s0, q_s1, k_scale_ptr, rows, scale, num_heads, h_pad,
                    NUM_SPLITS: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_N: tl.constexpr,
                    KV_FP8: tl.constexpr, IS_FNUZ: tl.constexpr):
    t = tl.program_id(0)
    sp = tl.program_id(1)
    h = tl.program_id(2) * BLOCK_H + tl.arange(0, BLOCK_H)
    hmask = h < num_heads
    dl = tl.arange(0, 512)
    dr = tl.arange(0, 64)
    qrow = q_ptr + t * q_s0 + h[:, None] * q_s1
    ql = tl.load(qrow + dl[None, :], mask=hmask[:, None], other=0.0)
    qr = tl.load(qrow + 512 + dr[None, :], mask=hmask[:, None], other=0.0)
    k_scale = tl.load(k_scale_ptr).to(tl.float32) if KV_FP8 else 1.0

    start = tl.load(indptr_ptr + t)
    total = tl.load(indptr_ptr + t + 1) - start
    chunk = tl.cdiv(tl.cdiv(total, NUM_SPLITS), BLOCK_N) * BLOCK_N
    lo = sp * chunk
    hi = tl.minimum(lo + chunk, total)

    neg = -3.4028234663852886e38
    m_i = tl.full((BLOCK_H,), neg, tl.float32)
    l_i = tl.zeros((BLOCK_H,), tl.float32)
    acc = tl.zeros((BLOCK_H, 512), tl.float32)
    nn = tl.arange(0, BLOCK_N)
    for s in range(lo, hi, BLOCK_N):
        kl, kr, valid = _load_kv(cache_ptr, idx_ptr + start, s + nn, hi, k_scale, rows,
                                 BLOCK_N, KV_FP8, IS_FNUZ)
        sc = (tl.dot(ql, tl.trans(kl)) + tl.dot(qr, tl.trans(kr))) * scale
        ok = hmask[:, None] & valid[None, :]
        sc = tl.where(ok, sc, neg)
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.where(ok, tl.exp(sc - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kl)
        m_i = m_new

    base = (t * NUM_SPLITS + sp) * h_pad + h
    tl.store(pm_ptr + base, m_i)
    tl.store(pl_ptr + base, l_i)
    tl.store(pacc_ptr + base[:, None] * 512 + dl[None, :], acc)


@triton.jit
def _reduce_kernel(pm_ptr, pl_ptr, pacc_ptr, out_ptr, o_s0, o_s1, num_heads, h_pad,
                   NUM_SPLITS: tl.constexpr, BLOCK_H: tl.constexpr):
    t = tl.program_id(0)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    hmask = h < num_heads
    dl = tl.arange(0, 512)
    neg = -3.4028234663852886e38
    m = tl.full((BLOCK_H,), neg, tl.float32)
    for sp in range(NUM_SPLITS):
        m = tl.maximum(m, tl.load(pm_ptr + (t * NUM_SPLITS + sp) * h_pad + h))
    l_tot = tl.zeros((BLOCK_H,), tl.float32)
    acc = tl.zeros((BLOCK_H, 512), tl.float32)
    for sp in range(NUM_SPLITS):
        base = (t * NUM_SPLITS + sp) * h_pad + h
        w = tl.exp(tl.load(pm_ptr + base) - m)
        l_tot += tl.load(pl_ptr + base) * w
        acc += tl.load(pacc_ptr + base[:, None] * 512 + dl[None, :]) * w[:, None]
    # A token with no valid slot (padding) gets zeros rather than NaN.
    o = acc / tl.where(l_tot > 0, l_tot, 1.0)[:, None]
    tl.store(out_ptr + t * o_s0 + h[:, None] * o_s1 + dl[None, :], o.to(tl.bfloat16),
             mask=hmask[:, None])


def _num_splits(num_tokens: int, max_len: int, block_n: int) -> int:
    """Enough programs to fill the GPU (110 CUs per GCD) at decode; one at prefill."""
    if num_tokens >= 256:
        return 1
    want = triton.cdiv(220, max(1, num_tokens))
    return max(1, min(want, triton.cdiv(max_len, 4 * block_n), 16))


def sparse_mla_fwd(q: torch.Tensor, kv_cache: torch.Tensor, indptr: torch.Tensor,
                   indices: torch.Tensor, scale: float, out: torch.Tensor | None = None,
                   k_scale: torch.Tensor | None = None, max_len: int = 2048,
                   num_splits: int | None = None, block_n: int = 16) -> torch.Tensor:
    """q [T, H, 576] bf16; kv_cache [..., 576] bf16 or one-byte FP8 (with k_scale);
    indptr [T + 1] int32; indices int32 global slots. Returns [T, H, 512] bf16."""
    num_tokens, num_heads, dim = q.shape
    assert dim == HEAD and q.dtype == torch.bfloat16 and q.stride(-1) == 1
    cache = kv_cache.reshape(-1, HEAD)
    assert cache.is_contiguous()
    kv_fp8 = cache.element_size() == 1
    if kv_fp8:
        assert k_scale is not None
        is_fnuz = cache.dtype == torch.float8_e4m3fnuz
        cache = cache.view(torch.uint8)
    else:
        assert cache.dtype == torch.bfloat16, cache.dtype
        is_fnuz = False
    if out is None:
        out = torch.empty(num_tokens, num_heads, LATENT, dtype=q.dtype, device=q.device)
    if num_tokens == 0:
        return out
    block_h = 16
    head_blocks = triton.cdiv(num_heads, block_h)
    h_pad = head_blocks * block_h
    splits = num_splits or _num_splits(num_tokens * head_blocks, max_len, block_n)
    pm = torch.empty(num_tokens * splits * h_pad, dtype=torch.float32, device=q.device)
    pl = torch.empty_like(pm)
    pacc = torch.empty(num_tokens * splits * h_pad, LATENT, dtype=torch.float32,
                       device=q.device)
    ks = k_scale if kv_fp8 else pm  # unused pointer when not FP8
    _partial_kernel[(num_tokens, splits, head_blocks)](
        q, cache, indptr, indices, pm, pl, pacc, q.stride(0), q.stride(1), ks,
        cache.shape[0], scale, num_heads, h_pad, NUM_SPLITS=splits, BLOCK_H=block_h,
        BLOCK_N=block_n, KV_FP8=kv_fp8, IS_FNUZ=is_fnuz, num_warps=4, num_stages=1)
    _reduce_kernel[(num_tokens, head_blocks)](
        pm, pl, pacc, out, out.stride(0), out.stride(1), num_heads, h_pad, NUM_SPLITS=splits,
        BLOCK_H=block_h, num_warps=4)
    return out


def sparse_mla_ref(q, kv_cache, indptr, indices, scale, k_scale=None) -> torch.Tensor:
    """Reference: per token, softmax(q . K^T * scale) . K[:, :512] over valid slots."""
    cache = kv_cache.reshape(-1, HEAD)
    if cache.element_size() == 1:
        cache = cache.float() * k_scale.float()
    cache = cache.float()
    out = torch.zeros(q.shape[0], q.shape[1], LATENT, dtype=torch.float32, device=q.device)
    for t in range(q.shape[0]):
        sl = indices[indptr[t]:indptr[t + 1]].long()
        sl = sl[(sl >= 0) & (sl < cache.shape[0])]
        if sl.numel() == 0:
            continue
        k = cache[sl]
        s = (q[t].float() @ k.T) * scale
        out[t] = torch.softmax(s, -1) @ k[:, :LATENT]
    return out.to(q.dtype)


# --------------------------------------------------------------- the backend


def install() -> None:
    """Point 0.26's ROCM_AITER_MLA_SPARSE backend at aiter-free builder and impl
    subclasses (the platform always picks that backend for sparse MLA on ROCm)."""
    from vllm.v1.attention.backends.mla import rocm_aiter_mla_sparse as m

    if getattr(m.ROCMAiterMLASparseBackend, "_lumi_ml4", False):
        return
    builder_cls, impl_cls = _backend_classes(m)
    m.ROCMAiterMLASparseBackend.get_builder_cls = staticmethod(lambda: builder_cls)
    m.ROCMAiterMLASparseBackend.get_impl_cls = staticmethod(lambda: impl_cls)
    m.ROCMAiterMLASparseBackend._lumi_ml4 = True


def _backend_classes(m):
    import numpy as np

    from vllm.platforms import current_platform

    class Builder(m.ROCMAiterMLASparseMetadataBuilder):
        """0.26's builder without aiter's persistent-split plan."""

        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            m.AttentionMetadataBuilder.__init__(self, kv_cache_spec, layer_names,
                                                vllm_config, device)
            self.kv_cache_spec = kv_cache_spec
            self.model_config = vllm_config.model_config
            self.model_dtype = vllm_config.model_config.dtype
            self.device = device
            self.vllm_config = vllm_config
            n = vllm_config.scheduler_config.max_num_batched_tokens
            self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
            self.num_heads = self.model_config.get_num_attention_heads(
                vllm_config.parallel_config)
            self.mla_dims = m.get_mla_dims(self.model_config)
            self.topk_tokens = vllm_config.model_config.hf_config.index_topk
            self.req_id_per_token_buffer = torch.zeros(n, dtype=torch.int32, device=device)
            self.qo_indptr = torch.arange(0, n + 1, dtype=torch.int32, device=device)
            self.paged_kv_last_page_len = torch.ones(n, dtype=torch.int32, device=device)
            self.paged_kv_indices = torch.zeros(n * self.topk_tokens, dtype=torch.int32,
                                                device=device)
            self.paged_kv_indptr = torch.zeros(n + 1, dtype=torch.int32, device=device)
            self._prev_req_extent = 0
            self._prev_indices_extent = 0

        def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
            cm = common_attn_metadata
            num_tokens = cm.num_actual_tokens
            starts = np.asarray(cm.query_start_loc_cpu, dtype=np.int32)
            seg = np.diff(starts)
            req_id = np.repeat(np.arange(seg.shape[0], dtype=np.int32), seg)
            new_req, new_idx = int(req_id.shape[0]), num_tokens * self.topk_tokens
            if self._prev_req_extent > new_req:
                self.req_id_per_token_buffer[new_req:self._prev_req_extent].fill_(0)
            if self._prev_indices_extent > new_idx:
                self.paged_kv_indices[new_idx:self._prev_indices_extent].fill_(0)
            self._prev_req_extent, self._prev_indices_extent = new_req, new_idx
            self.req_id_per_token_buffer[:new_req].copy_(torch.from_numpy(req_id),
                                                         non_blocking=True)
            query_lens = cm.query_start_loc[1:] - cm.query_start_loc[:-1]
            sparse_seqlen = m.generate_sparse_seqlen_triton(
                query_lens, cm.seq_lens, cm.query_start_loc, self.topk_tokens,
                num_tokens, cm.max_query_len)
            torch.cumsum(sparse_seqlen, dim=0,
                         out=self.paged_kv_indptr[1:num_tokens + 1])
            self.paged_kv_indptr[num_tokens + 1:].fill_(self.paged_kv_indptr[num_tokens])
            md = m.ROCMAiterMLASparseMetadata(
                num_reqs=cm.num_reqs, max_query_len=cm.max_query_len,
                max_seq_len=cm.max_seq_len, num_actual_tokens=cm.num_actual_tokens,
                query_start_loc=cm.query_start_loc, slot_mapping=cm.slot_mapping,
                block_table=cm.block_table_tensor,
                req_id_per_token=self.req_id_per_token_buffer[:num_tokens],
                block_size=self.kv_cache_spec.block_size,
                attn_out_dtype=self.model_dtype, topk_tokens=self.topk_tokens,
                qo_indptr=self.qo_indptr[:num_tokens + 1],
                paged_kv_last_page_len=self.paged_kv_last_page_len[:num_tokens],
                paged_kv_indices=self.paged_kv_indices[:new_idx],
                paged_kv_indptr=self.paged_kv_indptr[:num_tokens + 1],
                work_meta_data=None, work_indptr=None, work_info_set=None,
                reduce_indptr=None, reduce_final_map=None, reduce_partial_map=None,
            )
            # 0.26's MLAAttention.forward_impl splits tokens into MQA (decode) and MHA
            # (prefill) by these counts. Sparse MLA has no MHA prefill path here: every
            # token, prefill included, goes through forward_mqa over its top-k.
            md.num_decodes, md.num_prefills = cm.num_reqs, 0
            md.num_decode_tokens = cm.num_actual_tokens
            return md

    class Impl(m.ROCMAiterMLASparseImpl):
        """0.26's impl with sparse_mla_fwd in place of aiter's mla_decode_fwd; the query
        stays bf16 and unpadded."""

        def record_logical_topk_ready(self) -> None:
            return None

        def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
            if isinstance(q, tuple):
                ql_nope, q_pe = q
                q = self.q_concat_buffer[: ql_nope.shape[0]]
                m.ops.concat_mla_q(ql_nope, q_pe, q)
            n = attn_metadata.num_actual_tokens
            assert self.topk_indices_buffer is not None
            m.triton_convert_req_index_to_global_index(
                attn_metadata.req_id_per_token, attn_metadata.block_table,
                self.topk_indices_buffer[:n], attn_metadata.paged_kv_indptr,
                attn_metadata.paged_kv_indices, BLOCK_SIZE=attn_metadata.block_size,
                NUM_TOPK_TOKENS=attn_metadata.topk_tokens)
            fp8 = self.kv_cache_dtype.startswith("fp8")
            cache = kv_c_and_k_pe_cache
            if fp8:
                cache = cache.view(current_platform.fp8_dtype())
            out = sparse_mla_fwd(
                q[:n], cache, attn_metadata.paged_kv_indptr,
                attn_metadata.paged_kv_indices, self.scale,
                k_scale=layer._k_scale if fp8 else None,
                max_len=attn_metadata.topk_tokens)
            return out, None

    return Builder, Impl
