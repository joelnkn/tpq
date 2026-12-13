"""Real compressed caches for TPQ, FSQ and TaSQ: the cache holds the packed codes and nothing else.

The rest of the repo simulates compression: each token's code is decoded straight back to 16-bit keys and
values, and those are what the cache stores (so quality is right but no memory is saved). Here:

  prefill   each layer computes the prompt's codes (fast paths in kvb_fast) and stores them. The decoded
            keys and values are used once by that layer's attention and then dropped.
  decode    each layer appends the new token's code, then rebuilds keys and values for every cached token
            from the stored codes, and attention runs on those.

What is stored per token per layer, and how it is rebuilt (Qwen3-0.6B at 16x):

  TPQ    256 bytes: one codeword index per group of 4 latents.
         index -> codeword (kernel) -> decoder matmul -> k_norm -> RoPE
  FSQ    256 bytes: 512 levels of 4 bits, two per byte.
         nibble -> level / 8 (kernel) -> decoder matmul -> k_norm -> RoPE
  TaSQ   258 bytes: 128 key indices + 128 value indices + one fp16 key scale.
         keys:   index -> codeword, un-permute, * scale / weight (one kernel) -> RoPE     (no matmul, no k_norm:
         values: index -> codeword (kernel)                                                TaSQ codes the model's
                                                                                           own normalised keys)

Two ways to use the codes:

  rebuild every step   (default) nothing dense is ever kept. Smallest memory, slow decode: the rebuild is
                       proportional to the cache and is repeated for every generated token.
  decode once          resume(cache) rebuilds every layer's keys and values one time into a dense buffer and
                       keeps it; decoding then runs at dense speed and each new token's code is still appended,
                       so park(cache) can drop the dense copy at any time and leave an up-to-date code cache.
                       Memory is dense while a context is active and 16x smaller while it is parked.
                       make_code_cache(..., keep_dense=True) starts a fresh prompt in the active state.

  pooled / streamed    make_code_cache(..., pool=True). Nothing dense is kept and nothing dense is assembled.
                       For a one-token decode step each layer (1) streams over the codes a chunk at a time,
                       rebuilds that chunk's keys and reduces them to attention scores straight away, then
                       (2) streams again and sums the cached *latents* (TPQ, FSQ) or value codewords (TaSQ)
                       with the attention weights, and decodes the pooled result once:
                           sum_t a_t (D_v z_t + b_v) = D_v (sum_t a_t z_t) + b_v
                       Values have no normalisation and no rotation, so this is exact algebra (it differs
                       from the dense path only by floating-point rounding). This is the "pool then decode"
                       value path of Transformer-FSQ. Keys still have to be rebuilt, because k_norm and
                       RoPE come after the decoder.

Assumes unpadded sequences (the token at index i has position i), which is what the benchmarks use.
Use: kvb_fast.accelerate(model)  [or accelerate_tasq];  cache = make_code_cache(model, capacity, batch);
     model(..., cache=cache).
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from . import kvb, kvb_fast

# Cached tokens handled per pass (dense rebuild / streamed attention), and launch settings for each kernel:
# (tokens or bytes per program, warps); the lookup also has a layout. Set from scripts/kvb_real_tune.py on an
# L40S (results/kvb/speed/real_tune_l40s.json); apply_tune(path) loads a tuning file over these defaults.
CHUNK = {"tpq": 4096, "fsq": 4096, "tasq": 8192}
CHUNK_STREAM = {"tpq": 16384, "fsq": 8192, "tasq": 65536}
TUNE = {"lookup": {"tpq": ("rows3", 1, 4), "tasq": ("rows3", 2, 4)}, "unpack": (1024, 4), "tasq_key": (32, 4),
        "score": (4, 1), "tasq_score": (32, 8), "fused_scores": True,
        # pooled values: (latents per program, tokens per iteration, tokens per program, warps); tasq has no first entry
        "pool": {"tpq": (64, 16, 256, 4), "fsq": (64, 8, 1024, 4), "tasq": (64, 1024, 4)}, "fused_pool": True,
        # TPQ / FSQ key path. "matmul": decoder multiply by torch, keys to memory, then the score kernel.
        # "dot": one kernel, the multiply done inside it (rows, latents per iteration, warps); nothing but scores
        # is written. A decoder with the per-frequency structure of kvb_struct.py always uses the "band" kernel
        # (rows per program, warps) unless band_scores is False.
        # dot_below: with fewer cached tokens than this (all sequences), "dot" is used anyway: it has the smaller
        # fixed cost (one launch per layer).
        "score_path": {"tpq": "matmul", "fsq": "dot"}, "dot": {"tpq": (128, 32, 8), "fsq": (64, 64, 4)},
        "dot_below": 2048, "band_scores": True, "band": (8, 4)}


def apply_tune(path: str):
    import json
    with open(path) as f:
        best = json.load(f).get("best", {})
    CHUNK.update(best.get("CHUNK", {}))
    CHUNK_STREAM.update(best.get("CHUNK_STREAM", {}))
    for k, v in best.get("TUNE", {}).items():
        if isinstance(v, dict):
            TUNE[k].update({kk: tuple(vv) if isinstance(vv, list) else vv for kk, vv in v.items()})
        else:
            TUNE[k] = tuple(v) if isinstance(v, list) else v


@triton.jit
def _lookup_kernel(idx_ptr, cb_ptr, q_ptr, N, M: tl.constexpr, C: tl.constexpr, DS: tl.constexpr,
                   BLOCK_N: tl.constexpr):
    """idx: (N, M) uint8 codes; cb: (M, C, DS); q: (N, M*DS) receives the codewords."""
    j = tl.program_id(1)
    n = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    mask = n < N
    code = tl.load(idx_ptr + n * M + j, mask=mask, other=0).to(tl.int32)
    src = (j * C + code) * DS
    dst = n * (M * DS) + j * DS
    for d in tl.static_range(DS):
        tl.store(q_ptr + dst + d, tl.load(cb_ptr + src + d).to(q_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _lookup_rows_kernel(idx_ptr, cb_ptr, q_ptr, N, M: tl.constexpr, C: tl.constexpr, DS: tl.constexpr,
                        BLOCK_N: tl.constexpr):
    """Same result as _lookup_kernel, but one program = BLOCK_N whole tokens (all M groups), so each program
    writes one contiguous stretch of the output instead of 4 numbers in each of many rows. M: a power of two."""
    n = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    j = tl.arange(0, M)
    mask = (n < N)[:, None] & (j[None, :] >= 0)
    code = tl.load(idx_ptr + n[:, None] * M + j[None, :], mask=mask, other=0).to(tl.int32)
    src = (j[None, :] * C + code) * DS
    dst = n[:, None] * (M * DS) + j[None, :] * DS
    for d in tl.static_range(DS):
        tl.store(q_ptr + dst + d, tl.load(cb_ptr + src + d).to(q_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _lookup_rows3_kernel(idx_ptr, cb_ptr, q_ptr, N, M: tl.constexpr, C: tl.constexpr, DS: tl.constexpr,
                         BLOCK_N: tl.constexpr):
    """_lookup_rows_kernel with the DS numbers of a codeword gathered and stored together (one 3-D load/store)."""
    n = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    j = tl.arange(0, M)
    d = tl.arange(0, DS)
    m2 = (n < N)[:, None] & (j[None, :] >= 0)
    m3 = m2[:, :, None] & (d[None, None, :] >= 0)
    code = tl.load(idx_ptr + n[:, None] * M + j[None, :], mask=m2, other=0).to(tl.int32)
    src = ((j[None, :] * C + code) * DS)[:, :, None] + d[None, None, :]
    dst = (n[:, None] * (M * DS) + j[None, :] * DS)[:, :, None] + d[None, None, :]
    tl.store(q_ptr + dst, tl.load(cb_ptr + src).to(q_ptr.dtype.element_ty), mask=m3)


@triton.jit
def _pool_tpq_kernel(idx_ptr, cb_ptr, w_ptr, out_ptr, NT,
                     B: tl.constexpr, M: tl.constexpr, C: tl.constexpr, DS: tl.constexpr, HQ: tl.constexpr,
                     ML: tl.constexpr, BT: tl.constexpr, TS: tl.constexpr):
    """Pooled latents straight from the codes: out[sp, b, q, l] = sum over a span of tokens of w[b, q, t] * z[t, b, l],
    where z is the codeword number the code stands for. No latent is written to memory.
    idx: (capacity, B, M) uint8 time-major. cb: (M, C, DS) fp32. w: (B, HQ, NT) fp32. out: (S, B, HQ, M*DS) fp32.
    One program = one sequence b, ML latents, tokens [sp*TS, (sp+1)*TS); the caller sums the S partial results."""
    b = tl.program_id(0)
    lat = tl.program_id(1) * ML + tl.arange(0, ML)
    sp = tl.program_id(2)
    j = lat // DS
    dd = lat % DS
    q = tl.arange(0, HQ)
    acc = tl.zeros((HQ, ML), tl.float32)
    for it in range(0, TS // BT):
        t = (sp * TS + it * BT + tl.arange(0, BT)).to(tl.int64)
        mt = t < NT
        code = tl.load(idx_ptr + (t[:, None] * B + b) * M + j[None, :], mask=mt[:, None] & (j[None, :] >= 0),
                       other=0).to(tl.int32)
        cw = tl.load(cb_ptr + (j[None, :] * C + code) * DS + dd[None, :]).to(tl.float32)         # (BT, ML)
        wq = tl.load(w_ptr + (b * HQ + q[:, None]) * NT + t[None, :], mask=(q[:, None] >= 0) & mt[None, :], other=0.0)
        acc += tl.sum(wq[:, :, None] * cw[None, :, :], axis=1)
    tl.store(out_ptr + ((sp * B + b) * HQ + q[:, None]) * (M * DS) + lat[None, :], acc)


@triton.jit
def _pool_fsq_kernel(p_ptr, w_ptr, out_ptr, NT,
                     B: tl.constexpr, NB: tl.constexpr, W: tl.constexpr, HALF_L: tl.constexpr, HQ: tl.constexpr,
                     ML: tl.constexpr, BT: tl.constexpr, TS: tl.constexpr,
                     BITS: tl.constexpr, PER: tl.constexpr, LMASK: tl.constexpr):
    """_pool_tpq_kernel for FSQ: the latent is (BITS-bit level - HALF_L) / W, read from the packed bytes
    (PER = 8 / BITS levels per byte, LMASK = 2^BITS - 1).
    p: (capacity, B, NB) uint8. out: (S, B, HQ, PER*NB) fp32."""
    b = tl.program_id(0)
    lat = tl.program_id(1) * ML + tl.arange(0, ML)
    sp = tl.program_id(2)
    byte_i = lat // PER
    shift = BITS * (lat % PER)
    q = tl.arange(0, HQ)
    acc = tl.zeros((HQ, ML), tl.float32)
    for it in range(0, TS // BT):
        t = (sp * TS + it * BT + tl.arange(0, BT)).to(tl.int64)
        mt = t < NT
        byte = tl.load(p_ptr + (t[:, None] * B + b) * NB + byte_i[None, :], mask=mt[:, None] & (lat[None, :] >= 0),
                       other=0).to(tl.int32)
        z = (((byte >> shift[None, :]) & LMASK) - HALF_L).to(tl.float32) / W                     # (BT, ML)
        wq = tl.load(w_ptr + (b * HQ + q[:, None]) * NT + t[None, :], mask=(q[:, None] >= 0) & mt[None, :], other=0.0)
        acc += tl.sum(wq[:, :, None] * z[None, :, :], axis=1)
    tl.store(out_ptr + ((sp * B + b) * HQ + q[:, None]) * (PER * NB) + lat[None, :], acc)


@triton.jit
def _pool_tasq_kernel(idx_ptr, cb_ptr, w_ptr, out_ptr, NT,
                      B: tl.constexpr, P: tl.constexpr, C: tl.constexpr, G: tl.constexpr, H: tl.constexpr,
                      GQ: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, TS: tl.constexpr):
    """TaSQ values are codewords, so the pooled result is the attention output itself:
    out[sp, b, h, gq, d] = sum over a span of tokens of w[b, h, gq, t] * cb[h's group of d, code, d % G].
    idx: (capacity, B, P) uint8. cb: (P, C, G) fp32. w: (B, H, GQ, NT) fp32. out: (S, B, H, GQ, D) fp32."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    sp = tl.program_id(2)
    d = tl.arange(0, D)
    grp = h * (D // G) + d // G
    off = d % G
    gq = tl.arange(0, GQ)
    row = (b * H + h) * GQ + gq
    acc = tl.zeros((GQ, D), tl.float32)
    for it in range(0, TS // BT):
        t = (sp * TS + it * BT + tl.arange(0, BT)).to(tl.int64)
        mt = t < NT
        code = tl.load(idx_ptr + (t[:, None] * B + b) * P + grp[None, :], mask=mt[:, None] & (d[None, :] >= 0),
                       other=0).to(tl.int32)
        cw = tl.load(cb_ptr + (grp[None, :] * C + code) * G + off[None, :]).to(tl.float32)       # (BT, D)
        wq = tl.load(w_ptr + row[:, None] * NT + t[None, :], mask=(gq[:, None] >= 0) & mt[None, :], other=0.0)
        acc += tl.sum(wq[:, :, None] * cw[None, :, :], axis=1)
    tl.store(out_ptr + ((sp * B * H * GQ) + row[:, None]) * D + d[None, :], acc)


def lookup(codes: torch.Tensor, cb: torch.Tensor, out_dtype, kind: str = "tpq") -> torch.Tensor:
    """codes: (N, m) uint8 contiguous -> (N, m*ds) codewords in out_dtype."""
    m, C, ds = cb.shape
    assert codes.dtype in (torch.uint8, torch.int16) and codes.is_contiguous() and codes.shape[1] == m
    N = codes.shape[0]
    layout, block_n, warps = TUNE["lookup"][kind]
    q = torch.empty(N, m * ds, dtype=out_dtype, device=codes.device)
    if layout in ("rows", "rows3") and m & (m - 1) == 0 and ds & (ds - 1) == 0:
        kern = _lookup_rows_kernel if layout == "rows" else _lookup_rows3_kernel
        kern[(triton.cdiv(N, block_n),)](codes, cb, q, N, M=m, C=C, DS=ds, BLOCK_N=block_n, num_warps=warps)
    else:
        _lookup_kernel[(triton.cdiv(N, block_n), m)](codes, cb, q, N, M=m, C=C, DS=ds, BLOCK_N=block_n, num_warps=warps)
    return q


@triton.jit
def _norm_rope_score_kernel(k_ptr, g_ptr, cos_ptr, sin_ptr, q_ptr, out_ptr, N, S0, NT,
                            B: tl.constexpr, H: tl.constexpr, GQ: tl.constexpr, D: tl.constexpr,
                            EPS: tl.constexpr, BLOCK_N: tl.constexpr):
    """Key normalisation, RoPE and the query dot product in one pass, in registers (TPQ, FSQ).
    k: (N, H*D) decoder output for N = t*B rows, time-major (row r is position S0 + r // B of sequence r % B).
    g: (D,) k_norm gain. cos, sin: (capacity, D) fp32. q: (B, H, GQ, D) rotated queries.
    out: (B, H, GQ, NT) fp32 receives q . RoPE(g * k / rms(k)) at column = position. One program = BLOCK_N rows
    of one KV head. Nothing but the scores is written."""
    h = tl.program_id(1)
    r = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    d = tl.arange(0, D)
    dp = (d + D // 2) % D                                    # each channel's rotation partner
    mask = r < N
    m2 = mask[:, None] & (d[None, :] >= 0)
    base = r[:, None] * (H * D) + h * D
    k = tl.load(k_ptr + base + d[None, :], mask=m2, other=0.0).to(tl.float32)
    kp = tl.load(k_ptr + base + dp[None, :], mask=m2, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(k * k, axis=1) / D + EPS)
    g = tl.load(g_ptr + d)
    gp = tl.load(g_ptr + dp)
    sign = 1.0 - 2.0 * (d < D // 2).to(tl.float32)           # rotate_half: (-x2, x1)
    pos = S0 + r // B
    b = r % B
    cos = tl.load(cos_ptr + pos[:, None] * D + d[None, :], mask=m2, other=0.0)
    sin = tl.load(sin_ptr + pos[:, None] * D + d[None, :], mask=m2, other=0.0)
    kr = (k * g[None, :] * cos + kp * (gp * sign)[None, :] * sin) * inv[:, None]
    for gq in tl.static_range(GQ):
        qrow = (b * H + h) * GQ + gq
        q = tl.load(q_ptr + qrow[:, None] * D + d[None, :], mask=m2, other=0.0).to(tl.float32)
        tl.store(out_ptr + qrow * NT + pos, tl.sum(q * kr, axis=1), mask=mask)


@triton.jit
def _tasq_score_kernel(idx_ptr, cb_ptr, s_ptr, w_ptr, grp_ptr, off_ptr, cos_ptr, sin_ptr, q_ptr, out_ptr, N, S0, NT,
                       P: tl.constexpr, C: tl.constexpr, G: tl.constexpr, B: tl.constexpr, H: tl.constexpr,
                       GQ: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr):
    """TaSQ: key codes -> codeword, un-permute, rescale, RoPE and the query dot product in one pass.
    Same layout conventions as _norm_rope_score_kernel; idx: (N, P) uint8, s: (N,) fp32 scales."""
    h = tl.program_id(1)
    r = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    d = tl.arange(0, D)
    dp = (d + D // 2) % D
    mask = r < N
    m2 = mask[:, None] & (d[None, :] >= 0)
    zero = tl.zeros((BLOCK_N, D), tl.float32)
    s = tl.load(s_ptr + r, mask=mask, other=1.0)
    grp = tl.load(grp_ptr + h * D + d)
    code = tl.load(idx_ptr + r[:, None] * P + grp[None, :], mask=m2, other=0).to(tl.int32)
    k = tl.load(cb_ptr + (grp[None, :] * C + code) * G + tl.load(off_ptr + h * D + d)[None, :])
    k = tl.div_rn(k * s[:, None], tl.load(w_ptr + h * D + d)[None, :] + zero)
    grp2 = tl.load(grp_ptr + h * D + dp)
    code2 = tl.load(idx_ptr + r[:, None] * P + grp2[None, :], mask=m2, other=0).to(tl.int32)
    kp = tl.load(cb_ptr + (grp2[None, :] * C + code2) * G + tl.load(off_ptr + h * D + dp)[None, :])
    kp = tl.div_rn(kp * s[:, None], tl.load(w_ptr + h * D + dp)[None, :] + zero)
    sign = 1.0 - 2.0 * (d < D // 2).to(tl.float32)
    pos = S0 + r // B
    b = r % B
    cos = tl.load(cos_ptr + pos[:, None] * D + d[None, :], mask=m2, other=0.0)
    sin = tl.load(sin_ptr + pos[:, None] * D + d[None, :], mask=m2, other=0.0)
    kr = k * cos + kp * sign[None, :] * sin
    for gq in tl.static_range(GQ):
        qrow = (b * H + h) * GQ + gq
        q = tl.load(q_ptr + qrow[:, None] * D + d[None, :], mask=m2, other=0.0).to(tl.float32)
        tl.store(out_ptr + qrow * NT + pos, tl.sum(q * kr, axis=1), mask=mask)


@triton.jit
def _unpack_kernel(p_ptr, z_ptr, NB, W: tl.constexpr, HALF_L: tl.constexpr, BLOCK: tl.constexpr,
                   BITS: tl.constexpr, PER: tl.constexpr, LMASK: tl.constexpr):
    """p: NB bytes, PER FSQ levels of BITS bits each (low bits first); z: PER*NB latents = (level - HALF_L) / W."""
    i = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    mask = i < NB
    b = tl.load(p_ptr + i, mask=mask, other=0).to(tl.int32)
    for j in tl.static_range(PER):
        lv = (((b >> (BITS * j)) & LMASK) - HALF_L).to(tl.float32) / W
        tl.store(z_ptr + PER * i + j, lv.to(z_ptr.dtype.element_ty), mask=mask)


def unpack(packed: torch.Tensor, width: int, half_l: int, out_dtype, bits: int = 4) -> torch.Tensor:
    """packed: (N, G*bits/8) uint8 contiguous -> (N, G) FSQ latents in out_dtype."""
    assert packed.dtype == torch.uint8 and packed.is_contiguous()
    N, nb = packed.shape
    per = 8 // bits
    block, warps = TUNE["unpack"]
    z = torch.empty(N, per * nb, dtype=out_dtype, device=packed.device)
    _unpack_kernel[(triton.cdiv(N * nb, block),)](packed, z, N * nb, W=width, HALF_L=half_l, BLOCK=block,
                                                  BITS=bits, PER=per, LMASK=(1 << bits) - 1, num_warps=warps)
    return z


@triton.jit
def _tasq_key_kernel(idx_ptr, cb_ptr, s_ptr, w_ptr, grp_ptr, off_ptr, out_ptr, N,
                     P: tl.constexpr, C: tl.constexpr, G: tl.constexpr, D: tl.constexpr, HD: tl.constexpr,
                     BLOCK_N: tl.constexpr):
    """One program = BLOCK_N tokens of one head. out[n, h, d] = cb[grp[h,d], idx[n, grp[h,d]], off[h,d]] * s[n] / w[h,d]
    (codeword lookup, inverse channel permutation and de-scaling in one pass, fp32 arithmetic)."""
    h = tl.program_id(1)
    n = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    d = tl.arange(0, D)
    mask = n < N
    mask2 = mask[:, None] & (d[None, :] >= 0)
    grp = tl.load(grp_ptr + h * D + d)
    off = tl.load(off_ptr + h * D + d)
    w = tl.load(w_ptr + h * D + d)
    code = tl.load(idx_ptr + n[:, None] * P + grp[None, :], mask=mask2, other=0).to(tl.int32)
    q = tl.load(cb_ptr + (grp[None, :] * C + code) * G + off[None, :])
    s = tl.load(s_ptr + n, mask=mask, other=1.0)
    # div_rn: correctly rounded, so this is bit-identical to torch's (q * s / w); the default `/` is not
    k = tl.div_rn(q * s[:, None], w[None, :] + tl.zeros((BLOCK_N, D), tl.float32))
    tl.store(out_ptr + n[:, None] * HD + h * D + d[None, :], k.to(out_ptr.dtype.element_ty), mask=mask2)


@triton.jit
def _dot_score_kernel(code_ptr, cb_ptr, wt_ptr, bias_ptr, g_ptr, cos_ptr, sin_ptr, q_ptr, out_ptr, N, S0, NT,
                      KIND: tl.constexpr, G: tl.constexpr, NB: tl.constexpr, C: tl.constexpr, DS: tl.constexpr,
                      W: tl.constexpr, HALF_L: tl.constexpr,
                      B: tl.constexpr, H: tl.constexpr, GQ: tl.constexpr, D: tl.constexpr, HD: tl.constexpr,
                      EPS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                      BITS: tl.constexpr, PER: tl.constexpr, LMASK: tl.constexpr):
    """Codes -> scores in one pass (TPQ, FSQ with a free decoder): latents in registers, the key half of the
    decoder as a tensor-core product, then k_norm, RoPE and the query dot product. No latent or key is written.
    code: (N, NB) uint8 time-major rows (row r is position S0 + r // B of sequence r % B). KIND 0: FSQ, two 4-bit
    levels per byte; KIND 1: TPQ, one codeword index per DS latents, cb: (NB, C, DS).
    wt: (H, G, D) bf16, wt[h, l, d] = decoder weight of key number (h, d) for latent l. bias: (H*D,).
    Other arguments as in _norm_rope_score_kernel. One program = BLOCK_N rows of one KV head."""
    h = tl.program_id(1)
    r = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    mask = r < N
    d = tl.arange(0, HD)
    kk = tl.arange(0, BLOCK_K)
    lo = tl.zeros((BLOCK_N, HD), tl.float32)                 # key numbers d < D/2, and their rotation partners
    hi = tl.zeros((BLOCK_N, HD), tl.float32)
    for k0 in range(0, G, BLOCK_K):
        lat = k0 + kk
        mz = mask[:, None] & (lat[None, :] >= 0)
        if KIND == 0:
            byte = tl.load(code_ptr + r[:, None] * NB + (lat // PER)[None, :], mask=mz, other=0).to(tl.int32)
            z = (((byte >> (BITS * (lat % PER))[None, :]) & LMASK) - HALF_L).to(tl.float32) / W
        else:
            j = lat // DS
            code = tl.load(code_ptr + r[:, None] * NB + j[None, :], mask=mz, other=0).to(tl.int32)
            z = tl.load(cb_ptr + (j[None, :] * C + code) * DS + (lat % DS)[None, :]).to(tl.float32)
        zb = z.to(tl.bfloat16)
        wbase = wt_ptr + (h * G + lat[:, None]) * D
        lo = tl.dot(zb, tl.load(wbase + d[None, :]), acc=lo)
        hi = tl.dot(zb, tl.load(wbase + HD + d[None, :]), acc=hi)
    # the decoder output is rounded to bf16 before k_norm in the model's own path; do the same
    lo = (lo + tl.load(bias_ptr + h * D + d).to(tl.float32)[None, :]).to(tl.bfloat16).to(tl.float32)
    hi = (hi + tl.load(bias_ptr + h * D + HD + d).to(tl.float32)[None, :]).to(tl.bfloat16).to(tl.float32)
    inv = tl.rsqrt((tl.sum(lo * lo, axis=1) + tl.sum(hi * hi, axis=1)) / D + EPS)
    a = lo * tl.load(g_ptr + d)[None, :]
    c = hi * tl.load(g_ptr + HD + d)[None, :]
    pos = S0 + r // B
    b = r % B
    m2 = mask[:, None] & (d[None, :] >= 0)
    cos = tl.load(cos_ptr + pos[:, None] * D + d[None, :], mask=m2, other=0.0)
    sin = tl.load(sin_ptr + pos[:, None] * D + d[None, :], mask=m2, other=0.0)
    rlo = (a * cos - c * sin) * inv[:, None]
    rhi = (c * cos + a * sin) * inv[:, None]
    for gq in tl.static_range(GQ):
        qrow = (b * H + h) * GQ + gq
        qlo = tl.load(q_ptr + qrow[:, None] * D + d[None, :], mask=m2, other=0.0).to(tl.float32)
        qhi = tl.load(q_ptr + qrow[:, None] * D + HD + d[None, :], mask=m2, other=0.0).to(tl.float32)
        tl.store(out_ptr + qrow * NT + pos, tl.sum(qlo * rlo + qhi * rhi, axis=1), mask=mask)


@triton.jit
def _band_score_kernel(code_ptr, cb_ptr, wb_ptr, bias_ptr, g_ptr, cos_ptr, sin_ptr, q_ptr, out_ptr, N, S0, NT,
                       M: tl.constexpr, C: tl.constexpr, DS: tl.constexpr, NBAND: tl.constexpr,
                       B: tl.constexpr, H: tl.constexpr, GQ: tl.constexpr, D: tl.constexpr, HD: tl.constexpr,
                       EPS: tl.constexpr, BLOCK_N: tl.constexpr,
                       KIND: tl.constexpr, W: tl.constexpr, HALF_L: tl.constexpr,
                       BITS: tl.constexpr, PER: tl.constexpr, LMASK: tl.constexpr):
    """Codes -> scores for a decoder with the per-frequency structure of kvb_struct.py: the two key numbers
    of frequency f in a head read only that frequency's NBAND latents, so a key costs D * NBAND multiply-adds
    instead of D * G. The latents are gathered once per token and reused by all H heads.
    code: (N, M) uint8 time-major rows; cb: (M, C, DS); wb: (H, 2, D/2, NBAND), wb[h, part, f, s] = decoder weight
    of key number (h, part * D/2 + f) for latent f * NBAND + s. One program = BLOCK_N rows, all heads.
    KIND 1: TPQ (codeword lookup). KIND 0: FSQ, M bytes per row holding PER levels of BITS bits each; cb unused."""
    r = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    mask = r < N
    f = tl.arange(0, HD)
    sl = tl.arange(0, NBAND)
    lat = f[:, None] * NBAND + sl[None, :]                   # (HD, NBAND)
    m3 = mask[:, None, None] & (lat[None, :, :] >= 0)
    if KIND == 0:
        byte = tl.load(code_ptr + r[:, None, None] * M + (lat // PER)[None, :, :], mask=m3, other=0).to(tl.int32)
        z = (((byte >> (BITS * (lat % PER))[None, :, :]) & LMASK) - HALF_L).to(tl.float32) / W
    else:
        j = lat // DS
        code = tl.load(code_ptr + r[:, None, None] * M + j[None, :, :], mask=m3, other=0).to(tl.int32)
        z = tl.load(cb_ptr + (j[None, :, :] * C + code) * DS + (lat % DS)[None, :, :])
    z = z.to(tl.bfloat16).to(tl.float32)                     # (BLOCK_N, HD, NBAND), as the stored-latent path rounds
    pos = S0 + r // B
    b = r % B
    m2 = mask[:, None] & (f[None, :] >= 0)
    cos = tl.load(cos_ptr + pos[:, None] * D + f[None, :], mask=m2, other=0.0)
    sin = tl.load(sin_ptr + pos[:, None] * D + f[None, :], mask=m2, other=0.0)
    glo = tl.load(g_ptr + f)
    ghi = tl.load(g_ptr + HD + f)
    for h in tl.static_range(H):
        wlo = tl.load(wb_ptr + ((h * 2) * HD + f[:, None]) * NBAND + sl[None, :]).to(tl.float32)
        whi = tl.load(wb_ptr + ((h * 2 + 1) * HD + f[:, None]) * NBAND + sl[None, :]).to(tl.float32)
        lo = tl.sum(z * wlo[None, :, :], axis=2) + tl.load(bias_ptr + h * D + f).to(tl.float32)[None, :]
        hi = tl.sum(z * whi[None, :, :], axis=2) + tl.load(bias_ptr + h * D + HD + f).to(tl.float32)[None, :]
        lo = lo.to(tl.bfloat16).to(tl.float32)
        hi = hi.to(tl.bfloat16).to(tl.float32)
        inv = tl.rsqrt((tl.sum(lo * lo, axis=1) + tl.sum(hi * hi, axis=1)) / D + EPS)
        a = lo * glo[None, :]
        c = hi * ghi[None, :]
        rlo = (a * cos - c * sin) * inv[:, None]
        rhi = (c * cos + a * sin) * inv[:, None]
        for gq in tl.static_range(GQ):
            qrow = (b * H + h) * GQ + gq
            qlo = tl.load(q_ptr + qrow[:, None] * D + f[None, :], mask=m2, other=0.0).to(tl.float32)
            qhi = tl.load(q_ptr + qrow[:, None] * D + HD + f[None, :], mask=m2, other=0.0).to(tl.float32)
            tl.store(out_ptr + qrow * NT + pos, tl.sum(qlo * rlo + qhi * rhi, axis=1), mask=mask)


class _CodeLayer(DynamicLayer):
    """One layer's cache. Code arrays are time-major, (capacity, batch, ...), so the filled part is contiguous."""
    kind = ""

    def __init__(self, attn, cos, sin, capacity: int, batch: int):
        super().__init__()
        self.attn, self.cos, self.sin, self.capacity, self.batch = attn, cos, sin, capacity, batch
        self.chunk, self.chunk_stream = CHUNK[self.kind], CHUNK_STREAM[self.kind]
        self.cos32 = self.sin32 = None          # fp32 copies of the RoPE tables for the fused score kernels (shared)
        self.D = cos.shape[-1]                  # head dim; subclasses set self.H (KV heads)
        self._n = 0
        self.is_initialized = True
        self.keys = self.values = None          # HF's fields, unused
        self.keep_dense = False                 # True: a fresh prompt keeps its dense keys/values (starts active)
        self.pool = False                       # True: one-token decode steps use streamed scores + pooled values
        self.warm, self._K, self._V = False, None, None     # decode-once state: dense copy of [0, n)

    def get_seq_length(self) -> int:
        return self._n

    def reset(self):
        self._n = 0

    def _put(self, buf, codes, n):               # codes: (B, t, ...) from this forward -> buf[n:n+t]
        t = codes.shape[1]
        assert n + t <= self.capacity, "code cache is full"
        buf[n:n + t] = codes.transpose(0, 1)
        return t

    def _rope(self, k, s, e):                    # k: (t, B, H, D); rotate by positions [s, e), as in the model
        cos, sin = self.cos[s:e, None, None, :], self.sin[s:e, None, None, :]
        half = k.shape[-1] // 2
        return k * cos + torch.cat((-k[..., half:], k[..., :half]), dim=-1) * sin

    def _decode(self, z, s, e):                  # z: (N, G) latents -> keys (post k_norm, post RoPE), values
        f = self.fast
        kv = F.linear(z, f.dec_w, f.dec_b).view(e - s, self.batch, -1)
        D = self.cos.shape[-1]
        k = self._rope(self.attn.k_norm(kv[..., :f.n_k].unflatten(-1, (-1, D))), s, e)
        v = kv[..., f.n_k:].unflatten(-1, (-1, D))
        return k.permute(1, 2, 0, 3), v.permute(1, 2, 0, 3)

    def _take(self, n) -> int:                   # store this forward's codes at [n, n+t); return t
        raise NotImplementedError

    # ---- streamed attention: nothing dense is assembled (pool=True) ----
    def _latent(self, s, e):                     # TPQ / FSQ: (N, G) latents of cached positions [s, e), time-major
        raise NotImplementedError

    def keys_tm(self, s, e):                     # keys (post k_norm, post RoPE) of [s, e), time-major (t, B, H, D)
        f = self.fast
        k = F.linear(self._latent(s, e), f.dec_w[:f.n_k], f.dec_b[:f.n_k]).view(e - s, self.batch, self.H, self.D)
        return self._rope(self.attn.k_norm(k), s, e)

    def _consts(self):
        """Per-layer constants of the streamed step, built once: fp32 gain, the key decoder transposed for the
        in-kernel product, the per-frequency key blocks if the decoder has that structure, fp32 value decoder."""
        c = getattr(self, "_c", None)
        if c is None:
            f, H, D = self.fast, self.H, self.D
            wk = f.dec_w[:f.n_k]
            c = {"gain": self.attn.k_norm.weight.float().contiguous(),
                 "wt": wk.view(H, D, -1).transpose(1, 2).contiguous(),
                 "dv": f.dec_w[f.n_k:].view(H, D, -1).float().contiguous(),
                 "bv": f.dec_b[f.n_k:].view(1, H, 1, D).float(), "wb": None}
            half = D // 2
            if self.kind in ("tpq", "fsq") and f.G % half == 0 and (f.G // half) % (f.ds if self.kind == "tpq" else 2) == 0:
                from . import kvb_struct
                geo = kvb_struct.geometry(f.n_k, f.G, H, D)
                if kvb_struct.is_structured(wk, geo, "band"):
                    blocks = torch.diagonal(wk.view(H, 2, half, half, geo["nb"]), dim1=2, dim2=3)   # (H, 2, nb, half)
                    c["wb"] = blocks.permute(0, 1, 3, 2).contiguous()
            self._c = c
        return c

    def _chunks(self):
        step = max(1, self.chunk_stream // self.batch)
        return [(s, min(self._n, s + step)) for s in range(0, self._n, step)]

    def scores_torch(self, qg):                  # reference: rebuild each chunk's keys with torch ops, then q.k
        out = torch.empty(*qg.shape[:3], self._n, dtype=torch.float32, device=qg.device)
        for s, e in self._chunks():
            out[..., s:e] = torch.matmul(qg, self.keys_tm(s, e).permute(1, 2, 3, 0))
        return out

    def scores(self, qg):
        """qg: (B, H, Gq, D) rotated queries of one new token. Returns q.k for every cached token, (B, H, Gq, n) fp32.
        Key half of the decoder as a matmul, then one kernel for k_norm + RoPE + dot product."""
        if not TUNE["fused_scores"]:
            return self.scores_torch(qg)
        f, (B, H, Gq, D) = self.fast, qg.shape
        out = torch.empty(B, H, Gq, self._n, dtype=torch.float32, device=qg.device)
        qc, norm = qg.contiguous(), self.attn.k_norm
        c = self._consts()
        gain, N = c["gain"], self._n * B
        if c["wb"] is not None and TUNE["band_scores"]:      # structured decoder: per-frequency key path
            block_n, warps = TUNE["band"]
            fsq = self.kind == "fsq"
            bits = f.bits if fsq else 8
            _band_score_kernel[(triton.cdiv(N, block_n),)](
                self.codes, f.dec_b if fsq else f.cb, c["wb"], f.dec_b, gain, self.cos32, self.sin32, qc, out, N, 0,
                self._n, M=self.codes.shape[-1], C=1 if fsq else f.C, DS=1 if fsq else f.ds, NBAND=c["wb"].shape[-1],
                B=B, H=H, GQ=Gq, D=D, HD=D // 2, EPS=norm.variance_epsilon, BLOCK_N=block_n,
                KIND=0 if fsq else 1, W=f.width if fsq else 1.0, HALF_L=f.L // 2 if fsq else 0,
                BITS=bits, PER=8 // bits, LMASK=(1 << bits) - 1, num_warps=warps)
            return out
        if TUNE["score_path"][self.kind] == "dot" or N <= TUNE["dot_below"]:     # the decoder multiply in the kernel
            block_n, block_k, warps = TUNE["dot"][self.kind]
            fsq = self.kind == "fsq"
            bits = f.bits if fsq else 8
            assert f.mat_dtype == torch.bfloat16 and f.G % block_k == 0, "the in-kernel product is written for bf16"
            _dot_score_kernel[(triton.cdiv(N, block_n), H)](
                self.codes, f.dec_b if fsq else f.cb, c["wt"], f.dec_b, gain, self.cos32, self.sin32, qc, out, N, 0,
                self._n, KIND=0 if fsq else 1, G=f.G, NB=self.codes.shape[-1], C=1 if fsq else f.C,
                DS=1 if fsq else f.ds, W=f.width if fsq else 1.0, HALF_L=f.L // 2 if fsq else 0,
                B=B, H=H, GQ=Gq, D=D, HD=D // 2, EPS=norm.variance_epsilon, BLOCK_N=block_n, BLOCK_K=block_k,
                BITS=bits, PER=8 // bits, LMASK=(1 << bits) - 1, num_warps=warps)
            return out
        block_n, warps = TUNE["score"]
        for s, e in self._chunks():
            k = F.linear(self._latent(s, e), f.dec_w[:f.n_k], f.dec_b[:f.n_k])
            N = k.shape[0]
            _norm_rope_score_kernel[(triton.cdiv(N, block_n), H)](k, gain, self.cos32, self.sin32, qc, out, N, s, self._n,
                                                                  B=B, H=H, GQ=Gq, D=D, EPS=norm.variance_epsilon,
                                                                  BLOCK_N=block_n, num_warps=warps)
        return out

    def _pooled_latent_torch(self, w):           # w: (B, HQ, n) -> (B, HQ, G) fp32: latents to memory, then a matmul
        acc = torch.zeros(*w.shape[:2], self.fast.dec_w.shape[1], dtype=torch.float32, device=w.device)
        w = w.to(self.fast.mat_dtype)
        for s, e in self._chunks():
            z = self._latent(s, e).view(e - s, w.shape[0], -1).transpose(0, 1)       # (B, t, G)
            acc += torch.bmm(w[..., s:e], z)
        return acc

    def _pooled_latent(self, w):                 # the same sum in one kernel, straight from the codes
        raise NotImplementedError

    def pool_values(self, w):
        """w: (B, H, Gq, n) attention weights. Returns sum_t w_t v_t, (B, H, Gq, D), without building the values."""
        f = self.fast
        B, H, Gq, _ = w.shape
        w = w.reshape(B, H * Gq, -1)
        acc = self._pooled_latent(w.float().contiguous()) if TUNE["fused_pool"] else self._pooled_latent_torch(w)
        c = self._consts()                                                           # each head's own value rows
        out = torch.einsum("hdl,bhgl->bhgd", c["dv"], acc.view(B, H, Gq, -1)) + c["bv"]
        return out.to(self.cos.dtype)                                                # the weights sum to 1: bias once

    def _rebuild(self, s, e):                    # keys, values of cached positions [s, e): (B, H, e-s, D) each
        raise NotImplementedError

    def rebuild_all(self):
        total, step = self._n, max(1, self.chunk // self.batch)
        if total <= step:
            return self._rebuild(0, total)
        K = V = None
        for s in range(0, total, step):
            e = min(total, s + step)
            k, v = self._rebuild(s, e)
            if K is None:
                K = torch.empty(k.shape[0], k.shape[1], total, k.shape[3], dtype=k.dtype, device=k.device)
                V = torch.empty_like(K)
            K[:, :, s:e], V[:, :, s:e] = k, v
        return K, V

    def _alloc(self):
        self._K = torch.empty(self.batch, self.H, self.capacity, self.D, dtype=self.cos.dtype, device=self.cos.device)
        self._V = torch.empty_like(self._K)

    def resume(self):
        """Decode once: rebuild all cached keys and values into a dense buffer and keep it."""
        self._alloc()
        step = max(1, self.chunk // self.batch)
        for s in range(0, self._n, step):
            e = min(self._n, s + step)
            self._K[:, :, s:e], self._V[:, :, s:e] = self._rebuild(s, e)
        self.warm = True

    def park(self):
        """Drop the dense copy. The codes are complete, so nothing is lost."""
        self.warm, self._K, self._V = False, None, None

    def update(self, key_states, value_states, *args, **kwargs):
        n = self._n
        t = self._take(n)                        # the codes are always stored, so the cache can be parked any time
        self._n = n + t
        if self.warm or (n == 0 and self.keep_dense):
            if not self.warm:
                self._alloc()
                self.warm = True
            self._K[:, :, n:n + t], self._V[:, :, n:n + t] = key_states, value_states
            return self._K[:, :, :self._n], self._V[:, :, :self._n]
        if n == 0:                               # prefill: this layer's dense keys/values are used once and not kept
            return key_states, value_states
        return self.rebuild_all()


class TPQLayer(_CodeLayer):
    kind = "tpq"

    def __init__(self, fast: kvb_fast.FastTPQ, attn, cos, sin, capacity, batch):
        super().__init__(attn, cos, sin, capacity, batch)
        self.fast, self.H = fast, fast.n_k // self.D
        self.codes = torch.empty(capacity, batch, fast.m, dtype=torch.uint8, device=fast.cb.device)

    def _take(self, n):
        f = self.fast
        codes, f.last_codes = f.last_codes, None                                    # (B, t, m)
        assert codes is not None, "FastTPQ must run with keep_codes=True"
        return self._put(self.codes, codes, n)

    def _latent(self, s, e):
        f = self.fast
        return lookup(self.codes[s:e].reshape(-1, f.m), f.cb, f.mat_dtype, "tpq")

    def _pooled_latent(self, w):
        f, (B, HQ, n) = self.fast, w.shape
        ml, bt, ts, warps = TUNE["pool"]["tpq"]
        S = triton.cdiv(n, ts)
        out = torch.empty(S, B, HQ, f.G, dtype=torch.float32, device=w.device)
        _pool_tpq_kernel[(B, f.G // ml, S)](self.codes, f.cb, w, out, n, B=B, M=f.m, C=f.C, DS=f.ds, HQ=HQ, ML=ml,
                                            BT=bt, TS=ts, num_warps=warps)
        return out.sum(0)

    def _rebuild(self, s, e):
        return self._decode(self._latent(s, e), s, e)


class FSQLayer(_CodeLayer):
    kind = "fsq"

    def __init__(self, fast: kvb_fast.FastFSQ, attn, cos, sin, capacity, batch):
        super().__init__(attn, cos, sin, capacity, batch)
        assert fast.L in (4, 16) and fast.G % fast.per == 0, "packing is written for 16 levels (4 bits) and 4 levels (2 bits)"
        self.fast, self.H = fast, fast.n_k // self.D
        self.codes = torch.empty(capacity, batch, fast.G // fast.per, dtype=torch.uint8, device=fast.dec_w.device)

    def _take(self, n):
        f = self.fast
        codes, f.last_codes = f.last_codes, None                                    # (B, t, G/per)
        assert codes is not None, "FastFSQ must run with keep_codes=True"
        return self._put(self.codes, codes, n)

    def _latent(self, s, e):
        f = self.fast
        return unpack(self.codes[s:e].reshape(-1, f.G // f.per), f.width, f.L // 2, f.mat_dtype, f.bits)

    def _pooled_latent(self, w):
        f, (B, HQ, n) = self.fast, w.shape
        ml, bt, ts, warps = TUNE["pool"]["fsq"]
        S = triton.cdiv(n, ts)
        out = torch.empty(S, B, HQ, f.G, dtype=torch.float32, device=w.device)
        _pool_fsq_kernel[(B, f.G // ml, S)](self.codes, w, out, n, B=B, NB=f.G // f.per, W=f.width, HALF_L=f.L // 2,
                                            HQ=HQ, ML=ml, BT=bt, TS=ts, BITS=f.bits, PER=f.per,
                                            LMASK=(1 << f.bits) - 1, num_warps=warps)
        return out.sum(0)

    def _rebuild(self, s, e):
        return self._decode(self._latent(s, e), s, e)


class TaSQLayer(_CodeLayer):
    kind = "tasq"

    def __init__(self, attn, cos, sin, capacity, batch):
        super().__init__(attn, cos, sin, capacity, batch)
        self.kq, self.vq = attn.k_norm, attn.v_proj                                 # FastTaSQKey, FastTaSQValue
        r = self.kq.ref
        dev = r.cb.device
        self.H, self.D = r.w.shape
        self.kcb, self.vcb, self.w = r.cb.contiguous(), self.vq.ref.cb.contiguous(), r.w.contiguous()
        g = self.kcb.shape[2]
        src = torch.arange(self.H, device=dev)[:, None] * self.D + r.inv            # where out[h, d] comes from
        self.grp, self.off = (src // g).to(torch.int32).contiguous(), (src % g).to(torch.int32).contiguous()
        it = lambda cb: torch.uint8 if cb.shape[1] <= 256 else torch.int16      # noqa: E731  (int16: unpacked)
        self.kcodes = torch.empty(capacity, batch, self.kcb.shape[0], dtype=it(self.kcb), device=dev)
        self.vcodes = torch.empty(capacity, batch, self.vcb.shape[0], dtype=it(self.vcb), device=dev)
        self.scale = torch.empty(capacity, batch, dtype=torch.float16, device=dev)

    def _take(self, n):
        kc, self.kq.last_codes = self.kq.last_codes, None
        vc, self.vq.last_codes = self.vq.last_codes, None
        assert kc is not None and vc is not None, "FastTaSQKey / FastTaSQValue must run with keep_codes=True"
        self._put(self.kcodes, kc[0], n)
        self._put(self.scale, kc[1], n)
        return self._put(self.vcodes, vc, n)

    def keys_tm(self, s, e):
        B, H, D = self.batch, self.H, self.D
        N, (P, C, g) = (e - s) * B, self.kcb.shape
        block_n, warps = TUNE["tasq_key"]
        sc = self.scale[s:e].reshape(N).float().clamp(min=1e-4)                     # as tasq._head_scale
        k = torch.empty(N, H * D, dtype=self.cos.dtype, device=sc.device)
        _tasq_key_kernel[(triton.cdiv(N, block_n), H)](self.kcodes[s:e].reshape(N, P), self.kcb, sc, self.w, self.grp,
                                                       self.off, k, N, P=P, C=C, G=g, D=D, HD=H * D,
                                                       BLOCK_N=block_n, num_warps=warps)
        return self._rope(k.view(e - s, B, H, D), s, e)

    def values_tm(self, s, e):                                                      # (t, B, H, D): TaSQ values are codewords
        return lookup(self.vcodes[s:e].reshape((e - s) * self.batch, -1), self.vcb, self.cos.dtype, "tasq").view(
            e - s, self.batch, self.H, self.D)

    def scores(self, qg):
        if not TUNE["fused_scores"]:
            return self.scores_torch(qg)
        B, H, Gq, D = qg.shape
        P, C, g = self.kcb.shape
        out = torch.empty(B, H, Gq, self._n, dtype=torch.float32, device=qg.device)
        qc, (block_n, warps) = qg.contiguous(), TUNE["tasq_score"]
        for s, e in self._chunks():
            N = (e - s) * B
            sc = self.scale[s:e].reshape(N).float().clamp(min=1e-4)
            _tasq_score_kernel[(triton.cdiv(N, block_n), H)](self.kcodes[s:e].reshape(N, P), self.kcb, sc, self.w, self.grp,
                                                             self.off, self.cos32, self.sin32, qc, out, N, s, self._n,
                                                             P=P, C=C, G=g, B=B, H=H, GQ=Gq, D=D, BLOCK_N=block_n,
                                                             num_warps=warps)
        return out

    def pool_values_torch(self, w):              # no decoder to pool through: the plain weighted sum, a chunk at a time
        acc = torch.zeros(*w.shape[:3], self.D, dtype=torch.float32, device=w.device)
        w = w.to(self.cos.dtype)
        for s, e in self._chunks():
            acc += torch.matmul(w[..., s:e], self.values_tm(s, e).permute(1, 2, 0, 3))
        return acc.to(self.cos.dtype)

    def pool_values(self, w):                    # the same sum in one kernel, straight from the value codes
        if not TUNE["fused_pool"]:
            return self.pool_values_torch(w)
        B, H, Gq, n = w.shape
        P, C, g = self.vcb.shape
        bt, ts, warps = TUNE["pool"]["tasq"]
        S = triton.cdiv(n, ts)
        out = torch.empty(S, B, H, Gq, self.D, dtype=torch.float32, device=w.device)
        _pool_tasq_kernel[(B, H, S)](self.vcodes, self.vcb, w.float().contiguous(), out, n, B=B, P=P, C=C, G=g, H=H,
                                     GQ=Gq, D=self.D, BT=bt, TS=ts, num_warps=warps)
        return out.sum(0).to(self.cos.dtype)

    def _rebuild(self, s, e):
        return self.keys_tm(s, e).permute(1, 2, 0, 3), self.values_tm(s, e).permute(1, 2, 0, 3)


def _kind(attn) -> str:
    if isinstance(attn.k_norm, kvb_fast.FastTaSQKey):
        return "tasq"
    fast = getattr(attn.k_proj, "bn", None)
    if isinstance(fast, kvb_fast.FastTPQ):
        return "tpq"
    if isinstance(fast, kvb_fast.FastFSQ):
        return "fsq"
    raise AssertionError("run kvb_fast.accelerate(model) or kvb_fast.accelerate_tasq(model) first")


def _streamed_forward(attn, orig):
    """attn.forward for one-token decode steps on a pool=True code cache; anything else goes to the model's own."""
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    def forward(hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        layer = cache.layers[attn.layer_idx] if cache is not None and hasattr(cache, "layers") else None
        if not (isinstance(layer, _CodeLayer) and layer.pool and layer._n > 0 and not layer.warm
                and hidden_states.shape[1] == 1):
            return orig(hidden_states=hidden_states, position_embeddings=position_embeddings,
                        attention_mask=attention_mask, cache=cache, **kwargs)
        B, D = hidden_states.shape[0], attn.head_dim
        shape = (B, 1, -1, D)
        q = attn.q_norm(attn.q_proj(hidden_states).view(shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(hidden_states).view(shape)).transpose(1, 2)      # codes the new token
        attn.v_proj(hidden_states)
        q, _ = apply_rotary_pos_emb(q, k, *position_embeddings)
        n = layer._n
        layer._n = n + layer._take(n)                                                # the new token attends to itself too
        qg = q.reshape(B, layer.H, -1, D)                                            # query heads grouped by their KV head
        w = torch.softmax(layer.scores(qg) * attn.scaling, dim=-1)
        out = layer.pool_values(w).reshape(B, 1, -1)
        return attn.o_proj(out), None
    return forward


def enable_streamed_attention(model):
    for attn in kvb._attn_layers(model):
        if not getattr(attn, "_kvb_streamed", False):
            attn.forward = _streamed_forward(attn, attn.forward)
            attn._kvb_streamed = True


def make_code_cache(model, capacity: int, batch: int, keep_dense: bool = False, pool: bool = False):
    """A cache whose layers hold only codes. Call kvb_fast.accelerate(model) / accelerate_tasq(model) first.
    keep_dense=True: a fresh prompt also keeps its dense keys and values (the active state of decode-once).
    pool=True: one-token decode steps stream the scores and pool the values (no dense keys or values at all)."""
    if pool:
        enable_streamed_attention(model)
    p = next(model.parameters())
    pos = torch.arange(capacity, device=p.device)[None]
    cos, sin = model.model.rotary_emb(torch.empty(1, 1, 1, dtype=p.dtype, device=p.device), pos)
    cache = DynamicCache(config=model.config)
    layers = []
    for attn in kvb._attn_layers(model):
        kind = _kind(attn)
        if kind == "tasq":
            attn.k_norm.keep_codes = attn.v_proj.keep_codes = True
            layers.append(TaSQLayer(attn, cos[0], sin[0], capacity, batch))
        else:
            fast = attn.k_proj.bn
            assert fast.mat_dtype == p.dtype, "the code cache rebuilds in the model's dtype"
            fast.keep_codes = True
            layers.append((TPQLayer if kind == "tpq" else FSQLayer)(fast, attn, cos[0], sin[0], capacity, batch))
    cos32, sin32 = cos[0].float().contiguous(), sin[0].float().contiguous()
    for layer in layers:
        layer.keep_dense, layer.pool, layer.cos32, layer.sin32 = keep_dense, pool, cos32, sin32
    cache.layers = layers
    return cache


def resume(cache):
    """Parked -> active: rebuild every layer's keys and values once and keep them (decode at dense speed)."""
    for layer in cache.layers:
        layer.resume()


def park(cache):
    """Active -> parked: free the dense copies; only the codes remain."""
    for layer in cache.layers:
        layer.park()


def crop(cache, n: int):
    """Forget cached tokens from position n on (benchmarks: rewind to the prompt)."""
    for layer in cache.layers:
        layer._n = n


def code_bytes_per_token(model) -> int:
    """Stored bytes per token, all layers."""
    total = 0
    for attn in kvb._attn_layers(model):
        kind = _kind(attn)
        if kind == "tasq":
            kcb, vcb = attn.k_norm.ref.cb, attn.v_proj.ref.cb                           # indices + fp16 scale
            total += kcb.shape[0] * (1 if kcb.shape[1] <= 256 else 2) + vcb.shape[0] * (1 if vcb.shape[1] <= 256 else 2) + 2
        else:
            total += attn.k_proj.bn.m if kind == "tpq" else attn.k_proj.bn.G // attn.k_proj.bn.per
    return total
