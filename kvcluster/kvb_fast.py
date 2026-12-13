"""Faster inference path for a trained TPQ bottleneck (kvb.KVBottleneck with a ProductVQ quantizer),
plus the matching FSQ path (FastFSQ) for like-for-like comparisons.

Same weights and codebooks as the trained run; nothing is retrained. Two changes:

1. The nearest-codeword search is one fused GPU kernel (Triton). The reference builds the full
   (groups, tokens, codewords) distance tensor with a batched matmul and then takes an argmin, which
   writes 65,536 floats per token per layer (m = C = 256). The kernel keeps the running minimum in
   registers, never materialises the distances, and writes the chosen codeword (and optionally the
   1-byte code) directly.
2. The encoder and decoder matmuls can run in the model's own dtype (bf16) or in fp32 with TF32,
   instead of plain fp32 with autocast disabled (the training-time setting).

`accelerate(model, ...)` swaps the fast path in for every layer; `restore(model)` undoes it.
Inference only: no EMA updates, no commitment loss, no usage tracking.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from . import kvb


@triton.jit
def _assign_kernel(u_ptr, cb_ptr, cb2_ptr, q_ptr, idx_ptr, N,
                   M: tl.constexpr, C: tl.constexpr, DS: tl.constexpr,
                   BLOCK_N: tl.constexpr, WRITE_IDX: tl.constexpr):
    """One program = BLOCK_N tokens of one group. u: (N, M*DS); cb: (M, C, DS) fp32; cb2: (M, C) fp32;
    q: (N, M*DS) receives the nearest codeword; idx: (N, M) uint8 receives its index."""
    j = tl.program_id(1)
    n = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    mask = n < N
    c = tl.arange(0, C)
    row = n * (M * DS) + j * DS
    cb_row = (j * C + c) * DS
    score = tl.zeros((BLOCK_N, C), tl.float32) + tl.load(cb2_ptr + j * C + c)[None, :]
    for d in tl.static_range(DS):
        ud = tl.load(u_ptr + row + d, mask=mask, other=0.0).to(tl.float32)
        cd = tl.load(cb_ptr + cb_row + d)
        score -= 2.0 * ud[:, None] * cd[None, :]
    best = tl.argmin(score, axis=1)
    best_row = (j * C + best) * DS
    for d in tl.static_range(DS):
        qd = tl.load(cb_ptr + best_row + d)
        tl.store(q_ptr + row + d, qd.to(q_ptr.dtype.element_ty), mask=mask)
    if WRITE_IDX:
        tl.store(idx_ptr + n * M + j, best.to(idx_ptr.dtype.element_ty), mask=mask)


def fused_assign(u: torch.Tensor, cb: torch.Tensor, cb2: torch.Tensor, out_dtype=None, want_idx: bool = False,
                 block_n: int = 16, num_warps: int = 1):
    """u: (N, m*ds) any float dtype, contiguous. Returns (q (N, m*ds) in out_dtype, idx (N, m) uint8 or None)."""
    m, C, ds = cb.shape
    assert C <= 32768 and u.is_contiguous() and u.shape[1] == m * ds
    N = u.shape[0]
    if C > 256:                                  # keep the (tokens x codewords) block the size it was tuned at
        block_n = max(1, block_n * 256 // C)
    q = torch.empty(N, m * ds, dtype=out_dtype or u.dtype, device=u.device)
    # one byte per index up to 256 codewords; larger codebooks (TaSQ's published 1,024) are kept as int16, unpacked
    idx = torch.empty(N, m, dtype=torch.uint8 if C <= 256 else torch.int16, device=u.device) if want_idx else q
    _assign_kernel[(triton.cdiv(N, block_n), m)](u, cb, cb2, q, idx, N, M=m, C=C, DS=ds,
                                                 BLOCK_N=block_n, WRITE_IDX=want_idx, num_warps=num_warps)
    return q, (idx if want_idx else None)


class FastTPQ(nn.Module):
    """Drop-in for kvb.KVBottleneck at inference. mat_dtype: dtype of the encoder/decoder matmuls
    (torch.float32 reproduces the reference arithmetic; torch.bfloat16 is the model's own precision)."""

    def __init__(self, bn: kvb.KVBottleneck, mat_dtype=torch.bfloat16, block_n: int = 16, search: str = "fused",
                 num_warps: int = 1):
        super().__init__()
        q = bn.quant
        assert isinstance(q, kvb.ProductVQ)
        self.n_k, self.G, self.m, self.ds, self.C = bn.n_k, q.G, q.m, q.ds, q.C
        self.mat_dtype, self.block_n, self.search, self.num_warps = mat_dtype, block_n, search, num_warps
        self.register_buffer("enc_w", bn.enc.weight.detach().to(mat_dtype).contiguous())
        self.register_buffer("enc_b", bn.enc.bias.detach().to(mat_dtype).contiguous())
        self.register_buffer("dec_w", bn.dec.weight.detach().to(mat_dtype).contiguous())
        self.register_buffer("dec_b", bn.dec.bias.detach().to(mat_dtype).contiguous())
        cb = q.codebook.detach().float().contiguous()
        self.register_buffer("cb", cb)                                   # (m, C, ds)
        self.register_buffer("cb2", (cb * cb).sum(-1).contiguous())      # (m, C)
        self.register_buffer("cbT", cb.transpose(1, 2).contiguous())     # (m, ds, C), torch search only
        self._x = self._kv = None
        self.keep_codes, self.last_codes = False, None                   # kvb_real: the codes are what gets cached

    def codes(self, x):
        """The stored representation: (..., m) uint8."""
        u = F.linear(x.to(self.mat_dtype), self.enc_w, self.enc_b).reshape(-1, self.G)
        return fused_assign(u, self.cb, self.cb2, want_idx=True, block_n=self.block_n,
                            num_warps=self.num_warps)[1].view(*x.shape[:-1], self.m)

    def _quantize(self, u):                                              # (N, G) -> (N, G) in mat_dtype
        if self.search == "fused":
            q, idx = fused_assign(u, self.cb, self.cb2, out_dtype=self.mat_dtype, want_idx=self.keep_codes,
                                  block_n=self.block_n, num_warps=self.num_warps)
            self.last_codes = idx                                        # (N, m) uint8, or None
            return q
        # plain-torch search with cached tables (no custom kernel), in fp32
        xs = u.float().view(-1, self.m, self.ds).transpose(0, 1)         # (m, N, ds)
        out = []
        for i in range(0, xs.shape[1], 2048):
            out.append(torch.baddbmm(self.cb2.unsqueeze(1), xs[:, i:i + 2048], self.cbT, alpha=-2.0).argmin(-1))
        idx = torch.cat(out, 1) if len(out) > 1 else out[0]              # (m, N)
        q = torch.gather(self.cb, 1, idx.unsqueeze(-1).expand(-1, -1, self.ds))
        return q.transpose(0, 1).reshape(-1, self.G).to(self.mat_dtype)

    def forward(self, x):
        if self._x is x:                                                 # k_proj computed it; v_proj reuses it
            kv = self._kv
            self._x = self._kv = None
            return kv
        if torch.is_autocast_enabled():          # autocast would silently turn fp32 matmuls into bf16
            with torch.autocast(device_type=x.device.type, enabled=False):
                kv = self._kv_of(x)
        else:
            kv = self._kv_of(x)
        self._x, self._kv = x, kv
        return kv

    def _kv_of(self, x):
        u = F.linear(x.to(self.mat_dtype), self.enc_w, self.enc_b).reshape(-1, self.G)
        q = self._quantize(u).view(*x.shape[:-1], self.G)
        if self.last_codes is not None:
            self.last_codes = self.last_codes.view(*x.shape[:-1], self.m)
        return F.linear(q, self.dec_w, self.dec_b).to(x.dtype)


class FastFSQ(nn.Module):
    """The same treatment for the FSQ bottleneck, so the two can be compared like for like: encoder and
    decoder matmuls in mat_dtype instead of plain fp32. FSQ has no search; bound-and-round stays in fp32."""

    def __init__(self, bn: kvb.KVBottleneck, mat_dtype=torch.bfloat16):
        super().__init__()
        q = bn.quant
        assert isinstance(q, kvb.FSQ)
        self.n_k, self.mat_dtype = bn.n_k, mat_dtype
        self.half, self.offset, self.shift, self.width, self.L, self.G = q.half, q.offset, q.shift, q.width, q.L, q.G
        self.keep_codes, self.last_codes = False, None                   # kvb_real: the levels are what gets cached
        self.bits = max(1, (self.L - 1).bit_length())                    # bits per coordinate: 4 (16 levels), 2 (4 levels)
        self.per = 8 // self.bits                                        # coordinates per stored byte
        self.register_buffer("enc_w", bn.enc.weight.detach().to(mat_dtype).contiguous())
        self.register_buffer("enc_b", bn.enc.bias.detach().to(mat_dtype).contiguous())
        self.register_buffer("dec_w", bn.dec.weight.detach().to(mat_dtype).contiguous())
        self.register_buffer("dec_b", bn.dec.bias.detach().to(mat_dtype).contiguous())
        self._x = self._kv = None

    def levels(self, x):
        """The stored representation: (..., G) integer level per coordinate."""
        u = F.linear(x.to(self.mat_dtype), self.enc_w, self.enc_b).float()
        return (torch.tanh(u + self.shift) * self.half - self.offset).round()

    def forward(self, x):
        if self._x is x:
            kv = self._kv
            self._x = self._kv = None
            return kv
        if torch.is_autocast_enabled():
            with torch.autocast(device_type=x.device.type, enabled=False):
                kv = self._kv_of(x)
        else:
            kv = self._kv_of(x)
        self._x, self._kv = x, kv
        return kv

    def _kv_of(self, x):
        lv = self.levels(x)
        if self.keep_codes:                      # `bits` per coordinate, `per` coordinates per byte, low bits first
            b = (lv + self.L // 2).to(torch.uint8)
            packed = b[..., 0::self.per]
            for j in range(1, self.per):
                packed = packed | (b[..., j::self.per] << (self.bits * j))
            self.last_codes = packed                                     # (..., G/per) uint8
        z = (lv / self.width).to(self.mat_dtype)
        return F.linear(z, self.dec_w, self.dec_b).to(x.dtype)


class PlainTPQ(FastTPQ):
    """The reference arithmetic behind a code cache: fp32 encoder multiply, the reference chunked search
    (kvb.ProductVQ._assign), fp32 decoder multiply. Only the codes it found are kept for the cache; the cache
    rebuilds from them with its own bf16 decoder copy. For timing the unoptimised coding step on a real cache."""

    def __init__(self, bn: kvb.KVBottleneck, mat_dtype=torch.bfloat16):
        super().__init__(bn, mat_dtype)
        object.__setattr__(self, "ref", bn)                              # not registered: the model already owns it

    def _kv_of(self, x):
        bn, q = self.ref, self.ref.quant
        u = bn.enc(x.float())
        idx = q._assign(q._split(u))                                     # (m, N)
        z = torch.gather(q.codebook, 1, idx.unsqueeze(-1).expand(-1, -1, q.ds)).transpose(0, 1).reshape(u.shape)
        self.last_codes = idx.t().to(torch.uint8).contiguous().view(*x.shape[:-1], self.m) if self.keep_codes else None
        return bn.dec(z).to(x.dtype)


def accelerate(model, mat_dtype=torch.bfloat16, block_n: int = 16, search: str = "fused", num_warps: int = 1,
               plain: bool = False):
    """Route every layer's k_proj / v_proj stand-ins through the fast path. Returns the list of fast modules.
    plain=True (TPQ only): reference arithmetic for the coding step, see PlainTPQ."""
    fast = []
    for attn in kvb._attn_layers(model):
        bn = attn.kv_bottleneck
        f = (PlainTPQ(bn, mat_dtype) if plain and isinstance(bn.quant, kvb.ProductVQ)
             else FastTPQ(bn, mat_dtype, block_n, search, num_warps) if isinstance(bn.quant, kvb.ProductVQ)
             else FastFSQ(bn, mat_dtype)).to(next(model.parameters()).device)
        for proj in (attn.k_proj, attn.v_proj):
            object.__setattr__(proj, "bn", f)
        fast.append(f)
    return fast


def restore(model):
    for attn in kvb._attn_layers(model):
        for proj in (attn.k_proj, attn.v_proj):
            object.__setattr__(proj, "bn", attn.kv_bottleneck)


# --------------------------------------------------------------------------- TaSQ, same search kernel

class FastTaSQKey(nn.Module):
    """tasq.TaSQKey with the nearest-entry search done by the fused kernel (same fp32 arithmetic otherwise)."""

    def __init__(self, ref):
        super().__init__()
        self.ref = ref
        self.register_buffer("cb2", (ref.cb * ref.cb).sum(-1).contiguous())
        self.keep_codes, self.last_codes = False, None  # kvb_real: (indices, fp16 scale) are what gets cached

    def forward(self, x):                               # (B, T, H, D)
        from .tasq import _head_scale
        r = self.ref
        k = r.norm(x)
        kw = k.float() * r.w
        s = _head_scale(kw)
        z = (kw / s).gather(-1, r.perm.expand(*kw.shape[:2], -1, -1))
        B, T, H, D = z.shape
        q, idx = fused_assign(z.reshape(B * T, H * D).contiguous(), r.cb, self.cb2, want_idx=self.keep_codes)
        if self.keep_codes:                             # s is an fp16 value already (tasq._head_scale)
            self.last_codes = (idx.view(B, T, -1), s.view(B, T).half())
        q = q.view(B, T, H, D).gather(-1, r.inv.expand(B, T, -1, -1))
        return (q * s / r.w).to(k.dtype)


class FastTaSQValue(nn.Module):
    def __init__(self, ref):
        super().__init__()
        self.ref = ref
        self.register_buffer("cb2", (ref.cb * ref.cb).sum(-1).contiguous())
        self.keep_codes, self.last_codes = False, None

    def forward(self, x):
        v = self.ref.proj(x)
        q, idx = fused_assign(v.reshape(-1, v.shape[-1]).contiguous(), self.ref.cb, self.cb2,
                              want_idx=self.keep_codes)                                     # reads/writes v's dtype
        if self.keep_codes:
            self.last_codes = idx.view(*v.shape[:-1], -1)
        return q.view(v.shape)


def accelerate_tasq(model):
    """After tasq.install(model, state): swap its key and value codecs for the fused-search versions."""
    dev = next(model.parameters()).device
    for layer in model.model.layers:
        a = layer.self_attn
        a.k_norm, a.v_proj = FastTaSQKey(a.k_norm).to(dev), FastTaSQValue(a.v_proj).to(dev)


def restore_tasq(model):
    for layer in model.model.layers:
        a = layer.self_attn
        if isinstance(a.k_norm, FastTaSQKey):
            a.k_norm, a.v_proj = a.k_norm.ref, a.v_proj.ref
