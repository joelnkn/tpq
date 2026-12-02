"""TaSQ (Cheong, Son, Yoo 2026, arXiv 2610.03027): training-free 1-bit-regime KV vector quantization,
ported to the single-forward HF simulation that `kvb.py` uses (F7 in PLAN.md).

Ported from github.com/mscheong01/tasq @ 28532bc (Apache-2.0), with the flags its
`codebooks/build_bundles.sh` ships for the `tasq` arm:
  codebooks/make_tasq.py                            W (query-guided channel weights), P (grouping)
  third_party/kvquant/run_fisher.py                 Fisher = squared grad of the LM loss
  third_party/kvquant/kvquant/simquant_module_quantizer.py   --per-token-norm --post-norm-bits 16
      --head-group n_kv --ptnorm-weight --fisher-native-coord (N, k-means weights)
  third_party/kvquant/kvquant/gpu_kmeans.py         weighted k-means, plain k-means++ init, 100 iters

Keys, taken after k_norm and before RoPE (as TaSQ does for Qwen3):
    k^w = w * k                 w = sqrt(diag M / mean diag M),  M = E_{p<=t}[R_p^T q_t q_t^T R_p]
    s   = RMS of k^w over all KV heads and channels, one fp16 scalar per token
    z   = k^w / s, permuted per head by P into groups of g channels (RoPE pairs never split)
    each (layer, KV head, group) has its own 2^b-entry codebook, fit by k-means weighted by
    sum_i F_i / w_i^2 * s^2 (Fisher in native coordinates, times the scale^2)
    decode: k_hat = P^-1(codeword) * s / w
Values: v_proj output, contiguous groups of g, one 2^b-entry codebook per (layer, head, group),
k-means weighted by sum_i F_i. No transforms: TaSQ's value side is plain CQ.

Bits per element: K = b/g + 16/(n_kv * head_dim) (the shared scale), V = b/g. Codebooks are
stored once (fp16), outside the per-token count, as in the paper and as for our VQ.

Deviations from the released code, all deliberate and recorded in PLAN.md F7:
  - No full-precision prefix or recent window: every token is quantized (equal bytes with our runs).
  - Calibration text is C4 train (our training/calibration domain), not GPQA + code.
    Same amount: 64 windows of 2048 tokens.
  - k-means distances in fp32 (their CUDA kernel uses fp16); seeds from torch generators.
Faithful-to-code detail worth knowing: the key Fisher is taken w.r.t. the k_proj output
(pre-k_norm, as run_fisher.py hooks it) while the k-means data is post-k_norm.
"""
from __future__ import annotations

import itertools
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- bits

def bits_per_element(g: int, bits: int, n_kv: int, head_dim: int) -> dict:
    k = bits / g + 16 / (n_kv * head_dim)
    v = bits / g
    return {"k_bits": k, "v_bits": v, "ratio": 16 / ((k + v) / 2)}


# --------------------------------------------------------------------------- W: causal diag(M)

def _rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def causal_diag_m(q_rot: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, n_kv: int):
    """Closed form of sum_p R_p^T S_p R_p's diagonal, S_p = sum_{t>=p} q_t q_t^T (make_tasq.py).

    q_rot: (NQ, T, D) RoPE-rotated queries of one window; cos/sin: (T, D).
    Returns (n_kv, D) numerator; the denominator is sum_p (T - p) = T (T + 1) / 2.
    """
    nq, T, D = q_rot.shape
    half = D // 2
    qt = q_rot.view(n_kv, nq // n_kv, T, D).double()
    rep = qt.shape[1]
    d_t = (qt ** 2).sum(1) / rep                                     # (n_kv, T, D)
    x_t = (qt[..., :half] * qt[..., half:]).sum(1) / rep              # (n_kv, T, half)
    Sd = torch.flip(torch.cumsum(torch.flip(d_t, [1]), 1), [1])      # suffix sums over t >= p
    Sx = torch.flip(torch.cumsum(torch.flip(x_t, [1]), 1), [1])
    Sd_sw = torch.cat([Sd[..., half:], Sd[..., :half]], -1)
    Sx_f = torch.cat([Sx, Sx], -1)
    c, s = cos.double(), sin.double()
    sgn = torch.cat([torch.ones(half), -torch.ones(half)]).to(qt).double()
    return (c ** 2 * Sd + s ** 2 * Sd_sw + 2.0 * sgn * (c * s) * Sx_f).sum(1)


def causal_diag_m_reference(q_rot, cos, sin, n_kv):
    """Brute force of causal_diag_m (D x D per position); for tests only."""
    nq, T, D = q_rot.shape
    half = D // 2
    qt = q_rot.view(n_kv, nq // n_kv, T, D).double()
    out = []
    Sm = torch.zeros(D, D, dtype=torch.double)
    i = torch.arange(half)
    Sm[i, i + half] = -1.0
    Sm[i + half, i] = 1.0
    R = torch.diag_embed(cos.double()) + sin.double().unsqueeze(-1) * Sm      # (T, D, D)
    for h in range(n_kv):
        O = torch.einsum("rtd,rte->tde", qt[h], qt[h]) / qt.shape[1]
        S = torch.flip(torch.cumsum(torch.flip(O, [0]), 0), [0])
        out.append(torch.einsum("pdc,pde,pec->c", R, S, R))
    return torch.stack(out)


def weights_from_m(num: torch.Tensor, den: float) -> torch.Tensor:
    """sqrt(diag M / mean diag M) with make_tasq.py's relative floor. num: (..., D)."""
    basis = (num / den).cpu().numpy()
    eps = np.clip(basis.max(-1, keepdims=True) * 1e-6, 1e-30, None)
    b = np.clip(basis, eps, None)
    return torch.as_tensor(np.sqrt(b / b.mean(-1, keepdims=True)), dtype=torch.float32)


# --------------------------------------------------------------------------- P: grouping

def _det_cost(S, idx, eps):
    sub = S[np.ix_(idx, idx)] + eps * np.eye(len(idx))
    sign, logdet = np.linalg.slogdet(sub)
    return np.inf if sign <= 0 else float(np.exp(logdet / len(idx)))


def match_groups(S: np.ndarray, g: int) -> np.ndarray:
    """Covariance-aware grouping (make_tasq.py): RoPE pairs {j, j + D/2} are atomic units, merged
    by iterated min-weight perfect matching on det(Sigma_sub)^(1/|sub|). Returns a permutation
    of range(D) listing the groups' channels in order."""
    import networkx as nx

    D = S.shape[0]
    half = D // 2
    eps = float(np.clip(np.diag(S).mean() * 1e-4, 1e-30, None))
    units = [[p, p + half] for p in range(half)]
    for _ in range(int(np.log2(g // 2))):
        G = nx.Graph()
        G.add_nodes_from(range(len(units)))
        for i, j in itertools.combinations(range(len(units)), 2):
            G.add_edge(i, j, weight=_det_cost(S, units[i] + units[j], eps))
        m = nx.min_weight_matching(G, weight="weight")
        assert len(m) == len(units) // 2, "expected a perfect matching"
        units = [units[i] + units[j] for i, j in m]
    perm = np.concatenate([np.array(u) for u in units])
    assert sorted(perm.tolist()) == list(range(D))
    for u in units:
        assert all((j + half) in set(u) for j in u if j < half), "RoPE pair split"
    return perm


# --------------------------------------------------------------------------- weighted k-means

def _nearest(x: torch.Tensor, cb: torch.Tensor, budget: int = 2 ** 28) -> torch.Tensor:
    """x: (B, N, d), cb: (B, C, d) -> (B, N) index of the nearest entry (L2).
    Distances are built `budget` floats at a time (1 GiB)."""
    cb2 = (cb * cb).sum(-1).unsqueeze(1)
    chunk = max(256, budget // (cb.shape[0] * cb.shape[1]))
    out = []
    for i in range(0, x.shape[1], chunk):
        out.append((cb2 - 2 * torch.bmm(x[:, i:i + chunk], cb.transpose(1, 2))).argmin(-1))
    return torch.cat(out, 1)


def _kmeans_pp(X: torch.Tensor, k: int, gen: torch.Generator) -> torch.Tensor:
    """Plain batched k-means++ (gpu_kmeans.kmeans_plusplus_batch, weights=None)."""
    B, N, d = X.shape
    ar = torch.arange(B, device=X.device)
    C = torch.empty(B, k, d, device=X.device, dtype=X.dtype)
    C[:, 0] = X[ar, torch.randint(0, N, (B,), device=X.device, generator=gen)]
    md = (X - C[:, 0:1]).pow(2).sum(-1)                               # squared distance
    for i in range(1, k):
        p = md.clamp_min(0)
        tot = p.sum(1, keepdim=True)
        p = torch.where(tot > 0, p, torch.ones_like(p))
        C[:, i] = X[ar, torch.multinomial(p, 1, generator=gen).squeeze(1)]
        md = torch.minimum(md, (X - C[:, i:i + 1]).pow(2).sum(-1))
    return C


def weighted_kmeans(X: torch.Tensor, w: torch.Tensor, k: int, iters: int = 100, seed: int = 0,
                    batch: int = 32) -> torch.Tensor:
    """X: (P, N, d) problems, w: (P, N) sample weights -> (P, k, d) centroids.
    Port of gpu_kmeans.weighted_kmeans_batch, run `batch` problems at a time as simquant does
    (its convergence test is per mini-batch)."""
    gen = torch.Generator(device=X.device).manual_seed(seed)
    out = []
    for b0 in range(0, X.shape[0], batch):
        x, wb = X[b0:b0 + batch], w[b0:b0 + batch]
        B, N, d = x.shape
        C = _kmeans_pp(x, k, gen)
        for _ in range(iters):
            lab = _nearest(x, C)
            ws = torch.zeros(B, k, d, device=x.device).scatter_add_(1, lab.unsqueeze(-1).expand(-1, -1, d),
                                                                    wb.unsqueeze(-1) * x)
            wc = torch.zeros(B, k, device=x.device).scatter_add_(1, lab, wb)
            Cn = ws / (wc.unsqueeze(-1) + 1e-8)
            dead = (Cn == 0).all(-1)
            if dead.any():
                re = torch.gather(x, 1, torch.randint(0, N, (B, k), device=x.device, generator=gen)
                                  .unsqueeze(-1).expand(-1, -1, d))
                Cn = torch.where(dead.unsqueeze(-1), re, Cn)
            done = (Cn - C).abs().mean() < 1e-5
            C = Cn
            if done:
                break
        out.append(C)
    return torch.cat(out)


# --------------------------------------------------------------------------- calibration

def _layers(model):
    return model.model.layers


def _head_scale(kw: torch.Tensor) -> torch.Tensor:
    """Cross-head shared RMS, stored as fp16 (simquant's post_norm_bits=16 convention).
    kw: (..., H, D) -> (..., 1, 1)."""
    s = kw.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt()
    return s.half().float().clamp(min=1e-4)


def calibrate(model, windows: torch.Tensor, g: int = 8, bits: int = 10, iters: int = 100,
              layer_block: int = 4, seed: int = 0, verbose: bool = True) -> dict:
    """Fit TaSQ for every layer. windows: (n, T) token ids, each run as its own sequence.

    Layers are processed `layer_block` at a time: one forward+backward per window per block
    gathers q (for W), post-k_norm k, v, and the squared gradients of the k_proj / v_proj outputs.
    """
    dev = next(model.parameters()).device
    cfg = getattr(model.config, "text_config", model.config)
    L, NQ, H = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
    D = getattr(cfg, "head_dim", None) or cfg.hidden_size // NQ
    assert D % g == 0 and g % 2 == 0 and (g // 2) & (g // 2 - 1) == 0, f"g={g} must be 2^k, even, divide {D}"
    C = 1 << bits
    n, T = windows.shape
    pos = torch.arange(T, device=dev).unsqueeze(0)
    emb = model.get_input_embeddings()
    with torch.no_grad():
        cos, sin = model.model.rotary_emb(emb(windows[:1].to(dev)), pos)
    cos, sin = cos[0].float(), sin[0].float()                                     # (T, D)

    state = {"g": g, "bits": bits, "n_layers": L, "n_kv": H, "head_dim": D, "n_calib": n, "calib_len": T,
             "w": torch.zeros(L, H, D), "perm": torch.zeros(L, H, D, dtype=torch.long),
             "k_cb": torch.zeros(L, H * D // g, C, g, dtype=torch.float16),
             "v_cb": torch.zeros(L, H * D // g, C, g, dtype=torch.float16)}
    state.update(bits_per_element(g, bits, H, D))
    req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)          # gradients are needed for activations only
    t_all = time.time()
    for l0 in range(0, L, layer_block):
        block = list(range(l0, min(L, l0 + layer_block)))
        t0 = time.time()
        num = {li: torch.zeros(H, D, dtype=torch.double, device=dev) for li in block}
        den = 0.0
        K = {li: torch.empty(n * T, H, D, device=dev) for li in block}
        V = {li: torch.empty(n * T, H * D, device=dev) for li in block}
        FK = {li: torch.empty(n * T, H * D, device=dev) for li in block}
        FV = {li: torch.empty(n * T, H * D, device=dev) for li in block}
        live = {}

        def grab(li, nm):
            attn = _layers(model)[li].self_attn

            def h(_, __, out):
                if nm == "q":
                    with torch.no_grad():
                        q = attn.q_norm(out.detach().view(*out.shape[:-1], NQ, D)).transpose(1, 2)[0].float()
                        q = q * cos + _rotate_half(q) * sin
                        num[li] += causal_diag_m(q, cos, sin, H)
                    return None
                out.retain_grad()
                live[(li, nm)] = out
                if nm == "k":
                    with torch.no_grad():
                        live[(li, "kn")] = attn.k_norm(out.detach().view(*out.shape[:-1], H, D))[0].float()
                return None
            return h

        hs = []
        for li in block:
            a = _layers(model)[li].self_attn
            hs += [a.q_proj.register_forward_hook(grab(li, "q")), a.k_proj.register_forward_hook(grab(li, "k")),
                   a.v_proj.register_forward_hook(grab(li, "v"))]
        for wi in range(n):
            ids = windows[wi:wi + 1].to(dev)
            x = emb(ids).detach().requires_grad_(True)
            loss = model(inputs_embeds=x, labels=ids, use_cache=False).loss
            loss.backward()
            sl = slice(wi * T, (wi + 1) * T)
            for li in block:
                K[li][sl] = live[(li, "kn")]
                V[li][sl] = live[(li, "v")][0].detach().float()
                FK[li][sl] = live[(li, "k")].grad[0].float() ** 2
                FV[li][sl] = live[(li, "v")].grad[0].float() ** 2
            live.clear()
            den += T * (T + 1) / 2
        for h in hs:
            h.remove()

        for li in block:
            # W, then N and Cov(k^wn) for P (make_tasq.py pass 2 uses an unrounded scale)
            w = weights_from_m(num[li], den).to(dev)                                    # (H, D)
            kw = K[li] * w
            z = kw / kw.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt().clamp_min(1e-8)
            zc = (z - z.mean(0)).double()
            Sig = (torch.einsum("nhd,nhe->hde", zc, zc) / z.shape[0]).cpu().numpy()
            perm = torch.as_tensor(np.stack([match_groups(Sig[h], g) for h in range(H)]), device=dev)
            # k-means data: k^w / s (s fp16), permuted, grouped -> (H*D/g problems, N, g)
            s = _head_scale(kw)                                                          # (N, 1, 1)
            zk = (kw / s).gather(-1, perm.unsqueeze(0).expand(kw.shape[0], -1, -1))
            Xk = zk.reshape(-1, H * D // g, g).transpose(0, 1).contiguous()
            fk = FK[li].view(-1, H, D).gather(-1, perm.unsqueeze(0).expand(kw.shape[0], -1, -1))
            w2 = (w ** 2).gather(-1, perm).clamp_min(1e-12)                             # fisher_native_coord
            wk = (fk / w2).reshape(-1, H * D // g, g).sum(-1).transpose(0, 1)           # (P, N)
            wk = wk * (s.view(1, -1) ** 2)                                               # ptnorm_weight
            wk = wk / wk.max()
            Xv = V[li].reshape(-1, H * D // g, g).transpose(0, 1).contiguous()
            wv = FV[li].reshape(-1, H * D // g, g).sum(-1).transpose(0, 1)
            wv = wv / wv.max()
            del kw, z, zc, zk, fk
            state["w"][li], state["perm"][li] = w.cpu(), perm.cpu()
            state["k_cb"][li] = weighted_kmeans(Xk, wk, C, iters, seed=seed * 1000 + 2 * li).half().cpu()
            state["v_cb"][li] = weighted_kmeans(Xv, wv, C, iters, seed=seed * 1000 + 2 * li + 1).half().cpu()
            del Xk, wk, Xv, wv
        del K, V, FK, FV
        torch.cuda.empty_cache() if dev.type == "cuda" else None
        if verbose:
            print(f"[tasq] layers {block[0]}-{block[-1]} calibrated in {time.time() - t0:.0f}s", flush=True)
    for p, r in zip(model.parameters(), req):
        p.requires_grad_(r)
    state["calib_sec"] = time.time() - t_all
    return state


# --------------------------------------------------------------------------- codec modules

class TaSQKey(nn.Module):
    """Stands in for self_attn.k_norm: original k_norm, then TaSQ quantize-dequantize (pre-RoPE)."""

    def __init__(self, norm: nn.Module, w, perm, cb, g: int):
        super().__init__()
        self.norm, self.g = norm, g
        self.register_buffer("w", w.float())
        self.register_buffer("perm", perm.long())
        self.register_buffer("inv", torch.argsort(perm.long(), -1))
        self.register_buffer("cb", cb.float())          # fp16-stored entries, compared in fp32

    def forward(self, x):                               # (B, T, H, D)
        k = self.norm(x)
        kw = k.float() * self.w
        s = _head_scale(kw)
        z = (kw / s).gather(-1, self.perm.expand(*kw.shape[:2], -1, -1))
        B, T, H, D = z.shape
        P = H * D // self.g
        zg = z.reshape(B * T, P, self.g).transpose(0, 1)
        idx = _nearest(zg.contiguous(), self.cb)
        q = torch.gather(self.cb, 1, idx.unsqueeze(-1).expand(-1, -1, self.g))
        q = q.transpose(0, 1).reshape(B, T, H, D).gather(-1, self.inv.expand(B, T, -1, -1))
        return (q * s / self.w).to(k.dtype)


class TaSQValue(nn.Module):
    """Stands in for self_attn.v_proj: original projection, then CQ-style quantize-dequantize."""

    def __init__(self, proj: nn.Linear, cb, g: int):
        super().__init__()
        self.proj, self.g = proj, g
        self.register_buffer("cb", cb.float())

    def forward(self, x):
        v = self.proj(x)
        shp = v.shape
        vg = v.float().reshape(-1, shp[-1] // self.g, self.g).transpose(0, 1).contiguous()
        idx = _nearest(vg, self.cb)
        q = torch.gather(self.cb, 1, idx.unsqueeze(-1).expand(-1, -1, self.g))
        return q.transpose(0, 1).reshape(shp).to(v.dtype)


def install(model, state: dict):
    """Swap k_norm / v_proj of every layer for the TaSQ codec. Returns a function that undoes it."""
    dev = next(model.parameters()).device
    undo = []
    for li, layer in enumerate(_layers(model)):
        a = layer.self_attn
        undo.append((a, a.k_norm, a.v_proj))
        a.k_norm = TaSQKey(a.k_norm, state["w"][li], state["perm"][li], state["k_cb"][li], state["g"]).to(dev)
        a.v_proj = TaSQValue(a.v_proj, state["v_cb"][li], state["g"]).to(dev)

    def uninstall():
        for a, kn, vp in undo:
            a.k_norm, a.v_proj = kn, vp
    return uninstall


def codebook_bytes(state: dict) -> int:
    return 2 * (state["k_cb"].numel() + state["v_cb"].numel())
