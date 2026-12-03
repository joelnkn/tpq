"""Trained KV bottleneck, Transformer-FSQ style: FSQ vs learned product VQ at equal bytes (see PLAN.md).

Per layer, the input to k_proj/v_proj (residual after input_layernorm) is encoded to one code per
token, shared by K, V and all KV heads, then decoded linearly to [k; v]:

    z = Q(E x + b_e)          Q = FSQ (L levels/coord)  or  product VQ (m chunks x C entries)
    [k; v] = D z + b_d        k then goes through the model's own k_norm and RoPE

Only E, D (and the VQ codebooks, by EMA) change; the backbone is frozen. `bypass()` restores the
original model exactly (used for fp16 reference evals). The cache that HF keeps during generation
holds the decoded k/v, i.e. exactly what decoding the stored codes would give.
"""
from __future__ import annotations

import contextlib
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kmeans import _kmeanspp, batched_kmeans

_BYPASS = [False]


@contextlib.contextmanager
def bypass():
    """Inside this block the model is exactly the original (bottlenecks off)."""
    prev = _BYPASS[0]
    _BYPASS[0] = True
    try:
        yield
    finally:
        _BYPASS[0] = prev


def dims(model):
    c = getattr(model.config, "text_config", model.config)
    d = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return dict(n_layers=c.num_hidden_layers, n_kv=c.num_key_value_heads, d=d, hidden=c.hidden_size)


def fp16_bytes(model) -> int:
    """K + V bytes per token per layer at fp16."""
    m = dims(model)
    return 2 * m["n_kv"] * m["d"] * 2


def make_spec(model, quant: str, ratio: float, L: int = 16, C: int = 256, ds: int = 2) -> dict:
    """Bottleneck geometry for a compression ratio vs fp16 K+V (bits must come out integral)."""
    bits = fp16_bytes(model) * 8 / ratio
    if quant == "fsq":
        G = bits / math.log2(L)
        assert G == int(G), f"{bits} bits not divisible by log2(L={L})"
        return dict(quant="fsq", ratio=ratio, bits=int(bits), G=int(G), L=L)
    if quant == "vq":
        # m = floor(budget / bits per chunk). When log2(C) does not divide the budget (e.g. C=4096 at
        # 2048 bits) the run is slightly under budget (PLAN.md F6); bits_used / ratio_actual record it.
        b = math.log2(C)
        assert b == int(b), f"C={C} must be a power of two"
        m = int(bits // b)
        used = int(m * b)
        assert (bits - used) / bits < 0.01, f"C={C}: {used}/{bits:g} bits is >1% under budget"
        return dict(quant="vq", ratio=ratio, bits=int(bits), G=m * ds, m=m, ds=ds, C=C,
                    bits_used=used, ratio_actual=fp16_bytes(model) * 8 / used)
    if quant == "pq":  # post-hoc baseline: product VQ directly on the model's own [k; v], nothing trained
        m = bits / math.log2(C)
        dm = dims(model)
        kv = 2 * dm["n_kv"] * dm["d"]
        assert m == int(m) and kv % int(m) == 0, f"[k;v] width {kv} not divisible into {m} chunks"
        return dict(quant="pq", ratio=ratio, bits=int(bits), G=kv, m=int(m), ds=kv // int(m), C=C)
    raise ValueError(quant)


# --------------------------------------------------------------------------- quantizers

class FSQ(nn.Module):
    """Finite scalar quantization (Mentzer et al. 2023): tanh bound, round, straight-through."""

    def __init__(self, G: int, L: int = 16, eps: float = 1e-3):
        super().__init__()
        self.G, self.L = G, L
        self.half = (L - 1) * (1 + eps) / 2
        self.offset = 0.5 if L % 2 == 0 else 0.0
        self.shift = math.atanh(self.offset / self.half)
        self.width = L // 2
        self.aux = None
        self.usage = None
        self.track_usage = True
        # init scale: pre-tanh std such that 1 std lands at a third of the range (paper's init)
        self.init_std = math.atanh(1 / 3)

    def forward(self, u):
        z = torch.tanh(u + self.shift) * self.half - self.offset
        q = z + (z.round() - z).detach()
        if not self.training and self.track_usage:
            with torch.no_grad():  # fraction of the L levels in use, averaged over coordinates
                lv = (q.detach().reshape(-1, self.G) + self.L // 2).long().clamp(0, self.L - 1)
                hit = torch.zeros(self.G, self.L, device=u.device).scatter_(1, lv.T, 1.0)
                self.usage = hit.mean().item()
        return q / self.width


class ProductVQ(nn.Module):
    """m independent codebooks of C entries over ds-dim chunks. EMA updates, dead-entry restarts,
    commitment loss, straight-through gradient to the encoder."""

    def __init__(self, m: int, ds: int, C: int, decay: float = 0.99, dead_frac: float = 0.03,
                 beta: float = 0.25, assign_chunk: int = 2048):
        super().__init__()
        self.m, self.ds, self.C, self.G = m, ds, C, m * ds
        if m * C * assign_chunk > 2 ** 28:     # keep the (m, chunk, C) distance tensor <= 1 GB (large C)
            assign_chunk = max(1, 2 ** 28 // (m * C))
        self.decay, self.dead_frac, self.beta, self.assign_chunk = decay, dead_frac, beta, assign_chunk
        self.register_buffer("codebook", torch.zeros(m, C, ds))
        self.register_buffer("ema_n", torch.ones(m, C))
        self.register_buffer("ema_sum", torch.zeros(m, C, ds))
        self.aux = None
        self.usage = None
        self.init_std = 1.0
        self.track_usage = True
        self.frozen = False                    # True: keep the k-means init codebook (no EMA, no restarts)

    def _split(self, u):                       # (..., m*ds) -> (m, N, ds)
        return u.reshape(-1, self.m, self.ds).transpose(0, 1)

    @torch.no_grad()
    def _assign(self, x):                      # (m, N, ds) -> (m, N)
        cb = self.codebook
        cb2 = (cb * cb).sum(-1).unsqueeze(1)   # (m, 1, C)
        out = []
        for i in range(0, x.shape[1], self.assign_chunk):
            xs = x[:, i:i + self.assign_chunk]
            out.append((cb2 - 2 * torch.bmm(xs, cb.transpose(1, 2))).argmin(-1))
        return torch.cat(out, 1)

    @torch.no_grad()
    def init_from(self, u, n_per_update: int, n_iter: int = 20, max_points: int = 16384, seed: int = 0,
                  max_elems: int = 2 ** 28):
        x = self._split(u.float())
        g = torch.Generator(device=x.device).manual_seed(seed)
        big = self.C > 1024                                       # F6 (C=4096); C<=1024 runs are unchanged
        if big:
            max_points = max(max_points, 8 * self.C)
        if x.shape[1] > max_points:
            x = x[:, torch.randperm(x.shape[1], device=x.device, generator=g)[:max_points]]
        x = x.contiguous()
        grp = max(1, max_elems // (x.shape[1] * self.C))         # k-means holds (grp, P, C) tensors
        if big:  # k-means++ is sequential in C: seed all m chunk groups in one batched pass, then Lloyd per group
            seeds = _kmeanspp(x, self.C)
            c = torch.cat([batched_kmeans(x[i:i + grp], self.C, n_iter=n_iter, init=seeds[i:i + grp])[1]
                           for i in range(0, self.m, grp)])
        else:
            c = torch.cat([batched_kmeans(x[i:i + grp], self.C, n_iter=n_iter, init="kmeans++")[1]
                           for i in range(0, self.m, grp)])
        self.codebook.copy_(c)
        idx = self._assign(x)
        cnt = torch.zeros(self.m, self.C, device=x.device).scatter_add_(1, idx, torch.ones_like(x[..., 0]))
        self.ema_n.copy_(cnt * (n_per_update / x.shape[1]))
        self.ema_sum.copy_(c * self.ema_n.unsqueeze(-1))

    @torch.no_grad()
    def _ema_update(self, x, idx):
        m, n, ds = x.shape
        cnt = torch.zeros(m, self.C, device=x.device).scatter_add_(1, idx, torch.ones_like(x[..., 0]))
        s = torch.zeros(m, self.C, ds, device=x.device).scatter_add_(1, idx.unsqueeze(-1).expand(-1, -1, ds), x)
        self.ema_n.mul_(self.decay).add_(cnt, alpha=1 - self.decay)
        self.ema_sum.mul_(self.decay).add_(s, alpha=1 - self.decay)
        tot = self.ema_n.sum(-1, keepdim=True)
        smoothed = (self.ema_n + 1e-5) / (tot + self.C * 1e-5) * tot
        self.codebook.copy_(self.ema_sum / smoothed.unsqueeze(-1))
        dead = self.ema_n < self.dead_frac * tot / self.C
        if dead.any():  # restart unused entries at random current latents
            cand = torch.gather(x, 1, torch.randint(0, n, (m, self.C, 1), device=x.device).expand(-1, -1, ds))
            fresh = (0.1 * tot / self.C).expand_as(self.ema_n)
            self.codebook.copy_(torch.where(dead.unsqueeze(-1), cand, self.codebook))
            self.ema_n.copy_(torch.where(dead, fresh, self.ema_n))
            self.ema_sum.copy_(torch.where(dead.unsqueeze(-1), cand * fresh.unsqueeze(-1), self.ema_sum))

    def forward(self, u):
        shp = u.shape
        x = self._split(u)
        idx = self._assign(x)
        q = torch.gather(self.codebook, 1, idx.unsqueeze(-1).expand(-1, -1, self.ds))
        if self.track_usage:
            with torch.no_grad():
                used = torch.zeros(self.m, self.C, device=u.device).scatter_(1, idx, 1.0)
                self.usage = used.mean().item()
        if self.training and torch.is_grad_enabled():
            self.aux = self.beta * F.mse_loss(x, q.detach())
            if not self.frozen:
                self._ema_update(x.detach(), idx)
            out = x + (q - x).detach()
        else:
            self.aux = None
            out = q
        return out.transpose(0, 1).reshape(shp)


# --------------------------------------------------------------------------- bottleneck

class KVBottleneck(nn.Module):
    def __init__(self, hidden: int, n_k: int, n_v: int, quant: nn.Module):
        super().__init__()
        self.n_k = n_k
        self.enc = nn.Linear(hidden, quant.G)
        self.dec = nn.Linear(quant.G, n_k + n_v)
        self.quant = quant
        self._x = self._kv = None  # k_proj computes, v_proj (same input) reuses

    def forward(self, x):
        if self._x is x:
            kv = self._kv
            self._x = self._kv = None
            return kv
        with torch.autocast(device_type=x.device.type, enabled=False):
            kv = self.dec(self.quant(self.enc(x.float())))
        kv = kv.to(x.dtype)
        self._x, self._kv = x, kv
        return kv


class _Proj(nn.Module):
    """Stands in for k_proj / v_proj: the matching slice of the bottleneck output."""

    def __init__(self, bn: KVBottleneck, orig: nn.Linear, which: str):
        super().__init__()
        object.__setattr__(self, "bn", bn)  # registered once, on the attention module
        self.orig, self.which = orig, which

    def forward(self, x):
        if _BYPASS[0]:
            return self.orig(x)
        kv = self.bn(x)
        return kv[..., :self.bn.n_k] if self.which == "k" else kv[..., self.bn.n_k:]


def _attn_layers(model):
    return [l.self_attn for l in model.model.layers]


@torch.no_grad()
def collect_inputs(model, chunks: torch.Tensor, max_tokens: int = 32768, batch: int = 4):
    """Original k_proj inputs per layer -> {layer: (N, hidden) fp32 on cpu}."""
    attns = _attn_layers(model)
    outs = {i: [] for i in range(len(attns))}
    hooks = [a.k_proj.register_forward_pre_hook(
        lambda mod, args, li=li: outs[li].append(args[0].reshape(-1, args[0].shape[-1]).float().cpu()))
        for li, a in enumerate(attns)]
    try:
        with bypass():
            for i in range(0, len(chunks), batch):
                model(chunks[i:i + batch].to(model.device), logits_to_keep=1)
                if sum(x.shape[0] for x in outs[0]) >= max_tokens:
                    break
    finally:
        for h in hooks:
            h.remove()
    return {li: torch.cat(v)[:max_tokens] for li, v in outs.items()}


@torch.no_grad()
def init_bottleneck(bn: KVBottleneck, x: torch.Tensor, k_orig: nn.Linear, v_orig: nn.Linear,
                    n_per_update: int, ridge: float = 1.0, seed: int = 0, post_hoc: bool = False):
    """PCA encoder (per-direction scaled; random orthonormal mixing if wider than hidden),
    k-means codebooks (VQ), ridge-regression decoder onto the original [k; v]."""
    dev = bn.enc.weight.device
    x = x.to(dev).float()
    n, h = x.shape
    if post_hoc:  # encoder = the model's own k_proj/v_proj, decoder = identity; only k-means is fit
        W = torch.cat([k_orig.weight, v_orig.weight]).float()
        b = torch.cat([k_orig.bias if k_orig.bias is not None else torch.zeros(k_orig.out_features, device=dev),
                       v_orig.bias if v_orig.bias is not None else torch.zeros(v_orig.out_features, device=dev)]).float()
        bn.enc.weight.copy_(W)
        bn.enc.bias.copy_(b)
        bn.dec.weight.copy_(torch.eye(W.shape[0], device=dev))
        bn.dec.bias.zero_()
        y = x @ W.T + b
        bn.quant.init_from(y, n_per_update=n_per_update, seed=seed)
        was = bn.quant.training
        bn.quant.eval()
        z = bn.quant(y)
        bn.quant.train(was)
        return ((z - y).pow(2).sum() / y.pow(2).sum()).item()
    G = bn.quant.G
    mu = x.mean(0)
    xc = x - mu
    evals, evecs = torch.linalg.eigh(xc.T @ xc / n)
    order = evals.argsort(descending=True)
    k = min(G, h)
    P = evecs[:, order[:k]].T                                   # (k, h)
    std = evals[order[:k]].clamp_min(1e-8).sqrt()
    W = P / std[:, None] * bn.quant.init_std                    # each coord ~ init_std
    if G > k:
        g = torch.Generator(device="cpu").manual_seed(seed)
        R, _ = torch.linalg.qr(torch.randn(G, k, generator=g))
        W = (R.to(dev) * math.sqrt(G / k)) @ W
    bn.enc.weight.copy_(W)
    bn.enc.bias.copy_(-W @ mu)
    u = x @ W.T + bn.enc.bias
    if isinstance(bn.quant, ProductVQ):
        bn.quant.init_from(u, n_per_update=n_per_update, seed=seed)
    was = bn.quant.training
    bn.quant.eval()
    z = bn.quant(u)
    bn.quant.train(was)
    y = torch.cat([F.linear(x, k_orig.weight.float(), None if k_orig.bias is None else k_orig.bias.float()),
                   F.linear(x, v_orig.weight.float(), None if v_orig.bias is None else v_orig.bias.float())], 1)
    z1 = torch.cat([z, torch.ones(n, 1, device=dev)], 1)
    A = z1.T @ z1 + ridge * torch.eye(G + 1, device=dev)
    D = torch.linalg.solve(A, z1.T @ y)                         # (G+1, out)
    bn.dec.weight.copy_(D[:-1].T)
    bn.dec.bias.copy_(D[-1])
    rel = ((z1 @ D - y).pow(2).sum() / y.pow(2).sum()).item()
    return rel                                                  # relative reconstruction error of [k; v]


def make_quant(spec: dict, beta: float = 0.25):
    if spec["quant"] == "fsq":
        return FSQ(spec["G"], spec["L"])
    return ProductVQ(spec["m"], spec["ds"], spec["C"], beta=beta)


def install(model, spec: dict, calib: dict | None = None, n_per_update: int = 4096, beta: float = 0.25,
            seed: int = 0, verbose: bool = True):
    """Freeze the model and put a bottleneck in every layer. With `calib`, closed-form init;
    without, shapes only (then load_state)."""
    for p in model.parameters():
        p.requires_grad_(False)
    dm = dims(model)
    dev = next(model.parameters()).device
    bns, errs = [], []
    for li, attn in enumerate(_attn_layers(model)):
        k_orig, v_orig = attn.k_proj, attn.v_proj
        if isinstance(k_orig, _Proj):
            raise RuntimeError("bottleneck already installed")
        bn = KVBottleneck(dm["hidden"], k_orig.out_features, v_orig.out_features, make_quant(spec, beta)).to(dev)
        if calib is not None:
            errs.append(init_bottleneck(bn, calib[li], k_orig, v_orig, n_per_update, seed=seed + li,
                                        post_hoc=spec["quant"] == "pq"))
        bn.train(model.training)
        attn.kv_bottleneck = bn
        attn.k_proj = _Proj(bn, k_orig, "k")
        attn.v_proj = _Proj(bn, v_orig, "v")
        bns.append(bn)
    for bn in bns:
        for p in bn.parameters():
            p.requires_grad_(True)
    if verbose and errs:
        print(f"[kvb] init rel. [k;v] error per layer: mean {sum(errs) / len(errs):.3f}, "
              f"min {min(errs):.3f}, max {max(errs):.3f}", flush=True)
    return bns, errs


def bottleneck_state(bns):
    return [{k: v.detach().cpu() for k, v in bn.state_dict().items()} for bn in bns]


def load_state(bns, states):
    for bn, st in zip(bns, states):
        bn.load_state_dict(st)


# --------------------------------------------------------------------------- data

def pack(tok, texts, n_tokens: int, seq_len: int = 1024) -> torch.Tensor:
    """Pack an iterable of documents (joined with EOS) into (n, seq_len) token rows."""
    eos = tok.eos_token_id
    parts, have, batch = [], 0, []

    def flush():
        nonlocal have
        for ids in tok(batch, add_special_tokens=False).input_ids:
            t = torch.tensor(ids + [eos], dtype=torch.int32)
            parts.append(t)
            have += t.numel()
        batch.clear()

    for text in texts:
        if text.strip():
            batch.append(text)
        if len(batch) == 256:
            flush()
            if have >= n_tokens:
                break
    if batch and have < n_tokens:
        flush()
    flat = torch.cat(parts)[: (min(have, n_tokens) // seq_len) * seq_len]
    return flat.view(-1, seq_len).long()


def c4_texts(split: str = "train", shard: int = 0):
    """Documents from one C4 `en` shard, downloaded once into the HF cache (works offline after)."""
    import gzip
    import json
    from huggingface_hub import hf_hub_download
    fname = (f"en/c4-train.{shard:05d}-of-01024.json.gz" if split == "train"
             else f"en/c4-validation.{shard:05d}-of-00008.json.gz")
    path = hf_hub_download("allenai/c4", fname, repo_type="dataset")
    with gzip.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)["text"]


def wikitext_windows(tok, seq_len: int = 1024, n: int = 64):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]
    k = min(n, ids.numel() // seq_len)
    return ids[: k * seq_len].view(k, seq_len)


def pg19_windows(tok, seq_len: int = 8192, n: int = 16, per_book: int = 2):
    from datasets import load_dataset
    ds = load_dataset("emozilla/pg19-test", split="test")
    out = []
    for ex in ds:
        ids = tok(ex["text"], return_tensors="pt").input_ids[0]
        for j in range(min(per_book, ids.numel() // seq_len)):
            out.append(ids[j * seq_len:(j + 1) * seq_len])
        if len(out) >= n:
            break
    return torch.stack(out[:n])


def make_evalsets(tok, names, n_c4: int = 128, n_wiki: int = 64, n_pg19: int = 16, pg19_len: int = 8192) -> dict:
    """The held-out eval sets every run uses (same windows for every run): name -> (windows, bytes or None)."""
    evalsets = {}
    if "c4" in names:
        w = pack(tok, c4_texts("validation", 0), n_c4 * 1024 + 1024, 1024)[:n_c4]
        evalsets["c4"] = (w, window_bytes(tok, w))
    if "wikitext" in names:
        evalsets["wikitext"] = (wikitext_windows(tok, 1024, n_wiki), None)
    if "pg19" in names:
        evalsets["pg19"] = (pg19_windows(tok, pg19_len, n_pg19), None)
    return evalsets


# --------------------------------------------------------------------------- train

def train(model, chunks: torch.Tensor, bns, micro_bs: int = 4, accum: int = 4, lr: float = 1e-5,
          wd: float = 0.28, warmup_frac: float = 0.05, amp_dtype=torch.bfloat16, log_every: int = 25):
    """LM loss, frozen backbone, AdamW + warmup/cosine (Transformer-FSQ recipe)."""
    decay = [bn.enc.weight for bn in bns] + [bn.dec.weight for bn in bns]
    no_decay = [bn.enc.bias for bn in bns] + [bn.dec.bias for bn in bns]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95))
    n_steps = len(chunks) // (micro_bs * accum)
    warm = max(1, int(warmup_frac * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, n_steps - warm))))
    dev = next(model.parameters()).device
    params = decay + no_decay
    model.train()
    log, i, t0 = [], 0, time.time()
    for step in range(n_steps):
        lm_acc = aux_acc = 0.0
        for _ in range(accum):
            ids = chunks[i:i + micro_bs].to(dev)
            i += micro_bs
            with torch.autocast(dev.type, dtype=amp_dtype, enabled=dev.type == "cuda"):
                lm = model(ids, labels=ids).loss
            auxs = [bn.quant.aux for bn in bns if bn.quant.aux is not None]
            aux = torch.stack(auxs).mean() if auxs else torch.zeros((), device=dev)
            ((lm + aux) / accum).backward()
            lm_acc += lm.item() / accum
            aux_acc += aux.item() / accum
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        usage = [bn.quant.usage for bn in bns if bn.quant.usage is not None]
        rec = {"step": step + 1, "lm": lm_acc, "aux": aux_acc, "grad_norm": gn, "lr": sched.get_last_lr()[0],
               "code_usage": sum(usage) / len(usage) if usage else None,
               "tok_per_s": i * chunks.shape[1] / (time.time() - t0)}
        log.append(rec)
        if (step + 1) % log_every == 0 or step == 0 or step + 1 == n_steps:
            eta = (n_steps - step - 1) * (time.time() - t0) / (step + 1) / 60
            print(f"step {step + 1}/{n_steps}  lm {lm_acc:.4f}  aux {aux_acc:.4f}  gnorm {gn:.2f}"
                  + (f"  usage {rec['code_usage']:.2f}" if usage else "")
                  + f"  {rec['tok_per_s']:.0f} tok/s  ETA {eta:.1f} min", flush=True)
    model.eval()
    return log


# --------------------------------------------------------------------------- eval

@torch.no_grad()
def window_nll(model, windows: torch.Tensor, amp_dtype=torch.bfloat16, head_chunk: int = 1024, batch: int = 1):
    """Per-window summed NLL (nats) and token count. lm_head applied in chunks (long windows)."""
    dev = next(model.parameters()).device
    sums, counts = [], []
    for i in range(0, len(windows), batch):
        ids = windows[i:i + batch].to(dev)
        with torch.autocast(dev.type, dtype=amp_dtype, enabled=dev.type == "cuda"):
            h = model.model(ids).last_hidden_state[:, :-1]
            tgt = ids[:, 1:]
            s = torch.zeros(ids.shape[0], device=dev)
            for j in range(0, tgt.shape[1], head_chunk):
                lg = model.lm_head(h[:, j:j + head_chunk]).float()
                s += F.cross_entropy(lg.transpose(1, 2), tgt[:, j:j + head_chunk], reduction="none").sum(1)
        sums += s.tolist()
        counts += [tgt.shape[1]] * ids.shape[0]
    return sums, counts


def window_bytes(tok, windows: torch.Tensor):
    """UTF-8 bytes of the predicted tokens of each window (for bits per byte)."""
    return [len(tok.decode(w[1:].tolist()).encode("utf-8")) for w in windows]


def evaluate(model, evalsets: dict, bns=None):
    """evalsets: name -> (windows, bytes or None). Returns per-set summary + per-window values."""
    out = {}
    for name, (wins, nbytes) in evalsets.items():
        t0 = time.time()
        s, c = window_nll(model, wins)
        r = {"nll": sum(s) / sum(c), "ppl": math.exp(sum(s) / sum(c)), "win_nll": [a / b for a, b in zip(s, c)],
             "n_windows": len(s), "seq_len": int(wins.shape[1]), "sec": time.time() - t0}
        if nbytes is not None:
            r["bpb"] = sum(s) / math.log(2) / sum(nbytes)
            r["win_bpb"] = [a / math.log(2) / b for a, b in zip(s, nbytes)]
        if bns:
            u = [bn.quant.usage for bn in bns if bn.quant.usage is not None]
            r["code_usage"] = sum(u) / len(u) if u else None
        out[name] = r
        print(f"[kvb] {name}: nll {r['nll']:.4f} ppl {r['ppl']:.3f}"
              + (f" bpb {r['bpb']:.4f}" if "bpb" in r else "") + f"  ({r['sec']:.0f}s)", flush=True)
    return out


def paired_ci(a, b, n_boot: int = 10000, seed: int = 0):
    """Mean of a - b over paired items with a 95% bootstrap interval."""
    a, b = torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)
    d = a - b
    g = torch.Generator().manual_seed(seed)
    boots = d[torch.randint(0, len(d), (n_boot, len(d)), generator=g)].mean(1)
    return d.mean().item(), boots.quantile(0.025).item(), boots.quantile(0.975).item()
