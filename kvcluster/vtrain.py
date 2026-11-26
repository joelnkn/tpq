"""Trained compact value caches: discrete codes vs low-rank values at equal bits (see PLAN.md).

Two ways to store each attention head's value vector in B bits per token, trained identically
(KL distillation to the unmodified model + LoRA on every linear layer):

  * "vq"       discrete: m chunks x C entries of a shared, fixed table -> m*log2(C) bits/token/head.
               Table init = k-means on the model's values; trained VQ-VAE style (straight-through,
               commitment loss, EMA codebook, dead-entry restarts).
  * "lowrank"  r PCA dims of the value, 4-bit with fixed learned per-channel scales -> r*bits.
               Init = PCA of the model's values + per-channel clip search.

Every token's value is replaced (prompt and generated alike), so the model's own forward pass is
the evaluation: no cache simulator. `bypass()` switches every modification off (= the teacher).
"""
from __future__ import annotations

import contextlib
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kmeans import batched_kmeans

_BYPASS = [False]


@contextlib.contextmanager
def bypass():
    """Inside this block the model is exactly the original (LoRA and value modules off)."""
    prev = _BYPASS[0]
    _BYPASS[0] = True
    try:
        yield
    finally:
        _BYPASS[0] = prev


def load(name: str, dtype=torch.bfloat16, device: str | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation="sdpa").to(device)
    model.config.use_cache = False
    model.eval()
    return model, tok


def dims(model):
    c = getattr(model.config, "text_config", model.config)
    d = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return c.num_hidden_layers, c.num_key_value_heads, d


def value_bits(arm: dict, d: int) -> float:
    """Bits per token per kv head for the value cache."""
    if arm["kind"] == "vq":
        return arm["m"] * math.log2(arm["C"])
    if arm["kind"] == "lowrank":
        return arm["r"] * arm.get("bits", 4)
    return 16 * d


def amp_ctx(device_type: str, dtype):
    if device_type == "cuda" and dtype in (torch.float16, torch.bfloat16):
        return torch.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


# --------------------------------------------------------------------------- modules

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32):
        super().__init__()
        self.base = base
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=dev))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))
        self.scale = alpha / r

    def forward(self, x):
        y = self.base(x)
        if _BYPASS[0]:
            return y
        return y + (F.linear(F.linear(x.to(self.A.dtype), self.A), self.B) * self.scale).to(y.dtype)


class VQValue(nn.Module):
    """Product VQ of the value vector against a shared table (G = n_kv * m sub-tables of C entries)."""

    def __init__(self, inner: nn.Module, n_kv: int, d: int, m: int, C: int,
                 decay: float = 0.99, dead_frac: float = 0.03):
        super().__init__()
        assert d % m == 0
        self.inner, self.n_kv, self.d, self.m, self.C, self.ds = inner, n_kv, d, m, C, d // m
        self.decay, self.dead_frac = decay, dead_frac
        dev = next(inner.parameters()).device
        g = n_kv * m
        self.register_buffer("codebook", torch.zeros(g, C, self.ds, device=dev))
        self.register_buffer("ema_n", torch.ones(g, C, device=dev))
        self.register_buffer("ema_sum", torch.zeros(g, C, self.ds, device=dev))
        self.register_buffer("v_var", torch.ones((), device=dev))
        self.commit = None
        self.usage = None

    def _split(self, v):                       # (N, n_kv*d) -> (G, N, ds)
        n = v.shape[0]
        return v.reshape(n, self.n_kv, self.m, self.ds).permute(1, 2, 0, 3).reshape(-1, n, self.ds)

    def _merge(self, x, n):                     # (G, N, ds) -> (N, n_kv*d)
        return x.reshape(self.n_kv, self.m, n, self.ds).permute(2, 0, 1, 3).reshape(n, -1)

    def _assign(self, x):
        cb = self.codebook
        d2 = (x * x).sum(-1, keepdim=True) - 2 * torch.bmm(x, cb.transpose(1, 2)) + (cb * cb).sum(-1).unsqueeze(1)
        return d2.argmin(-1)

    @torch.no_grad()
    def init_from(self, v: torch.Tensor, tokens_per_step: int, n_iter: int = 20, max_points: int = 32768):
        x = self._split(v.to(self.codebook.device).float())
        if x.shape[1] > max_points:
            x = x[:, torch.randperm(x.shape[1], device=x.device)[:max_points]]
        _, c = batched_kmeans(x, self.C, n_iter=n_iter, init="kmeans++")
        self.codebook.copy_(c)
        cnt = torch.zeros(x.shape[0], self.C, device=x.device).scatter_add_(1, self._assign(x), torch.ones_like(x[..., 0]))
        self.ema_n.copy_(cnt * (tokens_per_step / x.shape[1]))
        self.ema_sum.copy_(c * self.ema_n.unsqueeze(-1))
        self.v_var.copy_(x.var())

    @torch.no_grad()
    def _ema_update(self, x, idx):
        g, n, ds = x.shape
        cnt = torch.zeros(g, self.C, device=x.device).scatter_add_(1, idx, torch.ones_like(x[..., 0]))
        s = torch.zeros(g, self.C, ds, device=x.device).scatter_add_(1, idx.unsqueeze(-1).expand(-1, -1, ds), x)
        self.ema_n.mul_(self.decay).add_(cnt, alpha=1 - self.decay)
        self.ema_sum.mul_(self.decay).add_(s, alpha=1 - self.decay)
        tot = self.ema_n.sum(-1, keepdim=True)
        smoothed = (self.ema_n + 1e-5) / (tot + self.C * 1e-5) * tot
        self.codebook.copy_(self.ema_sum / smoothed.unsqueeze(-1))
        dead = self.ema_n < self.dead_frac * tot / self.C           # restart unused entries
        if dead.any():
            cand = torch.gather(x, 1, torch.randint(0, n, (g, self.C, 1), device=x.device).expand(-1, -1, ds))
            fresh_n = 0.1 * tot / self.C
            self.codebook.copy_(torch.where(dead.unsqueeze(-1), cand, self.codebook))
            self.ema_n.copy_(torch.where(dead, fresh_n.expand_as(self.ema_n), self.ema_n))
            self.ema_sum.copy_(torch.where(dead.unsqueeze(-1), cand * fresh_n.unsqueeze(-1), self.ema_sum))
        self.usage = (cnt > 0).float().mean().item()

    def forward(self, x):
        v = self.inner(x)
        if _BYPASS[0]:
            return v
        shp = v.shape
        with torch.autocast(device_type=v.device.type, enabled=False):
            vs = self._split(v.reshape(-1, shp[-1]).float())
            idx = self._assign(vs)
            q = torch.gather(self.codebook, 1, idx.unsqueeze(-1).expand(-1, -1, self.ds))
            if self.training and torch.is_grad_enabled():
                self.commit = F.mse_loss(vs, q.detach()) / self.v_var
                self._ema_update(vs.detach(), idx)
                out = vs + (q - vs).detach()                         # straight-through
            else:
                out = q
        return self._merge(out, vs.shape[1]).reshape(shp).to(v.dtype)


class LowRankValue(nn.Module):
    """v ~= up(fq(down x + c)) + mu with r dims per kv head, fake-quantized to `bits` (static scales).

    bits >= 16 means no quantization (plain low rank)."""

    def __init__(self, orig: nn.Linear, n_kv: int, d: int, r: int, bits: int = 4):
        super().__init__()
        self.orig, self.n_kv, self.d, self.r, self.bits = orig, n_kv, d, r, bits
        assert bits >= 2, "use bits >= 2 (or 16 for unquantized)"
        self.qmax, self.qmin = 2 ** (bits - 1) - 1, -(2 ** (bits - 1))
        dev = orig.weight.device
        self.down = nn.Parameter(torch.zeros(n_kv * r, orig.in_features, device=dev))
        self.down_b = nn.Parameter(torch.zeros(n_kv * r, device=dev))
        self.up = nn.Parameter(torch.zeros(n_kv, d, r, device=dev))
        self.up_b = nn.Parameter(torch.zeros(n_kv * d, device=dev))
        self.log_s = nn.Parameter(torch.zeros(n_kv * r, device=dev))
        self.commit = None

    def _fq(self, z):
        """Signed grid with a zero level (q * s, q in [-2^(b-1), 2^(b-1) - 1]); STE round.
        (PCA coordinates peak at 0; this beat a symmetric mid-rise grid at 2 bits. Needs bits >= 2.)"""
        s = self.log_s.exp()
        u = (z / s).clamp(self.qmin, self.qmax)
        return (u + (u.round() - u).detach()) * s

    @torch.no_grad()
    def init_from(self, v: torch.Tensor, **_):
        """PCA of the calibration values per head + MSE-optimal per-channel clip."""
        dev = self.down.device
        v = v.to(dev).float()
        W = self.orig.weight.float()
        b = self.orig.bias.float() if self.orig.bias is not None else torch.zeros(W.shape[0], device=dev)
        n_kv, d, r = self.n_kv, self.d, self.r
        zs = []
        for h in range(n_kv):
            vh = v[:, h * d:(h + 1) * d]
            mu = vh.mean(0)
            cov = torch.cov((vh - mu).T)
            evals, evecs = torch.linalg.eigh(cov)
            U = evecs[:, evals.argsort(descending=True)[:r]]              # (d, r)
            self.down[h * r:(h + 1) * r] = U.T @ W[h * d:(h + 1) * d]
            self.down_b[h * r:(h + 1) * r] = U.T @ (b[h * d:(h + 1) * d] - mu)
            self.up[h] = U
            self.up_b[h * d:(h + 1) * d] = mu
            zs.append((vh - mu) @ U)
        z = torch.cat(zs, 1)                                              # (N, n_kv*r)
        amax = z.abs().amax(0).clamp_min(1e-6)
        half = 2 ** (self.bits - 1)
        best, best_err = amax / half, torch.full_like(amax, float("inf"))
        for frac in torch.linspace(0.1, 1.0, 37):
            s = frac * amax / half
            err = ((z / s).clamp(self.qmin, self.qmax).round() * s - z).pow(2).mean(0)
            better = err < best_err
            best, best_err = torch.where(better, s, best), torch.where(better, err, best_err)
        self.log_s.copy_(best.log())

    def forward(self, x):
        if _BYPASS[0]:
            return self.orig(x)
        z = F.linear(x, self.down.to(x.dtype), self.down_b.to(x.dtype))
        with torch.autocast(device_type=x.device.type, enabled=False):
            zq = (self._fq(z.float()) if self.bits < 16 else z.float()).view(*z.shape[:-1], self.n_kv, self.r)
            v = torch.einsum("...kr,kdr->...kd", zq, self.up).reshape(*z.shape[:-1], -1) + self.up_b
        return v.to(x.dtype)


# --------------------------------------------------------------------------- build

@torch.no_grad()
def collect_values(model, chunks: torch.Tensor, batch: int = 4, max_tokens: int = 65536):
    """Original v_proj outputs per layer on calibration chunks -> {layer: (N, n_kv*d) fp32 cpu}."""
    layers = model.model.layers
    outs = {i: [] for i in range(len(layers))}
    hooks = [l.self_attn.v_proj.register_forward_hook(
        lambda m, i, o, li=li: outs[li].append(o.reshape(-1, o.shape[-1]).float().cpu()))
        for li, l in enumerate(layers)]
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


def build(model, arm: dict, calib: dict, lora_r: int = 16, tokens_per_step: int = 16384):
    """Freeze the model, add LoRA everywhere and the arm's value module in every layer."""
    _, n_kv, d = dims(model)
    for p in model.parameters():
        p.requires_grad_(False)
    vmods = []
    for li, layer in enumerate(model.model.layers):
        skip_v = arm["kind"] == "lowrank"
        targets = [(n, m) for n, m in layer.named_modules() if isinstance(m, nn.Linear)]
        for name, lin in targets:
            if skip_v and name.endswith("v_proj"):
                continue
            parent = layer.get_submodule(name.rsplit(".", 1)[0]) if "." in name else layer
            setattr(parent, name.rsplit(".", 1)[-1], LoRALinear(lin, r=lora_r))
        attn = layer.self_attn
        if arm["kind"] == "vq":
            mod = VQValue(attn.v_proj, n_kv, d, arm["m"], arm["C"])
        elif arm["kind"] == "lowrank":
            mod = LowRankValue(attn.v_proj, n_kv, d, arm["r"], arm.get("bits", 4))
        else:
            raise ValueError(arm)
        mod.init_from(calib[li], tokens_per_step=tokens_per_step)
        attn.v_proj = mod
        vmods.append(mod)
    for m in vmods:  # value-module parameters are trainable; the wrapped originals stay frozen
        for n, p in m.named_parameters(recurse=False):
            p.requires_grad_(True)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return vmods, n_train


def trainable_state(model):
    """LoRA + value-module parameters and buffers (small), for saving."""
    keep = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    keep.update({n: b.detach().cpu() for n, b in model.named_buffers()
                 if n.rsplit(".", 1)[-1] in ("codebook", "ema_n", "ema_sum", "v_var")})
    return keep


# --------------------------------------------------------------------------- data

def token_chunks(tok, n_tokens: int, seq_len: int = 1024, source: str = "c4", seed: int = 0) -> torch.Tensor:
    """Packed (n, seq_len) training chunks; documents joined with EOS."""
    from datasets import load_dataset
    if source == "c4":
        # one named C4 shard (~350k web documents): streams sequentially, no dataset-wide file listing.
        # Different seeds read different shards.
        ds = load_dataset("allenai/c4", data_files=f"en/c4-train.{seed:05d}-of-01024.json.gz",
                          split="train", streaming=True)
    elif source == "wikitext2":  # tiny, for local smoke tests only
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    else:
        raise ValueError(source)
    eos = tok.eos_token_id
    parts, have, batch = [], 0, []

    def flush():
        nonlocal have
        for ids in tok(batch, add_special_tokens=False).input_ids:
            t = torch.tensor(ids + [eos], dtype=torch.int32)
            parts.append(t)
            have += t.numel()
        batch.clear()

    for ex in ds:
        if ex["text"].strip():
            batch.append(ex["text"])
        if len(batch) == 256:
            flush()
            if have >= n_tokens:
                break
    if batch and have < n_tokens:
        flush()
    flat = torch.cat(parts)[: (min(have, n_tokens) // seq_len) * seq_len]
    return flat.view(-1, seq_len).long()


# --------------------------------------------------------------------------- train

def kl_to_teacher(s_logits, t_logits, chunk: int = 256):
    """Mean over tokens of KL(teacher || student)."""
    b, t, _ = s_logits.shape
    tot = 0.0
    for i in range(0, t, chunk):
        sl = s_logits[:, i:i + chunk].float().log_softmax(-1)
        tl = t_logits[:, i:i + chunk].float().log_softmax(-1)
        tot = tot + (tl.exp() * (tl - sl)).sum()
    return tot / (b * t)


def train(model, chunks: torch.Tensor, vmods, micro_bs: int = 4, accum: int = 4, lr: float = 2e-4,
          beta: float = 0.1, warmup: int = 30, amp_dtype=torch.bfloat16, log_every: int = 25, max_steps=None):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    n_steps = len(chunks) // (micro_bs * accum)
    if max_steps:
        n_steps = min(n_steps, max_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) *
                                              (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, n_steps))))))
    dev = model.device
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and amp_dtype == torch.float16))
    model.train()
    log, i, t0 = [], 0, time.time()
    for step in range(n_steps):
        kl_acc = cm_acc = 0.0
        for _ in range(accum):
            ids = chunks[i:i + micro_bs].to(dev)
            i += micro_bs
            with amp_ctx(dev.type, amp_dtype):
                with torch.no_grad(), bypass():
                    t_logits = model(ids).logits
                s_logits = model(ids).logits
                kl = kl_to_teacher(s_logits, t_logits)
                cms = [m.commit for m in vmods if m.commit is not None]
                commit = torch.stack(cms).mean() if cms else torch.zeros((), device=dev)
                loss = (kl + beta * commit) / accum
            scaler.scale(loss).backward()
            kl_acc += kl.item() / accum
            cm_acc += commit.item() / accum
            del t_logits, s_logits
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        usage = [m.usage for m in vmods if getattr(m, "usage", None) is not None]
        rec = {"step": step + 1, "kl": kl_acc, "commit": cm_acc, "grad_norm": gn, "lr": sched.get_last_lr()[0],
               "code_usage": sum(usage) / len(usage) if usage else None,
               "tok_per_s": i * chunks.shape[1] / (time.time() - t0)}
        log.append(rec)
        if (step + 1) % log_every == 0 or step == 0 or step + 1 == n_steps:
            eta = (n_steps - step - 1) * (time.time() - t0) / (step + 1) / 60
            print(f"step {step + 1}/{n_steps}  kl {kl_acc:.4f}  commit {cm_acc:.3f}  gnorm {gn:.2f}"
                  + (f"  usage {rec['code_usage']:.2f}" if usage else "")
                  + f"  {rec['tok_per_s']:.0f} tok/s  ETA {eta:.1f} min", flush=True)
    model.eval()
    return log


# --------------------------------------------------------------------------- eval

@torch.no_grad()
def eval_windows(model, windows, amp_dtype=torch.bfloat16, chunk: int = 512):
    """Per window: student NLL, teacher NLL, KL(teacher || student) (means over predicted tokens)."""
    out = {"nll": [], "t_nll": [], "kl": []}
    dev = model.device
    for w in windows:
        ids = w.to(dev)
        with amp_ctx(dev.type, amp_dtype):
            with bypass():
                tl = model(ids).logits[:, :-1]
            sl = model(ids).logits[:, :-1]
        tgt = ids[:, 1:]
        n, tn, kl = 0.0, 0.0, 0.0
        for i in range(0, tgt.shape[1], chunk):
            s = sl[:, i:i + chunk].float().log_softmax(-1)
            t = tl[:, i:i + chunk].float().log_softmax(-1)
            g = tgt[:, i:i + chunk].unsqueeze(-1)
            n += -s.gather(-1, g).sum().item()
            tn += -t.gather(-1, g).sum().item()
            kl += (t.exp() * (t - s)).sum().item()
        k = tgt.numel()
        out["nll"].append(n / k)
        out["t_nll"].append(tn / k)
        out["kl"].append(kl / k)
    return out


def paired_ci(a, b, n_boot: int = 5000, seed: int = 0):
    """Mean of a - b over windows with a 95% bootstrap interval (resampling windows)."""
    a, b = torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)
    d = a - b
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(d), (n_boot, len(d)), generator=g)
    boots = d[idx].mean(1)
    return d.mean().item(), boots.quantile(0.025).item(), boots.quantile(0.975).item()


def load_mc(task: str, n: int = 500, seed: int = 0):
    """Multiple-choice items (context, [choices], label). Returns [] if the dataset can't load."""
    from datasets import load_dataset
    try:
        if task == "arc_easy":
            ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
            items = [(f"Question: {e['question']}\nAnswer:", [" " + c for c in e["choices"]["text"]],
                      e["choices"]["label"].index(e["answerKey"])) for e in ds]
        elif task == "hellaswag":
            ds = load_dataset("Rowan/hellaswag", split="validation")
            items = [(e["ctx"], [" " + c for c in e["endings"]], int(e["label"])) for e in ds]
        else:
            raise ValueError(task)
    except Exception as e:  # noqa: BLE001
        print(f"[vtrain] skipping {task}: {type(e).__name__}: {e}")
        return []
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(items), generator=g)[:n].tolist()
    return [items[i] for i in order]


@torch.no_grad()
def mc_accuracy(model, tok, items, amp_dtype=torch.bfloat16):
    """Zero-shot accuracy, choices scored by mean log-prob per choice token."""
    if not items:
        return None
    dev = model.device
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    hits = 0
    for ctx, choices, label in items:
        c_ids = tok(ctx, add_special_tokens=False).input_ids
        seqs = [c_ids + tok(ch, add_special_tokens=False).input_ids for ch in choices]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = torch.tensor(s)
            mask[j, :len(s)] = 1
        with amp_ctx(dev.type, amp_dtype):
            lp = model(ids.to(dev), attention_mask=mask.to(dev)).logits.float().log_softmax(-1)
        scores = []
        for j, s in enumerate(seqs):
            pos = torch.arange(len(c_ids), len(s), device=dev)
            scores.append(lp[j, pos - 1, torch.tensor(s[len(c_ids):], device=dev)].mean().item())
        hits += int(max(range(len(scores)), key=scores.__getitem__) == label)
    return hits / len(items)
