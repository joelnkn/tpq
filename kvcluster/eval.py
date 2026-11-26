"""Model loading, data, perplexity evaluation and sweeps."""
from __future__ import annotations

import gc
import itertools
import math
import time
from typing import Iterable

import torch
import torch.nn.functional as F
import tqdm.auto as tqdm

from .attention import ATTN_NAME, compression, register_attention
from .costs import cost_ratios, model_dims


# --------------------------------------------------------------------------- model

def load_model(name: str = "Qwen/Qwen2.5-0.5B", dtype=torch.float16, device_map="auto"):
    """Load a causal LM with the kvcluster attention installed."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    register_attention()
    if device_map == "auto" and not torch.cuda.is_available() and torch.backends.mps.is_available():
        device_map = "mps"  # Apple silicon: ~3x faster than CPU, same numbers in our tests
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=dtype, device_map=device_map, attn_implementation=ATTN_NAME,
    ) if _supports_dtype_kw() else AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=dtype, device_map=device_map, attn_implementation=ATTN_NAME,
    )
    model.eval()
    return model, tok


def _supports_dtype_kw() -> bool:
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return (major, minor) >= (4, 56)


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def kv_cache_bytes(model, n_tokens: int, bytes_per_el: int = 2) -> int:
    """fp16 KV-cache size for n_tokens (all layers, batch 1)."""
    c = getattr(model.config, "text_config", model.config)
    n_kv = getattr(c, "num_key_value_heads", None) or c.num_attention_heads
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return 2 * c.num_hidden_layers * n_kv * head_dim * n_tokens * bytes_per_el


# --------------------------------------------------------------------------- data

def _token_windows(ids: torch.Tensor, window: int, n_samples: int) -> list[torch.Tensor]:
    n_avail = ids.numel() // window
    if n_avail < n_samples:
        print(f"[kvcluster] only {n_avail} windows of {window} tokens available (asked {n_samples})")
    return [ids[i * window:(i + 1) * window].unsqueeze(0) for i in range(min(n_samples, n_avail))]


def wikitext_windows(tokenizer, ctx_len: int = 1024, eval_len: int = 128, n_samples: int = 16,
                     split: str = "test") -> list[torch.Tensor]:
    """Non-overlapping [ctx_len + eval_len]-token windows from wikitext-2 (as in the lab)."""
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    ids = tokenizer("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]
    return _token_windows(ids, ctx_len + eval_len, n_samples)


def pg19_windows(tokenizer, ctx_len: int = 4096, eval_len: int = 256, n_samples: int = 8,
                 n_books: int = 4) -> list[torch.Tensor]:
    """Long-context windows from PG-19 test books (one window per chunk of a book)."""
    from datasets import load_dataset
    ds = load_dataset("emozilla/pg19-test", split="test", streaming=True)
    out = []
    for ex in itertools.islice(ds, n_books):
        ids = tokenizer(ex["text"], return_tensors="pt").input_ids[0]
        out += _token_windows(ids, ctx_len + eval_len, math.ceil(n_samples / n_books))
        if len(out) >= n_samples:
            break
    return out[:n_samples]


# --------------------------------------------------------------------------- eval

def _forward_logits(model, ids: torch.Tensor, keep: int) -> torch.Tensor:
    try:
        return model(ids, use_cache=False, logits_to_keep=keep).logits
    except TypeError:
        return model(ids, use_cache=False).logits[:, -keep:]


@torch.no_grad()
def evaluate(model, windows: list[torch.Tensor], ctx_len: int, method: str = "full",
             ratio: float | None = None, budget: int | None = None, obs_window: int = 32,
             layers=None, record_error: bool = False, progress: bool = True, **method_kwargs) -> dict:
    """Perplexity of the continuation tokens given a (compressed) context KV cache.

    Each window is [ctx_len context | eval_len continuation]. We score the tokens
    at positions ctx_len+1 .. end, i.e. every prediction made by a query that
    attended to the compressed cache. `method="full"` is the uncompressed reference.
    """
    nll, n_tok, slots, errs = 0.0, 0, [], []
    t0 = time.time()
    it = tqdm.tqdm(windows, desc=f"{method}@{ratio if ratio is not None else budget}", leave=False) if progress else windows
    for w in it:
        ids = w.to(model.device)
        t = ids.shape[1]
        s = t - ctx_len
        with compression(method, prefix_len=ctx_len, ratio=ratio, budget=budget, obs_window=obs_window,
                         layers=layers, record_error=record_error, **method_kwargs) as st:
            logits = _forward_logits(model, ids, keep=s)  # positions ctx_len .. t-1
        logits = logits[:, :-1].float()                   # predict ctx_len+1 .. t-1
        targets = ids[:, ctx_len + 1:]
        nll += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum").item()
        n_tok += targets.numel()
        slots += [c / p for _, c, p in st.slots]
        errs += st.attn_err
    res = {
        "method": method,
        "ratio": ratio,
        "budget": budget,
        "ppl": math.exp(nll / n_tok),
        "nll": nll / n_tok,
        "slot_frac": sum(slots) / len(slots) if slots else 1.0,
        "time_s": time.time() - t0,
    }
    res["tok_per_s"] = sum(w.numel() for w in windows) / max(res["time_s"], 1e-9)
    res.update(_costs(model, method, ctx_len, ratio, budget, res["slot_frac"], method_kwargs))
    if errs:
        by_layer: dict[int, list[float]] = {}
        for l, e in errs:
            by_layer.setdefault(l, []).append(e)
        res["attn_err"] = sum(e for _, e in errs) / len(errs)
        res["attn_err_by_layer"] = {l: sum(v) / len(v) for l, v in sorted(by_layer.items())}
    return res


def _costs(model, method, ctx_len, ratio, budget, slot_frac, kw) -> dict:
    """Analytic per-decode-step cost ratios (see kvcluster.costs) for one evaluated config."""
    dims = model_dims(model)
    if method == "full":
        return {"mem_ratio": 1.0, "read_ratio": 1.0, "macs_ratio": 1.0}
    if method == "value_cluster":
        c = budget if budget is not None else (max(1, round(ratio * ctx_len)) if ratio is not None else ctx_len)
    else:
        c = round(slot_frac * ctx_len)
    try:
        return cost_ratios(method, ctx_len, dims["d_head"], dims["g"], dims["d_model"], c, **kw)
    except ValueError:  # user-registered method without a cost model: slot count only
        return {"mem_ratio": slot_frac}


def sweep(model, windows, ctx_len: int, configs: dict[str, dict], ratios: Iterable[float],
          record_error: bool = True, include_full: bool = True):
    """Evaluate every named config at every ratio. Returns a pandas DataFrame.

    configs: {"label": {"method": "kmeans", **method_kwargs}, ...}
    """
    import pandas as pd
    rows = []
    if include_full:
        r = evaluate(model, windows, ctx_len, "full", record_error=False)
        r["label"] = "full"
        rows.append(r)
        print(f"full: ppl={r['ppl']:.3f}")
    for label, cfg in configs.items():
        cfg = dict(cfg)
        method = cfg.pop("method")
        rs = [None] if method == "quant" else ratios
        for ratio in rs:
            r = evaluate(model, windows, ctx_len, method, ratio=ratio, record_error=record_error, **cfg)
            r["label"] = label
            r.update({f"kw_{k}": v for k, v in cfg.items()})
            rows.append(r)
            err = f" attn_err={r['attn_err']:.4f}" if "attn_err" in r else ""
            print(f"{label:>24s} ratio={ratio}: ppl={r['ppl']:.3f} mem={r['mem_ratio']:.3f}{err}")
            free_memory()
    return pd.DataFrame(rows)


def plot_sweep(df, x: str = "mem_ratio", y: str = "ppl", logx: bool = True, ax=None, title: str | None = None):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    full = df[df.label == "full"]
    for label, g in df[df.label != "full"].groupby("label", sort=False):
        g = g.sort_values(x)
        ax.plot(g[x], g[y], marker="o", label=label)
    if len(full) and y in full:
        ax.axhline(full[y].iloc[0], color="k", ls="--", lw=1, label="full KV")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel("KV memory (fraction of full context cache)" if x == "mem_ratio" else x)
    ax.set_ylabel(y)
    if title:
        ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    return ax


# --------------------------------------------------------------------------- passkey retrieval

PASSKEY_INTRO = "There is an important info hidden inside a lot of irrelevant text. Find it and memorize it. "
PASSKEY_FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "


def passkey_samples(tokenizer, ctx_len: int, n_per_depth: int = 5, depths=(0.1, 0.3, 0.5, 0.7, 0.9),
                    seed: int = 0) -> list[dict]:
    """Passkey retrieval prompts whose context (intro + filler + needle) is exactly ctx_len tokens.

    The question and answer form the continuation, so the question tokens and the
    answer predictions both attend to the compressed context cache.
    """
    import random
    rng = random.Random(seed)
    enc = lambda s: tokenizer(s, add_special_tokens=False).input_ids  # noqa: E731
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None and \
        tokenizer("a").input_ids[:1] == [tokenizer.bos_token_id] else []
    intro, block = bos + enc(PASSKEY_INTRO), enc(PASSKEY_FILLER)
    question = enc(" What is the pass key? The pass key is")
    out = []
    for depth in depths:
        for _ in range(n_per_depth):
            key = rng.randint(10000, 99999)
            needle = enc(f" The pass key is {key}. Remember it. {key} is the pass key. ")
            body = ctx_len - len(intro) - len(needle)
            filler = (block * (body // len(block) + 2))[:body]
            pos = int(depth * body)
            ctx = intro + filler[:pos] + needle + filler[pos:]
            ans = enc(f" {key}")
            assert len(ctx) == ctx_len
            out.append({"ids": torch.tensor([ctx + question + ans]), "n_ans": len(ans),
                        "depth": depth, "key": key})
    return out


@torch.no_grad()
def evaluate_passkey(model, samples: list[dict], ctx_len: int, method: str = "full",
                     ratio: float | None = None, budget: int | None = None, obs_window: int = 32,
                     layers=None, progress: bool = False, **method_kwargs) -> dict:
    """Teacher-forced exact match of the passkey digits (all answer tokens argmax-correct)."""
    hits, nll, n_tok, by_depth = 0, 0.0, 0, {}
    for smp in (tqdm.tqdm(samples, desc=f"passkey {method}", leave=False) if progress else samples):
        ids, n = smp["ids"].to(model.device), smp["n_ans"]
        with compression(method, prefix_len=ctx_len, ratio=ratio, budget=budget, obs_window=obs_window,
                         layers=layers, **method_kwargs):
            logits = _forward_logits(model, ids, keep=n + 1)[:, :-1].float()
        tgt = ids[:, -n:]
        ok = bool((logits.argmax(-1) == tgt).all())
        hits += ok
        nll += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum").item()
        n_tok += n
        by_depth.setdefault(smp["depth"], []).append(ok)
    return {"method": method, "ratio": ratio, "budget": budget,
            "passkey_acc": hits / len(samples), "passkey_nll": nll / n_tok,
            "passkey_acc_by_depth": {d: sum(v) / len(v) for d, v in sorted(by_depth.items())}}
