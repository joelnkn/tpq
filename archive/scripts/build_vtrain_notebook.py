"""Build kv_value_training.ipynb: trained discrete values vs trained low-rank values at equal bits.

usage: python archive/scripts/build_vtrain_notebook.py [out.ipynb]
Set KV_SMOKE=1 when executing the notebook locally for a tiny end-to-end check.
"""
import sys

from nbutil import ROOT, Notebook

OUT = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "archive" / "notebooks" / "kv_value_training.ipynb")
nb = Notebook()
md, code = nb.md, nb.code

md(r"""
# Trained discrete values vs trained low-rank values, at equal bits

**Question** (see `PLAN.md`): if every attention head's value vector must be stored in **32 bits per token** (fp16 uses 1,024 for Qwen2.5-0.5B), which works better after identical training?
- **Discrete:** product codes from one shared, fixed table. The cache stores only the table indices.
- **Low-rank:** a few PCA dimensions of the value, quantized with fixed scales. This is the Palu/MLA-style baseline.

Every token's value is replaced, prompt and generated alike, so the model's ordinary forward pass is the evaluation. Keys stay fp16.

**Steps:**
1. Evaluate the original model and collect calibration values.
2. **Pick each family's best way to split the 32 bits**, without training, by KL on held-out *training* text:
   - discrete: 4 chunks × 256 entries, or 8 × 16
   - low-rank: 8 dims × 4 bits, or 16 dims × 2 bits
3. **Train the two picks identically:** KL to the original model, LoRA r16 on every linear, about 10M C4 tokens, same data order. Evaluate before and after training.
4. Apply the **decision rule, which was fixed in advance.** Discrete wins only if its trained wikitext perplexity is lower, the 95% paired bootstrap interval excludes 0, and PG-19 agrees.

**Runtime:** about 1 h on an A100, about 3–4 h on a T4. The ETA prints during training. Finished arms are saved and skipped if you re-run after a disconnect. The 8-bit level at the end runs only if step 4 says discrete won.
""")
md("## Setup")
PKG_HASH = nb.setup_cells()
code(r"""
import glob, json, math, os, time, torch, pandas as pd
import matplotlib.pyplot as plt
import kvcluster as kc
from kvcluster import vtrain as vt
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)

SMOKE = os.environ.get("KV_SMOKE") == "1"      # tiny local end-to-end check; leave off on Colab
MODEL = "Qwen/Qwen2.5-0.5B"
SEQ_LEN = 128 if SMOKE else 1024
TRAIN_TOKENS = 20_000 if SMOKE else 10_000_000
N_CALIB, N_SELECT = (8, 2) if SMOKE else (64, 8)   # chunks for calibration / allocation choice (not trained on)
LR, BETA, LORA_R, SEED = 2e-4, 0.1, 16, 0
LEVELS = {
    32: {"discrete": [{"kind": "vq", "m": 4, "C": 256}, {"kind": "vq", "m": 8, "C": 16}],
         "low-rank": [{"kind": "lowrank", "r": 8, "bits": 4}, {"kind": "lowrank", "r": 16, "bits": 2}]},
    8:  {"discrete": [{"kind": "vq", "m": 1, "C": 256}, {"kind": "vq", "m": 2, "C": 16}],
         "low-rank": [{"kind": "lowrank", "r": 2, "bits": 4}, {"kind": "lowrank", "r": 4, "bits": 2}]},
}
if SMOKE:
    LEVELS = {32: {"discrete": [{"kind": "vq", "m": 8, "C": 16}], "low-rank": [{"kind": "lowrank", "r": 16, "bits": 2}]}}

if torch.cuda.is_available():
    cap, mem = torch.cuda.get_device_capability(), torch.cuda.get_device_properties(0).total_memory
    AMP = torch.bfloat16 if cap[0] >= 8 else torch.float16        # T4 (sm75): fp16 + grad scaling
    MICRO_BS = 4 if mem >= 30e9 else 1
    print(torch.cuda.get_device_name(0), f"{mem / 1e9:.0f} GB", AMP)
else:
    AMP, MICRO_BS = torch.float32, 2
    print("WARNING: no GPU. Pick a GPU runtime (A100 preferred, T4 works)." if not SMOKE else "smoke test on CPU/MPS")
ACCUM = max(1, 16 // MICRO_BS) if not SMOKE else 2
torch.manual_seed(SEED)
""")
md("## Data\nTraining text is C4 web text (one shard, streamed). Evaluation uses held-out sets the model never trains on: wikitext-2 test (64 × 1,024 tokens), PG-19 (8 × 4,096 tokens, longer than the training sequences), passkey at 4k, ARC-Easy and HellaSwag.")
code(r"""
def fresh():
    m, t = vt.load(MODEL, dtype=AMP if torch.cuda.is_available() else torch.float32)
    return m, t

model, tok = fresh()
cache = f"{RESULTS_DIR}/vtrain_tokens_{SEQ_LEN}_{TRAIN_TOKENS}.pt"
if os.path.exists(cache):
    chunks = torch.load(cache)
else:
    t0 = time.time()
    chunks = vt.token_chunks(tok, TRAIN_TOKENS + (N_CALIB + N_SELECT) * SEQ_LEN, SEQ_LEN,
                             source="wikitext2" if SMOKE else "c4", seed=SEED)
    torch.save(chunks, cache)
    print(f"tokenized {chunks.numel() / 1e6:.1f}M tokens in {time.time() - t0:.0f}s")
calib_chunks, select_chunks, train_chunks = chunks[:N_CALIB], chunks[N_CALIB:N_CALIB + N_SELECT], chunks[N_CALIB + N_SELECT:]
print("calib", tuple(calib_chunks.shape), "select", tuple(select_chunks.shape), "train", tuple(train_chunks.shape))

EVAL = {
    "wikitext": kc.wikitext_windows(tok, ctx_len=SEQ_LEN, eval_len=0, n_samples=4 if SMOKE else 64),
    "pg19": kc.pg19_windows(tok, ctx_len=256 if SMOKE else 4096, eval_len=0, n_samples=2 if SMOKE else 8, n_books=2 if SMOKE else 8),
}
PK_CTX = 256 if SMOKE else 4096
PASSKEY = kc.passkey_samples(tok, PK_CTX, n_per_depth=1 if SMOKE else 4, depths=[0.1, 0.3, 0.5, 0.7, 0.9])
MC = {t: vt.load_mc(t, n=5 if SMOKE else 500) for t in ("arc_easy", "hellaswag")}
SELECT_WINDOWS = [select_chunks[i:i + 1] for i in range(len(select_chunks))]
print({k: len(v) for k, v in EVAL.items()}, "passkey", len(PASSKEY), {k: len(v) for k, v in MC.items()})
""")
md("## 1. Original model and calibration values")
code(r"""
def evaluate_all(m, mc=True):
    out = {name: vt.eval_windows(m, w, amp_dtype=AMP) for name, w in EVAL.items()}
    with vt.amp_ctx(m.device.type, AMP):
        out["passkey"] = kc.evaluate_passkey(m, PASSKEY, PK_CTX)["passkey_acc"]
    if mc:
        out.update({t: vt.mc_accuracy(m, tok, items, amp_dtype=AMP) for t, items in MC.items()})
    return out

orig_path = f"{RESULTS_DIR}/vtrain_original.json"
if os.path.exists(orig_path):
    ORIG = json.load(open(orig_path))
else:
    t0 = time.time()
    with vt.bypass():
        ORIG = evaluate_all(model)
    ORIG["time_s"] = time.time() - t0
    json.dump(ORIG, open(orig_path, "w"))
L_, N_KV, D = vt.dims(model)
CALIB = vt.collect_values(model, calib_chunks, batch=MICRO_BS, max_tokens=N_CALIB * SEQ_LEN)
del model; kc.free_memory()
ppl = lambda r, k: math.exp(sum(r[k]["nll"]) / len(r[k]["nll"]))
print(f"original: wikitext ppl {ppl(ORIG, 'wikitext'):.3f}  pg19 ppl {ppl(ORIG, 'pg19'):.3f}  passkey {ORIG['passkey']:.2f}  "
      f"arc_easy {ORIG.get('arc_easy')}  hellaswag {ORIG.get('hellaswag')}   (fp16 values = {16 * D} bits/token/head)")
""")
md(r"""
## 2–3. Choose each family's bit split (no training), then train the two picks

`run_level(bits)` does the whole level. For each family:
- build every candidate split and score it by KL to the original model on the held-out training chunks, with no training
- train the best candidate
- evaluate it before and after training

Results go to `RESULTS_DIR/vtrain_<bits>b_<family>.json`, and finished arms are skipped on re-run.
""")
code(r"""
def arm_name(a):
    return f"m{a['m']}xC{a['C']}" if a["kind"] == "vq" else f"r{a['r']}x{a['bits']}b"

def select(cands):
    if len(cands) == 1:
        return cands[0], {}
    scores = {}
    for a in cands:
        m, _ = fresh()
        vt.build(m, a, CALIB, lora_r=LORA_R, tokens_per_step=MICRO_BS * SEQ_LEN)
        r = vt.eval_windows(m, SELECT_WINDOWS, amp_dtype=AMP)
        scores[arm_name(a)] = sum(r["kl"]) / len(r["kl"])
        del m; kc.free_memory()
    print("   untrained KL on held-out training text:", {k: round(v, 4) for k, v in scores.items()})
    return min(cands, key=lambda a: scores[arm_name(a)]), scores

def run_level(bits):
    res = {}
    for fam, cands in LEVELS[bits].items():
        path = f"{RESULTS_DIR}/vtrain_{bits}b_{fam}.json"
        if os.path.exists(path):
            res[fam] = json.load(open(path)); print(f"[{bits}b {fam}] loaded {path}"); continue
        print(f"[{bits}b {fam}] choosing split among {[arm_name(a) for a in cands]}")
        arm, scores = select(cands)
        assert all(vt.value_bits(a, D) == bits for a in cands), "candidates must use the same bits"
        t0 = time.time()
        m, _ = fresh()
        vmods, n_train = vt.build(m, arm, CALIB, lora_r=LORA_R, tokens_per_step=MICRO_BS * SEQ_LEN)
        print(f"[{bits}b {fam}] {arm_name(arm)}: {n_train / 1e6:.1f}M trainable params; evaluating untrained ...")
        pre = evaluate_all(m, mc=False)
        print(f"   untrained wikitext ppl {ppl(pre, 'wikitext'):.3f}  passkey {pre['passkey']:.2f}; training ...")
        log = vt.train(m, train_chunks, vmods, micro_bs=MICRO_BS, accum=ACCUM, lr=LR, beta=BETA, amp_dtype=AMP,
                       log_every=5 if SMOKE else 50)
        post = evaluate_all(m, mc=True)
        print(f"   trained   wikitext ppl {ppl(post, 'wikitext'):.3f}  passkey {post['passkey']:.2f}")
        torch.save(vt.trainable_state(m), f"{RESULTS_DIR}/vtrain_{bits}b_{fam}_state.pt")
        res[fam] = {"family": fam, "bits": bits, "arm": arm, "arm_name": arm_name(arm), "selection_kl": scores,
                    "n_trainable": n_train, "untrained": pre, "trained": post, "log": log, "time_s": time.time() - t0,
                    "cfg": {"train_tokens": int(train_chunks.numel()), "seq_len": SEQ_LEN, "lr": LR, "beta": BETA,
                            "lora_r": LORA_R, "micro_bs": MICRO_BS, "accum": ACCUM, "seed": SEED}}
        json.dump(res[fam], open(path, "w"))
        del m, vmods; kc.free_memory()
    return res

R32 = run_level(32)
""")
md("## 4. Results and the pre-registered decision")
code(r"""
def table(results):
    rows = [{"family": "original (fp16 values)", "config": "-", "bits/token/head": 16 * D, "stage": "-",
             "wikitext ppl": ppl(ORIG, "wikitext"), "wikitext KL": 0.0, "pg19 ppl": ppl(ORIG, "pg19"),
             "passkey": ORIG["passkey"], "arc_easy": ORIG.get("arc_easy"), "hellaswag": ORIG.get("hellaswag")}]
    for bits, res in results.items():
        for fam, r in res.items():
            for stage in ("untrained", "trained"):
                e = r[stage]
                rows.append({"family": fam, "config": r["arm_name"], "bits/token/head": bits, "stage": stage,
                             "wikitext ppl": ppl(e, "wikitext"), "wikitext KL": sum(e["wikitext"]["kl"]) / len(e["wikitext"]["kl"]),
                             "pg19 ppl": ppl(e, "pg19"), "passkey": e["passkey"],
                             "arc_easy": e.get("arc_easy"), "hellaswag": e.get("hellaswag")})
    return pd.DataFrame(rows).round(4)

def decide(res, bits):
    a, b = res["discrete"]["trained"], res["low-rank"]["trained"]
    d, lo, hi = vt.paired_ci(a["wikitext"]["nll"], b["wikitext"]["nll"])
    dpg = sum(a["pg19"]["nll"]) / len(a["pg19"]["nll"]) - sum(b["pg19"]["nll"]) / len(b["pg19"]["nll"])
    win = d < 0 and hi < 0 and dpg < 0
    lose = d > 0 and lo > 0
    verdict = "DISCRETE WINS" if win else ("LOW-RANK WINS" if lose else "NO CLEAR DIFFERENCE")
    print(f"[{bits} bits/token/head] wikitext NLL(discrete) - NLL(low-rank) = {d:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]"
          f"  (ppl ratio {math.exp(d):.4f});  PG-19 NLL diff {dpg:+.4f}  ->  {verdict}")
    return verdict

display(table({32: R32}))
VERDICT_32 = decide(R32, 32)
print("\nNext step per PLAN.md:", "run the 8-bit level below (and a second seed)" if VERDICT_32 == "DISCRETE WINS"
      else "stop: discrete values add nothing over low-rank at equal bits")
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for fam, r in R32.items():
    s = [x["step"] for x in r["log"]]
    k = pd.Series([x["kl"] for x in r["log"]]).rolling(10, min_periods=1).mean()
    axes[0].plot(s, k, label=f"{fam} {r['arm_name']}")
    if r["log"][0].get("code_usage") is not None:
        axes[1].plot(s, [x["code_usage"] for x in r["log"]], label=f"{fam} table usage")
axes[0].set_xlabel("step"); axes[0].set_ylabel("train KL to original (smoothed)"); axes[0].set_yscale("log"); axes[0].legend()
axes[1].set_xlabel("step"); axes[1].set_ylabel("fraction of table entries used per batch"); axes[1].legend()
for a in axes: a.grid(alpha=.3)
plt.tight_layout(); plt.show()
""")
md("## 5. Only if discrete won: the 8-bit level\nSame procedure at 8 bits per token per head (128× smaller than fp16 values). This roughly doubles the runtime.")
code(r"""
RUN_8BIT = (VERDICT_32 == "DISCRETE WINS") and not SMOKE
R8 = run_level(8) if RUN_8BIT else {}
if R8:
    display(table({8: R8})); decide(R8, 8)
else:
    print("skipped:", "smoke test" if SMOKE else f"decision at 32 bits was {VERDICT_32}, not a discrete win")
""")
md("# Save results\nPrints everything as JSON so it lands in the saved notebook. Save the `.ipynb` after running.")
code(r"""
def slim(r):  # drop per-step logs except every 10th, keep per-window lists (needed for the CI)
    r = dict(r); r["log"] = r["log"][::10]; return r
dump = {"meta": {"kvcluster": PKG_HASH, "model": MODEL, "amp": str(AMP),
                 "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
        "original": ORIG, "32": {k: slim(v) for k, v in R32.items()}, "8": {k: slim(v) for k, v in R8.items()}}
print("VTRAIN_RESULTS_JSON")
print(json.dumps(dump))
""")

nb.write(OUT)
print("wrote", OUT, len(nb.cells), "cells, kvcluster", PKG_HASH)
