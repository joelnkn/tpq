# Literature review: what's left to ask (2026-11-30)

Purpose: decide what new question `PLAN.md` should answer before spending GPU time. Facts below are from reading the arXiv pages (in places only the first ~40k characters of the HTML, the rest via summary; items marked † should be checked against the PDF before citing).

## TL;DR

1. **PLAN.md's question is mostly answered already.** Transformer-FSQ (2611.09598) trains a KV bottleneck that is *a linear encoder followed by 16-level scalar rounding*. That is our **low-rank arm** (r dims × b bits, learned scales), not our discrete arm. They show this beats Palu/TransMLA fine-tuned on the same budget beyond ~8–12× compression, and that at fixed bytes "many 4-bit coordinates" beats "few fp16 coordinates" by a wide margin (RULER 0.232 vs 0.009 at 144 B/token/layer, Qwen3-0.6B).
2. **The open hole is a trained *learned-codebook* VQ against that FSQ bottleneck at equal bytes.** Transformer-FSQ explicitly did not train a VQ baseline ("Gumbel and EMA relaxations we did not evaluate"); its only VQ baseline (VecInfer) is training-free. Every trained-codebook KV paper (LoopVQ, CommVQ) freezes the model and has no FSQ or low-rank baseline. Nobody has run this comparison.
3. **Also open, but secondary:** backbone adaptation (LoRA) and KL distillation on top of a trained KV bottleneck. Transformer-FSQ freezes the backbone and uses LM loss and lists both as future work†; LoopVQ uses KL but frozen weights; X-EcoMLA distills but is low-rank only.

## Paper by paper

### Transformer-FSQ — Szecsenyi, Lee, Shaj, Crowley, Storkey, Nov 2026 ([2611.09598](https://arxiv.org/abs/2611.09598)). **The paper to beat.**
- **Cached object:** one packed integer code per token per layer, computed from the residual state (input to the K/V projections). One code serves K, V and all KV heads; per-head codes were worse at every size (App. E.8).
- **Bottleneck:** linear encoder (no bias) → tanh-bounded FSQ, L = 16 levels (4 bits/coord), straight-through estimator → one linear decoder to K and V. Keys get RoPE after decoding. Values use the pool-then-decode trick, Σ a_t W_v z_t = W_v Σ a_t z_t, which is our W_O-fold idea.
- **Init:** PCA of residual states for the encoder, ridge regression for the decoder.
- **Training:** only the inserted bottleneck; backbone frozen; LM loss; ClimbMix; 0.25 tokens per parameter (~150M tokens for 0.6B); ~1,867 GH200-hours total†.
- **Baselines:** Palu and TransMLA (both fine-tuned on the same 0.25 tok/param), KIVI, VecInfer, PyramidKV, TurboQuant (all training-free).
- **Crossover (RULER, 8k, Qwen3-0.6B-Base; full model 0.72):**
  - FSQ: 0.57 at 8×, 0.39 at 12×, 0.22 at 32×, 0.04 at 97.5×.
  - Palu: 0.67 at 5.2×, 0.36 at 10.2×, 0.11 at 15.1×.
  - So Palu wins below ~8×, FSQ wins above ~12×, and everything is near zero beyond ~32× on 0.6B.
  - Their own words: "Up to about 5×, training-free vector quantisation and low-rank projection preserve accuracy with less overhead."
- **Fixed-bytes ablations (Table 7–8, 0.6B):**
  - At 144 B: trained FSQ 0.232, post-hoc FSQ 0.175, post-hoc KIVI 0.206, continuous latent 0.009, Palu 4-bit 0.000.
  - Levels per coordinate at fixed bytes: 4 → 0.178, **16 → 0.232**, 256 → 0.161. The relationship is not monotone. *Can a jointly coded VQ do better than the 4-level scalar grid at ~2 bits/dim? That's exactly the question learned VQ asks.*
- **Not in the paper:**
  - learned VQ vs FSQ
  - values-only experiments
  - LoRA or backbone tuning; distillation
  - perplexity (they report bits-per-byte and RULER)
  - MHA2MLA or X-EcoMLA baselines

### LoopVQ — Cheong & Yoo, Nov 2026 ([2611.05304](https://arxiv.org/abs/2611.05304))
- **Method:** per-block, layer, head and group VQ codebooks for K and V (256 entries), initialized with Fisher-weighted k-means, then **fine-tuned with KL to the full-precision model**, weights frozen.
- **Sharing:** one index is shared across 4 loop steps of a looped transformer. This is what buys 0.5 and 0.25 bits per element.
- **Results:** large wins over CQ and TaSQ. On Ouro-1.4B at 0.5 bits the average score is 68.3 vs 43.6 for TaSQ (BF16 75.7).
- **Not compared:** any low-rank or scalar-quant baseline at equal bits. Only applies to looped models.
- **Takeaway for us:** codebook fine-tuning with KL is a big win over k-means codebooks (frozen model).

### AATC, transform coding view — Laus et al., Aug 2026 ([2608.14191](https://arxiv.org/abs/2608.14191))
- **Method:** whitening + SVD transform (≈ PCA, ≈ Palu/KVTC), then **reverse-waterfilling bit allocation** with an attention-aware distortion. Value weights come from the norms of W_O columns. Low-rank happens implicitly when channels get 0 bits. Nothing is trained.
- **Results:** beats Palu, but only at unequal ratios (5.82× vs 5.39×). Llama-3.1-8B, Qwen2.5-7B.
- **Takeaway for us:** the strong *untrained* "low-rank + scalar" baseline is a PCA basis with rate-distortion bit allocation, not fixed r dims × b bits. If we keep a low-rank arm, initialize it this way.

### LowRAM — Nov 2026 ([2611.07025](https://arxiv.org/abs/2611.07025))
- **Method:** "amortised values" means a tiny per-head MLP fit per context to predict values *from keys*, plus stored residuals for the worst tokens. Low-rank keys (xKV). Base model frozen.
- **Results:** 4× near-lossless value compression; 26.9× when stacked with eviction and quantization.
- **Relevance:** different direction (exploits K→V predictability), not a competitor to the trained-codebook question. Its finding that values are more predictable from keys than vice versa is a useful aside.

### Training-free VQ for KV, all frozen and calibration-only, none with a low-rank baseline
- CQ (NeurIPS'24)
- MILLION
- VecInfer ([2510.06175](https://arxiv.org/abs/2510.06175))
- NSNQuant ([2505.18231](https://arxiv.org/abs/2505.18231))
- CommVQ ([2506.18879](https://arxiv.org/abs/2506.18879)): learned encoder and codebook, LLM frozen
- TaSQ ([2610.03027](https://arxiv.org/abs/2610.03027))
- MeltKV ([2611.18652](https://arxiv.org/abs/2611.18652)): calibration-only, value codebooks shared across heads, baselines KVQuant/CQ/MILLION
- NOVA-KV ([2608.04074](https://arxiv.org/abs/2608.04074))
- GSRQ ([2607.01065](https://arxiv.org/abs/2607.01065))
- CALFA-KV ([2611.10511](https://arxiv.org/abs/2611.10511))

### Low-rank trained in (the MLA conversion line)
- **MHA2MLA** ([2502.14837](https://arxiv.org/abs/2502.14837), ACL'25): partial-RoPE + joint SVD; Llama2-7B KV −92% at ~1% LongBench drop with 0.3–0.6% of the data.
- **X-EcoMLA** ([2503.11132](https://arxiv.org/abs/2503.11132)): SVD init + **distillation**; 6.4× on Llama3.2-1B at no loss with 3.6B tokens. This is the "how far can trained low-rank go" reference, at much larger token budgets than ours.
- **TransMLA:** the Transformer-FSQ baseline; did poorly there (0.38 at 2×).

### Adjacent
- **AVQ-Attention** ([2607.12789](https://arxiv.org/abs/2607.12789)): VQ attention that aggregates values and counts per codeword. That is the "histogram decode" compute trick, used for efficient attention rather than cache compression.
- **FSQ vs VQ in general:**
  - The FSQ paper ([2309.15505](https://arxiv.org/abs/2309.15505)): FSQ ≈ VQ in vision, better codebook utilization at large sizes.
  - A 2026 perception study ([2609.29456](https://arxiv.org/abs/2609.29456)) finds learned VQ better per bit.
  - iFSQ ([2601.17124](https://arxiv.org/abs/2601.17124)) reports FSQ activation collapse.
  - There is no language-model or KV comparison.

## Where our phases 1–4 sit

| Our item | Status in the literature |
|---|---|
| #1 representative key per value group | Dropped; our probes are the evidence. |
| #2 per-sequence VQ vs KIVI | Superseded by shared codebooks (CQ, VecInfer, etc.). |
| #3 per-sequence vs shared codebook | Our negative result. Not published as such, but low-novelty. |
| #4 trained discrete vs trained low-rank values (PLAN.md) | **Largely answered by Transformer-FSQ** for "low-rank + quantized" vs "continuous low-rank". Our "discrete" arm (learned product VQ) vs their FSQ is **not** answered. |

PLAN.md as written also has a framing problem: it compresses values 32× but keeps keys fp16. Total KV compression is then only ~1.9×, the regime where Transformer-FSQ says training-free methods are already fine. A meaningful comparison needs both K and V at equal *total* bytes, ≥8×.

## Candidate questions

**A. Learned-codebook VQ vs FSQ for a trained KV bottleneck, at equal bytes.** *(recommended)*
- **Arms:** Transformer-FSQ's bottleneck (residual → linear → 16-level FSQ → K/V) vs the same encoder/decoder with a *learned product-VQ* quantizer (m chunks × C entries, VQ-VAE/EMA updates, dead-code restarts, k-means init) in place of FSQ.
- **Budgets:** match bytes per token per layer at 2–3 points spanning their crossover, e.g. 8×, 16×, 32×.
- **Why it's new:** it's the comparison they explicitly skipped. Their own levels ablation (non-monotone in L) hints the scalar grid is a bottleneck at low bits.
- **Why it might win:**
  - VQ's joint coding captures correlations between coordinates that a per-coordinate grid can't.
  - Values become indices into a table that can be pre-multiplied by W_O, so decode is a weighted histogram plus one small matmul, versus FSQ's pooled codes followed by W_v.
- **Why it might not:**
  - codebook collapse
  - FSQ ≈ VQ in vision
  - gains could vanish once the encoder is trained
- **Reuse:** our `VQValue` (k-means init, EMA, restarts) and `LowRankValue` cover most of it. Main change: insert at the residual and decode K too, or start values-only and add K.
- **Cost:** match their recipe at a reduced budget. Qwen3-0.6B-Base, frozen backbone, LM loss, τ = 0.025 tok/param ≈ 15M tokens per run (their smallest budget, so they have a reference point). Roughly 6 runs (2 quantizers × 3 ratios), each about a few H100/H200-hours. Fits `mit_normal_gpu`'s 6-hour limit with checkpointing.
- **Eval:**
  - their RULER 8k subset and validation bits-per-byte, so numbers are directly comparable to their tables
  - plus wikitext/PG-19 perplexity, which they don't report

**B. Does backbone adaptation change the picture?** A 2×2 of {FSQ, VQ} × {frozen + LM loss, LoRA + KL distillation}. This is the recipe our PLAN already specifies, and it's their stated future work†. Best run as a follow-up on A at one ratio, not as the headline.

**C. Values-only with keys left alone.** Low novelty on its own. Useful only as an ablation inside A, to show which side the discrete codes help.

**D. Write up phases 1–3 as a short negative-results note.** Cheap, but the "per-sequence codebooks don't pay" point is weak given shared-codebook work is already standard.

## Model choice

Switch from Qwen2.5-0.5B to **Qwen3-0.6B-Base** so we can compare directly with Transformer-FSQ's tables. Check whether they released code or checkpoints†. If so, their FSQ arm can be reproduced rather than reimplemented.
