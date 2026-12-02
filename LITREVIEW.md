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

### RVQ for KV cache — Kumar, Oct 2024 ([2410.15704](https://arxiv.org/abs/2410.15704), arXiv only, v1; code: iankur/vqllm). *Added 2026-12-01.*
- **Method:** residual VQ on the actual k_proj and v_proj outputs, **before RoPE**, with one quantizer for keys and one for values in each attention block.
  - Each vector is scaled by its own standard deviation, one scale per token, stored in fp16.
  - Channels are split into groups of d̂ = 32, and every group goes through the same quantizer.
  - Keys use non-contiguous groups (channels d/d̂ apart), which did better. Values use contiguous groups.
  - Residual depth 8, with 2048 entries per codebook.
  - "There are no other learnable parameters including the input and output projections." No encoder or decoder.
- **Codebook training:** k-means init on the first batch, then EMA (decay 0.99). **No commitment loss (β = 0)**, since the LLM is pretrained. Calibrated on about 10M SlimPajama tokens (about 150 steps); the loss is flat after about 50 steps. Dead codes are not mentioned.
- **Optional fine-tuning** of all attention-block weights together with the quantizers (lr 1e-5; loss and LoRA vs full not stated). Gains are mixed: on Llama-3-8B, MMLU 62.9 → 63.8 and TruthfulQA 41.6 → 43.5, but WinoGrande 76.9 → 75.7.
- **Results:** "5.5× compression compared to half precision". How bits are counted isn't shown (our arithmetic gives about 5.8× per group), and codebook storage isn't discussed.
  - Models: Llama-3-8B, Mistral-7B and Gemma-7B, on old Open LLM Leaderboard tasks.
  - Llama-3-8B: MMLU 65.3 → 62.9, GSM8k 50.0 → 44.4. Their words: "GSM8k has a consistent 4-5% drop".
  - Depth matters most; depth 6 already drops MMLU and GSM8k significantly.
- **Not in the paper:**
  - any quantization baseline (KIVI is only cited)
  - perplexity or long-context evals
  - **a frozen vs learned (EMA) codebook comparison**
  - compression beyond about 5.5×
- **Stated limitations:** the GSM8k drop, and "8 codebooks per residual quantizer may introduce computational efficiency challenges" (prefill, large-batch decoding).
- **Takeaways for us:**
  - This is the stronger version of our F5 post-hoc baseline: the model's own pre-RoPE K/V, codebooks, no bottleneck. Ours is product VQ with k-means only. Theirs adds a residual quantizer, EMA updates, per-vector scaling, channel grouping and optional fine-tuning.
  - It operates at 5.5×, below our lowest ratio (8×). At 16× and 32×, its depth 8 × 11 bits per 32 dims would have to shrink to about 1–3 codebooks, which their Table 2 suggests degrades badly.
  - It never tests whether EMA learning matters. Our F4 (frozen ≈ learned at 16×) is evidence it may not, at least inside a trained bottleneck.
  - Residual VQ is a third kind of joint quantizer, alongside product VQ and a fixed lattice, and a candidate arm after F4. It costs 8 sequential codebook searches per group to encode.

### TaSQ — Cheong, Son, Yoo, Oct 2026 ([2610.03027](https://arxiv.org/abs/2610.03027), arXiv v1; code: mscheong01/tasq, Apache-2.0). *Added 2026-12-01. Our F7 baseline.*
- **Method:** vector quantization for the 1-bit regime.
  - **Keys** are quantized before RoPE and after the model's `k_norm` (the code applies `k_norm` for Qwen3). Three transforms are applied first, and the paper says they can be merged into the projection weights and codebooks:
    1. Query-guided diagonal channel weights, w = sqrt(diag M), where M = E over causal pairs of R_pᵀ q_t q_tᵀ R_p.
    2. One fp16 RMS scale per token, shared across all KV heads.
    3. Channel grouping by covariance (min-weight matching), with RoPE pairs never split.
  - **Values** use plain contiguous VQ (CQ-style).
  - **Codebooks:** per layer, KV head and 8-channel group, with 1024 entries. They're fit by Fisher-weighted k-means on 64 × 2048 calibration tokens (GPQA + code).
  - No model weights are trained. The Fisher weights do need backprop, so "training-free" means "no weights or codebooks trained by gradient".
- **Bits:**
  - K: 1.266 bits per element, from 10/8 for the index plus 16/(8·128) for the scale. V: 1.250 bits. That's about 12.7×.
  - Codebooks and the fp16 window are excluded from that count. The window is 64 recent tokens, or 64 prefix plus 256 recent for reasoning tasks.
  - Nothing is reported below 1 bit or at 2 bits.
- **Results:**
  - Beats CQ, NSNQuant and NovaKV. Average over the general tasks on Qwen3-4B: 72.5 vs 76.2 for bf16 (CQ 59.8, NovaKV 71.0).
  - RULER NIAH at 8k: Llama-3.1-8B-Instruct 93.2 vs 98.8; Qwen3-4B-Thinking 98.7 vs 100.
  - WikiText-2 perplexity, base Llama-3.1-8B, no fp16 window: 8.46 vs 6.24.
- **Systems:** SGLang with fused Triton decode kernels. 1.87× throughput, and encoding adds 10–14% to time-to-first-token at 8–32k.
- **Not in the paper:** Qwen3-0.6B, base models in the main tables, C4 or full RULER, KIVI, and any trained baseline.
- **Why it's our literature baseline (F7):**
  - it's the strongest published training-free method at our 16× rate;
  - it quantizes keys at the same pre-RoPE point as our bottleneck;
  - it already handles Qwen3's qk-norm;
  - its code is public;
  - LoopVQ (same group) and CALFA-KV both use it as their baseline.

  Ported as `kvcluster/tasq.py`. PLAN.md F7 lists the deviations.

### CALFA-KV — Tian et al. (Intellifusion), Nov 2026 ([2611.10511](https://arxiv.org/abs/2611.10511), arXiv v1; code: XiancaiTian/CALFA-KV). *Added 2026-12-01. Noted, not run.*
- **Method:** builds on TaSQ. Same grouped VQ: keys before RoPE and after native key norm, with a RoPE-pair-preserving permutation and a per-token fp16 key scale. Codebooks are per layer, KV head and group, over 8 channels, with 256 or 1024 entries. Two additions:
  1. **Joint calibration:** a key center, a radial diagonal and the codebooks are fit jointly by damped Gauss-Newton to minimize the projected attention-output error. It uses 48 fit and 16 selection windows.
  2. **Fisher-chosen fp16 anchors:** up to N = 56 full-precision K/V pairs per layer and KV head, kept as a side channel.
- **Bits:** 1.00 nominal (d8b8) or 1.25 (d8b10), counting indices only. Anchors, the recent window and codebooks are excluded. By the fetch agent's arithmetic, anchors alone add about 11% at 8k. Nothing below 1 bit or at 2 bits.
- **Results:** task accuracy only (GSM8K, IFEval, HumanEval+, LiveCodeBench, LongBench, MATH500, GPQA), on Qwen3-4B-Instruct, Llama-3.1-8B-Instruct and Qwen3-30B-A3B.
  - Qwen3-4B, 7-task mean: bf16 66.95, CALFA at 1 bit 64.03, joint calibration without anchors 62.56, their adaptation of TaSQ 59.60.
  - They report VecInfer at 13.79 and KIVI at 12.33 at about 1 bit†, i.e. both collapse at this rate. This came from the part of the HTML that was summarized, not read verbatim.
- **Why it isn't our F7 baseline:**
  - its anchors make the effective rate higher than the nominal one, so equal bytes requires turning them off or counting them;
  - its Gauss-Newton calibration sits between calibration and training;
  - there's no perplexity or RULER, and only instruct models of 4B and up;
  - it's a one-month-old preprint.

  It's the "current best" to add later, run with anchors off (joint calibration only) or with anchors counted.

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
- TaSQ ([2610.03027](https://arxiv.org/abs/2610.03027)): see its own entry above (our F7 baseline)
- MeltKV ([2611.18652](https://arxiv.org/abs/2611.18652)): calibration-only, value codebooks shared across heads, baselines KVQuant/CQ/MILLION
- NOVA-KV ([2608.04074](https://arxiv.org/abs/2608.04074))
- GSRQ ([2607.01065](https://arxiv.org/abs/2607.01065))
- RVQ for KV (Kumar, [2410.15704](https://arxiv.org/abs/2410.15704)): residual VQ, EMA codebooks, optional attention fine-tune; see its own entry above
- CALFA-KV ([2611.10511](https://arxiv.org/abs/2611.10511)): see its own entry above

### Low-rank trained in (the MLA conversion line)
- **MHA2MLA** ([2502.14837](https://arxiv.org/abs/2502.14837), ACL'25): partial-RoPE + joint SVD; Llama2-7B KV −92% at ~1% LongBench drop with 0.3–0.6% of the data.
- **X-EcoMLA** ([2503.11132](https://arxiv.org/abs/2503.11132)): SVD init + **distillation**; 6.4× on Llama3.2-1B at no loss with 3.6B tokens. This is the "how far can trained low-rank go" reference, at much larger token budgets than ours.
- **TransMLA:** the Transformer-FSQ baseline; did poorly there (0.38 at 2×).

### Adjacent
- **AVQ-Attention** ([2607.12789](https://arxiv.org/abs/2607.12789)): VQ attention that aggregates values and counts per codeword. That is the "histogram decode" compute trick, used for efficient attention rather than cache compression.
- **Transformer-VQ** (Lingle, ICLR 2024, [2309.16354](https://arxiv.org/abs/2309.16354) v2). *Added 2026-12-01.* Trained from scratch for **linear-time attention**, not for cache compression of a pretrained model.
  - **What's quantized:** only the keys, after projection and LayerNorm: K = τ^-0.5 LN(X W_K), then straight-through VQ. There is one codebook per layer (S = 512 in the main runs; 256–1024 ablated) and a single-head GAU with D_k = 128. Queries and values stay continuous.
  - **Training:** the VQ-VAE recipe. EMA-smoothed k-means codebooks, straight-through gradients, and a commitment term on the keys. β = 1e-4 and EMA 0.99 come from the appendix†. Dead-code handling isn't described in the parts read.
  - **Why it's linear:** with quantized keys, attention to past tokens depends only on per-codeword value sums and counts (Thm. 3.7). The cache is therefore a **fixed-size** summary of S sums and counts, not a per-token cache. Exact keys are kept only within a local block window. This is the "histogram decode" trick at its limit: the same idea as AVQ-Attention above, and the V-side trick in METHODS.md.
  - **Position, the part relevant to our K-side problem:** no RoPE. Positional biases (from sinusoidal embeddings†) apply **only within the local window**. Beyond it, the bias is 0 (Thm. 3.6), so the compressed path is position-free. That's how it keeps quantized keys foldable. It can't be retrofitted onto a pretrained RoPE model like Qwen3 without retraining.
  - **Results:**
    - Enwik8: 0.99 BPB at 190M params.
    - PG-19: perplexity 26.6 at 1.3B (Block-Recurrent 26.5).
    - ImageNet64: 3.16 BPB at 1.2B.
    - Speed: more than 3× faster than quadratic attention at 8k, more than 12× at 32k (TPU v3).
    - No KV-memory claims.
  - **Takeaway for us:** the same training machinery as our VQ arm, but the opposite trade-off. It gives up per-token, per-position key information for compute. It's the reference design for "VQ keys that make attention cheap", and a demonstration that it needs position-free keys at long range.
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
