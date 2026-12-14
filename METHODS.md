# Methods cheat sheet

A quick key to the names. Prior-work summaries are from memory; check the papers before citing.

## Existing work

**Scalar quantization**: each cached number is rounded to a few bits.
- **KIVI** (ICML 2024): 2-bit, keys per channel, values per token. A recent window stays fp16. Our baseline in the scaling runs.
- **LLM-QAT** (2023): quantization-aware training by distilling the full-precision model. Our training recipe (KL to the original model) comes from here.

**Vector quantization (VQ)**: a vector, or each chunk of it, is replaced by the index of its nearest table entry. *Product quantization* is the chunked form.
- **CQ** (NeurIPS 2024): groups of channels quantized jointly, codebooks learned offline. Shared across sequences.
- **MILLION** (DAC 2025): product quantization of K and V. Offline codebooks.
- **VecInfer** (2025): rotation / smoothing to remove outliers, then VQ with offline codebooks.
- **CommVQ** (ICML 2025): codebook plus a small encoder, learned while the LLM stays frozen. The key codebook works with RoPE.
- **NSNQuant** (2025): normalizes tokens so that one universal codebook works without calibration.
- **PQCache** (SIGMOD 2025): product quantization of keys, **per sequence at prefill**. Used to pick which tokens to fetch, not to shrink storage.
- **ClusterKV** (2024–25): clusters keys **per sequence** to pick tokens at decode.

**Low-rank**: store fewer continuous numbers per token.
- **Palu** (ICLR 2025): SVD of the K/V projections, then cache the small latent. Post-hoc.
- **MLA** (DeepSeek-V2): a low-rank KV latent trained in from scratch. The up-projection folds into the query and output weights.

**Merging and eviction**: store fewer tokens.
- **CaM, D2O, KVMerger**: merge similar tokens.
- **SnapKV**: keep the tokens the prompt's last queries attend to most.
- **StreamingLLM**: keep the first few "sink" tokens plus a recent window.

**Found in the lit check (2026-11-26, read from the arXiv pages):**
- **Transformer-FSQ** ([2611.09598](https://arxiv.org/abs/2611.09598), Nov 2026): **closest to our #4.** Replaces the K/V projections of pretrained Qwen3 (0.6B–8B) with a trained bottleneck: linear encoder, then FSQ (fixed 16-level scalar codes), then a linear decoder. One code per token per layer, shared by K, V and all heads. Only the bottleneck is trained; the backbone is frozen. LM loss, 0.25 tokens per parameter.
    - Baselines include **Palu and TransMLA (low-rank), fine-tuned on the same budget**. The FSQ bottleneck wins from 12× to 97.5× compression; low-rank wins below about 5×.
    - Values are pooled as codes before decoding (W_v applied once), which is our W_O-fold trick.
    - Gaps: no trained-VQ comparison (they argue FSQ avoids codebook collapse, but don't measure it), no backbone fine-tuning, no distillation.
- **LoopVQ** ([2611.05304](https://arxiv.org/abs/2611.05304), Nov 2026): shared VQ codebooks for K and V, initialized by k-means and then **fine-tuned with KL to the full-precision model**, weights frozen. For looped transformers (Ouro, Huginn), 0.25–0.5 bits per element.
- **NOVA-KV** ([2608.04074](https://arxiv.org/abs/2608.04074), Aug 2026): offline transforms from query/key statistics, then shared VQ for keys and INT2 for values. Frozen, no training.
- **Transformer-VQ** (Lingle, ICLR 2024): VQ keys (one codebook per layer), trained from scratch for linear-time attention. The cache is a fixed-size set of per-codeword value sums. Position appears only within a local window; there is no RoPE. See `LITREVIEW.md`.
- **TaSQ** (Cheong, Son & Yoo, 2026, [2610.03027](https://arxiv.org/abs/2610.03027)): about 1-bit VQ of pre-RoPE keys (query-guided weights, a cross-head token scale, covariance-aware groups that keep RoPE pairs together) and plain VQ of values. Fisher-weighted k-means on calibration data, nothing trained. About 12.7×. **Our published training-free baseline (F7)**, ported in `kvcluster/tasq.py`.
- **CALFA-KV** (Tian et al., 2026, [2611.10511](https://arxiv.org/abs/2611.10511)): TaSQ plus joint Gauss-Newton calibration and fp16 "anchor" tokens outside the nominal 1 bit. Noted, not run (see `LITREVIEW.md`).
- **RVQ for KV** (Kumar, 2024, [2410.15704](https://arxiv.org/abs/2410.15704)): residual VQ (8 × 2048-entry codebooks per 32-dim group) on the model's own pre-RoPE K/V outputs, with EMA codebooks and no encoder or decoder. Optional attention fine-tune. About 5.5×. Closest prior work to our F5 post-hoc baseline. See `LITREVIEW.md`.

**VQ-VAE** (2017) is not a KV method. It supplies our discrete arm's training recipe: straight-through gradients, commitment loss, an EMA codebook, and restarts for unused entries.

## What separates them

| | Table built per sequence | Shared table |
|---|---|---|
| **Model frozen** | PQCache, ClusterKV (keys, for selection); **our #2, #3** | CQ, MILLION, VecInfer, CommVQ, NSNQuant, RVQ-KV, TaSQ, CALFA-KV; **our #5** (bottleneck trained, backbone frozen) and **F5** |
| **Model trained** | — | RVQ-KV with fine-tune; Transformer-VQ (from scratch, keys only); **our #4 discrete arm** |

## Our methods

1. **Representative key (dropped).** Group tokens by value, and store one value and one key per group. It works only if the keys in the group are similar, which is just merging, or if attention picks one of them, which our probes say doesn't happen. Code: `value_cluster`.
2. **Per-sequence product VQ of values (scaling runs).** k-means on each sequence's values at prefill, with KIVI keys. Versus KIVI it used 20–38% less memory, with perplexity equal at 1k and 0.4–1.5% worse at 4–8k. It was never compared against a shared codebook, and generated tokens were kept exact. Code: `compose` with `v_mode="vq"`; notebook `archive/notebooks/kv_vq_scaling.ipynb`.
3. **Codebook test (done, 2026-11-26, Qwen2.5-0.5B).** Per-sequence vs shared codebook at equal bits, counting the per-sequence table's memory. Generated tokens use the same codebook. No training.
   - **Result: no win for per-sequence.**
     - At 2k, the table costs 2 bits per element and per-sequence loses.
     - At 8k and 1 bit per element, the two tie: wikitext perplexity 12.38 vs 12.43, PG-19 31.3 vs 30.9.
     - A shared codebook calibrated on in-domain text (wikitext train) beats per-sequence outright: 10.75 vs 12.38 at 1 bit, and 8.57 at 2 bits vs 8.59 at 2.5 bits.
   - Per-sequence k-means also took 2–6.5 s per 8k prefill, against 2.5 s for the forward pass, in our unoptimized code.
   - Code: `vqcmp.py`; notebook `archive/notebooks/kv_codebook_test.ipynb`; results in `archive/results/codebook_test.json`.
4. **Trained discrete vs trained low-rank values (main plan, Colab).** Both arms store values at 32 bits per token per head (fp16 uses 1,024), with LoRA and KL distillation to the original model on C4.
   - **Discrete:** a shared, learned product-VQ table, initialized like CQ.
   - **Low-rank:** a few PCA dims at 2–4 bits, initialized like Palu.

   See `PLAN.md`. Code: `vtrain.py`; notebook `archive/notebooks/kv_value_training.ipynb`.
5. **Trained KV bottleneck: learned product VQ vs FSQ (current, Engaging, 2026-11-30 →).** This supersedes #4. Pretrained Qwen3-0.6B, frozen. K/V projections replaced by `encoder → quantizer → decoder`, with one code per token per layer, shared by K, V and all heads (as in Transformer-FSQ). Only the bottleneck is trained. FSQ vs learned product VQ at 8, 16 and 32×, plus follow-ups F1–F5 (width control, ds at 8×, second seed, frozen codebook, post-hoc PQ). Plan and rules: `PLAN.md`. Results: `results/kvb/SUMMARY.md`. Code: `kvb.py`.

## Systems caveats: the trained KV bottleneck (option A, `kvb.py`)

The bottleneck replaces `k_proj`/`v_proj` with `enc → quantizer → dec → [k; v]`. Qwen3's per-head `k_norm` and RoPE run after `dec`, and attention is unchanged. The runs measure **LM quality at a given bit rate**. They are not a deployable compressed cache, so memory claims from them are about storage only. Checked 2026-12-01 against the code and the `tok_per_s` logs.

- **Decode cost.** Caching the code means decoding every cached token at every step. `dec` costs about G × 2048 MACs (1–2M) per token per layer, against about 4k for the attention itself, a few hundred times more.
  - **V side** can avoid this by pooling before decoding: Σ aₜ D_v zₜ = D_v(Σ aₜ zₜ), as Transformer-FSQ does. With VQ, the pooling reduces to per-code histograms of the attention weights times a precomputed table. That is a VQ-specific saving.
  - **K side** cannot be folded into the query, because of RoPE. Without it, q · D_k z_t = (D_kᵀ q) · z_t, so the query is projected once per step. With it, the score is (R_s q) · (R_t D_k z_t) = (D_kᵀ R_tᵀ R_s q) · z_t, and the projected query is different for every cached token t, which is the decoder cost again. (This is the problem MLA solves with a separate RoPE path.) Rebuilding K from VQ tables costs about m × 1024 adds per token, and the tables take about 134 MB per layer at r16. Options: decode K once and cache it (losing the K savings), split K into a foldable content part plus a small RoPE part (MLA-style; this would also make lookup-table scoring possible), or quantize in head space after RoPE.
  - `k_norm` (`w ⊙ k / rms(k)`) is *not* a blocker. `w` is diagonal and folds into the query. `1/rms(k_t)` is one scalar per token and head, which can be stored next to the codes (8 heads × fp16 = 128 bits per token per layer, about 6% of the r16 budget) or computed from the code.
- **Lookup-table scoring (ANN-style q·k from per-chunk dot-product tables) does not apply as built.** It needs scores that are linear in the codes. Here the codes sit before `dec` and RoPE. It would apply to the content part of an MLA-style split. The post-hoc `pq` baseline quantizes pre-norm, pre-RoPE [k; v], so it has the same issue.
- **VQ training is 2–4× slower than FSQ, almost all of it in the codeword assignment.** `_assign` costs only C·G MACs per token, under 2% of the layer's compute. But with an inner dimension of 2–4 it is memory-bound: it materializes an (m, N, C) fp32 distance tensor, 256 KB per token per layer at r16 (about 0.5 GB per 2048-token chunk).

  | | FSQ (tok/s) | VQ (tok/s) | VQ cost over FSQ |
  |---|---|---|---|
  | r32 (m=128) | 21.6k | 11.5k | ~40 µs/token |
  | r16 (m=256) | 20.0k | 7.9k | ~77 µs/token |
  | r8 (m=512) | 17.9k | 4.8k–5.2k | ~150 µs/token |

  The overhead scales with m and barely with ds. A fused distance-and-argmin kernel would remove most of it. `self.usage = ....item()` also forces a GPU sync in every layer on every forward pass.
- **Inference encode cost** is paid once per token, when it is appended to the cache. FSQ's encode is elementwise bound-and-round and costs almost nothing.
- **FSQ has the same decode problem** (dense `dec`, then `k_norm` and RoPE), so these caveats limit what either arm can claim about deployment. They do not change the VQ-vs-FSQ quality comparison. In VQ's favor: the V-side table trick. Against it: slower training.
