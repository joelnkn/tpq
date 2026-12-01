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
- **Transformer-VQ** (Lingle, 2023): VQ keys trained from scratch for linear-time attention.

**VQ-VAE** (2017) is not a KV method. It supplies our discrete arm's training recipe: straight-through gradients, commitment loss, an EMA codebook, and restarts for unused entries.

## What separates them

| | Table built per sequence | Shared table |
|---|---|---|
| **Model frozen** | PQCache, ClusterKV (keys, for selection); **our #2, #3** | CQ, MILLION, VecInfer, CommVQ, NSNQuant |
| **Model trained** | — | **our #4 discrete arm** |

## Our methods

1. **Representative key (dropped).** Group tokens by value, and store one value and one key per group. It works only if the keys in the group are similar, which is just merging, or if attention picks one of them, which our probes say doesn't happen. Code: `value_cluster`.
2. **Per-sequence product VQ of values (scaling runs).** k-means on each sequence's values at prefill, with KIVI keys. Versus KIVI it used 20–38% less memory, with perplexity equal at 1k and 0.4–1.5% worse at 4–8k. It was never compared against a shared codebook, and generated tokens were kept exact. Code: `compose` with `v_mode="vq"`; notebook `kv_vq_scaling.ipynb`.
3. **Codebook test (done, 2026-11-26, Qwen2.5-0.5B).** Per-sequence vs shared codebook at equal bits, counting the per-sequence table's memory. Generated tokens use the same codebook. No training.
   - **Result: no win for per-sequence.**
     - At 2k, the table costs 2 bits per element and per-sequence loses.
     - At 8k and 1 bit per element, the two tie: wikitext perplexity 12.38 vs 12.43, PG-19 31.3 vs 30.9.
     - A shared codebook calibrated on in-domain text (wikitext train) beats per-sequence outright: 10.75 vs 12.38 at 1 bit, and 8.57 at 2 bits vs 8.59 at 2.5 bits.
   - Per-sequence k-means also took 2–6.5 s per 8k prefill, against 2.5 s for the forward pass, in our unoptimized code.
   - Code: `vqcmp.py`; notebook `kv_codebook_test.ipynb`; results in `results/codebook_test.json`.
4. **Trained discrete vs trained low-rank values (main plan, Colab).** Both arms store values at 32 bits per token per head (fp16 uses 1,024), with LoRA and KL distillation to the original model on C4.
   - **Discrete:** a shared, learned product-VQ table, initialized like CQ.
   - **Low-rank:** a few PCA dims at 2–4 bits, initialized like Palu.

   See `PLAN.md`. Code: `vtrain.py`; notebook `kv_value_training.ipynb`.
