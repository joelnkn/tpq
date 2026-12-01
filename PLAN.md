# Plan: learned-codebook VQ vs FSQ in a trained KV bottleneck

Rewritten 2026-11-30 after the literature review (`LITREVIEW.md`). The previous plan (trained discrete vs trained low-rank *values*) is mostly answered by Transformer-FSQ (arXiv 2611.09598). Its discrete arm is a linear encoder plus 16-level scalar rounding. That is exactly our old low-rank arm, and it beats fine-tuned Palu/TransMLA beyond ~8–12× compression. The previous plan is kept in git history (`7750b38`).

## The question

> At equal bytes per token, in a trained KV bottleneck, does a **learned product-VQ codebook** beat **FSQ** (fixed per-coordinate grid)?

Transformer-FSQ chose FSQ and explicitly did not train a learned-VQ quantizer ("Gumbel and EMA relaxations we did not evaluate"). Its only VQ baseline, VecInfer, is training-free. Papers that do train KV codebooks (LoopVQ, CommVQ) freeze everything else and have no FSQ or low-rank baseline.

Why VQ might win:
- **Their own ablation hints at it.** At fixed bytes, 16 levels per coordinate beat both 4 and 256. Coarse scalar grids lose at ~2 bits/dim, and joint coding is what fixes that in rate-distortion terms.
- **Decode compute.** A codebook index can be pre-multiplied through W_v and W_O, so value aggregation becomes a weighted histogram over C entries.

Why it might not:
- codebook collapse
- in vision, FSQ ≈ VQ
- the trained encoder may absorb whatever advantage VQ has

## Setup (both arms identical except the quantizer)

**Model.** Qwen3-0.6B-Base, the paper's smallest model, so their tables give a reference.
- 28 layers, 8 KV heads, head dim 128, QK-norm.
- fp16 K+V costs 4,096 bytes per token per layer.

**Bottleneck (per layer, following Transformer-FSQ).**
- `x` is the residual stream after `input_layernorm`, i.e. the input to `k_proj`/`v_proj`.
- `z = Q(E x + b_e)` gives one code per token per layer, shared by K, V and all KV heads.
- `[k; v] = D z + b_d`, then the model's own `k_norm` and RoPE apply to `k`.
- `k_proj`/`v_proj` are replaced. Everything else is frozen.
- Departures from the paper (both arms get them equally):
  - We add encoder and decoder biases.
  - We train on C4 instead of ClimbMix.

**Init (closed form, both arms).**
- Encoder rows are the top PCA directions of calibration residuals, each scaled per direction. FSQ: 1σ at a third of the tanh range. VQ: unit variance.
- If the VQ latent is wider than the hidden size (1,024), a random orthonormal mixing is applied.
- VQ codebooks start from k-means on the encoded calibration latents.
- Decoder: ridge regression (λ = 1) from quantized latents to the original `[k_proj x; v_proj x]`.
- Calibration: 32,768 tokens.

**Quantizers.**
- **FSQ:** tanh-bounded, L = 16 levels (4 bits per coordinate), straight-through gradient. G coordinates cost 4G bits.
- **VQ:** G' coordinates split into m chunks of `ds` dims, each with its own C-entry codebook, costing m·log2(C) bits.
  - Codebooks are updated by EMA (decay 0.99), not by gradient.
  - Commitment loss β = 0.25. Dead entries are restarted from random batch latents.
  - Straight-through gradient to the encoder.

**Budgets (bytes per token per layer; all integers, no per-token metadata).**

| Ratio vs fp16 | Bytes | FSQ G (4 b/dim) | VQ (C=256, ds=2): m, G' | VQ (C=256, ds=4): m, G' |
|---|---|---|---|---|
| 8× | 512 | 1024 | 512, 1024 | 512, 2048 |
| 16× | 256 | 512 | 256, 512 | 256, 1024 |
| 32× | 128 | 256 | 128, 256 | 128, 512 |

VQ geometry (ds = 2, 4 bits/dim, the same rate per dim as FSQ; or ds = 4, 2 bits/dim with twice the dims) is picked once, at 16×, by short runs. FSQ's L = 16 was picked by the paper's own ablation, so the two arms get comparable tuning.

**Training.** Frozen backbone, LM (next-token cross-entropy) loss, as in the paper.
- 15M tokens = 0.025 tokens per parameter, the paper's smallest budget.
- C4 `en` train shard 0, 1,024-token packed sequences, 16,384 tokens per step (~915 steps).
- AdamW: peak LR 1e-5, weight decay 0.28, 5% warmup then cosine (the paper's recipe). The LR is a flag; if a short check shows 1e-5 is far too low at this budget, raise it for both arms equally and record that here.

## Evaluation (all held out from training)

| Metric | Data | Role |
|---|---|---|
| Bits per byte | 128 × 1,024-token windows of C4 validation | **Primary.** Paired bootstrap over windows. |
| RULER | 13 tasks × 50 items at 8,192 tokens (lm-eval-harness), as in the paper | **Primary.** Paired bootstrap over items. |
| Perplexity | wikitext-2 test, 64 × 1,024 | Secondary |
| Perplexity | PG-19, 16 × 8,192, beyond training length | Secondary |

Reference points, all evaluation only:
- the fp16 model
- each arm at its closed-form init (0 training tokens), to show how much training adds per quantizer

## Runs

1. **Smoke test.** A tiny random Qwen3 on CPU (`scripts/kvb_smoke.py`), then one 1-minute GPU job.
2. **VQ geometry selection** at 16×: ds = 2 vs ds = 4, 3M tokens each. Pick by C4 validation BPB.
3. **Main grid:** {FSQ, VQ-best} × {8×, 16×, 32×} at 15M tokens, giving 6 runs. Each run also evaluates its own init.
4. **RULER** for each of the 6 checkpoints and the fp16 model.

Estimated cost: well under 1 GPU-hour per training run on H100/H200, ~10–15 GPU-hours total. Every job fits in `mit_normal_gpu`'s 6-hour limit.

## Decision rule (fixed before running)

**VQ wins** if, at 2 of the 3 ratios, both hold:
- VQ's C4 BPB is lower than FSQ's, with the 95% paired bootstrap interval excluding 0;
- VQ's RULER mean is not lower than FSQ's (its interval includes 0 or favors VQ).

Then:
- **Win:** follow up with option B from `LITREVIEW.md` (LoRA + KL distillation, 2×2 at one ratio), a second seed, and Qwen3-1.7B.
- **Tie:** report as "learned codebooks don't beat FSQ in trained KV bottlenecks". That is still the missing data point, and the paper is short.
- **Loss:** report it the same way, noting codebook usage statistics (collapse vs genuine).

## Caveats

- Quantization is simulated (quantize then decode in bf16/fp32). Bytes are counted, not measured. No kernels, so no speed claims.
- VQ codebooks are a fixed global table, counted once rather than per token. At most 512 × 256 × 4 floats per layer, about 14 MB fp16 in total.
- One model, one seed, a small token budget. The claim is about the quantizer under an identical short recipe.

## Files

- `kvcluster/kvb.py`: bottleneck modules (FSQ, product VQ), calibration and init, install on Qwen3, training, evals.
- `scripts/kvb_train.py`: one run (init → train → save → evals) → `results/kvb/<run>.json`, checkpoint in `$KV_POOL/kvb/<run>/`.
- `scripts/kvb_ruler.py`: RULER for a checkpoint (or fp16) via lm-eval.
- `scripts/kvb_smoke.py`: CPU test with a tiny random Qwen3.
- `slurm/kvb_*.sh`: submit helpers for each stage.
