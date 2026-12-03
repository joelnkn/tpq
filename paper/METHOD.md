# Method: Trained Product Quantization (TPQ)

Draft of the paper's method section (2026-12-02). Checked against `kvcluster/kvb.py` and the run settings in
`results/kvb/*.json`. FSQ is described alongside because it shares everything except the quantizer.

## 1. What replaces what

In every attention layer, the model's key and value projections are replaced by a small trained module
(Transformer-FSQ calls it a bottleneck):

```
x  ->  encoder  ->  quantizer  ->  code (cached)  ->  decoder  ->  [k; v]  ->  k_norm, RoPE, attention
```

- **Input `x`:** the same input the K/V projections receive: the residual stream after the layer's input
  norm (1,024 dims in Qwen3-0.6B).
- **Encoder:** one linear layer with bias, from `x` to a latent of width d_z.
- **Quantizer:** turns the latent into a discrete code. This is the only part that differs between TPQ and FSQ (section 2).
- **Decoder:** one linear layer with bias, from the quantized latent to the concatenated keys and values of all
  KV heads (8 heads × 128 dims × 2 = 2,048 dims).
- **After decoding,** the model's own `k_norm` and RoPE are applied to the keys, and attention runs unchanged.

One code per token per layer serves the keys, the values and all KV heads. The code is what the cache stores.
Everything else in the model is frozen; only the encoder, decoder and (for TPQ) the codebooks change.

## 2. The quantizer

**TPQ (product quantization).** The latent is split into M sub-vectors of d_s dimensions each (d_z = M × d_s).
Each sub-vector has its own codebook of 256 codewords and is replaced by its nearest codeword. The code is the M
codeword indices, 8 bits each.

- **Codebook updates:** codewords follow a running average of the latents assigned to them (decay 0.99), not
  gradients. A codeword used by fewer than 3% of its expected share of tokens is restarted at a random latent
  from the current batch.
- **Gradients to the encoder:** passed straight through the rounding, plus a commitment loss (weight 0.25) that
  pulls latents toward their codewords, averaged over layers and added to the LM loss.
- **Sub-vector size:** 4 (2 bits per latent dimension), chosen once at 16× compression by short runs; 2
  (4 bits per dimension) at 8× was chosen afterwards.

**FSQ (finite scalar quantization), the baseline.** Each latent coordinate is squashed by tanh into a fixed
range and rounded to one of L = 16 levels (4 bits per coordinate), with gradients passed straight through the
rounding. L = 16 is the best setting in Transformer-FSQ's ablation and in ours.

FSQ can be seen as product quantization with 1-dimensional sub-vectors and a fixed, evenly spaced codebook.
TPQ differs on both counts: several dimensions are quantized together, and the codewords are fitted to the data.

## 3. Bit accounting

Storage is counted per token per layer and compared with the 16-bit K/V cache (4,096 bytes = 32,768 bits).

| Compression | Bits per token per layer | FSQ (16 levels) | TPQ (sub-vectors of 4) |
|---|---|---|---|
| 8× | 4,096 | 1,024 coordinates × 4 bits | 512 sub-vectors × 8 bits (latent width 2,048)* |
| 16× | 2,048 | 512 × 4 bits | 256 × 8 bits (latent width 1,024) |
| 32× | 1,024 | 256 × 4 bits | 128 × 8 bits (latent width 512) |

\* Pre-registered setting. With pairs instead (chosen afterwards), 8× is 512 sub-vectors × 8 bits with latent
width 1,024, the same width as FSQ.

Nothing else is stored per token: no scales, no outlier side channel, no full-precision window. TPQ's codebooks
are stored once per layer, not per token: M × 256 × d_s numbers, about 15 MB in 16-bit across all 28 layers at 16×.
At equal bits, TPQ with sub-vectors of 4 has twice FSQ's latent width, and so twice the encoder and decoder parameters.

## 4. Initialization (closed form, no training)

Fit once on 32,768 calibration tokens from the training data:

1. **Encoder:** the top principal directions of the calibration inputs `x`, each scaled so its coordinate has a
   set spread (unit variance for TPQ; for FSQ, one standard deviation lands at a third of the tanh range). If the
   latent is wider than the input (1,024), a random orthonormal mixing spreads the directions over it.
2. **Codebooks (TPQ):** k-means on the encoded calibration latents, one codebook per sub-vector.
3. **Decoder:** ridge regression (λ = 1) from the quantized latents to the original model's keys and values
   for the same tokens.

At this point the module already reproduces the original K/V approximately, with no gradient steps.

## 5. Training

- **Loss:** next-token cross-entropy of the full model (plus TPQ's commitment loss). No distillation.
- **What trains:** encoder and decoder by gradient; TPQ codebooks by the running-average update. The pretrained model is frozen.
- **Data and budget:** C4 (English), 15M tokens (0.025 tokens per model parameter, Transformer-FSQ's smallest
  budget), packed 1,024-token sequences, 16,384 tokens per step (~915 steps).
- **Optimizer:** AdamW, peak learning rate 1e-5, weight decay 0.28, 5% warmup then cosine decay
  (Transformer-FSQ's recipe), identical for both methods.

Differences from Transformer-FSQ, applied to both methods: encoder and decoder biases; C4 instead of ClimbMix;
their smallest training budget (their main runs use ten times more).

## 6. Inference: what holds and what doesn't

All results simulate quantization (quantize, then decode in floating point). Storage is counted, not measured,
and no speed claims are made.

- **Decoding cost.** Caching the code means decoding every cached token at every step; the decoder costs far
  more than attention itself. The same holds for FSQ.
- **Values can skip decoding.** Attention-weighted sums can be taken over codes before decoding (as in
  Transformer-FSQ). With TPQ this becomes a per-codeword histogram of attention weights times a precomputed table.
- **Keys can't, because of RoPE.** RoPE is applied after decoding and depends on position, so the query can't
  be folded through the decoder. A deployable version would need a separate RoPE path for keys (as in MLA) or
  quantization after RoPE.
- **Training cost.** As implemented, TPQ trains 2–4× slower than FSQ, almost all of it in the nearest-codeword
  search, which a fused kernel would largely remove.
