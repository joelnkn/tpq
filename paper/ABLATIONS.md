# Ablations to highlight

Two ablations of TPQ: **group size** (sub-vector size) and **frozen codebook**. Everything else in the
F list (PLAN.md) is supporting material.

Setup as in the main results: Qwen3-0.6B-Base, bottleneck trained on 15M C4 tokens with the backbone
frozen. BPB is bits per byte on held-out C4 (128 windows of 1024 tokens); wikitext-2 and PG-19 are
perplexity; RULER is the mean over 13 tasks at 8K tokens (650 items). Δ columns are paired differences
with 95% bootstrap CIs (over the 128 C4 windows, and over the 650 RULER items).
Reference, fp16: BPB 0.937, wikitext 14.6, PG-19 21.1, RULER 0.750.

## 1. Group size

At a fixed byte budget, group size is not a free knob. With 256 codewords per group (1 byte), the latent
width is bytes × group size, so larger groups mean a wider latent at fewer bits per number. Groups of 6
instead grow the codebook (4,096 codewords, 12 bits) to hold the width at ~1024 and 2 bits per number.
So read each step as changing the setting in the "Latent" and "Codewords" columns, not group size alone.

| Ratio | Group size | Codewords | Latent width | Bits / number | Params (M) | Codebooks (MB) | BPB | wikitext | PG-19 | RULER |
|---|---|---|---|---|---|---|---|---|---|---|
| 8× | 2 (pairs) | 256 | 1024 | 4 | 88 | 14.7 | **0.930** | **15.2** | **24.9** | **0.697** |
| 8× | 4 | 256 | 2048 | 2 | 176 | 29.4 | 0.954 | 16.7 | 26.6 | 0.571 |
| 16× | 2 (pairs) | 256 | 512 | 4 | 44 | 7.3 | *running* | | | |
| 16× | 4 | 256 | 1024 | 2 | 88 | 14.7 | 0.955 | 16.8 | 27.3 | 0.536 |
| 16× | 4, seed 1 | 256 | 1024 | 2 | 88 | 14.7 | 0.955 | 17.0 | 29.3 | 0.556 |
| 16× | 6 | 4,096 | 1020 | 2 | 88 | 234 | **0.947** | **16.0** | 27.6 | **0.570** |

FSQ at the same ratios, for reference: 8× BPB 0.941, RULER 0.642 (latent 1024, 88M params);
16× BPB 1.011, RULER 0.365 (latent 512, 44M params).

Paired differences:

| Comparison | Δ BPB | Δ RULER |
|---|---|---|
| 8×: pairs − groups of 4 | −0.024 [−0.027, −0.022] | +0.127 [+0.097, +0.157] |
| 16×: groups of 6 − groups of 4 (seed 0) | −0.008 [−0.009, −0.007] | +0.034 [+0.006, +0.061] |
| 16×: groups of 6 − groups of 4 (seed 1) | −0.007 [−0.008, −0.006] | +0.014 [−0.014, +0.042] |
| 16×: pairs − groups of 4 | *pending* | *pending* |
| 16×: pairs − FSQ (same latent width and params) | *pending* | *pending* |

Reading:
- **8×: the latent should not be wider than the layer input (1024).** Groups of 4 give a 2048-wide latent
  and lose to pairs on every metric. Pairs at 8× also match FSQ's width and parameters exactly, and beat
  it (BPB −0.011 [−0.012, −0.010], RULER +0.056 [+0.030, +0.082]).
- **16×: at fixed width and bits per number, larger groups help a little.** Groups of 6 beat groups of 4
  on BPB with CIs clear of the seed spread (≈0.003), and on wikitext. RULER improves by about the
  seed-to-seed spread (≈0.02), so it is suggestive, not conclusive. The cost is codebook storage:
  234 MB vs 14.7 MB (the 0.6B model is ~1.2 GB in fp16), and ~6× slower training from the larger
  nearest-codeword search. Groups of 6 also use 2040 of 2048 bits (0.4% under budget).
- **16× pairs (running)** completes the sweep at one ratio. It has FSQ's latent width (512), bits per
  number (4) and parameter count (44M), so it also answers whether TPQ beats FSQ at equal parameters
  and decode compute at 16× (PLAN.md F11).

Runs: `vq_r8_ds2`, `vq_r8_ds4`, `vq_r16_ds2` (running), `vq_r16_ds4` (seeds 0 and 1),
`vq_r16_ds6_C4096`, all `_t1.5e+07_s0` unless noted (PLAN.md F2, F3, F6, F11).

## 2. Frozen codebook

Same TPQ run at 16× (groups of 4), but the codebook stays at its k-means initialization: no EMA updates,
no dead-codeword restarts. Encoder, decoder and commitment loss train as usual. The k-means is fit once,
before training, on the PCA encoder's outputs for 32K calibration tokens.

| 16×, groups of 4 | BPB | wikitext | PG-19 | RULER |
|---|---|---|---|---|
| FSQ | 1.011 | 22.6 | 42.4 | 0.365 |
| TPQ, learned codebook (seed 0) | 0.955 | 16.8 | 27.3 | 0.536 |
| TPQ, learned codebook (seed 1) | 0.955 | 17.0 | 29.3 | 0.556 |
| **TPQ, frozen codebook** | 0.958 | 16.8 | 28.9 | 0.540 |

| Comparison | Δ BPB | Δ RULER |
|---|---|---|
| frozen − learned (seed 0) | +0.003 [+0.002, +0.004] | +0.004 [−0.023, +0.032] |
| frozen − learned (seed 1) | +0.003 [+0.002, +0.005] | −0.016 [−0.044, +0.013] |
| frozen − FSQ | −0.054 [−0.059, −0.049] | +0.174 [+0.144, +0.205] |

Reading:
- **Learning the codebook adds almost nothing.** Frozen is within 0.003 BPB of learned (statistically
  detectable, but about the seed spread), and RULER CIs include 0 against both learned seeds.
- **Frozen keeps the whole advantage over FSQ.** So TPQ's gain comes from quantizing numbers jointly in
  groups with a data-fitted codebook, while training the encoder and decoder around it, not from
  updating the codebook.
- Open: whether the k-means fit matters, or any fixed codebook would do (random or lattice codebook; not
  run).

Run: `vq_r16_ds4_frozen_t1.5e+07_s0` (PLAN.md F4).
