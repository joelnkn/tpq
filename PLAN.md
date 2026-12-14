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

## Result of the main grid (2026-12-01)

**Verdict: VQ wins** (16× and 32×). Paired 95% CIs, VQ − FSQ:

| ratio | C4 BPB | RULER @8k (FSQ → VQ) |
|---|---|---|
| 8× | +0.013 [+0.011, +0.015] | 0.642 → 0.571, −0.071 [−0.103, −0.039] |
| 16× | −0.057 [−0.062, −0.052] | 0.365 → 0.536, +0.170 [+0.141, +0.201] |
| 32× | −0.145 [−0.151, −0.139] | 0.144 → 0.298, +0.154 [+0.125, +0.182] |

fp16: 0.9365 BPB, RULER 0.750. FSQ 16× RULER matches Transformer-FSQ (0.32), so the baseline is faithful.

## Follow-up runs (before option B)

Current outcomes for F1–F5 are in `results/kvb/SUMMARY.md` (generated, kept up to date).

Five questions the main grid can't answer. Each run is one training job (15M tokens, same recipe)
plus one RULER job. Submit with `slurm/kvb_submit.sh followup`.

**F1. Width control: is it the codebook, or just a wider latent?** At equal bits, VQ (8 bits per
4-dim chunk) has a latent twice as wide as FSQ with L=16 (4 bits per dim), and twice the
encoder/decoder parameters. FSQ with L=4 (2 bits per dim) matches VQ's width and parameter count
exactly, so the only remaining difference is joint (codebook) vs per-coordinate quantization.

| run | spec | matches |
|---|---|---|
| `fsq_r16_L4_t1.5e+07_s0` | FSQ, L=4, G=1024 | `vq_r16_ds4` (G'=1024, 88M params) |
| `fsq_r32_L4_t1.5e+07_s0` | FSQ, L=4, G=512 | `vq_r32_ds4` (G'=512, 44M params) |

Rule: at each ratio, compare against both VQ and FSQ-L16 (paired CIs, C4 BPB and RULER).
- VQ still beats FSQ-L4 (BPB CI excludes 0, RULER not lower) at both ratios → the advantage is the
  learned codebook. This is the claim we want.
- FSQ-L4 ≈ VQ → the advantage is "wider, coarser latent", not the codebook. Reframe the result
  around width vs levels; it would also contradict Transformer-FSQ's Table 8 (L=16 > L=4 at 28×).
- Mixed across ratios → report both, no clean claim.

**F2. Why does FSQ win at 8×?** Hypothesis: VQ ds=4 at 8× has G'=2048, twice the hidden size
(1024), so the encoder is overcomplete and wastes bits. ds=2 gives G'=1024.

| run | spec |
|---|---|
| `vq_r8_ds2_t1.5e+07_s0` | VQ, ds=2, m=512, G'=1024 |

Rule: if it beats FSQ 8× on C4 BPB (CI excludes 0) and RULER isn't lower, the crossover is a
geometry artifact and VQ wins at all three ratios *when ds is chosen per ratio*. This is post hoc
(ds was picked at 16× only), so it is reported as exploratory and the pre-registered 8× result
stands as-is.

**F3. Seed variance at 16×.** The CIs above resample eval items, not training runs. One extra seed
per arm (seed 1 = different init and C4 train shard 1):

| run | spec |
|---|---|
| `fsq_r16_t1.5e+07_s1` | FSQ, L=16, G=512 |
| `vq_r16_ds4_t1.5e+07_s1` | VQ, ds=4 |

Rule: the seed-1 VQ − FSQ gap must have the same sign with its paired CI excluding 0 on BPB,
and RULER not lower. Report the seed-to-seed spread of each arm next to the gap (0.057 BPB,
0.17 RULER). If the gap flips, the main result is downgraded to "not robust".

**F4. Learned or just joint? Frozen codebook.** F1 rules out width; it leaves two explanations
for VQ's win: quantizing 4 dims jointly (cell shaping), or learning the codebook. Same VQ 16×
run, but the codebook stays at its k-means init (no EMA updates, no dead-entry restarts);
encoder, decoder and commitment loss train as usual (`--freeze-codebook`).

| run | spec |
|---|---|
| `vq_r16_ds4_frozen_t1.5e+07_s0` | VQ, ds=4, codebook fixed at k-means init |

Rule: compare against learned `vq_r16_ds4` and `fsq_r16` (paired CIs).
- Frozen ≈ learned (BPB CI includes 0 or |Δ| < 0.01, RULER CI includes 0) → the benefit is joint
  quantization; codebook learning is unnecessary. Next arm: a fixed lattice codebook (E8 / TurboQuant-style).
- Learned clearly better → the claim is "learned codebooks".
- Frozen ≤ FSQ → a data-fitted but static codebook is not enough; learning is the whole effect.

**F5. Post-hoc codebook baseline: train normally, quantize after.** The unmodified pretrained
model (its own k_proj/v_proj, nothing trained), with a product-VQ codebook fit by k-means to its
actual [k; v] (pre-k_norm, pre-RoPE, the same point our bottleneck replaces) on the same 32K
calibration tokens. Same bytes: 8 bits per chunk, C=256, so the chunk width is set by the budget:
4 / 8 / 16 dims of the 2048-dim [k; v] at 8× / 16× / 32× (`--quant pq`).

| run | spec |
|---|---|
| `pq_r8_s0`, `pq_r16_s0`, `pq_r32_s0` | m = 512 / 256 / 128 chunks over [k; v] |

This is our own implementation of the standard training-free codebook approach (the family of
CommVQ / VecInfer, without their extras), so the comparison is like-for-like rather than taken
from other papers. Report it next to trained FSQ and trained VQ at each ratio (paired CIs). The
question is how much training the bottleneck buys over quantizing the original cache with the
same kind of codebook.

**Cost.** 6 runs. Training is 15–55 min each, RULER 1.5–2.5 h each (as in the main grid), so
~15–18 GPU-hours; with the 2-GPU per-user cap, ~9–10 h wall clock. Every job fits in 6 h.

**Then option B** (only if F1 says the codebook matters): unfreeze LoRA adapters on the backbone
and train with KL distillation from the fp16 model, 2×2 {FSQ, VQ} × {frozen, LoRA} at 16×. This
needs new code (LoRA + teacher logits in `kvb.train`), so it gets its own plan after F1–F3.

## Follow-up results (2026-12-01)

C4 BPB (wikitext ppl) / RULER @8k. fp16: 0.937 (14.6) / 0.750.

| arm | 8× | 16× | 32× |
|---|---|---|---|
| post-hoc PQ on original [k;v] (F5) | 1.010 (19.2) / 0.368 | 1.382 (82.5) / 0.006 | 1.929 (591) / 0.003 |
| trained FSQ, L=16 | 0.941 (15.8) / 0.642 | 1.011 (22.6) / 0.365 | 1.162 (46.7) / 0.144 |
| trained FSQ, L=4, width = VQ's (F1) | | 1.060 (26.9) / 0.231 | 1.167 (46.1) / 0.104 |
| trained VQ, ds=4 | 0.954 (16.7) / 0.571 | 0.955 (16.8) / 0.536 | 1.018 (23.1) / 0.298 |
| trained VQ, ds=2 (F2, post hoc) | 0.931 (15.2) / 0.697 | | |
| trained VQ, frozen k-means codebook (F4) | | 0.958 (16.8) / 0.540 | |
| seed 1: FSQ / VQ (F3) | | 1.014 / 0.377; 0.955 / 0.556 | |

Verdicts against the rules above (paired 95% CIs, 650 RULER items):
- **F1 (width): codebook, not width.** VQ − width-matched FSQ: BPB −0.106 / −0.151, RULER +0.305 / +0.194 at 16× / 32×. Widening FSQ hurts it.
- **F2 (8×): geometry artifact.** VQ ds=2 − FSQ: BPB −0.011 [−0.012, −0.010], RULER +0.056 [+0.030, +0.082]. Exploratory; the pre-registered 8× result stands.
- **F3 (seed): robust.** Seed-1 VQ − FSQ: BPB −0.060 [−0.066, −0.055], RULER +0.179 [+0.147, +0.210]; seed-to-seed spread ≤ 0.02 RULER, ≤ 0.004 BPB.
- **F4 (frozen): joint quantization, not learning.** Frozen − learned: BPB +0.003 [+0.002, +0.004] (< 0.01), RULER +0.004 [−0.024, +0.033] and −0.016 [−0.044, +0.013] vs the two learned seeds.
- **F5 (post-hoc): training is the largest effect.** Trained VQ − post-hoc PQ, RULER: +0.33 / +0.53 / +0.30 at 8× / 16× / 32×. Post-hoc retrieval collapses from 16× on, despite 4–20% [k;v] reconstruction error.

Ranking of effects: end-to-end training of the bottleneck ≫ joint (codebook) vs per-coordinate
quantization > learning the codebook (≈ 0). Next per F4's rule: a fixed structured codebook
(E8 lattice / TurboQuant-style) in the trained bottleneck.

## Planned, on hold (not approved to run)

**F6. Does joint quantization keep helping with bigger chunks?** F4 says the gain is from
quantizing dims jointly, but we only tried ds ∈ {2, 4}, because C=256 (one byte per chunk) ties ds
to the latent width: G' = bytes × ds. ds > 4 at C=256 makes the latent wider than hidden
(1 bit/dim at ds=8), which F2 showed hurts. So hold the width (G' ≈ hidden = 1024) and bits/dim
(2) fixed and grow ds by growing C = 2^(2·ds). The catch: exact budgets are powers of two
(2048 bits at 16×), so b = log2 C must be a power of two too (C ∈ {16, 256, 65536}). Chosen
workaround (2026-12-01): **allow a small budget shortfall** and record the true bytes, e.g.
ds=6, C=4096 (12 bits/chunk): 170 chunks = 2040 bits, G'=1020, 0.4% under budget, which handicaps
VQ, so the comparison stays conservative. Per-chunk codebooks: ~0.4 GB fp32 over 28 layers;
nearest-entry search 16× the ds=4 cost.

| run | spec |
|---|---|
| `vq_r16_ds6_C4096_t1.5e+07_s0` | 16×, ds=6, C=4096, m=170 (2040 / 2048 bits) |

Compare against VQ ds=2 (C=16 at 16×, if run) and ds=4 (paired CIs). ds=8 / C=65536 only if the
trend continues (needs a shared codebook or residual VQ for memory). Code change: `make_spec`
(`kvcluster/kvb.py`) must accept a non-dividing budget (floor m) and report the bytes used.

**F10. How far does a closed-form (untrained) bottleneck go?** F7–F9 suggest the main advantage
over TaSQ is structural: quantizing the layer input x (1024 dims) instead of [k; v] (2048 dims,
rank ≤ 1024) gives 2 bits per number instead of 1. The untrained bottleneck (PCA whitening,
k-means, least-squares decoder) already beats TaSQ at 16× (C4 BPB 1.004 vs 1.130). With an fp16
sink it reaches 0.975, against 0.955 for trained VQ. Steps, all eval-time on calibration data
(no gradient training):
1. closed-form VQ + fp16 sink, at 8×, 16× and 32×, with RULER (needs a mask-aware sink for
   left-padded batches);
2. TaSQ's ideas moved to x space (below);
3. if (1)–(2) come close to trained, the paper's claim shifts: the structure does most of the work,
   and training adds little.

At 32× (untrained VQ 1.535 vs trained 1.018; TaSQ g16b8 1.605) the latent is narrower than x
(G = 512), so PCA throws away half the directions. That's where an importance-aware choice of
directions should matter most.

*TaSQ's tricks in x space.* Error in x reaches the loss only through k = W_k x and v = W_v x. So
"which error matters" becomes a 1024×1024 metric A per layer instead of per-channel weights.
Options: A = W_k^T M W_k (TaSQ's query statistic, full matrix; linearized through k_norm) plus a V
term; or the Fisher A = E[g g^T] with g = W_k^T dL/dk + W_v^T dL/dv (one backward pass, as in
GPTQ). Then:
- importance-aware PCA: pick and scale latent directions by variance under A rather than plain
  variance (reverse water-filling), so bits go where errors cost;
- weighted k-means: weight tokens by importance. The sink should get a large weight and its own
  codewords;
- the decoder stays least-squares;
- per-token scale: probably little use, since x is already RMS-normalized per token;
- channel grouping: moot after PCA (coordinates are decorrelated).

Expect the most at 32×.

**F11. Parameter- and compute-matched TPQ vs FSQ.** At 16× and 32×, TPQ (ds=4) has twice FSQ's
latent width (1024 vs 512 at 16×), so its encoder + decoder have ~2× the parameters
(3.1M vs 1.6M per layer; 88M vs 44M total; the original k_proj + v_proj are 59M) and ~2× the
per-token decode FLOPs. In a deployment that stores codes, K must be decoded per cached token per
step (k_norm and RoPE sit after the decoder, so it can't be absorbed); V can be absorbed into
o_proj. F1 (FSQ widened to TPQ's width) shows extra width doesn't help FSQ, but not that TPQ wins
without it. TPQ at ds=2 (C=256, 4 bits/dim, same as FSQ) has exactly FSQ's widths, so it matches
parameters and decode compute. At 8× this already exists and TPQ wins (F2: `vq_r8_ds2`, BPB 0.931
vs 0.941, RULER 0.697 vs 0.642). At 16× only the 3M-token select run exists (`sel_vq_r16_ds2`,
1.021, not comparable to FSQ's 15M).

| run | spec |
|---|---|
| `vq_r16_ds2_t1.5e+07_s0` | 16×, ds=2, C=256, m=256, G=512 (= FSQ 16× width) |
| `vq_r32_ds2_t1.5e+07_s0` | 32×, ds=2, C=256, m=128, G=256 (= FSQ 32× width) |

Each run is train + eval (~35 min), then RULER (~1.5–2.5 h), so about 5 GPU-hours in total. Rule:
paired CIs vs `fsq_r{16,32}` at the same width, using the main grid's rule (BPB CI below 0, RULER
not lower).
- TPQ wins at both → the advantage holds at equal parameters and decode compute. Report ds=2 next
  to ds=4 as the cost/quality trade-off.
- Tie or loss → part of TPQ's gain at 16–32× is bought with 2× width. Report ds=4's parameter and
  decode-compute cost alongside its gain.

Both runs are covered by the existing code (`kvb_train.py --quant vq --ratio R --ds 2`); the 16× run
is the `f11` stage of `slurm/kvb_submit.sh`. **16× submitted 2026-12-02** (jobs 31415147 / 31415148):
trained (BPB 0.991), RULER not yet in `results/kvb/`. 32× not run.

**F12. Group size at fixed latent width and bits per number (16×).** F6's sweep mixed axes: at 256
codewords, group size also sets the width. Hold width = 1024 and 2 bits per number; grow codewords with
the group: groups of 1 (C=4), 2 (C=16), 4 (C=256, main grid), 6 (C=4096, F6). Groups of 1 is a learned
4-level scalar quantizer; compare with F1's FSQ at 4 levels and the same width (evenly spaced levels).
Runs `vq_r16_ds1_C4_t1.5e+07_s0`, `vq_r16_ds2_C16_t1.5e+07_s0` (submitted 2026-12-02: train
31416651 / 31416649, RULER 31416687 / 31416650; now the `f12` stage). Report paired CIs against groups of 4.
As of this commit, only `vq_r16_ds2_C16`'s training result is in `results/kvb/` (BPB 0.993).

*Run-to-question map for the group-size and codebook runs.* The byte budget is the only thing all TPQ
runs share. Within it, group size, codewords per group and latent width (= groups × group size) trade
off. Each question fixes two of them, so each run answers exactly one question.

| Run (`_t1.5e+07_s0`) | Ratio | Group | Codewords | Latent | Bits / number | Params | Question | Status |
|---|---|---|---|---|---|---|---|---|
| `vq_r16_ds1_C4` | 16× | 1 | 4 | 1024 | 2 | 88M | Q1 | submitted, no result in repo |
| `vq_r16_ds2_C16` | 16× | 2 | 16 | 1024 | 2 | 88M | Q1 | trained; RULER pending |
| `vq_r16_ds4` (+ seed 1) | 16× | 4 | 256 | 1024 | 2 | 88M | Q1 (main-grid 16× TPQ) | done |
| `vq_r16_ds6_C4096` | 16× | 6 | 4,096 | 1020 | 2 | 88M | Q1 (F6) | done |
| `vq_r8_ds2` | 8× | 2 | 256 | 1024 | 4 | 88M | Q2 (F2) | done |
| `vq_r8_ds4` | 8× | 4 | 256 | 2048 | 2 | 176M | Q2 (main grid) | done |
| `vq_r16_ds2` | 16× | 2 | 256 | 512 | 4 | 44M | Q3 (F11) | trained; RULER pending |
| `fsq_r16` | 16× | (1) | 16 levels | 512 | 4 | 44M | Q3 comparison point | done |
| `vq_r16_ds4_frozen` | 16× | 4 | 256 | 1024 | 2 | 88M | Q4 (F4) | done |

- **Q1. Do larger groups help at fixed latent width (1024) and 2 bits per number?** Codewords grow with
  the group (bits per group = 2 × group size). Groups of 1 vs F1's 4-level FSQ isolates learned vs evenly
  spaced levels.
- **Q2. Why did groups of 4 lose at 8×?** 256 codewords fixed; group size sets the width (1024 vs 2048).
- **Q3. Is TPQ's advantage over FSQ just width and parameters?** Pairs with 256 codewords match FSQ's
  width, bits per number, parameters and decoder compute (8×: `vq_r8_ds2` vs `fsq_r8`, done).
- **Q4. Does the codebook need to be learned?** Frozen k-means codebook vs learned.

**F13. Same TPQ config, parameters matched to FSQ by low-rank encoder/decoder (not yet run).** F11
matches FSQ's parameters by changing TPQ's config (pairs, width 512), which also changes the quantizer.
This keeps the main-grid config (16×, groups of 4, 256 codewords, latent width 1024) and factorizes the
linear maps instead: enc = B_e A_e (1024 → r → 1024), dec = B_d A_d (1024 → r → 2048). Per layer, FSQ
16× has 1024·512 + 512·2048 = 1.57M weights; TPQ full rank has 3.15M. Options:

| variant | encoder | decoder | params / layer | matches |
|---|---|---|---|---|
| A: low-rank decoder only | full (1.05M) | rank 171 | 1.57M | parameters |
| B: both low rank, same r | rank 307 | rank 307 | 1.57M | parameters |
| C: low-rank decoder only | full (1.05M) | rank 341 | 2.10M | per-token decode FLOPs (1024 → r → 2048 vs FSQ's 512 → 2048) |

Caveat: every parameter-matched rank is below 512, so TPQ's decoded K/V lives in a smaller subspace
than FSQ's (rank ≤ 512). That handicaps TPQ, so a win here is strong evidence; a loss is ambiguous
between "TPQ needs the parameters" and "this factorization is a poor way to cut them". Run C alongside
A or B to separate parameter count from decode compute.

Code needed: a rank option in `KVBottleneck` (two Linear layers per map), init by truncated SVD of the
closed-form encoder / least-squares decoder, and a spec field for the rank. ~35 min train + ~2 h RULER
per variant. Compare with paired CIs against `fsq_r16` (same rule as the main grid), full-rank
`vq_r16_ds4`, and F11's `vq_r16_ds2`.

## F7: published training-free baseline (TaSQ)

F5 compares against our own minimal post-hoc product VQ. F7 compares against the strongest
published training-free KV VQ we found for this regime: **TaSQ** (Cheong, Son, Yoo, Oct 2026,
[2610.03027](https://arxiv.org/abs/2610.03027)).
- It is built for about 1 bit per element and quantizes pre-RoPE keys after `k_norm`. That is the
  same point F5 quantizes (F5 is before `k_norm`).
- It was evaluated on Qwen3-4B, which also has qk-norm, so the method already handles our architecture.
- It reports RULER NIAH and perplexity, the closest metrics to ours.
- LoopVQ and CALFA-KV both compare against it. LITREVIEW.md says why it was chosen over VecInfer,
  KIVI and CALFA-KV.

**Port.** `kvcluster/tasq.py` ports the released code (github.com/mscheong01/tasq @ 28532bc,
Apache-2.0) with the flags its build script ships:
- query-guided channel weights from the causal diag(M);
- one fp16 RMS scale per token, shared across all KV heads;
- covariance-aware channel grouping by min-weight matching, with RoPE pairs kept together;
- per (layer, KV head, group) codebooks fit by Fisher-weighted k-means (k-means++ init, 100 iterations);
- values as plain contiguous VQ.

`scripts/tasq_smoke.py` checks that the closed-form diag(M) equals brute force, that the codec is
near-lossless when there are more entries than calibration points, and that cached decoding equals
the full forward pass.

Deviations, fixed in advance:
1. **No full-precision recent window or prefix.** Every token is quantized, so bytes are equal to
   our runs. TaSQ's own perplexity runs also used none.
2. **Calibration on C4 train shard 0,** the domain our bottlenecks train and calibrate on, instead
   of GPQA + code. The amount is TaSQ's: 64 windows × 2048 tokens.
3. **k-means distances in fp32** instead of their fp16 CUDA kernel.

| run | g × bits | K / V bits per element | ratio | role |
|---|---|---|---|---|
| `tasq_g8b8_s0` | 8 dims, 256 entries | 1.016 / 1.000 | 15.9× | **main**: vs our 16× (TaSQ gets 0.8% more bits) |
| `tasq_g8b10_s0` | 8 dims, 1024 entries | 1.266 / 1.250 | 12.7× | TaSQ's published configuration (26% more bits than our 16×) |
| `tasq_g4b8_s0` | 4 dims, 256 entries | 2.016 / 2.000 | 7.97× | exploratory: vs our 8× (not a published TaSQ setting) |
| `tasq_g16b8_s0` | 16 dims, 256 entries | 0.516 / 0.500 | 31.5× | exploratory: vs our 32× (not a published TaSQ setting) |

Codebooks are stored once (fp16) and not counted per token, as for our VQ. Their size goes in the
results (TaSQ for 0.6B, K + V: about 29 MB at g8b8 and 117 MB at g8b10; ours: at most about 14 MB).

**Validity gate, checked before any comparison is reported.** `tasq_g8b8` must beat our F5
`pq_r16` on C4 BPB (CI below 0). Both are training-free at about the same bits, and TaSQ is the
stronger method. If it doesn't, suspect the port and debug it before reporting anything from F7.

**Rule.** At 16×, compare `vq_r16_ds4_s0` and `fsq_r16_s0` (each separately) with `tasq_g8b8`. A
trained arm wins if its BPB CI is below 0 and its RULER is not lower.
- Trained VQ wins → the claim holds against the best published training-free method at equal bytes.
- TaSQ ≥ trained VQ → training's value over the best training-free method is not shown at 16×.
  Weaken the headline to "beats our own post-hoc baseline" (F5).
- **Stretch:** if trained VQ at 16× also beats `tasq_g8b10` by the same rule, report "beats TaSQ's
  published configuration with 21% fewer bits".
- **8× and 32×:** report the CIs as exploratory. They describe TaSQ's method extended to rates its
  paper didn't test, not TaSQ itself.

**Cost.** 4 calibrate+eval jobs (calibration is a few minutes of forward/backward plus k-means and
CPU matching; well under 3 h each) and 4 RULER jobs (1.5–2.5 h each). About 10–14 GPU-hours.
Submit with `slurm/kvb_submit.sh tasq`.

**Considered and not run:**
- **KIVI-2bit.** It can't reach 8× at equal bytes: 2 bits plus fp16 scale and zero-point per
  128-token group is 2.25 bits, about 7.1×. Its fp16 residual window and per-channel quantization
  over token groups also need a position-dependent cache, so our one-pass K/V hook can't simulate
  it faithfully. Transformer-FSQ already reports KIVI on this model and benchmark.
- **CALFA-KV** (Nov 2026, [2611.10511](https://arxiv.org/abs/2611.10511)). It builds on TaSQ and
  scores higher in its own tables, but:
  - its fp16 "anchor" tokens (up to 56 per layer and head) sit outside its nominal bit rate;
  - its joint Gauss-Newton calibration is closer to training than to calibration;
  - it reports task accuracy only, on 4B–30B instruct models.

  Worth adding later as "current best" with anchors either off or counted; see LITREVIEW.md.

## F8: where does the K/V error go, and does training move it?

TaSQ's premise is that quantization error matters more in some places than in others. It weights
key channels by how much queries use them (diag M), and it gives each token its own scale. Our
bottleneck is trained on the LM loss and was never told where error is cheap. F8 measures where each
method actually puts its error. It is descriptive: no runs, just one analysis job over existing
checkpoints.

**What is compared.** Every method is compared with the original model's keys (after `k_norm`,
before RoPE) and values (`v_proj` output), the one space all methods share. All at 16×:
- FSQ and VQ ds=4, both at their closed-form init and trained;
- frozen-codebook VQ;
- post-hoc PQ;
- TaSQ g8b8.

Held-out C4 validation, 16 windows of 1024 tokens. Two modes: **local** (each layer gets the
original model's input) and **end to end** (errors compound; plus per-token KL against the
original model).

**Measured.** For K and V: raw error per layer, per KV head × channel, and per token. Plus
importance-weighted versions:
- K, weighted by query use: diag(M) per channel, and the actual attention-logit error q·RoPE(Δk);
- V, weighted by attention: the error in the attention output, and error against the attention
  mass each token receives.

Summaries:
- **Alignment:** importance-weighted error relative to raw error. Below 1 means error sits where
  it matters less.
- **Concentration:** the share of error in the top 10% of channels and the top 1% of tokens.
- **Spread across layers.**

**Expectations, written down before looking:**
1. Training lowers alignment for K: error moves into channels the queries use less. Trained <
   its init, and closer to (or below) TaSQ, which does this by design.
2. Training lowers V error on tokens that receive a lot of attention (attention sinks), relative
   to init.
3. Frozen and learned VQ look the same (F4 found ≈ equal BPB). If they differ, codebook learning
   changes where error goes even though it doesn't change the total.
4. Raw error is not more even after training; importance-weighted error may be.

**Cost and files.** One GPU job, ~1 h (`scripts/kv_error_dump.py` → `$KV_POOL/kverr/kv_error.pt`).
Figures and a summary come from `scripts/kv_error_figures.py` (CPU) →
`results/kvb/figures/kverr_*.png` and `results/kvb/kv_error_summary.json`.

### F8 results (2026-12-02)

Local mode, 16 held-out C4 windows; `results/kvb/kv_error_summary.json`, `results/kvb/figures/kverr_*.png`.

| | rel. K err | rel. V err | rel. attn-out err | K channel align | K logit align | e2e KL |
|---|---|---|---|---|---|---|
| FSQ init | 0.011 | 0.157 | 0.458 | 0.34 | 12.41 | 1.553 |
| FSQ trained | 0.013 | 0.201 | 0.603 | 0.39 | 2.46 | 0.271 |
| VQ init | 0.008 | 0.112 | 0.084 | 0.53 | 1.32 | 0.202 |
| VQ trained | 0.008 | 0.115 | 0.127 | 0.53 | 0.41 | 0.115 |
| VQ frozen | 0.008 | 0.120 | 0.120 | 0.53 | 0.44 | 0.122 |
| post-hoc PQ | 0.028 | 0.306 | 0.543 | 0.47 | 4.65 | 1.419 |
| TaSQ g8b8 | 0.018 | 0.331 | 0.191 | 0.21 | 0.99 | 0.591 |

K logit align = attention-weighted logit MSE ÷ logit MSE averaged over all causal pairs (above 1 = the
error lands on the keys that get attended).

Against the expectations:
1. **Not met.** Training does not move K error into channels the queries use less (FSQ 0.34 → 0.39,
   VQ 0.53 → 0.53). TaSQ is lowest (0.21), as designed.
2. **Weak.** Per-token relative V error (‖Δv‖²/‖v‖², sink excluded) is mildly lower on tokens that get
   more attention, for every method (about 1.15× the mean in the least-attended decile and 0.82× in
   the most). Trained FSQ tilts slightly more than its init; trained VQ is the same as its init.
3. **Met.** Frozen and learned VQ are the same on every measure.
4. **Met, more strongly than expected.** Training makes raw error *worse*: FSQ V 0.157 → 0.201,
   attention output 0.46 → 0.60; VQ attention output 0.084 → 0.127. Yet KL drops 6× (FSQ) and 2× (VQ).

**Where the logit error went: the attention sink.** Position 0 of each window receives ~50% of all
attention. Its share of the attention-weighted logit error:

| | init | trained |
|---|---|---|
| FSQ | 0.96 | 0.84 |
| VQ | 0.71 | 0.27 |

The references: VQ frozen 0.31, post-hoc PQ 0.90, TaSQ 0.003 (TaSQ's per-token scale handles the
sink almost exactly). Positions 1–15 get average error for every method. So the "logit error on
attended keys" ratio above is almost entirely about one token.

Takeaways:
- Most of what training buys at the K side is getting the sink key right.
- An fp16 sink token (as KIVI/StreamingLLM-style methods keep) or TaSQ-style per-token scale might
  give an untrained or FSQ bottleneck much of that for free. Untested.
- FSQ still leaves 84% of its attention-weighted logit error on the sink. F9 shows this is *not*
  why trained FSQ trails VQ at 16×: giving it an exact sink changes almost nothing.
- The sink's *relative* V error is large for FSQ (17×) and PQ (10×), but its ‖v‖ is tiny, so the
  absolute V error there is small and matters little.

## F9: keep the sink token in fp16 (eval-time only)

Follows from F8. Position 0's keys and values come from the original k_proj/v_proj; every other
token goes through the bottleneck. No retraining. The cost is one fp16 token per sequence
(16× → 15.8× at 1024 tokens). `scripts/sink_fp16_eval.py` → `results/kvb/sink_fp16.json`. C4 BPB,
paired 95% CI over 128 windows:

| | without | with fp16 sink | Δ |
|---|---|---|---|
| FSQ 16× init (untrained) | 1.422 | **1.058** | −0.365 [−0.375, −0.355] |
| VQ 16× init (untrained) | 1.004 | 0.975 | −0.029 [−0.030, −0.027] |
| FSQ 8× trained | 0.941 | 0.938 | −0.003 [−0.004, −0.003] |
| FSQ 16× trained | 1.011 | 1.010 | −0.001 [−0.002, +0.000] |
| FSQ 32× trained | 1.162 | 1.170 | +0.009 [+0.006, +0.012] |
| VQ 16× trained | 0.955 | 0.957 | +0.002 [+0.001, +0.002] |

- **An exact sink recovers 89% of FSQ's training gain with no training** (1.422 → 1.058, vs 1.011
  trained). wikitext and PG-19 agree (ppl 90.5 → 28.0 and 162 → 47).
- **Trained models have already learned the sink.** Swapping in the exact one does nothing at 8–16×
  and slightly hurts at 32×, presumably because the rest of the trained bottleneck compensates for
  its own sink.
- **The FSQ–VQ gap after training is not about the sink** (16×: 1.010 vs 0.957 with exact sinks).
- RULER not run: lm-eval left-pads batches, so the first real token isn't at index 0 (needs the
  attention mask).
- Open: train with the sink kept in fp16 from the start. That frees the bottleneck to spend all of its
  capacity on other tokens, and might help most at 32×.

## Caveats

- Quantization is simulated (quantize then decode in bf16/fp32). Bytes are counted, not measured. No kernels, so no speed claims.
- VQ codebooks are a fixed global table, counted once rather than per token. At most 512 × 256 × 4 floats per layer, about 14 MB fp16 in total.
- One model, two seeds at 16× (one elsewhere), a small token budget. The claim is about the quantizer under an identical short recipe.
- C4 BPB is in-domain for the trained arms (trained on C4 train, ~88M bottleneck params), so a trained arm can dip below fp16 on C4 (VQ ds=2 at 8×: 0.931). wikitext and PG-19 are the out-of-domain checks.
- lm-eval's RULER caps answers at 30–128 new tokens per task (niah 128, cwe 120, fwe 50, qa 32, vt 30) with greedy decoding and no stop sequence, so every answer runs to its cap; scoring is case-insensitive substring match anywhere in the output, so text after the answer is not penalized. Identical for every arm.

## Files

- `kvcluster/kvb.py`: bottleneck modules (FSQ, product VQ), calibration and init, install on Qwen3, training, evals.
- `scripts/kvb_train.py`: one run (init → train → save → evals) → `results/kvb/<run>.json`, checkpoint in `$KV_POOL/kvb/<run>/`.
- `scripts/kvb_ruler.py`: RULER for a checkpoint (or fp16) via lm-eval.
- `kvcluster/tasq.py`, `scripts/tasq_bench.py`, `scripts/tasq_smoke.py`: the F7 TaSQ port, its runner, and its CPU test.
- `scripts/kv_error_dump.py`, `scripts/kv_error_figures.py`: F8 error analysis (GPU dump, CPU figures).
- `scripts/sink_fp16_eval.py`: F9 fp16-sink eval.
- `scripts/kvb_report.py`: every comparison above, with paired CIs and the outcome of each rule → `results/kvb/SUMMARY.md`. Rerun it after results land.
- `scripts/kvb_smoke.py`: CPU test with a tiny random Qwen3.
- `slurm/kvb_*.sh`: submit helpers for each stage.
