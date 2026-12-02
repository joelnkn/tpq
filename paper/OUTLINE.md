# Paper outline (draft, 2026-12-01)

Working title: **Vector, not scalar: vector quantization for trained KV-cache bottlenecks**

Numbers are from `results/kvb/SUMMARY.md` (seed 0 unless stated). Intervals are paired 95%
bootstraps over eval items. Section 1 fixes the vocabulary; everything after uses it.

---

## 1. Terminology (use these everywhere: paper, report script, plots)

### Methods

| Paper term | Meaning | Replaces |
|---|---|---|
| **KV bottleneck** | Encoder → quantizer → decoder that replaces `k_proj`/`v_proj`. One code per token per layer, shared by K, V and all heads. Backbone frozen. | "bottleneck", "option A" |
| **FSQ bottleneck** | KV bottleneck with finite scalar quantization (L levels per coordinate). Our reimplementation of Transformer-FSQ. | `fsq`, "FSQ arm" |
| **VQ bottleneck** | KV bottleneck with vector quantization: the latent is split into sub-vectors, each quantized to one of K=256 codewords from its own codebook. In the method section, say once that this is product VQ (Jégou et al., 2011). | `vq`, "learned VQ", "VQ arm" |
| **Post-hoc VQ** | VQ applied directly to the unmodified model's pre-RoPE [k; v]. No encoder, decoder or training. | `pq`, "F5" |
| **Closed-form initialization** (or **untrained**) | PCA encoder, k-means codebook, ridge decoder; zero gradient steps. | "init", `eval_init` |
| **Fixed codebook** | VQ codebook kept at its k-means initialization during training. | "frozen codebook" (clashes with "frozen backbone") |
| **Learned codebook** | Codebook updated by EMA during training. Only use "learned" for this. | "learned VQ" for the method as a whole |
| **Vector vs scalar quantization** | The axis the paper is about: joint coding of several dimensions vs one coordinate at a time. | "codebook vs grid" |

Why these names (checked against the related papers on 2026-12-01):
- **"Bottleneck"** is Transformer-FSQ's own term ("a finite scalar quantisation bottleneck"; §4.1 "The FSQ bottleneck").
  "VQ bottleneck" mirrors it.
- **"Vector quantization" / "sub-vectors"** is what the closest papers use for split-into-chunks VQ:
  VecInfer ("disjoint sub-vectors"), LoopVQ ("sub-vectors"), CommVQ ("sub-vector"), MILLION ("sub-vectors").
  Transformer-FSQ contrasts FSQ with "joint vector quantisation".
- **"Product quantization"** appears only in PQCache and MILLION, two neighbouring papers, not the ones we compare
  against directly. There is no standard, so use the more intuitive term and cite product VQ once.
- **Not "learned VQ"**: the fixed-codebook ablation shows learning the codebook isn't what matters.

### Quantities and symbols

| Symbol / term | Meaning | Replaces |
|---|---|---|
| **compression ratio** (8×, 16×, 32×) | 16-bit K+V bytes ÷ code bytes, per token per layer | `r8`, `r16`, `r32`, "ratio" |
| **bits per token per layer** | 4096, 2048, 1024 at 8/16/32× | "budget" |
| **d_z** | latent dimension | G (FSQ), G′ (VQ) |
| **L** | FSQ levels per coordinate (16 default, 4 in the width-matched control) | same |
| **d_s** | VQ sub-vector dimension | `ds`, "chunk width" |
| **K** | codewords per sub-vector codebook (256 = 8 bits) | C |
| **M** | number of sub-vectors (d_z / d_s) | m |
| **bits per dimension** | 4 for FSQ-L16 and VQ d_s=2; 2 for FSQ-L4 and VQ d_s=4 | "rate per dim" |
| **BPB** | bits per byte on held-out C4 validation | "C4 BPB" |
| **RULER (8K)** | mean over 13 tasks × 50 items at 8,192 tokens | "RULER@8k" |
| **codebook utilization** | fraction of codewords (VQ) or levels (FSQ) used on eval | "code usage" |
| **training seed** | bottleneck init + C4 training shard | "seed" |

Config labels for tables: `FSQ (L=16)`, `FSQ (L=4)`, `VQ (d_s=4)`, `VQ (d_s=4, fixed codebook)`,
`Post-hoc VQ`. File and run names stay as they are (they are provenance); only display labels change.

### Experiment names (drop F1–F5)

| Paper name | Was |
|---|---|
| Main comparison | main grid |
| Width-matched control | F1 |
| Sub-vector dimension at 8× | F2 |
| Seed replication | F3 |
| Fixed-codebook ablation | F4 |
| Post-hoc VQ baseline | F5 |

---

## 2. Claims

Each claim lists its evidence and what would weaken it.

**C1 (headline). At equal bits, the VQ bottleneck beats the FSQ bottleneck from 16× compression up.**
- 16×: BPB −0.057 [−0.062, −0.052]; RULER 0.365 → 0.536.
- 32×: BPB −0.145 [−0.151, −0.139]; RULER 0.144 → 0.298 (about 2×).
- 8×: pre-registered VQ (d_s=4) **loses** (BPB +0.013, RULER −0.071). VQ (d_s=2) wins
  (BPB −0.011, RULER +0.056), but d_s was picked after seeing the result, so it is reported as exploratory.
- Wording: "beats at 16× and 32×; at 8× it depends on sub-vector dimension." Not "beats everywhere".

**C2. The gain comes from vector quantization itself: not from latent width, and not from learning the codebook.**
- Width: FSQ (L=4) matches VQ (d_s=4) in d_z and parameter count, and is *worse* than FSQ (L=16).
  VQ beats it by 0.106 / 0.151 BPB at 16× / 32×. Widening the scalar latent does not help.
- Learning: a fixed k-means codebook is within 0.003 BPB of the learned one (RULER difference +0.004, CI includes 0), at 16× only.
- Consistent with Transformer-FSQ's Table 8 (L=16 > L=4).
- Gap: the fixed codebook is still fitted to data. Whether a non-data codebook (lattice, random) works is open (experiment E4).

**C3. Training the bottleneck is what makes high compression work. Quantizing the original K/V post hoc fails.**
- Post-hoc VQ BPB: 1.010 / 1.382 / 1.929 at 8/16/32×, against 0.955 / 1.018 for the trained VQ bottleneck at 16/32×.
- 8× RULER: 0.368 post-hoc vs 0.571 to 0.697 trained. RULER at 16×/32× is pending (running now).
- Post-hoc VQ has only 2–3× the KV reconstruction error of the bottleneck, yet far worse BPB. Small K/V errors
  compound across layers, and the encoder/decoder chooses *what* to keep.

**C4 (supporting). Much of VQ's advantage is there before any training.**
- At 16×, the untrained VQ bottleneck (1.001 BPB) already beats the *trained* FSQ bottleneck (1.011):
  Δ −0.010 [−0.014, −0.006]. At 8× (d_s=2) they tie; at 32× it does not hold.
- Training moves FSQ by 0.41 BPB at 16× and VQ by only 0.046.
- So in rate-distortion terms the VQ bottleneck starts from a much better point, and short training doesn't close the gap.
  Implication: VQ needs less training compute for the same quality (careful: one budget only).

**C5 (robustness). The 16× gap replicates across training seeds.**
- Seed 1: −0.060 BPB, +0.179 RULER. The seed-to-seed spread is ≤0.003 BPB, small next to the 0.057 gap.

**Explicit non-claims (state in the paper):** no latency or measured-memory results (quantization is simulated);
one model (Qwen3-0.6B-Base); one short training budget (15M tokens, 0.025 tokens per parameter); frozen backbone, LM loss only.
Decoding cost and the RoPE problem on the K side apply to both quantizers (METHODS.md, systems caveats).

---

## 3. Baselines

| Baseline | Status | Role |
|---|---|---|
| 16-bit model | done | upper bound |
| FSQ bottleneck (L=16) | done, 3 ratios + 2 seeds | the state of the art we compare against |
| FSQ bottleneck (L=4) | done, 16×/32× | width-matched control |
| Post-hoc VQ | BPB done; RULER 16×/32× running | training-free codebook baseline (CommVQ/VecInfer family, like-for-like) |
| Closed-form initialization, both bottlenecks | BPB done; no RULER | training-free bottleneck (≈ Transformer-FSQ's "post-hoc FSQ") |
| Transformer-FSQ published numbers | from their paper | reference row only; different data and 10× more tokens. Mark clearly. |
| Palu / TransMLA / KIVI | **don't rerun** | Transformer-FSQ already shows FSQ beats them above ~12× on this model; cite. |

---

## 4. Tables

**Table 1: Setup at equal bits.** Rows: FSQ (L=16), FSQ (L=4), VQ (d_s=2), VQ (d_s=4), post-hoc VQ.
Columns per ratio: bits per token per layer, d_z, bits per dimension, M, trainable parameters.
Makes the matching explicit; reviewers will look for it first.

**Table 2: Main results** (the headline). Rows: 16-bit; post-hoc VQ; FSQ untrained; FSQ trained;
VQ untrained; VQ trained (d_s=4); VQ trained (d_s=2, exploratory, marked †).
Columns: 8× / 16× / 32× × {BPB, RULER}. Best per column in bold. Transformer-FSQ reported RULER as a grey reference row.

**Table 3: What explains the gap (16×).** Paired Δ vs FSQ (L=16), with CIs:
FSQ (L=4) [width], VQ fixed codebook [learning], VQ learned, seed-1 FSQ and VQ [noise].
One table answers "is it width, learning, or noise?".

**Appendix tables:** wikitext-2 and PG-19 perplexity (the PG-19 eval is past the training length); RULER per task; codebook
utilization; training throughput (the honest cost of VQ: 2–4× slower to train as implemented).

---

## 5. Figures

**Fig. 1: Method schematic.** Residual stream → encoder → {FSQ grid | VQ codebooks} → decoder → k_norm, RoPE → attention.
Shows what is cached (one code per token per layer) and what is frozen.

**Fig. 2: Why vector beats scalar, in 2D** (the intuition figure). At d_s=2 the two quantizers have *exactly* the
same rate: FSQ (L=16) is a 16×16 grid, 256 cells; VQ is 256 k-means Voronoi cells. Scatter real latent pairs
from the calibration set and overlay both partitions. The grid wastes cells on empty corners; the codebook follows the density.
Cheap: calibration latents only, no new training.

**Fig. 3: Rate vs quality** (the headline). x: bits per token per layer (log, 1024–4096, with the compression ratio on a second axis).
Two panels: BPB (lower is better) and RULER (higher is better). Lines: FSQ trained, VQ trained, post-hoc VQ; dashed 16-bit line;
Transformer-FSQ points as hollow markers. Untrained bottlenecks as faint lines, which shows C4 without a separate figure.

**Fig. 4: Where the gain comes from at 16×.** Dumbbell or waterfall per quantizer:
post-hoc → closed-form bottleneck → trained. Makes C3 and C4 visible at once.

**Fig. 5: Training curves at 16×.** LM loss vs training tokens for FSQ (L=16), FSQ (L=4), VQ learned, VQ fixed, both seeds.
VQ starts lower and stays lower; fixed and learned overlap. (Data is in `train_log`.)

**Appendix figures:** KV reconstruction error per layer (`init_kv_rel_err`) for post-hoc VQ vs both bottlenecks;
RULER per-task bars; codebook utilization over training.

---

## 6. Experiments still needed (ranked; none submitted, all need approval)

Training jobs run 15–55 min, RULER jobs 1.5–2.5 h (`mit_normal_gpu`).

1. **E1. Post-hoc VQ RULER at 16×/32×.** Already running. Completes Table 2.
2. **E2. VQ (d_s=2) at 16× and 32×, full 15M-token runs plus RULER.** Turns the 8× sub-vector-dimension result from
   post hoc into a sweep at every ratio. Also gives a width- and bits-per-dimension-matched pair (VQ d_s=2 vs FSQ L=16:
   same d_z, same 4 bits per dimension) at every ratio, the cleanest form of C2. The 3M-token selection run at 16× favoured d_s=4, so expect it to lose there; that's fine, it's a sweep.
   4 jobs, about 6–8 GPU-hours.
3. **E3. Longer training at 16× (e.g. 60M tokens) for FSQ and VQ.** The first reviewer question: does the gap
   close with more training? C4 suggests FSQ has more room to improve. VQ at about 8k tokens/s means about 2 h, within the 6 h limit.
   4 jobs (2 training, 2 RULER), about 8–10 GPU-hours.
4. **E4. Non-data codebook at 16×** (E8 lattice or random Gaussian, fixed). Separates "joint" from "data-fitted"
   for C2. Needs new code.
5. **E5. Untrained bottleneck RULER at 16×.** Supports C4 on the long-context metric. May need the init checkpoint saved.
6. **E6. Qwen3-1.7B at 16×,** FSQ vs VQ. Generalization. Most expensive.
7. **E7. Fixed-codebook ablation at 32×.** Second ratio for the "learning doesn't matter" half of C2.

---

## 7. Open issues to resolve before writing results

- **Our FSQ beats Transformer-FSQ's at 8×** on RULER (0.642 vs their 0.57) with a tenth of the tokens. 16× matches (0.365 vs
  about 0.32–0.39). Check their 8× configuration and byte accounting before claiming the reimplementation is faithful.
- **The pre-registration said "learned codebook"; the fixed-codebook ablation says learning isn't needed.** The paper should present the
  pre-registered verdict as-is and then the reframing. That honesty is a strength; keep it.
- **Codebook storage** (about 14 MB, counted once) belongs in Table 1's caption.
- **Display labels in `scripts/kvb_report.py` and SUMMARY.md** should switch to the terms in section 1 once agreed.

## 8. Section skeleton

1. Introduction: KV memory; trained bottlenecks (Transformer-FSQ) chose FSQ without testing VQ; we test it; C1–C4.
2. Background: FSQ vs VQ in tokenizers; KV quantization (scalar, vector, low-rank); trained bottlenecks.
3. Method: the KV bottleneck; the two quantizers at equal bits; closed-form initialization; training.
4. Setup: model, data, budgets (Table 1), evals, pre-registered decision rule.
5. Results: main comparison (Table 2, Fig. 3); what explains it (Table 3, Figs. 2, 5); training vs post hoc (Fig. 4).
6. Systems discussion: decoding cost, RoPE on the K side, value-side codebook folding, training throughput.
7. Limitations, related work, conclusion.
