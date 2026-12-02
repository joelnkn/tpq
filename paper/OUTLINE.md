# Paper outline (draft, 2026-12-01)

Working title: **Vector, not scalar: vector quantization for trained KV-cache bottlenecks**

Numbers are from `results/kvb/SUMMARY.md`, seed 0 unless stated. Intervals are paired 95% bootstraps over eval items.

## 1. Introduction

- KV cache memory limits long context. Trained bottlenecks (Transformer-FSQ) compress it far beyond training-free methods.
- Transformer-FSQ uses scalar quantization (FSQ) and never tests vector quantization (VQ). We do, at equal storage.
- Claims:
  1. **At equal bits, the VQ bottleneck beats the FSQ bottleneck at 16× and 32×**, each at its best setting.
     16×: BPB −0.057, RULER 0.365 → 0.536. 32×: BPB −0.145, RULER 0.144 → 0.298.
     At 8× it depends on VQ's sub-vector size: groups of 4 (pre-registered) lose, pairs (chosen afterwards) win.
  2. **Learning the codebook doesn't matter.** A fixed k-means codebook does as well as a learned one (16×).
  3. **Training the bottleneck is essential.** Post-hoc VQ on the original K/V, same bits: BPB 1.382 vs 0.955 at 16×.
  4. **The result replicates on a second seed** (16×).

## 2. Method

- The KV bottleneck: encoder → quantizer → decoder in place of the K/V projections; one code per token per layer; backbone frozen.
- The two quantizers: FSQ (levels per number) and VQ (sub-vectors, 256 codewords each).
- Initialization (PCA encoder, k-means codebook, ridge decoder) and training (LM loss, 15M tokens).
- **Fig. 1: method diagram.**

## 3. Setup

- Qwen3-0.6B-Base; C4 for training; 8×, 16×, 32× compression; BPB on C4 and RULER at 8K; pre-registered decision rule.
- **Table 1: configurations.** For each method and ratio: latent width, bits per dimension, trainable parameters.
  Each method is at its best setting (FSQ: 16 levels; VQ: groups of 4), so at equal bits VQ's latent is twice as wide.

## 4. Results

- **Table 2: main results.** Rows: 16-bit model, post-hoc VQ, FSQ and VQ bottlenecks (untrained and trained).
  Columns: 8×/16×/32× × {BPB, RULER}.
- **Fig. 2: quality vs bits.** BPB and RULER panels; FSQ, VQ, post-hoc VQ; 16-bit as a reference line.
- **Table 3: 16× ablations,** as differences from FSQ: FSQ at VQ's width (worse than FSQ's best), VQ at FSQ's width
  (once run), fixed codebook, second seed.

## 5. Limitations

Quantization is simulated, so there are no speed or measured-memory claims. One model, one short training budget,
frozen backbone. Decoding the code back to K/V is expensive, and RoPE blocks the usual shortcut on the key side (both methods).

## 6. Related work

Trained bottlenecks (Transformer-FSQ, MLA conversions); training-free KV quantization, scalar and vector (KIVI, CQ, VecInfer,
CommVQ, MILLION, Kumar's residual VQ); FSQ vs VQ in tokenizers.

---

# Working notes (not part of the paper)

## Terms

| Use | Meaning | Replaces |
|---|---|---|
| **FSQ / VQ bottleneck** | The bottleneck with each quantizer. "Bottleneck" is Transformer-FSQ's term. | `fsq`, `vq`, "learned VQ" |
| **post-hoc VQ** | VQ on the unmodified model's own K/V, nothing trained | `pq`, "F5" |
| **untrained bottleneck** | bottleneck at its closed-form initialization | "init" |
| **fixed / learned codebook** | codebook kept at k-means init / updated in training. "Learned" only for this. | "frozen codebook" |
| **sub-vector**, **sub-vector size** | the pieces VQ quantizes; dims per piece (2 or 4). Mention "product VQ" once in the method. | "chunk", `ds` |
| **latent width** | dims in the latent | G, G′ |
| **compression ratio** | 8×, 16×, 32× vs the 16-bit K/V | `r8` etc. |

Experiments are named by what they test, not F1–F5. Run and file names stay as they are.

## Experiments to run (each needs approval)

1. Post-hoc VQ RULER at 16× and 32×: running now.
2. Longer training at 16× (e.g. 60M tokens), FSQ and VQ: does the gap close?
3. VQ at FSQ's width (512, pairs) at 16×: tells us whether VQ wins at any width or only because it can use a wider latent. Explanatory, not a fairness fix.
4. A codebook not fitted to data (e.g. a lattice) at 16×. Needs new code.

## Open issues

- Our FSQ beats Transformer-FSQ's at 8× on RULER (0.642 vs 0.57) with a tenth of their training tokens. Check their 8× setup.
- The pre-registered question said "learned codebook". Report that verdict as it was, then the fixed-codebook result.
- Neither method was tuned much (two settings each, VQ only at 16×). Say so in the setup.
