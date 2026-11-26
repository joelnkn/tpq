# Plan: trained discrete values vs trained low-rank values

## What we learned so far, and what we drop

The original idea was to group tokens with similar values and give each group one representative key. That only works when one key can stand in for the whole group, i.e. exp(q·k_G) ≈ Σᵢ exp(q·kᵢ) for the queries that matter. That holds in two cases:

1. **The keys in the group are similar too.** Then this is ordinary KV merging, which already exists (CaM, D2O, KVMerger).
2. **The keys are orthogonal and attention picks at most one of them.** Our probes on Qwen2.5-0.5B say pretrained models don't look like this:
   - values are close to full rank
   - keys within a value group are not orthogonal
   - summed representative keys fail

Clustering separately for each sequence (k-means at prefill, a codebook stored per sequence) is also dropped. It has no sensible decode-time story, and a shared codebook beats it on cost. Once that's removed, what's left is post-training vector quantization, which is established work: CQ, MILLION, VecInfer, CommVQ.

From here on, the structure has to be **trained into the model**. We stop hoping pretrained models already have it.

## The idea

**Discrete values.** Each attention head's value vector is chosen from a small, learned table that is shared across all sequences. The table is fixed after training. The cache stores only the table indices. With m chunks of C entries, that's m·log2(C) bits per token per head, against 16·D bits for fp16 (1,024 bits for Qwen2.5-0.5B, D = 64).

- New tokens are assigned to the nearest entry. Nothing is per-sequence.
- Each entry can be pre-multiplied by the head's output projection. Decoding then adds each token's attention weight into its entry's bin and does one small matrix multiply with the precomputed table.

## The right baseline: low-rank values, trained the same way

The natural alternative way to spend the same bits is a few continuous numbers per token: project the value to r dimensions and store each at 4 bits. That's what Palu does post-hoc and what MLA does by design. Low-rank values also fold into the output projection (MLA's "absorption"), so the speed trick isn't unique to discrete values.

**The only question this experiment answers:**

> At equal bits per token, after identical training, do discrete values beat low-rank values?

If not, discrete values add nothing over low-rank compression and we stop.

## Experiment

| | Discrete | Low-rank |
|---|---|---|
| Value storage, 32 bits/token/head | best of: 4 chunks × 256 entries, or 8 chunks × 16 entries | best of: 8 dims × 4 bits, or 16 dims × 2 bits (PCA dims, fixed learned scales) |
| How the split is chosen | lowest KL to the original model, untrained, on held-out *training* text (never on the eval sets) | same |
| Value cache vs fp16 | 1/32 | 1/32 |
| Starting point, also evaluated with no training | k-means on the model's values (≈ CQ / VecInfer) | PCA of the model's values plus a per-channel clip search (≈ Palu) |
| Trained | the table (VQ-VAE updates, a loss pulling values toward their entry with β = 0.1, unused entries restarted) + LoRA | the projections and scales + LoRA |

Choosing the split matters. In a local check, low-rank did clearly better at 16 dims × 2 bits than at 8 dims × 4 bits, so fixing one split in advance would have weakened the baseline.

**Shared by both arms:**
- **Model:** Qwen2.5-0.5B. Keys stay fp16, so only values differ between the arms.
- **Every token's value is replaced,** prompt and generated alike. The model's ordinary forward pass is the evaluation; there's no cache simulator.
- **Loss:** KL divergence to the unmodified model (the teacher is the same weights with every modification switched off), as in LLM-QAT. So the reference is the original model, and there is no fine-tuned control arm to run.
- **LoRA:** rank 16 on every linear layer. In the low-rank arm, the value projection is replaced instead of getting LoRA.
- **Data:** about 10M tokens of C4 web text in 1,024-token sequences, streamed from one shard (FineWeb-Edu streaming stalled in testing). Both arms see the same tokens in the same order.
- **Optimizer:** AdamW, learning rate 2e-4 with warmup then cosine decay, 16 sequences per step, gradient clipping at 1.0.

**Evaluation, on data unseen in training:**
- **Primary:** wikitext-2 test perplexity and KL to the original model, over 64 windows of 1,024 tokens.
- **Long context:** PG-19 perplexity over 8 windows of 4,096 tokens. This is beyond the training length, to check that the codes generalize.
- **Retrieval:** passkey at 4k context, 20 prompts.
- **Zero-shot:** ARC-Easy and HellaSwag, 500 items each.

**Runs: two training runs.**
- The original model and both untrained starting points only need evaluation.
- Choosing each family's split is evaluation only: four quick builds, no training.
- The second bit level (8 bits per token: one code of 256 entries or 2 chunks × 16 entries, vs 2 dims × 4 bits or 4 dims × 2 bits) runs only if the first result is positive.
- A second seed is needed only if the margin is close.

## Decision rule (fixed before running)

**Discrete values win** if trained wikitext perplexity is lower than trained low-rank's, the 95% paired bootstrap interval of the per-window NLL difference excludes 0, and PG-19 agrees in sign.

- **Win:** run the 8-bit level and a second seed to confirm.
- **Loss or tie:** stop. Discrete values offer nothing that low-rank doesn't. Write up the negative results: the pretrained structure is absent, and training doesn't make discrete values better than low-rank.

## What is and isn't measured

- **Bits are counted, not measured.** No packed storage and no kernels, so no speed claims.
  - Discrete: m·log2(C) bits per token per head, plus one global table (about 1.5 MB total, counted once).
  - Low-rank: r·4 bits per token per head, with the projections living in the weights.
- **One model, one seed, small token budget.** The result is "which representation trains better at equal bits under a short, identical fine-tune." It isn't a claim about fully converged models.
- **Keys stay fp16.** Combining with key quantization (e.g. KIVI keys) is a separate, later step.

## Closest prior work

| Work | How it relates |
|---|---|
| CQ (NeurIPS 2024), MILLION (DAC 2025), VecInfer (2025) | Shared-codebook vector quantization of K/V, applied post-training. These match our discrete arm's untrained starting point. |
| CommVQ (ICML 2025) | Learns its codebook and encoder, but for a frozen model. |
| NSNQuant (2025) | Calibration-free vector quantization with one reusable codebook. |
| Palu (ICLR 2025) | Post-hoc low-rank KV, matching our low-rank arm's untrained starting point. MLA is low-rank KV trained in from the start. |
| LLM-QAT (2023) | Distillation-based training with scalar KV quantization. |

A quick search found no work comparing trained discrete values against trained low-rank values at equal bits. A proper literature review is still to do.

## Files

- `kvcluster/vtrain.py`: the value modules, LoRA, data, distillation loop and evals.
- `scripts/build_vtrain_notebook.py` → `kv_value_training.ipynb`: the Colab notebook. Use an A100 if available; a T4 works but is slower.
