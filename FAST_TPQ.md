# Fast TPQ, and a cache that really stores the codes

This note explains, from the start, how the KV-cache bottleneck in this repo works, why TPQ was slow at
inference, what was changed to make it fast, and what changes when the cache stores the compressed codes
instead of only pretending to. All numbers are for Qwen3-0.6B-Base at 16× compression on one NVIDIA L40S
unless a line says otherwise.

**What was found**

- TPQ's time to first token (TTFT) fell by 3–7× (5,822 ms → 1,309 ms at 2,048 tokens × 32 sequences). It is
  now 7–19% slower than the uncompressed model instead of 3–8× slower.
- Quality did not measurably change: C4 bits per byte 0.9546 → 0.9547, and every confidence interval on the
  difference includes zero.
- TPQ is not faster than FSQ. It was faster than the *unoptimised* FSQ code. When FSQ gets the same
  treatment, FSQ is 4–13% ahead of TPQ on TTFT. TPQ's advantage over FSQ is quality, not speed.
- Everything above, like every eval in this repo, is *simulated* compression: the cache still holds full
  16-bit keys and values. A cache that holds only the codes was then built and measured
  ([kvb_real.py](kvcluster/kvb_real.py)). It gives exactly the same outputs with a 16× smaller cache
  and 3.4× lower peak memory at the largest cell that fits both ways, and it runs 32,768 tokens × 16
  sequences on a 48 GB card where the dense cache alone would need 60 GB. The price is decode speed: each
  generated token takes 11–15× longer at large caches, because keys and values are rebuilt from the codes at
  every step.
- FSQ and TaSQ were then given real code caches too, each with its own tuned rebuild kernel (section 8). All
  three store 256–258 bytes per token per layer and all three match their simulated outputs exactly. With
  real caches, TTFT order is FSQ, TPQ, TaSQ (TPQ 2–17% behind FSQ). Decode order is TaSQ, FSQ, TPQ: at large
  caches TPQ takes 1.7–1.9× as long per token as the other two, because its decoder input is twice as wide.
- Rebuilding at every step is the wrong way to generate. **Decode-once** (section 9) keeps a context as codes
  while it is idle, rebuilds it once when it is needed, and then generates at dense speed. Resuming a parked
  TPQ context is 8–16× faster than recomputing it at large caches, and decoding afterwards takes 45.7 ms per
  token at 8k × 32 against 717 ms. The outputs are identical. The memory saving applies only while parked.
- Running attention directly on the codes, as CommVQ does, is blocked for TPQ by RoPE together with a decoder
  that mixes rotation frequencies, not by key normalisation. It would need retraining with a structured key
  decoder (section 10). That decoder has since been trained (section 13): it brings TPQ's decode time to
  FSQ's (85 against 82 ms per token at 8k × 32) but costs 0.036–0.039 bits per byte and drops RULER from
  0.536 to 0.335–0.363, FSQ's level (0.365).
- A third decode mode was then built that never assembles dense keys or values (section 11): scores are
  computed from the codes a chunk at a time, and values are averaged as codes and decoded once. Per output
  token at 8k × 32 it takes 156 ms for TPQ, 82 ms for FSQ and 38 ms for TaSQ, against 45.5 ms uncompressed
  and 538, 408 and 234 ms when everything is rebuilt each step. Memory stays at the code-cache level. TaSQ
  is faster than the uncompressed model there; TPQ is 3.4× slower.
- Split by path, the values are the cheap half. For 65,536 cached tokens the value path costs 9.6 ms (TPQ),
  4.2 ms (FSQ) and 1.8 ms (TaSQ); the key path costs 28.6, 15.9 and 5.4 ms. Position is why: keys must be
  decoded, normalised and rotated one token at a time, and for TPQ and FSQ the per-token decoder multiply
  alone is 60–70% of the key path.
- Against published figures (section 12): quality lines up with Transformer-FSQ and TaSQ. Speed lines up in
  direction once the streamed mode is used, but FSQ here reaches 0.56× of uncompressed decode speed where
  Transformer-FSQ reports 1.38× (at 32×, with a fully fused kernel).

## 1. Background: what is being compressed

When a transformer generates text, each attention layer needs a **key** and a **value** vector for every
earlier token. Rather than recompute them at every step, the model keeps them in the **KV cache**.

For Qwen3-0.6B, one token in one layer has 8 key heads × 128 numbers and the same for values: 2,048 numbers,
2 bytes each, so 4,096 bytes. With 28 layers that is 114,688 bytes per token. A 32,768-token context for 32
sequences needs about 120 GB of cache. That memory is what this project compresses.

Two timings matter:

- **TTFT** (time to first token): one forward pass over the whole prompt, plus picking the first token.
- **TPOT** (time per output token): the average time of one cached decode step, here over 32 steps.

Both are medians of 3 repeats after a warm-up, with the GPU synchronised before each clock read. Cache
buffers are allocated up front, so allocation is not in the timings.

## 2. The baseline method

### The bottleneck

In each layer the model normally computes keys and values with two linear maps of the layer input `x`
(`k_proj` and `v_proj`). The bottleneck replaces both with one path
([kvb.py](kvcluster/kvb.py)):

```
x ──encoder──▶ latent u ──quantizer──▶ code ──decoder──▶ [key ; value]
   (linear)               (FSQ or TPQ)         (linear)
```

The key then goes through the model's own steps, unchanged: a per-head normalisation (`k_norm`) and the
position rotation (RoPE). The backbone is frozen. Only the encoder, decoder and codebooks are learned, on
15M tokens of C4.

At 16× the code may use 4,096 × 8 / 16 = **2,048 bits** per token per layer. One code is shared by the key,
the value and all heads.

### Three ways to spend the 2,048 bits

| | Latent | How a token becomes a code | Learned? |
|---|---|---|---|
| **FSQ** | 512 numbers | Squash each number with tanh and round it to one of 16 levels (4 bits each). | Encoder and decoder |
| **TPQ** | 1,024 numbers | Split into 256 groups of 4. Replace each group with the nearest of 256 codewords from that group's own codebook, and store the codeword's index (1 byte each). | Encoder, decoder and codebooks |
| **TaSQ** | none | No encoder or decoder. Quantise the model's own keys and values directly, in groups of 8 numbers with 256-entry codebooks fitted by k-means. | Nothing; calibration only |

FSQ needs no search: rounding is a few arithmetic operations per number. TPQ and TaSQ must **search**: for
each group, find the nearest of 256 codewords. That search is the whole speed story.

### How the reference code runs the search

The reference TPQ search ([kvb.py:130](kvcluster/kvb.py#L130)) does this for a batch of N tokens:

1. Compute the distance from every group of every token to every codeword, as one tensor of shape
   (256 groups, N tokens, 256 codewords), using a batched matrix multiply.
2. Take the argmin over the last axis.
3. Gather the chosen codewords.

Step 1 writes 65,536 distances per token per layer to GPU memory, and step 2 reads them all back to keep one
index per group. For 64,512 tokens (32 sequences of 2,016) that is 4.2 billion floats, 17 GB, written and read
in every layer. The arithmetic is cheap; moving that much memory is not.

The reference also runs the encoder and decoder multiplies in 32-bit floats with mixed precision switched
off, while the rest of the model runs in 16-bit (bf16).

### Where the time went

Bottleneck time for 64,512 tokens, summed over 28 layers ([fast_bench_l40s.json](results/kvb/speed/fast_bench_l40s.json)):

| Stage | ms | Share |
|---|---:|---:|
| Encoder multiply | 111 | 2% |
| Nearest-codeword search | 4,307 | 92% |
| Codeword gather | 42 | 1% |
| Decoder multiply | 229 | 5% |
| **Total** | **4,680** | |
| For scale: the original `k_proj` + `v_proj` | 53 | |

## 3. The optimisations

All of them are in [kvb_fast.py](kvcluster/kvb_fast.py). They use the trained weights and codebooks as they
are. Nothing is retrained. `kvb_fast.accelerate(model)` switches the fast path on and `restore(model)`
switches it off.

### 3.1 One fused search kernel

The search is rewritten as a single GPU kernel in Triton. Each GPU program handles 16 tokens of one group. It
computes the 16 × 256 distances in registers, takes the minimum there, and writes only the winning codeword
(4 numbers) and, if asked, its 1-byte index. The 65,536 distances per token never reach memory.

The distance it minimises is the same one the reference uses: `|c|² − 2 u·c`, with `|c|²` precomputed once.

### 3.2 Encoder and decoder multiplies in bf16

The encoder and decoder multiplies run in bf16, the precision of the rest of the model, instead of 32-bit.
The search itself still compares distances in 32-bit.

This is the one change that is not bit-identical: 0.86% of codes come out different, because a 16-bit latent
can tip a near-tie between two codewords. Section 5 shows this has no measurable effect on quality.

### 3.3 Launch tuning

Triton's default launch settings (4 warps per program) were not the fastest. Of the settings tried, 1 warp
per program with 16 tokens per program was best, and nearly halved the time again.

### The result, step by step

Bottleneck time for the same 64,512 tokens × 28 layers:

| Variant | ms | Codes changed |
|---|---:|---:|
| Reference | 4,680 | — |
| Same search in plain PyTorch, tables cached | 3,303 | 0 |
| Fused kernel (default launch settings), 32-bit multiplies | 653 | 0.00003% |
| Fused kernel (default launch settings), bf16 multiplies | 334 | 0.86% |
| … with 1 warp | 214 | 0.86% |
| … with 1 warp and 16 tokens per program | **180** | 0.86% |

That is 26× less bottleneck time. It is still 3.4× the 53 ms of the original projections: the encoder and
decoder together are 1.5 times the size of `k_proj` + `v_proj`, and the search is on top.

## 4. Speed results, and whether this beats FSQ

To compare fairly, FSQ and TaSQ got the same treatment: bf16 multiplies for FSQ (it has no search), and the
fused search kernel for TaSQ's keys and values. Source:
[ttft_tpot_allfast_l40s.json](results/kvb/speed/ttft_tpot_allfast_l40s.json).

**TTFT, ms** (context × sequences):

| Cell | FP16 | FSQ | FSQ fast | TPQ | TPQ fast | TaSQ | TaSQ fast |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2k × 1 | 21 | 26 | 22 | 168 | 25 | 163 | 32 |
| 2k × 8 | 243 | 295 | 253 | 1,409 | 279 | 1,405 | 353 |
| 2k × 32 | 1,180 | 1,440 | 1,260 | 5,822 | 1,309 | 5,886 | 1,689 |
| 8k × 1 | 123 | 146 | 127 | 707 | 141 | 702 | 170 |
| 8k × 8 | 1,402 | 1,666 | 1,484 | 6,101 | 1,538 | 6,164 | 1,940 |
| 8k × 32 | 5,644 | 6,700 | 5,971 | 24,554 | 6,322 | 24,716 | 7,760 |
| 32k × 1 | 1,118 | 1,239 | 1,140 | 3,463 | 1,204 | 3,503 | 1,409 |
| 32k × 8 | 9,553 | 10,554 | 9,800 | 28,466 | 10,232 | 28,811 | 11,600 |

32k × 32 does not fit on the 48 GB card for any method, because the cache is still dense (section 6).

**TPOT, ms:**

| Cell | FP16 | FSQ | FSQ fast | TPQ | TPQ fast | TaSQ | TaSQ fast |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2k × 1 | 11.0 | 14.1 | 13.0 | 16.7 | 13.6 | 19.3 | 16.4 |
| 2k × 32 | 15.7 | 16.4 | 16.0 | 18.8 | 15.9 | 20.7 | 17.1 |
| 8k × 32 | 45.4 | 46.2 | 45.8 | 48.5 | 45.7 | 49.0 | 46.9 |
| 32k × 8 | 45.7 | 46.3 | 46.0 | 47.7 | 45.9 | 49.0 | 47.1 |

TPOT differences were always small, because a decode step runs the bottleneck on one token per sequence. At
large caches the step is dominated by attention over the cache, which is the same for every method.

**Does TPQ fast beat FSQ?** Only the FSQ code as it stood. Read across any row:

- TPQ fast (1,309 ms) is faster than the reference FSQ (1,440 ms), because that FSQ code was also running
  32-bit multiplies with mixed precision off.
- Against FSQ fast (1,260 ms), TPQ fast is 4% slower here, and 4–13% slower over the whole table. This is
  the expected order. TPQ's latent is twice as
  wide (1,024 numbers against 512), so its encoder and decoder multiplies are twice the size, and it has a
  search on top.
- TaSQ fast is the slowest of the three. It searches twice per layer (keys and values) and its key path has
  extra scaling and permutation steps.

One nuance: bf16 multiplies are free for TPQ but cost FSQ a little quality (section 5). If FSQ is held to "no
quality change at all" it must keep 32-bit multiplies, and then its bottleneck takes 259 ms against TPQ's
180 ms. The quality cost in question is tiny, so the table above uses bf16 for both.

Where TPQ does beat FSQ is quality at the same size. At 16×, C4 bits per byte is 0.955 for TPQ against 1.011
for FSQ (FP16: 0.937), and RULER at 8k is 0.536 against 0.365 (FP16: 0.750). The same holds on two other
models; see [scripts/kvb_models_report.py](scripts/kvb_models_report.py).

## 5. Does the fast path change quality?

Same checkpoints, reference path against fast path, on the project's three language-modelling sets
([fast_eval_l40s.json](results/kvb/speed/fast_eval_l40s.json)). "Diff" is the paired difference in loss per
token with a 95% interval; an interval that includes 0 means no detectable change.

| Method | Path | C4 BPB | WikiText-2 PPL | PG-19 PPL | C4 loss diff |
|---|---|---:|---:|---:|---|
| TPQ | reference | 0.9546 | 16.77 | 27.21 | — |
| TPQ | fast, bf16 multiplies | 0.9547 | 16.78 | 27.36 | +0.0003 [−0.0018, +0.0023] |
| TPQ | fast, 32-bit multiplies | 0.9545 | 16.77 | 27.23 | −0.0003 [−0.0012, +0.0005] |
| FSQ | reference | 1.0107 | 22.51 | 42.38 | — |
| FSQ | fast, bf16 multiplies | 1.0115 | 22.54 | 42.67 | +0.0025 [+0.0002, +0.0046] |
| FSQ | fast, 32-bit multiplies | 1.0107 | 22.51 | 42.38 | 0 (identical) |
| TaSQ | reference | 1.1293 | 31.59 | 46.48 | — |
| TaSQ | fused search | 1.1244 | 31.23 | 46.21 | −0.0157 [−0.0193, −0.0121] |

- **TPQ: no measurable change.** The intervals on WikiText-2 and PG-19 also include 0. Greedy generation
  produced the same 64 of 64 tokens as the reference.
- **FSQ: a small real cost from bf16** (also on PG-19: +0.0068 [+0.0025, +0.0109]). Why FSQ is affected and
  TPQ is not was not investigated.
- **TaSQ got slightly better**, and this exposes a quirk in the baseline. The evals run under mixed
  precision. TPQ's reference code switches it off around the bottleneck; TaSQ's search does not, so the
  TaSQ baseline has been searching in bf16. The fused kernel searches in 32-bit. Forcing the reference TaSQ
  search to 32-bit has the same effect: C4 1.1293 → 1.1252 bits per byte (difference −0.0041
  [−0.0053, −0.0030]). The
  project's reported TaSQ number (1.130) is therefore very slightly pessimistic. It changes no ranking.

## 6. Simulated compression and real compression

### What "simulated" means

Every quality number in this repo, and every speed number above, comes from **simulated** compression. When a
token arrives, the layer computes its code and then immediately decodes it back into a full 16-bit key and
value, and the cache stores those. The stored key and value are exactly what decoding the code would give,
so the model's outputs, and therefore the quality numbers, are the ones real compression would produce. But
the cache is as big as ever. The "16×" is a count of how many bits the code *would* need. No memory is saved.

**Real** compression stores the code and nothing else. Then the keys and values no longer exist in memory, so
each time the model generates a token, every layer must rebuild them from the codes before it can attend.

### A toy example

[scripts/kvb_toy_example.py](scripts/kvb_toy_example.py) computes everything below; run it to check.

A tiny setup with the same structure as the real one:

| | Toy | Qwen3-0.6B at 16× |
|---|---|---|
| Key + value per token per layer | 2 + 2 numbers = 64 bits | 1,024 + 1,024 numbers = 4,096 bytes |
| Latent | 4 numbers | 1,024 numbers |
| Groups | 2 groups of 2 | 256 groups of 4 |
| Codewords per group | 4 (index = 2 bits) | 256 (index = 1 byte) |
| Code per token per layer | 4 bits | 256 bytes |
| Ratio | 64 / 4 = 16× | 4,096 / 256 = 16× |

The two codebooks and the decoder:

```
group 0 codewords:  0:( 1, 0)   1:( 0, 1)   2:(-1, 0)   3:( 0,-1)
group 1 codewords:  0:( 1, 1)   1:( 1,-1)   2:(-1, 1)   3:(-1,-1)

decoder:   key   = ( q0 + 0.5·q2 ,  q1 + 0.5·q3 )
           value = ( 0.5·q0 − q2 ,  0.5·q1 + q3 )        q = the four codeword numbers
```

**Making a code (the same in both worlds).** Token 0's latent is `(0.9, 0.2 | 0.8, 1.1)`. For group 0, the
squared distances from `(0.9, 0.2)` to the four codewords are `0.05, 1.45, 3.65, 2.25`, so the nearest is
codeword 0. For group 1 the distances are `0.05, 4.45, 3.25, 7.65`: codeword 0 again. The code is `(0, 0)`,
bits `00 00`.

This is also where the search optimisation lives. The reference writes all four distances per group to
memory and then scans them. The fused kernel keeps only "smallest so far" and writes the answer. With 4
codewords it hardly matters; with 256 groups × 256 codewords it is 65,536 numbers per token.

**Decoding a code.** Code `(0, 0)` → codewords `(1, 0)` and `(1, 1)` → `q = (1, 0, 1, 1)` → decoder gives key
`(1.5, 0.5)` and value `(−0.5, 1.0)`. The key is then normalised to `(1.342, 0.447)` and rotated by its
position (token 0: no rotation; token t: t radians in this toy).

All four tokens:

| Token | Latent | Code | Bits | Key after normalise + rotate | Value |
|---|---|---|---|---|---|
| 0 | (0.9, 0.2, 0.8, 1.1) | (0, 0) | `00 00` | (1.342, 0.447) | (−0.5, 1.0) |
| 1 | (−0.1, 0.7, 0.9, −1.2) | (1, 1) | `01 01` | (−0.301, 1.382) | (−1.0, −0.5) |
| 2 | (−0.8, −0.3, −1.0, 0.6) | (2, 2) | `10 10` | (0.152, −1.406) | (0.5, 1.0) |
| 3 | (0.2, −0.9, 0.7, 0.8) | (3, 0) | `11 00` | (−0.849, 1.131) | (−1.0, 0.5) |

Tokens 0–2 are already in the cache. Token 3 is being generated. Here is that one step in each world.

**Simulated: the cache holds the decoded numbers.**

```
cache before:   token 0   key ( 1.342, 0.447)   value (-0.5,  1.0)
                token 1   key (-0.301, 1.382)   value (-1.0, -0.5)        3 × 64 bits = 192 bits
                token 2   key ( 0.152,-1.406)   value ( 0.5,  1.0)

1. token 3:  latent → search → code (3,0) → decode → key (-0.849, 1.131), value (-1.0, 0.5)
2. append that key and value to the cache.   The code is thrown away.
3. attention reads the four stored keys and values.
```

**Real: the cache holds the bits.**

```
cache before:   00 00 | 01 01 | 10 10                                     3 × 4 bits = 12 bits

1. token 3:  latent → search → code (3,0)
2. append the bits:   00 00 | 01 01 | 10 10 | 11 00
3. rebuild, for every token in the cache:
       code → look up codewords → decoder → normalise key → rotate key by position
   token 0:  00 00 → (1,0,1,1)   → key ( 1.342, 0.447)   value (-0.5,  1.0)
   token 1:  01 01 → (0,1,1,-1)  → key (-0.301, 1.382)   value (-1.0, -0.5)
   token 2:  10 10 → (-1,0,-1,1) → key ( 0.152,-1.406)   value ( 0.5,  1.0)
   token 3:  11 00 → (0,-1,1,1)  → key (-0.849, 1.131)   value (-1.0,  0.5)
4. attention reads the rebuilt keys and values.   Then they are thrown away.
```

**Both give the same answer.** Token 3's query scores the four keys as `−1.118, −0.120, 0.238, 0.353`, which
become attention weights `0.084, 0.227, 0.325, 0.364`, and the output is the weighted sum of the values:
`(−0.471, 0.477)` in both worlds, with a difference of exactly 0. The rebuilt numbers are the stored numbers.

**What differs is memory and work:**

| After the step (4 tokens) | Simulated | Real |
|---|---|---|
| Cache contents | 16 numbers × 16 bits = 256 bits | 8 indices × 2 bits = 16 bits |
| Work for this step | 1 search, 1 decode | 1 search, 4 lookups + decodes + normalisations + rotations |
| Work for the next step | 1 search, 1 decode | 1 search, 5 of each |

That last row is the price. In the simulated world a decode step does a fixed amount of bottleneck work. In
the real world the rebuild grows with the cache: with 32,768 cached tokens, every layer runs 32,768 decoder
multiplies for every token generated.

**Why not attend over the codes directly?** Because of the two steps after the decoder. A key must be
normalised per head and rotated by its position before it can be compared with a query, and both need the
decoded key. Values are different: the attention output is a weighted sum of values and the decoder is
linear, so the codewords could be summed first and decoded once. Section 11 builds that.

## 7. The real code cache

[kvb_real.py](kvcluster/kvb_real.py) is the "real" column of the toy at full size. It builds on the fast
path: the fused kernel already finds the index of the nearest codeword, so it now writes that byte out as
well.

- **Storage.** Each layer holds one `uint8` array of shape (tokens, sequences, 256): 256 bytes per token per
  layer, 7,168 bytes per token over 28 layers, against 114,688 dense. No keys or values are kept.
- **Prompt (prefill).** Each layer computes the prompt's codes and stores them. The decoded keys and values
  for the prompt are used once by that layer's attention and then freed, so at most one layer's dense keys
  and values exist at a time.
- **Each generated token.** Each layer appends the new token's code, then rebuilds keys and values for all
  cached tokens: a second small Triton kernel turns bytes into codewords, then the decoder multiply (bf16),
  `k_norm` and RoPE, exactly as in the model. Attention uses them and they are freed.
- **Chunking.** The rebuild runs 4,096 tokens at a time. Larger passes are slower, most likely because the
  temporaries stop fitting in the GPU's cache; smaller ones add launch overhead. TPOT in ms by chunk size
  ([real_chunk_sweep_l40s.txt](results/kvb/speed/real_chunk_sweep_l40s.txt), 2 repeats):

  | Chunk (tokens) | 2k × 8 | 2k × 32 | 8k × 8 | 8k × 32 |
  |---|---:|---:|---:|---:|
  | 2,048 | 48.9 | 182 | 182 | 710 |
  | **4,096** | **47.1** | **173** | **173** | **679** |
  | 8,192 | 47.6 | 180 | 185 | 705 |
  | 16,384 | 52.9 | 212 | 220 | 842 |
  | 32,768 | 52.9 | 273 | 276 | 1,085 |
  | 131,072 (first version) | 52.4 | 260 | 263 | 1,201 |

**It matches the simulated path exactly.** Run on the same prompt and fed the same tokens, the two
paths' output logits differ by at most 0.0 (logits are around 17 in size) over 34 positions, and greedy
generation gives the same 64 of 64 tokens as the reference TPQ code.

**Measured** ([ttft_tpot_real_l40s.json](results/kvb/speed/ttft_tpot_real_l40s.json)). "TPQ fast" is the
simulated cache with the fast path; "TPQ real" is the code cache.

| Cell | Stored cache, GB: dense / codes | Peak memory, GB: FP16 / TPQ fast / TPQ real | TTFT, ms: FP16 / TPQ fast / TPQ real | TPOT, ms: FP16 / TPQ fast / TPQ real |
|---|---:|---:|---:|---:|
| 2k × 1 | 0.23 / 0.01 | 1.5 / 2.1 / 1.9 | 21 / 25 / 24 | 10.8 / 13.4 / 18.0 |
| 2k × 8 | 1.88 / 0.12 | 3.5 / 4.2 / 2.4 | 245 / 281 / 279 | 11.1 / 13.9 / 47.7 |
| 2k × 16 | 3.76 / 0.23 | 5.8 / 6.5 / 3.0 | 584 / 649 / 643 | 10.9 / 13.8 / 93.3 |
| 2k × 32 | 7.52 / 0.47 | 10.4 / 11.2 / 4.2 | 1,185 / 1,316 / 1,309 | 15.7 / 16.0 / 176 |
| 8k × 1 | 0.94 / 0.06 | 2.4 / 3.0 / 2.1 | 124 / 142 / 144 | 10.8 / 13.7 / 26.2 |
| 8k × 8 | 7.52 / 0.47 | 10.5 / 11.2 / 4.2 | 1,411 / 1,544 / 1,543 | 15.8 / 16.1 / 175 |
| 8k × 16 | 15.0 / 0.94 | 19.7 / 20.6 / 6.5 | 2,840 / 3,117 / 3,119 | 26.0 / 26.3 / 357 |
| 8k × 32 | 30.1 / 1.88 | 38.2 / 39.4 / 11.3 | 5,704 / 6,353 / 6,972 | 45.5 / 45.8 / 689 |
| 32k × 1 | 3.76 / 0.23 | 5.8 / 6.5 / 3.0 | 1,139 / 1,216 / 1,222 | 10.8 / 13.7 / 90.8 |
| 32k × 8 | 30.1 / 1.88 | 38.3 / 39.4 / 11.3 | 9,702 / 10,389 / 11,017 | 45.7 / 45.9 / 688 |
| 32k × 16 | 60.1 / 3.76 | does not fit / does not fit / 20.8 | — / — / 23,906 | — / — / 1,368 |
| 32k × 32 | 120 / 7.52 | does not fit / does not fit / out of memory | — | — |

How to read it:

- **Memory.** The stored cache is exactly 16× smaller. Peak memory falls by less, 2.5–3.4× at the larger
  cells, because a decode step briefly holds one layer's rebuilt keys and values and the prompt pass holds
  one layer's activations.
- **A cell that did not fit now fits.** 32k × 16 needs 60 GB of dense cache, more than the card has. With
  codes it runs at a 20.8 GB peak. 32k × 32 still fails: its codes are only 7.5 GB, but the prompt pass over
  1,048,576 tokens at once runs out of memory in the model's own activations. Feeding the prompt in pieces
  would avoid that; it was not tried.
- **TTFT is about the same as the simulated fast path**, since the prompt pass does the same work and just
  keeps the byte instead of the decoded numbers. At the two largest cells it is 6–10% slower; the cause was
  not investigated.
- **TPOT is where the cost lands.** It grows in step with the number of cached tokens (context ×
  sequences): 176 ms at 65,536 cached tokens, 357 ms at 131,072, 689 ms at 262,144, 1,368 ms at 524,288.
  That is about 2.5 microseconds per cached token per generated token, across all 28 layers. Against the
  simulated path it is 1.3× slower at 2k × 1 and 11–15× slower at the large cells.

So on this hardware the real cache trades decode speed for memory. It is the right choice when the dense
cache does not fit at all, or when many long contexts must be held and decoded from rarely. It is the wrong
choice for fast generation over a cache that already fits.

## 8. Real caches for all three methods

Section 7 gave only TPQ a real cache, so it could not say how TPQ compares with FSQ and TaSQ once every
method pays for rebuilding. FSQ and TaSQ now have code caches in the same module, on top of their fast
paths, so the comparison is like for like.

**What each method stores and how it rebuilds:**

| | Stored per token per layer | Rebuild at each decode step |
|---|---|---|
| **TPQ** | 256 bytes: one codeword index per group | index → codeword (kernel) → decoder multiply (1,024 → 2,048) → `k_norm` → RoPE |
| **FSQ** | 256 bytes: 512 four-bit levels, two per byte | unpack to levels (kernel) → decoder multiply (512 → 2,048) → `k_norm` → RoPE |
| **TaSQ** | 258 bytes: 128 key indices, 128 value indices, one 16-bit key scale | keys: index → codeword, undo the channel permutation, rescale (one kernel) → RoPE. Values: index → codeword (kernel) |

TaSQ needs no decoder multiply and no `k_norm`, because it codes the model's own normalised keys and its
values directly.

**All three match their simulated caches exactly:** maximum logit difference 0.0 and the same top token at
34 of 34 positions for each. TaSQ needed one fix to get there. A Triton kernel's default division is not
correctly rounded, which changed 2–5 key values per million by one rounding step and moved logits by up to
1.9. The kernel now uses Triton's exactly rounded division.

**Tuning.** Each method's rebuild was timed alone and tuned the same way
([kvb_real_tune.py](scripts/kvb_real_tune.py), [real_tune_l40s_v1.json](results/kvb/speed/real_tune_l40s_v1.json)):
time to rebuild keys and values for 65,536 cached tokens in all 28 layers, by chunk size.

| Chunk (tokens) | TPQ | FSQ | TaSQ |
|---|---:|---:|---:|
| 1,024 | 223 ms | 223 ms | 172 ms |
| 2,048 | 166 ms | 110 ms | 94 ms |
| 4,096 | **162 ms** | **89 ms** | 84 ms |
| 8,192 | 164 ms | 99 ms | **82 ms** |
| 16,384 | 198 ms | 134 ms | 101 ms |
| 65,536 | 244 ms | 185 ms | 113 ms |

The bold chunk sizes are the defaults used below. Kernel launch settings (tokens per program, warps) changed
the rebuild time by under 3% for every method, so the first settings tried were kept.

**Results.** One job on one L40S, all seven methods
([ttft_tpot_allreal_l40s.json](results/kvb/speed/ttft_tpot_allreal_l40s.json)). "fast" is the simulated cache
with the fast path; "real" is the code cache.

TTFT, ms:

| Cell | FP16 | FSQ fast | TPQ fast | TaSQ fast | FSQ real | TPQ real | TaSQ real |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2k × 1 | 21 | 22 | 25 | 33 | 22 | 24 | 33 |
| 2k × 8 | 244 | 254 | 281 | 356 | 251 | 278 | 354 |
| 2k × 16 | 583 | 607 | 649 | 838 | 606 | 642 | 831 |
| 2k × 32 | 1,183 | 1,267 | 1,317 | 1,696 | 1,267 | 1,305 | 1,692 |
| 8k × 1 | 124 | 128 | 143 | 171 | 128 | 143 | 172 |
| 8k × 8 | 1,407 | 1,492 | 1,550 | 1,949 | 1,495 | 1,531 | 1,931 |
| 8k × 16 | 2,829 | 2,983 | 3,121 | 3,902 | 2,990 | 3,105 | 3,879 |
| 8k × 32 | 5,672 | 5,974 | 6,370 | 7,801 | 6,026 | 6,934 | 7,868 |
| 32k × 1 | 1,138 | 1,152 | 1,213 | 1,426 | 1,154 | 1,204 | 1,419 |
| 32k × 8 | 9,704 | 9,925 | 10,292 | 11,797 | 9,993 | 10,937 | 11,794 |
| 32k × 16 | does not fit | does not fit | does not fit | does not fit | 20,294 | 23,676 | 24,950 |
| 32k × 32 | does not fit | does not fit | does not fit | does not fit | out of memory | out of memory | out of memory |

TPOT, ms:

| Cell | FP16 | FSQ fast | TPQ fast | TaSQ fast | FSQ real | TPQ real | TaSQ real |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2k × 1 | 11.0 | 12.9 | 13.5 | 16.4 | 18.8 | 17.8 | 21.4 |
| 2k × 8 | 11.2 | 13.3 | 14.3 | 16.6 | 31.7 | 48.3 | 29.2 |
| 2k × 16 | 11.1 | 13.2 | 14.0 | 16.5 | 57.0 | 92.3 | 54.5 |
| 2k × 32 | 15.7 | 16.0 | 16.0 | 17.2 | 107 | 179 | 102 |
| 8k × 1 | 11.0 | 13.1 | 13.4 | 16.4 | 23.5 | 26.2 | 21.2 |
| 8k × 8 | 15.8 | 16.1 | 16.0 | 17.2 | 107 | 180 | 101 |
| 8k × 16 | 26.0 | 26.3 | 26.2 | 27.4 | 206 | 358 | 197 |
| 8k × 32 | 45.5 | 45.8 | 45.7 | 46.9 | 411 | 717 | 386 |
| 32k × 1 | 11.0 | 13.1 | 13.5 | 16.2 | 57.4 | 92.6 | 53.4 |
| 32k × 8 | 45.7 | 46.0 | 45.9 | 47.1 | 411 | 710 | 378 |
| 32k × 16 | — | — | — | — | 812 | 1,408 | 753 |

Peak memory, GB:

| Cell | FP16 | FSQ fast | TPQ fast | TaSQ fast | FSQ real | TPQ real | TaSQ real |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2k × 32 | 10.4 | 10.8 | 11.2 | 11.0 | 3.8 | 4.2 | 4.0 |
| 8k × 32 | 38.2 | 39.0 | 39.4 | 40.4 | 10.9 | 11.3 | 12.3 |
| 32k × 16 | — | — | — | — | 20.4 | 20.8 | 23.4 |

What this shows:

- **TTFT: FSQ, then TPQ, then TaSQ**, the same order as with simulated caches. With real caches TPQ is 2–17%
  slower than FSQ and TaSQ is 5–38% slower than TPQ. For FSQ and TaSQ the real cache costs about 1% of TTFT
  over the simulated one. For TPQ it costs 6–9% at the two largest cells that fit both ways; the cause was
  not investigated.
- **TPOT at large caches: TaSQ, then FSQ, then TPQ.** TaSQ and FSQ are within 4–9% of each other. TPQ takes
  1.7–1.9× as long as either (717 ms against 411 and 386 at 8k × 32). This matches the rebuild timings
  above: 162 ms for TPQ against 89 and 82.
- **Why TPQ rebuilds slowest.** Its decoder takes 1,024 numbers per token where FSQ's takes 512, so the
  multiply is twice the size, and its lookup writes twice as many numbers as FSQ's unpack. TaSQ skips the
  multiply and the normalisation altogether, yet is only about 8% cheaper than FSQ, which suggests the steps
  all three share (rotating the keys, assembling the key and value tensors) are most of what is left.
  Section 11 measures that split.
- **At one sequence and a short context TPQ is not behind** (17.8 ms against 18.8 and 21.4 at 2k × 1): the
  rebuild is small there and the cost of coding the new token decides.
- **Memory is the same story for all three.** Stored cache 16× smaller, peak memory 3.1–3.5× lower at
  8k × 32, and 32k × 16 runs for all three where no dense cache fits. 32k × 32 fails for all three in the
  prompt pass, as in section 7.

So the fair comparison comes out like this. TPQ gives the best quality at this size (C4 bits per byte 0.955,
against 1.011 for FSQ and 1.129 for TaSQ). On speed it sits between the other two for the prompt pass, and it
is the slowest of the three to decode from a real compressed cache, by a little under 2×.

TPQ's numbers here differ by a few percent from section 7's table because they come from a separate job.

**Later change.** The codeword lookup kernel used for this table was itself slow. Section 11 replaces it, which
cuts the every-step TPOT at 8k × 32 to 538 ms for TPQ and 234 ms for TaSQ (FSQ has no lookup and stays at
408 ms). The tables above are the earlier run and are kept as measured.

## 9. Decode once: park as codes, rebuild once, generate dense

Sections 7 and 8 rebuild every cached key and value at every decode step. The rebuilt numbers are the same
at every step, so that work is repeated for nothing. Decode-once does the rebuild one time and keeps the
result while the context is in use. It is the way storage-oriented systems such as KVTC use compression: the
compressed form is for holding a context, and generation runs on a decompressed copy.

### Exactly what it entails

A cache is in one of two states.

| State | In memory, per token per layer | Cost of a decode step |
|---|---|---|
| **Parked** | The codes only: 256 bytes (TPQ, FSQ) or 258 (TaSQ) | Cannot decode; must resume first |
| **Active** | The codes and a dense copy of keys and values: 4,096 more bytes | Same as an uncompressed cache |

The transitions:

1. **Prompt pass.** Unchanged from section 7: each layer codes the prompt and stores the codes. By default
   the dense keys and values are dropped after that layer's attention, so the cache ends up parked. With
   `keep_dense=True` they are written into the dense buffer instead, and the cache ends up active.
2. **Resume (parked → active).** For each layer: allocate dense key and value buffers, then rebuild the
   keys and values of every cached token from the codes, a chunk at a time, writing straight into the
   buffers. The rebuild is the one from sections 7 and 8 (lookup or unpack → decoder → `k_norm` → RoPE; for
   TaSQ, its own two kernels). This is a single pass whose cost is proportional to the number of cached
   tokens. It is the same amount of work that the every-step cache does for *each* generated token.
3. **Decode step while active.** The layer codes the new token as usual. Its dense key and value are appended
   to the dense buffer, and its code is appended to the code array. Attention reads the dense buffer. No
   rebuild happens.
4. **Park (active → parked).** Free the dense buffers. Nothing has to be written, because step 3 kept the
   codes complete. A context can be parked at any point, including in the middle of generation.

Nothing else changes: same weights, same codes, same kernels. In code it is two functions and one flag in
[kvb_real.py](kvcluster/kvb_real.py): `resume(cache)`, `park(cache)` and `make_code_cache(..., keep_dense=True)`.

What it does **not** do: it does not reduce memory while a context is active. An active context costs the
dense cache plus the codes (6% more than dense alone). The saving is for contexts that are held but not
being generated from.

### It gives the same outputs

For each method, on a check prompt, the logits were compared with the simulated cache in three situations:
resume straight after the prompt pass, a prompt pass with `keep_dense=True`, and park followed by resume in
the middle of generation. The largest difference was 0.0 in all nine cases.

### Measured

One L40S job, [resume_l40s.json](results/kvb/speed/resume_l40s.json), from
[kvb_resume.py](scripts/kvb_resume.py). "Recompute" is the prompt pass with the same method, which is what
it costs to get the first token if the context was not kept at all. "Resume" is the rebuild plus the first
decode step, which is what it costs if the context was parked as codes.

Time to first token for a held context, ms:

| Cell | FP16 recompute | FSQ recompute | FSQ resume | TPQ recompute | TPQ resume | TaSQ recompute | TaSQ resume |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2k × 1 | 21 | 21 | 19 | 24 | 20 | 32 | 22 |
| 2k × 8 | 244 | 251 | 37 | 276 | 55 | 350 | 39 |
| 2k × 16 | 583 | 604 | 57 | 638 | 93 | 828 | 60 |
| 2k × 32 | 1,183 | 1,265 | 101 | 1,299 | 172 | 1,679 | 100 |
| 8k × 1 | 123 | 128 | 27 | 141 | 36 | 168 | 29 |
| 8k × 8 | 1,405 | 1,491 | 105 | 1,531 | 178 | 1,923 | 101 |
| 8k × 16 | 2,827 | 2,995 | 199 | 3,116 | 346 | 3,871 | 195 |
| 8k × 32 | 5,687 | 6,009 | 390 | 6,963 | 683 | 7,876 | 379 |
| 32k × 1 | 1,139 | 1,151 | 64 | 1,210 | 100 | 1,415 | 63 |
| 32k × 8 | 9,660 | 9,947 | 394 | 10,972 | 680 | 11,777 | 369 |

Time per output token once active, ms. The every-step numbers are from section 8.

| Cell | FP16 | FSQ active | TPQ active | TaSQ active | FSQ every-step | TPQ every-step | TaSQ every-step |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2k × 1 | 11.0 | 14.1 | 14.1 | 17.8 | 18.8 | 17.8 | 21.4 |
| 2k × 32 | 15.7 | 16.4 | 16.0 | 18.1 | 107 | 179 | 102 |
| 8k × 32 | 45.5 | 46.1 | 45.7 | 47.1 | 411 | 717 | 386 |
| 32k × 8 | 45.7 | 46.3 | 45.9 | 47.2 | 411 | 710 | 378 |

Memory in use at 8k × 32, GB (includes the model and the method's own weights, about 1.3–1.8 GB):

| | FSQ | TPQ | TaSQ |
|---|---:|---:|---:|
| Parked | 3.3 | 3.7 | 3.2 |
| Active | 33.4 | 33.8 | 33.2 |

What this shows:

- **Resuming a parked context is much cheaper than recomputing it.** At 65,536 cached tokens or more it is
  8–16× faster for TPQ, 12–25× for FSQ and 17–32× for TaSQ. For TPQ at 8k × 32 the first token arrives in
  0.68 s instead of 7.0 s. At one short sequence there is little to gain (20 ms against 24 ms).
- **Once active, decoding is at dense speed.** TPQ takes 45.7 ms per token at 8k × 32, against 45.5 ms
  for FP16 and 717 ms for the every-step cache.
- **The resume costs about one every-step token.** So decode-once is ahead of the every-step cache from the
  second generated token on. Generating 256 tokens from a parked 8k × 32 context takes about 12 s this way
  (0.64 s to resume, then 256 × 45.7 ms). The every-step cache takes about 184 s, and recomputing the
  prompt first takes about 19 s.
- **The memory saving is for parked contexts only.** A parked 8k context is 59 MB of codes against 940 MB
  dense, so the same card holds roughly 16× as many held contexts as it could keep dense.
- **TPQ is still the slowest of the three to resume**, by the same factor of about 1.8–2 as in section 8,
  for the same reason: its decoder input is twice as wide.

**Later change.** With section 11's faster lookup kernel, the rebuild at 8k × 32 takes 467 ms for TPQ (was
637) and 177 ms for TaSQ (was 331); FSQ is unchanged at 350 ms
([resume_l40s_v2.json](results/kvb/speed/resume_l40s_v2.json)). Active decode speed is the same. The tables
above are the earlier run.

For scale, KVTC reports decompressing an 8k × 8 cache about 8× faster than recomputing it (a 12B model on an
H100; taken from a summary of the paper, not checked against its tables). TPQ here is 8.6× at 8k × 8.

### When to use which

| Situation | Use |
|---|---|
| The dense cache fits and you are generating | Active (decode-once). Same speed as uncompressed. |
| Many contexts are held and only some are generating | Park the idle ones, resume on demand. |
| The dense cache does not fit at all (32k × 16 on this card) | The every-step cache of sections 7–8. It is the only one that runs, at 0.75–1.4 s per token. |

Resume works on a whole cache at once. Resuming some sequences of a batch and leaving the rest parked would
need a per-sequence dense buffer and was not built.

## 10. Could attention run on the codes directly? RoPE, key normalisation and CommVQ

Decode-once (section 9) avoids the per-step rebuild by keeping a dense copy. The other way out is the one
published systems use: never rebuild, and compute attention straight from the codes. CommVQ does this for a
RoPE model by designing its codebook to commute with the rotation. This section works out what that would
take for TPQ. The measurements here are on the existing checkpoint; the structured decoder this section
arrives at was trained afterwards (section 13).

### What a score looks like, written from the code

For one layer, one key head `h`, a cached token at position `p` and a query at position `t`:

```
latent        z_p            the 1,024 numbers the code stands for (256 codewords of 4)
decoded key   k = D_h z_p + b_h                    128 numbers, D_h is 128 x 1,024
normalised    k^ = g * k / n_p,h                   n = RMS of k (one number), g = the 128 learned gains
rotated       K = R_p k^                           RoPE: rotate each pair (i, i+64) by p * theta_i
score         Q . K          where Q is the rotated query
```

Putting it together:  `score = Q . R_p ( g * (D_h z_p + b_h) ) / n_p,h`.

To skip the decoder, the expensive part `D_h z_p` must be replaced by something computed once per step and
reused for every cached token. Three things stand between the code and the score. They are not equally hard.

**1. The normalisation is not the obstacle.** `n` is a single number per token per head, and a rotation does
not change a vector's length, so dividing by `n` commutes with RoPE: it can be applied to the finished score.
The only question is where `n` comes from. Computing it needs the decoded key, which defeats the purpose, so
it has to be stored when the token is encoded: 8 numbers per token per layer. As 16-bit floats that is 16
bytes on top of 256 (272 bytes, 15.1× instead of 16×); at 8 bits each it is 264 bytes (15.5×). TaSQ already
stores a per-token scale for the same reason. So normalisation costs 3–6% of the budget and nothing else.

**2. The gains must be folded into the decoder.** `g` multiplies each of the 128 key numbers separately. For
that to commute with a rotation, the two members of each rotation pair would need the same gain. They do
not: in Qwen3-0.6B the gains inside a pair differ by a median of 30%, and some have opposite signs. But `g` is
fixed, so it folds into the decoder exactly: use `A_h = diag(g) D_h` and `a_h = g * b_h`.

**3. RoPE is the obstacle.** After 1 and 2, `score * n = Q . R_p (A_h z_p + a_h)`. Moving the rotation onto
the query gives `(R_p^T Q) . A_h z_p`, which is exact but uses a different query for every cached position,
so nothing can be precomputed. This is the same wall CommVQ describes. The way through is to make the
rotation pass *through* the decoder:

```
R_p A_h = A_h R'_p        for some rotation R'_p acting on pairs of latents
```

Then `score * n = (A_h^T Q) . R'_p z_p + Q . R_p a_h`. The product `A_h^T Q` is computed once per step, and
each cached token needs only a rotate-and-dot over its latents (or, with the codebooks, a table lookup per
group and a little trigonometry). By my count that is tens of thousands of multiply-adds per token per layer
for all 16 query heads, against about a million for the key half of the decoder.

A decoder satisfies that condition only if every pair of latents feeds exactly one rotation frequency, and
does so through a rotate-and-scale (a 2×2 block of the form `[[a, -b], [b, a]]`). That is a strong
restriction: the key half of the decoder would have about 8,000 free numbers instead of about 1,000,000.

### How far the trained decoder is from that

Measured on the trained 16× checkpoint, with the gains folded in:

| Layer | Frequencies each latent feeds (effective number, of 64) | Share of a latent's key energy at its single best frequency |
|---:|---:|---:|
| 0 | 2.0 | 69% |
| 6 | 12.7 | 21% |
| 13 | 37.8 | 6% |
| 20 | 28.1 | 9% |
| 27 | 26.4 | 11% |

A commuting decoder would read 1 and 100% in every row. Outside the first layer the trained decoder spreads
each latent over a dozen or more frequencies, so the existing checkpoint cannot simply be converted. This route
needs **retraining with a structured key decoder**, and the quality cost of that restriction is unknown. It
would make TPQ's key side resemble methods that quantise keys directly in rotation-pair groups (TaSQ keeps
"RoPE pairs never split" for this reason), while values still share the code through a free decoder.

### Values need none of this

Values have no normalisation and no rotation, and the attention output is a weighted sum of values, so the
sum can be taken over latents first and decoded once: `sum_p w_p (D_v z_p + b_v) = D_v (sum_p w_p z_p) + b_v`.
This is exact, works with the existing checkpoint, and removes the value half of the decoder from the
per-token cost. It needs the attention weights first, so it does not help with keys.

### Other positional encodings

The difficulty is specific to position being a *rotation applied to the keys*:

| Position scheme | What happens to a cached key | Attention on codes |
|---|---|---|
| Absolute, added to the input (sinusoidal or learned) | Nothing position-dependent | Easy: one query-times-decoder product per step, then a table lookup per group. This is the classic product-quantisation shortcut. |
| A bias added to the score (T5 relative bias, ALiBi) | Nothing position-dependent | Easy, same as above, plus the bias. |
| RoPE (Qwen3, SmolLM3, most current models) | Rotated by its position | Hard unless the decoder or codebook commutes with the rotation (CommVQ). |

This cannot be used here: the backbone is frozen and was trained with RoPE, so its positional scheme is not
ours to change. It only says where the cost comes from.

### Where that leaves TPQ

| Route | Retraining | Extra storage | What it removes |
|---|---|---|---|
| Decode once (section 9, built) | No | None | The per-step rebuild, by holding a dense copy while active |
| Pool values before decoding (section 11, built) | No | None | The value half of the decoder, per cached token |
| Commuting key decoder + stored norms | Yes | 3–6% | The key half of the decoder, per cached token |

## 11. Attention without rebuilding the cache: the key path and the value path

Sections 7 and 8 turn the codes back into full keys and values at every step and then run ordinary
attention. Section 9 avoids that by holding a dense copy. This section does neither: the dense keys and
values are never assembled. It also separates what the keys cost from what the values cost, because only the
keys depend on position.

### What one decode step needs

For one new token, a layer needs two things from its cache:

1. **Scores.** One number per cached token per query head: the new query dotted with that token's key. The
   key has to be the real one: decoded, normalised (`k_norm`) and rotated by its position (RoPE).
2. **The output.** The weighted sum of the cached values, with weights = softmax of the scores.

Neither needs the keys or values to exist as a tensor.

- **Keys are streamed.** A chunk of tokens is decoded to keys, the scores for that chunk are written, and
  the keys are discarded. Only the scores (4 bytes per token per query head) are kept.
- **Values are pooled.** The value half of the decoder is linear, so the weighted sum can be taken first and
  decoded once (section 10): `sum_t a_t (D_v z_t + b_v) = D_v (sum_t a_t z_t) + b_v`. The weighted sum is
  taken over the latents `z_t`, which are read straight from the codes. One small multiply per step then
  replaces one per cached token. TaSQ has no decoder; its values are codewords, so the weighted sum of
  codewords is already the answer.

The keys cannot be pooled the same way. Each key needs its own normalisation and its own rotation before it
meets the query, and both sit between the decoder and the dot product (section 10). That is the whole
difference between the two paths.

### What was built

All in [kvb_real.py](kvcluster/kvb_real.py); `make_code_cache(..., pool=True)` turns it on.

| Piece | What it does |
|---|---|
| Lookup kernel, rewritten | Codes → latents. The first version wrote one group of numbers per program in a scattered order; the new one writes whole tokens contiguously and moves each codeword's 4 (TPQ) or 8 (TaSQ) numbers together. |
| Score kernel, TPQ and FSQ | Reads decoded keys before normalisation. In one pass per token: RMS normalisation with the learned gain in fp32, rotation, dot product with the layer's queries. Writes only the scores. |
| Score kernel, TaSQ | The same from the codes directly: codeword, un-permute, rescale, rotate, dot. No key is written at all. |
| Pooling kernels | Read the value codes and the attention weights, and accumulate the weighted latent (TPQ: codeword numbers; FSQ: the 4-bit levels) or the weighted value (TaSQ). No latent or value is written. |
| Streamed attention step | For a one-token step on a `pool=True` cache: code the new token, get the scores, softmax, pool the values, decode once. Other calls (the prompt pass) use the model's ordinary attention. |

For TPQ and FSQ the key half of the decoder is still an ordinary matrix multiply whose result, a chunk of
un-normalised keys, is written to memory and read by the score kernel. That is the one intermediate left.

**Checks.** Each kernel is compared with the same computation in plain torch operations before anything is
timed ([kvb_real_tune.py](scripts/kvb_real_tune.py)). Scores agree to within 0.7% of the largest score in
the first layer (9.2 on 1,344) and pooled values to one bf16 rounding step (0.125 at magnitude 27).

### Key path against value path

[kvb_value_path.py](scripts/kvb_value_path.py), [value_path_l40s.json](results/kvb/speed/value_path_l40s.json).
65,536 cached tokens (32 sequences × 2,048), all 28 layers, one L40S, in ms. Rows marked "+" are cumulative.
Nothing else of the model runs; this is only the cache's work for one decode step.

| Key path | FSQ | TPQ | TaSQ |
|---|---:|---:|---:|
| Codes → latents | 3.2 | 5.8 | — |
| + key half of the decoder | 12.7 | 25.5 | — |
| + `k_norm`, torch operations | 48.9 | 82.7 | — |
| + RoPE, torch operations (keys ready) | 69.2 | 110.0 | 66.9 |
| + scores, torch operations | 72.4 | 112.0 | 71.9 |
| **Whole key path, fused score kernel** | **15.9** | **28.6** | **5.4** |

| Value path | FSQ | TPQ | TaSQ |
|---|---:|---:|---:|
| Codes → values (per-token decode) | 12.5 | 25.5 | 6.1 |
| + weighted sum | 15.3 | 27.6 | 10.2 |
| Pooled, torch operations (latents written to memory) | 11.0 | 12.0 | 10.7 |
| **Whole value path, fused pooling kernel** | **4.2** | **9.6** | **1.8** |

| Whole step | FSQ | TPQ | TaSQ |
|---|---:|---:|---:|
| Rebuild keys and values, then attention (sections 7–8) | 107.5 | 138.2 | 55.4 |
| **Streamed scores + pooled values** | **20.5** | **38.6** | **8.0** |
| For scale: attention on an uncompressed cache | 10.2 | 10.2 | 10.2 |

The torch-operation rows run at the chunk sizes tuned for the fused kernels, which are larger than those
rows would choose. In the first run of this breakdown, at 4,096 tokens per chunk, `k_norm` and RoPE each
cost about 24 ms for both TPQ and FSQ
([value_path_l40s_v1.json](results/kvb/speed/value_path_l40s_v1.json)).

What this shows:

- **The value path is the cheap half.** It costs 9.6 ms for TPQ, 4.2 for FSQ and 1.8 for TaSQ. The
  key path costs 3.0–3.8× as much for each method.
- **For TPQ and FSQ, the key path is mostly the decoder multiply.** Of TPQ's 28.6 ms, 5.8 is the lookup
  and about 20 is the 1,024 → 1,024 multiply that turns each token's latent into its keys. Normalisation,
  rotation and the dot product together are about 3 ms once fused; as separate torch passes they were about
  50. FSQ is the same picture at half the width.
- **Position is the reason that multiply cannot be removed.** The value half of the same decoder is applied
  once per step, to one pooled latent per query head. The key half must be applied to every cached token,
  because every key has to be normalised and rotated on its own before the dot product.
- **Sharing one code across heads has a cost on both paths.** The amount of arithmetic per cached token in
  the value path is (query heads that need it) × (numbers pooled): 16 × 1,024 for TPQ, 16 × 512 for FSQ, and
  for TaSQ, whose codes belong to one head each, 2 × 128 in each of 8 heads. That is 8 : 4 : 1, and the
  measured times are 5.3 : 2.3 : 1. The same holds for keys: a TaSQ key head is built from its own 16 codes,
  while a TPQ key head needs a multiply over all 1,024 latents.
- **TaSQ's whole step is cheaper than attention on an uncompressed cache** (8.0 against 10.2 ms). It reads
  258 bytes per token per layer instead of 4,096. Less memory traffic is the likely reason; that was not
  isolated.

A rough estimate, not a measurement: if TPQ's keys could be handled like its values (a decoder that commutes
with RoPE, section 10), the key path would cost about what the value path does, and the step would be near
20 ms instead of 38.6.

### Does the streamed step give the same outputs?

Not bit for bit. It normalises in fp32 without rounding the keys to bf16 first, and it sums in a different
order. On the random-token check prompt, where the top two tokens are often nearly tied, the largest logit
difference from the simulated cache is 1.3 (FSQ), 2.2 (TPQ) and 2.3 (TaSQ) on logits of magnitude 17–20, and
the top token agrees at 34, 33 and 29 of 34 positions. The rebuild-every-step cache stays exact (0.0).

On real text the difference is not measurable. Teacher-forced loss through the decode path, C4 validation,
16 sequences, 256 scored tokens each after a 512-token prompt, in nats per token:

| | Simulated | Rebuild every step | Streamed | Streamed − simulated (95% interval) |
|---|---:|---:|---:|---|
| FSQ | 3.1698 | 3.1698 | 3.1697 | −0.0001 (−0.0046 to +0.0042) |
| TPQ | 2.9968 | 2.9968 | 2.9907 | −0.0061 (−0.0149 to +0.0027) |
| TaSQ | 3.5414 | 3.5414 | 3.5433 | +0.0020 (−0.0094 to +0.0131) |

All three intervals include zero. This is 4,096 scored tokens, enough to rule out a change of more than
about 0.015 nats, not a full evaluation.

### In the full model

One L40S job, [ttft_tpot_pool_l40s.json](results/kvb/speed/ttft_tpot_pool_l40s.json). "Every step" is the
rebuild cache of section 8 with the new lookup kernel. "Streamed" is this section. TTFT is the same for both
(the prompt pass is unchanged) and within 1% of section 8.

TPOT, ms:

| Cell | FP16 | FSQ every step | TPQ every step | TaSQ every step | FSQ streamed | TPQ streamed | TaSQ streamed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2k × 1 | 11.2 | 18.9 | 18.2 | 21.3 | 20.5 | 19.3 | 19.4 |
| 2k × 8 | 11.4 | 31.8 | 37.6 | 25.9 | 23.2 | 20.6 | 19.9 |
| 2k × 16 | 11.2 | 56.6 | 71.1 | 34.8 | 25.8 | 26.4 | 19.6 |
| 2k × 32 | 15.7 | 106 | 137 | 64.6 | 30.5 | 45.4 | 20.6 |
| 8k × 1 | 11.1 | 23.8 | 22.7 | 21.2 | 20.5 | 19.3 | 19.9 |
| 8k × 8 | 15.8 | 107 | 137 | 62.6 | 30.4 | 42.7 | 20.3 |
| 8k × 16 | 26.0 | 210 | 270 | 118 | 45.7 | 81.3 | 22.3 |
| 8k × 32 | 45.5 | 408 | 538 | 234 | 81.8 | 156 | 38.1 |
| 32k × 1 | 11.1 | 57.0 | 71.2 | 33.0 | 25.1 | 25.9 | 20.1 |
| 32k × 8 | 45.7 | 409 | 533 | 225 | 80.5 | 154 | 37.8 |
| 32k × 16 | — | 807 | 1,070 | 443 | 154 | 306 | 68.8 |

Peak memory is identical for the two code-cache modes (10.9, 11.3 and 12.3 GB at 8k × 32 against 38.2 GB for
FP16), because the prompt pass sets it.

What this shows:

- **Streaming is 3.4–6.4× faster than rebuilding every step at large caches**, at the same memory. At
  8k × 32: TPQ 538 → 156 ms, FSQ 408 → 82 ms, TaSQ 234 → 38 ms.
- **TaSQ is faster than the uncompressed model from about 250,000 cached tokens**: 38.1 against 45.5 ms at
  8k × 32, and 37.8 against 45.7 at 32k × 8. It also runs 32k × 16, which the uncompressed cache cannot
  hold, at 68.8 ms: 233 tokens per second against 175 for the best uncompressed cell at that context.
- **FSQ is 1.8× slower than uncompressed, TPQ 3.4×**, at 8k × 32. TPQ takes 1.9× as long as FSQ, the same
  ratio as before, for the same reason (twice the latents).
- **At small caches all three pay a fixed cost.** About 19–20 ms per token against 11 ms, at one sequence.
  That is the cost of coding the new token plus the streamed step's own overhead in each of 28 layers
  (several kernel launches and a Python-level attention). Decode-once (section 9) is the better mode there.
- **Per 65,536 more cached tokens**, a step costs about 10 ms more for FP16, 6 for TaSQ, 17 for FSQ and 37
  for TPQ (from the 2k × 32 and 8k × 32 rows). These match the "whole step" row of the breakdown above.

The three decode modes now look like this for TPQ at 8k × 32:

| Mode | TPOT | Memory while decoding | Exact |
|---|---:|---|---|
| Decode once (section 9) | 45.7 ms | Dense + codes (33.8 GB in use) | Yes |
| Streamed (this section) | 156 ms | Codes only | To rounding |
| Rebuild every step (sections 7–8) | 538 ms | Codes only | Yes |

## 12. How the figures compare with published ones

Published numbers are from the papers or from this repo's notes on them ([LITREVIEW.md](LITREVIEW.md)). None
was re-measured here. Where a number came from a summary of a paper and was not checked against the paper's
table, it is marked †.

### Quality

**FSQ against Transformer-FSQ** (arXiv 2611.09598), the paper this repo's FSQ arm follows. Same model
(Qwen3-0.6B-Base), same bottleneck, same benchmark (RULER at 8k). The paper trains on about 150M tokens of
ClimbMix; this repo trains on 15M tokens of C4.

| RULER at 8k | Transformer-FSQ | This repo |
|---|---:|---:|
| Uncompressed | 0.72 | 0.750 |
| FSQ, 8× | 0.57 | 0.642 |
| FSQ, 12× | 0.39 | — |
| FSQ, 16× | 0.32† | 0.365 (second seed 0.377) |
| FSQ, 32× | 0.22 | 0.144 |

The figures line up: within 0.08 everywhere, and with the same steep fall between 8× and 32×. This repo is a
little higher at 8× and 16× and lower at 32×, with a tenth of the training tokens. The uncompressed model
also scores 0.03 higher here, so the two RULER setups are not identical. Bits per byte cannot be compared
(0.797† on ClimbMix there, 1.011 on C4 here; different text). The uncompressed cache size matches exactly
(114,688 bytes per token).

**TaSQ** (arXiv 2610.03027). The paper's setting is 8 channels per group with 1,024 entries (12.7×), on 4B
and 8B models, with a window of recent tokens kept in fp16. This repo ran it on Qwen3-0.6B-Base with no
window.

| | TaSQ paper | This repo |
|---|---|---|
| Perplexity at 12.7×, WikiText-2 | 8.46 against 6.24 (+36%), Llama-3.1-8B, no window | 22.15 against 14.61 (+52%), Qwen3-0.6B |
| At 16× (256 entries) | Not reported | 31.66 (+117%); RULER 0.119 against 0.750 |

Same direction, larger loss on the smaller model. The paper's long-context result (needle retrieval at 8k,
93.2 against 98.8) is on an 8B instruction-tuned model with a window and is not comparable to full RULER on
a 0.6B base model. TPQ and CommVQ-style trained codebooks have no published figure at this setting; that gap
is the reason for this repo's comparison.

### Speed

| Claim in the literature | This repo, L40S, Qwen3-0.6B at 16× | Lines up? |
|---|---|---|
| Transformer-FSQ: decode throughput 1.38× of uncompressed attention on an L40S (Qwen3-0.6B at 32×)†. One fused kernel decodes keys, normalises, rotates, does an online softmax and pools the latents; no key or value is written to memory. | FSQ: 0.11× when rebuilding every step, 0.56× streamed (8k × 32). | Direction only after streaming. Still 2.5× short. |
| TaSQ: 1.87× peak throughput from larger batches; fused kernel for lookup, rescale, RoPE and dot product. | TaSQ streamed: 1.19–1.21× per step at 8k × 32 and 32k × 8; 1.33× tokens per second at 32k by fitting 16 sequences instead of 8. | Yes in direction; smaller, because 32k × 32 fails here in the prompt pass. |
| TaSQ: coding adds 10–14% to TTFT at 8–32k†. | TaSQ adds 37–38% at 8k and 22–25% at 32k. | No: 2–3× the reported overhead. |
| KVTC: decompressing a held cache is about 8× faster than recomputing it†; decoding runs on the decompressed cache. | Decode-once: 8.6× for TPQ at 8k × 8 (section 9), 11× with the faster lookup. | Yes. |
| HACK: dequantisation is up to 37.9% of job time in prior quantised caches. | Rebuilding every step was about 90% of a step at large caches. | Consistent: the rebuild dominates unless it is avoided. |

Why FSQ is still short of Transformer-FSQ's figure. These are reasons that would each move the number the
right way; their sizes were not measured.

- **Compression rate.** The paper's figure is at 32×, where there are 256 latents instead of 512. The key
  multiply and the pooling both scale with that. This repo has a 32× FSQ checkpoint but did not time it.
- **One kernel against several.** Here the key half of the decoder is a separate multiply whose output is
  written to memory (about 9 of FSQ's 16 ms key path), and scores, softmax and pooling are separate passes.
- **Fixed overhead.** The streamed step costs about 8 ms per token over the uncompressed model before any
  cached token is read. At 2k × 32 that is about half of FSQ's 15 ms gap to the uncompressed model.
- **Unknown cell.** The context length and batch size behind the paper's 1.38× were not recorded in the
  notes used here.

Why TaSQ's TTFT overhead is higher here than reported is not established. Two differences that point the
right way: the model here is far smaller, so the fixed work of coding 28 layers of keys and values is a
larger share of a prompt pass, and the coding kernel here is the general search kernel of section 3 rather
than one written for TaSQ.

### What this means for TPQ

The earlier sections' speed numbers for real caches were far from the literature because they measured the
slowest way to use a code cache, not because the methods differ that much. With streaming, the order and the
rough sizes agree with what the papers report for FSQ and TaSQ. TPQ has no published speed figure. Its place
is now measured: 1.9× the per-token decode cost of FSQ in every mode that reads codes, for a quality gain of
0.056 bits per byte and 0.17 RULER at the same size.

## 13. Two follow-ups: the multiply inside the kernel, and a key decoder built for RoPE

Terms used below.

- **Rebuilt every step.** Each decode step turns every cached token's codes back into full keys and values
  and then runs ordinary attention (sections 7 and 8).
- **Streamed.** Keys are decoded a chunk at a time and only their scores are kept; values are averaged as
  codes and decoded once (section 11).
- **Fully fused kernel.** The key half of the decoder is multiplied inside the score kernel, so a key is
  decoded, normalised, rotated and dotted with the query without ever being written to memory.
- **Structured key decoder.** A key decoder in which each rotary frequency reads only its own small band of
  latents, so the per-token key multiply is 64 small blocks instead of one large matrix. If each block is a
  rotate-and-scale, the decoder also commutes with RoPE (section 10).

### The decoder multiply inside the score kernel

`_dot_score_kernel` in [kvb_real.py](kvcluster/kvb_real.py) unpacks the latents, multiplies them by the
key decoder with `tl.dot` (bf16 operands, fp32 accumulation), and then normalises, rotates and scores, all in
one program. Its scores match the plain-torch scores as closely as the two-step kernel's do.

Cache work per decode step, 65,536 cached tokens × 28 layers
([real_tune_l40s.json](results/kvb/speed/real_tune_l40s.json)):

| | Separate multiply, then score kernel | Multiply inside the kernel |
|---|---:|---:|
| TPQ | 37.8 ms | 60.7 ms |
| FSQ | 20.4 ms | 20.4 ms |
| Fixed cost on a 32-token cache | about 3.9 ms | about 3.0 ms |

It does not help. For FSQ it is a tie, and for TPQ it is slower, because the kernel must also gather 1,024
codeword numbers per token before it can multiply. Its one gain is about 1 ms less fixed cost per step, so it
is used only for caches under 2,048 tokens (`TUNE["dot_below"]`).

### A structured key decoder, trained

[kvb_struct.py](kvcluster/kvb_struct.py) restricts the key half of the decoder; the value half stays free.
The 1,024 latents are split into 64 bands of 16 (4 codebook groups each), and the 16 key numbers of rotary
frequency f (8 heads × its two coordinates) read only band f. Two versions were trained with the same
recipe as the free decoder (`scripts/kvb_train.py --key-dec band|commute`):

- **band**: any 16 × 16 block per band (16,384 key-decoder numbers per layer instead of 1,048,576).
- **commute**: each block is complex-linear, so it commutes with the rotation (8,192 numbers).

| Key decoder | C4 bits per byte | wikitext ppl | PG-19 ppl | RULER at 8k |
|---|---:|---:|---:|---:|
| Free (the reported TPQ) | 0.9551 | 16.84 | 27.28 | 0.536 |
| band | 0.9902 | 20.78 | 35.08 | 0.363 |
| commute | 0.9933 | 20.71 | 35.70 | 0.335 |
| FSQ, 16 levels (for reference) | 1.0107 | 22.58 | 42.35 | 0.365 |

The restriction gives up about 0.035–0.039 of TPQ's 0.056 bits-per-byte lead over FSQ (commute against free:
+0.039, 95% interval [+0.036, +0.042]). On RULER it gives up all of the lead. `commute` scores 0.335
against 0.536 (−0.201 [−0.234, −0.169]), not distinguishable from FSQ's 0.365 (−0.031 [−0.061, +0.001]).
`band` scores 0.363 (−0.172 [−0.202, −0.141] against free), the same as FSQ (−0.002 [−0.029, +0.026]), and
is not separable from `commute` (+0.029 [−0.000, +0.057]). The losses are largest on the retrieval tasks
that the free decoder solved (single-needle 3: 0.84 → 0.40 band, 0.28 commute; multi-value: 0.81 → 0.53,
0.43; variable tracking: 0.68 → 0.23, 0.28). So the loss comes from confining each frequency's key numbers
to one band of latents, not from the extra commuting restriction.

Speed: the band kernel (`_band_score_kernel`) gathers one band at a time and multiplies by its block. Cache
work per step for 65,536 tokens × 28 layers falls from 37.8 ms to **21.9 ms**
([real_tune_l40s_kcommute.json](results/kvb/speed/real_tune_l40s_kcommute.json)), close to FSQ's 20.4 ms.
Both versions run the same kernel, so `commute` is not faster than `band` yet. Its extra property would pay
off only with the query-side shortcut of section 10, which needs stored key norms and was not built.

### Prompt-pass overhead in the papers' protocol

Batch 1, prompts of 8k, 16k and 32k tokens, code cache against uncompressed
([protocol_prefill_l40s.json](results/kvb/speed/protocol_prefill_l40s.json)):

| Method | 8k | 16k | 32k |
|---|---:|---:|---:|
| FSQ | +2.6% | +1.6% | +1.4% |
| TPQ | +14.3% | +9.2% | +6.8% |
| TaSQ, 256-entry codebooks | +36.8% | +31.1% | +25.6% |

TaSQ's paper reports +10–14% with 1,024-entry codebooks on Qwen3-4B. A rough conversion puts the two in
the same range. The coding work per token per layer is the same on both models (same key and value shapes).
The 4B model has 36 layers instead of 28 and does about 8 times the other work per token, so the overhead
scales by about (36/28)/8.2 = 0.16: 26–37% here corresponds to about 4–6% there at 256 entries. A
1,024-entry search does four times the comparisons, which would give about 16–23%, against the reported
10–14%.

Measured with 1,024 entries, after scaling the search kernel's block down for the larger codebook
([protocol_prefill_b10_l40s.json](results/kvb/speed/protocol_prefill_b10_l40s.json)): +340%, +230% and +165%
at 8k, 16k and 32k. That is 6–9 times the 256-entry overhead, not 4 times, and converts to about 26–53% on the
4B model: two to four times what the paper reports. So the estimate scaled up from the 256-entry run lands near the paper's
figure, and the direct 1,024-entry measurement does not. The search kernel here is the general one from section 3, which holds a
(tokens × codewords) block in registers; at 1,024 entries of 8 numbers it is no longer efficient, and a
search written for that shape (a matrix product on tensor cores) was not built.

### Every stage in the full model

Time per output token (ms) with a code cache, at 2k × 32, 8k × 32 and 32k × 16. The uncompressed model takes
15.7 and 45.5 ms and does not fit at 32k × 16.

| Stage | TPQ | FSQ | TaSQ |
|---|---|---|---|
| Plain coding (reference search, fp32 multiplies), rebuilt every step† | 137 / 541 / 1,075 | n/a | n/a |
| Search and multiply kernels, first real cache, rebuilt every step | 179 / 717 / 1,408 | 107 / 411 / 812 | 102 / 386 / 753 |
| Rewritten lookup kernel, rebuilt every step | 137 / 538 / 1,070 | 106 / 408 / 807 | 64.6 / 234 / 443 |
| Streamed: fused normalise + rotate + score kernel, pooled values | 45.4 / 156 / 306 | 30.5 / 81.8 / 154 | 20.6 / 38.1 / 68.8 |
| Fully fused: decoder multiply inside the kernel | 66.0 / 244 / 506 | 26.1 / 81.2 / 170 | n/a (no decoder) |
| Structured key decoder, retrained (`commute`) | 27.5 / 85.2 / 165 | n/a | n/a |
| Structured key decoder, retrained (`band`) | 27.4 / 85.1 / 165 | n/a | n/a |

† Run with the rewritten lookup kernel, so compare its decode time with the third row, not the second. Its
difference is in the prompt pass: time to first token at 8k × 32 is 24.5 s with plain coding and 7.0 s with
the kernels (uncompressed 5.7 s).

With the structured key decoder TPQ decodes at FSQ's speed (85 against 82 ms at 8k × 32). Its next-token
quality sits between the two (0.990–0.993 bits per byte against 0.955 and 1.011), but its RULER score falls
to FSQ's level (0.335 and 0.363 against 0.365), so as trained it is not a better trade than FSQ. An FSQ bottleneck
with the same structured key decoder was not trained, so this row is not a like-for-like comparison with
the FSQ column. Files:
`ttft_tpot_stage_{plain,dot,kcommute,kband}_l40s.json`, `ttft_tpot_pool_l40s.json`,
`ttft_tpot_allreal_l40s.json` in [results/kvb/speed/](results/kvb/speed/).

### FSQ at 32× in Transformer-FSQ's decode-throughput protocol

Same protocol as the paper (full-model decode step, batches 1/4/16/64, eight contexts from 2,048 to 150,000,
median over cells that fit, 95% bootstrap over cells), Qwen3-0.6B, one L40S
([protocol_fsq32_l40s.json](results/kvb/speed/protocol_fsq32_l40s.json)). Throughput of streamed FSQ at 32×
relative to four versions of the uncompressed baseline:

| Baseline | All cells | Cells with at least 100,000 tokens |
|---|---:|---:|
| Today's attention, preallocated cache | 0.56× [0.49, 0.61] | 0.69× |
| Today's attention, cache grown by concatenation each step | 1.04× [0.64, 1.67] | 2.06× |
| PyTorch 2.9.1-style attention (keys and values repeated per query head), preallocated | 2.30× [1.37, 3.74] | 4.98× |
| PyTorch 2.9.1-style attention, cache grown by concatenation | 2.91× [1.70, 4.80] | 6.21× |
| Published (Qwen3-0.6B, 32×) | 1.38× | up to 5.86× |

The answer depends on the baseline more than on the kernel. Against the software stack the paper names
(emulated here, which is an inference about which code path their runs took), this implementation is at or
above the published ratio. Against the fastest uncompressed path available today it is below 1. So the FSQ
path here is not behind the published one; the published ratio above 1 is largely a property of the
baseline.

### TaSQ: throughput against batch size

TaSQ's paper reports peak throughput rising from 220.8 to 412.6 tokens per second (1.87×) and the largest
batch from 6 to 84, for Qwen3-4B on one RTX 6000 Ada with 2,048 tokens in and 32,768 out. Here, Qwen3-0.6B
on one L40S, at fixed cached lengths, batches 1 to 128
([protocol_tasq_thru_l40s.json](results/kvb/speed/protocol_tasq_thru_l40s.json)):

| Cached tokens | Uncompressed: peak tok/s (largest batch) | TaSQ, 256 entries | TaSQ, 1,024 entries |
|---:|---|---|---|
| 2,048 | 2,702 (128) | 2,916 (128), 1.08× | 2,240 (128), 0.83× |
| 10,240 | 573 (32) | 715 (128), 1.25× | 597 (128), 1.04× |
| 18,432 | 314 (16) | 403 (128), 1.28× | 339 (84), 1.08× |
| 26,624 | 216 (10) | 284 (128), 1.32× | 240 (84), 1.11× |
| 34,816 | 170 (10) | 217 (128), 1.28× | 183 (64), 1.08× |

128 was the largest batch tried, so "128" means at least 128. The direction matches the paper: the
compressed cache fits batches 8 to 13 times larger and peaks higher. The gain is smaller, 1.25–1.32× at 256
entries against the published 1.87×, and 1.04–1.11× at the paper's 1,024 entries. TaSQ's throughput stops
growing at about batch 32 (400 tokens per second at 18,432 cached tokens for batches 32 to 128), because
past that point every sequence adds cache-reading work in proportion.

### All methods at 16× in Transformer-FSQ's protocol

Same protocol, 16×, streamed mode for every method
([protocol_16x_l40s.json](results/kvb/speed/protocol_16x_l40s.json),
[protocol_kcommute_l40s.json](results/kvb/speed/protocol_kcommute_l40s.json)). Each entry is the median
throughput ratio over the 21 cells where the uncompressed baseline fits, then over the 7 of those with at
least 100,000 cached tokens:

| Baseline | FSQ | TaSQ (256 entries) | TPQ | TPQ, `commute` key decoder |
|---|---:|---:|---:|---:|
| Today's attention, preallocated cache | 0.53× / 0.56× | 0.67× / 1.16× | 0.36× / 0.30× | 0.60× / 0.54× |
| Today's attention, cache grown by concatenation | 1.04× / 1.69× | 1.55× / 3.44× | 0.83× / 0.91× | 1.36× / 1.63× |
| PyTorch 2.9.1-style attention, preallocated | 2.30× / 3.84× | 3.43× / 7.81× | 1.86× / 2.08× | 3.04× / 3.70× |
| PyTorch 2.9.1-style attention, grown by concatenation | 2.91× / 4.95× | 4.33× / 10.07× | 2.37× / 2.68× | 3.92× / 4.79× |

Decode time per step in ms for a few cells (uncompressed is today's preallocated attention; "OOM" means it
did not fit in 48 GB):

| Cached tokens × batch | Uncompressed | FSQ 32× | FSQ 16× | TaSQ | TPQ | TPQ `commute` |
|---|---:|---:|---:|---:|---:|---:|
| 2,048 × 1 | 11.4 | 20.3 | 20.8 | 21.2 | 20.1 | 18.1 |
| 6,984 × 16 | 23.1 | 38.1 | 39.8 | 22.2 | 71.5 | 41.0 |
| 12,898 × 16 | 37.4 | 51.0 | 66.5 | 31.3 | 124.1 | 69.5 |
| 43,985 × 4 | 32.6 | 47.0 | 57.4 | 28.2 | 105.5 | 58.1 |
| 150,000 × 1 | 28.3 | 42.6 | 57.0 | 32.5 | 97.3 | 50.5 |
| 43,985 × 16 | OOM | 133.9 | 202.6 | 91.8 | 405.6 | 222.2 |
| 150,000 × 16 | OOM | 456.6 | 687.4 | 313.0 | 1,387.4 | 759.3 |

What this shows:

- **Fixed cost.** With a short cache every compressed method takes 18–21 ms per step against 11.4 ms
  uncompressed. That 7–10 ms is 28 layers of coding the new token and launching the streaming kernels, and
  it is why the all-cells medians for FSQ at 32× and 16× are the same (the median cell is a small one).
- **Per-token cost.** At the large cells the order among the compressed methods is TaSQ < FSQ 32× <
  FSQ 16× ≈ TPQ `commute` < TPQ. TaSQ is the only one faster than today's uncompressed attention on large
  caches (median 1.16×; it is still slower at batch 1, 32.5 against 28.3 ms at 150,000 tokens). FSQ reaches
  0.56×, TPQ 0.30×, and the structured key decoder brings TPQ to FSQ's level (0.54×).
- **Memory.** The 11 cells where the uncompressed cache does not fit are not in the ratios. Every method
  runs all of them except 150,000 × 64, which only FSQ at 32× fits.

### Do the numbers match the papers?

| Published claim | Measured here | Explanation of the gap |
|---|---|---|
| Transformer-FSQ: 1.38× decode throughput at 32× on Qwen3-0.6B, up to 5.86× at 100,000+ tokens | 0.56× / 0.69× against today's attention; 2.30× / 4.98× against PyTorch 2.9.1-style attention; 2.91× / 6.21× if that cache also grows by concatenation | The baseline. The paper's stack repeats keys and values per query head (2× on this model) and that path is 6–7× slower than today's on large caches. With it emulated, the ratio here is at or above the published one. |
| TaSQ: time to first token +10–14% at batch 1 (Qwen3-4B, 1,024 entries) | +37 / +31 / +26% at 256 entries and +340 / +230 / +165% at 1,024 entries on Qwen3-0.6B | The model. The search is a fixed cost per token per layer, while the forward pass is 8.2× heavier on the 4B model with 36/28 as many layers: multiply by 0.16. That gives 4–6% at 256 entries (below the paper) and 26–53% at 1,024 (2–4× the paper), so the 1,024-entry search here is slower than theirs. |
| TaSQ: peak throughput 1.87×, largest batch 6 → 84 (Qwen3-4B) | 1.25–1.32× at 256 entries, 1.04–1.11× at 1,024; largest batch 16 → at least 128 at 18,432 cached tokens | Same direction, smaller gain. The gain comes from fitting more sequences; on the small model the uncompressed baseline already fits batch 16 and its per-step time is short, so the cache-reading work caps throughput sooner (about batch 32). |

The emulated PyTorch 2.9.1 path is an inference from the versions the paper lists, not something read from
its code. The conversion for TaSQ assumes the search cost per token per layer is the same on both models
(same key and value width per group); head count and width differ on Qwen3-4B, so treat it as an estimate.

## 14. Limits and what was not done

- **Decoding without a dense copy is still slower than uncompressed for TPQ and FSQ.** The streamed mode
  (section 11) brought TPQ from 12× to 3.4× and FSQ from 9× to 1.8× of the uncompressed time per token at
  8k × 32. What is left for TPQ is mostly the per-token key decoder multiply. Doing that multiply
  inside the score kernel did not help, and a structured key decoder helps at a quality cost (section 13).
  Not built: a single pass that produces scores and pooled values with an online softmax, and the
  query-side shortcut that a commuting decoder allows once per-token key norms are stored (section 10).
- **The streamed mode is not bit-identical to the simulated cache.** It normalises keys and sums in fp32
  without the bf16 rounding of the dense path. Real-text loss is unchanged within the confidence interval,
  on 4,096 scored tokens; the long-context evals were not rerun through it.
- **The streamed mode covers one-token decode steps.** The prompt pass, and any step with more than one new
  token, uses the ordinary attention and so holds one layer's dense keys and values at a time.
- **Peak memory in the real path is not 16× lower.** The stored cache is 16× smaller, but each decode step
  briefly holds one layer's rebuilt keys and values, and the prompt pass holds one layer's activations. Peak
  memory is set by those, not by the codes.
- **The real caches were timed, not re-evaluated for quality.** They reproduce the simulated logits exactly
  on the check prompt, so the quality numbers carry over, but the language-modelling and RULER evals were
  not rerun through a code cache.
- **FSQ packing is written for 16 levels.** Other level counts would need a different packing.
- **Unpadded sequences only.** The code cache assumes the token at index i has position i.
- **One GPU type for the fast results.** The fast path and real cache were measured on L40S. The reference
  methods were also measured on a B200 ([ttft_tpot_b200.json](results/kvb/speed/ttft_tpot_b200.json)), where
  32k × 32 fits (TTFT 8.1 s FP16, 10.1 s FSQ, 26.0 s TPQ, 23.5 s TaSQ), but decode timings on that node were
  noisy.
- **One model.** The speed work is on Qwen3-0.6B. The kernel is not specific to it (any number of groups,
  up to 256 codewords per group), but it was not timed on the other two models.

## 15. Files and how to rerun

| File | What it is |
|---|---|
| [kvcluster/kvb_fast.py](kvcluster/kvb_fast.py) | Fused search kernel; `FastTPQ`, `FastFSQ`, `accelerate` / `restore`; the TaSQ versions |
| [kvcluster/kvb_real.py](kvcluster/kvb_real.py) | Code caches: `make_code_cache`, `TPQLayer`, `FSQLayer`, `TaSQLayer`; the rebuild, score and pooling kernels; the streamed attention step |
| [kvcluster/kvb_struct.py](kvcluster/kvb_struct.py) | Structured key decoders (`band`, `commute`): projection, initialisation, `install`, `bake` (section 13) |
| [scripts/kvb_paper_protocol.py](scripts/kvb_paper_protocol.py) | The published timing protocols: Transformer-FSQ's decode-throughput grid and TaSQ's prefill overhead (section 13) |
| [paper/icml/](paper/icml/) | The ICML-format paper draft; `make_tables.py` regenerates its tables from the result files |
| [scripts/kvb_ttft_tpot.py](scripts/kvb_ttft_tpot.py) | TTFT / TPOT grid. Methods: `fp16`, `fsq`, `tpq`, `tasq`, and each of the last three with `-fast`, `-real` (rebuild every step) or `-pool` (streamed, section 11) |
| [scripts/kvb_real_tune.py](scripts/kvb_real_tune.py) | Kernel checks, timing and tuning for the three code caches (sections 8 and 11). Writes a `best` block that the other scripts load with `--tune-file` |
| [scripts/kvb_value_path.py](scripts/kvb_value_path.py) | Key path against value path, stage by stage, and real-text loss through each decode mode (section 11) |
| [scripts/kvb_resume.py](scripts/kvb_resume.py) | Decode-once benchmark: recompute against resume, and decode speed once active (section 9) |
| [scripts/kvb_fast_bench.py](scripts/kvb_fast_bench.py) | Stage breakdown and the variant ladder in section 3 |
| [scripts/kvb_fast_eval.py](scripts/kvb_fast_eval.py) | Quality of reference against fast paths (section 5) |
| [scripts/kvb_toy_example.py](scripts/kvb_toy_example.py) | The toy example in section 6 |
| [results/kvb/speed/](results/kvb/speed/) | All result files cited above |

Each run is one GPU job, for example:

```bash
sbatch --gres=gpu:l40s:1 --time=2:30:00 slurm/run.sbatch python scripts/kvb_ttft_tpot.py \
  --methods fp16,fsq-fast,tpq-fast,tasq-fast,fsq-real,tpq-real,tasq-real --batches 1,8,16,32 \
  --caches prealloc --run-suffix _repro --require-trained --out results/kvb/speed/ttft_tpot_allreal_l40s.json
```

Using the fast path or the code cache in other code:

```python
from kvcluster import kvb_fast, kvb_real
kvb_fast.accelerate(model)                                   # TPQ or FSQ bottleneck installed and loaded
# (for TaSQ: kvb_fast.accelerate_tasq(model) after tasq.install)
cache = kvb_real.make_code_cache(model, capacity=8192, batch=8)
out = model(input_ids, cache=cache, use_cache=True)          # prefill; later calls pass the same cache

# decode-once: the cache above is parked (codes only). To generate from it at dense speed:
kvb_real.resume(cache)                                       # rebuild once, keep the dense copy
out = model(next_ids, cache=cache, use_cache=True)           # normal dense decode steps; codes stay current
kvb_real.park(cache)                                         # free the dense copy again

# streamed: no dense copy during decode; scores from the codes, values pooled then decoded (section 11)
cache = kvb_real.make_code_cache(model, capacity=8192, batch=8, pool=True)
```
