"""The toy example in FAST_TPQ.md, computed. numpy only, runs in milliseconds on a CPU.

One layer, one attention head, keys and values with 2 numbers each. The latent has 4 numbers in 2 groups of 2,
and each group has a codebook of 4 codewords, so a token's code is 2 + 2 = 4 bits. Dense storage is 4 numbers
x 16 bits = 64 bits per token, so the ratio is 16x, like the real setting.

Three tokens are in the cache and a fourth is being generated. The script runs the step both ways:

  simulated  the cache holds decoded keys and values (what the repo's evals and the fast path do)
  real       the cache holds only the codes; keys and values are rebuilt from them (kvb_real.py)

and checks that the attention output is the same.
"""
import numpy as np

np.set_printoptions(precision=3, suppress=True)

CODEBOOK = np.array([[[1, 0], [0, 1], [-1, 0], [0, -1]],            # group 0: 4 codewords of 2 numbers
                     [[1, 1], [1, -1], [-1, 1], [-1, -1]]], float)   # group 1
DECODER = np.array([[1, 0, .5, 0],                                   # rows 0-1 make the key, rows 2-3 the value
                    [0, 1, 0, .5],
                    [.5, 0, -1, 0],
                    [0, .5, 0, 1]])
THETA = 1.0                                                          # RoPE: rotate the key by position * THETA radians
# encoder outputs (the latent u) of tokens 0-3; the encoder is the same in both paths, so start from here
U = np.array([[0.9, 0.2, 0.8, 1.1],
              [-0.1, 0.7, 0.9, -1.2],
              [-0.8, -0.3, -1.0, 0.6],
              [0.2, -0.9, 0.7, 0.8]])
QUERY = np.array([1.0, 0.5])                                         # token 3's query, before rotation


def search(u):
    """Nearest codeword per group. Returns the code (one index per group) and all the distances."""
    g = u.reshape(2, 2)
    d2 = ((g[:, None, :] - CODEBOOK) ** 2).sum(-1)                   # (group, codeword)
    return d2.argmin(1), d2


def rot(x, pos):
    c, s = np.cos(pos * THETA), np.sin(pos * THETA)
    return np.array([x[0] * c - x[1] * s, x[1] * c + x[0] * s])


def decode(code, pos):
    """code -> codewords -> decoder -> split -> normalise the key -> rotate the key by its position."""
    q = np.concatenate([CODEBOOK[0, code[0]], CODEBOOK[1, code[1]]])
    kv = DECODER @ q
    k, v = kv[:2], kv[2:]
    k = k / np.sqrt((k ** 2).mean())                                 # k_norm (RMSNorm, weight 1)
    return q, kv, rot(k, pos), v


def attend(keys, values):
    scores = keys @ rot(QUERY, 3) / np.sqrt(2)
    a = np.exp(scores - scores.max())
    a /= a.sum()
    return scores, a, a @ values


print("== search, token 0 ==")
code0, d2 = search(U[0])
for j in range(2):
    print(f"group {j}: u = {U[0].reshape(2, 2)[j]}, squared distance to codewords 0-3 = {d2[j]}, nearest = {code0[j]}")

print("\n== per token: code, codewords, decoder output, cached key, cached value ==")
codes = []
for t in range(4):
    code, _ = search(U[t])
    q, kv, k, v = decode(code, t)
    codes.append(code)
    print(f"token {t}: code {tuple(int(c) for c in code)}  bits {code[0]:02b} {code[1]:02b}  codewords {q}  "
          f"decoder {kv}  key {k}  value {v}")
codes = np.array(codes)

# ---- simulated: tokens 0-2 were decoded when they arrived and their keys and values were stored (as 16-bit floats)
sim_k = np.array([decode(codes[t], t)[2] for t in range(3)]).astype(np.float16)
sim_v = np.array([decode(codes[t], t)[3] for t in range(3)]).astype(np.float16)
_, _, k3, v3 = decode(codes[3], 3)
sim_k = np.vstack([sim_k, k3.astype(np.float16)])                    # append the new token's key and value
sim_v = np.vstack([sim_v, v3.astype(np.float16)])
s_sim, a_sim, out_sim = attend(sim_k.astype(float), sim_v.astype(float))

# ---- real: only the codes were stored; append the new code, then rebuild all four keys and values
real_store = codes.astype(np.uint8)                                  # (4 tokens, 2 groups), 2 bits used per entry
real_k = np.array([decode(real_store[t], t)[2] for t in range(4)]).astype(np.float16)
real_v = np.array([decode(real_store[t], t)[3] for t in range(4)]).astype(np.float16)
s_real, a_real, out_real = attend(real_k.astype(float), real_v.astype(float))

print("\n== the decode step for token 3 ==")
print("rotated query        ", rot(QUERY, 3))
print("scores               ", s_sim)
print("attention weights    ", a_sim)
print("output, simulated    ", out_sim)
print("output, real         ", out_real)
print("largest difference   ", np.abs(out_sim - out_real).max())

print("\n== what the cache holds after the step (4 tokens) ==")
print(f"simulated: {sim_k.size + sim_v.size} numbers x 16 bits = {(sim_k.nbytes + sim_v.nbytes) * 8} bits")
print(f"real     : {real_store.size} codes x 2 bits = {real_store.size * 2} bits")
print(f"ratio    : {(sim_k.nbytes + sim_v.nbytes) * 8 / (real_store.size * 2):.0f}x")
print("\n== work in the step ==")
print("simulated: 1 search + 1 decode (the new token only)")
print(f"real     : 1 search + {len(real_store)} lookups, decodes, normalisations and rotations (every cached token)")
