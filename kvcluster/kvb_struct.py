"""A key decoder that commutes with RoPE (FAST_TPQ.md section 10), for the TPQ bottleneck.

The free decoder builds every key number from all G latents, so rebuilding a key costs n_k * G multiply-adds per
token and nothing about it can be shared between positions. Here the latents are split into D/2 *bands*, one per
RoPE frequency, and the key numbers of frequency f (two per KV head: positions f and f + D/2 of each head) are
built only from band f's latents:

  band     keys of frequency f in all H heads are any linear map of band f's G / (D/2) latents
  commute  the same, and the map is complex-linear when the pair (key f, key f + D/2) and consecutive latent
           pairs are read as complex numbers. Then rotating a key by its position equals rotating its band's
           latents by the same angle: R_p A = A R'_p.

Either way a key costs 2 * H * G / (D/2) multiply-adds per frequency instead of n_k * G in all (64x fewer for
Qwen3-0.6B at 16x), and the value half of the decoder stays free.

Training uses a dense decoder weight whose key rows are projected onto the structure in every forward pass.
`bake` writes the projected weight back, so the saved checkpoint is an ordinary bottleneck state whose key rows
happen to be sparse: every existing eval and cache path loads it unchanged.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import kvb

MODES = ("band", "commute")


def geometry(n_k: int, G: int, H: int, D: int) -> dict:
    half = D // 2
    assert n_k == H * D and G % half == 0, f"G={G} does not split into {half} frequency bands"
    nb = G // half                                   # latents per band
    assert nb % 2 == 0, "a band needs an even number of latents (complex pairs)"
    return dict(H=H, D=D, half=half, nb=nb)


def key_index(geo: dict) -> torch.Tensor:
    """(half, 2H): the key numbers of each frequency: first the H 'real' parts (d = f), then the H 'imaginary'
    parts (d = f + D/2), head by head."""
    H, D, half = geo["H"], geo["D"], geo["half"]
    f = torch.arange(half)[:, None]
    h = torch.arange(H)[None, :]
    return torch.cat([h * D + f, h * D + half + f], 1)


def band_mask(n_k: int, G: int, geo: dict) -> torch.Tensor:
    """(n_k, G) bool: key number i may read latent l iff they belong to the same frequency."""
    kband = (torch.arange(n_k) % geo["D"]) % geo["half"]
    lband = torch.arange(G) // geo["nb"]
    return kband[:, None] == lband[None, :]


def project(wk: torch.Tensor, geo: dict, mode: str) -> torch.Tensor:
    """Key rows of the decoder weight (n_k, G) -> the nearest weight with the structure (differentiable)."""
    H, half, nb = geo["H"], geo["half"], geo["nb"]
    w = wk.view(H, 2, half, half, nb)                                    # [head, part, key freq, latent band, slot]
    d = torch.diagonal(w, dim1=2, dim2=3)                                # (H, 2, nb, half): same-frequency blocks
    if mode == "commute":
        d = d.reshape(H, 2, nb // 2, 2, half)                            # [head, part, complex latent, re/im, f]
        a = 0.5 * (d[:, 0, :, 0] + d[:, 1, :, 1])                        # key = (a + ib) * latent
        b = 0.5 * (d[:, 1, :, 0] - d[:, 0, :, 1])
        d = torch.stack([torch.stack([a, -b], 2), torch.stack([b, a], 2)], 1).reshape(H, 2, nb, half)
    return torch.diag_embed(d, dim1=2, dim2=3).reshape(wk.shape)         # zeros off the diagonal blocks


class StructKVBottleneck(kvb.KVBottleneck):
    def __init__(self, hidden, n_k, n_v, quant, H: int, D: int, mode: str):
        super().__init__(hidden, n_k, n_v, quant)
        assert mode in MODES
        self.mode, self.geo = mode, geometry(n_k, quant.G, H, D)

    def dec_weight(self):
        w = self.dec.weight
        return torch.cat([project(w[:self.n_k], self.geo, self.mode), w[self.n_k:]])

    def forward(self, x):
        if self._x is x:
            kv = self._kv
            self._x = self._kv = None
            return kv
        with torch.autocast(device_type=x.device.type, enabled=False):
            kv = F.linear(self.quant(self.enc(x.float())), self.dec_weight(), self.dec.bias)
        kv = kv.to(x.dtype)
        self._x, self._kv = x, kv
        return kv

    @torch.no_grad()
    def bake(self):
        self.dec.weight[:self.n_k].copy_(project(self.dec.weight[:self.n_k], self.geo, self.mode))


def _lin(x, lin):
    return F.linear(x, lin.weight.float(), None if lin.bias is None else lin.bias.float())


@torch.no_grad()
def init_struct(bn: StructKVBottleneck, x: torch.Tensor, k_orig, v_orig, n_per_update: int, ridge: float = 1.0,
                seed: int = 0):
    """Closed-form init, the structured counterpart of kvb.init_bottleneck.

    Encoder: band f's latents are a rotation of the model's own frequency-f keys (their principal axes; complex
    principal axes for `commute`), so before quantization every key is exactly a function of its own band. The
    axes are dealt round-robin to the band's codebook groups, strongest first, so the groups carry similar
    variance, and each group is scaled to unit RMS per latent.
    Codebooks: k-means, as before. Decoder: ridge regression onto the original [k; v], keys with the structure.
    Returns the relative reconstruction error of [k; v]."""
    dev = bn.enc.weight.device
    geo, mode, n_k = bn.geo, bn.mode, bn.n_k
    H, half, nb = geo["H"], geo["half"], geo["nb"]
    # FSQ quantizes every latent on its own: a "group" is one latent (band) or one complex pair (commute, so the
    # two halves of a complex latent share a scale and the encoder stays complex-linear at init)
    ds = getattr(bn.quant, "ds", None) or (1 if mode == "band" else 2)
    assert nb % ds == 0 and (mode == "band" or ds % 2 == 0), "codebook groups must not straddle bands or pairs"
    x = x.to(dev).float()
    n = x.shape[0]
    Wk = k_orig.weight.float()                                           # (n_k, hidden)
    bk = k_orig.bias.float() if k_orig.bias is not None else torch.zeros(n_k, device=dev)
    yk = x @ Wk.T + bk
    kidx = key_index(geo).to(dev)                                        # (half, 2H)
    assert nb <= 2 * H, "more latents per band than key numbers in it: the band's keys cannot fill them"
    yb = yk[:, kidx]                                                     # (n, half, 2H)
    mu = yb.mean(0)                                                      # (half, 2H)
    yc = yb - mu
    if mode == "band":
        cov = torch.einsum("nfi,nfj->fij", yc, yc) / n
        evals, evecs = torch.linalg.eigh(cov)                            # ascending
        T = evecs.flip(-1)[..., :nb].transpose(1, 2)                     # (half, nb, 2H): strongest axes first
        n_axes, per_axis = nb, 1
    else:
        c = torch.complex(yc[..., :H], yc[..., H:])                      # (n, half, H)
        cov = torch.einsum("nfi,nfj->fij", c, c.conj()) / n              # E[c c^H]
        evals, evecs = torch.linalg.eigh(cov)
        U = evecs.flip(-1)[..., :nb // 2]                                # (half, H, nb/2) complex
        Tc = U.conj().transpose(1, 2)                                    # w = Tc c
        # real form: [Re w; Im w] = [[Re T, -Im T], [Im T, Re T]] [Re c; Im c], rows interleaved as (re, im) pairs
        top = torch.cat([Tc.real, -Tc.imag], 2)
        bot = torch.cat([Tc.imag, Tc.real], 2)
        T = torch.stack([top, bot], 2).reshape(half, nb, 2 * H)
        n_axes, per_axis = nb // 2, 2
    # deal the axes (strongest first) round-robin to the band's codebook groups
    groups, axes_per_group = nb // ds, ds // per_axis
    order = torch.arange(n_axes).view(axes_per_group, groups).T.reshape(-1)          # group g: axes g, g+groups, ...
    rows = (order[:, None] * per_axis + torch.arange(per_axis)[None, :]).reshape(-1).to(dev)
    T = T[:, rows]                                                       # (half, nb, 2H)
    u = torch.einsum("fij,nfj->nfi", T, yc)                              # (n, half, nb)
    scale = u.reshape(n, half, groups, ds).pow(2).mean((0, 3)).clamp_min(1e-12).rsqrt() * bn.quant.init_std
    scale = scale.repeat_interleave(ds, 1)                               # (half, nb)
    T = T * scale[..., None]
    We = torch.einsum("fij,fjh->fih", T, Wk[kidx])                       # (half, nb, hidden)
    be = torch.einsum("fij,fj->fi", T, bk[kidx] - mu)
    bn.enc.weight.copy_(We.reshape(half * nb, -1))
    bn.enc.bias.copy_(be.reshape(-1))
    u = x @ bn.enc.weight.T + bn.enc.bias
    if isinstance(bn.quant, kvb.ProductVQ):
        bn.quant.init_from(u, n_per_update=n_per_update, seed=seed)
    was = bn.quant.training
    bn.quant.eval()
    z = bn.quant(u)
    bn.quant.train(was)

    # decoder, values: free ridge regression, as in the free bottleneck
    yv = _lin(x, v_orig)
    z1 = torch.cat([z, torch.ones(n, 1, device=dev)], 1)
    A = z1.T @ z1 + ridge * torch.eye(z1.shape[1], device=dev)
    Dv = torch.linalg.solve(A, z1.T @ yv)
    bn.dec.weight[n_k:].copy_(Dv[:-1].T)
    bn.dec.bias[n_k:].copy_(Dv[-1])
    # decoder, keys: one small ridge regression per band
    zb = z.view(n, half, nb)
    wk = torch.zeros(n_k, bn.quant.G, device=dev)
    bias_k = torch.zeros(n_k, device=dev)
    lcol = (torch.arange(half, device=dev)[:, None] * nb + torch.arange(nb, device=dev)[None, :])   # (half, nb)
    if mode == "band":
        zb1 = torch.cat([zb, torch.ones(n, half, 1, device=dev)], 2)
        Ab = torch.einsum("nfi,nfj->fij", zb1, zb1) + ridge * torch.eye(nb + 1, device=dev)
        Db = torch.linalg.solve(Ab, torch.einsum("nfi,nfj->fij", zb1, yb))           # (half, nb+1, 2H)
        wk[kidx[:, :, None], lcol[:, None, :]] = Db[:, :-1].transpose(1, 2)
        bias_k[kidx] = Db[:, -1]
    else:
        wq = torch.complex(zb[..., 0::2], zb[..., 1::2])                 # (n, half, nb/2)
        wq1 = torch.cat([wq, torch.ones(n, half, 1, device=dev, dtype=wq.dtype)], 2)
        Ab = torch.einsum("nfi,nfj->fij", wq1.conj(), wq1) + ridge * torch.eye(nb // 2 + 1, device=dev)
        yc_full = torch.complex(yb[..., :H], yb[..., H:])
        Db = torch.linalg.solve(Ab, torch.einsum("nfi,nfj->fij", wq1.conj(), yc_full))    # (half, nb/2+1, H)
        Ac = Db[:, :-1].transpose(1, 2)                                  # (half, H, nb/2): key = sum_j Ac * latent
        blk = torch.zeros(half, 2 * H, nb, device=dev)
        blk[:, :H, 0::2], blk[:, :H, 1::2] = Ac.real, -Ac.imag
        blk[:, H:, 0::2], blk[:, H:, 1::2] = Ac.imag, Ac.real
        wk[kidx[:, :, None], lcol[:, None, :]] = blk
        bias_k[kidx] = torch.cat([Db[:, -1].real, Db[:, -1].imag], 1)
    bn.dec.weight[:n_k].copy_(wk)
    bn.dec.bias[:n_k].copy_(bias_k)
    assert torch.allclose(project(wk, geo, mode), wk, atol=1e-5), "key decoder init is off the structure"
    y = torch.cat([yk, yv], 1)
    pred = F.linear(z, bn.dec_weight(), bn.dec.bias)
    return ((pred - y).pow(2).sum() / y.pow(2).sum()).item()


def install(model, spec: dict, mode: str, calib: dict | None = None, n_per_update: int = 4096, beta: float = 0.25,
            seed: int = 0, verbose: bool = True):
    """kvb.install with the structured key decoder. `spec` is a VQ or FSQ spec; spec['key_dec'] records the mode."""
    assert spec["quant"] in ("vq", "fsq"), "the structured key decoder is implemented for the TPQ and FSQ bottlenecks"
    for p in model.parameters():
        p.requires_grad_(False)
    dm = kvb.dims(model)
    dev = next(model.parameters()).device
    bns, errs = [], []
    for li, attn in enumerate(kvb._attn_layers(model)):
        k_orig, v_orig = attn.k_proj, attn.v_proj
        if isinstance(k_orig, kvb._Proj):
            raise RuntimeError("bottleneck already installed")
        bn = StructKVBottleneck(dm["hidden"], k_orig.out_features, v_orig.out_features, kvb.make_quant(spec, beta),
                                dm["n_kv"], dm["d"], mode).to(dev)
        if calib is not None:
            errs.append(init_struct(bn, calib[li], k_orig, v_orig, n_per_update, seed=seed + li))
        bn.train(model.training)
        attn.kv_bottleneck = bn
        attn.k_proj = kvb._Proj(bn, k_orig, "k")
        attn.v_proj = kvb._Proj(bn, v_orig, "v")
        bns.append(bn)
    for bn in bns:
        for p in bn.parameters():
            p.requires_grad_(True)
    if verbose and errs:
        print(f"[kvb] structured ({mode}) init rel. [k;v] error per layer: mean {sum(errs) / len(errs):.3f}, "
              f"min {min(errs):.3f}, max {max(errs):.3f}", flush=True)
    return bns, errs


def is_structured(wk: torch.Tensor, geo: dict, mode: str = "band", tol: float = 1e-6) -> bool:
    """True if a loaded key decoder weight (n_k, G) has the structure (so the cheap key path may be used)."""
    return bool((wk.float() - project(wk.float(), geo, mode)).abs().max() <= tol * wk.float().abs().max())
