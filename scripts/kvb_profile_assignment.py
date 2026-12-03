"""Experimental CUDA assignment kernel for profiling the 8x, ds=2 VQ path."""

from functools import partial
from time import perf_counter
from types import MethodType

import torch
import triton
import triton.language as tl


@triton.jit
def assign_ds2(X, Codebook, Out, tokens: tl.constexpr, x_group: tl.constexpr,
               x_token: tl.constexpr, x_dim: tl.constexpr, block_tokens: tl.constexpr):
    group = tl.program_id(0)
    token = tl.program_id(1) * block_tokens + tl.arange(0, block_tokens)
    entry = tl.arange(0, 256)
    x_offset = group * x_group + token * x_token
    x0 = tl.load(X + x_offset, token < tokens, other=0.0)
    x1 = tl.load(X + x_offset + x_dim, token < tokens, other=0.0)
    cb_offset = (group * 256 + entry) * 2
    c0 = tl.load(Codebook + cb_offset)
    c1 = tl.load(Codebook + cb_offset + 1)
    norm2 = c0 * c0 + c1 * c1
    dot = x0[:, None] * c0[None, :] + x1[:, None] * c1[None, :]
    idx = tl.argmin(norm2[None, :] - 2.0 * dot, axis=1, tie_break_left=True)
    tl.store(Out + group * tokens + token, idx, token < tokens)


def fused_assign(quant, x, *, tile=8):
    groups, tokens, _ = x.shape
    indices = torch.empty((groups, tokens), dtype=torch.long, device=x.device)
    block_tokens = 1 if tokens == 1 else tile
    assign_ds2[(groups, triton.cdiv(tokens, block_tokens))](
        x, quant.codebook, indices, tokens, *x.stride(), block_tokens,
        num_warps=4, enable_fp_fusion=False,
    )
    return indices


@triton.jit
def assign_grid_ds2(X, Codebook, Table, Bounds, Out, rows: tl.constexpr, tokens: tl.constexpr,
                    x_group: tl.constexpr, x_token: tl.constexpr, x_dim: tl.constexpr,
                    bins: tl.constexpr, candidates: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0) * block + tl.arange(0, block)
    valid = row < rows
    group, token = row // tokens, row % tokens
    offset = group * x_group + token * x_token
    x0 = tl.load(X + offset, valid, other=0.0)
    x1 = tl.load(X + offset + x_dim, valid, other=0.0)
    low0 = tl.load(Bounds + group * 4, valid, other=0.0)
    low1 = tl.load(Bounds + group * 4 + 1, valid, other=0.0)
    scale0 = tl.load(Bounds + group * 4 + 2, valid, other=1.0)
    scale1 = tl.load(Bounds + group * 4 + 3, valid, other=1.0)
    cell0 = tl.minimum(tl.maximum(tl.floor((x0 - low0) * scale0).to(tl.int32), 0), bins - 1)
    cell1 = tl.minimum(tl.maximum(tl.floor((x1 - low1) * scale1).to(tl.int32), 0), bins - 1)
    cell = (group * bins + cell0) * bins + cell1
    if candidates == 1:
        idx = tl.load(Table + cell, valid, other=0)
    else:
        candidate = tl.arange(0, candidates)
        ids = tl.load(Table + cell[:, None] * candidates + candidate[None, :], valid[:, None], other=0)
        cb = (group[:, None] * 256 + ids.to(tl.int32)) * 2
        c0 = tl.load(Codebook + cb, valid[:, None], other=0.0)
        c1 = tl.load(Codebook + cb + 1, valid[:, None], other=0.0)
        norm2 = c0 * c0 + c1 * c1
        dot = x0[:, None] * c0 + x1[:, None] * c1
        scores = norm2 - 2.0 * dot
        best = tl.min(scores, axis=1)
        idx = tl.min(tl.where(scores == best[:, None], ids.to(tl.int32), 256), axis=1)
    tl.store(Out + row, idx, valid)


def build_grid(codebook, bins, candidates):
    """Store the closest codewords to each cell center. Bounds follow the codebook."""
    low = codebook.amin(dim=1)
    span = (codebook.amax(dim=1) - low).clamp_min(1e-6)
    bounds = torch.cat((low, bins / span), dim=-1).contiguous()
    centers = (torch.arange(bins, device=codebook.device, dtype=codebook.dtype) + 0.5) / bins
    grid = torch.cartesian_prod(centers, centers)
    ids = []
    for cb, origin, width in zip(codebook.split(32), low.split(32), span.split(32)):
        points = origin[:, None, :] + width[:, None, :] * grid
        scores = cb.square().sum(-1)[:, None, :] - 2 * (points @ cb.transpose(1, 2))
        entries = scores.argmin(-1, keepdim=True) if candidates == 1 else scores.topk(
            candidates, dim=-1, largest=False, sorted=False
        ).indices
        ids.append(entries.to(torch.uint8))
    return torch.cat(ids), bounds


def grid_assign(quant, x, *, table, bounds, bins, candidates):
    groups, tokens, _ = x.shape
    indices = torch.empty((groups, tokens), dtype=torch.long, device=x.device)
    rows = groups * tokens
    assign_grid_ds2[(triton.cdiv(rows, 128),)](
        x, quant.codebook, table, bounds, indices, rows, tokens, *x.stride(),
        bins, candidates, 128, num_warps=4, enable_fp_fusion=False,
    )
    return indices


def assignment_error(quant, x, reference, candidate, counts):
    counts["entries"] += reference.numel()
    counts["mismatches"] += (reference != candidate).sum().item()
    for label, idx in (("reference_sse", reference), ("candidate_sse", candidate)):
        q = torch.gather(quant.codebook, 1, idx.unsqueeze(-1).expand(-1, -1, 2))
        counts[label] = counts.get(label, 0.0) + (x - q).square().sum().item()


def install_profile_assignment(bottlenecks, tile=8, bins=None, candidates=4):
    """Measure assignment parity on fixed random inputs before swapping the kernel."""
    counts = {"entries": 0, "mismatches": 0}
    assignments = []
    torch.cuda.synchronize()
    start = perf_counter()
    for bn in bottlenecks:
        quant = bn.quant
        if quant.ds != 2 or quant.C != 256 or quant.codebook.dtype != torch.float32:
            raise ValueError("Experimental assignment requires fp32, ds=2 and C=256")
        if bins is None:
            assignments.append(partial(fused_assign, tile=tile))
        else:
            table, bounds = build_grid(quant.codebook, bins, candidates)
            assignments.append(partial(grid_assign, table=table, bounds=bounds, bins=bins, candidates=candidates))
            counts["table_bytes"] = counts.get("table_bytes", 0) + table.numel() + bounds.numel() * bounds.element_size()
    torch.cuda.synchronize()
    if bins is not None:
        counts["table_build_ms"] = 1000 * (perf_counter() - start)

    rng = torch.Generator(device="cuda").manual_seed(1729)
    for bn, assign in zip(bottlenecks, assignments):
        quant = bn.quant
        for tokens in (1, 257):
            x = quant._split(torch.randn((tokens, quant.G), device="cuda", generator=rng))
            reference = quant._assign(x)
            assignment_error(quant, x, reference, assign(quant, x), counts)
        quant._assign = MethodType(assign, quant)
    return counts


def measure_activation_assignments(bottlenecks, prefill):
    """Compare on one model forward while propagating exact assignments through all layers."""
    counts = {"entries": 0, "mismatches": 0}
    original = [bn.quant._assign for bn in bottlenecks]

    def checked(quant, candidate, x):
        reference = fused_assign(quant, x)
        assignment_error(quant, x, reference, candidate(x), counts)
        return reference

    try:
        for bn, candidate in zip(bottlenecks, original):
            bn.quant._assign = partial(checked, bn.quant, candidate)
        prefill()
    finally:
        for bn, candidate in zip(bottlenecks, original):
            bn.quant._assign = candidate
    return counts
