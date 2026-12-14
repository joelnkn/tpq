"""Speed and memory at 16x (paper Section 5.3): table and figure from the timing results (CPU, seconds).

    .venv/bin/python scripts/speed_tables.py     # -> results/tables/speed.tex, results/SPEED.md, results/figures/speed.{pdf,png}

Reads two runs of scripts/kvb_ttft_tpot.py on one NVIDIA L40S (the `speed` stage of slurm/kvb_submit.sh):
  results/kvb/speed/ttft_tpot_pool_l40s.json              uncompressed, and TaSQ / FSQ (16 levels) / TPQ with their
                                                          code caches read directly ("-pool": keys scored from the
                                                          codes, values averaged as latents and decoded once)
  results/kvb/speed/ttft_tpot_stage_fsq4_dot_tuned_l40s.json   FSQ with 4 levels (TPQ's latent width), same mode
TTFT = prompt in to first token; TPOT = mean time per further token over 32 steps; cache and peak in GB.
A missing file or cell prints as "--"; a cell the GPU can't hold prints as OOM.

Also the Sec. 5.2 check that the optimizations change only rounding (TPQ 16x through the reference path, the
kernel path and the streamed code cache), from results/kvb_struct/:
  stream_quality_<run>.json          scripts/kvb_stream_quality.py: teacher-forced loss on C4 / WikiText-2 / PG-19
  ruler_<run>_loop-{ref,fast,stream}.json   scripts/kvb_ruler.py --loop: RULER@8k through each path
<run> is vq_r16_ds4_t1.5e+07_s0 (what the `speed` stage writes), else Surya's original _repro run.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import palette as P  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SPEED = os.path.join(ROOT, "results", "kvb", "speed")
POOL = "ttft_tpot_pool_l40s"
FSQ4 = "ttft_tpot_stage_fsq4_dot_tuned_l40s"
# (label, file, method, color, marker, linestyle)
METHODS = [
    ("Uncompressed", POOL, "fp16", P.INK, "o", ":"),
    ("TaSQ", POOL, "tasq-pool", P.POSTHOC_PQ, "^", "-"),
    ("FSQ (16 levels)", POOL, "fsq-pool", P.FSQ, "s", "-"),
    ("FSQ (4 levels)", FSQ4, "fsq-pool", P.FSQ, "s", "--"),
    ("TPQ", POOL, "tpq-pool", P.TPQ, "o", "-"),
]
CELLS = [(2048, 32), (8192, 32), (32768, 16)]
STRUCT = os.path.join(ROOT, "results", "kvb_struct")
CHECK_RUNS = ["vq_r16_ds4_t1.5e+07_s0", "vq_r16_ds4_t1.5e+07_s0_repro"]
PATHS = [("ref", "reference (no optimizations)"), ("fast", "kernel coding path"), ("stream", "streamed code cache (all five)")]


def load(name):
    p = os.path.join(SPEED, name + ".json")
    if not os.path.exists(p):
        print(f"missing {p}")
        return {}
    return {(c["method"], c["context"], c["batch"]): c for c in json.load(open(p))["cells"]}


def cell(files, f, method, ctx, b, key, scale=1.0, nd=1):
    c = files[f].get((method, ctx, b))
    if c is None:
        return "--"
    if c.get(key) is None:
        return "OOM" if "skipped" in c.get("error", "") or "out of memory" in c.get("error", "").lower() else "--"
    return f"{c[key] * scale:.{nd}f}"


def rows(files):
    out = []
    for label, f, m, *_ in METHODS:
        r = [label]
        r += [cell(files, f, m, ctx, b, "ttft_ms", 1e-3, 2) for ctx, b in CELLS]
        r += [cell(files, f, m, ctx, b, "tpot_ms") for ctx, b in CELLS]
        r += [cell(files, f, m, 8192, 32, "cache_gb")]
        r += [cell(files, f, m, ctx, b, "peak_mem_gb") for ctx, b in CELLS[1:]]
        out.append(r)
    return out


def cell_name(ctx, b):
    return f"{ctx // 1024}k×{b}"


def check_lines():
    """Markdown for the rounding-only check, or a note that its results are missing."""
    run = next((r for r in CHECK_RUNS if os.path.exists(os.path.join(STRUCT, f"stream_quality_{r}.json"))), None)
    out = ["", "## The optimizations change only rounding (TPQ 16×)", ""]
    if run is None:
        return out + ["Results missing: run the `speed` stage."]
    sets = json.load(open(os.path.join(STRUCT, f"stream_quality_{run}.json")))["sets"]
    out += [f"Teacher-forced loss on the last tokens of each window (nats/token), from `stream_quality_{run}.json`. "
            "Differences are paired, with 95% intervals.", "",
            "| Set | Reference | Streamed | Streamed − reference | Kernel − reference |", "|---|---|---|---|---|"]
    worst = 0.0
    for name, v in sets.items():
        pr = v["paired_nll_per_token"]
        f = lambda d: f"{d['diff']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
        out.append(f"| {name} | {v['ref']['nll']:.4f} | {v['stream']['nll']:.4f} | {f(pr['stream-ref'])} | {f(pr['fast-ref'])} |")
        worst = max(worst, abs(pr["stream-ref"]["diff"]))
    ruler = {}
    for mode, _ in PATHS:
        p = os.path.join(STRUCT, f"ruler_{run}_loop-{mode}.json")
        if os.path.exists(p):
            r = json.load(open(p))["results"]
            v = [t["8192,none"] for t in r.values() if isinstance(t, dict) and isinstance(t.get("8192,none"), (int, float))
                 and t["8192,none"] >= 0]
            ruler[mode] = sum(v) / len(v)
    out += ["", f"Largest loss change, streamed against reference: {worst:.4f} nats/token.", ""]
    if ruler:
        out += ["RULER@8k through the script's own greedy loop (comparable across paths, not with the main table):", "",
                "| Path | RULER@8k |", "|---|---|"]
        out += [f"| {label} | {ruler[m]:.4f} |" for m, label in PATHS if m in ruler]
        if "ref" in ruler and "stream" in ruler:
            out += ["", f"Streamed − reference: {ruler['stream'] - ruler['ref']:+.4f}."]
    return out


def write_md(rs):
    head = (["Method"] + [f"TTFT (s) {cell_name(*c)}" for c in CELLS] + [f"TPOT (ms) {cell_name(*c)}" for c in CELLS]
            + ["Cache (GB) 8k×32"] + [f"Peak (GB) {cell_name(*c)}" for c in CELLS[1:]])
    lines = ["# Speed and memory at 16×", "",
             "Generated by `scripts/speed_tables.py` from `results/kvb/speed/` (one NVIDIA L40S, bfloat16); "
             "don't edit by hand. Cells are context length × batch size. OOM: the uncompressed cache doesn't fit.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r) + " |" for r in rs]
    lines += check_lines()
    path = os.path.join(ROOT, "results", "SPEED.md")
    open(path, "w").write("\n".join(lines) + "\n")
    print("wrote", os.path.relpath(path, ROOT))


def write_tex(rs):
    sub = " & ".join(f"{c // 1024}k$\\times${b}" for c, b in CELLS)
    body = [r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
            r"& \multicolumn{3}{c}{TTFT (s) $\downarrow$} & \multicolumn{3}{c}{TPOT (ms) $\downarrow$} & Cache $\downarrow$"
            r" & \multicolumn{2}{c}{Peak $\downarrow$} \\",
            r"\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-8} \cmidrule(l){9-10}",
            f"Method & {sub} & {sub} & 8k$\\times$32 & 8k$\\times$32 & 32k$\\times$16 \\\\", r"\midrule"]
    for i, r in enumerate(rs):
        body.append(" & ".join(r) + r" \\")
        if i == 0:
            body.append(r"\midrule")
    body += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.join(ROOT, "results", "tables"), exist_ok=True)
    path = os.path.join(ROOT, "results", "tables", "speed.tex")
    open(path, "w").write("% Generated by scripts/speed_tables.py. Don't edit by hand.\n" + "\n".join(body) + "\n")
    print("wrote", os.path.relpath(path, ROOT))


def plot(files):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    panels = [(axes[0], "(a) Context of 8,192 tokens", "Batch size", [(8192, b) for b in (1, 8, 16, 32)], 1),
              (axes[1], "(b) Batch of 8 sequences", "Context length (tokens)", [(c, 8) for c in (2048, 8192, 32768)], 0)]
    for ax, title, xlabel, pts, xi in panels:
        for label, f, m, color, marker, ls in METHODS:
            xs, ys = [], []
            for ctx, b in pts:
                c = files[f].get((m, ctx, b))
                if c and c.get("tpot_ms") is not None:
                    xs.append((ctx, b)[xi]), ys.append(c["tpot_ms"])
            if xs:
                ax.plot(xs, ys, color=color, marker=marker, linestyle=ls, label=label,
                        mfc="white" if label == "FSQ (4 levels)" else color, lw=2 if label == "TPQ" else 1.4)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([p[xi] for p in pts], [f"{p[xi]:,}" for p in pts])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xlabel)
        ax.grid(True, which="major", color=P.GRID)
    axes[0].set_ylabel("Time per output token (ms)")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    out = os.path.join(ROOT, "results", "figures", "speed")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=200)
    print("wrote results/figures/speed.{pdf,png}")


def main():
    files = {POOL: load(POOL), FSQ4: load(FSQ4)}
    rs = rows(files)
    write_md(rs)
    write_tex(rs)
    plot(files)


if __name__ == "__main__":
    main()
