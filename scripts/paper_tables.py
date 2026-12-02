"""Write the paper's LaTeX tables from results/kvb/*.json.

    .venv/bin/python scripts/paper_tables.py      # -> paper/tables/*.tex

Reads JSON only (safe on a login node). Rerun when results land; missing results print as "pend.".
Tables need \\usepackage{booktabs,multirow}. Labels follow the terms in paper/OUTLINE.md.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kvb_report import load  # noqa: E402
from kvcluster.kvb import paired_ci  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "paper", "tables")
T = "t1.5e+07"
RATIOS = (8, 16, 32)
N_LAYERS = 28

RUNS = {
    "fsq16": {r: f"fsq_r{r}_{T}_s0" for r in RATIOS},
    "fsq4": {r: f"fsq_r{r}_L4_{T}_s0" for r in (16, 32)},
    "vq4": {r: f"vq_r{r}_ds4_{T}_s0" for r in RATIOS},
    "vq2": {8: f"vq_r8_ds2_{T}_s0"},
    "posthoc": {r: f"pq_r{r}_s0" for r in RATIOS},
    "tasq": {8: "tasq_g4b8_s0", 16: "tasq_g8b8_s0", 32: "tasq_g16b8_s0"},
}
PEND = r"\textit{pend.}"
NA = "--"


def bpb(runs, name, init=False):
    d = runs.get(name)
    if d is None:
        return None
    e = d.get("eval_init" if init else "eval")
    return e["c4"]["bpb"] if e else None


def ruler(rul, name):
    r = rul.get(name)
    return sum(r.values()) / len(r) if r else None


# --------------------------------------------------------------------------- Table 1

def setup_rows(runs):
    """(method, setting, ratio label, width, bits/dim, trainable params M, codebook MB)."""
    rows = []
    for r in RATIOS:
        group = []
        for key, method, setting in [("fsq16", "FSQ bottleneck", "16 levels"),
                                     ("fsq4", "FSQ bottleneck", "4 levels"),
                                     ("vq2", "VQ bottleneck", "pairs"),
                                     ("vq4", "VQ bottleneck", "groups of 4"),
                                     ("posthoc", "Post-hoc VQ", None),
                                     ("tasq", "TaSQ", None)]:
            name = RUNS[key].get(r)
            if name not in runs:
                continue
            m = runs[name]["meta"]
            sp = m["spec"]
            if key.startswith("fsq"):
                w, bpd, cb = sp["G"], f"{_log2(sp['L']):g}", 0.0
            elif key in ("vq2", "vq4", "posthoc"):
                w, bpd = sp["G"], f"{_log2(sp['C']) / sp['ds']:g}"
                cb = sp["m"] * sp["C"] * sp["ds"] * N_LAYERS * 2 / 1e6
                if key == "posthoc":
                    setting = f"sub-vectors of {sp['ds']}"
            else:  # TaSQ: K and V quantized directly, rate per element
                w = 2048
                bpd = f"{sp['k_bits']:.2f} / {sp['v_bits']:.2f}"
                cb = sp["codebook_bytes"] / 1e6
                setting = f"groups of {sp['g']}, {2 ** sp['bits']} codewords"
            params = m["n_params"] / 1e6 if key in ("fsq16", "fsq4", "vq2", "vq4") else 0.0
            ratio = f"{r}$\\times$" if key != "tasq" else f"{sp['ratio']:.1f}$\\times$"
            group.append((method, setting, ratio, w, bpd, params, cb))
        rows.append(group)
    return rows


def _log2(x):
    return x.bit_length() - 1


def table_setup(runs):
    L = [r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Method & Setting & Ratio & Latent width & Bits per dim. & Trainable params (M) & Codebooks (MB) \\",
         r"\midrule"]
    for i, group in enumerate(setup_rows(runs)):
        if i:
            L.append(r"\midrule")
        for method, setting, ratio, w, bpd, p, cb in group:
            L.append(f"{method} & {setting} & {ratio} & {w} & {bpd} & "
                     f"{p:.0f} & {cb:.1f} \\\\" if p else
                     f"{method} & {setting} & {ratio} & {w} & {bpd} & -- & {cb:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


# --------------------------------------------------------------------------- Table 2

def table_main(runs, rul):
    fp = (bpb(runs, "fp16"), ruler(rul, "fp16"))
    rows = [  # (group, label, {ratio: (bpb, ruler)}, dagger)
        ("Training-free", "Post-hoc VQ",
         {r: (bpb(runs, n), ruler(rul, n)) for r, n in RUNS["posthoc"].items()}),
        ("Training-free", "TaSQ$^\\ddagger$",
         {r: (bpb(runs, n), ruler(rul, n)) for r, n in RUNS["tasq"].items()}),
        ("Untrained bottleneck", "FSQ (16 levels)",
         {r: (bpb(runs, n, init=True), "na") for r, n in RUNS["fsq16"].items()}),
        ("Untrained bottleneck", "VQ (groups of 4)",
         {r: (bpb(runs, n, init=True), "na") for r, n in RUNS["vq4"].items()}),
        ("Trained bottleneck", "FSQ (16 levels)",
         {r: (bpb(runs, n), ruler(rul, n)) for r, n in RUNS["fsq16"].items()}),
        ("Trained bottleneck", "VQ (groups of 4)",
         {r: (bpb(runs, n), ruler(rul, n)) for r, n in RUNS["vq4"].items()}),
        ("Trained bottleneck", "VQ (pairs)$^\\dagger$",
         {r: (bpb(runs, n), ruler(rul, n)) for r, n in RUNS["vq2"].items()}),
    ]
    # best per column among compressed methods
    best = {}
    for r in RATIOS:
        b = [v[r][0] for _, _, v in rows if r in v and v[r][0] is not None]
        u = [v[r][1] for _, _, v in rows if r in v and isinstance(v[r][1], float)]
        best[r] = (min(b) if b else None, max(u) if u else None)

    def cell(x, is_best):
        if x == "na":
            return NA
        if x is None:
            return PEND
        s = f"{x:.3f}"
        return f"\\textbf{{{s}}}" if is_best else s

    hdr = " & ".join(f"\\multicolumn{{2}}{{c}}{{{r}$\\times$}}" for r in RATIOS)
    L = [r"\begin{tabular}{ll" + "rr" * len(RATIOS) + "}", r"\toprule",
         f" & & {hdr} \\\\",
         " ".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(RATIOS))),
         r" & Method & " + " & ".join(["BPB $\\downarrow$ & RULER $\\uparrow$"] * len(RATIOS)) + r" \\",
         r"\midrule",
         r"\multicolumn{2}{l}{16-bit model} & " +
         " & ".join([f"{fp[0]:.3f} & {fp[1]:.3f}"] * len(RATIOS)) + r" \\"]
    prev = None
    for group, label, vals in rows:
        show = group if group != prev else ""
        if group != prev:
            L.append(r"\midrule")
            prev = group
        cells = []
        for r in RATIOS:
            if r not in vals:
                cells += [NA, NA]
                continue
            b, u = vals[r]
            cells += [cell(b, b is not None and b == best[r][0]),
                      cell(u, isinstance(u, float) and u == best[r][1])]
        L.append(f"{show} & {label} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


# --------------------------------------------------------------------------- Table 3

def table_ablations(runs, rul):
    base = RUNS["fsq16"][16]
    rows = [
        ("FSQ at VQ's width (4 levels)", RUNS["fsq4"][16], base),
        ("VQ (groups of 4)", RUNS["vq4"][16], base),
        ("VQ, fixed codebook", f"vq_r16_ds4_frozen_{T}_s0", base),
        ("VQ (groups of 4), second seed", f"vq_r16_ds4_{T}_s1", f"fsq_r16_{T}_s1"),
    ]

    def ci(c):
        if c is None:
            return PEND
        return f"${c[0]:+.3f}$ {{\\scriptsize [${c[1]:+.3f}$, ${c[2]:+.3f}$]}}"

    L = [r"\begin{tabular}{lrr}", r"\toprule",
         r"Change from FSQ (16 levels), 16$\times$ & $\Delta$ BPB $\downarrow$ & $\Delta$ RULER $\uparrow$ \\",
         r"\midrule"]
    for label, a, b in rows:
        cb = cr = None
        if a in runs and b in runs:
            cb = paired_ci(runs[a]["eval"]["c4"]["win_bpb"], runs[b]["eval"]["c4"]["win_bpb"])
        if a in rul and b in rul:
            keys = sorted(rul[a])
            assert keys == sorted(rul[b]), f"RULER items differ: {a} vs {b}"
            cr = paired_ci([rul[a][k] for k in keys], [rul[b][k] for k in keys])
        L.append(f"{label} & {ci(cb)} & {ci(cr)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def main():
    runs, rul = load()
    os.makedirs(OUT, exist_ok=True)
    for name, body in [("setup", table_setup(runs)), ("main", table_main(runs, rul)),
                       ("ablations", table_ablations(runs, rul))]:
        path = os.path.join(OUT, f"{name}.tex")
        with open(path, "w") as f:
            f.write("% Generated by scripts/paper_tables.py. Don't edit by hand.\n" + body + "\n")
        print("wrote", os.path.relpath(path))


if __name__ == "__main__":
    main()
