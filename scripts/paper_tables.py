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

HIDDEN = 1024  # width of the layer input the bottleneck encodes
RUNS = {
    "fsq16": {r: f"fsq_r{r}_{T}_s0" for r in RATIOS},
    "fsq4": {r: f"fsq_r{r}_L4_{T}_s0" for r in (16, 32)},
    "vq4": {r: f"vq_r{r}_ds4_{T}_s0" for r in RATIOS},
    "vq2": {8: f"vq_r8_ds2_{T}_s0"},
    # TPQ as reported: the group size whose latent matches the layer input (F2), see CONFIG_NOTE
    "tpq": {8: f"vq_r8_ds2_{T}_s0", 16: f"vq_r16_ds4_{T}_s0", 32: f"vq_r32_ds4_{T}_s0"},
    "posthoc": {r: f"pq_r{r}_s0" for r in RATIOS},
    "tasq": {8: "tasq_g4b8_s0", 16: "tasq_g8b8_s0", 32: "tasq_g16b8_s0"},
}
CONFIG_NOTE = (
    "TPQ's group size was chosen from ablations (F2, Table ablations): the latent should not be wider than the "
    f"layer input ({HIDDEN}). At 256 codewords per group, that means pairs at 8× and groups of 4 at 16× (both "
    "latent 1024) and 32× (latent 512). The pre-registered setting was groups of 4 everywhere; at 8× that gives "
    "a 2048-wide latent and loses to pairs (ablation table). Groups of 8 at 32× would also give latent 1024 but "
    "was not trained.")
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


# --------------------------------------------------------------------------- shared rendering
# Tables are built once as rows of plain cells, then rendered to LaTeX (paper/tables/*.tex) and to
# markdown (paper/TABLES.md). A cell is a str, or a (value, bold) pair for numbers.

def _tex(x):
    return (x.replace("×", "$\\times$").replace("≥", "$\\geq$").replace("Δ", "$\\Delta$")
            .replace("↓", "$\\downarrow$").replace("↑", "$\\uparrow$").replace("†", "$^\\dagger$")
            .replace("‡", "$^\\ddagger$").replace("%", "\\%"))


def _cell(c, fmt):
    if isinstance(c, tuple) and c[0] == "ci":
        _, m, lo, hi = c
        if fmt == "tex":
            return f"${m:+.3f}$ {{\\scriptsize [${lo:+.3f}$, ${hi:+.3f}$]}}"
        return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    if isinstance(c, tuple):
        s, bold = c
        if bold:
            return f"\\textbf{{{s}}}" if fmt == "tex" else f"**{s}**"
        return s
    if c == PEND:
        return c if fmt == "tex" else "pend."
    return _tex(c) if fmt == "tex" else c


def render(header, groups, fmt, align, header_tex=None):
    """header: list of cells; groups: list of (title or None, rows)."""
    if fmt == "tex":
        L = [r"\begin{tabular}{" + align + "}", r"\toprule"]
        L += header_tex or [" & ".join(_tex(h) for h in header) + r" \\"]
        for title, rows in groups:
            L.append(r"\midrule")
            if title:
                L.append(f"\\multicolumn{{{len(header)}}}{{l}}{{\\textit{{{_tex(title)}}}}} \\\\")
            L += [" & ".join(_cell(c, fmt) for c in r) + r" \\" for r in rows]
        L += [r"\bottomrule", r"\end{tabular}"]
        return "\n".join(L)
    L = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for title, rows in groups:
        if title:
            L.append(f"| *{title}* |" + " |" * (len(header) - 1))
        L += ["| " + " | ".join(_cell(c, fmt) for c in r) + " |" for r in rows]
    return "\n".join(L)


def _log2(x):
    return x.bit_length() - 1


# --------------------------------------------------------------------------- Table 1: configurations

def table_setup(runs):
    """One row per method and ratio, at the configuration reported in the main table."""
    header = ["Method", "Ratio", "Setting", "Latent width", "Bits per number", "Trainable params (M)",
              "Codebooks (MB)"]
    groups = []
    for r in RATIOS:
        rows = []
        for key, method in [("fsq16", "FSQ"), ("tpq", "TPQ"), ("posthoc", "Post-hoc PQ"), ("tasq", "TaSQ")]:
            name = RUNS[key].get(r)
            if name not in runs:
                continue
            m = runs[name]["meta"]
            sp = m["spec"]
            if key == "fsq16":
                setting, w, bpn, cb = f"{sp['L']} levels", sp["G"], f"{_log2(sp['L']):g}", "--"
            elif key in ("tpq", "posthoc"):
                setting = ("pairs" if sp["ds"] == 2 else f"groups of {sp['ds']}") + f", {sp['C']} codewords"
                w, bpn = sp["G"], f"{_log2(sp['C']) / sp['ds']:g}"
                cb = f"{sp['m'] * sp['C'] * sp['ds'] * N_LAYERS * 2 / 1e6:.1f}"
                if key == "posthoc":
                    w = f"{sp['G']} (K and V)"
            else:  # TaSQ quantizes K and V directly
                setting = f"groups of {sp['g']}, {2 ** sp['bits']} codewords"
                w, bpn = "2048 (K and V)", f"{sp['k_bits']:.2f} / {sp['v_bits']:.2f}"
                cb = f"{sp['codebook_bytes'] / 1e6:.1f}"
            params = f"{m['n_params'] / 1e6:.0f}" if key in ("fsq16", "tpq") else "--"
            ratio = f"{r}×" if key != "tasq" else f"{sp['ratio']:.1f}×"
            rows.append([method, ratio, setting, str(w), bpn, params, cb])
        groups.append((None, rows))
    return header, groups, "lllrrrr"


# --------------------------------------------------------------------------- Table 2: main results

def table_main(runs, rul):
    fp = (bpb(runs, "fp16"), ruler(rul, "fp16"))
    spec = [  # (group, label, {ratio: (bpb, ruler)})
        ("Training-free", "Post-hoc PQ", {r: (bpb(runs, n), ruler(rul, n)) for r, n in RUNS["posthoc"].items()}),
        ("Training-free", "TaSQ‡", {r: (bpb(runs, n), ruler(rul, n)) for r, n in RUNS["tasq"].items()}),
        ("At initialization", "FSQ", {r: (bpb(runs, n, init=True), "na") for r, n in RUNS["fsq16"].items()}),
        ("At initialization", "TPQ", {r: (bpb(runs, n, init=True), "na") for r, n in RUNS["tpq"].items()}),
        ("Trained", "FSQ", {r: (bpb(runs, n), ruler(rul, n)) for r, n in RUNS["fsq16"].items()}),
        ("Trained", "TPQ", {r: (bpb(runs, n), ruler(rul, n)) for r, n in RUNS["tpq"].items()}),
    ]
    best = {}
    for r in RATIOS:
        b = [v[r][0] for _, _, v in spec if r in v and v[r][0] is not None]
        u = [v[r][1] for _, _, v in spec if r in v and isinstance(v[r][1], float)]
        best[r] = (min(b) if b else None, max(u) if u else None)

    def cell(x, is_best):
        if x == "na":
            return "--"
        if x is None:
            return PEND
        return (f"{x:.3f}", is_best)

    header = ["", "Method"] + [f"{r}× {m}" for r in RATIOS for m in ("BPB ↓", "RULER ↑")]
    hdr = " & ".join(f"\\multicolumn{{2}}{{c}}{{{r}$\\times$}}" for r in RATIOS)
    header_tex = [f" & & {hdr} \\\\",
                  " ".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(RATIOS))),
                  r" & Method & " + " & ".join(["BPB $\\downarrow$ & RULER $\\uparrow$"] * len(RATIOS)) + r" \\"]
    groups = [(None, [["16-bit model", ""] + [f"{fp[0]:.3f}", f"{fp[1]:.3f}"] * len(RATIOS)])]
    prev = None
    for group, label, vals in spec:
        cells = []
        for r in RATIOS:
            b, u = vals.get(r, (None, None))
            cells += [cell(b, b is not None and b == best[r][0]),
                      cell(u, isinstance(u, float) and u == best[r][1])]
        row = [group if group != prev else "", label] + cells
        if group != prev:
            groups.append((None, [row]))
            prev = group
        else:
            groups[-1][1].append(row)
    return header, groups, "ll" + "rr" * len(RATIOS), header_tex


# --------------------------------------------------------------------------- Table 3: ablations

def table_ablations(runs, rul):
    v4 = lambda r, s=0: f"vq_r{r}_ds4_{T}_s{s}"  # noqa: E731
    panels = [
        ("Quantizer: change from trained FSQ (16 levels), 16×", [
            ("FSQ, 4 levels (TPQ's latent width)", RUNS["fsq4"][16], RUNS["fsq16"][16]),
            ("TPQ, groups of 4", v4(16), RUNS["fsq16"][16]),
            ("TPQ, groups of 4, second seed (vs FSQ seed 1)", v4(16, 1), f"fsq_r16_{T}_s1"),
        ]),
        ("TPQ design: change from the reported TPQ", [
            ("8×: groups of 4, latent 2048 (pre-registered), vs pairs", v4(8), RUNS["tpq"][8]),
            ("16×: codebook frozen at k-means init", f"vq_r16_ds4_frozen_{T}_s0", RUNS["tpq"][16]),
            ("16×: groups of 6, 4096 codewords (0.4% fewer bits)", f"vq_r16_ds6_C4096_{T}_s0", RUNS["tpq"][16]),
        ]),
    ]

    def ci(c):
        if c is None:
            return PEND
        return ("ci", *c)

    groups = []
    for title, rows in panels:
        out = []
        for label, a, b in rows:
            cb = cr = None
            if a in runs and b in runs:
                cb = paired_ci(runs[a]["eval"]["c4"]["win_bpb"], runs[b]["eval"]["c4"]["win_bpb"])
            if a in rul and b in rul:
                keys = sorted(rul[a])
                assert keys == sorted(rul[b]), f"RULER items differ: {a} vs {b}"
                cr = paired_ci([rul[a][k] for k in keys], [rul[b][k] for k in keys])
            out.append([label, ci(cb), ci(cr)])
        groups.append((title, out))
    return ["Comparison", "Δ BPB ↓", "Δ RULER ↑"], groups, "lrr"


MD_HEAD = """# Paper tables

Generated by `scripts/paper_tables.py` from `results/kvb/*.json`; don't edit by hand. LaTeX versions:
`paper/tables/{setup,main,ablations}.tex` (preview with captions: `paper/tables/preview.tex`).

Qwen3-0.6B-Base, bottleneck trained on 15M C4 tokens with the backbone frozen. BPB: bits per byte on
held-out C4 (128 windows of 1024 tokens). RULER: mean over 13 tasks at 8K tokens (650 items).
"""


def main():
    runs, rul = load()
    os.makedirs(OUT, exist_ok=True)
    setup, main_t, abl = table_setup(runs), table_main(runs, rul), table_ablations(runs, rul)
    tex = {"setup": render(setup[0], setup[1], "tex", setup[2]),
           "main": render(main_t[0], main_t[1], "tex", main_t[2], main_t[3]),
           "ablations": render(abl[0], abl[1], "tex", abl[2])}
    for name, body in tex.items():
        path = os.path.join(OUT, f"{name}.tex")
        with open(path, "w") as f:
            f.write("% Generated by scripts/paper_tables.py. Don't edit by hand.\n" + body + "\n")
        print("wrote", os.path.relpath(path))
    md = [MD_HEAD,
          "## Configurations (setup)", "", CONFIG_NOTE, "",
          "Ratio is relative to the 16-bit K/V cache, per token per layer. Codebooks are stored once (16-bit), "
          "not per token. FSQ uses 16 levels at every ratio (4 levels at TPQ's width is worse; ablations).", "",
          render(setup[0], setup[1], "md", setup[2]), "",
          "## Main results", "",
          "At initialization: closed-form init, no training (no RULER run). Bold: best compressed method per "
          "column. TPQ is at the configuration above (pairs at 8×, groups of 4 at 16× and 32×). ‡ TaSQ's rates "
          "are 8.0×, 15.9× and 31.5×; its 8× and 32× settings are not from its paper.", "",
          render(main_t[0], main_t[1], "md", main_t[2]), "",
          "## Ablations", "",
          "Paired differences with 95% bootstrap intervals over evaluation items (128 C4 windows, 650 RULER items).",
          "",
          render(abl[0], abl[1], "md", abl[2]), ""]
    path = os.path.join(OUT, "..", "TABLES.md")
    with open(path, "w") as f:
        f.write("\n".join(md))
    print("wrote", os.path.relpath(path))


if __name__ == "__main__":
    main()
