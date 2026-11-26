"""Summaries for runner results (head-to-head of clustered vs scalar values)."""
from __future__ import annotations

KIVI_LABEL = "KIVI-2 (K2 + V2)"


def _merge_tasks(df):
    """One row per (model, ctx_len, label, point) with ppl, passkey_acc and costs."""
    keys = ["model", "ctx_len", "label", "point"]
    ppl = df[df.task == "ppl"].drop(columns=["passkey_acc"], errors="ignore")
    pk = df[df.task == "passkey"][keys + ["passkey_acc"]]
    return ppl.merge(pk, on=keys, how="left")


def head_to_head(df, ref_label: str = KIVI_LABEL, vq_tag: str = "VQ"):
    """Per (model, ctx): the reference (KIVI-2) vs clustered values (labels containing vq_tag).

    best_vq_at_ref_mem:    lowest-ppl VQ config using <= the reference's memory
    smallest_vq_at_ref_q:  lowest-memory VQ config with ppl <= the reference's ppl
    """
    import pandas as pd
    m = _merge_tasks(df)
    rows = []
    for (model, ctx), g in m.groupby(["model", "ctx_len"]):
        full = g[g.label == "full"]
        ref = g[g.label == ref_label]
        if ref.empty:
            continue
        ref = ref.iloc[0]
        vq = g[g.label.str.contains(vq_tag)]
        a = vq[vq.mem_ratio <= ref.mem_ratio + 1e-9].sort_values("ppl")
        b = vq[vq.ppl <= ref.ppl + 1e-9].sort_values("mem_ratio")
        row = {"model": model.split("/")[-1], "ctx": ctx,
               "full_ppl": round(full.ppl.iloc[0], 3) if len(full) else None,
               "kivi_mem": round(ref.mem_ratio, 3), "kivi_ppl": round(ref.ppl, 3), "kivi_pk": ref.passkey_acc}
        if len(a):
            x = a.iloc[0]
            row.update(vq_same_mem_cfg=f"{x.label} [{x.point}]", vq_same_mem_mem=round(x.mem_ratio, 3),
                       vq_same_mem_ppl=round(x.ppl, 3), vq_same_mem_pk=x.passkey_acc)
        if len(b):
            x = b.iloc[0]
            row.update(vq_same_q_cfg=f"{x.label} [{x.point}]", vq_same_q_mem=round(x.mem_ratio, 3),
                       vq_same_q_ppl=round(x.ppl, 3), vq_same_q_pk=x.passkey_acc,
                       mem_saving_vs_kivi=round(1 - x.mem_ratio / ref.mem_ratio, 3))
        rows.append(row)
    return pd.DataFrame(rows)


def table(df):
    """Compact per-config table: model, ctx, label, point, memory, ppl, passkey."""
    m = _merge_tasks(df)
    cols = ["model", "ctx_len", "label", "point", "mem_ratio", "v_bits_per_elem", "ppl", "attn_err", "passkey_acc"]
    m = m[[c for c in cols if c in m.columns]].copy()
    m["model"] = m.model.str.split("/").str[-1]
    return m.sort_values(["model", "ctx_len", "mem_ratio"]).round(3)


def plot_pareto(df, ax_ppl=None, ax_pk=None, title=None):
    """ppl (relative to full) and passkey vs memory for one (model, ctx) result set."""
    import matplotlib.pyplot as plt
    m = _merge_tasks(df)
    if ax_ppl is None:
        _, (ax_ppl, ax_pk) = plt.subplots(1, 2, figsize=(12, 4.2))
    full = m[m.label == "full"].ppl.iloc[0]
    for fam, mk, color in [("VQ", "o", "C0"), ("scalar", "s", "C3")]:
        sel = m.label.str.contains("VQ") if fam == "VQ" else (~m.label.str.contains("VQ") & (m.label != "full"))
        g = m[sel].sort_values("mem_ratio")
        name = "clustered values (ours)" if fam == "VQ" else "scalar values (KIVI-style)"
        ax_ppl.scatter(g.mem_ratio, g.ppl / full, marker=mk, color=color, label=name)
        ax_pk.scatter(g.mem_ratio, g.passkey_acc, marker=mk, color=color, label=name)
        for _, r in g.iterrows():
            ax_ppl.annotate(r.point.replace("vq_codes=", "C").replace("vq_sub=", "m") if r.point else r.label.split(" (")[0],
                            (r.mem_ratio, r.ppl / full), fontsize=6, alpha=.7)
    ax_ppl.axhline(1, color="k", ls="--", lw=1)
    ax_ppl.set_xlabel("KV memory (fraction of fp16)"); ax_ppl.set_ylabel("ppl / full-cache ppl")
    ax_pk.set_xlabel("KV memory (fraction of fp16)"); ax_pk.set_ylabel("passkey accuracy"); ax_pk.set_ylim(-0.05, 1.05)
    for a in (ax_ppl, ax_pk):
        a.grid(alpha=.3); a.legend(fontsize=7)
        if title:
            a.set_title(title)
    return ax_ppl, ax_pk
