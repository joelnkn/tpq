import sys, time, torch
# usage: python archive/scripts/run_probe.py <project_dir> <out_dir> <hf_model_name>
sys.path.insert(0, sys.argv[1]); out = sys.argv[2]; name = sys.argv[3]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
import kvcluster as kc
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50); pd.set_option("display.max_rows", 200)
torch.manual_seed(0)
t = time.time()
model, tok = kc.load_model(name, dtype=torch.float32, device_map=None)
print("loaded", name, f"{time.time()-t:.0f}s", model.config.num_hidden_layers, "layers",
      model.config.num_attention_heads, "q heads", model.config.num_key_value_heads, "kv heads", flush=True)
CTX, EV = 1024, 128
windows = kc.wikitext_windows(tok, ctx_len=CTX, eval_len=EV, n_samples=4)
base = kc.evaluate(model, windows, CTX, "full", progress=False)
print("full ppl", round(base["ppl"], 3), flush=True)
t = time.time()
df = kc.probe.probe_model(model, windows[:2], CTX, n_groups=(16, 64), n_sink=4, progress=False)
print(f"probe {time.time()-t:.0f}s", flush=True)
tag = name.split("/")[-1]
df.to_csv(f"{out}/probe_{tag}.csv", index=False)
print(kc.probe.summarize(df).round(3).to_string())
for C in (16, 64):
    kc.probe.plot_head_heatmaps(df, ["v_unexpl_attn", "v_nn_cos", "k_cos_c", "k_cos_intra_ratio", "group_top1_share", "attn_entropy"], C=C).savefig(f"{out}/probe_{tag}_C{C}_structure.png", dpi=110)
    kc.probe.plot_head_heatmaps(df, ["err_vonly", "err_centroid", "err_sum", "err_sum_centered", "err_lse_fit", "err_kmeans_k"], C=C, cmap="magma").savefig(f"{out}/probe_{tag}_C{C}_errors.png", dpi=110)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    kc.probe.plot_ideal_scatter(df, C, ax=axes[0])
    kc.probe.plot_ideal_scatter(df, C, x="group_top1_share", y="err_sum", ax=axes[1])
    kc.probe.plot_ideal_scatter(df, C, x="err_vonly", y="err_lse_fit", ax=axes[2])
    fig.tight_layout(); fig.savefig(f"{out}/probe_{tag}_C{C}_scatter.png", dpi=110)
    plt.close("all")
reps = [c for c in df.columns if c.startswith("err_") and c != "err_vonly"]
for C in (16, 64):
    d = df[df.C == C]
    print(f"\nC={C} best rep per head:", d[reps].idxmin(axis=1).value_counts().to_dict())
print("\nper-layer means, C=64:")
print(df[df.C == 64].groupby("layer")[["v_unexpl_attn", "k_cos_c", "k_cos_intra", "k_cos_intra_ratio", "group_top1_share", "attn_entropy", "err_vonly", "err_centroid", "err_sum_centered", "err_lse_fit", "err_kmeans_k"]].mean().round(3).to_string())
