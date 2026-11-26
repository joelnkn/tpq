# usage: python scripts/run_ppl.py <hf_model_name> <out_csv> [n_windows]
import sys, torch
import pandas as pd
import kvcluster as kc
name, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 8
model, tok = kc.load_model(name, dtype=torch.float32, device_map=None)
CTX, EV = 1024, 128
windows = kc.wikitext_windows(tok, ctx_len=CTX, eval_len=EV, n_samples=n)
configs = {
    "value_cluster V (keys exact)": dict(method="value_cluster", feature="v", n_sink=4),
    "value_cluster K (keys exact)": dict(method="value_cluster", feature="k", n_sink=4),
    "kmeans K, centroid":           dict(method="kmeans", feature="k", n_sink=4),
    "vgroup lse_fit":               dict(method="kmeans", feature="v", key_rep="lse_fit", obs_window=64, n_sink=4),
    "kgroup lse_fit":               dict(method="kmeans", feature="k", key_rep="lse_fit", obs_window=64, n_sink=4),
    "snapkv":                       dict(method="snapkv", n_recent=32),
    "streaming":                    dict(method="streaming", n_sink=4),
}
df = kc.sweep(model, windows, CTX, configs, [0.0625, 0.25], record_error=True)
df.drop(columns=[c for c in df.columns if c == "attn_err_by_layer"]).to_csv(out, index=False)
