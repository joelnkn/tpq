# archive: earlier phases

Earlier experiments that led to the current project, kept for the record. Nothing here is needed to
reproduce the paper (see the top-level README). `METHODS.md` ("Our methods") summarizes what each phase found.

| Path | What it is |
|---|---|
| `notebooks/` | Colab notebooks: value clustering vs KIVI (`kv_cluster_experiments`, `kv_vq_vs_quant`, `kv_vq_scaling`), per-sequence vs shared codebooks (`kv_codebook_test`), trained discrete vs low-rank values (`kv_value_training`). Their saved outputs are the experiment record. |
| `scripts/` | `build_*notebook.py` generates those notebooks with the `kvcluster` package embedded (Colab can't see local files); `sweep.py` runs a config from `configs/`; `run_ppl.py`, `run_probe.py`. |
| `configs/` | Sweep configs for `scripts/sweep.py`. |
| `results/` | Local-run JSONL and CSVs copied out of the notebooks, plus the structure-probe figures. |

Rebuilding a notebook (`python archive/scripts/build_<name>.py`) overwrites its saved outputs, so copy any results
you need into `results/` first. The library code these phases use is still in `kvcluster/` (`compress.py`,
`attention.py`, `quantize.py`, `costs.py`, `eval.py`, `probe.py`, `runner.py`, `report.py`, `vqcmp.py`, `vtrain.py`).
