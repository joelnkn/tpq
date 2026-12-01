"""kvcluster: simulate clustered / compressed KV caches in HF causal LMs.

Main entry points:
    load_model, install            -- model with the `kvcluster` attention function
    compression(...)               -- context manager that turns compression on
    evaluate, sweep, plot_sweep    -- continuation perplexity under a compressed cache
    capture_qkv, analysis.*        -- offline per-layer attention-error experiments
    probe.*                        -- per-head probes of value redundancy / key orthogonality
    compress.register              -- add your own method
"""
from .attention import CompressionConfig, capture_qkv, compression, install, register_attention
from .compress import METHODS, CompressedKV, get_method, merge_clusters, register
from .eval import (evaluate, evaluate_passkey, passkey_samples, free_memory, kv_cache_bytes, load_model, pg19_windows, plot_sweep,
                   sweep, wikitext_windows)
from .kmeans import batched_kmeans
from . import analysis, costs, presets, probe, report, runner, vqcmp

__all__ = [
    "CompressionConfig", "capture_qkv", "compression", "install", "register_attention",
    "METHODS", "CompressedKV", "get_method", "merge_clusters", "register",
    "evaluate", "free_memory", "kv_cache_bytes", "load_model", "pg19_windows", "plot_sweep",
    "sweep", "wikitext_windows", "batched_kmeans", "analysis", "probe", "costs", "runner",
    "evaluate_passkey", "passkey_samples",
]
