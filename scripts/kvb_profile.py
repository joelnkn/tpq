"""Measure Qwen3 prefill and decode and export separate Chrome/Perfetto traces.

    python scripts/kvb_profile.py --context 8192 --output logs/profile-baseline
    python scripts/kvb_profile.py --ckpt /path/to/bottleneck.pt --context 8192 --output logs/profile-vq

Decode uses pre-generated token IDs on the target device to isolate model
forward, including cache updates, from sampling and input transfers.
"""

import argparse
from contextlib import nullcontext
from functools import wraps
import json
from pathlib import Path
import platform
import statistics
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile, record_function
import transformers
from transformers import AutoModelForCausalLM, DynamicCache, StaticCache

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kvcluster import kvb  # noqa: E402


def mark_method(module, method, name, scope):
    original = getattr(module, method)

    @wraps(original)
    def marked(*args, **kwargs):
        with scope(name):
            return original(*args, **kwargs)

    setattr(module, method, marked)


def mark_model(model, bottlenecks, scope):
    for layer in model.model.layers:
        attn = layer.self_attn
        mark_method(attn, "forward", "qwen.attention", scope)
        mark_method(layer.mlp, "forward", "qwen.mlp", scope)
    mark_method(model.lm_head, "forward", "qwen.lm_head", scope)
    for bn in bottlenecks:
        mark_method(bn.enc, "forward", "kvb.encode", scope)
        mark_method(bn.dec, "forward", "kvb.reconstruct", scope)
        mark_method(bn.quant, "forward", "kvb.quantize", scope)
        if isinstance(bn.quant, kvb.ProductVQ):
            mark_method(bn.quant, "_assign", "kvb.assign", scope)


def summarize_trace(path):
    """Sum CUDA activity durations. Kernel and copy durations can overlap."""
    categories = {}
    for event in json.loads(path.read_text())["traceEvents"]:
        category = event.get("cat")
        if event.get("ph") != "X" or category not in {"kernel", "gpu_memcpy", "gpu_memset", "cuda_runtime"}:
            continue
        table = categories.setdefault(category, {})
        name = event["name"]
        row = table.setdefault(name, {"calls": 0, "ms": 0.0, "bytes": 0})
        row["calls"] += 1
        row["ms"] += event["dur"] / 1e3
        row["bytes"] += event.get("args", {}).get("bytes", 0)
    return {
        category: {
            "total_ms": sum(row["ms"] for row in table.values()),
            "total_bytes": sum(row["bytes"] for row in table.values()) if category in {"gpu_memcpy", "gpu_memset"} else None,
            "top": sorted(table.items(), key=lambda item: -item[1]["ms"])[:25],
        }
        for category, table in categories.items()
    }


def trace_phase(name, run, output, device):
    activities = [ProfilerActivity.CPU]
    if device == "cuda":
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities) as prof:
        with record_function(name):
            run()
    trace = output / f"{name}.json"
    prof.export_chrome_trace(str(trace))
    rows = prof.key_averages()
    return {
        "wall_ms": next(row.cpu_time_total / 1e3 for row in rows if row.key == name),
        "host_ops": [
            {"name": row.key, "calls": row.count, "self_ms": row.self_cpu_time_total / 1e3}
            for row in sorted(rows, key=lambda row: -row.self_cpu_time_total)[:40]
        ],
        "ranges": [
            {
                "name": row.key,
                "calls": row.count,
                "cpu_inclusive_ms": row.cpu_time_total / 1e3,
                "cuda_inclusive_ms": row.device_time_total / 1e3 if device == "cuda" else None,
            }
            for row in rows
            if row.cpu_time_total > 0 and row.key.startswith(("qwen.", "kvb."))
        ],
        "cuda_activity": summarize_trace(trace),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--ckpt", type=Path, help="Trained bottleneck.pt")
    variant.add_argument("--random-vq", action="store_true", help="8x VQ with random weights, for shape profiling")
    variant.add_argument("--random-fsq", action="store_true", help="8x FSQ with random weights, for shape profiling")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--trace-steps", type=int, default=8, help="Maximum decode steps recorded in the CUDA trace")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cache", choices=("dynamic", "static"), default="dynamic")
    parser.add_argument("--no-usage", action="store_true", help="Disable code-usage telemetry for comparison")
    parser.add_argument("--fused-assignment", action="store_true", help="Profile the experimental Triton VQ assignment")
    parser.add_argument("--assignment-tile", choices=(8, 16, 32, 64), type=int, default=8)
    parser.add_argument("--lookup-grid", choices=(16, 32, 64), type=int, help="Approximate VQ with this many bins per axis")
    parser.add_argument("--lookup-candidates", choices=(1, 4), type=int, default=4)
    parser.add_argument("--validate-activations", action="store_true", help="Compare assignments on one Qwen prefill")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--nvtx", action="store_true", help="Mark phases for external CUDA profilers")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.context, args.batch, args.steps, args.trace_steps, args.repeats, args.cpu_threads) < 1:
        parser.error("context, batch, steps, repeats, and cpu-threads must be positive")
    if args.nvtx and (args.device != "cuda" or not args.no_trace):
        parser.error("--nvtx requires CUDA and --no-trace")
    search_experiment = args.fused_assignment or args.lookup_grid is not None
    if args.fused_assignment and args.lookup_grid is not None:
        parser.error("choose either fused exact assignment or lookup-grid assignment")
    if args.validate_activations and not search_experiment:
        parser.error("--validate-activations requires an experimental assignment")

    torch.manual_seed(0)
    torch.set_num_threads(args.cpu_threads)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=getattr(torch, args.dtype), attn_implementation="sdpa"
    ).to(args.device).eval()
    if args.context + args.steps > model.config.max_position_embeddings:
        parser.error("context plus decode steps exceeds the model's configured context length")
    bottlenecks = []
    spec = None
    if args.ckpt:
        state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        if state["model"] != args.model and not Path(args.model).is_dir():
            parser.error(f"checkpoint expects --model {state['model']}")
        spec = state["spec"]
        bottlenecks, _ = kvb.install(model, spec, beta=state.get("beta", 0.25), verbose=False)
        kvb.load_state(bottlenecks, state["state"])
        del state
    elif args.random_vq or args.random_fsq:
        spec = kvb.make_spec(model, "vq" if args.random_vq else "fsq", ratio=8, ds=2)
        bottlenecks, _ = kvb.install(model, spec, verbose=False)
        if args.random_vq:
            for bn in bottlenecks:
                bn.quant.codebook.normal_()
    if args.no_usage:
        if not bottlenecks:
            parser.error("--no-usage requires a bottleneck")
        for bn in bottlenecks:
            bn.quant.track_usage = False
    assignment_parity = None
    if search_experiment:
        if args.device != "cuda" or not bottlenecks or not isinstance(bottlenecks[0].quant, kvb.ProductVQ):
            parser.error("experimental assignment requires CUDA product VQ")
        from kvb_profile_assignment import install_profile_assignment, measure_activation_assignments

        assignment_parity = install_profile_assignment(
            bottlenecks, args.assignment_tile, args.lookup_grid, args.lookup_candidates,
        )

    input_rng = torch.Generator().manual_seed(0)
    inputs = torch.randint(
        model.config.vocab_size, (args.batch, args.context + args.steps), generator=input_rng,
    ).to(args.device)
    prompt = inputs[:, :args.context].contiguous()
    decode_inputs = tuple(tokens.contiguous() for tokens in inputs[:, args.context:].split(1, dim=1))
    sync = {
        "cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize, "cpu": lambda: None
    }[args.device]
    phase_scope = torch.cuda.nvtx.range if args.nvtx else lambda name: nullcontext()
    mark_cache = False

    def prefill():
        if args.cache == "static":
            cache = StaticCache(config=model.config, max_cache_len=args.context + args.steps)
        else:
            cache = DynamicCache(config=model.config)
        if mark_cache:
            mark_method(cache, "update", "qwen.kv_update", record_function)
        return model(input_ids=prompt, past_key_values=cache, use_cache=True, logits_to_keep=1).past_key_values

    def decode(cache, steps=args.steps):
        for tokens in decode_inputs[:steps]:
            result = model(input_ids=tokens, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = result.past_key_values

    def timed(name, run):
        sync()
        with phase_scope(name):
            start = time.perf_counter()
            result = run()
            sync()
            return result, 1000 * (time.perf_counter() - start)

    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "spec": spec,
        "assignment_parity": assignment_parity,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "host": platform.platform(),
        "device": torch.cuda.get_device_name() if args.device == "cuda" else args.device,
    }
    print(json.dumps(report), flush=True)
    with torch.inference_mode():
        decode(prefill())
        prefill_ms, decode_ms = [], []
        for _ in range(args.repeats):
            cache, elapsed = timed("prefill", prefill)
            prefill_ms.append(elapsed)
            _, elapsed = timed("decode", lambda: decode(cache))
            decode_ms.append(elapsed / args.steps)
            del cache
        report["prefill_ms_samples"] = prefill_ms
        report["decode_ms_per_step_samples"] = decode_ms
        report["prefill_ms"] = statistics.median(prefill_ms)
        report["decode_ms_per_step"] = statistics.median(decode_ms)
        print(
            f"prefill {report['prefill_ms']:.2f} ms, decode {report['decode_ms_per_step']:.2f} ms/step",
            flush=True,
        )
        if args.validate_activations:
            report["prefill_assignment_validation"] = measure_activation_assignments(bottlenecks, prefill)

        if not args.no_trace:
            num_traced_steps = min(args.steps, args.trace_steps)
            report["traced_decode_steps"] = num_traced_steps
            mark_cache = True
            mark_model(model, bottlenecks, record_function)
            report["prefill_trace"] = trace_phase(
                "prefill", lambda: timed("prefill", prefill), args.output, args.device,
            )
            cache = prefill()
            sync()
            report["decode_trace"] = trace_phase(
                "decode", lambda: timed("decode", lambda: decode(cache, num_traced_steps)), args.output, args.device,
            )

    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
