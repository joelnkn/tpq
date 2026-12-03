"""Compare tiled and grid VQ search on the same trained Qwen checkpoint."""

import argparse
import json
from pathlib import Path
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kvcluster import kvb  # noqa: E402
from kvb_profile_assignment import install_profile_assignment  # noqa: E402


def run_ruler(model, tokenizer, model_name, tasks, limit, batch_size):
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    model.config.use_cache = True
    wrapped = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size, max_length=8704)
    result = simple_evaluate(
        model=wrapped, tasks=tasks, limit=limit, log_samples=True,
        metadata={"max_seq_lengths": [8192], "pretrained": model_name, "tokenizer": model_name},
    )
    scores = {
        task: {int(row["doc_id"]): float(row["8192"]) for row in rows}
        for task, rows in result["samples"].items()
    }
    return scores


def compare_ruler(candidate, reference):
    keys = sorted((task, item) for task, rows in reference.items() for item in rows)
    other = sorted((task, item) for task, rows in candidate.items() for item in rows)
    if not keys or keys != other:
        raise ValueError("RULER variants must use the same nonempty set of items")
    grid_scores = [candidate[task][item] for task, item in keys]
    exact_scores = [reference[task][item] for task, item in keys]
    return {
        "items": len(keys),
        "grid_mean": sum(grid_scores) / len(keys),
        "exact_mean": sum(exact_scores) / len(keys),
        "grid_minus_exact_ci95": kvb.paired_ci(grid_scores, exact_scores),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-c4", type=int, default=128)
    parser.add_argument("--n-wiki", type=int, default=64)
    parser.add_argument("--n-pg19", type=int, default=16)
    parser.add_argument("--ruler-tasks", nargs="+")
    parser.add_argument("--ruler-limit", type=int, default=50)
    parser.add_argument("--ruler-batch", type=int, default=4)
    parser.add_argument("--ruler-only", action="store_true", help="Add RULER results to an existing quality report")
    args = parser.parse_args()

    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    spec = state["spec"]
    if spec["quant"] != "vq" or spec["ds"] != 2 or spec["C"] != 256:
        parser.error("the experimental kernels require VQ with ds=2 and C=256")
    model_name = state["model"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda").eval()
    model.config.use_cache = False
    bottlenecks, _ = kvb.install(model, spec, beta=state.get("beta", 0.25), verbose=False)
    kvb.load_state(bottlenecks, state["state"])
    del state
    quants = [bn.quant for bn in bottlenecks]
    for quant in quants:
        quant.track_usage = False

    eager = [quant._assign for quant in quants]
    tiled_stats = install_profile_assignment(bottlenecks, tile=64)
    tiled = [quant._assign for quant in quants]
    for quant, assign in zip(quants, eager):
        quant._assign = assign
    grid_stats = install_profile_assignment(bottlenecks, bins=32, candidates=4)
    approx = [quant._assign for quant in quants]

    report = {
        "checkpoint": str(args.ckpt),
        "model": model_name,
        "spec": spec,
        "device": torch.cuda.get_device_name(),
        "assignment_probe": {"exact_tile64": tiled_stats, "grid32_top4": grid_stats},
        "language_model": {},
    }
    if args.ruler_only:
        if not args.ruler_tasks or not args.output.is_file():
            parser.error("--ruler-only requires RULER tasks and an existing report")
        report = json.loads(args.output.read_text())
        if report["checkpoint"] != str(args.ckpt) or "paired_quality" not in report:
            parser.error("--ruler-only requires language-model results for this checkpoint")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.output)

    if not args.ruler_only:
        evalsets = kvb.make_evalsets(
            tokenizer, ("c4", "wikitext", "pg19"), args.n_c4, args.n_wiki, args.n_pg19,
        )
        for name, assignments in (("eager", eager), ("exact_tile64", tiled), ("grid32_top4", approx)):
            print(f"Language-model quality: {name}", flush=True)
            for quant, assign in zip(quants, assignments):
                quant._assign = assign
            report["language_model"][name] = kvb.evaluate(model, evalsets)
            save()
        reference = report["language_model"]["eager"]
        metrics = {"c4": "win_bpb", "wikitext": "win_nll", "pg19": "win_nll"}
        report["paired_quality"] = {
            name: {
                dataset: kvb.paired_ci(variant[dataset][key], reference[dataset][key])
                for dataset, key in metrics.items()
            }
            for name, variant in report["language_model"].items()
            if name != "eager"
        }
        save()

    if args.ruler_tasks:
        report["ruler_8k"] = {}
        for name, assignments in (("exact_tile64", tiled), ("grid32_top4", approx)):
            print(f"RULER quality: {name}", flush=True)
            for quant, assign in zip(quants, assignments):
                quant._assign = assign
            report["ruler_8k"][name] = run_ruler(
                model, tokenizer, model_name, args.ruler_tasks, args.ruler_limit, args.ruler_batch,
            )
            save()
        report["ruler_8k"]["comparison"] = compare_ruler(
            report["ruler_8k"]["grid32_top4"], report["ruler_8k"]["exact_tile64"],
        )
        save()


if __name__ == "__main__":
    main()
