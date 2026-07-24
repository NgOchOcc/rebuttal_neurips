"""Orchestrate test-time scaling evaluation for Qwen3 on AIME24/25/26.

Streams one problem at a time so running accuracies (best-of-N, majority vote,
pass@k) are logged live, then writes full per-k metrics + all candidates to JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime

from answer_parser import is_correct
from data import DATASETS, load_aime
from generate import GenConfig, build_prompt, free_engine, generate_one, load_engine
from metrics import (
    _best_of_n_correct,
    _majority_correct,
    compute_metrics,
    format_table,
)


class Logger:
    """Print to stdout and append to an optional log file, flushing each line."""

    def __init__(self, path: str | None):
        self.fh = open(path, "a") if path else None

    def __call__(self, msg: str) -> None:
        print(msg, flush=True)
        if self.fh:
            self.fh.write(msg + "\n")
            self.fh.flush()

    def close(self) -> None:
        if self.fh:
            self.fh.close()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--dataset", default="aime24", help="aime24/aime25/aime26 or 'all'")
    p.add_argument("--n", type=int, default=16, help="samples per problem")
    p.add_argument("--thinking", choices=["on", "off"], default="on")
    p.add_argument("--no-bon", action="store_true", help="skip PRM best-of-N")
    p.add_argument("--reward-model", default="Qwen/Qwen2.5-Math-PRM-7B")
    p.add_argument("--prm-aggregate", choices=["mean", "min", "last", "prod"], default="mean")
    p.add_argument("--limit", type=int, default=None, help="limit problems (debug)")
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--max-model-len", type=int, default=None)
    p.add_argument("--gpu-mem-util", type=float, default=0.90)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="out")
    p.add_argument("--log-file", default=None, help="append per-problem log lines here")
    return p.parse_args()


def run_one(dataset: str, args, llm, tokenizer, sampling, scorer, log) -> dict:
    problems = load_aime(dataset, limit=args.limit)
    total = len(problems)
    with_bon = scorer is not None
    log(f"[{dataset}] {total} problems | model={args.model} | n={args.n} "
        f"| thinking={args.thinking} | bon={with_bon}")

    per_problem: list[list[dict]] = []
    n_correct_cands = n_cands = 0
    cov_hits = maj_hits = bon_hits = 0
    t0 = time.time()

    for idx, prob in enumerate(problems, 1):
        prompt = build_prompt(prob, tokenizer, args.thinking == "on")
        cands = generate_one(llm, prompt, sampling)
        for c in cands:
            c["correct"] = is_correct(c["answer"], prob["answer"])
            c["prm_score"] = None
        if with_bon:
            scores = scorer.score_candidates(prob["problem"], [c["text"] for c in cands])
            for c, s in zip(cands, scores):
                c["prm_score"] = s
        per_problem.append(cands)

        # Running accuracies (at k = n).
        n_here = len(cands)
        c_here = sum(x["correct"] for x in cands)
        n_cands += n_here
        n_correct_cands += c_here
        cov_hits += int(c_here > 0)
        maj_hits += int(_majority_correct(cands))
        if with_bon:
            bon_hits += int(_best_of_n_correct(cands))

        elapsed = time.time() - t0
        acc = n_correct_cands / n_cands
        cov = cov_hits / idx
        maj = maj_hits / idx
        bon = f"{bon_hits / idx:.3f}" if with_bon else "  n/a"
        log(f"{idx:>3}/{total} | bon={bon} | maj={maj:.3f} | "
            f"pass@{args.n}={cov:.3f} | time={elapsed:6.1f}s | acc={acc:.3f}")

    metrics = compute_metrics(per_problem, with_bon=with_bon)
    all_tokens = [c["num_tokens"] for cands in per_problem for c in cands]
    total_tokens = sum(all_tokens)
    token_stats = {
        "total_gen_tokens": total_tokens,
        "num_completions": len(all_tokens),
        "mean_tokens_per_completion": total_tokens / len(all_tokens) if all_tokens else 0.0,
        "max_tokens_per_completion": max(all_tokens) if all_tokens else 0,
    }

    log(f"\n=== {args.model} | {dataset} | thinking={args.thinking} | n={metrics['n']} ===")
    log(format_table(metrics))
    log(f"total generated tokens: {total_tokens:,} "
        f"(mean {token_stats['mean_tokens_per_completion']:.0f}, "
        f"max {token_stats['max_tokens_per_completion']}) | "
        f"elapsed {time.time() - t0:.1f}s\n")

    return {
        "model": args.model,
        "dataset": dataset,
        "thinking": args.thinking,
        "n": args.n,
        "reward_model": args.reward_model if with_bon else None,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "metrics": metrics,
        "token_stats": token_stats,
        "problems": [
            {
                "id": prob["id"],
                "answer": prob["answer"],
                "candidates": [
                    {
                        "answer": c["answer"],
                        "correct": c["correct"],
                        "prm_score": c["prm_score"],
                        "num_tokens": c["num_tokens"],
                        "text": c["text"],
                    }
                    for c in cands
                ],
            }
            for prob, cands in zip(problems, per_problem)
        ],
    }


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    log = Logger(args.log_file)
    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]

    cfg = GenConfig(
        model=args.model,
        n=args.n,
        thinking=(args.thinking == "on"),
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        tensor_parallel_size=args.tensor_parallel_size,
        seed=args.seed,
    )
    log(f"loading engine: {args.model}")
    llm, tokenizer, sampling = load_engine(cfg)

    scorer = None
    if not args.no_bon:
        from reward import PRMScorer

        log(f"loading reward model: {args.reward_model}")
        scorer = PRMScorer(args.reward_model, aggregate=args.prm_aggregate)

    try:
        for ds in datasets:
            result = run_one(ds, args, llm, tokenizer, sampling, scorer, log)
            tag = f"{args.model.split('/')[-1]}_{ds}_think-{args.thinking}_n{args.n}"
            path = os.path.join(args.out_dir, f"{tag}.json")
            with open(path, "w") as f:
                json.dump(result, f, indent=2)
            log(f"[{ds}] saved -> {path}")
    finally:
        free_engine(llm)
        log.close()


if __name__ == "__main__":
    main()
