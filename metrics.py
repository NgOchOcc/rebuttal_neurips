"""Aggregate test-time scaling metrics: pass@k, majority@k, best-of-N@k."""
from __future__ import annotations

from collections import Counter
from math import comb


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021)."""
    if k > n:
        raise ValueError("k must be <= n")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def _k_values(n: int) -> list[int]:
    ks, k = [], 1
    while k < n:
        ks.append(k)
        k *= 2
    ks.append(n)
    return ks


def _majority_correct(cands: list[dict]) -> bool:
    """Vote by extracted answer; correct if the winning answer is correct."""
    votes = Counter(c["answer"] for c in cands if c["answer"] is not None)
    if not votes:
        return False
    winner = votes.most_common(1)[0][0]
    return any(c["answer"] == winner and c["correct"] for c in cands)


def _best_of_n_correct(cands: list[dict]) -> bool:
    """Pick the highest PRM-scored candidate; correct if it is correct."""
    scored = [c for c in cands if c.get("prm_score") is not None]
    if not scored:
        return False
    return max(scored, key=lambda c: c["prm_score"])["correct"]


def compute_metrics(per_problem: list[list[dict]], with_bon: bool) -> dict:
    """per_problem: list over problems of candidate lists {answer, correct, prm_score}.

    Returns {"pass@k", "majority@k", ("best_of_n@k")} each mapping k -> mean accuracy.
    """
    n = min(len(c) for c in per_problem)
    ks = _k_values(n)
    num = len(per_problem)

    passk = {}
    majk = {}
    bonk = {}
    for k in ks:
        p_sum = maj_sum = bon_sum = 0.0
        for cands in per_problem:
            c = sum(1 for x in cands if x["correct"])
            p_sum += pass_at_k(n, c, k)
            maj_sum += _majority_correct(cands[:k])
            if with_bon:
                bon_sum += _best_of_n_correct(cands[:k])
        passk[k] = p_sum / num
        majk[k] = maj_sum / num
        if with_bon:
            bonk[k] = bon_sum / num

    out = {"n": n, "pass@k": passk, "majority@k": majk}
    if with_bon:
        out["best_of_n@k"] = bonk
    return out


def format_table(metrics: dict) -> str:
    ks = sorted(metrics["pass@k"])
    rows = [("k", *[str(k) for k in ks])]
    for name in ("pass@k", "majority@k", "best_of_n@k"):
        if name in metrics:
            rows.append((name, *[f"{metrics[name][k]*100:.1f}" for k in ks]))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = []
    for r in rows:
        lines.append("  ".join(cell.rjust(widths[i]) for i, cell in enumerate(r)))
    return "\n".join(lines)
