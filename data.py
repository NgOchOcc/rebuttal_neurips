"""Load and normalize AIME 2024/2025/2026 datasets to a common schema."""
from __future__ import annotations

import re

from datasets import load_dataset

DATASETS = {
    "aime24": ("HuggingFaceH4/aime_2024", "train"),
    "aime25": ("yentinglin/aime_2025", "train"),
    "aime26": ("MathArena/aime_2026", "train"),
}


def _to_int(answer) -> int:
    """AIME answers are integers in [0, 999]."""
    s = str(answer).strip()
    m = re.search(r"-?\d+", s.replace(",", ""))
    if m is None:
        raise ValueError(f"Cannot parse integer answer from {answer!r}")
    return int(m.group())


def load_aime(name: str, limit: int | None = None) -> list[dict]:
    """Return a list of {"id", "problem", "answer": int} for the given dataset."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {list(DATASETS)}")
    repo, split = DATASETS[name]
    ds = load_dataset(repo, split=split)

    out = []
    for i, row in enumerate(ds):
        pid = row.get("id", row.get("problem_idx", i))
        out.append(
            {
                "id": f"{name}-{pid}",
                "problem": row["problem"],
                "answer": _to_int(row["answer"]),
            }
        )
        if limit is not None and len(out) >= limit:
            break
    return out
