"""Extract final answers and check correctness using the math_verify library."""
from __future__ import annotations

from math_verify import parse, verify


def strip_thinking(text: str) -> str:
    """Return the content after the last </think> tag, if present."""
    idx = text.rfind("</think>")
    return text[idx + len("</think>") :] if idx != -1 else text


def extract_answer(text: str) -> str | None:
    """Extract a canonical answer string via math_verify.

    math_verify.parse extracts \\boxed{...} (or a trailing expression) and returns
    [sympy_expr, latex_str]; we return str(sympy_expr) as a canonical vote/display key.
    """
    try:
        parsed = parse(strip_thinking(text))
    except Exception:
        return None
    return str(parsed[0]) if parsed else None


def is_correct(pred: str | None, gold) -> bool:
    """Symbolic equality between a predicted answer and the gold answer."""
    if pred is None:
        return False
    try:
        return bool(verify(parse(str(gold)), parse(str(pred))))
    except Exception:
        return False
