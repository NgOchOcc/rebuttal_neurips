"""Best-of-N scoring with Qwen2.5-Math-PRM-7B (process reward model)."""
from __future__ import annotations

import re

STEP_SEP = "<extra_0>"
PRM_SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."


def _make_step_rewards(logits, token_masks):
    import torch.nn.functional as F

    probs = F.softmax(logits, dim=-1) * token_masks.unsqueeze(-1)
    out = []
    for i in range(probs.size(0)):
        sample = probs[i]
        positive = sample[sample != 0].view(-1, 2)[:, 1]
        out.append(positive.cpu().tolist())
    return out


def _split_steps(response: str) -> list[str]:
    """Split a solution into steps on blank lines; drop empties."""
    steps = [s.strip() for s in re.split(r"\n\s*\n", response.strip()) if s.strip()]
    return steps or [response.strip()]


def _aggregate(step_scores: list[float], mode: str) -> float:
    if not step_scores:
        return 0.0
    if mode == "mean":
        return sum(step_scores) / len(step_scores)
    if mode == "min":
        return min(step_scores)
    if mode == "last":
        return step_scores[-1]
    if mode == "prod":
        p = 1.0
        for s in step_scores:
            p *= s
        return p
    raise ValueError(f"Unknown aggregation {mode!r}")


class PRMScorer:
    """Loads the PRM once and scores (problem, response) candidates."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-Math-PRM-7B", aggregate: str = "mean"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.aggregate = aggregate
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = (
            AutoModel.from_pretrained(
                model_name,
                device_map="auto",
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            )
            .eval()
        )
        self.step_sep_id = self.tokenizer.encode(STEP_SEP)[0]
        self.max_len = getattr(self.tokenizer, "model_max_length", 4096)
        if self.max_len is None or self.max_len > 100000:
            self.max_len = 4096

    def score(self, problem: str, response: str) -> float:
        """Return a scalar reward for one candidate solution."""
        from answer_parser import strip_thinking

        import torch

        steps = _split_steps(strip_thinking(response))
        messages = [
            {"role": "system", "content": PRM_SYSTEM},
            {"role": "user", "content": problem},
            {"role": "assistant", "content": STEP_SEP.join(steps) + STEP_SEP},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        input_ids = self.tokenizer.encode(
            text, return_tensors="pt", truncation=True, max_length=self.max_len
        ).to(self.model.device)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, use_cache=False)
        token_masks = input_ids == self.step_sep_id
        step_scores = _make_step_rewards(outputs[0], token_masks)[0]
        return _aggregate(step_scores, self.aggregate)

    def score_candidates(self, problem: str, responses: list[str]) -> list[float]:
        return [self.score(problem, r) for r in responses]
