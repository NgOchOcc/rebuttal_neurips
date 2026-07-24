"""Offline vLLM generation of N samples per problem for Qwen3.

Exposes an engine that can be driven one problem at a time so callers can
stream running metrics (see run.py), instead of one big batched call.
"""
from __future__ import annotations

from dataclasses import dataclass

MATH_SYSTEM_PROMPT = (
    "You are a helpful assistant that solves competition mathematics problems. "
    "Reason step by step and put your final answer within \\boxed{}."
)


@dataclass
class GenConfig:
    model: str
    n: int = 16
    thinking: bool = True
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    max_tokens: int | None = None  # default depends on thinking mode
    max_model_len: int | None = None
    gpu_memory_utilization: float = 0.90
    tensor_parallel_size: int = 1
    seed: int = 0

    def resolved_max_tokens(self) -> int:
        if self.max_tokens is not None:
            return self.max_tokens
        return 32768 if self.thinking else 4096


def build_prompt(problem: dict, tokenizer, thinking: bool) -> str:
    """Render a single Qwen3 chat prompt with the thinking toggle."""
    messages = [
        {"role": "system", "content": MATH_SYSTEM_PROMPT},
        {"role": "user", "content": problem["problem"]},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )


def load_engine(cfg: GenConfig):
    """Load the vLLM engine, its tokenizer, and the sampling params."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    llm = LLM(
        model=cfg.model,
        dtype="bfloat16",
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        max_model_len=cfg.max_model_len,
        tensor_parallel_size=cfg.tensor_parallel_size,
        seed=cfg.seed,
    )
    sampling = SamplingParams(
        n=cfg.n,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        top_k=cfg.top_k,
        max_tokens=cfg.resolved_max_tokens(),
        seed=cfg.seed,
    )
    return llm, tokenizer, sampling


def generate_one(llm, prompt: str, sampling) -> list[dict]:
    """Generate n samples for one prompt -> list of {text, answer, num_tokens}."""
    from answer_parser import extract_answer

    out = llm.generate([prompt], sampling, use_tqdm=False)[0]
    cands = []
    for comp in out.outputs:
        text = comp.text
        cands.append(
            {
                "text": text,
                "answer": extract_answer(text),
                "num_tokens": len(comp.token_ids),
            }
        )
    return cands


def free_engine(llm) -> None:
    import gc

    import torch

    del llm
    gc.collect()
    torch.cuda.empty_cache()
