# Test-time scaling: best-of-N / majority vote / pass@k

Đánh giá test-time scaling cho **Qwen3-4B / Qwen3-8B** trên **AIME 2024/2025/2026**
với 3 phương pháp tổng hợp trên N mẫu sinh offline bằng vLLM:

- **pass@k** — unbiased estimator (Chen et al., 2021).
- **majority@k** — self-consistency vote theo đáp án.
- **best_of_N@k** — chọn mẫu điểm cao nhất theo reward model `Qwen/Qwen2.5-Math-PRM-7B`.

## Files
| file | vai trò |
|------|---------|
| `data.py` | load + normalize AIME24/25/26 về `{id, problem, answer:int}` |
| `answer_parser.py` | trích `\boxed{}` / số cuối, so khớp bằng `math_verify` |
| `generate.py` | sinh N mẫu/câu bằng `vllm.LLM` + Qwen3 chat template (thinking toggle) |
| `reward.py` | PRM scorer (step-level) cho best-of-N |
| `metrics.py` | pass@k / majority@k / best_of_N@k |
| `run.py` | orchestrator (argparse, lưu JSON, in bảng) |

## Chạy

Smoke test nhanh (không PRM, 2 câu, 4 mẫu):
```bash
python run.py --model Qwen/Qwen3-4B --dataset aime24 --n 4 --limit 2 --no-bon --thinking off
```

Đầy đủ 1 config (có best-of-N):
```bash
python run.py --model Qwen/Qwen3-8B --dataset aime24 --n 16 --thinking on
```

Tất cả (2 model × 3 dataset):
```bash
N=16 THINKING=on bash scripts/run_all.sh
```

Kết quả lưu ở `out/<model>_<dataset>_think-<on|off>_n<N>.json` (gồm metrics + toàn bộ candidates).

## Tham số chính (`run.py`)
- `--model` — `Qwen/Qwen3-4B` hoặc `Qwen/Qwen3-8B`.
- `--dataset` — `aime24|aime25|aime26|all`.
- `--n` — số mẫu/câu (mặc định 16).
- `--thinking on|off` — bật/tắt reasoning `<think>` của Qwen3 (mặc định on).
- `--no-bon` — bỏ best-of-N (không load PRM).
- `--prm-aggregate mean|min|last|prod` — cách tổng hợp điểm step (mặc định mean).
- `--limit`, `--max-tokens`, `--gpu-mem-util`, `--tensor-parallel-size`, `--temperature`, `--top-p`, `--seed`.

## Ghi chú
- vLLM engine được giải phóng sau khi sinh xong rồi mới load PRM → tránh OOM khi chạy tuần tự trên 1 GPU.
- Thinking mode dùng `max_tokens=32768`; non-thinking dùng `4096`.
- PRM chấm trên phần solution sau `</think>` (cắt bỏ reasoning để vừa context PRM).
