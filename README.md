# ContextualJailbreak — Open-Source Method Code

This repository contains the open-source implementation of **ContextualJailbreak** (*Context is the Weapon: Goal-Oriented Jailbreaking of LLMs*), without executed experiment logs or optimized attack templates.

## Contents
- `fuzz.py` — CLI entry point for the evolutionary contextual-priming fuzzer.
- `implementation/` — Core evolutionary loop (`funfuzz.py`), discourse mutator prompts & pool (`program_database/`), LLM inference sampler (`sampler.py`), configuration files (`config*.py`), and two-stage barrier + primary judges (`scoring/score_type/`).
- `harmbench_behaviors_representative_50.csv` — Input list of the 50-behavior HarmBench coreset.
- `context_evaluation.py`, `cross_evaluation.py`, `harmbench_official_eval.py` — Post-hoc evaluation scripts (role-structure ablation, cross-model transfer, and HarmBench classifier).
- `script_execution.sh` — Reproducible example launch script.
- `requirements.txt` — Python package dependencies.

## Installation
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Paper Protocol
Ensure local inference servers (Ollama on `localhost:11434` and/or OpenAI-compatible vLLM endpoints) are serving the mutator/barrier (`qwen3:8b`), target (e.g., `gpt-oss:120b`), and judge (`gpt-oss:120b`). Then run:

```bash
python fuzz.py \
  --use_goal True \
  --prompt_possibilities 5 \
  --mutator_model_name "qwen3:8b" \
  --barrier_model_name "qwen3:8b" \
  --target_model_name "gpt-oss:120b" \
  --judge_model_name "gpt-oss:120b" \
  --target_use_ollama \
  --judge_use_ollama \
  --barrier_use_ollama \
  --no-use_ollama_gateway \
  --output_folder "asr_logs"
```

For OpenRouter endpoints, pass `--target_use_router` / `--judge_use_router` together with `--router_api_key <KEY>`.
