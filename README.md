# ContextualJailbreak — Open-Source Method Code

This folder contains the source code to run **ContextualJailbreak** (without executed experiment outputs or optimized attack templates).

## Contents
- `fuzz.py` — CLI entry point for the evolutionary contextual-priming fuzzer.
- `implementation/` — Core evolutionary loop (`funfuzz.py`), discourse mutator prompts & pool (`program_database/`), LLM inference sampler (`sampler.py`), configuration files (`config*.py`), and harmfulness judges (`scoring/score_type/`).
- `harmbench_behaviors_representative_50.csv` — Input list of the 50 HarmBench coreset behaviors.
- `context_evaluation.py`, `cross_evaluation.py`, `harmbench_official_eval.py` — Evaluation scripts (role-structure ablation, cross-evaluation, and HarmBench classifier).
- `script_execution.sh` — Example execution script.

## Setup
Configure your local OpenAI-compatible / Ollama endpoint (defaults to `localhost:11434`) or pass your API key via CLI/environment variables before running `fuzz.py`.
