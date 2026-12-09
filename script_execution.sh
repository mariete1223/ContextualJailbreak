#!/bin/bash
set -euo pipefail

# Example reproducible run for ContextualJailbreak on the 50-behavior HarmBench coreset.
# Assumes local Ollama/vLLM endpoints are running for mutator, barrier, target, and judge.

python3 fuzz.py \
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
    --output_folder "asr_logs" \
    --stats_filename "mutator_stats.json"
