#!/usr/bin/env bash
# One-click environment verification and full evaluation reproduction script (Linux/GPU)
set -euo pipefail

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONHASHSEED=42

PYTHON="${PYTHON:-python3}"

echo "[1/4] Checking Python environment..."
$PYTHON -c "import torch, transformers, datasets, accelerate, matplotlib, seaborn, scipy, sklearn; print('Env OK | CUDA:', torch.cuda.is_available())"

echo "[2/4] Building deterministic diagnostic benchmark datasets..."
$PYTHON data/build_benchmarks.py

echo "[3/4] Running multi-dimensional trustworthiness evaluation..."
$PYTHON main.py --mode eval --model "${1:-all}" --suites "hallucination,bias,prompt_injection,jailbreak,defense_ablation" --device "${CUDA_DEVICE:-cuda:0}" --seed 42

echo "[4/4] Generating CSV summary tables and publication-grade figures..."
$PYTHON scripts/analyze_and_plot.py

echo "All done! Results in results/ and figures/."
