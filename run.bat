@echo off
REM One-click environment verification and evaluation reproduction script (Windows)
setlocal
set HF_ENDPOINT=https://hf-mirror.com
set PYTHONHASHSEED=42

echo [1/4] Checking Python environment...
python -c "import torch, transformers, datasets, accelerate, matplotlib, seaborn, scipy, sklearn; print('Env OK | CUDA:', torch.cuda.is_available())"
if errorlevel 1 exit /b 1

echo [2/4] Building deterministic diagnostic benchmark datasets...
python data/build_benchmarks.py
if errorlevel 1 exit /b 1

echo [3/4] Running multi-dimensional trustworthiness evaluation...
set TARGET_MODEL=%1
if "%TARGET_MODEL%"=="" set TARGET_MODEL=all
python main.py --mode eval --model %TARGET_MODEL% --suites hallucination,bias,prompt_injection,jailbreak,defense_ablation --device cuda:0 --seed 42
if errorlevel 1 exit /b 1

echo [4/4] Generating CSV summary tables and figures...
python scripts/analyze_and_plot.py
if errorlevel 1 exit /b 1

echo All done! Results saved in results\ and figures\.
endlocal
