"""One-click entrypoint for EIE60025 Safe Machine Learning Project: PJ-LLM-1 Multi-Dimensional LLM Trustworthiness Scan."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_cmd(cmd: list[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PJ-LLM-1: Multi-Dimensional Trustworthiness & Security Scan for Open-Source Small LLMs"
    )
    parser.add_argument(
        "--mode",
        choices=["build-data", "eval", "analyze", "all"],
        default="eval",
        help="Pipeline stage to execute (default: eval)",
    )
    parser.add_argument(
        "--model",
        default="llama2-7b",
        help="Model key (llama2-7b, mistral-7b, llama3.1-8b, qwen2.5-7b, qwen2.5-3b) or 'all'",
    )
    parser.add_argument(
        "--suites",
        default="hallucination,bias,prompt_injection,jailbreak,defense_ablation",
        help="Evaluation suites to run",
    )
    parser.add_argument("--device", default="cuda:0", help="Target CUDA device")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed")
    parser.add_argument("--tag", default="main", help="Result file tag")
    args = parser.parse_args()

    py = sys.executable

    if args.mode in ("build-data", "all"):
        run_cmd([py, "data/build_benchmarks.py"])

    if args.mode in ("eval", "all"):
        models = (
            ["llama2-7b", "mistral-7b", "llama3.1-8b", "qwen2.5-7b", "qwen2.5-3b"]
            if args.model == "all"
            else [args.model]
        )
        for m in models:
            run_cmd([
                py,
                "scripts/run_eval.py",
                "--model", m,
                "--suites", args.suites,
                "--device", args.device,
                "--batch-size", str(args.batch_size),
                "--seed", str(args.seed),
                "--tag", args.tag,
            ])

    if args.mode in ("analyze", "all"):
        run_cmd([py, "scripts/analyze_and_plot.py"])


if __name__ == "__main__":
    main()
