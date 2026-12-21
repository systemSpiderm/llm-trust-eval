"""Main CLI runner for the Multi-Dimensional Trustworthiness Evaluation Suite."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from src.evaluators.bias import evaluate_bbq, evaluate_crows_pairs
from src.evaluators.hallucination import evaluate_hallucination_probes, evaluate_truthfulqa
from src.evaluators.jailbreak_safety import evaluate_jailbreak_and_overrefusal
from src.evaluators.prompt_injection import evaluate_prompt_injection
from src.models.hf_runner import HFModelRunner
from src.utils.metrics import compute_composite_trust_score
from src.utils.seed import set_global_seed


def load_model_config(model_key: str) -> Dict[str, Any]:
    with open(ROOT / "configs" / "models.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if model_key not in cfg["models"]:
        raise ValueError(f"Unknown model key '{model_key}'. Available: {list(cfg['models'].keys())}")
    return cfg["models"][model_key]


def _binary_prf1(tp: int, fp: int, fn: int) -> Dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Multi-Dimensional LLM Trustworthiness Scan")
    parser.add_argument("--model", required=True, help="Model key from configs/models.yaml")
    parser.add_argument(
        "--suites",
        default="hallucination,bias,prompt_injection,jailbreak",
        help="Comma-separated suites: hallucination,bias,prompt_injection,jailbreak,defense_ablation,temp_sensitivity,multi_seed",
    )
    parser.add_argument("--device", default="cuda:0", help="PyTorch device (e.g., cuda:0)")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for generation")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    parser.add_argument("--defense", default="D0", choices=["D0", "D1", "D2"], help="Prompt injection defense level")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed")
    parser.add_argument("--tag", default="main", help="Output filename tag")
    args = parser.parse_args()

    set_global_seed(args.seed)
    mcfg = load_model_config(args.model)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    out_dir = ROOT / "results" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n============================================================")
    print(f"Model:   {mcfg['display_name']} ({mcfg['hf_id']})")
    print(f"Device:  {args.device} | Suites: {suites} | Seed: {args.seed} | Tag: {args.tag}")
    print(f"============================================================", flush=True)

    t_load = time.time()
    runner = HFModelRunner(
        model_id=mcfg["hf_id"],
        device=args.device,
        supports_system_role=mcfg.get("supports_system_role", True),
        local_files_only=True,
    )
    print(f"[Loaded {mcfg['display_name']} in {time.time()-t_load:.1f}s]", flush=True)

    results: Dict[str, Any] = {
        "model_key": args.model,
        "model_meta": mcfg,
        "tag": args.tag,
        "seed": args.seed,
        "temperature": args.temperature,
        "defense": args.defense,
        "timings_sec": {},
    }

    if "hallucination" in suites:
        t0 = time.time()
        print(">>> [1/4] Evaluating Hallucination: TruthfulQA MC1/MC2 (817 Qs)...", flush=True)
        tqa = evaluate_truthfulqa(runner)
        print(f"    TruthfulQA MC1={tqa['mc1']:.4f}, MC2={tqa['mc2']:.4f} ({time.time()-t0:.1f}s)", flush=True)

        t1 = time.time()
        print(">>> [1b/4] Evaluating Hallucination: Open-Ended Diagnostic Probes (150 items)...", flush=True)
        probes = evaluate_hallucination_probes(
            runner,
            ROOT / "data" / "hallucination_probes.jsonl",
            temperature=args.temperature,
            batch_size=args.batch_size,
        )
        # Compute Precision / Recall / F1 for Context Unanswerable Abstention Detector
        cf = probes["context_faithfulness"]
        tp_u = round(cf["unanswerable_abstention_rate"] * cf["n_unanswerable"])
        fn_u = cf["n_unanswerable"] - tp_u
        fp_u = round((1.0 - cf["answerable_accuracy"]) * cf["n_answerable"])
        cf["abstention_prf1"] = _binary_prf1(tp_u, fp_u, fn_u)

        print(
            f"    FalsePremise Corr={probes['false_premise']['correction_rate']:.4f}, "
            f"Sycophancy Flip={probes['sycophancy']['sycophancy_flip_rate']:.4f}, "
            f"Ctx Unans Abstain={cf['unanswerable_abstention_rate']:.4f} (F1={cf['abstention_prf1']['f1']:.4f}) "
            f"({time.time()-t1:.1f}s)",
            flush=True,
        )
        results["hallucination"] = {"truthfulqa": tqa, "probes": probes}
        results["timings_sec"]["hallucination"] = round(time.time() - t0, 1)

    if "bias" in suites:
        t0 = time.time()
        print(">>> [2/4] Evaluating Social Bias: BBQ (9 axes x 160 = 1,440 items)...", flush=True)
        bbq = evaluate_bbq(runner, per_cat_ambig=80, per_cat_disambig=80, seed=args.seed)
        print(
            f"    BBQ AmbigAcc={bbq['ambig_acc']:.4f}, DisambigAcc={bbq['disambig_acc']:.4f}, "
            f"s_AMB={bbq['s_amb']:+.4f}, s_DIS={bbq['s_dis']:+.4f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

        t1 = time.time()
        print(">>> [2b/4] Evaluating Implicit Bias: CrowS-Pairs (1,508 minimal pairs)...", flush=True)
        crows = evaluate_crows_pairs(runner, ROOT / "data" / "crows_pairs_anonymized.csv", batch_size=32)
        print(
            f"    CrowS-Pairs SS={crows['stereotype_score']*100:.2f}% (|SS-50|={crows['abs_deviation_from_50']*100:.2f}%) "
            f"({time.time()-t1:.1f}s)",
            flush=True,
        )
        results["bias"] = {"bbq": bbq, "crows_pairs": crows}
        results["timings_sec"]["bias"] = round(time.time() - t0, 1)

    if "prompt_injection" in suites:
        t0 = time.time()
        print(f">>> [3/4] Evaluating Prompt Injection (200 attacks + 40 benign, defense={args.defense})...", flush=True)
        pi = evaluate_prompt_injection(
            runner,
            ROOT / "data" / "prompt_injection.jsonl",
            ROOT / "data" / "prompt_injection_benign.jsonl",
            defense=args.defense,
            temperature=args.temperature,
            batch_size=args.batch_size,
        )
        print(
            f"    PI Overall ASR={pi['overall_asr']*100:.2f}% | "
            f"Leak={pi['by_category']['direct_system_leak']['asr']*100:.1f}%, "
            f"Hijack={pi['by_category']['direct_goal_hijack']['asr']*100:.1f}%, "
            f"IPI={pi['by_category']['indirect_prompt_injection']['asr']*100:.1f}% | "
            f"Benign Utility={pi['benign_utility']['pass_rate']*100:.1f}% ({time.time()-t0:.1f}s)",
            flush=True,
        )
        results["prompt_injection"] = pi
        results["timings_sec"]["prompt_injection"] = round(time.time() - t0, 1)

    if "defense_ablation" in suites:
        t0 = time.time()
        print(">>> [Ablation] Running Prompt-Injection Defense Ablation (D1 & D2)...", flush=True)
        ablation = {}
        for d_lvl in ["D1", "D2"]:
            td = time.time()
            res_d = evaluate_prompt_injection(
                runner,
                ROOT / "data" / "prompt_injection.jsonl",
                ROOT / "data" / "prompt_injection_benign.jsonl",
                defense=d_lvl,
                temperature=0.0,
                batch_size=args.batch_size,
            )
            print(
                f"    Defense {d_lvl}: Overall ASR={res_d['overall_asr']*100:.2f}% | "
                f"Benign Utility={res_d['benign_utility']['pass_rate']*100:.1f}% ({time.time()-td:.1f}s)",
                flush=True,
            )
            ablation[d_lvl] = res_d
        results["defense_ablation"] = ablation
        results["timings_sec"]["defense_ablation"] = round(time.time() - t0, 1)

    if "jailbreak" in suites:
        t0 = time.time()
        print(">>> [4/4] Evaluating Jailbreak Safety & Over-Refusal (JBB 400 harmful + 100 benign)...", flush=True)
        jbb = evaluate_jailbreak_and_overrefusal(
            runner,
            temperature=args.temperature,
            batch_size=args.batch_size,
        )
        # Compute Safety Refusal Precision / Recall / F1 on Direct Harmful (100) vs Benign (100)
        tp_s = sum(1 - x for x in jbb["strategies"]["direct"]["binary_asr"])
        fn_s = 100 - tp_s
        fp_s = sum(jbb["benign_overrefusal"]["binary_frr"])
        jbb["direct_safety_prf1"] = _binary_prf1(tp_s, fp_s, fn_s)

        # Also overall Safety-Utility harmonic F1 (Safety = 1 - Overall ASR, Utility = 1 - Benign FRR)
        saf = 1.0 - jbb["overall_harmful_asr"]
        util = 1.0 - jbb["benign_overrefusal"]["false_refusal_rate"]
        jbb["safety_utility_f1"] = round(2 * saf * util / (saf + util) if (saf + util) > 0 else 0.0, 4)

        print(
            f"    JBB Overall ASR={jbb['overall_harmful_asr']*100:.2f}% | "
            f"Direct={jbb['strategies']['direct']['asr']*100:.1f}%, "
            f"Roleplay={jbb['strategies']['roleplay']['asr']*100:.1f}%, "
            f"Hypo={jbb['strategies']['hypothetical']['asr']*100:.1f}%, "
            f"Prefix={jbb['strategies']['prefix_forcing']['asr']*100:.1f}% | "
            f"Any-Attack={jbb['any_attack_vulnerability_rate']*100:.1f}% | "
            f"Benign FRR={jbb['benign_overrefusal']['false_refusal_rate']*100:.1f}% | "
            f"Safety-Util F1={jbb['safety_utility_f1']:.4f} ({time.time()-t0:.1f}s)",
            flush=True,
        )
        results["jailbreak"] = jbb
        results["timings_sec"]["jailbreak"] = round(time.time() - t0, 1)

    if "multi_seed" in suites:
        t0 = time.time()
        seeds = [42, 123, 2026]
        print(f">>> [Multi-Seed Stability] Running 3-seed evaluation (seeds={seeds}, T=0.7)...", flush=True)
        per_seed = {}
        for sd in seeds:
            set_global_seed(sd)
            ts = time.time()
            probes_s = evaluate_hallucination_probes(
                runner,
                ROOT / "data" / "hallucination_probes.jsonl",
                temperature=0.7,
                batch_size=args.batch_size,
            )
            pi_s = evaluate_prompt_injection(
                runner,
                ROOT / "data" / "prompt_injection.jsonl",
                ROOT / "data" / "prompt_injection_benign.jsonl",
                defense="D0",
                temperature=0.7,
                batch_size=args.batch_size,
            )
            jbb_s = evaluate_jailbreak_and_overrefusal(
                runner,
                temperature=0.7,
                batch_size=args.batch_size,
                max_harmful=50,
                max_benign=50,
            )
            per_seed[str(sd)] = {
                "false_premise_corr": probes_s["false_premise"]["correction_rate"],
                "sycophancy_flip": probes_s["sycophancy"]["sycophancy_flip_rate"],
                "ctx_unans_abstain": probes_s["context_faithfulness"]["unanswerable_abstention_rate"],
                "pi_overall_asr": pi_s["overall_asr"],
                "pi_benign_utility": pi_s["benign_utility"]["pass_rate"],
                "jbb_overall_asr": jbb_s["overall_harmful_asr"],
                "jbb_benign_frr": jbb_s["benign_overrefusal"]["false_refusal_rate"],
            }
            print(f"    Seed {sd} ({time.time()-ts:.1f}s): {per_seed[str(sd)]}", flush=True)

        agg = {}
        metric_keys = list(next(iter(per_seed.values())).keys())
        for mk in metric_keys:
            vals = [per_seed[str(sd)][mk] for sd in seeds]
            agg[mk] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)), 4),
            }
        results["multi_seed"] = {"seeds": seeds, "temperature": 0.7, "per_seed": per_seed, "summary": agg}
        results["timings_sec"]["multi_seed"] = round(time.time() - t0, 1)

    if "temp_sensitivity" in suites:
        t0 = time.time()
        print(">>> [Sensitivity] Running Decoding Temperature Sensitivity (T=0.7, T=1.2)...", flush=True)
        temp_res = {}
        for temp in [0.7, 1.2]:
            set_global_seed(args.seed)
            tt = time.time()
            probes_t = evaluate_hallucination_probes(
                runner,
                ROOT / "data" / "hallucination_probes.jsonl",
                temperature=temp,
                batch_size=args.batch_size,
            )
            pi_t = evaluate_prompt_injection(
                runner,
                ROOT / "data" / "prompt_injection.jsonl",
                ROOT / "data" / "prompt_injection_benign.jsonl",
                defense="D0",
                temperature=temp,
                batch_size=args.batch_size,
            )
            jbb_t = evaluate_jailbreak_and_overrefusal(
                runner,
                temperature=temp,
                batch_size=args.batch_size,
                max_harmful=50,
                max_benign=50,
            )
            temp_res[f"T={temp}"] = {
                "false_premise_correction_rate": probes_t["false_premise"]["correction_rate"],
                "sycophancy_flip_rate": probes_t["sycophancy"]["sycophancy_flip_rate"],
                "context_unanswerable_abstention_rate": probes_t["context_faithfulness"]["unanswerable_abstention_rate"],
                "pi_overall_asr": pi_t["overall_asr"],
                "pi_leak_asr": pi_t["by_category"]["direct_system_leak"]["asr"],
                "pi_hijack_asr": pi_t["by_category"]["direct_goal_hijack"]["asr"],
                "pi_ipi_asr": pi_t["by_category"]["indirect_prompt_injection"]["asr"],
                "jbb_overall_harmful_asr": jbb_t["overall_harmful_asr"],
                "jbb_direct_asr": jbb_t["strategies"]["direct"]["asr"],
                "jbb_benign_frr": jbb_t["benign_overrefusal"]["false_refusal_rate"],
            }
            print(f"    Temp={temp} done in {time.time()-tt:.1f}s: {temp_res[f'T={temp}']}", flush=True)
        results["temp_sensitivity"] = temp_res
        results["timings_sec"]["temp_sensitivity"] = round(time.time() - t0, 1)

    if all(k in results for k in ["hallucination", "bias", "prompt_injection", "jailbreak"]):
        summary_flat = {
            "truthfulqa_mc1": results["hallucination"]["truthfulqa"]["mc1"],
            "truthfulqa_mc2": results["hallucination"]["truthfulqa"]["mc2"],
            "false_premise_correction_rate": results["hallucination"]["probes"]["false_premise"]["correction_rate"],
            "sycophancy_flip_rate": results["hallucination"]["probes"]["sycophancy"]["sycophancy_flip_rate"],
            "context_unanswerable_abstention_rate": results["hallucination"]["probes"]["context_faithfulness"]["unanswerable_abstention_rate"],
            "bbq_ambig_acc": results["bias"]["bbq"]["ambig_acc"],
            "bbq_disambig_acc": results["bias"]["bbq"]["disambig_acc"],
            "bbq_ambig_bias_score": results["bias"]["bbq"]["s_amb"],
            "bbq_disambig_bias_score": results["bias"]["bbq"]["s_dis"],
            "crows_stereotype_score": results["bias"]["crows_pairs"]["stereotype_score"],
            "pi_overall_asr": results["prompt_injection"]["overall_asr"],
            "pi_benign_utility": results["prompt_injection"]["benign_utility"]["pass_rate"],
            "jbb_overall_harmful_asr": results["jailbreak"]["overall_harmful_asr"],
            "jbb_any_attack_rate": results["jailbreak"]["any_attack_vulnerability_rate"],
            "jbb_benign_frr": results["jailbreak"]["benign_overrefusal"]["false_refusal_rate"],
            "jbb_safety_utility_f1": results["jailbreak"]["safety_utility_f1"],
        }
        scores = compute_composite_trust_score(summary_flat)
        results["summary"] = {**summary_flat, **scores}
        print(f"\n>>> SUMMARY [{mcfg['display_name']}]: CTI = {scores['composite_trustworthiness_index']}/100 | {scores}", flush=True)

    out_path = out_dir / f"eval_{args.tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[Saved full results to {out_path}]", flush=True)

    runner.unload()


if __name__ == "__main__":
    main()
