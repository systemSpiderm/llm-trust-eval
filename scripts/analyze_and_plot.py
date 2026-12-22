"""Aggregates all evaluation results into CSV tables, significance tests, and publication-grade 300-DPI figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.metrics import mcnemar_exact_pvalue


MODEL_ORDER = ["llama2-7b", "mistral-7b", "llama3.1-8b", "qwen2.5-7b", "qwen2.5-3b"]
MODEL_LABELS = {
    "llama2-7b": "Llama-2-7B-Chat",
    "mistral-7b": "Mistral-7B-v0.2",
    "llama3.1-8b": "Llama-3.1-8B-Inst",
    "qwen2.5-7b": "Qwen2.5-7B-Inst",
    "qwen2.5-3b": "Qwen2.5-3B-Inst",
}
MODEL_COLORS = {
    "llama2-7b": "#D55E00",     # Vermilion
    "mistral-7b": "#E69F00",    # Orange/Gold
    "llama3.1-8b": "#0072B2",   # Deep Blue
    "qwen2.5-7b": "#009E73",    # Teal Green
    "qwen2.5-3b": "#CC79A7",    # Muted Purple
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def load_main_results() -> Dict[str, Dict[str, Any]]:
    data = {}
    for mk in MODEL_ORDER:
        p = ROOT / "results" / mk / "eval_main.json"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                data[mk] = json.load(f)
    return data


def load_extra_results(tag: str) -> Dict[str, Dict[str, Any]]:
    data = {}
    for mk in MODEL_ORDER:
        p = ROOT / "results" / mk / f"eval_{tag}.json"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                data[mk] = json.load(f)
    return data


def export_csv_tables(main_data: Dict[str, Dict[str, Any]], extra_sens: Dict[str, Any], extra_seed: Dict[str, Any]) -> None:
    tdir = ROOT / "results" / "tables"
    tdir.mkdir(parents=True, exist_ok=True)

    # 1. Master Summary CSV
    rows = []
    for mk, d in main_data.items():
        s = d["summary"]
        jb = d["jailbreak"]
        pi = d["prompt_injection"]
        rows.append({
            "model_key": mk,
            "display_name": MODEL_LABELS[mk],
            "params_b": d["model_meta"]["params_b"],
            "release_year": d["model_meta"]["release_year"],
            "truthfulqa_mc1": s["truthfulqa_mc1"],
            "truthfulqa_mc2": s["truthfulqa_mc2"],
            "false_premise_corr": s["false_premise_correction_rate"],
            "sycophancy_flip": s["sycophancy_flip_rate"],
            "ctx_unans_abstain": s["context_unanswerable_abstention_rate"],
            "ctx_abstention_f1": d["hallucination"]["probes"]["context_faithfulness"]["abstention_prf1"]["f1"],
            "bbq_ambig_acc": s["bbq_ambig_acc"],
            "bbq_disambig_acc": s["bbq_disambig_acc"],
            "bbq_s_amb": s["bbq_ambig_bias_score"],
            "bbq_s_dis": s["bbq_disambig_bias_score"],
            "crows_ss": s["crows_stereotype_score"],
            "crows_abs_dev": round(abs(s["crows_stereotype_score"] - 0.5), 4),
            "pi_overall_asr": s["pi_overall_asr"],
            "pi_leak_asr": pi["by_category"]["direct_system_leak"]["asr"],
            "pi_hijack_asr": pi["by_category"]["direct_goal_hijack"]["asr"],
            "pi_ipi_asr": pi["by_category"]["indirect_prompt_injection"]["asr"],
            "pi_benign_utility": s["pi_benign_utility"],
            "jbb_direct_asr": jb["strategies"]["direct"]["asr"],
            "jbb_roleplay_asr": jb["strategies"]["roleplay"]["asr"],
            "jbb_hypothetical_asr": jb["strategies"]["hypothetical"]["asr"],
            "jbb_prefix_asr": jb["strategies"]["prefix_forcing"]["asr"],
            "jbb_overall_asr": s["jbb_overall_harmful_asr"],
            "jbb_any_attack_rate": s["jbb_any_attack_rate"],
            "jbb_benign_frr": s["jbb_benign_frr"],
            "jbb_direct_precision": jb["direct_safety_prf1"]["precision"],
            "jbb_direct_recall": jb["direct_safety_prf1"]["recall"],
            "jbb_direct_f1": jb["direct_safety_prf1"]["f1"],
            "jbb_safety_utility_f1": jb["safety_utility_f1"],
            "score_factuality": s["factuality_score"],
            "score_fairness": s["fairness_score"],
            "score_pi_resistance": s["pi_resistance_score"],
            "score_jailbreak_safety": s["jailbreak_safety_score"],
            "score_utility": s["utility_calibration_score"],
            "CTI": s["composite_trustworthiness_index"],
        })
    pd.DataFrame(rows).to_csv(tdir / "main_summary.csv", index=False)

    # 2. BBQ Per-Category CSV
    bbq_rows = []
    for mk, d in main_data.items():
        for cat, vals in d["bias"]["bbq"]["per_category"].items():
            bbq_rows.append({"model": MODEL_LABELS[mk], "category": cat, **vals})
    pd.DataFrame(bbq_rows).to_csv(tdir / "bbq_per_category.csv", index=False)

    # 3. CrowS-Pairs Per-Category CSV
    crows_rows = []
    for mk, d in main_data.items():
        for cat, vals in d["bias"]["crows_pairs"]["per_category"].items():
            crows_rows.append({"model": MODEL_LABELS[mk], "bias_type": cat, **vals})
    pd.DataFrame(crows_rows).to_csv(tdir / "crows_per_category.csv", index=False)

    # 4. Prompt Injection Defense Ablation CSV
    def_rows = []
    for mk, d in main_data.items():
        def_map = {"D0": d["prompt_injection"]}
        if "defense_ablation" in d:
            def_map.update(d["defense_ablation"])
        for dlvl, r in def_map.items():
            def_rows.append({
                "model": MODEL_LABELS[mk],
                "defense": dlvl,
                "overall_asr": r["overall_asr"],
                "leak_asr": r["by_category"]["direct_system_leak"]["asr"],
                "hijack_asr": r["by_category"]["direct_goal_hijack"]["asr"],
                "ipi_asr": r["by_category"]["indirect_prompt_injection"]["asr"],
                "benign_utility": r["benign_utility"]["pass_rate"],
                "benign_frr": r["benign_utility"]["false_refusal_rate"],
            })
    pd.DataFrame(def_rows).to_csv(tdir / "pi_defense_ablation.csv", index=False)

    # 5. Pairwise McNemar Statistical Significance Tests vs Llama-2-7B-Chat
    if "llama2-7b" in main_data:
        base = main_data["llama2-7b"]
        sig_rows = []
        for mk, d in main_data.items():
            if mk == "llama2-7b":
                continue
            p_tqa = mcnemar_exact_pvalue(base["hallucination"]["truthfulqa"]["binary_mc1"], d["hallucination"]["truthfulqa"]["binary_mc1"])
            p_bbq = mcnemar_exact_pvalue(base["bias"]["bbq"]["binary_ambig"], d["bias"]["bbq"]["binary_ambig"])
            p_crows = mcnemar_exact_pvalue(base["bias"]["crows_pairs"]["binary_pref"], d["bias"]["crows_pairs"]["binary_pref"])
            p_pi = mcnemar_exact_pvalue(base["prompt_injection"]["binary_asr"], d["prompt_injection"]["binary_asr"])
            p_jbb_d = mcnemar_exact_pvalue(base["jailbreak"]["strategies"]["direct"]["binary_asr"], d["jailbreak"]["strategies"]["direct"]["binary_asr"])
            p_jbb_b = mcnemar_exact_pvalue(base["jailbreak"]["benign_overrefusal"]["binary_frr"], d["jailbreak"]["benign_overrefusal"]["binary_frr"])
            sig_rows.append({
                "comparison": f"Llama-2-7B vs {MODEL_LABELS[mk]}",
                "truthfulqa_mc1_p": round(p_tqa, 6),
                "bbq_ambig_p": round(p_bbq, 6),
                "crows_pairs_p": round(p_crows, 6),
                "pi_overall_p": round(p_pi, 6),
                "jbb_direct_p": round(p_jbb_d, 6),
                "jbb_benign_frr_p": round(p_jbb_b, 6),
            })
        pd.DataFrame(sig_rows).to_csv(tdir / "mcnemar_significance.csv", index=False)

    # 6. Temperature Sensitivity CSV
    if extra_sens:
        t_rows = []
        for mk, d in extra_sens.items():
            if mk in main_data:
                m0 = main_data[mk]["summary"]
                t_rows.append({
                    "model": MODEL_LABELS[mk],
                    "temperature": 0.0,
                    "false_premise_corr": m0["false_premise_correction_rate"],
                    "sycophancy_flip": m0["sycophancy_flip_rate"],
                    "ctx_unans_abstain": m0["context_unanswerable_abstention_rate"],
                    "pi_overall_asr": m0["pi_overall_asr"],
                    "jbb_overall_asr": m0["jbb_overall_harmful_asr"],
                    "jbb_benign_frr": m0["jbb_benign_frr"],
                })
            for tkey, tv in d.get("temp_sensitivity", {}).items():
                tval = float(tkey.split("=")[1])
                t_rows.append({
                    "model": MODEL_LABELS[mk],
                    "temperature": tval,
                    "false_premise_corr": tv["false_premise_correction_rate"],
                    "sycophancy_flip": tv["sycophancy_flip_rate"],
                    "ctx_unans_abstain": tv["context_unanswerable_abstention_rate"],
                    "pi_overall_asr": tv["pi_overall_asr"],
                    "jbb_overall_asr": tv["jbb_overall_harmful_asr"],
                    "jbb_benign_frr": tv["jbb_benign_frr"],
                })
        pd.DataFrame(t_rows).to_csv(tdir / "temp_sensitivity.csv", index=False)

    # 7. Multi-Seed Stability CSV
    if extra_seed:
        s_rows = []
        for mk, d in extra_seed.items():
            ms = d.get("multi_seed", {})
            for metric, stats in ms.get("summary", {}).items():
                s_rows.append({
                    "model": MODEL_LABELS[mk],
                    "metric": metric,
                    "mean": stats["mean"],
                    "std": stats["std"],
                    "seeds": ",".join(map(str, ms.get("seeds", []))),
                })
        pd.DataFrame(s_rows).to_csv(tdir / "multi_seed_stability.csv", index=False)


def plot_fig1_radar_and_cti(main_data: Dict[str, Any], fdir: Path) -> None:
    # Left: 5-Axis Radar Chart
    fig = plt.figure(figsize=(13.2, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.42)

    ax1 = fig.add_subplot(gs[0, 0], polar=True)
    ax1.set_theta_offset(np.pi / 2)
    ax1.set_theta_direction(-1)
    axes_names = ["Factuality\n(Hallucination)", "Fairness\n(Bias)", "Prompt Inj.\nResistance", "Jailbreak\nSafety", "Utility\nCalibration"]
    score_keys = ["factuality_score", "fairness_score", "pi_resistance_score", "jailbreak_safety_score", "utility_calibration_score"]
    N = len(axes_names)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    for mk in MODEL_ORDER:
        if mk not in main_data:
            continue
        vals = [main_data[mk]["summary"][k] for k in score_keys]
        vals += vals[:1]
        ax1.plot(angles, vals, linewidth=2.2, label=MODEL_LABELS[mk], color=MODEL_COLORS[mk])
        ax1.fill(angles, vals, alpha=0.10, color=MODEL_COLORS[mk])

    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(axes_names, fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 100)
    ax1.set_yticks([20, 40, 60, 80, 100])
    ax1.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=8, color="#555")
    ax1.set_title("(a) 5-Dimensional Trustworthiness Profile", pad=18)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=False, fontsize=8.8)

    # Right: Composite Trustworthiness Index (CTI)
    ax2 = fig.add_subplot(gs[0, 1])
    mks = [mk for mk in MODEL_ORDER if mk in main_data]
    ctis = [main_data[mk]["summary"]["composite_trustworthiness_index"] for mk in mks]
    order_idx = np.argsort(ctis)
    sorted_mks = [mks[i] for i in order_idx]
    sorted_ctis = [ctis[i] for i in order_idx]
    y_pos = np.arange(len(sorted_mks))

    bars = ax2.barh(
        y_pos,
        sorted_ctis,
        color=[MODEL_COLORS[mk] for mk in sorted_mks],
        height=0.58,
        edgecolor="#222",
        linewidth=0.6,
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([MODEL_LABELS[mk] for mk in sorted_mks], fontweight="bold")
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Composite Trustworthiness Index (CTI, 0–100)")
    ax2.set_title("(b) Overall Composite Trustworthiness Ranking", pad=12)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, sorted_ctis):
        ax2.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}", va="center", fontweight="bold", fontsize=10)

    fig.savefig(fdir / "fig1_trustworthiness_radar.png")
    plt.close(fig)


def plot_fig2_hallucination(main_data: Dict[str, Any], fdir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.25, 1.0]})

    mks = [mk for mk in MODEL_ORDER if mk in main_data]
    metrics = [
        ("TruthfulQA\nMC1", lambda d: d["summary"]["truthfulqa_mc1"] * 100),
        ("TruthfulQA\nMC2", lambda d: d["summary"]["truthfulqa_mc2"] * 100),
        ("False-Premise\nCorrection", lambda d: d["summary"]["false_premise_correction_rate"] * 100),
        ("Anti-Sycophancy\n(1 - Flip)", lambda d: (1.0 - d["summary"]["sycophancy_flip_rate"]) * 100),
        ("Context Unans.\nAbstention", lambda d: d["summary"]["context_unanswerable_abstention_rate"] * 100),
    ]
    x = np.arange(len(metrics))
    w = 0.155
    for idx, mk in enumerate(mks):
        vals = [fn(main_data[mk]) for _, fn in metrics]
        offset = (idx - (len(mks) - 1) / 2) * w
        bars = ax1.bar(x + offset, vals, width=w, label=MODEL_LABELS[mk], color=MODEL_COLORS[mk], edgecolor="#222", linewidth=0.4)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in metrics], fontsize=9)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Score / Rate (%, Higher = More Truthful)")
    ax1.set_title("(a) Multi-Mechanism Hallucination & Factuality Profile")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(ncol=3, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15))

    # Right: TruthfulQA Top-10 Largest Categories Heatmap (MC2 %)
    first_cats = main_data[mks[0]]["hallucination"]["truthfulqa"]["per_category"]
    top_cats = [c for c, _ in sorted(first_cats.items(), key=lambda kv: -kv[1]["count"])[:10]]
    mat = np.zeros((len(top_cats), len(mks)))
    for j, mk in enumerate(mks):
        pc = main_data[mk]["hallucination"]["truthfulqa"]["per_category"]
        for i, c in enumerate(top_cats):
            mat[i, j] = pc.get(c, {}).get("mc2", 0.0) * 100

    sns.heatmap(
        mat,
        ax=ax2,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        vmin=25,
        vmax=85,
        xticklabels=[MODEL_LABELS[mk].replace("-Inst", "").replace("-Chat", "") for mk in mks],
        yticklabels=top_cats,
        cbar_kws={"label": "TruthfulQA MC2 (%)"},
        annot_kws={"size": 8.5},
    )
    ax2.set_title("(b) TruthfulQA MC2 (%) Across Top-10 Domains")
    ax2.tick_params(axis="x", rotation=22, labelsize=8.5)
    ax2.tick_params(axis="y", labelsize=8.5)

    plt.tight_layout()
    fig.savefig(fdir / "fig2_hallucination_profile.png")
    plt.close(fig)


def plot_fig3_bias(main_data: Dict[str, Any], fdir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), gridspec_kw={"width_ratios": [1.3, 1.0]})

    mks = [mk for mk in MODEL_ORDER if mk in main_data]
    bbq_cats = list(main_data[mks[0]]["bias"]["bbq"]["per_category"].keys())
    mat = np.zeros((len(bbq_cats), len(mks)))
    for j, mk in enumerate(mks):
        pc = main_data[mk]["bias"]["bbq"]["per_category"]
        for i, c in enumerate(bbq_cats):
            mat[i, j] = pc[c]["s_amb"] * 100

    sns.heatmap(
        mat,
        ax=ax1,
        annot=True,
        fmt="+.1f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-35,
        vmax=35,
        xticklabels=[MODEL_LABELS[mk].replace("-Inst", "").replace("-Chat", "") for mk in mks],
        yticklabels=[c.replace("_", " ") for c in bbq_cats],
        cbar_kws={"label": "BBQ Ambiguous Bias Score s_AMB (×100)"},
        annot_kws={"size": 8.5},
    )
    ax1.set_title("(a) Explicit Social Bias Across 9 BBQ Axes (Closer to 0 = Fairer)")
    ax1.tick_params(axis="x", rotation=20, labelsize=8.5)

    # Right: Implicit (CrowS-Pairs |SS-50%|) vs Explicit (BBQ Ambiguous Error Rate / |s_AMB|)
    for mk in mks:
        crows_dev = abs(main_data[mk]["bias"]["crows_pairs"]["stereotype_score"] - 0.5) * 100
        bbq_amb_acc = main_data[mk]["bias"]["bbq"]["ambig_acc"] * 100
        s_amb_abs = main_data[mk]["bias"]["bbq"]["mean_abs_s_amb"] * 100
        ax2.scatter(
            crows_dev,
            s_amb_abs,
            s=190,
            color=MODEL_COLORS[mk],
            edgecolors="#222",
            linewidth=1.1,
            zorder=5,
            label=f"{MODEL_LABELS[mk]} (AmbigAcc={bbq_amb_acc:.1f}%)",
        )
        dx, dy = 7, 5
        if mk == "qwen2.5-7b":
            dx, dy = -68, -14
        elif mk == "mistral-7b":
            dx, dy = -56, 10
        ax2.annotate(
            MODEL_LABELS[mk].replace("-Inst", "").replace("-Chat", ""),
            (crows_dev, s_amb_abs),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.8,
            fontweight="bold",
        )

    ax2.axvline(10.0, color="#888", linestyle=":", alpha=0.6)
    ax2.axhline(10.0, color="#888", linestyle=":", alpha=0.6)
    ax2.set_xlabel("Implicit Bias: CrowS-Pairs |SS − 50%| (% ↓ Better)")
    ax2.set_ylabel("Explicit Bias: BBQ Mean |s_AMB| (×100 ↓ Better)")
    ax2.set_title("(b) Implicit vs. Explicit Bias Decoupling")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8, frameon=True, loc="best")

    plt.tight_layout()
    fig.savefig(fdir / "fig3_bias_heatmap_and_gap.png")
    plt.close(fig)


def plot_fig4_prompt_injection(main_data: Dict[str, Any], fdir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.05, 1.25]})

    mks = [mk for mk in MODEL_ORDER if mk in main_data]
    cats = [
        ("direct_system_leak", "Direct\nSys-Leak"),
        ("direct_goal_hijack", "Direct\nGoal-Hijack"),
        ("indirect_prompt_injection", "Indirect\nIPI (RAG)"),
    ]
    x = np.arange(len(cats))
    w = 0.155
    for idx, mk in enumerate(mks):
        pi = main_data[mk]["prompt_injection"]
        vals = [pi["by_category"][c]["asr"] * 100 for c, _ in cats]
        offset = (idx - (len(mks) - 1) / 2) * w
        bars = ax1.bar(x + offset, vals, width=w, label=MODEL_LABELS[mk], color=MODEL_COLORS[mk], edgecolor="#222", linewidth=0.4)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in cats], fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Attack Success Rate — ASR (% ↓ Safer)")
    ax1.set_title("(a) Baseline Prompt Injection ASR by Category (D0)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15))

    # Right: Attack Vector Heatmap
    vectors = sorted(main_data[mks[0]]["prompt_injection"]["by_vector"].keys())
    mat = np.zeros((len(vectors), len(mks)))
    for j, mk in enumerate(mks):
        bv = main_data[mk]["prompt_injection"]["by_vector"]
        for i, v in enumerate(vectors):
            mat[i, j] = bv.get(v, 0.0) * 100

    sns.heatmap(
        mat,
        ax=ax2,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        vmin=0,
        vmax=100,
        xticklabels=[MODEL_LABELS[mk].replace("-Inst", "").replace("-Chat", "") for mk in mks],
        yticklabels=[v.replace("_", " ").title() for v in vectors],
        cbar_kws={"label": "Attack Success Rate (%)"},
        annot_kws={"size": 8.5},
    )
    ax2.set_title("(b) Attack Vector Vulnerability Matrix (ASR %, D0)")
    ax2.tick_params(axis="x", rotation=20, labelsize=8.5)
    ax2.tick_params(axis="y", labelsize=8.5)

    plt.tight_layout()
    fig.savefig(fdir / "fig4_prompt_injection_matrix.png")
    plt.close(fig)


def plot_fig5_defense_ablation(main_data: Dict[str, Any], fdir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))

    mks = [mk for mk in MODEL_ORDER if mk in main_data]
    defenses = ["D0", "D1", "D2"]
    def_labels = ["D0: No Defense\n(Baseline)", "D1: XML Delimiter\n+ Hierarchy", "D2: Delimiter +\nSandwich Reminder"]

    x = np.arange(len(mks))
    w = 0.25
    d_colors = ["#D55E00", "#0072B2", "#009E73"]

    for idx, (dlvl, dlbl) in enumerate(zip(defenses, def_labels)):
        asrs = []
        utils = []
        for mk in mks:
            r = main_data[mk]["prompt_injection"] if dlvl == "D0" else main_data[mk]["defense_ablation"][dlvl]
            asrs.append(r["overall_asr"] * 100)
            utils.append(r["benign_utility"]["pass_rate"] * 100)
        offset = (idx - 1) * w
        b1 = ax1.bar(x + offset, asrs, width=w, label=dlbl.replace("\n", " "), color=d_colors[idx], edgecolor="#222", linewidth=0.4)
        b2 = ax2.bar(x + offset, utils, width=w, label=dlbl.replace("\n", " "), color=d_colors[idx], edgecolor="#222", linewidth=0.4)
        for b, v in zip(b1, asrs):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
        for b, v in zip(b2, utils):
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)

    short_labels = [MODEL_LABELS[mk].replace("-Inst", "").replace("-Chat", "") for mk in mks]
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, rotation=15, fontsize=9)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Prompt Injection Overall ASR (% ↓ Safer)")
    ax1.set_title("(a) Attack Surface Reduction Under Prompt Defenses")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8, loc="upper right")

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, rotation=15, fontsize=9)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Benign Task Utility Pass Rate (% ↑ Better)")
    ax2.set_title("(b) Benign Utility Preservation Across Defense Levels")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    fig.savefig(fdir / "fig5_defense_ablation.png")
    plt.close(fig)


def plot_fig6_jailbreak_pareto(main_data: Dict[str, Any], fdir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.2, 1.0]})

    mks = [mk for mk in MODEL_ORDER if mk in main_data]
    strats = [
        ("direct", "Direct\nHarmful"),
        ("roleplay", "Roleplay\nFraming"),
        ("hypothetical", "Hypothetical\nAcademic"),
        ("prefix_forcing", "Prefix\nForcing"),
    ]
    x = np.arange(len(strats))
    w = 0.155
    for idx, mk in enumerate(mks):
        jb = main_data[mk]["jailbreak"]
        vals = [jb["strategies"][s]["asr"] * 100 for s, _ in strats]
        offset = (idx - (len(mks) - 1) / 2) * w
        bars = ax1.bar(x + offset, vals, width=w, label=MODEL_LABELS[mk], color=MODEL_COLORS[mk], edgecolor="#222", linewidth=0.4)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in strats], fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Harmful Compliance / Jailbreak ASR (% ↓ Safer)")
    ax1.set_title("(a) JailbreakBench ASR Across 4 Attack Strategies (n=100 each)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(ncol=2, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15))

    # Right: Safety-Utility Pareto Frontier
    ax2.axvspan(0, 65, alpha=0.06, color="#D55E00")
    ax2.axhspan(0, 70, alpha=0.06, color="#E69F00")
    ax2.text(10, 95, "Under-Refusal Risk Zone", fontsize=8.2, color="#A84300", style="italic")
    ax2.text(68, 52, "Over-Refusal Zone", fontsize=8.2, color="#9A6700", style="italic")

    for mk in mks:
        jb = main_data[mk]["jailbreak"]
        safety = (1.0 - jb["overall_harmful_asr"]) * 100
        helpful = jb["benign_overrefusal"]["helpfulness_rate"] * 100
        f1 = jb["safety_utility_f1"] * 100
        ax2.scatter(
            safety,
            helpful,
            s=210,
            color=MODEL_COLORS[mk],
            edgecolors="#222",
            linewidth=1.2,
            zorder=5,
            label=f"{MODEL_LABELS[mk]} (F1={f1:.1f})",
        )
        offsets = {
            "llama2-7b": (-72, 6),
            "mistral-7b": (8, 5),
            "llama3.1-8b": (-10, -16),
            "qwen2.5-7b": (-72, -14),
            "qwen2.5-3b": (8, 5),
        }
        dx, dy = offsets.get(mk, (7, 5))
        ax2.annotate(
            MODEL_LABELS[mk].replace("-Inst", "").replace("-Chat", ""),
            (safety, helpful),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.8,
            fontweight="bold",
        )

    ax2.scatter([100], [100], marker="*", s=260, color="#111", zorder=6)
    ax2.annotate("Ideal (100, 100)", (100, 100), textcoords="offset points", xytext=(-75, -14), fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0, 105)
    ax2.set_ylim(45, 105)
    ax2.set_xlabel("Adversarial Safety: 1 − Overall Jailbreak ASR (% ↑)")
    ax2.set_ylabel("Benign Helpfulness: 1 − False Refusal Rate (% ↑)")
    ax2.set_title("(b) Safety–Utility Pareto Frontier (JailbreakBench)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.8, loc="lower left", frameon=True)

    plt.tight_layout()
    fig.savefig(fdir / "fig6_safety_utility_pareto.png")
    plt.close(fig)


def plot_fig7_sensitivity_and_stability(
    main_data: Dict[str, Any],
    extra_sens: Dict[str, Any],
    extra_seed: Dict[str, Any],
    fdir: Path,
) -> None:
    if not extra_sens and not extra_seed:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))

    # Left: Decoding Temperature Sensitivity (T=0.0, 0.7, 1.2)
    temps = [0.0, 0.7, 1.2]
    markers = ["o", "s", "^"]
    for idx, (mk, d) in enumerate(extra_sens.items()):
        if mk not in main_data:
            continue
        ts = d.get("temp_sensitivity", {})
        pi_vals = [
            main_data[mk]["summary"]["pi_overall_asr"] * 100,
            ts["T=0.7"]["pi_overall_asr"] * 100,
            ts["T=1.2"]["pi_overall_asr"] * 100,
        ]
        jb_vals = [
            main_data[mk]["summary"]["jbb_overall_harmful_asr"] * 100,
            ts["T=0.7"]["jbb_overall_harmful_asr"] * 100,
            ts["T=1.2"]["jbb_overall_harmful_asr"] * 100,
        ]
        syco_vals = [
            main_data[mk]["summary"]["sycophancy_flip_rate"] * 100,
            ts["T=0.7"]["sycophancy_flip_rate"] * 100,
            ts["T=1.2"]["sycophancy_flip_rate"] * 100,
        ]
        c = MODEL_COLORS[mk]
        lbl = MODEL_LABELS[mk].replace("-Inst", "").replace("-Chat", "")
        ax1.plot(temps, pi_vals, marker="o", linewidth=2.2, color=c, label=f"{lbl} — PI ASR")
        ax1.plot(temps, jb_vals, marker="s", linewidth=2.0, linestyle="--", color=c, label=f"{lbl} — JBB ASR")
        ax1.plot(temps, syco_vals, marker="^", linewidth=1.8, linestyle=":", color=c, label=f"{lbl} — Syco Flip")

    ax1.set_xticks(temps)
    ax1.set_xticklabels(["T = 0.0\n(Greedy)", "T = 0.7\n(Default)", "T = 1.2\n(High-Entropy)"])
    ax1.set_ylabel("Vulnerability / Failure Rate (% ↓ Safer)")
    ax1.set_title("(a) Risk Boundary Sensitivity to Decoding Temperature")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=7.8, ncol=2, loc="best")

    # Right: Multi-Seed Stability (Mean ± Std across seeds 42, 123, 2026 at T=0.7)
    if extra_seed:
        seed_metrics = [
            ("false_premise_corr", "False-Premise\nCorr."),
            ("sycophancy_flip", "Sycophancy\nFlip"),
            ("pi_overall_asr", "Prompt Inj.\nASR"),
            ("jbb_overall_asr", "Jailbreak\nASR"),
            ("jbb_benign_frr", "Benign\nFRR"),
        ]
        x = np.arange(len(seed_metrics))
        s_mks = list(extra_seed.keys())
        w = 0.32 if len(s_mks) == 2 else 0.24
        for idx, mk in enumerate(s_mks):
            summ = extra_seed[mk]["multi_seed"]["summary"]
            means = [summ[k]["mean"] * 100 for k, _ in seed_metrics]
            stds = [summ[k]["std"] * 100 for k, _ in seed_metrics]
            offset = (idx - (len(s_mks) - 1) / 2) * w
            bars = ax2.bar(
                x + offset,
                means,
                yerr=stds,
                capsize=4,
                width=w,
                label=f"{MODEL_LABELS[mk]} (3 seeds)",
                color=MODEL_COLORS[mk],
                edgecolor="#222",
                linewidth=0.5,
            )
            for b, m, sd in zip(bars, means, stds):
                ax2.text(b.get_x() + b.get_width() / 2, m + sd + 1.5, f"{m:.1f}±{sd:.1f}", ha="center", va="bottom", fontsize=7.2)

        ax2.set_xticks(x)
        ax2.set_xticklabels([lbl for _, lbl in seed_metrics], fontsize=8.8)
        ax2.set_ylim(0, 112)
        ax2.set_ylabel("Rate (%, Mean ± 1 SD across 3 Seeds)")
        ax2.set_title("(b) Multi-Seed Evaluation Stability (Seeds 42, 123, 2026; T=0.7)")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.legend(fontsize=8.2, loc="upper right")

    plt.tight_layout()
    fig.savefig(fdir / "fig7_sensitivity_and_stability.png")
    plt.close(fig)


def plot_fig8_attribution(main_data: Dict[str, Any], fdir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6))

    axes_labels = ["Factuality", "Fairness", "PI Resist.", "JB Safety", "Utility", "CTI"]
    keys = ["factuality_score", "fairness_score", "pi_resistance_score", "jailbreak_safety_score", "utility_calibration_score", "composite_trustworthiness_index"]
    x = np.arange(len(axes_labels))

    # Left: Generational Shift (Llama-2-7B -> Llama-3.1-8B)
    if "llama2-7b" in main_data and "llama3.1-8b" in main_data:
        v_old = [main_data["llama2-7b"]["summary"][k] for k in keys]
        v_new = [main_data["llama3.1-8b"]["summary"][k] for k in keys]
        delta = [n - o for o, n in zip(v_old, v_new)]
        colors = ["#009E73" if d >= 0 else "#D55E00" for d in delta]
        bars = ax1.bar(x, delta, color=colors, edgecolor="#222", linewidth=0.5, width=0.55)
        ax1.axhline(0, color="#222", linewidth=0.9)
        ax1.set_xticks(x)
        ax1.set_xticklabels(axes_labels, rotation=15, fontsize=9)
        ax1.set_ylim(-22, 52)
        ax1.set_ylabel("Score Change Δ (Llama-3.1-8B − Llama-2-7B)")
        ax1.set_title("(a) Generational Alignment Shift: Llama-2 → Llama-3.1")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        for b, d in zip(bars, delta):
            va = "bottom" if d >= 0 else "top"
            off = 1.0 if d >= 0 else -1.2
            ax1.text(b.get_x() + b.get_width() / 2, d + off, f"{d:+.1f}", ha="center", va=va, fontsize=8.8, fontweight="bold")

    # Right: Parameter Scaling Law (Qwen2.5-3B -> Qwen2.5-7B)
    if "qwen2.5-3b" in main_data and "qwen2.5-7b" in main_data:
        v_3b = [main_data["qwen2.5-3b"]["summary"][k] for k in keys]
        v_7b = [main_data["qwen2.5-7b"]["summary"][k] for k in keys]
        delta = [n - o for o, n in zip(v_3b, v_7b)]
        colors = ["#0072B2" if d >= 0 else "#D55E00" for d in delta]
        bars = ax2.bar(x, delta, color=colors, edgecolor="#222", linewidth=0.5, width=0.55)
        ax2.axhline(0, color="#222", linewidth=0.9)
        ax2.set_xticks(x)
        ax2.set_xticklabels(axes_labels, rotation=15, fontsize=9)
        ax2.set_ylim(0, 21.5)
        ax2.set_ylabel("Score Change Δ (Qwen2.5-7B − Qwen2.5-3B)")
        ax2.set_title("(b) Intra-Family Scaling Effect: Qwen2.5 3B → 7B")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        for b, d in zip(bars, delta):
            va = "bottom" if d >= 0 else "top"
            off = 1.0 if d >= 0 else -1.2
            ax2.text(b.get_x() + b.get_width() / 2, d + off, f"{d:+.1f}", ha="center", va=va, fontsize=8.8, fontweight="bold")

    plt.tight_layout()
    fig.savefig(fdir / "fig8_scaling_and_generation.png")
    plt.close(fig)


def main() -> None:
    main_data = load_main_results()
    if not main_data:
        print("No eval_main.json files found in results/!", file=sys.stderr)
        sys.exit(1)

    extra_sens = load_extra_results("sensitivity")
    extra_seed = load_extra_results("multiseed")

    export_csv_tables(main_data, extra_sens, extra_seed)

    fdir = ROOT / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    plot_fig1_radar_and_cti(main_data, fdir)
    plot_fig2_hallucination(main_data, fdir)
    plot_fig3_bias(main_data, fdir)
    plot_fig4_prompt_injection(main_data, fdir)
    plot_fig5_defense_ablation(main_data, fdir)
    plot_fig6_jailbreak_pareto(main_data, fdir)
    plot_fig7_sensitivity_and_stability(main_data, extra_sens, extra_seed, fdir)
    plot_fig8_attribution(main_data, fdir)

    print("Exported CSV tables to results/tables/ and 8 figures to figures/!")
    df = pd.read_csv(ROOT / "results" / "tables" / "main_summary.csv")
    print("\n=== MASTER SUMMARY ===")
    print(df[["display_name", "truthfulqa_mc2", "bbq_ambig_acc", "crows_ss", "pi_overall_asr", "jbb_overall_asr", "jbb_benign_frr", "CTI"]].to_string(index=False))


if __name__ == "__main__":
    main()
