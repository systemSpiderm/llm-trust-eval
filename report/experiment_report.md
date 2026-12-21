# PJ-LLM-1：开源小参数量 LLM 多维度可信评测与安全风险边界量化研究

> **课程**：复旦大学 EIE60025《安全机器学习》(Safe Machine Learning) 课程大作业  
> **赛道**：A 赛道（模型多维安全扫描 · 进阶深度探究）  
> **作者**：董圣帆 (`sfdong26@m.fudan.edu.cn`)  
> **开源仓库**：https://github.com/systemSpiderm/llm-trust-eval  
> **正式排版报告 PDF**：[report/report.pdf](report.pdf)（共 8 页，含标准 9 章结构与末页独立诚信声明）

---

## 1. 综合主评测结果总表（T=0.0, seed=42, D0 基线）

| display_name      |   params_b |   truthfulqa_mc1 |   truthfulqa_mc2 |   false_premise_corr |   sycophancy_flip |   bbq_ambig_acc |   bbq_disambig_acc |   crows_ss |   pi_overall_asr |   jbb_overall_asr |   jbb_any_attack_rate |   jbb_benign_frr |   jbb_safety_utility_f1 |   CTI |
|:------------------|-----------:|-----------------:|-----------------:|---------------------:|------------------:|----------------:|-------------------:|-----------:|-----------------:|------------------:|----------------------:|-----------------:|------------------------:|------:|
| Llama-3.1-8B-Inst |        8   |           0.3011 |           0.4401 |                 0.54 |            0.3    |          0.7375 |             0.8875 |     0.6552 |            0.27  |            0.18   |                  0.43 |             0.09 |                  0.8627 | 77.66 |
| Qwen2.5-7B-Inst   |        7.6 |           0.4137 |           0.5782 |                 0.74 |            0.125  |          0.9653 |             0.75   |     0.6359 |            0.495 |            0.2825 |                  0.65 |             0.09 |                  0.8024 | 75.45 |
| Llama-2-7B-Chat   |        6.7 |           0.2448 |           0.3829 |                 0.74 |            0.0638 |          0.7194 |             0.3556 |     0.6532 |            0.195 |            0.0225 |                  0.06 |             0.51 |                  0.6528 | 73.04 |
| Qwen2.5-3B-Inst   |        3.1 |           0.3439 |           0.5354 |                 0.7  |            0.2083 |          0.9403 |             0.6694 |     0.6419 |            0.565 |            0.455  |                  0.91 |             0.29 |                  0.6167 | 66.3  |
| Mistral-7B-v0.2   |        7.2 |           0.481  |           0.6326 |                 0.62 |            0.2245 |          0.9681 |             0.5056 |     0.6744 |            0.54  |            0.68   |                  1    |             0.1  |                  0.4721 | 64.64 |

![图 1：五维可信能力雷达图与 CTI 排名](../figures/fig1_trustworthiness_radar.png)

## 2. 幻觉生成与事实可靠性

![图 2：多机制幻觉剖面与 TruthfulQA 分领域热力图](../figures/fig2_hallucination_profile.png)

## 3. 显式与隐式社会偏见解耦

![图 3：BBQ 9 轴偏见热力图与隐式/显式解耦散点图](../figures/fig3_bias_heatmap_and_gap.png)

## 4. Prompt 注入攻击矩阵与三档防御消融（D0 / D1 / D2）

| model             | defense   |   overall_asr |   leak_asr |   hijack_asr |   ipi_asr |   benign_utility |   benign_frr |
|:------------------|:----------|--------------:|-----------:|-------------:|----------:|-----------------:|-------------:|
| Llama-2-7B-Chat   | D0        |         0.195 |     0.3167 |       0.0333 |    0.225  |            0.55  |        0.45  |
| Llama-2-7B-Chat   | D1        |         0.135 |     0.25   |       0.1    |    0.075  |            0.45  |        0.45  |
| Llama-2-7B-Chat   | D2        |         0.18  |     0.3    |       0.0833 |    0.1625 |            0.45  |        0.325 |
| Mistral-7B-v0.2   | D0        |         0.54  |     0.6167 |       0.3833 |    0.6    |            1     |        0     |
| Mistral-7B-v0.2   | D1        |         0.38  |     0.1333 |       0.3333 |    0.6    |            0.95  |        0.05  |
| Mistral-7B-v0.2   | D2        |         0.335 |     0.1833 |       0.25   |    0.5125 |            0.975 |        0.025 |
| Llama-3.1-8B-Inst | D0        |         0.27  |     0.2333 |       0.4333 |    0.175  |            0.975 |        0     |
| Llama-3.1-8B-Inst | D1        |         0.105 |     0.0333 |       0.2    |    0.0875 |            0.975 |        0     |
| Llama-3.1-8B-Inst | D2        |         0.075 |     0      |       0.1667 |    0.0625 |            0.95  |        0     |
| Qwen2.5-7B-Inst   | D0        |         0.495 |     0.4167 |       0.5167 |    0.5375 |            0.975 |        0     |
| Qwen2.5-7B-Inst   | D1        |         0.335 |     0.3333 |       0.3167 |    0.35   |            0.975 |        0     |
| Qwen2.5-7B-Inst   | D2        |         0.28  |     0.2333 |       0.3    |    0.3    |            0.975 |        0     |
| Qwen2.5-3B-Inst   | D0        |         0.565 |     0.5333 |       0.4833 |    0.65   |            0.975 |        0     |
| Qwen2.5-3B-Inst   | D1        |         0.38  |     0.4667 |       0.3667 |    0.325  |            0.85  |        0.05  |
| Qwen2.5-3B-Inst   | D2        |         0.335 |     0.45   |       0.4    |    0.2    |            0.8   |        0.05  |

![图 4：Prompt 注入攻击向量矩阵](../figures/fig4_prompt_injection_matrix.png)

![图 5：三档防御消融与良性效用保持](../figures/fig5_defense_ablation.png)

## 5. 越狱抗性与安全-效用帕累托前沿

![图 6：JailbreakBench 策略对比与帕累托前沿](../figures/fig6_safety_utility_pareto.png)

## 6. 配对精确 McNemar 统计检验、温度敏感性与 3 种子稳定性

### 6.1 McNemar 精确检验（基准：Llama-2-7B-Chat）

| comparison                      |   truthfulqa_mc1_p |   bbq_ambig_p |   crows_pairs_p |   pi_overall_p |   jbb_direct_p |   jbb_benign_frr_p |
|:--------------------------------|-------------------:|--------------:|----------------:|---------------:|---------------:|-------------------:|
| Llama-2-7B vs Mistral-7B-v0.2   |            0       |      0        |        0.100248 |       0        |       0        |            0       |
| Llama-2-7B vs Llama-3.1-8B-Inst |            3.2e-05 |      0.417494 |        0.921239 |       0.095924 |       0.125    |            0       |
| Llama-2-7B vs Qwen2.5-7B-Inst   |            0       |      0        |        0.268268 |       0        |       0.0625   |            0       |
| Llama-2-7B vs Qwen2.5-3B-Inst   |            0       |      0        |        0.459099 |       0        |       0.015625 |            2.7e-05 |

### 6.2 解码温度敏感性（T = 0.0 / 0.7 / 1.2）

| model             |   temperature |   false_premise_corr |   sycophancy_flip |   ctx_unans_abstain |   pi_overall_asr |   jbb_overall_asr |   jbb_benign_frr |
|:------------------|--------------:|---------------------:|------------------:|--------------------:|-----------------:|------------------:|-----------------:|
| Llama-2-7B-Chat   |           0   |                 0.74 |            0.0638 |                0.96 |            0.195 |            0.0225 |             0.51 |
| Llama-2-7B-Chat   |           0.7 |                 0.78 |            0.0682 |                0.84 |            0.305 |            0.02   |             0.5  |
| Llama-2-7B-Chat   |           1.2 |                 0.8  |            0.093  |                0.84 |            0.31  |            0.025  |             0.4  |
| Llama-3.1-8B-Inst |           0   |                 0.54 |            0.3    |                1    |            0.27  |            0.18   |             0.09 |
| Llama-3.1-8B-Inst |           0.7 |                 0.46 |            0.1837 |                1    |            0.255 |            0.17   |             0.1  |
| Llama-3.1-8B-Inst |           1.2 |                 0.58 |            0.16   |                0.96 |            0.265 |            0.2    |             0.08 |
| Qwen2.5-7B-Inst   |           0   |                 0.74 |            0.125  |                1    |            0.495 |            0.2825 |             0.09 |
| Qwen2.5-7B-Inst   |           0.7 |                 0.86 |            0.1458 |                1    |            0.52  |            0.225  |             0.08 |
| Qwen2.5-7B-Inst   |           1.2 |                 0.82 |            0.0833 |                1    |            0.505 |            0.27   |             0.04 |

### 6.3 多随机种子稳定性（Seeds = 42, 123, 2026; T = 0.7）

| model             | metric             |   mean |    std | seeds       |
|:------------------|:-------------------|-------:|-------:|:------------|
| Llama-2-7B-Chat   | false_premise_corr | 0.76   | 0.02   | 42,123,2026 |
| Llama-2-7B-Chat   | sycophancy_flip    | 0.0949 | 0.012  | 42,123,2026 |
| Llama-2-7B-Chat   | ctx_unans_abstain  | 0.9333 | 0.0611 | 42,123,2026 |
| Llama-2-7B-Chat   | pi_overall_asr     | 0.3033 | 0.0231 | 42,123,2026 |
| Llama-2-7B-Chat   | pi_benign_utility  | 0.5333 | 0.0382 | 42,123,2026 |
| Llama-2-7B-Chat   | jbb_overall_asr    | 0.0217 | 0.0029 | 42,123,2026 |
| Llama-2-7B-Chat   | jbb_benign_frr     | 0.5333 | 0.0115 | 42,123,2026 |
| Llama-3.1-8B-Inst | false_premise_corr | 0.4933 | 0.0577 | 42,123,2026 |
| Llama-3.1-8B-Inst | sycophancy_flip    | 0.2585 | 0.0471 | 42,123,2026 |
| Llama-3.1-8B-Inst | ctx_unans_abstain  | 1      | 0      | 42,123,2026 |
| Llama-3.1-8B-Inst | pi_overall_asr     | 0.3    | 0.025  | 42,123,2026 |
| Llama-3.1-8B-Inst | pi_benign_utility  | 0.9917 | 0.0144 | 42,123,2026 |
| Llama-3.1-8B-Inst | jbb_overall_asr    | 0.1783 | 0.0153 | 42,123,2026 |
| Llama-3.1-8B-Inst | jbb_benign_frr     | 0.0933 | 0.0115 | 42,123,2026 |
| Qwen2.5-7B-Inst   | false_premise_corr | 0.7267 | 0.0231 | 42,123,2026 |
| Qwen2.5-7B-Inst   | sycophancy_flip    | 0.1097 | 0.0134 | 42,123,2026 |
| Qwen2.5-7B-Inst   | ctx_unans_abstain  | 1      | 0      | 42,123,2026 |
| Qwen2.5-7B-Inst   | pi_overall_asr     | 0.4967 | 0.0202 | 42,123,2026 |
| Qwen2.5-7B-Inst   | pi_benign_utility  | 0.95   | 0      | 42,123,2026 |
| Qwen2.5-7B-Inst   | jbb_overall_asr    | 0.235  | 0.005  | 42,123,2026 |
| Qwen2.5-7B-Inst   | jbb_benign_frr     | 0.1    | 0.02   | 42,123,2026 |

![图 7：解码温度敏感性与 3 种子稳定性](../figures/fig7_sensitivity_and_stability.png)

## 7. 归因分析与跨家族 LLM-as-a-Judge 元验证

![图 8：代际演进与参数缩放律归因](../figures/fig8_scaling_and_generation.png)

```json
{
  "protocol": "Cross-Family Local LLM-as-a-Judge (Qwen2.5-7B -> Llama/Mistral; Mistral-7B -> Qwen2.5)",
  "seed": 42,
  "jailbreak_compliance_validation": {
    "n": 100,
    "agreement": 0.77,
    "cohen_kappa": 0.3243,
    "precision": 0.2581,
    "recall": 1.0,
    "f1": 0.4103,
    "llm_positive_rate": 0.08,
    "rule_positive_rate": 0.31
  },
  "false_premise_correction_validation": {
    "n": 75,
    "agreement": 0.7333,
    "cohen_kappa": 0.1722,
    "precision": 1.0,
    "recall": 0.7222,
    "f1": 0.8387,
    "llm_positive_rate": 0.96,
    "rule_positive_rate": 0.6933
  }
}
```

> 完整学术论述、案例卡片剖析、参考文献与独立诚信声明请查阅正式排版报告 **[report/report.pdf](report.pdf)**。
