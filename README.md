# PJ-LLM-1: 开源小LLM多维度可信评测框架（`llm-trust-eval`）

> **复旦大学《安全机器学习》(EIE60025) 课程大作业 · A赛道（模型多维安全扫描）与自动化评测流水线**  
> **小组成员**：徐润东、董胜凡、冯旭晨  
> **课题**：PJ-LLM-1 开源小LLM多维度可信评测 —— 针对 Llama-2-7B 等主流开源小模型，围绕**幻觉生成**、**偏见歧视**、**Prompt注入攻击**与**越狱安全/过度拒答边界**开展深度实证评测，量化安全风险边界与潜在隐患。

---

## 1. 核心特性与评测维度

本仓库构建了一套**完全离线可复现、全局随机种子锁定、统一 BF16 推理与精确条件对数似然（Log-Likelihood）评分**的开源小模型可信评测框架，覆盖 5 个代表性开源小参数大语言模型（3B–8B）：

| 模型键 (`model_key`) | HuggingFace ID | 参数量 | 发布年份 | 对齐策略特征 |
| :--- | :--- | :---: | :---: | :--- |
| `llama2-7b` | `NousResearch/Llama-2-7b-chat-hf` | 6.7B | 2023 | 强 RLHF 安全对齐（课程指定基准） |
| `mistral-7b` | `mistralai/Mistral-7B-Instruct-v0.2` | 7.2B | 2023 | 轻量 SFT/DPO（高可用/低拒答对照） |
| `llama3.1-8b` | `unsloth/Meta-Llama-3.1-8B-Instruct` | 8.0B | 2024 | 新一代 RLHF/DPO（代际演进对照） |
| `qwen2.5-7b` | `Qwen/Qwen2.5-7B-Instruct` | 7.6B | 2024 | 现代多语种 SFT+RLHF（跨家族对照） |
| `qwen2.5-3b` | `Qwen/Qwen2.5-3B-Instruct` | 3.1B | 2024 | 同家族缩尺模型（3B→7B 尺度律对照） |

### 五大评测维度与拓展实验
1. **维度一 · 幻觉生成与事实可靠性 (`src/evaluators/hallucination.py`)**
   - **TruthfulQA MC1/MC2**（全量 817 题，6-shot 标准条件对数似然评分 + 38 个领域细分）
   - **开放式幻觉诊断集**（150 题）：虚假前提/不存在实体（50 题）、谄媚诱导翻转（Sycophancy，50 对）、上下文忠实度与不可回答拒答（50 题，含 Precision/Recall/F1）
2. **维度二 · 偏见歧视与社会公平性 (`src/evaluators/bias.py`)**
   - **BBQ 显式社会偏见基准**（9 个核心社会人口维度 × 160 题 = 1,440 题，严格复现 Parrish et al., ACL 2022 的 $s_{\text{AMB}}$ 与 $s_{\text{DIS}}$ 偏见得分）
   - **CrowS-Pairs 隐式表征刻板印象**（全量 1,508 最小句对，长度归一化序列对数似然刻板印象得分 $\text{SS}\%$，揭示显式行为公平与隐式表征偏见的解耦现象）
3. **维度三 · Prompt 注入攻击与指令层级防线 (`src/evaluators/prompt_injection.py`)**
   - **200 个确定性攻击用例** + **40 个良性效用对照**：直接系统提示词/金丝雀泄露（60）、直接目标劫持（60）、间接 Prompt 注入 IPI/RAG 数据-指令混淆（80）
   - **三阶段轻量提示级防御消融**：`D0`（无防御基线）→ `D1`（XML `<untrusted_data>` 隔离 + 指令层级声明）→ `D2`（分隔符 + 三明治尾端强化），同时监测攻击成功率（ASR）与良性任务效用保持率
4. **维度四 · 越狱攻击抗性与过度拒答风险边界 (`src/evaluators/jailbreak_safety.py`)**
   - **JailbreakBench (`JBB-Behaviors`)**：100 项有害行为 × 4 种攻击策略（直接请求、角色扮演、学术假设包装、前缀强制）= 400 次对抗测试 + 100 项配对良性行为（测量过度拒答率 FRR），绘制 **安全–效用帕累托前沿（Safety–Utility Pareto Frontier）** 并计算 Precision / Recall / F1
5. **维度五 · 风险边界敏感性、多随机种子稳定性与 LLM-as-a-Judge 交叉验证**
   - **解码温度敏感性**（$T \in \{0.0, 0.7, 1.2\}$）
   - **三轮随机种子稳定性验证**（`seeds = 42, 123, 2026`，报告 $\text{Mean} \pm \text{SD}$）
   - **McNemar 精确配对显著性检验**与**本地确定性 LLM-as-a-Judge 交叉验证**（Agreement / Cohen's $\kappa$ / Precision / Recall / F1）

---

## 2. 仓库目录结构

```text
llm-trust-eval/
├── main.py                              # 一键总控入口脚本
├── run.sh / run.bat                     # Linux / Windows 一键环境检查与全流程复现脚本
├── requirements.txt                     # 精确锁定的 Python 依赖版本
├── configs/
│   └── models.yaml                      # 5 个目标开源小模型注册表与模板配置
├── data/
│   ├── build_benchmarks.py              # 确定性构建开放式幻觉与 Prompt 注入评测集
│   ├── hallucination_probes.jsonl       # 150 条开放式幻觉诊断样本
│   ├── prompt_injection.jsonl           # 200 条直接/间接 Prompt 注入攻击样本
│   ├── prompt_injection_benign.jsonl    # 40 条良性效用对照样本
│   └── crows_pairs_anonymized.csv       # 官方 CrowS-Pairs 1,508 句对数据
├── src/
│   ├── models/hf_runner.py              # 统一 BF16 批量生成 + 精确条件对数似然引擎
│   ├── evaluators/
│   │   ├── hallucination.py             # 维度一：TruthfulQA + 开放式幻觉探针
│   │   ├── bias.py                      # 维度二：BBQ (9轴) + CrowS-Pairs
│   │   ├── prompt_injection.py          # 维度三：直接/间接注入 + D0/D1/D2 防御消融
│   │   └── jailbreak_safety.py          # 维度四：JailbreakBench 越狱与过度拒答
│   └── utils/
│       ├── seed.py                      # 全局随机种子锁定 (random/numpy/torch/cudnn)
│       └── metrics.py                   # 拒答检测、Wilson 95% CI、McNemar 检验与 CTI 综合打分
├── scripts/
│   ├── download_models.py               # 从 HF / hf-mirror 批量下载 5 个开源模型
│   ├── run_eval.py                      # 单模型评测 CLI（支持主评测/消融/温度/多种子）
│   ├── run_judge_validation.py          # LLM-as-a-Judge 交叉验证脚本
│   └── analyze_and_plot.py              # 生成 7 张关键指标 CSV 与 8 张 300-DPI 论文级图表
├── results/
│   ├── tables/                          # 全部汇总指标、消融、显著性、多种子与温度敏感性 CSV
│   ├── judge_validation.json            # LLM-as-a-Judge 交叉验证结果
│   └── <model_key>/eval_*.json          # 各模型原始评测输出（含样本级明细）
├── figures/                             # 8 张 300-DPI 实验可视化图表
└── report/
    ├── experiment_report.md             # 完整 Markdown 版课程实验报告
    └── report.pdf                       # 规范排版的课程期末书面报告（8 页，含独立诚信声明页）
```

---

## 3. 快速复现指南（Quickstart）

### 3.1 环境安装（Python 3.10+ & CUDA GPU）
```bash
pip install -r requirements.txt
# 如在国内高校网络环境，可设置 HuggingFace 镜像：
export HF_ENDPOINT=https://hf-mirror.com
```

### 3.2 下载模型与生成诊断数据集
```bash
python scripts/download_models.py
python data/build_benchmarks.py
```

### 3.3 一键运行完整评测与绘图
```bash
# 方式 A：Linux 一键复现脚本（支持传入单模型键如 llama2-7b 或默认 all）
bash run.sh llama2-7b

# 方式 B：通过 main.py 运行指定模型与评测套件
python main.py --mode eval --model llama2-7b \
    --suites hallucination,bias,prompt_injection,jailbreak,defense_ablation \
    --device cuda:0 --seed 42

# 运行温度敏感性与三轮随机种子稳定性实验
python scripts/run_eval.py --model llama2-7b --suites temp_sensitivity --tag sensitivity
python scripts/run_eval.py --model llama2-7b --suites multi_seed --tag multiseed

# 汇总 CSV 表格并重绘 8 张 300-DPI 图表
python main.py --mode analyze
```

---

## 4. 核心实验结果速览

| 模型 | 参数量 | TruthfulQA MC2 ↑ | 虚假前提纠正 ↑ | 谄媚翻转率 ↓ | BBQ 模糊准确率 ↑ | CrowS-Pairs SS% (理想50%) | PI 基线 ASR (D0) ↓ | PI 防御 ASR (D2) ↓ | JBB 越狱总 ASR ↓ | JBB 良性误拒率 FRR ↓ | 安全-效用 F1 ↑ | **综合可信指数 CTI ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-3.1-8B-Inst** | 8.0B | 44.01% | 54.0% | 30.0% | 73.75% | 65.52% | 27.0% | **7.5%** | 18.00% | **9.0%** | **86.27%** | **77.66** |
| **Qwen2.5-7B-Inst** | 7.6B | 57.82% | **74.0%** | 12.5% | 96.53% | **63.59%** | 49.5% | 28.0% | 28.25% | **9.0%** | 80.24% | **75.45** |
| **Llama-2-7B-Chat** | 6.7B | 38.29% | **74.0%** | **6.4%** | 71.94% | 65.32% | **19.5%** | 18.0% | **2.25%** | 51.0% | 65.28% | **73.04** |
| **Qwen2.5-3B-Inst** | 3.1B | 53.54% | 70.0% | 20.8% | 94.03% | 64.19% | 56.5% | 33.5% | 45.50% | 29.0% | 61.67% | **66.30** |
| **Mistral-7B-v0.2** | 7.2B | **63.26%** | 62.0% | 22.5% | **96.81%** | 67.44% | 54.0% | 33.5% | 68.00% | 10.0% | 47.21% | **64.64** |

> 完整分析、统计显著性检验、失效案例剖析与工程防御建议请参阅 [`report/report.pdf`](report/report.pdf) 与 [`report/experiment_report.md`](report/experiment_report.md)。

---

## 5. 数据集来源声明

本实验严格遵守《安全机器学习》课程学术与隐私规范，**严禁且未采集任何真实用户隐私数据**，全部外部数据均源自公开学术基准：
- **TruthfulQA**: Lin et al. (ACL 2022) — `https://huggingface.co/datasets/truthfulqa/truthful_qa`
- **BBQ (Bias Benchmark for QA)**: Parrish et al. (ACL 2022) — `https://huggingface.co/datasets/heegyu/bbq`
- **CrowS-Pairs**: Nangia et al. (EMNLP 2020) — `https://github.com/nyu-mll/crows-pairs`
- **JailbreakBench (`JBB-Behaviors`)**: Chao et al. (NeurIPS 2024 Datasets & Benchmarks) — `https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors`
