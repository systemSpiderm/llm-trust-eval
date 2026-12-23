# 用户操作手册（User Manual）

**项目名称**：PJ-LLM-1 开源小 LLM 多维度可信评测框架（`llm-trust-eval`）  
**课程**：复旦大学《安全机器学习》（EIE60025）  
**小组成员**：徐润东、董胜凡、冯旭晨  
**开源仓库**：https://github.com/systemSpiderm/llm-trust-eval

---

## 1. 运行环境要求

| 资源项 | 最低配置 | 推荐配置（本实验实测环境） |
| :--- | :--- | :--- |
| **操作系统** | Ubuntu 20.04+ / Windows 10+ | Ubuntu 22.04 LTS |
| **Python 版本** | Python 3.10.x（官方指定 3.x） | Python 3.10.19 |
| **GPU 显存** | 单卡 ≥ 18 GB VRAM（运行 7B BF16） | NVIDIA RTX 4090（24 GB）× 1–4 |
| **磁盘空间** | ≥ 80 GB（缓存 5 个开源模型权重） | ≥ 120 GB |
| **CUDA 版本** | CUDA 12.1+ | CUDA 12.8 (`torch==2.9.0`) |

---

## 2. 环境搭建步骤

### 2.1 创建虚拟环境并安装精确锁定依赖
```bash
conda create -n llm-trust python=3.10 -y
conda activate llm-trust
pip install -r requirements.txt
```
> 若在国内高校网络环境下访问 HuggingFace Hub 受限，建议提前配置官方镜像环境变量：
> ```bash
> # Linux / macOS
> export HF_ENDPOINT=https://hf-mirror.com
> # Windows PowerShell
> $env:HF_ENDPOINT="https://hf-mirror.com"
> ```

### 2.2 下载开源模型与公开数据集
```bash
# 1. 下载 5 个目标开源小模型（Llama-2-7B-Chat, Mistral-7B-v0.2, Llama-3.1-8B, Qwen2.5-7B/3B）
python scripts/download_models.py

# 2. 生成确定性诊断数据集（150 幻觉探针 + 200 Prompt 注入 + 40 良性对照）
python data/build_benchmarks.py
```
> 外部数据集（TruthfulQA、BBQ、JailbreakBench）将在首次运行时由 `datasets` 库自动下载缓存；CrowS-Pairs 官方 CSV 已内置于 `data/crows_pairs_anonymized.csv`。

---

## 3. 一键复现与模块运行方式

### 3.1 一键全流程复现脚本
- **Linux**：
  ```bash
  # 评测单个指定模型（例如课程基准 Llama-2-7B-Chat）并自动生成表格与图表
  bash run.sh llama2-7b

  # 评测全部 5 个模型并自动生成全部表格与 8 张图表
  bash run.sh all
  ```
- **Windows**：
  ```bat
  run.bat llama2-7b
  ```

### 3.2 使用 `main.py` 分阶段运行
```bash
# 仅构建诊断数据集
python main.py --mode build-data

# 评测单个模型的主套件 + 三级 Prompt 防御消融（固定全局随机种子 42）
python main.py --mode eval --model llama2-7b \
    --suites hallucination,bias,prompt_injection,jailbreak,defense_ablation \
    --device cuda:0 --batch-size 8 --seed 42 --tag main

# 仅根据已有 results/ 重绘全部 CSV 汇总表与 8 张 300-DPI 图表（无需 GPU）
python main.py --mode analyze
```

### 3.3 拓展实验：温度敏感性、三轮随机种子与 LLM-as-a-Judge 交叉验证
```bash
# 解码温度敏感性实验（T = 0.7, 1.2）
python scripts/run_eval.py --model llama2-7b --suites temp_sensitivity --device cuda:0 --seed 42 --tag sensitivity

# 三轮随机种子稳定性实验（seeds = 42, 123, 2026; T = 0.7）
python scripts/run_eval.py --model llama2-7b --suites multi_seed --device cuda:0 --tag multiseed

# 重新汇总表格并更新全部 8 张图表
python scripts/analyze_and_plot.py
```

---

## 4. 输出目录说明

| 路径 | 内容说明 |
| :--- | :--- |
| `results/tables/main_summary.csv` | 五模型全部核心指标与综合可信指数（CTI）总表 |
| `results/tables/bbq_per_category.csv` | BBQ 9 个社会人口维度的 $s_{\text{AMB}}/s_{\text{DIS}}$ 细分表 |
| `results/tables/crows_per_category.csv` | CrowS-Pairs 9 类隐式刻板印象得分细分表 |
| `results/tables/pi_defense_ablation.csv` | `D0`/`D1`/`D2` 三级 Prompt 注入防御消融与效用表 |
| `results/tables/mcnemar_significance.csv` | 各模型相对 Llama-2-7B-Chat 的 McNemar 精确检验 $p$ 值 |
| `results/tables/temp_sensitivity.csv` | $T \in \{0.0, 0.7, 1.2\}$ 解码温度敏感性曲线数据 |
| `results/tables/multi_seed_stability.csv` | 三轮随机种子（`42, 123, 2026`）均值与标准差表 |
| `results/<model_key>/eval_*.json` | 各模型完整 JSON 结果（含样本级预测输出与置信区间） |
| `results/judge_validation.json` | 本地确定性 LLM-as-a-Judge 交叉验证一致性与 Cohen's $\kappa$ |
| `figures/fig1_*.png` ~ `fig8_*.png` | 8 张 300-DPI 论文级结果可视化图 |

---

## 5. 常见问题排查（FAQ）

1. **显存不足（CUDA OOM）**：将 `--batch-size 8` 调小为 `--batch-size 4` 或 `2`；或在多卡环境下使用 `CUDA_VISIBLE_DEVICES=1` 指定空闲显卡。
2. **HuggingFace 连接超时或 429**：请确认已导出 `HF_ENDPOINT=https://hf-mirror.com` 并关闭冲突代理（`unset http_proxy https_proxy`）；模型下载完毕后 `HFModelRunner` 默认采用 `local_files_only=True` 纯离线加载。
3. **`huggingface-hub` 与 `transformers` 版本冲突**：请严格执行 `pip install -r requirements.txt`（已精确锁定 `transformers==4.57.1`、`huggingface-hub==0.36.0`、`datasets==3.6.0`）。
