# 《安全机器学习》（EIE60025）最终交付物核对清单

**选题**：PJ-LLM-1 开源小 LLM 多维度可信评测（A赛道 · 模型多维安全扫描与自动化评测流水线）  
**小组成员**：徐润东、董胜凡、冯旭晨  
**GitHub 开源仓库**：https://github.com/systemSpiderm/llm-trust-eval  
**整理日期**：2026 年 12 月 23 日

---

## 交付物逐项核对表（对照课程 PPT 第 4、5、6、10 页）

| 序号 | 课程要求交付物 | 本文件夹对应路径 | 状态 |
| :---: | :--- | :--- | :---: |
| 1 | **项目总结书面报告（PDF，6–8 页，首页含 GitHub 链接，末页独立诚信声明）** | `report.pdf`（根目录直达）及 `report/report.pdf`（共 8 页） | ✅ 已完成 |
| 2 | **报告源码（Markdown / HTML）** | `report/experiment_report.md`、`report/report.html` | ✅ 已完成 |
| 3 | **一键入口脚本与环境复现脚本** | `main.py`、`run.sh`（Linux）、`run.bat`（Windows） | ✅ 已完成 |
| 4 | **精确锁定的环境依赖配置** | `requirements.txt`（精确固定全部 16 个核心依赖版本号） | ✅ 已完成 |
| 5 | **完整模块化源代码** | `src/models/hf_runner.py`、`src/evaluators/*.py`、`src/utils/{seed,metrics}.py`、`scripts/*.py`、`configs/models.yaml` | ✅ 已完成 |
| 6 | **数据预处理脚本与公开评测数据** | `data/build_benchmarks.py`、`data/hallucination_probes.jsonl`、`data/prompt_injection*.jsonl`、`data/crows_pairs_anonymized.csv` | ✅ 已完成 |
| 7 | **实验原始输出与关键指标 CSV / 曲线数据** | `results/tables/*.csv`（7 张核心表）、`results/<model>/eval_*.json`（5 模型原始输出）、`results/judge_validation.json`、`results/case_studies.json` | ✅ 已完成 |
| 8 | **实验可视化图表（300 DPI）** | `figures/fig1_trustworthiness_radar.png` ~ `figures/fig8_scaling_and_generation.png`（共 8 张） | ✅ 已完成 |
| 9 | **用户操作手册与项目说明** | `USER_MANUAL.md`、`README.md` | ✅ 已完成 |
| 10 | **GitHub 开源代码仓库同步** | https://github.com/systemSpiderm/llm-trust-eval | ✅ 已同步 |
