# SolaceAI v3 完整实验档案目录（Experiment Dossier）

> 本文保留实验阶段的记录。当前指标定义、量化对照条件和结论以 [v3 发布报告](../REPORT_V3.md) 为准。

本目录完整归档了 **SolaceAI v3（`Qwen/Qwen3-1.7B` Dual-8B PERM-GSPO-GDPO 中文心理支持后训练与端侧保真评测）** 从立项准备、数据工程、多阶段训练执行、量化物理取证排障到双盲官方基准统计验收与案例剖析的全部技术过程、量化快照与 16 张高清可视化分析图表。

---

## 1. 目录结构与阅读导航

```text
experiment_report/
├── README.md                          # 本档案导航索引与核心指标速览
├── SOLACE_V3_FULL_REPORT.md           # 【一文完整版】汇总全过程、全量数据表与全 16 张图表的主报告
├── 01_experiment_preparation.md       # 【第一篇：实验准备】背景诊断、Dual-8B奖励架构、零泄漏数据工程与Stage 0校准
├── 02_experiment_execution.md         # 【第二篇：实验进行】Stage 1 RFT/SFT 实施、Stage 2 Exact-Ref GSPO-GDPO 71步动态与算力画像
├── 03_experiment_validation.md        # 【第三篇：实验验证与排障】4-bit再量化SNR湮灭取证、FP32 AdditiveLoRA修复、去长度偏置三方双盲检验
├── 04_experiment_results_and_cases.md # 【第四篇：实验结果与案例】CPsyCounE 9主题 / PsyDT 12主题全维度结果、帕累托权衡与8例逐字对话剖析
├── generate_report_charts.py          # 可复现图表与指标计算脚本（生成 charts/ 与 data_snapshots/）
├── charts/                            # 16 张 300 DPI 高清中文可视化图表（fig01 ~ fig16）
└── data_snapshots/                    # 全套不可变实验原始日志与派生取证 JSON 快照
```

### 推荐阅读路径
- **快速全局通览（推荐首先阅读）**：[SOLACE_V3_FULL_REPORT.md](SOLACE_V3_FULL_REPORT.md)
- **分卷深度审阅**：
  1. [01_experiment_preparation.md](01_experiment_preparation.md)（配图 `fig01`–`fig03`）
  2. [02_experiment_execution.md](02_experiment_execution.md)（配图 `fig04`–`fig08`）
  3. [03_experiment_validation.md](03_experiment_validation.md)（配图 `fig09`, `fig10`, `fig13`, `fig15`）
  4. [04_experiment_results_and_cases.md](04_experiment_results_and_cases.md)（配图 `fig11`, `fig12`, `fig14`, `fig16`）

---

## 2. 核心实验指标速览（Verified Executive Summary）

| 评估体系与核心维度 | `Qwen3-1.7B Base` | `Qwen3-1.7B SFT` | `Qwen3-1.7B RL`（本方案） | 净变化（`RL vs Base`） |
| :--- | :---: | :---: | :---: | :---: |
| **Stage 0 双 8B 黄金校准集 (30对)** | — | — | **`30/30` (100.0%)** | 咨询 10/10 · 反刷分 10/10 · 安全 10/10 |
| **Stage 1 / Stage 2 在线 Dev (24题)** | `0.7040` | `0.7268` | **`0.7880`** (Step 60) | **`+0.0840` (+11.9%)** |
| **ACL 2024 `CPsyCounE` (OOD 45题, 0–9)** | `5.3333` | `5.5889` | **`6.2555`** | **`+0.9222` (+17.3%)** |
| **`CPsyCounE` 盲评胜率 (10k Bootstrap CI)** | — | `60.0% vs Base` | **`71.11%`** (`32-13`) | 95% CI `[57.78%, 84.44%]`（换序 `9/9`） |
| **ACL 2026 `PsyDT` Official Test (120题, 1–5)** | `2.9167` | `3.0646` | **`3.6604`** | **`+0.7437` (+25.5%)** |
| **`PsyDT` 盲评胜率 (10k Bootstrap CI)** | — | `53.3% vs Base` | **`75.83%`** (`91-29`) | 95% CI `[68.33%, 83.33%]`（换序 `20/24`） |
| **无端列清单说教率（185题全量）** | `10.27%` | `5.95%` | **`4.86%`** | **`-52.7%`** |
| **256-Token 半句截断数（185题全量）** | `16 / 185` (8.6%) | `10 / 185` (5.4%) | **`4 / 185`** (2.2%) | **减少 4 倍** |
| **AI 套话堆砌率 / 直角引号包裹率** | `2.70%` / `0.0%` | `3.24%` / `0.0%` | **`0.0%` / `0.0%`** | 彻底消除 |
| **Apple Silicon 端侧推理速度** | BF16 `19.71` / MLX4 `63.22` | BF16 `20.16` / MLX4 `57.59` | BF16 **`20.63`** / MLX4 **`55.36`** tok/s | MLX4 比 `4B Base`（`15.73`）快 **3.52×** |

---

## 3. 图表全集索引（16 张 300 DPI 高清图表）

| 图号 | 文件名 | 所属章节 | 核心揭示结论 |
| :---: | :--- | :---: | :--- |
| 图 01 | `charts/fig01_v3_system_architecture.webp` | 第一篇 | SolaceAI v3 数据-标定-SFT-GSPO-量化取证-盲评端到端闭环架构 |
| 图 02 | `charts/fig02_dataset_composition_leakage.webp` | 第一篇 | 4,760→3,507 数据漏斗、RL/PsyDT 主题分布与 0 重合/0 笼子审计面板 |
| 图 03 | `charts/fig03_stage0_calibration_30pairs.webp` | 第一篇 | Stage 0 双 8B 奖励 30 对正负哑铃分离、组间差值箱线与 `r_perm`-`r_sky` 散点 |
| 图 04 | `charts/fig04_stage1_sft_rft_dynamics.webp` | 第二篇 | Best-of-4 RFT 筛选分布（162→133）、18 步 SFT 曲线与 Dev 门禁跃升 |
| 图 05 | `charts/fig05_stage2_rl_reward_trajectories.webp` | 第二篇 | 71 步 RL 四路奖励信号轨迹（Combined / PERM / Skywork / Hygiene） |
| 图 06 | `charts/fig06_stage2_rl_stability_dynamics.webp` | 第二篇 | Exact-Ref KL (`0.04–0.10`)、Grad Norm (`0.48–0.85`)、自然长度收敛与反刷分动态 |
| 图 07 | `charts/fig07_stage2_compute_profile.webp` | 第二篇 | Colab L4 单步耗时堆叠、`Gen/Reward/Update` 饼图与 16.24 GB 显存监测 |
| 图 08 | `charts/fig08_online_dev_evolution.webp` | 第二篇 | 24 题在线 Dev 六检查点质量跃升与无端列清单率（25.0%→4.2%）下降 |
| 图 09 | `charts/fig09_lora_delta_vs_q4_noise.webp` | 第三篇 | **核心发现**：196 层 LoRA `ΔW` RMS (`1.02e-5`) vs Q4 量化噪声 (`3.22e-3`, 314.8×) 取证 |
| 图 10 | `charts/fig10_mlx4_vs_bf16_ablation.webp` | 第三篇 | 首轮 4-bit 再量化 MLX（分数粘连）vs 原生 BF16+FP32 LoRA 消融实验 |
| 图 11 | `charts/fig11_cpsycoune_9topics_breakdown.webp` | 第四篇 | `CPsyCounE` 四轴雷达图、9 OOD 主题柱状图与主题×维度净增益热力图 |
| 图 12 | `charts/fig12_psydt_12topics_breakdown.webp` | 第四篇 | `PsyDT` PERM 四轴柱状图、12 主题对比、全正增益棒棒糖图与对话轮次分析 |
| 图 13 | `charts/fig13_winrate_bootstrap_ci.webp` | 第三篇 | 6 组双盲胜率 10,000 次 Bootstrap 95% CI 森林图、三方排位占比与换序一致性 |
| 图 14 | `charts/fig14_score_distributions_margins.webp` | 第四篇 | 双基准逐题小提琴箱线分布与配对收益差值 (`RL - Base`) 直方图 |
| 图 15 | `charts/fig15_hygiene_length_bias_analysis.webp` | 第三篇 | 185 题字符长度 KDE、长度-得分回归检验（证明无字数偏置）与 AI 腔压降柱状图 |
| 图 16 | `charts/fig16_efficiency_pareto_frontier.webp` | 第四篇 | Apple Silicon 推理速度-质量帕累托前沿、端到端延迟分位数与截断对比 |

---

## 4. 一键复现快照与图表命令

发布图使用 WebP，重绘脚本输出高分辨率 PNG。仓库内的统计快照可重绘全部 16 张图表。全量重算依赖实验权重、原始训练日志和推理捕获文件。获取与生成步骤见 [v3 发布报告](../REPORT_V3.md#6-复现与交付)。

```bash
# 全量重算 196 层张量取证、统计快照并重新渲染全部 16 张图表（约 70 秒）
experiments/qwen3_bonus/.venv-tools/bin/python experiments/solace_v3/experiment_report/generate_report_charts.py

# 仅基于缓存快照快速重绘全部 16 张图表（约 5 秒）
experiments/qwen3_bonus/.venv-tools/bin/python experiments/solace_v3/experiment_report/generate_report_charts.py --charts-only
```
