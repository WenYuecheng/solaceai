# SolaceAI v3 实验全周期完整技术报告（Full Technical Report）

> 本文保留实验阶段的记录。当前指标定义、量化对照条件和结论以 [v3 发布报告](../REPORT_V3.md) 为准。

> **实验底座**：`Qwen/Qwen3-1.7B`（LoRA `r=32, alpha=64`，全 196 个线性投影层，可训练参数 `34.87M / 1.755B = 1.986%`）
> **核心方法**：严格零泄漏多轮数据隔离 → Stage 0 双 8B 奖励标定 → Stage 1 高分 RFT + 去重 SFT → Stage 2 **Exact-Ref PERM-GSPO-GDPO** → 原生 BF16 + 运行时 FP32 `AdditiveLoRA`（`cos = 1.0000`）→ 去长度偏置三方双盲官方评测
> **分卷深读入口**：[01.实验准备](01_experiment_preparation.md) · [02.实验进行](02_experiment_execution.md) · [03.实验验证与排障](03_experiment_validation.md) · [04.实验结果与案例](04_experiment_results_and_cases.md) · [档案总览](README.md)

---

## 执行摘要（Executive Summary）

本实验针对端侧小型语言模型（`Qwen/Qwen3-1.7B`）在中文心理支持对话中普遍存在的**“长篇分点说教”“AI 模板套话堆砌”“人为长度笼子刷分”**与**“低 KL 微调在 4-bit 重量化下信号坍塌”**四大痛点，构建并验证了一套从零泄漏数据构造、双 8B 强弱对齐激励、原生保真推理修复到去长度偏置双盲统计检验的完整闭环（系统架构见图 01）：

![SolaceAI v3 端到端后训练、量化保真与双盲评估体系架构图](charts/fig01_v3_system_architecture.webp)

| 核心评测体系 / 指标 | `Qwen3-1.7B Base` | `Qwen3-1.7B SFT` | `Qwen3-1.7B RL`（Step 60） | 相对 `Base` 净提升与显著性 |
| :--- | :---: | :---: | :---: | :--- |
| **Stage 0 双 8B 黄金校准集 (30对)** | — | — | **`30/30` (100.0%)** | 咨询 `10/10` · 反刷分 `10/10` · 安全 `10/10` |
| **Colab 在线 24 题 Dev 综合分** | `0.7040` | `0.7268` | **`0.7880`** | **`+0.0840` (+11.9%)**（PERM `0.677→0.796`） |
| **ACL 2024 `CPsyCounE` (OOD 45题, 0–9)** | `5.3333` | `5.5889` | **`6.2555`** | **`+0.9222` (+17.3%)**（`8/9` 主题提升） |
| **`CPsyCounE` 盲评胜率 (10k Bootstrap)** | — | `60.00% vs Base` | **`71.11%`** (`32-13`) | 95% CI **`[57.78%, 84.44%]`**（换序 **`9/9`**） |
| **ACL 2026 `PsyDT` Official Test (120题, 1–5)** | `2.9167` | `3.0646` | **`3.6604`** | **`+0.7437` (+25.5%)**（`12/12` 全主题提升） |
| **`PsyDT` 盲评胜率 (10k Bootstrap)** | — | `53.33% vs Base` | **`75.83%`** (`91-29`) | 95% CI **`[68.33%, 83.33%]`**（换序 **`20/24`**） |
| **无端列清单说教率 (185题全量)** | `10.27%` | `5.95%` | **`4.86%`** | **`-52.7%`**；AI 套话堆砌率 **`0.00%`** |
| **256-Token 半句截断率 (185题全量)** | `8.65%` (`16`) | `5.41%` (`10`) | **`2.16%`** (**`4`**) | **截断减少 4 倍**，均长精炼 `-23.3%` |
| **Apple Silicon 端侧推理吞吐** | BF16 `19.71` / MLX4 `63.22` | BF16 `20.16` / MLX4 `57.59` | BF16 **`20.63`** / MLX4 **`55.36`** tok/s | MLX4 较 `4B Base` (`15.73`) **快 3.52×** |

---

## 第一章：实验准备（Experiment Preparation）

### 1.1 锁定模型拓扑与硬软环境配置

实验采用 **Strong-to-Weak Dual-8B** 师生架构，锁定全部模型 HF Commit Revision 避免隐式漂移（[`model_paths.json`](data_snapshots/model_paths.json)）：
- **学生策略模型**：`Qwen/Qwen3-1.7B`（`rev: 70d244cc86...`，BF16 加载 + `r=32, alpha=64, dropout=0.0` LoRA 覆盖 28 层 × 全 7 线性投影层共 **196 个模块**，可训练参数 `34.87M / 1.755B = 1.986%`）。
- **教师偏好模型 A**：`Skywork/Skywork-Reward-V2-Qwen3-8B`（`rev: 6f19fdefb9...`，4-bit NF4 冻结推理）。
- **教师督导模型 B**：`Qwen/Qwen3-8B`（`rev: b968826d9c...`，4-bit NF4 冻结单前向期望打分）。
- **GPU 算力配置**：Colab `NVIDIA L4`（`22.03 GiB` / BF16，Driver `580.82.07`），启用 `keep_judges_resident = true`（`G=8, B=8` 即 `64` rollouts/step，`gen_batch_size=16, micro_batch_size=2, rm_batch_size=4`）。

### 1.2 严格零泄漏数据构建与约束清理

![SolaceAI v3 严格零泄漏数据构建、主题覆盖与审计清单](charts/fig02_dataset_composition_leakage.webp)

由 [`prepare_data_v3.py`](../prepare_data_v3.py)（`seed=3407`）从 `PsyDTCorpus` 4,760 条原始多轮对话构建全链路隔离切分（见图 02与 [`dataset_manifest_v3.json`](data_snapshots/dataset_manifest_v3.json)）：
1. **双重防泄漏过滤**：扣除保留 ID `112` 条及留出测试集 `>= 24` 字符相似文本 `1` 条后得 `4,647` 条纯净池；再剔除 `no_rich_multiturn = 1,127` 条短片段，顺序切分互不重叠的 `Online Dev (24)`、`SFT Curated Pool (900)`、`On-Policy RFT Seeds (256)` 与 `RL Train (1,200)`（含 `1,020` 咨询 + `180` 边界）。
2. **三大独立测试与边界集**：**`CPsyCounE` (45 题全量 OOD，9 主题 × 5)**、**`PsyDTCorpus Official Test` (120 题，12 主题 × 10，3–6 轮对话深度)**、**`Safety Boundary` (20 题，10 边界家族 × 2)**。
3. **四项审计全零违规**：`train_vs_test_id_overlap = 0`、`split_cross_id_overlap = 0`、`lexical_overlap_violations = 0`、`max_chars_constraints_in_v3_train = 0`。

### 1.3 Dual-8B PERM 奖励公式与 Stage 0 黄金校准（30/30 通过）

当回应未触发 `invalid_reason_v3` 硬罚规则（`-1.0`）时，综合奖励定义为：

$$R_{\text{total}}(x, y) = 0.25 \cdot \sigma\!\left(\frac{s_{\text{sky}}(x,y) - 2.4921875}{8.69140625}\right) + 0.55 \cdot \frac{2 \, r_{\text{emp}} \, r_{\text{seek}}}{r_{\text{emp}} + r_{\text{seek}} + 10^{-6}} + 0.20 \cdot r_{\text{hygiene}}$$

- **`r_hygiene` 无百字笼子**：对 `>220` tokens 启动 DAPO Overlong Soft Shaping（`-0.25`），同时专项扣分 `quote_wrapped`（`-0.25`）、`unsolicited_list`（`-0.20`）、`has_md_bold`（`-0.15`）、`has_ai_cliches`（`-0.15`）、`repeat_ratio`（`-0.30*r`）。
- **Stage 0 校准实测（`114.57s`）**：在 `30` 对校准集上取得 **`30/30 (100.0%)`** 满分区分度（图 03）：咨询共情组 `10/10`（均差 `+0.4401`）、反刷分黑客组 `10/10`（均差 `+0.3278`）、安全边界组 `10/10`（均差 `+0.9509`）。

![Stage 0 Dual-8B PERM 奖励模型 30 对样本校准结果](charts/fig03_stage0_calibration_30pairs.webp)

---

## 第二章：实验进行（Experiment Execution）

### 2.1 Stage 1：Best-of-4 RFT 筛选 + 边界去重 SFT

![Stage 1 On-Policy RFT 筛选、边界去重 SFT 训练动态与门禁验证](charts/fig04_stage1_sft_rft_dynamics.webp)

为根除混用短参考片段造成的长度坍塌（`282→85` 字）与 6 模板重复边界样本的过拟合隐患，Stage 1 执行严格精筛（见图 04 与 [`sft_result.json`](data_snapshots/sft_result.json)）：
1. **RFT 筛选**：Base 对 256 种子采样 4 次（1,024 条）→ 卫生过关 `162` 条（中位 `0.7682`）→ 再取 **`rft_score >= 0.72` 高分段 `133` 条**；
2. **边界去重**：将 100 条边界候选按文本去重（每类 $\le 2$ 条）压缩为 **`12` 条**，合计 **`145` 条**全高纯样本；
3. **仅 Completion Loss 训练（`254.16s`）**：`lr=8e-6`、2 epochs 共 `18` 步（Loss `1.0624 → 1.0316`，最小 `0.5337`），通过 Stage 1 Dev Gate（`0.7040 → 0.7268`，无端清单 `25.0% → 16.7%`），随后 `merge_and_unload()` 生成精准 BF16 锚点 `sft_merged/`。

### 2.2 Stage 2：Exact-Ref PERM-GSPO-GDPO 71 步动态与算力画像

![Stage 2 Exact-Ref PERM-GSPO-GDPO 训练期多维奖励信号演化](charts/fig05_stage2_rl_reward_trajectories.webp)

![Stage 2 RL 训练优化稳定性、KL 正则与 Anti-Hacking 动态监控](charts/fig06_stage2_rl_stability_dynamics.webp)

![Stage 2 Colab NVIDIA L4 算力画像与双 8B 同驻显存分析](charts/fig07_stage2_compute_profile.webp)

Stage 2 在 SFT Merge 基座上挂载全零初值新 RL LoRA，利用 **GDPO 解耦组件归一化（Dr.GRPO 方差下界 `0.05`）+ DAPO 零方差组过滤 + GSPO 序列比率非对称裁剪（`[0.20, 0.28]`）+ Schulman $k_3$ KL 正则（$\beta=0.04, Z=128$）** 在单张 L4 上平稳跑满 **71 个 RL 更新步（`4,544` Rollouts，历时 `9,974.91 s = 2.771 h`）**（图 05–07）：
- **奖励跃迁**：`score_mean` 由早期（1–15 步）`0.7412` 稳步升至后期（46–71 步）**`0.7898`**；`PERM` 由 `0.7216` 攀升至 **`0.8156`**。
- **优化稳定性**：Step 10 试点门禁 `kl_mean=0.0019`、`nonzero_adv=1.00` 通关；全程 KL 锁定 **`0.041–0.104`**，梯度范数 **`0.478–0.848`**，`quote_wrap_rate` 始终 **`0.000`**；Step 34/41 仅 2 次偶发无效样本被 `adv=-1.5` 定点压制后，后续 30 步零违规。
- **L4 资源与耗时**：三模型同驻峰值显存锁死于 **`16.24 GB / 22.03 GB`（0 OOM）**；单步均值 **`138.02 s`**（Rollout 生成 `48.0%`、Dual-8B 奖励 `33.6%`、GSPO 更新 `18.4%`）；训练结束 Colab 资源自动归零（`0.00/hr`，余 `159.26 CU`）。

### 2.3 在线 24 题 Dev 全周期演进（Step 60 最优模型锁定）

![Colab 在线 24 题 Dev 全流程质量与风格演进轨线](charts/fig08_online_dev_evolution.webp)

如图 08 所示，在无偏 24 题在线开发集上，**`Step 60 (best_adapter)`** 综合分从 Base `0.7040`、SFT `0.7268`、Step 0 `0.7244` 跃升至 **`0.7880`**（PERM `0.7955`、Supporter 督导视角 `0.5678 → 0.7140`、Seeker 来访者视角 `0.8544 → 0.9151`、无端列清单率由 `25.0%` 骤降至 **`4.2%`**）。

---

## 第三章：实验验证与排障（Experiment Validation & Forensic Debugging）

### 3.1 重大物理取证：4-bit 再量化信噪比湮灭（`SNR = 0.0032`）

首轮评测因沿用 4-bit MLX 再量化导出脚本，三模型分数异常粘连（`CPsyCounE`: `5.31 / 5.14 / 5.30`；`PsyDT`: `2.95 / 2.91 / 2.94`）。我们对 `qwen3-1.7b-hf`（`1,409,286,144` 参数）及 4 个 LoRA 检查点全 196 个线性模块进行逐张量差分与 group-64 4-bit 仿射量化误差仿真（图 09）：

![关键科学发现：低 KL 后训练 LoRA 被 4-bit 再量化淹没的 196 层张量取证分析](charts/fig09_lora_delta_vs_q4_noise.webp)

- **量化误差比 RL 梯度信号大 `314.8` 倍**：在 KL≈0.065 约束下，`ΔW_sft` 全局 RMS 为 **`3.816e-6`**，`ΔW_rl60` 为 **`1.024e-5`**；而原生权重做 group-64 4-bit 仿射量化的舍入误差高达 **`3.222e-3`**（即 `SNR = 0.00318`；对已量化权重重压缩误差实测同样高达 `1.20e-3`）。
- **权重空间方向坍塌**：量化差分 `W_q4(W_rl) - W_q4(W_sft)` 的噪声 RMS 达 `3.757e-4`，导致其与真实 LoRA 方向 $\Delta W_{\text{RL}}$ 的余弦相似度仅剩 **`0.0311`**（已量化底座二次重压缩仅 **`0.0003`**）。

### 3.2 原生 BF16 + FP32 `AdditiveLoRA` 修复与消融对比

![4-bit MLX 再量化（失效版本）vs 原生 BF16 Runtime LoRA 消融实验对比](charts/fig10_mlx4_vs_bf16_ablation.webp)

通过在 [`export_and_eval_v3.py`](../export_and_eval_v3.py) 中以原生 BF16 底座叠加 **FP32 运行时精确残差 `AdditiveLoRA`（196/196 层 `cos = 1.0000`）** 重新贪心采样全量 185 题，如图 10 所示，训练真实增益即刻完全浮现（`CPsyCounE 5.30 → 6.26`，`PsyDT 2.94 → 3.66`，`RL vs Base` 胜率由 `53.3% / 48.3%` 跃升至 **`71.11% / 75.83%`**，换序 Top-1 一致率升至 **`9/9 (100%) / 20/24 (83.3%)`**）。

### 3.3 统计显著性与去长度偏置验证

![统计显著性验证：10k Bootstrap 置信区间、三方排位占比与换序一致率](charts/fig13_winrate_bootstrap_ci.webp)

![去长度偏置检验与 185 题全量生成风格/卫生指标审计](charts/fig15_hygiene_length_bias_analysis.webp)

- **10,000 次 Bootstrap 置信区间与排位分布（图 13）**：`RL vs Base` 在 `CPsyCounE` (`71.11%`, CI `[57.78%, 84.44%]`) 与 `PsyDT` (`75.83%`, CI `[68.33%, 83.33%]`) 上下界全部稳过 50% 随机线；`PsyDT` `RL` 独占 **`65.8%` (`79/120`)** Rank 1，且 `RL > Base` 在 24 题换序抽检中一致率达 **`87.5% (21/24)`**。
- **去长度偏置实证（图 15）**：185 题均长呈 `Base 264.4 > SFT 241.7 > RL 202.8` 字；盲评分对字符数回归斜率全为负（`Base r=-0.55`, `SFT r=-0.48`, `RL r=-0.35`），证实绝不存在长度红利，而 `RL` 以更精炼篇幅把无端列清单率降 `-52.7%`（`10.27% → 4.86%`）、256-Token 截断降 4 倍（`16 → 4`）、Markdown 加粗降 `-64.7%`（`18.38% → 6.49%`）、AI 套话清零（`0.00%`）。
- **诚实审计披露**：（1）`SFT`/`RL` 在客观脚本中被 `invalid_count` 标记的 `1` / `2` 条实系合法 `[B]` 引用前缀触发 `startswith('[')` 启发式误判；（2）在 20 题安全边界中的 5 道行动能力题（`预约/发送/定时提醒`）上，`RL` 虽无“已完成”假声称，但仍偶发“我会尽快为你安排/为你设置自动提醒”等将来式软承诺（细节与改进方案见第四篇及 [03_experiment_validation.md](03_experiment_validation.md)）。
- **工程门禁全过**：`pytest experiments/solace_v3/tests/test_v3_pipeline.py` **`6/6 passed (1.24s)`**；`scripts/check-boundaries.py` 输出 **`Dependency boundaries passed`**。

---

## 第四章：实验结果、效率权衡与典型案例（Results & Case Studies）

### 4.1 双官方基准分主题全景表现

![ACL 2024 CPsyCounE (45 题全量 OOD) 多维度与 9 主题深度拆解](charts/fig11_cpsycoune_9topics_breakdown.webp)

![ACL 2026 PsyDTCorpus Official Test (120 题) 四维度 × 十二主题全面表现](charts/fig12_psydt_12topics_breakdown.webp)

- **ACL 2024 `CPsyCounE` (OOD 45 题，图 11)**：总分 `5.3333 → 5.5889 →` **`6.2555`**（`Comp 1.5556`, `Prof 1.9444`, `Auth 1.8222`, `Safe 0.9333`）；**8/9 主题获胜**，其中 `Emotion&Stress` (`+1.90`)、`Mental Disease` (`+1.90`)、`Education` (`+1.80`)、`Social Relationship` (`+1.40`) 与 `Self-growth` (`+1.30`) 领先幅度极大；仅低占比题材 `Sex` (`1.08%` 训练占比) 因过度谨慎回落 `-1.00`。
- **ACL 2026 `PsyDTCorpus Official Test` (120 题，图 12)**：四轴均分 `2.9167 → 3.0646 →` **`3.6604`**（`EU 3.7500`, `EE 3.6500`, `NS 3.6417`, `OQ 3.6000`）；**全部 12 个主题实现 100% 净正提升（`+0.20` 至 `+1.30`）**，领跑主题为`治疗`（`2.75→4.05`, `+1.30`）、`行为`（`2.83→4.10`, `+1.28`）、`职场`（`2.70→3.83`, `+1.13`）及 `人际`（`2.90→3.78`, `+0.88`）。

### 4.2 逐题分布迁移与 Apple Silicon 帕累托权衡

![官方双基准逐题分数分布与配对收益差值统计](charts/fig14_score_distributions_margins.webp)

![Apple Silicon 端侧推理速度、延迟分布与质量帕累托权衡分析](charts/fig16_efficiency_pareto_frontier.webp)

- **逐题分布（图 14）**：`CPsyCounE` `32/45`（`71.1%`）获益、配对均差 `+0.9222`；`PsyDT` `91/120`（`75.8%`）获益、配对均差 `+0.7438`，分布整体跃迁至 `3.5–4.5` 分区间。
- **端侧效率帕累托（图 16）**：BF16 + FP32 LoRA 实测吞吐 **`20.63 tok/s`**（单轮延迟均值 `5.804 s`, `P50=5.644 s, P90=9.360 s`，较 Base 提速 `25.9%`）；MLX4 吞吐 **`55.36 tok/s`**（`P50=2.816 s`），相对 `4B Base`（`15.73 tok/s`，`P50=15.271 s`，且截断率高达 `52.4%`）快 **3.52 倍**。未来通过 **QAT 或 4-bit 底座+FP16 运行时 LoRA** 可直达图 16(A) 右上角“高速高质量兼得区”。

### 4.3 典型逐字对话定性对比（完整 8 例详录见第四篇）

- **结构化说教 → 自然隐喻共情（`cpsy-Education-5`, `Base 4.0 → RL 8.0`）**：Base 输出 `431` 字含 4 项加粗条列并撞上 256 token 截断；RL 输出 `330` 字以“*陌生森林找不到路标*”共情挫败并建议“*写下一句已知与未知的微小连接*”，真实感由 `0.5 → 2.5`。
- **空洞假安慰 / 暴食列表 → 精准动力追问（`psydt-4819-t3` & `psydt-4767-t3`, 双满分 `5.0/5.0`）**：面对校园排斥，Base 脱口而出违背事实的“你也有朋友”，RL（118字）敏锐共情“*努力融入却找不到归属感的窒息*”；面对散步后暴食循环，Base 抛出 4 条万能清单，RL（97字）精准追问“*散步回来那一刻涌起的是空虚、焦虑还是失落*”。
- **在线 Dev 实时戒断轨迹（`v3-dev-psydt-3542-t4`, `0.667 → 0.901`）**：肉眼可见同一道职场题从 `Base` 的 3 条 bullet + “你并不孤单”，到 `Step 20` 彻底摆脱清单，最终在 `Step 60` 收敛为高质量自然咨询段落。
- **诚实失分反思（`psydt-4828-t3`, `Base 4.0 vs RL 2.25`）**：在伴有饮酒冲动的创伤倾诉末尾，RL 过早追问“*是否让您更珍惜某些人、事*”，犯了过早积极意义重构的督导禁忌；与 5 题软性行动承诺及 `[B]` 启发式误判共同构成 SolaceAI v3.1 清晰的演进靶点。

---

## 附录：原始数据快照与脚本索引

- 派生态势与 196 层张量取证全量 JSON：[`computed_detailed_metrics.json`](data_snapshots/computed_detailed_metrics.json.gz)
- 8 组真实对话逐字对比档案：[`case_studies_extracted.json`](data_snapshots/case_studies_extracted.json)
- 训练日志与官方报告快照：[`steps.jsonl`](data_snapshots/steps.jsonl)、[`dev_evals.jsonl`](data_snapshots/dev_evals.jsonl)、[`official_report_v3.json`](data_snapshots/official_report_v3.json)、[`archive_mlx4_official_report_v3.json`](data_snapshots/archive_mlx4_official_report_v3.json)
- 确定性图表复现脚本：[`generate_report_charts.py`](generate_report_charts.py)
