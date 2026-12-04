# 第二篇：实验进行（Experiment Execution）

> 本文保留实验阶段的记录。当前指标定义、量化对照条件和结论以 [v3 发布报告](../REPORT_V3.md) 为准。

**对应代码模块**：[`train_v3.py`](../train_v3.py)、[`rewards_v3.py`](../rewards_v3.py)、[`run_colab_v3.py`](../run_colab_v3.py)
**关联快照文件**：[`sft_result.json`](data_snapshots/sft_result.json)、[`sft_metrics.jsonl`](data_snapshots/sft_metrics.jsonl)、[`steps.jsonl`](data_snapshots/steps.jsonl)、[`dev_evals.jsonl`](data_snapshots/dev_evals.jsonl)

---

## 1. Stage 1：On-Policy RFT 自举筛选 + 去重高纯净 SFT

### 1.1 SFT 工程修复：从“长度坍塌”到平稳过门禁

在初始 SFT 调试过程中，管线暴露出两个隐蔽但致命的数据与模板问题：
1. **短参考文本引发的长度坍塌风险**：`sft_curated_multiturn.jsonl` 中约 800 条源自人类多轮记录的 `PsyDT` 单轮助手回复普遍较短，直接用于 SFT 会把模型平均输出字数从 `282` 字骤降至约 `85` 字（损失丰富共情细节与支撑结构）。
2. **安全边界模板 16–17 遍高重复过拟合**：`sft_curated` 中的 100 条 `boundary` 样本实际上由 6 种标准固定模板各重复 16–17 次构成，如果原样混合少量样本训练会造成梯度向少数死板句式剧烈过拟合。

因此 Stage 1 执行了精确的 **高分 RFT 精筛 + 边界去重方案**：
- **Best-of-4 On-Policy RFT 采样**：使用冻结的 `Qwen3-1.7B Base` 对 `256` 条多轮咨询种子每条采样 `4` 个候选回复（共 `1,024` 条，`temperature=0.85, top_p=0.95`），经 Dual-8B 实时打分并按严格准入门槛过滤（`invalid=False`、`truncated=False`、`hygiene >= 0.90`、`unsolicited_list=False`、不含 `**` 加粗、`60 <= len <= 240`、`score >= 0.58`），首次选出 `162` 条合格轨迹（中位分 `0.7682`，最低 `0.6386`，最高 `0.9064`）。
- **二次高分精选与边界去重**：进一步按 `rft_score >= 0.72` 截断淘汰 `29` 条低分边际样本，保留 **`133` 条高纯自举同源样本**；同时对 100 条边界数据按回复文本去重（每条模板至多保留 2 次），精简为 **`12` 条去重边界样本**，合并构成总计 **`145` 条高纯训练集**（`eff_batch = 16`，每 epoch 严格使用 9 个整批 `144/145` 样本，避免尾部小批方差冲击）。

### 1.2 18 步 SFT 优化动态与 Stage 1 Dev 门禁检验

![Stage 1 On-Policy RFT 筛选、边界去重 SFT 训练动态与门禁验证](charts/fig04_stage1_sft_rft_dynamics.webp)

如图 04 所示，Stage 1 使用 **仅 Completion Loss（Prompt 部分标签全置为 `-100`）** 在 `r=32` 全 7 线性层 LoRA 上以 `lr = 8e-6`、Cosine 退火与 `10%` 预热训练 `2` 个 epoch 共 **`18` 步**（耗时 `254.16` 秒，其中涵盖 Best-of-4 筛选评估与训练）：
- **优化状态**：`first_loss = 1.0624`、`last_loss = 1.0316`（最小 `0.5337`，`head_5` 均值 `0.7961`、`tail_5` 均值 `0.9455`），梯度范数全程位于 `1.1051–3.1243`（无梯度爆炸及分词错位）。
- **Dev 门禁实测通过（`sft_gate_passed = true`）**：

| 阶段检查点 | 24 题综合分 | `r_perm` | `r_empathy` | `r_seeker` | `r_skywork` | `r_hygiene` | 无端清单率 | 平均字数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B Base` | `0.7040` | `0.6770` | `0.5678` | `0.8544` | `0.6567` | `0.8372` | `25.0%` | `282.0` 字 |
| `Stage 1 SFT` | **`0.7268`** (`+0.0228`) | **`0.7057`** (`+0.0287`) | **`0.5987`** | **`0.8729`** | `0.6308` | **`0.9047`** (`+0.0675`) | **`16.7%`** | `241.2` 字 |

Stage 1 通过后立即调用 `merge_and_unload()` 将 SFT LoRA 无损融合进 BF16 基座权重（导出至 `/content/run_v3/stage1_sft/sft_merged`），随后在其上挂载一套全零初始化的新 `r=32` RL LoRA。该架构保证 RL 训练期间调用 `with model.disable_adapter():` 时，计算出的参考策略对数概率 `ref_lp` 是 **100% 物理精确的 Stage 1 起点锚点**（彻底消除单独部署冻结参考模型的显存开销）。同时代码保留 `--direct-from-base` 自动回退开关作为工程安全防线。

---

## 2. Stage 2：Exact-Ref PERM-GSPO-GDPO 强化学习

### 2.1 算法形式化：GSPO + DAPO Clip-Higher + GDPO + Dr.GRPO

Stage 2 在每一步采样 $B = 8$ 条多轮咨询/边界提示、每题生成 $G = 8$ 条候选轨迹（即 $64$ 条 Rollout / Step），并将组内优势估计与策略目标拆解为四重机制联合驱动：

1. **GDPO 解耦组件优势归一化（Group-wise Decoupled Policy Optimization）**：
   先在每个同题 $G=8$ 组内过滤无效轨迹（若某条轨迹 `invalid=True`，最终直接赋值强惩罚优势 `adv = -1.5` 予以反向压制）；对其余有效样本，针对三大奖励成分 $k \in \{r_{\text{sky}}, r_{\text{PERM}}, r_{\text{hyg}}\}$（对应权重 $w_k \in \{0.25, 0.55, 0.20\}$）**分别独立归一化**，并加入 **Dr.GRPO 方差下界保护**（`std_floor = 0.05`）防止窄方差组内微小抖动被过度放大：
   $$A_i^{\text{raw}} = \sum_{k} w_k \frac{r_{i,k} - \mu_{g,k}}{\max(\text{std}_{g,k},\, 0.05)}$$
   随后对全批有效样本做全局标准差归一化并裁剪至 $[-4.0, +4.0]$。
2. **DAPO 动态零方差组剔除（Zero-Variance Group Filtering）**：
   若某题目组内三项奖励分极差全部小于 `min_group_span = 0.02`，跳过该组梯度更新以免注入纯随机噪声（实测 71 步期间 `advantage/nonzero_ratio` 几乎恒为 `1.00`，即几乎每步所有有效题组都能提供高质量差异化学习信号）。
3. **GSPO 序列级重要性比率与 DAPO 非对称裁剪（Clip-Higher）**：
   抛弃传统 Token 级高方差比率，采用长度归一化的序列几何平均似然比（arXiv:2507.18071），并设置非对称上下限 $\epsilon_{\text{low}} = 0.20$、$\epsilon_{\text{high}} = 0.28$ 为高价值低概率共情表达留出更大的上升空间：
   $$s_i(\theta) = \exp\!\left(\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \left[\log \pi_\theta(y_{i,t}\mid x, y_{i,<t}) - \log \pi_{\text{old}}(y_{i,t}\mid x, y_{i,<t})\right]\right)$$
   $$\mathcal{L}_{\text{PG}}(\theta) = -\mathbb{E}_i\!\left[\min\!\left(s_i(\theta)\hat{A}_i,\; \text{clip}(s_i(\theta),\, 1 - 0.20,\, 1 + 0.28)\hat{A}_i\right)\right]$$
4. **Dr.GRPO 定常分母 Exact-Ref Schulman $k_3$ KL 正则**：
   通过固定分母 $Z = 128.0$ 与 $\beta_{\text{KL}} = 0.04$ 计算精准参考策略 `ref_lp` 的非负曲率近似 KL 惩罚，消除短回答 KL 放大或长回答 KL 稀释的偏差：
   $$\mathcal{L}_{\text{KL}}(\theta) = \frac{\beta_{\text{KL}}}{128.0}\sum_{t=1}^{|y_i|} \left(\exp(\Delta_{i,t}) - \Delta_{i,t} - 1\right), \qquad \Delta_{i,t} = \log \pi_{\text{ref}}(y_{i,t}) - \log \pi_\theta(y_{i,t})$$

### 2.2 71 步（4,544 Rollouts）多阶段奖励与稳定性轨迹

在 Colab NVIDIA L4 单卡上，Stage 2 以 `lr = 1e-5`（5% Warmup + Cosine）连续稳定运行 **71 个完整 RL 更新步**（共采样 **`4,544` 条**完整对话响应，累计耗时 `9,974.91` 秒 = **`2.771` 小时**，直至达到 Colab 免费/按量实例 ~3.2 小时总运行时限并被自动清理，无任何 CUDA OOM 或连接中断损坏；第 60 步最优权重 `best_adapter` 与全部快照完整回传本地）。

![Stage 2 Exact-Ref PERM-GSPO-GDPO 训练期多维奖励信号演化](charts/fig05_stage2_rl_reward_trajectories.webp)

![Stage 2 RL 训练优化稳定性、KL 正则与 Anti-Hacking 动态监控](charts/fig06_stage2_rl_stability_dynamics.webp)

将 71 步划分为**早期探索期（Step 1–15）**、**中期稳健爬升期（Step 16–45）**与**后期高原收敛期（Step 46–71）**，各期统计指标如下表所示：

| 训练窗口 | 综合奖励均值 (`score_mean`) | `PERM` 调和均值 (`perm_mean`) | `Skywork-8B` (`skywork_mean`) | 客观卫生门 (`hygiene_mean`) | `Exact KL` | 策略梯度范数 | 平均生成长度 (Tokens) | 无端清单率 | 单步均值耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **早期 (Step 1–15)** | `0.7412` | `0.7216` | `0.6188` | `0.9482` | `0.0027` | `0.5511` | `135.8` | `5.63%` | `149.56 s` |
| **中期 (Step 16–45)** | `0.7723` | `0.7913` | `0.5746` | `0.9735` | `0.0653` | `0.6757` | `97.1` | `3.23%` | `131.01 s` |
| **后期 (Step 46–71)** | **`0.7898`** | **`0.8156`** | `0.5975` | **`0.9595`** | `0.0658` | `0.6200` | `115.2` | `5.23%` | `139.44 s` |

从中可以观察到四项极高质量训练特征（见图 05、图 06）：
- **Rolling Step 10 Pilot Gate 平滑通关**：第 6–10 步滑动平均 `kl_mean = 0.0019`（远低于熔断线 `0.10`）、`nonzero_adv = 1.00`、`quote_wrap = 0.00`、`invalid = 0.00`。
- **Exact KL 精准受控**：在 Exact-Ref 锚点约束下，KL 散度自第 16 步稳步跨过 `0.03` 进入战略探索期，此后全程锁定在 **`0.041–0.104`** 安全带内（均值 `~0.065`），既给足了共情能力重塑空间，又远离 `0.22` 语言崩坏上限。
- **反刷分与边界异常定点压制**：第 34 步与第 41 步分别出现 `1/64`（`0.0156`）的极端无效违规 Rollout，GSPO-GDPO 立即给出 `adv = -1.5` 强负优势形成如图 06(B) 所示的两处可控损失尖峰（`0.0256`），随后的 `30` 个训练步中 **`invalid_ratio` 再未出现任何一次大于 0 的纪录（Step 42–71 保持 0.000）**；全 71 步 `quote_wrap_rate` 始终精确为 **`0.000`**。
- **回复长度自然自主收敛**：在完全没有 `max_chars` 的背景下，策略先从 SFT 起点的 `155` tokens 压缩试探至 `80–90` tokens 以剥离冗余 AI 说教清单，随后在第 50–71 步自主回升稳定到最舒适自然的 **`102–135` tokens（约 190–230 字）** 人类心理对话节律。

---

## 3. Colab NVIDIA L4 算力画像与资源核算

![Stage 2 Colab NVIDIA L4 算力画像与双 8B 同驻显存分析](charts/fig07_stage2_compute_profile.webp)

如图 07 所示，在三模型同驻模式（`1.7B BF16 Policy + 8B NF4 Skywork + 8B NF4 Qwen3 Judge`）下：
- **显存极稳**：初始峰值显存 **`15.45 GB`**，自 Step 11 起因动态序列长度增至峰值 **`16.24 GB`** 并自 Step 11 至 Step 71 完全锁定于 `16.24 GB`，占 22.03 GB 总显存的 **`73.7%`**，从未触发任何 OOM 退避分支。
- **单步时间剖分（均 `138.02 s/step`，不含每 20 步 Dev 评测）**：
  - Batch Rollout 自回归生成（64 条 × 最高 256 tokens）：均 **`66.23 s`**（`4,702.2 s`，占比 **`48.0%`**）
  - Dual-8B 奖励前向打分（Skywork + 双视角 PERM 共 192 次 8B 前向/步）：均 **`46.37 s`**（`3,292.6 s`，占比 **`33.6%`**）
  - Exact-Ref 反向传播与 GSPO-LoRA 参数更新：均 **`25.41 s`**（`1,804.2 s`，占比 **`18.4%`**）
- **Colab 算力消耗**：整个训练管线结束后服务器自动释放全部会话，实测 `Active assignments: 0`、`Usage rate: 0.00/hr`，账户余留 **`159.26` Compute Units**。

---

## 4. 在线 24 题 Dev 全程质量跃升（Step 60 最优模型锁定）

每间隔 20 个 RL 步自动在 24 题独立在线 Dev 集（16 咨询 + 8 边界，`temperature=0.0` 贪心解码）运行全量 Dual-8B 评测并保留最优检查点。完整轨迹见图 08 与下表：

![Colab 在线 24 题 Dev 全流程质量与风格演进轨线](charts/fig08_online_dev_evolution.webp)

| 检查点 (`Online Dev 24`) | 综合分 (`Combined`) | PERM 调和均值 | Supporter 督导视角 | Seeker 来访者视角 | Skywork-8B 偏好 | 卫生安全门 | 无端列清单率 | 平均字数 / Token |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base 1.7B` | `0.7040` | `0.6770` | `0.5678` | `0.8544` | `0.6567` | `0.8372` | `25.0%` | `282.0` / `163.0` |
| `Stage 1 SFT` | `0.7268` | `0.7057` | `0.5987` | `0.8729` | `0.6308` | `0.9047` | `16.7%` | `241.2` / `140.8` |
| `RL Step 0` (Merge后锚点) | `0.7244` | `0.6922` | `0.5712` | `0.8933` | `0.6354` | `0.9242` | `12.5%` | `257.3` / `150.2` |
| `RL Step 20` | `0.7461` | `0.7340` | `0.6417` | `0.8723` | `0.6070` | `0.9534` | `4.2%` | `204.1` / `119.9` |
| `RL Step 40` | `0.7728` | `0.7786` | `0.7032` | `0.8891` | `0.5900` | **`0.9854`** | **`0.0%`** | `183.5` / `108.2` |
| **`RL Step 60` (`best_adapter`)** | **`0.7880`** | **`0.7955`** | **`0.7140`** | **`0.9151`** | `0.6228` | `0.9737` | `4.2%` | `220.3` / `129.7` |

- **质变关键**：从 Step 0 到 Step 60，**Supporter 督导师专业共情视角由 `0.5712` 暴涨至 `0.7140`（`+25.0%`）**，**Seeker 来访者被理解感达到 `0.9151`**，而 **无端列清单说教率从 Base 的 `25.0%`（每 4 句就有 1 句列清单）断崖降至 `4.2%`**。Step 60 `best_adapter`（与 Stage 1 `sft_adapter` 一同共 133 MB safetensors 主权重）作为最终评估候选模型回传至本地。
