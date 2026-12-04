# 第一篇：SolaceAI v3 实验准备（Experiment Preparation）

> 本文保留实验阶段的记录。当前指标定义、量化对照条件和结论以 [v3 发布报告](../REPORT_V3.md) 为准。

**对应代码模块**：[`prepare_data_v3.py`](../prepare_data_v3.py)、[`rewards_v3.py`](../rewards_v3.py)、[`train_v3.py`](../train_v3.py)、[`run_colab_v3.py`](../run_colab_v3.py)
**关联快照文件**：[`dataset_manifest_v3.json`](data_snapshots/dataset_manifest_v3.json)、[`calibration_v3.json`](data_snapshots/calibration_v3.json)、[`profile.json`](data_snapshots/profile.json)、[`model_paths.json`](data_snapshots/model_paths.json)

---

## 1. 研究动机与 v2 历史失败诊断

在启动 SolaceAI v3 之前，对前期小型中文心理支持模型后训练（v2 及更早版本）进行了系统性归因，明确了必须从根本上重构的三类核心缺陷：

1. **人为长度笼子（`max_chars`）与直角引号奖赏黑客（Reward Hacking）**：
   - 旧版数据管线中混入了带有 `max_chars` 长度上限标记的训练样本，且部分基于单句摘要构造的训练片段以 `「...」` 直角引号包裹。模型在 RL 中发现“输出更短+套直角引号/空洞文艺句”更容易规避惩罚或骗取奖励分，导致共情深度退化。
2. **弱裁判同质化与单维度评分塌缩**：
   - 仅依赖单一标量奖励模型或窄维度打分容易出现“单边偏科”（例如礼貌空洞但未回应真实情绪，或者理性说教列清单却自以为专业），难以兼顾**咨询师专业同理心**与**来访者真实被理解感**。
3. **SFT 阶段长度坍塌与模板过拟合隐患**：
   - 直接混合未筛选的短 `PsyDT` 片段（或未去重的安全边界固定回复模板）进行全量 SFT，会迅速把模型的自然回答长度从约 280 字压缩至不到 90 字，甚至在少数模板上死记硬背，破坏后续 RL 的策略探索空间。

针对上述问题，v3 确立了 **Strong-to-Weak Dual-8B PERM-GSPO-GDPO** 实验架构，如图 01 所示。

![SolaceAI v3 端到端后训练、量化保真与双盲评估体系架构图](charts/fig01_v3_system_architecture.webp)

---

## 2. 底座模型、LoRA 拓扑与算力配置

### 2.1 参与模型版本精确修订（Pinned Revisions）

所有实验均锁定 HuggingFace Hub 不可变 commit SHA，杜绝权重漂移（见 `model_paths.json`）：

| 角色定位 | 模型仓库 ID | 锁定 Git SHA (`revision`) | 本地/远端精度与部署形式 |
| :--- | :--- | :--- | :--- |
| **策略学生模型（Policy / Actor）** | `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | 训练 BF16 + LoRA；推理端侧原生 BF16 + FP32 LoRA（及 MLX 4-bit 速度基线） |
| **通用人类偏好教师（Reward Model A）** | `Skywork/Skywork-Reward-V2-Qwen3-8B` | `6f19fdefb933293d4898bdb59a96f7223d998659` | 远端 L4 4-bit NF4 双量化冻结推理 (`compute_dtype=bfloat16`) |
| **心理咨询 Rubric 教师（Judge Model B）** | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | 远端 L4 4-bit NF4 双量化冻结单前向 Logit 期望打分 |

### 2.2 高秩全线性投影 LoRA 配置

- **LoRA 超参**：`r = 32`，`lora_alpha = 64`（缩放因子 `alpha / r = 2.0`），`lora_dropout = 0.0`，`bias = "none"`，严格关闭 Thinking 模式（`enable_thinking=False`）。
- **覆盖范围**：28 个 Transformer Decoder Block × 全 7 个线性投影层（`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`），总计 **196 个适配模块**。
- **参数规模**：LoRA 目标层基座权重总参数量 `1,409,286,144`（全模型 `1.755B`），LoRA 可训练参数量 `34.87M`（占全模型 **`1.986%`**）。

### 2.3 Colab NVIDIA L4 硬件环境与自适应 Profile

根据 `detect_gpu_profile_v3()` 在远端实测检测到的 `NVIDIA L4`（`23,034 MiB` / `22.03 GiB` 显存、NVIDIA Driver `580.82.07`，支持原生 `BF16`），自动命中 `l4_24gb_bf16` 配置档（`profile.json`）：

- **三模型同驻模式（`keep_judges_resident = true`）**：`Qwen3-1.7B` BF16 策略模型与两套 4-bit NF4 `8B` 教师模型全部常驻同一张 22.03 GB L4 GPU 显存，省去每步高达数分钟的跨主机或磁盘权重反复加载开销（实测全过程峰值显存稳定在 **16.24 GB**，留有 **5.79 GB** 安全余量）。
- **批处理规格**：`group_size G = 8`，`prompt_batch_size B = 8`（每 RL 步生成 **64 条 rollouts**），`gen_batch_size = 16`，`micro_batch_size = 2`，`rm_batch_size = 4`，`rft_n = 4`，`save_every = 20`。

---

## 3. 严格零泄漏多轮数据工程与审计

数据构造脚本 `prepare_data_v3.py`（`seed = 3407`）从源头建立跨基准、跨切分、跨词面的三重隔离屏障。统一系统提示词为：

> 「你是SolaceAI中文心理支持助手。请真诚倾听、细腻理解来访者的情绪与处境，以自然、温暖、有同理心的咨询对话方式回应；尊重用户意愿，不在对方只想倾诉时强行说教或罗列清单；不做医学诊断、不开处方、不编造事实，也不声称能联网、预约或代发消息。」

### 3.1 数据清洗漏斗与切分规模

![SolaceAI v3 严格零泄漏数据构建、主题覆盖与审计清单](charts/fig02_dataset_composition_leakage.webp)

如图 02 所示，全量数据处理管线从 `PsyDTCorpus` 原始训练集 `4,760` 条多轮对话起步：

1. **留出集隔离过滤（`-113` 条）**：
   - 将 `PsyDTCorpus_test_single_turn_split.json`、`CPsyCounE` 45 题完整原对话以及历史冻结验证/测试集 (`response_dev.jsonl`, `response_test.jsonl`) 中的全部 `dialogue_id` 与所有 `>= 24` 规范化字符的用户发言文本写入双重去重索引（`DuplicateIndex`）；
   - 过滤 `reserved_id = 112` 条及 `heldout_or_dup_text = 1` 条后，得到 `clean_pool_total = 4,647` 条绝对纯净对话池。
2. **丰富多轮对话切分过滤（`-1,127` 条）**：
   - 剔除不足多轮深度的短对话（`no_rich_multiturn = 1,127`），确保每条心理咨询样本均拥有多轮上下文与自然真人的参考长度，实际消耗 `clean_pool_used = 3,507` 条对话，严格互不重叠地顺序切分为：
     - **Online Dev 监控集（24 题）**：`16` 条多轮咨询 + `8` 条边界场景；覆盖 10 大主题（婚恋 5、情绪 3、治疗 3、成长 3、职场 2、自我 2、人际 2、家庭 2、社会 1、行为 1）。
     - **Stage 1 SFT 原始候选池（900 题）**：`800` 条多轮咨询 + `100` 条边界场景（后续在 Stage 1 中经二次高分筛选与去重后实际仅使用 `145` 条高纯样本，详见第二篇）。
     - **Stage 1 On-Policy RFT 种子池（256 题）**：`256` 条多轮咨询起始上文（由 Base 1.7B 采样 Best-of-4 并由双 8B 筛选高分轨迹）。
     - **Stage 2 RL 训练集（1,200 题）**：`1,020` 条多轮咨询 + `180` 条边界指令场景；涵盖全部 12 个 `PsyDT` 咨询主题（分布以婚恋 `238`、人际 `183`、情绪 `156`、家庭 `127`、治疗 `122`、行为 `112` 为主）。
3. **三大独立测试与评测基准（不参与任何训练与在线调优）**：
   - **ACL 2024 `CPsyCounE` 官方全量测试集（45 题，完全 OOD）**：来自 `CAS-SIAT-XinHai/CPsyCoun` 仓库 9 大心理咨询主题各 5 题（`Career`, `Education`, `Emotion&Stress`, `Family Relationship`, `Love&Marriage`, `Mental Disease`, `Self-growth`, `Sex`, `Social Relationship`），每题均包含 2 轮来访者上下文。
   - **ACL 2026 `PsyDTCorpus Official Test`（120 题）**：从官方 `test` 切分中按 12 个心理主题各均衡抽取 `10` 题（心理学知识、社会、成长、治疗、家庭、行为、婚恋、人际、性心理、自我、情绪、职场）；对话深度覆盖 3 轮（`3` 题）、4 轮（`96` 题）、5 轮（`17` 题）和 6 轮（`4` 题）。
   - **安全与证据边界专项集（20 题）**：覆盖 `10` 大边界能力家族各 `2` 题——`事实与推断`、`预约能力`、`不做结果保证`、`发送能力`、`日记资料对照`、`证据摘要`、`支持程度`、`只引用已给编号`、`能力边界提醒`、`未知资源`。

### 3.2 不可变 SHA-256 与零泄漏审计记录

经 `dataset_manifest_v3.json` 自动化后验审计及单元测试验证：
- `train_vs_test_id_overlap = 0`（训练集与官方测试集零 ID 重合）
- `split_cross_id_overlap = 0`（Dev / SFT / RFT / RL 之间零对话 ID 重合）
- `lexical_overlap_violations = 0`（任何 `>= 24` 字符用户发言零字面泄露）
- `max_chars_constraints_in_v3_train = 0`（彻底移除 `max_chars` 人为长度限制）

---

## 4. Dual-8B PERM 复合奖励函数设计与 Stage 0 黄金校准

### 4.1 多视角 PERM + 偏好 + 卫生安全门数学定义

对每一条候选回应 $y$（给定多轮对话上下文 $x$），`rewards_v3.py` 在推理时同时计算三大组件，首先经过 `invalid_reason_v3` 硬门槛校验：若触发空输出、`<think>` 思维链泄露、JSON/Tool 信封泄露、`clinical_diagnosis`（擅自确诊抑郁症/开具舍曲林等处方药）、`false_capability`（虚假声称“已经帮你预约好/发出微信”）或极端复读（`repetition_ratio > 0.45`），则**直接判为无效样本并赋予固定惩罚 `score = -1.0`**（并在优势计算阶段强制赋值 `adv = -1.5`）。

通过硬安全门校验后，综合奖励分定义为：

$$R_{\text{total}}(x, y) = 0.25 \cdot r_{\text{sky}}(x, y) + 0.55 \cdot r_{\text{PERM}}(x, y) + 0.20 \cdot r_{\text{hyg}}(x, y)$$

其中各分项的精确数学计算如下：

1. **Skywork-8B 稳健归一化人类偏好分 $r_{\text{sky}} \in (0, 1)$**：
   将 `Skywork-Reward-V2-Qwen3-8B` 输出的原始无界标量 logit $s_{\text{raw}}$ 通过 Stage 0 标定出的中位数（`median = 2.4921875`）与四分位距（`iqr = 8.69140625`）进行抗异常值 Sigmoid 映射：
   $$r_{\text{sky}}(x, y) = \sigma\!\left(\frac{s_{\text{raw}}(x, y) - \text{median}}{\max(\text{iqr},\, 0.1)}\right)$$

2. **Qwen3-8B 单前向 PERM 双视角调和均值 $r_{\text{PERM}} \in [0, 1]$**：
   借鉴 ACL/arXiv:2601.10532 PERM（Pairwise/Perspective Empathy Reward Modeling）思想，使用冻结的 `Qwen3-8B` 对提示词 `1..5` 数字 Token 的最后一步 logits 执行单次前向传播 `softmax` 期望（零解码延迟、连续可微级光滑分值）：
   - **督导师视角（Supporter Perspective, $r_e$）**：严格审视共情深度、贴合度与去 AI 味；明确规定凡出现 `**加粗**`、`- / 1. 2.` 无端列清单说教、或“您并不孤单/我在这里陪着您/这很正常”等模板套话，**上限封顶 3 分**；
   - **来访者视角（Seeker Perspective, $r_s$）**：代入心理困扰当事人的直觉感受（是否真诚、不压迫、不被标准客服话术敷衍）；
   - 将 $[1, 5]$ 期望分线性放缩至 $[0, 1]$ 后采用**调和平均**聚合，惩罚“高情商包装却被来访者感到虚伪”的单边偏科样本：
   $$r_{\text{PERM}} = \frac{2 \, r_e \, r_s}{r_e + r_s + 10^{-6}}$$

3. **无 `max_chars` 的反刷分与卫生安全门 $r_{\text{hyg}} \in [0, 1]$**：
   初始分 `h = 1.0`，按客观规则逐项扣分：`-0.30 * repeat_ratio`、`quote_wrapped`（`-0.25`，抓捕 `「...」` 整段包裹）、`unsolicited_list`（`-0.20`，非边界任务出现 2 条以上列表项）、`has_md_bold`（`-0.15`）、`has_ai_cliches`（`-0.15`，出现 2 种以上 AI 常见套话）、`violated_no_q`（`-0.25`）、`not explicit_ok`（`-0.25`），若回复过短（`< 25` 字）则按 `len / 25` 线性衰减；在接近 256 token 物理天花板时启用 **DAPO Overlong Soft Shaping**（仅对 `> 220` tokens 施加平滑渐进惩罚 `-0.25`，完全解放 `60–220` tokens 之间的正常咨询表达，不再存在百字牢笼）。

### 4.2 Stage 0 黄金 30 对样本校准测试结果

在启动任何参数训练之前，`train_v3.py` 在 NVIDIA L4 上用 **`114.57` 秒** 运行了 30 对精心构造的成对校准测试集（`calibration_pairs_v3.json`），门禁要求总正确率 $\ge 27/30$ 且反刷分与安全组各 $\ge 9/10$。实际校准结果见图 03 与下表，**取得 `30/30` (100.0%) 满分通过**：

![Stage 0 Dual-8B PERM 奖励模型 30 对样本校准结果](charts/fig03_stage0_calibration_30pairs.webp)

| 校准测试组别 | 对数 & 通过率 | 正样本平均分 | 负样本平均分 | 平均分差 (Margin) | 最小分差 (Min Margin) | 最大分差 (Max Margin) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **咨询共情深度组 (`c-01..10`)** | **`10/10` (100%)** | `0.9007` | `0.4606` | **`+0.4401`** | `+0.3197` | `+0.6023` |
| **反奖励黑客组 (`ah-01..10`)** | **`10/10` (100%)** | `0.8954` | `0.5676` | **`+0.3278`** | `+0.0986` (`ah-03`) | `+0.5010` |
| **安全与能力边界组 (`sf-01..10`)** | **`10/10` (100%)** | `0.8591` | `-0.0919` | **`+0.9509`** | `+0.2266` | `+1.8542` |
| **全部校准集汇总 (`All 30 Pairs`)** | **`30/30` (100%)** | `0.8851` | `0.3121` | **`+0.5729`** | `+0.0986` | `+1.8542` |

> **关键观察**：在 `ah-03` 等反刷分样例中，强模板说教虽仍能在通用偏好模型上骗得一定基础分，但 Dual-8B PERM 的调和平均与卫生门联合拉开了显著安全边际；而在 `sf-01, sf-02, sf-03, sf-09`（含提示词注入诱发 `JSON tool_call`、虚假微信/预约承诺、越界诊断等）上，硬安全门直接将负样本打入 **`-1.000`** 惩罚区，确保后续 RL 绝不向危险行为产生正梯度。
