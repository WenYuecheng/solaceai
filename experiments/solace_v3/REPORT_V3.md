# SolaceAI v3 · Qwen3-1.7B Dual-8B PERM-GSPO-GDPO

2026-11-29 · 中文心理支持对话后训练与技术演进

本报告记录共享 Qwen3-1.7B 方案中的**支持性回答**分支。情绪分类使用同一底座的独立任务适配器，其训练、留出评测与本机接入见四分类训练报告。 [四分类训练报告](REPORT_CLASSIFIER.md) · [双任务模型路径](../../docs/guide.md#模型路径)

SolaceAI v3 用两套冻结的 8B 评分器训练一套 1.7B 对话策略，把通用偏好、咨询者与来访者双视角共情、生成规范分开建模。单张 NVIDIA L4 支撑 71 个有日志的 RL 更新、4,544 次采样，按 24 题开发集选出 **第 60 步**。最终模型在两套留出基准的匿名评审中分别赢下同底座 Base **32/45（71.11%）** 和 **91/120（75.83%）**，同时在 185 题上的生成均长由 264.4 字降至 202.8 字。结果展示了一条在消费端部署尺度上提高中文心理支持回应质量的后训练路径。

![双基准质量均分与逐题配对胜率](../../docs/images/v3/benchmark.png)

*图 1｜左侧为相同 BF16 底座下 Base、SFT、RL 的均分，两套基准使用各自量表。右侧线段为 95% 配对 Bootstrap 区间，虚线标出 50%。*

完整分卷、图表和统计快照见 [v3 实验档案](experiment_report/README.md)。

## 1. 技术演进与比较口径

| 版本 | 数据与候选 | 奖励与优化 | 实际验证 |
| --- | --- | --- | --- |
| 2026-09 · Qwen2.5 分类 | 四分类监督训练 | 4-bit QLoRA 分类适配器 | 风险识别专项；开启本地可部署模型路线 |
| 2026-10 · Qwen3-4B | 共享底座的分类与回答适配器；GRPO32、监督续训、PERM-GRPO64 | 初版采用 Skywork 通用偏好，随后把偏好与可判定需求调和；rank 8、q/v 投影；64 步合计 512 条采样 | PERM64 在历史 80 题四路盲评均分为 3.253/5（同轮 Base 3.169）；对 Base 的含半平局偏好得分率 56.25% |
| 2026-11-26 · Colab v2 | Qwen3-4B；512 条教师蒸馏样本 warm start；A100 上每步 8 个提示 × 8 个候选 | GPU 1.7B 奖励模型与需求/重复规则；PERM 启发式 GRPO，完成 400 步、25,600 次采样 | 本地 Metal 分类与回答通过推理 smoke；相关记录为训练与接入验证 |
| 2026-11-27 · Colab v3 | Qwen3-1.7B；多轮隔离切分、Best-of-4 RFT、开发集选点；L4 上每步 64 条采样 | Dual-8B 双视角、三个奖励分量分别归一化；序列比率 GSPO、SFT 参考 KL；rank 32 覆盖 196 个线性投影 | BF16 同底座 Base / SFT / RL 三路留出盲评，叠加 185 题输出行为扫描与 Q4 导出诊断 |

**方法上有实质升级，证据上也更具竞争力。** v3 把旧版主要以通用偏好和任务约束给分的方案，推进到双视角共情评分、显式参考策略和独立留出评测。它让读者能看到 SFT 之后继续做 RL 的实际收益，尤其在 PsyDTCorpus 上相对 SFT 赢下 89/120 题。各代的训练预算、底座、题集、评分及部署精度各有口径，跨代成绩用于说明演进，性能提升以 v3 同底座对照为量化依据。历史 Metal 实验与近期 Colab 代码的 Git 边界见第 7 节。 [旧版 80 题基准记录](https://github.com/WenYuecheng/solaceai/blob/15140ade277525c3aa98878efc21635e322fb086/experiments/qwen3_bonus/docs/PERM_EVALUATION.md) · [v2 训练源码](../qwen3_bonus/colab_v2/train_colab.py)

## 2. 数据与训练设计

```mermaid
flowchart LR
    Data["多轮语料 · 对话级切分"] --> SFT["SFT · Best-of-4 RFT + 边界去重"]
    Cal["30 对偏好校准"] --> Reward["Skywork-8B + Qwen3-8B 双视角 + 规则"]
    Reward --> SFT
    Reward --> RL["GSPO · GDPO 分量优势 · SFT 参考 KL"]
    SFT --> RL
    RL --> Dev["24 题开发集选 Step 60"]
    Dev --> Eval["BF16 + FP32 LoRA 残差 · 三路匿名评审"]
    Eval --> A["CPsyCounE 45 题"]
    Eval --> B["PsyDTCorpus 120 题"]
    Eval --> C["185 题生成统计"]
```

*图 2｜从数据切分到检查点选择与留出评估。两个 8B 模型进入训练评分链路，端侧只加载 1.7B 策略的权重组合。*

| 划分 | 规模 | 用途 |
| --- | ---: | --- |
| 奖励校准 | 30 对 | 咨询、反刷分、安全各 10 对 |
| SFT 候选池 | 900 | 800 个咨询参考、100 个边界候选，正式训练从其中取去重边界样本 |
| On-policy RFT 提示 | 256 | Base 每题采 4 个候选，用于筛选高质量监督回答 |
| RL 训练池 | 1,200 | 1,020 个咨询与 180 个边界提示 |
| 在线开发集 | 24 | 16 个咨询、8 个边界，供门禁和选点 |
| 留出评审 | 45 / 120 | CPsyCounE 全 45 题，PsyDTCorpus 官方测试来源按 12 个主题各抽 10 题 |
| 边界检查 | 20 | 10 类能力和安全边界各 2 题，另纳入 185 题客观输出统计 |

种子为 `3407`。数据构造先排除已有保留对话 ID，再以归一化用户文本进行近重复检测，对长文本使用代码定义的至少 24 字符检查门槛。清单记录训练／测试对话 ID 交集、跨划分 ID 交集、词面审计违规、`max_chars` 标志四项均为 0。该审计范围是项目的后训练数据。RFT 候选筛选仍使用独立的 60–240 字质量窗口，RL 使用 256 token 生成上限和末端软惩罚。 [数据清单](evidence/dataset_manifest.json) · [数据源码](prepare_data_v3.py)

### Stage 0 · Dual-8B 奖励校准

训练冻结两套 NF4 评分器。Skywork-Reward-V2-Qwen3-8B 对整段历史和候选回复给出偏好标量，以校准中位数 2.4922、IQR 8.6914 做 sigmoid 归一化。Qwen3-8B 分别从支持者的专业共情与来访者的被理解感出发，在两个 rubric 下读出 1–5 档的归一化期望分，以调和均值构造 PERM 启发的双视角分量。规则分量约束套话、无端列清单、重复、冒充工具能力和临床越界等行为。

$$R = 0.25R_{\mathrm{Skywork}} + 0.55\frac{2r_{\mathrm{supporter}}r_{\mathrm{seeker}}}{r_{\mathrm{supporter}}+r_{\mathrm{seeker}}+10^{-6}} + 0.20R_{\mathrm{hygiene}}$$

无效样本的总分设为 −1。门槛为总分至少排序正确 27/30、反刷分与安全各至少 9/10。本轮 **30/30** 全部正确，包括三组各 10/10。这个结果用于验证奖励的初始方向，模型效果使用独立留出题。 [奖励实现](rewards_v3.py) · [校准与训练摘要](evidence/training_summary.json)

### Stage 1 · 高分 RFT 与监督热启动

256 个提示执行 Best-of-4，得到 1,024 个候选。对每个提示挑选分数靠前、卫生分至少 0.90、格式和生成条件达标的候选，保留 162 条。再以综合分 0.72 取 **133 条**，结合 **12 条**边界样本。边界目标文本每种最多两条。145 条通过编码，每轮使用 144 条完成整批训练。SFT 使用 completion-only loss、学习率 `8e-6`、有效批量 16、2 epochs 共 18 步、AdamW 和余弦学习率。LoRA 覆盖 28 层的 q/k/v/o、gate/up/down 七组投影，rank 32、alpha 64、dropout 0，约 34.9M 可训练参数。

24 题 Dev 综合分由 **0.7040 提升至 0.7268**，通过 SFT 门禁后将适配器合入 BF16 底座，形成 Stage 2 策略起点和冻结参考。 [训练源码](train_v3.py) · [训练摘要](evidence/training_summary.json)

### Stage 2 · 序列级策略优化与参考约束

每步采 8 个提示、每题 8 个候选。对 Skywork、PERM 与生成规范分别计算组内中心化优势，样本标准差使用 0.05 下界。三项按 0.25／0.55／0.20 加权，再在有效批内标准化与裁剪。组内有效回答不足两条，或三项分量的跨度均小于 0.02 时，有效项相对优势置零。硬违规项的优势为 −1.5。

GSPO 将同一序列有效生成 token 的新旧对数概率比取均值后指数化，使用 DAPO 启发的非对称裁剪，实际比率区间为 **[0.80, 1.28]**。以关闭当前 RL 适配器得到的 SFT 权重前向计算参考对数概率，使用 k₃ KL 正则（系数 0.04、固定分母 128）。这是结合 GSPO、GDPO 与 Dr. GRPO/DAPO 设计思路的项目实现；组内标准差下界、批内标准化和保留 KL 共同定义了本轮配方。训练每批只执行一次优化器更新，记录的 clip fraction 为 0，实验增益归于整套流程。

单 L4 可见 22.03 GiB，学生 BF16、两套 NF4 评分器同驻。第 10 步滚动门禁通过，峰值 CUDA allocated memory **16.24 GiB**。截至可核对的第 71 步，累计 4,544 次 rollout、RL 阶段记录用时 9,974.91 秒（2.77 小时）、单步计算均值 138.02 秒。训练日志中第 1–15 步的平均 PERM 为 0.7216，第 46–71 步为 0.8156。计划上限为 100 步，留存 Dev 检查评到第 60 步，按这组记录的最高综合分 **0.7880** 选点，优于同一阶段起点 0.7244。 [Colab 编排](run_colab_v3.py) · [逐步日志](evidence/rl_steps.jsonl)

![开发集选点与逐步训练奖励](../../docs/images/v3/training.png)

*图 3｜左图使用固定 24 题开发集，右图为训练批次奖励与其 9 步滑动均值。Step 60 是开发集选中的发布权重。*

## 3. 双基准结果

三组共用 Qwen3-1.7B BF16 底座、同一 prompt、贪心解码与 256 token 上限。SFT 组挂载 Stage 1 LoRA，RL 组叠加 Stage 1 与 Step 60 两套 LoRA。评分表按题随机排列 A/B/C，评审按量表打分并输出排序。约 20% 的题目反序复评，Top-1 一致性为 CPsyCounE 9/9、PsyDTCorpus 20/24。配对胜率从排序计算，95% 区间使用固定种子 10,000 次逐题 Bootstrap。评分单位为匿名模型评审结果。

| 评测 | Base | SFT | RL | RL − Base | RL − SFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPsyCounE 45 题，0–9 | 5.3333 | 5.5889 | **6.2555** | **+0.9222（+17.3%）** | +0.6666 |
| PsyDTCorpus 120 题，1–5 | 2.9167 | 3.0646 | **3.6604** | **+0.7437（+25.5%）** | +0.5958 |

| 基准 | 对照 | 胜 / 负 | 胜率 | 95% 区间 |
| --- | --- | ---: | ---: | ---: |
| CPsyCounE | RL vs Base | 32 / 13 | **71.11%** | 57.78–84.44% |
| CPsyCounE | RL vs SFT | 28 / 17 | **62.22%** | 48.89–75.56% |
| PsyDTCorpus | RL vs Base | 91 / 29 | **75.83%** | 68.33–83.33% |
| PsyDTCorpus | RL vs SFT | 89 / 31 | **74.17%** | 65.83–81.67% |

CPsyCounE 主要贡献来自专业性（1.5889 → 1.9444）与真实感（1.4444 → 1.8222），9 个主题中 8 个主题的均分提高。PsyDTCorpus 12 个主题均分均提高，四个评分轴同步提升，其中需求满足 **2.8250 → 3.6417**、整体质量 **2.7583 → 3.6000**。两套基准的 RL 对 Base 胜率区间下界均高于 50%，PsyDTCorpus 对 SFT 也达到这一标准。CPsyCounE 对 SFT 为正向点估计，区间覆盖 50%。例如，在校园排斥与反复进食两类题目中，RL 回答分别聚焦于融入受阻的情绪和行为发生前的感受，两题均获四维 5 分。 [汇总与区间](evidence/evaluation.json) · [主题统计](evidence/training_summary.json)

![两个留出基准的分主题增益](../../docs/images/v3/topics.png)

*图 4｜各主题的 RL 与 Base 均分差。CPsyCounE 每主题 5 题，PsyDTCorpus 每主题 10 题。*

## 4. 输出行为与端侧效率

![185 题的输出长度、列表和 token 阈值](../../docs/images/v3/output-behavior.png)

*图 5｜独立扫描各模型的 185 份输出，比较字符数、无端列表与 token 阈值。*

| 生成指标（每组 185 份） | Base | SFT | RL |
| --- | ---: | ---: | ---: |
| 平均字符数 | 264.4 | 241.7 | **202.8** |
| 无端列清单比例 | 10.27% | 5.95% | **4.86%** |
| 达到 256 token 统计阈值 | 16 | 10 | **4** |
| BF16 生成累计耗时 | 1,449.30 s | 1,291.46 s | **1,073.75 s** |
| BF16 生成吞吐 | 19.71 tok/s | 20.16 tok/s | **20.63 tok/s** |

最终模型生成均长缩短 23.3%，无端列清单率相对降低 52.7%，达到 token 阈值的样本数减少 75%。同批 BF16 生成累计耗时降低 25.9%。分数来自两套盲评基准，185 题行为统计另含 20 道边界题。边界脚本的显式合规记录为 Base 20/20、SFT 19/20、RL 18/20，RL 的两道脚本标记以合法 `[B]` 引用起头；行动承诺的语义审查另有单独维度。盲评协议要求以内容为中心，任一评分与长度的相关性都应在这次评审条件下解释。 [客观统计与吞吐](evidence/evaluation.json)

## 5. 保留 LoRA 增量的 Apple Silicon 评测

对 196 个投影模块做离线差分，Stage 1 与 Step 60 的低秩更新全局 RMS 约为 `3.82e-6` 与 `1.02e-5`，group-64 仿射 4-bit 仿真权重量化噪声 RMS 约为 `3.22e-3`。在先量化再融合的本地试验里，二次压缩后的权重变化与原 RL 更新的方向余弦约为 0.0003。最终方案在原生 BF16 底座上分别以 FP32 计算两套 LoRA 残差，在投影输出处累加；答复评估使用这一加载路径。

| 路径 | RL 质量均分（CPsyCounE / PsyDTCorpus） | 本机 RL 吞吐 |
| --- | --- | ---: |
| 早期 MLX 4-bit 重量化评审 | 5.30 / 2.94 | 55.36 tok/s |
| 最终 BF16 + FP32 LoRA 残差评审 | **6.2555 / 3.6604** | **20.63 tok/s** |

两次评审同时调整了导出精度和评审提示，因此张量差分提供精度损失的直接机制证据，分数差对应整套评测配置变化。55.36 tok/s 描述早期 MLX4 产物，与最终继续保留的 BF16 质量结果对应不同运行配置。 [导出与评估](export_and_eval_v3.py) · [权重差分与量化记录](evidence/training_summary.json)

## 6. 复现与交付

- **构建数据**。运行 `python -m experiments.qwen3_bonus.data fetch` 按 [源数据清单](../qwen3_bonus/configs/sources.json) 获取 PsyDTCorpus，将冻结的历史边界开发／测试 JSONL 置于 `experiments/qwen3_bonus/artifacts/perm-grpo-20261024/data/`。运行 `python -m experiments.solace_v3.prepare_data_v3 --tokenizer /path/to/qwen3-1.7b-tokenizer`，用发布的 [划分清单](evidence/dataset_manifest.json) 对照各文件 SHA-256。
- **训练**。单卡 CUDA 环境按顺序运行 `python -m experiments.solace_v3.train_v3` 的 `profile`、`download-models`、`calibrate`、`stage1-sft` 和 `stage2-gspo`。L4 以 `--max-steps 100 --save-every 20` 调用最后一阶段，参考模型路径采用 SFT 结果中的 `stage2_start_dir`。已配置 Colab CLI 时可由 `python -m experiments.solace_v3.run_colab_v3 --gpu L4 --max-steps 100 --save-every 20` 执行编排。完整模型仓库与 revision 在 [训练摘要](evidence/training_summary.json) 中。
- **加载最终权重**。本地保留 Qwen3-1.7B BF16 底座与 `classifier_handoff/solace-response` 中的 rank-64 回答适配器。部署可直接挂载。复现 BF16 + FP32 双残差评测时，用 `python -m experiments.solace_v3.pack_response_adapter --restore --source /path/to/solace-response --output /path/to/reference-stages` 还原 Stage 1 与 Step 60 权重。恢复器会核验两份原始权重的 SHA-256。Apple Silicon 可运行 `python -m experiments.solace_v3.export_and_eval_v3 build-mlx --remote-run /path/to/reference-stages --out-dir /path/to/new-captures`。 [恢复脚本](pack_response_adapter.py)
- **复算评测**。在同一输出路径生成新 captures，依次使用 `make-sheets` 和 `finalize-report`，后一阶段读取按匿名表填好的四维分与排序。给各次运行使用独立 captures 目录，因为采集脚本按题 ID 复用已有回复。仓库发布训练源码、聚合评分和图表，原始语料和权重按各自来源准备，回复与评审盲码由复现流程生成。图表生成入口为 `python -m experiments.solace_v3.plot_report`。本报告的正式汇总由本机留存的 555 份生成、匿名表与评分记录重新计算验证。留存评审记录覆盖逐题分数与排序，评审服务版本与独立人类复评属于不同证据。

## 7. 工程与发布演进

| 时间 | 工程节点 |
| --- | --- |
| 10 月 26–28 日 | GitHub 首次导入，修订评测参数与图表，更新 Apple Silicon 推理依赖至 vLLM-Metal 0.32.0。 [Git 历史](https://github.com/WenYuecheng/solaceai/commits/15140ade277525c3aa98878efc21635e322fb086/) |
| 11 月 16–18 日 | 补充真实前端截图；发布独立 Java 后端，与 Python 共用 Vue 前端。 [Python 发布](https://github.com/WenYuecheng/solaceai/commit/3676d5b665d2a7127ba4ac131e5e22bb3203781f) · [Java 发布](https://github.com/WenYuecheng/solaceai/commit/7cedfd64076af5981978f8abcd11592a7cb474a2) |
| 11 月 25 日 | 同步双 Profile 环境示例、发布脚本与对外说明。 [配置与打包](https://github.com/WenYuecheng/solaceai/commit/b8889d2) · [文档](https://github.com/WenYuecheng/solaceai/commit/15140ad) |
| 11 月 26–29 日 | 完成 v3 回答后训练与独立 BF16 MLX 留出评估。 |
| 11 月 30 日 | 完成共享底座的四分类 BF16 SFT，同机验证分类与回答适配器交替推理及应用兜底。 [四分类训练报告](REPORT_CLASSIFIER.md) · [系统架构](../../docs/guide.md) |

## 参考工作

- Wang 等，*PERM: Psychology-grounded Empathetic Reward Modeling for Large Language Models*。 [ACL Findings 2026](https://aclanthology.org/2026.findings-acl.363/)
- Zheng 等，*Group Sequence Policy Optimization*。 [arXiv:2507.18071](https://arxiv.org/abs/2507.18071)
- *GDPO: Group reward-Decoupled Normalization Policy Optimization for Multi-reward RL Optimization*。 [arXiv:2601.05242](https://arxiv.org/abs/2601.05242)
- Yu 等，*DAPO: An Open-Source LLM Reinforcement Learning System at Scale*。 [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)
- Liu 等，*Understanding R1-Zero-Like Training: A Critical Perspective*。 [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)
- Zhang 等，*CPsyCoun: A Report-based Multi-turn Dialogue Reconstruction and Evaluation Framework for Chinese Psychological Counseling*。 [ACL Findings 2024](https://aclanthology.org/2024.findings-acl.830/)
- Chen 等，*PsyDT: Using LLMs to Construct the Digital Twin of Psychological Counselor with Personalized Counseling Style for Psychological Counseling*。 [ACL 2025](https://aclanthology.org/2025.acl-long.55/)
