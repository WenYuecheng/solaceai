# 心栖 · SolaceAI

面向高校场景的中文心理支持系统。学生端提供多轮对话和可追溯的知识引用，管理端提供风险报告、个案跟进和审计。Python（FastAPI、LangGraph）与 Java（Spring Boot、Spring AI、LangGraph4j）两套后端可复用同一套模型服务。仓库中的 Vue 3 前端适配原有接口。

[系统架构](docs/guide.md) · [部署](deploy/README.md) · [系统评测](docs/evaluation.md) · [分类实验](experiments/solace_v3/REPORT_CLASSIFIER.md) · [回答实验](experiments/solace_v3/REPORT_V3.md)

## Java 多高校微服务版

[Java 21 微服务后端](java/cloud/) 将高校入驻、成员权限、对话、知识检索和风险通知按服务拆分。Java 负责 LangGraph4j 编排、Spring AI MCP 工具授权、回执和风险工单，Python 提供双 LoRA 推理与检索计算。已有 Python 模型服务可直接复用，无需为 Java 再下载一份权重。

[构建及模型配置](java/README.md) · [Python 模型部署](deploy/README.md) · [Java 17 单体](java/src/)

## Qwen3-1.7B 共享基座与双任务适配

端侧由一份 **Qwen3-1.7B BF16** 底座提供两条任务路径，按请求挂载情绪分类 LoRA 或支持性回答 LoRA。双模型别名交替推理、应用风险规则前置和 SSE 流式回答均已在本机验证。 [模型路径](docs/guide.md#模型路径)

![四分类准确率与支持性回答匿名评审胜率](docs/images/v3/classifier/model-overview.png)

### 情绪四分类

分类 LoRA 在 RTX 4080 SUPER 上完成 **136 步 BF16 SFT**，最终适配器约 **6.14 MiB**。在本机 vLLM-Metal 的同底座对照中，400 条合成回归集准确率由 **58.00% 提升到 98.25%（393/400）**，40 条边界挑战集由 **50.00% 提升到 100%（40/40）**。两套测试共 **110 条高风险样本，零漏判**。 [训练过程、混淆矩阵与逐题复算](experiments/solace_v3/REPORT_CLASSIFIER.md)

### v3 支持性回答评测

SolaceAI v3 将通用偏好与支持者、来访者双视角共情结合，在**单张 NVIDIA L4** 上训练 1.7B 对话策略。Best-of-4 RFT 与去重边界 SFT 提供初始策略，GSPO 与 GDPO 分量优势优化进一步提高回答质量，按开发集选出第 60 步。

| 同底座匿名模型评审 | Qwen3-1.7B Base | SFT | v3 RL | RL 对 Base 胜率 |
| --- | ---: | ---: | ---: | ---: |
| CPsyCounE · 45 题，0–9 分 | 5.3333 | 5.5889 | **6.2555** | **71.11%（32/45）** |
| PsyDTCorpus · 120 题，1–5 分 | 2.9167 | 3.0646 | **3.6604** | **75.83%（91/120）** |

在 PsyDTCorpus 上，RL 相对 SFT 的配对胜率为 **74.17%**（95% CI 65.83–81.67%）。185 题的生成统计显示，无端列清单比例由 10.27% 降至 **4.86%**，到达 256 token 统计阈值的回答由 16 份减至 **4 份**。最终质量评测使用 BF16 底座与 FP32 LoRA 残差；在 Apple Silicon 上，该路径实测 **20.63 tok/s**。训练过程、权重组合与评测协议见 [SolaceAI v3 实验报告](experiments/solace_v3/REPORT_V3.md)。

## 系统能力

- **有界 Agent 执行**：LangGraph 编排模型决策、工具和安全审核，Harness 管理隐私投影、会话锁、幂等回执与上下文。Vue 前端通过 SSE 展示可引用证据和执行阶段。
- **可追溯检索**：线下 Profile 使用 Milvus、BGE-M3 稠密／稀疏召回、RRF 与 Cross-Encoder 重排；在线 Profile 使用 Chroma、BM25 与词法重排。123 题历史检索基准在已判定候选池中达到 **Hit@4 100%**、**MRR@4 0.9959**。
- **风险跟进**：规则信号、结构化风险评估和回答复核与业务工作流衔接。管理员可检索执行记录、跟进个案与导出台账。

## 实际运行

| 学生工作台 | 答复与证据 |
| --- | --- |
| ![学生首页与对话区](docs/images/runtime/02-student-home.png) | ![对话及引用面板](docs/images/runtime/03-student-chat.png) |

<details>
<summary>查看登录、执行轨迹与管理工作台</summary>

- [桌面登录](docs/images/runtime/01-login.png) · [移动端登录](docs/images/runtime/07-mobile-login.png)
- [执行阶段、状态与耗时](docs/images/runtime/04-execution-trace.png)
- [管理概览](docs/images/runtime/05-admin-overview.png) · [知识库运维](docs/images/runtime/06-admin-knowledge.png)

</details>

## 启动与复现

| 使用场景 | 入口 |
| --- | --- |
| 在线轻量应用，SQLite + Chroma + 云端 API | [Python 在线部署](deploy/README.md#3-在线轻量版部署sqlite--chroma) |
| 高校私有化部署，Milvus + MySQL + Redis | [Python 线下部署](deploy/README.md#2-线下生产版部署mysql--milvus--redis--rag-worker) |
| Java 后端与共享前端 | [Java 构建与运行](https://github.com/WenYuecheng/solaceai/tree/main/java) |
| 单卡训练与 Apple Silicon 双任务验证 | [分类训练](experiments/solace_v3/CLASSIFIER_RUNBOOK.md) · [本机网关](deploy/README.md#5-apple-silicon-双-lora-网关) |

完整实验资料见 [v3 分卷报告与图表](experiments/solace_v3/experiment_report/README.md)、[Qwen3-4B 训练与评测档案](experiments/qwen3_bonus/reports/README.md)、[Qwen2.5-7B 分类 QLoRA](experiments/qwen25_classifier/README.md) 和 [vLLM-Metal 部署验收报告](deploy/VLLM_METAL_REPORT.md)。

源代码按 [MIT License](LICENSE) 发布。 [第三方许可与引用](THIRD_PARTY_NOTICES.md)
