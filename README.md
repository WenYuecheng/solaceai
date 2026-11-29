# 心栖 · SolaceAI

面向高校场景的中文心理支持系统。学生端提供多轮对话和可追溯的知识引用，管理端提供风险报告、个案跟进和审计。Python（FastAPI、LangGraph）与 Java（Spring Boot、Spring AI、LangGraph4j）两套后端共用 Vue 3 前端。

[系统架构](docs/guide.md) · [部署](deploy/README.md) · [系统评测](docs/evaluation.md) · [v3 模型报告](experiments/solace_v3/REPORT_V3.md)

## Qwen3-1.7B 共享基座与双任务适配

端侧方案使用一个 **Qwen3-1.7B** 底座，分别适配**情绪分类**与**支持性回答**。回答使用 SolaceAI v3 的后训练方案，分类适配器正在完成训练。

### v3 支持性回答评测

SolaceAI v3 将通用偏好与支持者、来访者双视角共情结合，在**单张 NVIDIA L4** 上训练 1.7B 对话策略。Best-of-4 RFT 与去重边界 SFT 提供初始策略，GSPO 与 GDPO 分量优势优化进一步提高回答质量，按开发集选出第 60 步。

| 同底座匿名模型评审 | Qwen3-1.7B Base | SFT | v3 RL | RL 对 Base 胜率 |
| --- | ---: | ---: | ---: | ---: |
| CPsyCounE · 45 题，0–9 分 | 5.3333 | 5.5889 | **6.2555** | **71.11%（32/45）** |
| PsyDTCorpus · 120 题，1–5 分 | 2.9167 | 3.0646 | **3.6604** | **75.83%（91/120）** |

![同底座质量均分与配对胜率的置信区间](docs/images/v3/benchmark.png)

在 PsyDTCorpus 上，RL 相对 SFT 的配对胜率为 **74.17%**（95% CI 65.83–81.67%）。185 题的生成统计显示，无端列清单比例由 10.27% 降至 **4.86%**，到达 256 token 统计阈值的回答由 16 份减至 **4 份**。最终质量评测使用 BF16 底座与 FP32 LoRA 残差；在 Apple Silicon 上，该路径实测 **20.63 tok/s**。训练过程、权重组合与评测协议见 [SolaceAI v3 实验报告](experiments/solace_v3/REPORT_V3.md)。

## 系统能力

- **有界 Agent 执行**：LangGraph 编排模型决策、工具和安全审核，Harness 管理隐私投影、会话锁、幂等回执与上下文。Vue 前端通过 SSE 展示可引用证据和执行阶段。
- **可追溯检索**：线下 Profile 使用 Milvus、BGE-M3 稠密／稀疏召回、RRF 与 Cross-Encoder 重排；在线 Profile 使用 Chroma、BM25 与词法重排。123 题历史检索基准在已判定候选池中达到 **Hit@4 100%**、**MRR@4 0.9959**。
- **风险跟进**：规则信号、结构化风险评估和回答复核与业务工作流衔接。管理员可检索执行记录、跟进个案与导出台账。
- **独立模型实验**：`experiments/solace_v3/` 提供后训练与 BF16 MLX 评估。共享基座、任务路由和模型接入安排见 [系统架构](docs/guide.md#模型路径)。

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
| 单卡后训练或 Apple Silicon 评测 | [v3 数据、训练与加载](experiments/solace_v3/REPORT_V3.md#6-复现与交付) |

源代码按 [MIT License](LICENSE) 发布。 [第三方许可与引用](THIRD_PARTY_NOTICES.md)
