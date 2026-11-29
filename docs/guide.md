# SolaceAI 系统架构

SolaceAI 将学生对话、检索计算和风险个案流程拆为可独立运行的组件。FastAPI 与 Spring Boot 两种后端实现共用 Vue 前端；下文的文件路径指向 Python 实现。Java 启动和模型配置见 [Java 后端](https://github.com/WenYuecheng/solaceai/tree/main/java)。

```mermaid
flowchart LR
    UI["Vue 3 学生端 / 管理端"] --> API["FastAPI · Profile 配置"]
    API --> Chat["ChatService · SSE 与回执"]
    Chat --> Graph["Harness + LangGraph"]
    Graph --> Model["应用模型路由"]
    Graph --> Tool["检索 / 记忆 / 技能"]
    Tool --> Search["Profile 对应的知识检索"]
    Graph --> Review["审核和风险评估"]
    Review --> Case["报告 / 个案 / 台账"]
    Graph -.-> Store["会话、检查点与 Redis"]
```

## 应用入口与部署

| 组件 | 启动入口 | 数据与计算 |
| --- | --- | --- |
| 在线 Profile | `python -m apps.online.main`，默认 8080 | SQLite、Chroma/BM25、词法重排；云端风险评估，默认关闭本地检索 Worker |
| 线下 Profile | `python -m apps.offline.main`，默认 8082 | Milvus、BGE-M3、Cross-Encoder 和本地风险评估；生产容器对接 MySQL、Redis，源码环境可使用本地 SQLite |
| 检索 Worker | `apps/rag_worker/` | 独立承载向量化和精排，按部署配置加载本地模型 |
| 核心库 | `packages/core/app/` | 两个 Profile 共用的路由、状态编排、持久化、知识与业务服务 |
| 前端 | `frontend/` | Vue 3 学生端、管理端；构建后由后端托管 |

两种 Profile 分开读取应用环境配置与持久化目录，线下应用工厂在生命周期中管理检索 Worker。线下为部署形态，模型服务由配置选择。Compose 拓扑、外置资源与安装步骤见 [部署指南](../deploy/README.md)。

## 从学生请求到可追溯回执

1. `POST /api/chat/stream` 校验会话身份与请求模型模式，在线 Profile 对并发对话获取访问租约。 [聊天路由](../packages/core/app/api/routes.py)
2. ChatService 与 Harness 装配历史、记忆、技能和隐私投影，管理会话锁及单轮回执。LangGraph 将决策、受限工具调用和回答审核放入有界执行图。 [ChatService](../packages/core/app/services/chat.py) · [Harness](../packages/core/app/agents/harness.py) · [状态图](../packages/core/app/agents/graph_runtime.py)
3. 工具结果带证据片段、执行状态和耗时进入 SSE 轨迹。前端展示阶段与可回查的引用来源。 [可观测性](../packages/core/app/services/trace.py) · [引用](../packages/core/app/services/citations.py)
4. 在风险规则、评估与审核的支持下，业务服务生成报告及按需创建个案，管理员跟进和导出台账。邮件服务通过租约、发送结果和待核查状态处理跨进程竞争。 [个案工作流](../packages/core/app/services/case_workflow.py) · [邮件租约](../packages/core/app/services/mail_delivery_lease.py)

### 上下文管理

借鉴 DeepSeek Harness 的预算、原文窗口和工具结果投影策略，优先保留当前任务及关键约束。历史消息达到计算出的预算阈值时，先投影大型工具观察，再折叠早期完整轮次为结构化摘要，最后按优先级裁切证据。配合检查点与独立持久化的会话数据，形成可复查的长程交互。 [上下文装配](../packages/core/app/services/context.py) · [压缩实现](../packages/core/app/services/compaction.py)

### 检索与知识维护

文档通过 Docling 等解析入口转为可切分文本；质量预检与父子分块提供索引单元。Milvus 路径将 BGE-M3 稠密与稀疏召回按 RRF 融合后精排，BM25 提供词法候选，也可处理向量结果不可用的场景。知识维护入口提供导入、版本与向量索引重建。 [文档质量](../packages/core/app/services/document_quality.py) · [检索编排](../packages/core/app/services/retrieval.py) · [知识管理](../packages/core/app/services/knowledge.py)

## 模型路径

| 路径 | 工作方式 |
| --- | --- |
| Python 应用云端路径 | `CHAT_BACKEND=cloud` 是代码默认值；供应商、角色路由和额度按 Profile 配置。 |
| 4B 本地应用网关 | 线下模式通过显式开关启用本地路径。网关契约提供 `solace-emotion` 与 `solace-response`，需要相应的 Qwen3-4B 基座和分类、回答适配器。 |
| SolaceAI v3 本地实验 | Qwen3-1.7B 的 BF16 底座叠加 SFT 与 Step 60 RL LoRA，通过 MLX 对话采集与评测入口加载。 |

本地应用适配、路由开关及模型别名见 [应用模型适配](../packages/core/app/services/chat_backends.py) 和 [历史网关](../experiments/qwen3_bonus/README.md)。最新训练配方、运行时残差和双基准证据见 [SolaceAI v3 实验报告](../experiments/solace_v3/REPORT_V3.md)。
