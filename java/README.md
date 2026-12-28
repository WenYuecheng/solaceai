# SolaceAI · Java 后端

## 多高校微服务版 · JDK 21

使用 Maven 3.9+ 在仓库根目录构建后端，默认测试无需下载模型权重。

```sh
mvn -B -ntp -f java/cloud/pom.xml clean verify
```

| 模块 | 职责 |
| --- | --- |
| gateway、config | Spring Cloud Gateway 路由、请求边界与 Spring Cloud Config 配置 |
| tenant、identity | 开通学校、Seata TCC、角色和校区权限、邮箱验证与会话撤销 |
| care | LangGraph4j 有界图、Spring AI MCP、上下文预算、检查点、风险登记与工单 |
| knowledge | 文档版本、签名快照、Top-4 检索、RRF 融合、重排和 BM25 降级 |
| notify | RabbitMQ、任务去重、死信处理和不确定投递人工核查 |

对话按学校、成员、会话与轮次隔离。图按 decide → tools → decide → review 运行，默认用规则选择工具。设置 `solace.agent.dynamic-decisions=true` 可启用本地模型决策。高风险先独立提交最小记录及待发事件，用户断线后仍可继续处理。可选的 `solace.agent.local-safety-review` 默认关闭，仅审核固定安全候选。SSE 在审核后分段返回。

### 复用 Python 模型服务

先确认 [双 LoRA 网关](../deploy/README.md) 和 [检索 Worker](../apps/rag_worker/) 已在运行。Java 不需要模型文件路径。将下列变量分别传给 care 和 knowledge，并按 Python 实际监听端口调整。

```sh
export SOLACE_AGENT_LOCAL_URL=http://127.0.0.1:18181
export SOLACE_KNOWLEDGE_WORKER_URL=http://127.0.0.1:8091
```

care 调用 OpenAI 兼容的 `/v1/chat/completions`，分类使用 `solace-emotion`，回答使用 `solace-response`。knowledge 复用 Python 端的 BGE-M3 与重排模型。已有服务只需启动一份。回环地址要求共享网络命名空间，容器内的 127.0.0.1 指向容器自身。不要将本地服务直接暴露到公网。

### 验证范围

本地 Java 21 多模块测试通过 134 项。4 项依赖 Nacos、Seata 或 SkyWalking 的集成测试跳过。双 care 实例与合成计算服务完成跨校拒绝、断线登记、重启重放及知识回滚演练。MySQL 8.4 完成五个业务库的空库建表与重复执行测试。默认数据库仍为 H2。以上结果不覆盖真实模型质量、真实邮件送达或生产切换。

[基础环境](cloud/README.md) · [隔离 Compose 配置](cloud/p5/compose.yml)。本次发布仅更新多校后端。仓库根目录的前端仍使用原有接口，未包含多校工作区。依赖本地多校前端的构建脚本不适用于本次发布。

## 原单体 · JDK 17

准备 JDK 17 与 Maven 3.9+，在仓库根目录进入 `java/` 目录，以默认的 `parity` 配置构建并启动：

```sh
cd java
mvn clean package
read -r -s MINDBRIDGE_BOOTSTRAP_ADMIN_PASSWORD
export MINDBRIDGE_BOOTSTRAP_ADMIN_PASSWORD
java -jar target/solaceai-0.1.0.jar --management.health.redis.enabled=false
```

首次在空库启动时，通过环境变量 `MINDBRIDGE_BOOTSTRAP_ADMIN_PASSWORD`（16–128 字符）初始化 `admin` 账号。服务默认监听 `127.0.0.1:8080`，运行数据持久化至 `java/data/parity/`，告警默认采用日志输出模式。启动后可通过 `curl -fsS http://127.0.0.1:8080/actuator/health` 检查服务健康状态；启用 Redis 时移除命令中的 Redis 健康检查覆盖项即可。

- **模型接入**：本地模式默认连接部署于 `127.0.0.1:18181` 的 [双任务模型网关](../experiments/qwen3_bonus/)（提供 `solace-emotion` 与 `solace-response`）；接入云端大模型时配置 `MODEL_BACKEND=cloud` 及相应 API 参数即可。
- **混合检索**：默认开箱使用 BM25，知识库支持在管理后台直接导入文档。如需启用 Milvus、BGE-M3 与 Cross-Encoder 精排，配置 `KNOWLEDGE_BACKEND=milvus_bge` 与 `BGE_RERANKER_ENABLED=true`，启动共享 [RAG Worker](../apps/rag_worker/) 后重建向量索引。解析原始 PDF/DOCX 时配置 `DOCLING_PYTHON` 与 `DOCLING_MODULE_PATH`（指向仓库 `packages/core`）。
- **容器编排**：[`docker-compose.parity.yml`](docker-compose.parity.yml) 提供 Java 服务的独立容器定义（采用 Linux host 网络，配合外部模型、向量检索与 Redis 服务使用），环境变量参考 [`.env.example`](.env.example)。

## 接入共享前端

在仓库根目录将 Vue 前端构建至独立目录并由 Java 后端直接托管：

```sh
FRONTEND_DIST="$(mktemp -d)"
(cd frontend && pnpm install --frozen-lockfile && pnpm exec vite build --outDir "$FRONTEND_DIST")
cd java
java -jar target/solaceai-0.1.0.jar --management.health.redis.enabled=false \
  --spring.web.resources.static-locations="file:$FRONTEND_DIST/"
```

访问 `http://127.0.0.1:8080` 即可使用由 Java 后端同源托管的完整学生端与管理员工作台。

## 模型训练与应用接入

端侧网关共享一份 Qwen3-1.7B BF16 底座，以 `solace-emotion` 和 `solace-response` 提供分类与流式回答。Java 可按上述客户端设置连接相同的 OpenAI 兼容接口。项目实测中，分类 LoRA 达到 400 条合成回归集 **98.25%**、40 条边界挑战集 **100%**；支持性回答在 CPsyCounE 和 PsyDTCorpus 相对同底座的配对胜率为 **71.11%** 和 **75.83%**。 [分类报告](../experiments/solace_v3/REPORT_CLASSIFIER.md) · [回答报告](../experiments/solace_v3/REPORT_V3.md) · [网关配置](../deploy/README.md#5-apple-silicon-双-lora-网关)

## 单体历史验证

Java 后端与共享 Vue 前端通过双任务网关接口完成历史集成验证，覆盖「学生流式咨询 → LangGraph4j 状态机编排 → 管理员运行轨迹审计 → 按日期与风险级别导出防注入 Excel 台账」全链路。这些数据来自原有模型实验和单体集成验证，不能直接当作多校版复测结果。

开源许可见仓库根目录 [MIT License](../LICENSE)；第三方依赖致谢见 [致谢](THIRD_PARTY_NOTICES.md)。
