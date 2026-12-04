# SolaceAI 部署与基础设施配置 (Deployment & Infrastructure)

本目录集中管理 SolaceAI 系统的容器编排模板与模块化 Python 依赖清单。

---

## 目录组织结构

```text
deploy/
├── compose/
│   └── docker-compose.rag.yml       # Milvus / etcd / MinIO 向量检索基础设施
└── requirements/                    # 按职责拆分的依赖清单
    ├── requirements.txt             # 基础运行依赖
    ├── requirements-dev.txt         # 测试与开发工具依赖
    ├── requirements-documents.txt   # Docling 文档解析独立环境依赖
    ├── requirements-evaluation.txt  # 离线评测套件依赖
    └── requirements-rag-worker.txt  # 独立 BGE-M3 / Cross-Encoder Worker 依赖
```

各应用适配器自身的容器镜像与编排文件位于：
- `apps/offline/Dockerfile`、`apps/offline/compose.yml`、`apps/offline/.env.example`（线下生产版：MySQL + Milvus + Redis + 本地 RAG Worker）
- `apps/online/Dockerfile`、`apps/online/compose.yml`、`apps/online/.env.example`（在线轻量版：SQLite + Chroma + 云端模型 API）
- `apps/rag_worker/Dockerfile`（独立向量化与重排计算服务）

---

## 使用指南

### 1. 准备环境变量与外置资源

复制根配置示例 `.env.example` 为 `.env`，并按实际运行的模式复制对应应用配置：
- 线下生产版：`cp apps/offline/.env.example apps/offline/.env`
- 在线轻量版：`cp apps/online/.env.example apps/online/.env`

应用容器通过各自的 `env_file` 读取 profile 专属参数；根 `.env` 供命令插值及本地源码启动共享读取。本地模型权重通过目录挂载加载，业务知识文档可在启动后通过管理后台直接导入。

### 2. 线下生产版部署（MySQL + Milvus + Redis + RAG Worker）

```bash
# 1) 启动 Milvus / etcd / MinIO 向量检索基础设施
docker compose -f deploy/compose/docker-compose.rag.yml up -d

# 2) 启动线下应用栈（包含 API、Redis 与 RAG Worker；MySQL 需外部提供）
docker compose --env-file .env -f apps/offline/compose.yml up -d --build
```

该编排采用 Linux host 网络模式，本地模型权重由宿主 `models/` 挂载。源码启动默认监听 `127.0.0.1:8082`，容器内服务显式监听 `8080`。

### 3. 在线轻量版部署（SQLite + Chroma）

```bash
docker compose --env-file .env -f apps/online/compose.yml up -d --build
```

源码启动前构建共享前端，并在独立 Python 环境安装应用：

```bash
pnpm --dir frontend install --frozen-lockfile
pnpm --dir frontend build
python -m venv .venv-online
source .venv-online/bin/activate
pip install -r apps/online/requirements.lock
pip install --no-deps -e packages/core -e apps/online
python -m apps.online.main
```

### 4. 本地源码安装（线下版与独立环境）

```bash
python -m venv .venv-offline
source .venv-offline/bin/activate
pip install -r apps/offline/requirements.lock
pip install --no-deps -e packages/core -e apps/offline
python -m apps.offline.main
```

文档解析依赖（`deploy/requirements/requirements-documents.txt`）与 RAG Worker 依赖（`apps/rag_worker/requirements.lock`）建议安装到独立虚拟环境（如 `.venv-rag`），避免与主 API 依赖冲突。

### 5. Apple Silicon 双 LoRA 网关

共享网关以 OpenAI 兼容的 `/v1/chat/completions` 暴露 `solace-emotion` 与 `solace-response`，后者支持 SSE。模型配置使用一份 Qwen3-1.7B BF16 底座和两份 PEFT 适配器。 [模型与权重来源](../experiments/solace_v3/REPORT_CLASSIFIER.md)

```bash
uv venv --python 3.12 experiments/qwen3_bonus/.venv-metal-032
uv pip sync --python experiments/qwen3_bonus/.venv-metal-032/bin/python \
  experiments/qwen3_bonus/requirements-metal.lock
PYTHONPATH=packages/core:. experiments/qwen3_bonus/.venv-metal-032/bin/python \
  -m experiments.solace_v3.classifier_local evaluate --emotion /absolute/path/to/solace-emotion
```

评测命令校验底座、适配器指纹、回答回放和应用链路。双任务通过后生成 `serving.bf16.json`，用 `python -m experiments.qwen3_bonus.serving --config /absolute/path/to/serving.bf16.json` 启动应用网关。独立调试可按 [BF16 配置模板](../experiments/qwen3_bonus/configs/serving.v3.example.json) 填写路径，默认使用 18191/18192 验证端口。 [分类训练与回传](../experiments/solace_v3/CLASSIFIER_RUNBOOK.md) · [回答权重复现](../experiments/solace_v3/REPORT_V3.md#6-复现与交付)

[vLLM-Metal 部署验收报告](VLLM_METAL_REPORT.md) · [4B 历史运行手册](../experiments/qwen3_bonus/docs/RUNBOOK.md) · [4B 历史网关联调](../experiments/qwen3_bonus/docs/SERVING.md)

### 6. 传统 Compose 入口

[开发编排](compose/docker-compose.yml) 使用根 Dockerfile 打包 Python 在线后端和仓库中的共享静态界面。[旧版轻量编排](compose/docker-compose.light.yml) 使用预构建镜像。运行前将 [轻量配置模板](env/.env.example) 复制为 deploy/env/.env.light，配置镜像、模型和向量服务。旧版 edge 配置对应独立的反向代理资源。新部署使用第 2 节或第 3 节的应用专属入口。
