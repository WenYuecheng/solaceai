"""
SolaceAI 全局自动化测试基境与隔离配置夹具 (Pytest Global Conftest Fixture)。

架构目标与隔离原则：
1. 本地与 CI 纯离线安全防线：在所有测试模块导入及 `Settings` 单例加载之前，强制拦截并覆写环境变量，
   全面禁用外部付费 API 调用 (`PAID_API_ENABLED=false`)、向量模型远程下载与本地 RAG 守护进程自动拉起，
   防止开发人员本地 `.env` 文件或生产配置意外导致大模型计费产生与网络外部依赖；
2. 细粒度可覆盖性：单个单元测试若需验证特定后端，仍可通过显式传入配置参数或利用 `monkeypatch`
   进行隔离的针对性覆盖测试；
3. 纯内存/轻量后端默认基线：将知识检索后端默认置为轻量级 `chroma_bm25`，重排器置为禁用状态，
   确保全量自动化测试用例能够在数秒内完成极速回归验证。
"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

# A fresh backend checkout can exercise API routes before building the SPA.
project_static = Path(__file__).resolve().parents[1] / 'packages/core/app/static'
if 'STATIC_DIR' not in os.environ and not project_static.is_dir():
    static_fixture = TemporaryDirectory(prefix='solaceai-test-static-')
    (Path(static_fixture.name) / 'index.html').write_text('<!doctype html><title>Test fixture</title>')
    os.environ['STATIC_DIR'] = static_fixture.name

# 在模块/Settings收集前覆盖环境，避免开发机.env触发模型或收费服务。
# 单个测试仍可通过构造参数或monkeypatch显式覆盖。
for key,value in {
    'PAID_API_ENABLED':'false',
    'AMAP_ENABLED':'false',
    'KNOWLEDGE_BACKEND':'chroma_bm25','KNOWLEDGE_VECTOR_ENABLED':'false',
    'KNOWLEDGE_REWRITE_ENABLED':'false','KNOWLEDGE_CONTEXTUAL_ENABLED':'false',
    'RERANKER_ENABLED':'false','RERANKER_PROVIDER':'api',
    'LOCAL_RAG_AUTOSTART':'false',
}.items():
    os.environ[key]=value
