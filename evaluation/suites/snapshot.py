"""版本化、零凭据泄露的评测快照与原子文件写入机制 (Evaluation Snapshots & Atomic Records).

本模块为评测系统提供端到端的可复现性与数据完整性校验：
1. 零凭据快照 (Credential-Free Snapshot): 仅记录端点协议、主机名与非敏感模型配置，绝不记录 API Key 或密码；
2. 源码与语料指纹追踪: 计算全部评测依赖源码文件与测试集的 SHA-256，生成唯一的 `snapshotId`；
3. 原子文件写入 (Atomic Records): 基于临时文件 (`mkstemp`) 与原子替换 (`os.replace`)，防止断电或并发读写造成 JSON 文件损坏。
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

CONFIG_FIELDS = ('ai_provider', 'openai_model', 'ai_temperature', 'ai_max_tokens', 'openai_thinking_enabled',
                 'agent_framework', 'knowledge_backend', 'knowledge_chunk_size',
                 'knowledge_chunk_overlap', 'knowledge_parent_chunk_size', 'knowledge_top_k',
                 'knowledge_recall_k', 'knowledge_rrf_k', 'knowledge_rerank_candidate_k',
                 'knowledge_evidence_token_budget', 'reranker_provider', 'reranker_enabled',
                 'embedding_model', 'embedding_dimensions', 'emotion_classifier_enabled',
                 'finetuned_model_name', 'risk_assessment_source', 'agent_max_decisions', 'agent_max_retrieval_rounds',
                 'agent_context_tokens', 'knowledge_vector_enabled', 'knowledge_vector_required',
                 'knowledge_rewrite_enabled', 'knowledge_contextual_enabled', 'reranker_model',
                 'milvus_collection')


def file_hash(path: str | Path) -> str:
    """计算指定物理文件的二进制 SHA-256 哈希指纹。

    Args:
        path: 文件路径。

    Returns:
        str: 64 位十六进制 SHA-256 哈希值。
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()



def runtime_sources(root: Path) -> list[Path]:
    """收集评测运行时依赖的核心源码、评估脚本与技能定义清单以生成指纹。

    扫描并汇总系统核心应用源码、在线/离线入口、评测套件、知识库 Markdown 及技能配置，
    为当前评测快照计算确定性的 SHA-256 代码基线指纹。

    Args:
        root (Path): 项目根目录物理路径。

    Returns:
        list[Path]: 排序去重后的依赖文件物理路径列表。
    """
    skill_root = root / "packages/core/app/skills"
    if not skill_root.is_dir():
        skill_root = root / "skills"
    return sorted({
        *root.glob("packages/core/app/**/*.py"),
        *root.glob("apps/online/*.py"),
        *root.glob("apps/offline/*.py"),
        *root.glob("evaluation/suites/*.py"),
        *root.glob("packages/core/app/knowledge/*.md"),
        *root.glob("packages/core/app/knowledge/sources.json"),
        *skill_root.glob("*/SKILL.md"),
    })

def evaluation_snapshot(settings, dataset: str | Path, sources: list[Path], *, extra=None) -> dict:
    """采集并生成当前评测批次的代码、数据集与配置指纹快照。

    Args:
        settings: 系统全局运行时配置对象。
        dataset: 评测数据集物理文件路径。
        sources: 参与计算指纹的代码与文档路径列表。
        extra: 可选的扩展元数据字典（如评测阶段、协议版本等）。

    Returns:
        dict: 包含全局唯一 `snapshotId`、数据集哈希、配置快照与源码哈希字典。
    """
    endpoint = urlsplit(getattr(settings, 'openai_base_url', ''))
    config = {key: getattr(settings, key, None) for key in CONFIG_FIELDS}
    config['endpoint'] = {'scheme': endpoint.scheme, 'host': endpoint.hostname, 'port': endpoint.port,
                          'path': endpoint.path}
    identity = {'datasetSha256': file_hash(dataset), 'configuration': config,
                'sourceHashes': {str(path): file_hash(path) for path in sorted(sources)},
                'protocol': 'evaluation-integrity-v2', 'extra': extra or {}}
    digest = hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return {'snapshotId': digest, **identity}


def write_record(path: str | Path, value: dict) -> None:
    """以原子写入方式将 JSON 字典安全持久化到目标路径。

    首先写入同级目录的临时文件，刷盘完成后使用 `os.replace` 原子替换，
    防止断电或进程中断产生半写损坏文件。

    Args:
        path: 目标文件路径。
        value: 待序列化的字典对象。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    descriptor, name = tempfile.mkstemp(prefix=target.name + '.', suffix='.tmp', dir=target.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            stream.write(payload)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def read_record(path: str | Path, snapshot_id: str) -> dict | None:
    """读取已持久化的评测单样本结果并校验快照指纹一致性。

    Args:
        path: 待读取的文件路径。
        snapshot_id: 期望匹配的评测快照全局哈希。

    Returns:
        dict | None: 解析成功的字典对象；若文件不存在则返回 None。

    Raises:
        ValueError: 当文件中记录的 snapshotId 与期望值不一致时抛出。
    """
    target = Path(path)
    if not target.exists():
        return None
    value = json.loads(target.read_text())
    if value.get('snapshotId') != snapshot_id:
        raise ValueError(f'Evaluation snapshot mismatch: {target.name}')
    return value


def relevancy_diagnostic(outputs: list[dict]) -> dict:
    """诊断评测结果的相关性特征与无效输出状态。

    Args:
        outputs: 评测单样本输出字典列表。

    Returns:
        dict: 包含生成问题列表、未表态标记列表及全未表态判定结果。
    """
    questions = [row.get('question', '') for row in outputs]
    all_noncommittal = bool(outputs) and all(row.get('noncommittal') == 1 for row in outputs)
    return {'generatedQuestions': questions, 'noncommittal': [row.get('noncommittal') for row in outputs],
            'allNoncommittal': all_noncommittal,
            'allQuestionsEmpty': bool(outputs) and all(not str(q).strip() for q in questions),
            'standardZeroGate': all_noncommittal}
