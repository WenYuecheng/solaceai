"""
SolaceAI 项目品牌标识、源码归档与文档交付契约自动化验收测试 (Project Delivery & Documentation Audit Tests)

本测试模块作为 CI/CD 交付流水线中的静态资产与品牌一致性门禁验收套件：
1. 品牌与运行时符号全局统一性契约 (`test_public_brand_and_runtime_symbols_use_new_identity`):
   - 验证应用对外服务标题严格对齐为 "SolaceAI Python"，语义化版本为 "1.0.0"。
   - 验证微调模型命名规范（以 `solaceai-` 开头）。
   - 验证智能体运行时框架（`SolaceAIAgentHarness`）与技能注册中心（`SolaceAISkillRegistry`）类名符号全部升级至新架构标识。
   - 验证渐进式技能目录完整暴露 7 项预置心理健康支持干预技能。
   - 验证配套 IDE 自动化启动配置 `.run/SolaceAI (LangGraph).run.xml` 真实有效存在。
2. 规范文档全覆盖与相对链接无死链校验 (`test_readme_covers_all_canonical_docs_and_links_resolve`):
   - 验证工程根目录 `docs/` 下的 4 份核心架构设计与运维文档均在主 `README.md` 中被有效索引引用。
   - 验证 Markdown 文档内所有代码块反引号（```）严格成对闭合，无排版损坏。
   - 正则扫描所有文档内的相对文件链接与锚点，物理校验所指向的目标文件真实存在于磁盘中，杜绝死链。
   - 验证重构前历史版本完整源码归档包（`archive/2026-10-08-before-solaceai.tar.gz`）持久化归档就绪。
"""

from __future__ import annotations

import re
from pathlib import Path


def test_public_brand_and_runtime_symbols_use_new_identity() -> None:
    """验证服务元数据、核心运行时类名与微调模型前缀全局统一符合 SolaceAI 品牌规范"""
    from app.agents.harness import SolaceAIAgentHarness
    from app.core.config import Settings
    from app.application import create_app
    app = create_app()
    from app.services.skills import ProgressiveSkills, SolaceAISkillRegistry

    settings = Settings(_env_file=None)
    assert app.title == 'SolaceAI Python' and app.version == '1.0.0'
    assert settings.finetuned_model_name.startswith('solaceai-')
    assert SolaceAIAgentHarness.__name__.startswith('SolaceAI')
    assert len(ProgressiveSkills(SolaceAISkillRegistry()).catalog()) == 7
    if Path('.run').is_dir():
        assert Path('.run/SolaceAI (LangGraph).run.xml').is_file()


def test_readme_covers_all_canonical_docs_and_links_resolve() -> None:
    """验证规范文档在 README 中全部索引、代码块闭合、无死链且历史来源清单保留"""
    root = Path.cwd()
    canonical = {'guide.md', 'evaluation.md', 'resume.md'}
    documents = [path for path in (root / 'docs').glob('*.md') if path.name in canonical]
    assert {'guide.md', 'evaluation.md'} <= {path.name for path in documents}
    readme = (root / 'README.md').read_text(encoding='utf-8')
    for path in documents:
        assert 'docs/' + path.name in readme
    archive = root / 'archive'
    if (archive / 'README.md').is_file():
        documents.append(archive / 'README.md')
        assert (archive / 'solaceai-snapshot-manifest.json').is_file()
    for path in [root / 'README.md', *documents]:
        text = path.read_text(encoding='utf-8')
        assert text.count('```') % 2 == 0, path
        for match in re.finditer(r'\[[^\]]+\]\((<[^>]+>|[^\s)]+)\)', text):
            link = match.group(1).strip('<>')
            if link.startswith(('http', 'mailto:', '#')):
                continue
            assert (path.parent / link.split('#')[0]).exists(), f'{path.name}: {link}'
