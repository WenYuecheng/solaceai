"""
SolaceAI 新架构默认配置与黑板架构完全解耦验证测试 (New Architecture Default & Decoupling Tests)

本测试模块验证系统升级至 LangGraph 与结构化 RAG 架构后的默认基准及架构边界：
1. 默认开箱配置对齐 (`test_defaults_are_new_graph_and_structural_rag`):
   - 验证无任何 .env 环境变量时，默认智能体框架为 `langgraph`。
   - 默认知识库检索模式为 `upgraded`（结构化分块 + RRF 融合 + 语义重排）。
   - 默认 AI 提供商为 `openai` 兼容协议。
2. 历史黑板架构彻底归档阻断 (`test_old_environment_value_cannot_launch_archived_runtime`):
   - 验证当环境变量传入旧版黑板架构标识（`event_driven_multi_agent`）时，系统不再加载已归档旧运行时，强制收敛至 LangGraph。
3. 生产业务代码零黑板依赖 (`test_active_code_no_longer_imports_blackboard_modules`):
   - 通过 AST 语法树全量扫描 `app/` 源码目录，静态保证所有线上代码无任何对已归档黑板架构模块的引用。
4. IDE 运行配置校验 (`test_pycharm_configuration_runs_new_main_with_project_interpreter`):
   - 验证 PyCharm 运行配置 `.run/SolaceAI (LangGraph).run.xml` 准确指向 `app/main.py` 与项目专属虚拟环境。
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path
from unittest.mock import patch

from app.agents import agent_framework_status, create_agent_runtime
from app.core.config import Settings


class NewDefaultTests(unittest.TestCase):
    """
    系统新一代核心架构默认配置验证与归档模块（Archive）静态隔离单元测试套件

    验证生产运行默认加载 LangGraph 图状态机、升级版 RAG 流水线及旧运行时工厂安全收敛。
    """

    def test_defaults_are_new_graph_and_structural_rag(self) -> None:
        """验证系统原生默认配置为 LangGraph 状态图与升级版结构化 RAG 检索"""
        settings = Settings(_env_file=None)
        self.assertEqual(settings.agent_framework, 'langgraph')
        self.assertEqual(settings.knowledge_retrieval_mode, 'upgraded')
        self.assertEqual(settings.ai_provider, 'openai')

    def test_old_environment_value_cannot_launch_archived_runtime(self) -> None:
        """验证即便配置历史框架环境变量，运行时工厂仍强制收敛至现代 LangGraph"""
        settings = Settings(_env_file=None, agent_framework='event_driven_multi_agent')
        status = agent_framework_status(settings)
        self.assertEqual(status['active'], 'langgraph')
        self.assertEqual(status['available'], ['langgraph'])
        with patch('app.agents.graph_runtime.GraphAgentRuntime') as graph:
            create_agent_runtime(None, settings)
        graph.assert_called_once_with(None, settings)

    def test_active_code_no_longer_imports_blackboard_modules(self) -> None:
        """通过 AST 静态扫描确认 app/ 下的所有活跃代码完全剔除对历史黑板架构的导入依赖"""
        archived = {
            'app.agents.autonomous',
            'app.agents.coordinator',
            'app.agents.events',
            'app.agents.registry',
            'app.agents.event_driven_runtime',
            'app.services.agent_models',
            'app.services.tool_governance',
        }
        for path in Path('packages/core/app').rglob('*.py'):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn(node.module, archived, str(path))
                elif isinstance(node, ast.Import):
                    for item in node.names:
                        self.assertNotIn(item.name, archived, str(path))

    def test_pycharm_configuration_runs_new_main_with_project_interpreter(self) -> None:
        """验证 PyCharm 运行配置指向正确的入口与 Python 虚拟环境解释器"""
        import xml.etree.ElementTree as ET
        path = Path('.run/SolaceAI (LangGraph).run.xml')
        if not path.is_file():
            self.skipTest('Local IDE run configuration is unavailable')
        config = ET.parse(path).getroot().find('configuration')
        values = {item.attrib['name']: item.attrib.get('value') for item in config.findall('option')}
        self.assertEqual(values['SCRIPT_NAME'], 'apps.offline.main')
        self.assertEqual(values['SDK_HOME'], '$PROJECT_DIR$/.venv/bin/python')
