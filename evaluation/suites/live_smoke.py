"""SolaceAI 在线 API 连通与编排冒烟验证工具 (Live API Smoke & Orchestration Verification)"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

from app.core.config import Settings
from app.schemas.dtos import AiMessage
from app.services.ai import AiClient
from app.services.api_budget import ApiBudget

PRICE_SOURCE = 'https://api-docs.deepseek.com/zh-cn/quick_start/pricing/'


class RecordedClient(AiClient):
    """带全生命周期审计记录的 AI 客户端插桩"""

    def __init__(self, settings: Settings, calls: list[dict]):
        """初始化记录型客户端"""
        super().__init__(settings)
        self.calls = calls

    def _record(self, kind: str, callback):
        """包装并执行回调，记录调用的耗时、Token 用量与结果状态"""
        start = time.perf_counter()
        self.last_usage = {}
        try:
            result = callback()
            self.calls.append({
                'kind': kind,
                'usage': self.last_usage,
                'responseModel': self.last_response_model,
                'elapsedSeconds': time.perf_counter() - start,
                'success': True,
            })
            if isinstance(result, dict):
                self.calls[-1]['normalizedAction'] = result
            return result
        except Exception as exc:
            self.calls.append({
                'kind': kind,
                'success': False,
                'errorType': type(exc).__name__,
                'httpStatus': getattr(getattr(exc, 'response', None), 'status_code', None),
            })
            if isinstance(exc, ValueError):
                self.calls[-1]['formatError'] = str(exc)[:160]
            raise

    def complete(self, messages, response_format=None) -> str:
        """拦截并记录单轮大语言模型文本补全请求的端到端调用耗时与 Token 消耗。"""
        return self._record('completion', lambda: super(RecordedClient, self).complete(messages, response_format))

    def decide(self, messages, tools):
        """拦截并记录基于模型原生 Tool Calling 机制的函数调用决策过程与用量。"""
        return self._record('native_tools', lambda: super(RecordedClient, self).decide(messages, tools))


def main(argv=None) -> dict:
    """在线 API 冒烟测试主执行入口"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-paid', action='store_true', help='显式确认允许产生少量真实 API 费用')
    parser.add_argument('--cap-cny', type=float, default=0.1, help='本次运行费用上限 (人民币元，最大 0.1)')
    parser.add_argument('--output', default='evaluation/results/live-api-smoke-report.json', help='结果报告输出路径')
    args = parser.parse_args(argv)

    if not args.allow_paid:
        parser.error('真实调用必须显式传入 --allow-paid')
    if not 0 < args.cap_cny <= 0.1:
        parser.error('本命令预算只能为 (0,0.1] 元')

    configured = Settings()
    from urllib.parse import urlsplit
    if (
        urlsplit(configured.openai_base_url).hostname != 'api.deepseek.com'
        or configured.openai_model not in {'deepseek-flash', 'deepseek-v4-flash', 'deepseek-v4-flash-vision-exp'}
    ):
        parser.error('仅核实了官方 DeepSeek Flash 计价；其他地址/模型请先核实价格')
    if not configured.openai_api_key:
        parser.error('缺少现有 API 凭据')

    s = configured.model_copy(update={
        'paid_api_enabled': True,
        'api_budget_cny': args.cap_cny,
        'api_price_chat_input_cny_per_million': 2.0,
        'api_price_chat_output_cny_per_million': 8.0,
        'ai_provider': 'openai',
        'ai_max_tokens': 192,
        'ai_temperature': 0.0,
        'openai_thinking_enabled': False,
        'knowledge_vector_enabled': False,
        'knowledge_retrieval_mode': 'upgraded',
        'knowledge_rewrite_enabled': False,
        'knowledge_contextual_enabled': False,
        'reranker_enabled': False,
        'agent_max_decisions': 6,
        'agent_max_retrieval_rounds': 1,
    })

    before = ApiBudget(s).status()
    calls = []
    client = RecordedClient(s, calls)
    tests = []

    def check(name, callback):
        """执行单个冒烟子项并捕获记录执行结果与异常堆栈。"""
        try:
            tests.append({'id': name, **callback()})
        except Exception as exc:
            tests.append({'id': name, 'passed': False, 'errorType': type(exc).__name__})

    # 1. 测试结构化意图分类
    def structured():
        """验证云端大模型对系统提示词结构化输出约束（JSON Object）的遵从能力。"""
        raw = client.complete(
            [
                AiMessage(role='system', content='仅输出JSON，intent只能为CHAT、CONSULT、RISK。'),
                AiMessage(role='user', content='我考试压力大，晚上睡不好。'),
            ],
            response_format='json_object',
        )
        value = json.loads(raw)
        return {'passed': value.get('intent') == 'CONSULT', 'output': value}

    check('structured_intent', structured)

    # 2. 测试原生工具参数选择
    def native():
        """验证云端大模型遵循 Function Calling 协议自主选择工具与抽取参数的能力。"""
        value = client.decide(
            [
                AiMessage(role='system', content='必须先调用search_knowledge查询考试压力资料，不直接回答。'),
                AiMessage(role='user', content='请查考试压力的资料。'),
            ],
            {'search_knowledge': {'query': 'string'}},
        )
        return {
            'passed': value.get('tool') == 'search_knowledge' and isinstance(value.get('arguments', {}).get('query'), str),
            'output': value,
        }

    if tests[-1]['passed']:
        check('native_tool_selection', native)

    # 3. 测试端到端图工作流执行与检查点重放
    if all(t['passed'] for t in tests):
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session
        from app.models.entities import Base, UserAccount, ChatSession
        from app.agents.graph_runtime import GraphAgentRuntime
        from app.services.knowledge import KnowledgeService

        with tempfile.TemporaryDirectory(prefix='solaceai-live-') as directory:
            s = s.model_copy(update={
                'agent_checkpoint_path': str(Path(directory) / 'graph.sqlite'),
                'agent_memory_path': str(Path(directory) / 'memory.sqlite'),
            })
            client = RecordedClient(s, calls)
            engine = create_engine('sqlite://')
            Base.metadata.create_all(engine)
            try:
                with Session(engine) as db:
                    user = UserAccount(username='live-synthetic', display_name='测试学生', password_hash='unusable')
                    db.add(user)
                    db.flush()
                    session = ChatSession(public_id='synthetic-live', title='合成连通测试', user_id=user.id)
                    db.add(session)
                    db.commit()

                    knowledge = KnowledgeService(db, s)
                    knowledge.ingest(
                        'exam-guide',
                        '# 考试压力\n\n把复习任务拆成一个十分钟的小步骤，完成后短暂休息。\n\n若压力持续影响学习，可联系学校心理中心。',
                    )
                    runtime = GraphAgentRuntime(
                        db, s, decision_client=client, safety_client=client, intent_client=client, knowledge=knowledge
                    )

                    def graph_case():
                        """端到端驱动真实多智能体协同图执行问答，并审计知识库检索与引用标记准确性。"""
                        text = '请先查知识库的考试压力资料，引用来源，只给一条具体建议。'
                        result = runtime.run(user, session, text, text, run_id='live-consult')
                        steps = [{'agent': step.agent, 'action': step.action, 'observation': step.observation} for step in result.steps]
                        from evaluation.suites.metrics import citation_marker_audit
                        audit = citation_marker_audit(result.final_response or '', result.citations)
                        passed = (
                            any(step['action'] == 'search_knowledge' for step in steps)
                            and bool(result.citations)
                            and bool(audit['markers'])
                            and not audit['unknownMarkers']
                            and not any(step['action'] in {'degraded', 'context_limit'} for step in steps)
                        )
                        initial_calls = len(calls)
                        resumed = runtime.run(user, session, text, text, run_id='live-consult')
                        replay = resumed.final_response == result.final_response and len(calls) == initial_calls
                        return {
                            'passed': passed and replay,
                            'answer': result.final_response,
                            'citations': result.citations,
                            'steps': steps,
                            'citationAudit': audit,
                            'replayWithoutNewCalls': replay,
                            'denseEnabled': False,
                            'semanticRerankerEnabled': False,
                        }

                    check('real_graph_retrieval_and_replay', graph_case)
            finally:
                engine.dispose()

    after = ApiBudget(s).status()
    report = {
        'createdAt': __import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
        'mode': 'live_api_smoke',
        'pricingSource': PRICE_SOURCE,
        'pricingUpperBoundCnyPerMillion': {'input': 2, 'output': 8},
        'requestedModel': s.openai_model,
        'thinkingEnabled': False,
        'tests': tests,
        'calls': calls,
        'cloudRequests': len(calls),
        'chargedUpperBoundThisRunCny': after['spent_cny'] - before['spent_cny'],
        'cumulativeUpperBoundCny': after['spent_cny'] + after['reserved_cny'],
        'qualityClaimsAllowed': False,
        'scope': '少量连通、原生工具选择、真实图检索与恢复；不证明检索或心理支持质量提升。',
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        previous = json.loads(output.read_text(encoding='utf-8'))
        history = previous.pop('previousRuns', [])
        report['previousRuns'] = [*history, previous]
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(
        {
            'report': str(output),
            'tests': [{k: t[k] for k in ('id', 'passed')} for t in tests],
            'cloudRequests': len(calls),
            'cumulativeUpperBoundCny': report['cumulativeUpperBoundCny'],
        },
        ensure_ascii=False,
    ))
    return report


if __name__ == '__main__':
    main()
