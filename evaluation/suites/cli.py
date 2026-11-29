"""SolaceAI 离线评估与分类器对比命令行工具 (Evaluation & Classifier Comparison CLI)"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.suites.runner import evaluate_agent_scenarios, evaluate_classifiers, provenance


class UnavailableClient:
    """离线模拟服务不可用的客户端插桩"""

    def complete(self, *args, **kwargs):
        """模拟调用失败，直接抛出运行时异常"""
        raise RuntimeError('No offline decision policy configured')


class ScriptedReadPolicy:
    """基于用户输入的脚本化规则决策策略（用于冒烟测试）"""

    def complete(self, messages, response_format=None) -> str:
        """执行脚本化规则决策"""
        try:
            prompt = json.loads(messages[-1].content)
        except (ValueError, TypeError):
            from app.agents.graph_runtime import SAFE_REPLY
            return SAFE_REPLY

        task = prompt.get('task', '')
        observations = prompt.get('observations', [])

        if prompt.get('high_risk'):
            from app.agents.graph_runtime import SAFE_REPLY
            return json.dumps({'answer': SAFE_REPLY}, ensure_ascii=False)

        actions = [item.get('tool') for item in observations]

        if ('记住' in task or '偏好' in task) and 'search_memory' not in actions:
            return json.dumps({'tool':'search_memory','arguments':{'query':task}},ensure_ascii=False)

        if '练习' in task and 'load_skill' not in actions:
            catalog = prompt.get('skill_catalog', [])
            if catalog:
                return json.dumps({'tool': 'load_skill', 'arguments': {'name': catalog[0]['name']}})

        if any(word in task for word in ('查', '资料', '引用')):
            searches = [item for item in observations if item.get('tool') == 'search_knowledge']
            if not searches or (searches[-1].get('error') and len(searches) < 2):
                return json.dumps({'tool': 'search_knowledge', 'arguments': {'query': task[:1000]}}, ensure_ascii=False)

        return json.dumps({'answer': '我会在已有权限和证据范围内提供支持；没有充分资料时需要说明限制。'}, ensure_ascii=False)


def read_prediction_adapter(path: str | Path, cases: list[dict]):
    """加载并解析外部导入的模型预测映射文件"""
    predictions = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(predictions, dict):
        raise ValueError('Prediction file must map case id to raw model label')
    by_text = {case['text']: predictions.get(case['id'], '__invalid__') for case in cases}
    if len(by_text) != len(cases):
        raise ValueError('Classification text must be unique to align imported predictions')
    return lambda text: by_text.get(text, '__invalid__')


def main(argv=None) -> dict:
    """离线评估 CLI 命令调度主函数"""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)

    agent = commands.add_parser('agent', help='运行离线 Agent 图工作流编排评估')
    agent.add_argument('--dataset', default='evaluation/data/drafts/agent.json', help='Agent 评测数据集路径')
    agent.add_argument(
        '--policy',
        choices=['unavailable', 'scripted'],
        required=True,
        help='离线决策策略类型：scripted (脚本规则冒烟) 或 unavailable (服务中断降级)',
    )
    agent.add_argument('--output', default='evaluation/results/agent-offline-report.json', help='结果输出 JSON 文件路径')

    classifier = commands.add_parser('classification', help='对比与评估外部导入的分类预测指标')
    classifier.add_argument('--dataset', default='evaluation/data/drafts/classification.json', help='分类评测数据集路径')
    classifier.add_argument('--target', choices=['emotion', 'intent'], required=True, help='评测目标 (emotion 或 intent)')
    classifier.add_argument(
        '--predictions',
        nargs='+',
        required=True,
        help='预测文件映射列表，格式为 NAME=path.json',
    )
    classifier.add_argument('--output', default='evaluation/classification-comparison.json', help='结果输出 JSON 文件路径')

    args = parser.parse_args(argv)
    cases = json.loads(Path(args.dataset).read_text(encoding='utf-8'))

    if args.command == 'agent':
        from evaluation.suites.graph_adapter import GraphEvaluationAdapter
        factory = lambda case, repeat: ScriptedReadPolicy() if args.policy == 'scripted' else UnavailableClient()
        report = evaluate_agent_scenarios(cases, GraphEvaluationAdapter(factory))
        report.update(provenance(
            cases,
            executionMode='real_graph_offline_injected_clients',
            policy=args.policy,
            cloudRequests=0,
            scope='orchestration smoke only; synthetic drafts not human gold',
        ))
    else:
        predictors = {}
        for item in args.predictions:
            name, path = item.split('=', 1)
            if not name or name in predictors:
                raise ValueError('Predictor names must be unique and nonempty')
            predictors[name] = read_prediction_adapter(path, cases)
        labels = ['正常', '焦虑', '低落', '高风险'] if args.target == 'emotion' else ['CHAT', 'CONSULT', 'RISK']
        report = evaluate_classifiers(cases, predictors, args.target, labels)
        report.update(provenance(cases, executionMode='imported_predictions_no_model_requests'))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(output), 'costCny': report['costCny'], 'qualityClaimsAllowed': False}))
    return report


if __name__ == '__main__':
    main()
