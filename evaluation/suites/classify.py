"""SolaceAI 分类模型离线预测捕获工具 (Offline Classification Inference Capture)"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.core.config import Settings
from app.services.ai import AiClient, PromptTemplates
from apps.offline.emotion_classifier import EmotionClassifier


def main() -> None:
    """分类模型批量离线预测入口函数"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='evaluation/data/drafts/classification.json', help='评估测试集 JSON 文件路径')
    parser.add_argument('--provider', choices=['ollama', 'openai'], default='ollama', help='模型提供商 (默认本地 ollama)')
    parser.add_argument('--model', required=True, help='待评估的模型标识名称')
    parser.add_argument('--target', choices=['emotion', 'intent'], required=True, help='评估目标任务类型 (emotion 或 intent)')
    parser.add_argument('--limit', type=int, default=20, help='评测样本数量上限 (1..400)')
    parser.add_argument('--output', required=True, help='预测结果持久化保存的 JSON 文件路径')
    args = parser.parse_args()

    if not 1 <= args.limit <= 400:
        parser.error('limit must be 1..400')

    settings = Settings()
    settings.ai_provider = args.provider
    if args.provider == 'ollama':
        settings.ollama_model = args.model
    else:
        settings.openai_model = args.model
    settings.ai_max_tokens = 16
    settings.ai_temperature = 0
    client = AiClient(settings)

    cases = json.loads(Path(args.dataset).read_text(encoding='utf-8'))[:args.limit]
    predictions = {}
    for case in cases:
        try:
            value = (
                EmotionClassifier(client).classify(case['text'])
                if args.target == 'emotion'
                else client.complete(PromptTemplates.intent_prompt([], case['text'])).strip()
            )
            predictions[case['id']] = value
        except Exception as exc:
            predictions[case['id']] = '__invalid__:' + type(exc).__name__

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({
        'output': str(output),
        'cases': len(cases),
        'provider': args.provider,
        'model': args.model,
        'target': args.target,
    }))


if __name__ == '__main__':
    main()
