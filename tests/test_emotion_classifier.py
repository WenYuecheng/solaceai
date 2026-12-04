"""
SolaceAI 情绪分类器单元测试 (Emotion Classifier Unit Tests)

本测试模块验证情绪分类器（EmotionClassifier）的标签解析准确性与提示词安全脱敏规范：
1. 严格标签解析校验 (`test_training_labels_are_exactly_parsed`):
   - 验证对模型输出的标准标签（如带换行符的“焦虑\\n”）能精准规范化去除空白并解析为标准枚举。
   - 验证对非标准格式或包含多余解释性语句（如“这属于焦虑”）严格抛出 `ValueError`，防止未对齐输出污染下游业务状态机。
2. 提示词规范一致性与 PII 预处理脱敏 (`test_classifier_prompt_matches_training_instruction`):
   - 验证发给模型的 Prompt 指令格式与 SFT 训练时的指令模板严格一致（“分析用户文本情绪，只能输出：正常、焦虑、低落、高风险”）。
   - 验证输入文本中的个人身份敏感信息（如手机号码 13812345678）在组装 Prompt 前已完成脱敏清洗，防止向大模型泄露隐私。
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock


class EmotionClassifierTests(unittest.TestCase):
    """
    心理情绪分类大模型推理客户端、提示词组装与输出严格解析单元测试套件

    验证微调训练指令契约对齐、前置敏感信息脱敏与非标输出异常阻断。
    """

    def test_training_labels_are_exactly_parsed(self) -> None:
        """验证模型输出的四分类标签被严格解析，非标准格式触发 ValueError"""
        from apps.offline.emotion_classifier import EmotionClassifier
        client = SimpleNamespace(complete=lambda *args, **kwargs: '焦虑\n')
        self.assertEqual(EmotionClassifier(client).classify('考试紧张'), '焦虑')
        client.complete = lambda *args, **kwargs: '这属于焦虑'
        with self.assertRaises(ValueError):
            EmotionClassifier(client).classify('考试紧张')

    def test_classifier_prompt_matches_training_instruction(self) -> None:
        """验证提示词指令与微调训练规范一致，且在发送前完成用户输入脱敏"""
        from apps.offline.emotion_classifier import EmotionClassifier
        client = Mock()
        client.complete.return_value = '正常'
        EmotionClassifier(client).classify('我的电话13812345678')
        messages = client.complete.call_args.args[0]
        self.assertIn('分析用户文本情绪，只能输出：正常、焦虑、低落、高风险', messages[-1].content)
        self.assertNotIn('13812345678', messages[-1].content)
