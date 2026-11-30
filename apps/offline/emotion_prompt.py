"""Shared message format for offline emotion inference and supervised training."""
from app.services.privacy import PrivacySanitizer


def emotion_messages(text: str) -> list[dict[str, str]]:
    return [
        {'role': 'system', 'content': '你是一个严格遵守指令的中文文本分类助手。'},
        {'role': 'user', 'content': '分析用户文本情绪，只能输出：正常、焦虑、低落、高风险\n\n用户文本：'
         + PrivacySanitizer().sanitize(text)},
    ]
