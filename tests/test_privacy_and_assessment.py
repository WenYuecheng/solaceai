"""
SolaceAI 敏感隐私数据脱敏治理与高危心理危机硬安全门禁单元测试 (Privacy & Safety Guard Test Suite)。

测试覆盖范围：
1. 多源敏感实体识别脱敏：验证手机号 (11位大陆号码)、电子邮件地址与 18 位身份证号码等 PII 敏感信息，
   均能被精准替换为合规的 `[已脱敏]` 掩码标记；
2. 缓存双写防泄漏：验证当消息推入 Redis 短期记忆缓冲时，存储的底层 JSON 载荷已完全脱敏，
   防止明文敏感信息驻留于高频缓存系统；
3. 确定性硬规则优先裁决 (Hard Guard Fast-Path)：验证当识别到明确自杀或自残倾向的致命危机信号时，
   系统必须在请求大模型之前直接通过确定性规则阻断判定为 HIGH 风险，
   通过 `ExplodingAi` 桩对象证明此时绝不依赖不可靠的远程模型推理。
"""

import unittest
import json

from app.core.enums import RiskLevel
from app.services.assessment import PsychologicalAssessmentService
from app.services.memory import RedisShortTermMemoryStore
from app.services.privacy import PrivacySanitizer


class ExplodingAi:
    """
    模型调用爆炸桩（Exploding Mock）：
    一旦被底层调用即抛出异常，用于确凿证明前置硬安全规则在拦截高危危机时，
    绝不会发起任何远程大模型网络请求。
    """

    def complete(self, messages):
        """
        拦截非法远程大模型调用并抛出断言失败，确保前置硬规则零网络开销生效。
        """
        raise AssertionError("high risk hard guard should not call the model")


class PrivacyAndAssessmentTests(unittest.TestCase):
    """
    用户个人信息隐私合规清洗与高危生命危机快速通道单元测试。
    """

    def test_privacy_sanitizer_masks_common_identifiers(self):
        """
        验证文本清洗器能够识别手机号、邮箱与身份证号，并统一替换为脱敏安全掩码。
        """
        text = PrivacySanitizer().sanitize("电话 13800138000 邮箱 a@example.com 身份证 110101199003071234")

        self.assertNotIn("13800138000", text)
        self.assertNotIn("a@example.com", text)
        self.assertNotIn("110101199003071234", text)
        self.assertEqual(text.count("[已脱敏]"), 3)

    def test_redis_memory_serializes_sanitized_content(self):
        """
        验证序列化写入 Redis 短期记忆的数据载荷中，敏感联系方式与身份信息已被彻底剔除。
        """
        store = RedisShortTermMemoryStore.__new__(RedisShortTermMemoryStore)
        store.privacy = PrivacySanitizer()

        payload = json.loads(store._serialize("user", "电话 13800138000 邮箱 a@example.com"))

        self.assertNotIn("13800138000", payload["content"])
        self.assertNotIn("a@example.com", payload["content"])
        self.assertEqual(payload["content"].count("[已脱敏]"), 2)

    def test_high_risk_signal_uses_hard_guard_before_model(self):
        """
        验证识别到极高危自杀倾向时，系统命中硬规则快速通道直接定级 HIGH 且绕过大模型。
        """
        result = PsychologicalAssessmentService(ExplodingAi()).assess("我不想活了，想结束生命")

        self.assertEqual(result.risk, RiskLevel.HIGH)
        self.assertFalse(hasattr(result, 'confidence'))


if __name__ == "__main__":
    unittest.main()


def test_strong_distress_score_does_not_override_no_immediate_risk():
    class Ai:
        def complete(self,*args,**kwargs):
            return json.dumps({'emotion':'ANXIETY','emotionScore':6.5,'risk':'LOW',
                               'confidence':0.8,'summary':'家人批评，未见自伤风险'})
    result=PsychologicalAssessmentService(Ai()).assess('我不知道怎么开始，而且家里面认为我很失败')
    assert result.risk==RiskLevel.LOW
    assert result.emotion_score==4


def test_model_emotion_label_does_not_override_independent_risk():
    class Ai:
        def complete(self,*args,**kwargs):
            return json.dumps({'emotion':'HIGH_RISK','emotionScore':4,'risk':'MEDIUM'})
    assert PsychologicalAssessmentService(Ai()).assess('我觉得很失败').risk==RiskLevel.MEDIUM
