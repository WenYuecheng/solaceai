"""模型只能从当前用户请求中提取记忆，不能从检索或历史获取保存权限。"""

import json
from app.services.context import select_context


class Selector:
    def __init__(self, content):
        self.content = content

    def complete(self, *args, **kwargs):
        return json.dumps({"intent": "CHAT", "memory_save_content": self.content})


def test_memory_content_must_be_bound_to_current_request():
    result = select_context(
        Selector("他人的隐私"), "请记住：我喜欢简短回复", [], [], []
    )
    assert result.memory_save_content is None


def test_memory_search_cannot_grant_write_authority():
    result = select_context(
        Selector("简短回复"), "简短回复", [], [], [], memory_search=True
    )
    assert result.memory_save_content is None


def test_context_prefix_does_not_prevent_model_selected_explicit_memory():
    result = select_context(
        Selector("我喜欢先被倾听"), "验收：请记住：我喜欢先被倾听", [], [], []
    )
    assert result.memory_save_content == "我喜欢先被倾听"


def test_unbounded_model_memory_output_is_rejected():
    text = "偏好" * 501
    result = select_context(Selector(text), "请记住：" + text, [], [], [])
    assert result.memory_save_content is None
