"""
SolaceAI 心理咨询专业技能插件库加载、YAML 元数据校验与健康监控单元测试 (Skills Registry Test Suite)。

测试覆盖范围：
1. 标准化技能合法解析：验证包含完整 YAML Frontmatter（name、description）与 Markdown
   正文的 Skill 文件夹能够被正常扫描入库，且校验问题列表为空；
2. 软质量门禁与巡检告警 (Non-Fatal Warning)：验证当 Skill 描述过短或缺少推荐工作流章节时，
   系统以优雅降级模式加载但标记为 `WARN` 并在健康状态监控列表中显式列出待改进问题项；
3. 硬格式违规阻断拦截 (Fatal Error)：验证缺少 YAML Frontmatter 元数据头的非法 Skill 文件，
   系统必须强制抛出 `SkillLoadError` 拒绝加载，防范脏插件污染智能体执行上下文。
"""

import tempfile
import unittest
from pathlib import Path

from app.services.skills import SolaceAISkillRegistry, SkillLoadError


def write_skill(root: Path, name: str, text: str) -> None:
    """
    在隔离的临时技能根目录中快速构建测试专用的技能定义文件 `SKILL.md`。

    Args:
        root (Path): 临时根目录路径。
        name (str): 技能唯一标识目录名。
        text (str): 拟写入 `SKILL.md` 的内容字符串。
    """
    path = root / name / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")


class SkillRegistryTests(unittest.TestCase):
    """
    技能注册表动态扫描、Frontmatter 解析契约与安全门禁单元测试。
    """

    def test_skill_registry_loads_valid_skill(self):
        """
        验证符合规范定义的标准化技能插件能够完整被识别解析，且不产生任何校验异常。
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_skill(
                root,
                "demo_skill",
                """---\nname: demo_skill\ndescription: Use for a clear and sufficiently described demo scenario.\n---\n\n# Demo\n\n## Workflow\n\n- Do one thing.\n""",
            )

            skill = SolaceAISkillRegistry(root).get_required("demo_skill")

            self.assertEqual(skill.name, "demo_skill")
            self.assertEqual(skill.validation_issues(), [])

    def test_skill_status_reports_warnings(self):
        """
        验证描述模糊或内容简陋的低质量技能在加载后被标记为 WARN 告警状态，并输出具体原因。
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_skill(
                root,
                "demo_skill",
                """---\nname: demo_skill\ndescription: short\n---\n\n# Demo\n""",
            )

            status = SolaceAISkillRegistry(root).status_items()[0]

            self.assertEqual(status["status"], "WARN")
            self.assertTrue(status["issues"])

    def test_skill_requires_frontmatter(self):
        """
        验证完全缺失元数据声明头的非法技能文件触发强校验硬阻断，抛出 SkillLoadError 异常。
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_skill(root, "bad", "# Missing metadata")

            with self.assertRaises(SkillLoadError):
                SolaceAISkillRegistry(root).get_required("bad")


if __name__ == "__main__":
    unittest.main()
