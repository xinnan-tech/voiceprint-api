"""版本号一致性测试。"""

import re
import unittest
from pathlib import Path

from app.core.version import VERSION

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class VersionConsistencyTestCase(unittest.TestCase):
    """验证代码版本与发布组件版本保持一致。"""

    def test_version_follows_semver(self) -> None:
        """版本号应符合语义化版本格式。"""
        self.assertRegex(VERSION, r"^\d+\.\d+\.\d+$")

    def test_build_yaml_version_matches_code_version(self) -> None:
        """BUILD.yaml 发布版本应与代码 VERSION 一致。"""
        build_text = (PROJECT_ROOT / "BUILD.yaml").read_text(encoding="utf-8")
        match = re.search(r"^version:\s*(\S+)", build_text, re.MULTILINE)
        self.assertIsNotNone(match)
        self.assertEqual(match.group(1), VERSION)

    def test_readme_install_command_uses_current_version(self) -> None:
        """README 安装命令中的组件版本应与代码 VERSION 一致。"""
        readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"voiceprint-api@{VERSION}", readme_text)


if __name__ == "__main__":
    unittest.main()
