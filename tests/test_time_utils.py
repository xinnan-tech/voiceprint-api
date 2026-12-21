"""时区工具测试。"""

import unittest
from datetime import timedelta, timezone
from unittest.mock import patch

from app.utils.time_utils import current_timezone, current_timezone_now


class TimeUtilsTestCase(unittest.TestCase):
    """验证时区解析与当前时间获取。"""

    def test_default_timezone_is_shanghai(self) -> None:
        """未设置 TZ 时应默认 Asia/Shanghai（UTC+8）。"""
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(
                current_timezone(), timezone(timedelta(hours=8))
            )

    def test_known_timezone_is_resolved(self) -> None:
        """显式设置已知时区应正确解析。"""
        with patch.dict("os.environ", {"TZ": "Asia/Shanghai"}):
            self.assertEqual(
                current_timezone(), timezone(timedelta(hours=8))
            )

    def test_unknown_timezone_falls_back_to_shanghai(self) -> None:
        """未知时区应回退 Asia/Shanghai 而不是崩溃。"""
        with patch.dict("os.environ", {"TZ": "Mars/Olympus"}):
            self.assertEqual(
                current_timezone(), timezone(timedelta(hours=8))
            )

    def test_current_timezone_now_is_aware(self) -> None:
        """当前时间应携带时区信息。"""
        now = current_timezone_now()
        self.assertIsNotNone(now.tzinfo)
        self.assertEqual(now.utcoffset(), timedelta(hours=8))


if __name__ == "__main__":
    unittest.main()
