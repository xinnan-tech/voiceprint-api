import os
import unittest
from unittest.mock import MagicMock, PropertyMock, patch

from fastapi.testclient import TestClient

os.environ["VOICEPRINT_SKIP_MODEL_INIT"] = "1"

from app.application import create_app, create_cleanup_scheduler


class ApplicationTestCase(unittest.TestCase):
    """验证应用层调度器装配逻辑。"""

    def test_create_cleanup_scheduler_registers_daily_cleanup_job(self) -> None:
        """启用自动清理时应注册每日定时任务。"""
        with patch.object(
            type(__import__("app.application", fromlist=["settings"]).settings),
            "temp_voiceprint_cleanup_enabled",
            new_callable=PropertyMock,
            return_value=True,
        ), patch.object(
            type(__import__("app.application", fromlist=["settings"]).settings),
            "temp_voiceprint_cleanup_hour",
            new_callable=PropertyMock,
            return_value=2,
        ), patch.object(
            type(__import__("app.application", fromlist=["settings"]).settings),
            "temp_voiceprint_cleanup_minute",
            new_callable=PropertyMock,
            return_value=30,
        ), patch(
            "app.application.current_timezone",
            return_value="Asia/Shanghai",
        ), patch("app.application.BackgroundScheduler") as scheduler_cls:
            scheduler = MagicMock()
            scheduler_cls.return_value = scheduler

            result = create_cleanup_scheduler()

        self.assertIs(result, scheduler)
        scheduler_cls.assert_called_once_with(timezone="Asia/Shanghai")
        scheduler.add_job.assert_called_once()
        add_job_call = scheduler.add_job.call_args
        self.assertEqual(add_job_call.kwargs["trigger"], "cron")
        self.assertEqual(add_job_call.kwargs["hour"], 2)
        self.assertEqual(add_job_call.kwargs["minute"], 30)
        self.assertEqual(add_job_call.kwargs["id"], "temp_voiceprint_cleanup")
        self.assertTrue(add_job_call.kwargs["replace_existing"])

    def test_create_cleanup_scheduler_returns_none_when_disabled(self) -> None:
        """禁用自动清理时不应创建调度器。"""
        with patch.object(
            type(__import__("app.application", fromlist=["settings"]).settings),
            "temp_voiceprint_cleanup_enabled",
            new_callable=PropertyMock,
            return_value=False,
        ), patch("app.application.BackgroundScheduler") as scheduler_cls:
            result = create_cleanup_scheduler()

        self.assertIsNone(result)
        scheduler_cls.assert_not_called()

    def test_console_page_is_available(self) -> None:
        """控制台入口页应可访问。"""
        with patch("app.application.initialize_services"), patch(
            "app.application.create_cleanup_scheduler",
            return_value=None,
        ):
            app = create_app()
            with TestClient(app) as client:
                response = client.get("/console")

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("声纹控制台", response.text)


if __name__ == "__main__":
    unittest.main()