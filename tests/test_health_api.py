"""健康检查接口测试。"""

import os
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

os.environ["VOICEPRINT_SKIP_MODEL_INIT"] = "1"

from app.api.v1.health import router


class HealthApiTestCase(unittest.TestCase):
    """验证健康检查接口的成功与异常分支。"""

    def setUp(self) -> None:
        """创建最小 FastAPI 应用。"""
        app = FastAPI()
        app.include_router(router)
        self.client = TestClient(app)

    def test_health_returns_healthy_with_count(self) -> None:
        """服务正常时应返回 healthy 与声纹总数。"""
        with patch(
            "app.api.v1.health.voiceprint_service.get_voiceprint_count",
            return_value=7,
        ) as get_count:
            response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(), {"total_voiceprints": 7, "status": "healthy"}
        )
        get_count.assert_called_once_with(["test"])

    def test_health_returns_500_when_count_fails(self) -> None:
        """统计查询异常时应返回500。"""
        with patch(
            "app.api.v1.health.voiceprint_service.get_voiceprint_count",
            side_effect=RuntimeError("db down"),
        ):
            response = self.client.get("/health")

        self.assertEqual(response.status_code, 500)
        self.assertIn("获取统计信息失败", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
