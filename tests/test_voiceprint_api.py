import os
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

os.environ["VOICEPRINT_SKIP_MODEL_INIT"] = "1"

from app.api.dependencies import get_authorization_token
from app.api.v1.voiceprint import router
from app.services.voiceprint_service import VoiceprintRegisterResult


class VoiceprintApiTestCase(unittest.TestCase):
    """验证声纹接口层新增参数与自动关联行为。"""

    def setUp(self) -> None:
        """创建最小 FastAPI 应用用于接口测试。"""
        app = FastAPI()
        app.include_router(router, prefix="/voiceprint")
        app.dependency_overrides[get_authorization_token] = lambda: "test-token"
        self.client = TestClient(app)

    def test_register_rejects_blank_candidate_speaker_ids(self) -> None:
        """显式传入空的候选说话人列表时应返回 400。"""
        response = self.client.post(
            "/voiceprint/register",
            data={
                "speaker_id": "temp_user",
                "candidate_speaker_ids": " , ",
                "is_temp": "true",
            },
            files={"file": ("sample.wav", b"x" * 2000, "audio/wav")},
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "候选说话人ID不能为空")

    def test_register_returns_auto_association_message(self) -> None:
        """注册成功且自动关联时应返回关联提示。"""
        with patch(
            "app.api.v1.voiceprint.audio_processor.validate_audio_file",
            return_value=True,
        ), patch(
            "app.api.v1.voiceprint.voiceprint_service.register_voiceprint",
            return_value=VoiceprintRegisterResult(
                success=True,
                real_speaker_id="real_user",
            ),
        ) as register_voiceprint:
            response = self.client.post(
                "/voiceprint/register",
                data={
                    "speaker_id": "temp_user",
                    "candidate_speaker_ids": "real_user,real_user,backup_user",
                    "is_temp": "true",
                },
                files={"file": ("sample.wav", b"x" * 2000, "audio/wav")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["msg"],
            "声纹登记成功，自动关联到 real_user",
        )
        register_voiceprint.assert_called_once()
        self.assertEqual(
            register_voiceprint.call_args.kwargs["candidate_speaker_ids"],
            ["real_user", "backup_user"],
        )


if __name__ == "__main__":
    unittest.main()