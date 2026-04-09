import os
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

os.environ["VOICEPRINT_SKIP_MODEL_INIT"] = "1"

from app.api.dependencies import get_authorization_token
from app.api.v1.voiceprint import router
from app.services.voiceprint_service import SpeakerRead, VoiceprintRegisterResult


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

    def test_list_speakers_returns_speaker_read_items(self) -> None:
        """列表接口应返回 SpeakerRead 数组。"""
        with patch(
            "app.api.v1.voiceprint.voiceprint_service.get_voiceprint_count",
            return_value=1,
        ), patch(
            "app.api.v1.voiceprint.voiceprint_service.get_voiceprint_list",
            return_value=[
                SpeakerRead(
                    speaker_id="temp_user",
                    is_temp=True,
                    real_speaker_id="real_user",
                )
            ],
        ) as get_voiceprint_list:
            response = self.client.get("/voiceprint/speakers?speaker_id=temp_user")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["total"], 1)
        self.assertEqual(response.json()["data"][0]["speaker_id"], "temp_user")
        self.assertTrue(response.json()["data"][0]["is_temp"])
        self.assertEqual(response.json()["data"][0]["real_speaker_id"], "real_user")
        self.assertNotIn("voice_data", response.json()["data"][0])
        get_voiceprint_list.assert_called_once_with(["temp_user"], 0, 100)

    def test_get_voiceprint_returns_speaker_read_item(self) -> None:
        """详情接口应返回 SpeakerRead 结构。"""
        with patch(
            "app.api.v1.voiceprint.voiceprint_service.get_voiceprint",
            return_value=SpeakerRead(
                speaker_id="temp_user",
                is_temp=True,
                real_speaker_id="real_user",
            ),
        ) as get_voiceprint, patch(
            "app.api.v1.voiceprint.voiceprint_service.touch_voiceprints",
            return_value=1,
        ) as touch_voiceprints:
            response = self.client.get("/voiceprint/speakers/temp_user")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["speaker_id"], "temp_user")
        self.assertTrue(response.json()["is_temp"])
        self.assertEqual(response.json()["real_speaker_id"], "real_user")
        self.assertNotIn("voice_data", response.json())
        get_voiceprint.assert_called_once_with("temp_user")
        touch_voiceprints.assert_called_once_with(["temp_user"])

    def test_get_voiceprint_audio_returns_wav_stream(self) -> None:
        """音频接口应返回可播放的 wav 二进制流。"""
        with patch(
            "app.api.v1.voiceprint.voiceprint_service.get_voice_data",
            return_value=b"wav-bytes",
        ) as get_voice_data, patch(
            "app.api.v1.voiceprint.voiceprint_service.touch_voiceprints",
            return_value=1,
        ) as touch_voiceprints:
            response = self.client.get("/voiceprint/speakers/temp_user/audio")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"wav-bytes")
        self.assertEqual(response.headers["content-type"], "audio/wav")
        get_voice_data.assert_called_once_with("temp_user")
        touch_voiceprints.assert_called_once_with(["temp_user"])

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
        self.assertEqual(response.json()["message"], "声纹登记成功")
        self.assertEqual(response.json()["real_speaker_id"], "real_user")
        register_voiceprint.assert_called_once()
        self.assertEqual(
            register_voiceprint.call_args.kwargs["candidate_speaker_ids"],
            ["real_user", "backup_user"],
        )


if __name__ == "__main__":
    unittest.main()