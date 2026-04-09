import os
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

os.environ["VOICEPRINT_SKIP_MODEL_INIT"] = "1"

from app.api.v1.console import router
from app.services.voiceprint_service import SpeakerRead, VoiceprintRegisterResult


class ConsoleApiTestCase(unittest.TestCase):
    """验证控制台专用接口。"""

    def setUp(self) -> None:
        app = FastAPI()
        app.include_router(router, prefix="/voiceprint")
        self.client = TestClient(app)

    def test_list_console_speakers_returns_items(self) -> None:
        """控制台列表接口应返回 SpeakerRead 数据。"""
        with patch(
            "app.api.v1.console.voiceprint_service.get_voiceprint_count",
            return_value=1,
        ), patch(
            "app.api.v1.console.voiceprint_service.get_voiceprint_list",
            return_value=[
                SpeakerRead(
                    speaker_id="temp_user",
                    is_temp=True,
                    real_speaker_id="real_user",
                )
            ],
        ):
            response = self.client.get("/voiceprint/console/speakers?speaker_id=temp_user")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"][0]["speaker_id"], "temp_user")

    def test_get_console_speaker_audio_returns_wav_stream(self) -> None:
        """控制台音频接口应返回可播放的 wav 数据。"""
        with patch(
            "app.api.v1.console.voiceprint_service.get_voice_data",
            return_value=b"wav-bytes",
        ), patch(
            "app.api.v1.console.voiceprint_service.touch_voiceprints",
            return_value=1,
        ):
            response = self.client.get("/voiceprint/console/speakers/temp_user/audio")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"wav-bytes")
        self.assertEqual(response.headers["content-type"], "audio/wav")

    def test_save_console_speaker_accepts_candidate_speaker_ids(self) -> None:
        """控制台保存接口应兼容 candidate_speaker_ids。"""
        with patch(
            "app.api.v1.console.audio_processor.validate_audio_file",
            return_value=True,
        ), patch(
            "app.api.v1.console.voiceprint_service.register_voiceprint",
            return_value=VoiceprintRegisterResult(
                success=True,
                real_speaker_id="real_user",
            ),
        ) as register_voiceprint:
            response = self.client.post(
                "/voiceprint/console/speakers",
                data={
                    "speaker_id": "temp_user",
                    "candidate_speaker_ids": "real_user,backup_user",
                    "is_temp": "true",
                },
                files={"file": ("sample.wav", b"x" * 2000, "audio/wav")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["real_speaker_id"], "real_user")
        self.assertEqual(
            register_voiceprint.call_args.kwargs["candidate_speaker_ids"],
            ["real_user", "backup_user"],
        )

    def test_identify_console_speaker_returns_candidates(self) -> None:
        """控制台识别接口应返回 candidates。"""
        with patch(
            "app.api.v1.console.audio_processor.validate_audio_file",
            return_value=True,
        ), patch(
            "app.api.v1.console.voiceprint_service.identify_voiceprint",
            return_value=[("user_a", 0.91), ("user_b", 0.73)],
        ), patch(
            "app.api.v1.console.voiceprint_service.similarity_threshold",
            0.4,
        ):
            response = self.client.post(
                "/voiceprint/console/identify",
                data={"speaker_ids": "user_a,user_b", "top_k": "2"},
                files={"file": ("sample.wav", b"x" * 2000, "audio/wav")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["speaker_id"], "user_a")
        self.assertEqual(len(response.json()["candidates"]), 2)


if __name__ == "__main__":
    unittest.main()