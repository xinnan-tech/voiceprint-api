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

    def test_get_console_speaker_detail_includes_voice_data_uri(self) -> None:
        """控制台详情接口应返回可播放的 voice_data Data URI。"""
        with patch(
            "app.api.v1.console.voiceprint_service.get_voiceprint",
            return_value=SpeakerRead(
                speaker_id="temp_user",
                is_temp=True,
                real_speaker_id="real_user",
            ),
        ), patch(
            "app.api.v1.console.voiceprint_service.get_voice_data",
            return_value=b"wav-bytes",
        ), patch(
            "app.api.v1.console.voiceprint_service.touch_voiceprints",
            return_value=1,
        ):
            response = self.client.get("/voiceprint/console/speakers/temp_user")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["speaker_id"], "temp_user")
        self.assertTrue(payload["voice_data"].startswith("data:audio/wav;base64,"))

    def test_delete_console_speaker_returns_success(self) -> None:
        """控制台删除接口应返回成功标记。"""
        with patch(
            "app.api.v1.console.voiceprint_service.delete_voiceprint",
            return_value=True,
        ):
            response = self.client.delete("/voiceprint/console/speakers/temp_user")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["success"])

    def test_delete_console_speaker_returns_404_when_missing(self) -> None:
        """删除不存在的说话人应返回 404。"""
        with patch(
            "app.api.v1.console.voiceprint_service.delete_voiceprint",
            return_value=False,
        ):
            response = self.client.delete("/voiceprint/console/speakers/missing_user")

        self.assertEqual(response.status_code, 404)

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



class ConsoleApiExtendedTestCase(unittest.TestCase):
    """验证控制台识别、异常与参数边界分支。"""

    def setUp(self) -> None:
        """创建最小 FastAPI 应用。"""
        app = FastAPI()
        app.include_router(router, prefix="/voiceprint")
        self.client = TestClient(app)

    def test_identify_returns_best_match(self) -> None:
        """控制台识别命中时应返回最佳匹配与候选。"""
        with patch(
            "app.api.v1.console.audio_processor.validate_audio_file",
            return_value=True,
        ), patch(
            "app.api.v1.console.voiceprint_service.identify_voiceprint",
            return_value=[("user_a", 0.9), ("user_b", 0.5)],
        ), patch(
            "app.api.v1.console.voiceprint_service.similarity_threshold", 0.4
        ):
            response = self.client.post(
                "/voiceprint/console/identify",
                data={"speaker_ids": "user_a,user_b"},
                files={"file": ("sample.wav", b"x" * 2000, "audio/wav")},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["speaker_id"], "user_a")
        self.assertEqual(len(payload["candidates"]), 2)

    def test_identify_no_results_returns_empty(self) -> None:
        """无候选结果时应返回空 speaker_id。"""
        with patch(
            "app.api.v1.console.audio_processor.validate_audio_file",
            return_value=True,
        ), patch(
            "app.api.v1.console.voiceprint_service.identify_voiceprint",
            return_value=[],
        ):
            response = self.client.post(
                "/voiceprint/console/identify",
                data={"speaker_ids": "user_a"},
                files={"file": ("sample.wav", b"x" * 2000, "audio/wav")},
            )

        payload = response.json()
        self.assertEqual(payload["speaker_id"], "")
        self.assertEqual(payload["score"], 0.0)

    def test_identify_rejects_invalid_audio(self) -> None:
        """音频校验失败应返回400。"""
        with patch(
            "app.api.v1.console.audio_processor.validate_audio_file",
            return_value=False,
        ):
            response = self.client.post(
                "/voiceprint/console/identify",
                data={"speaker_ids": "user_a"},
                files={"file": ("bad.wav", b"x" * 2000, "audio/wav")},
            )

        self.assertEqual(response.status_code, 400)

    def test_identify_rejects_blank_speaker_ids(self) -> None:
        """候选ID全空白应返回400。"""
        response = self.client.post(
            "/voiceprint/console/identify",
            data={"speaker_ids": " , "},
            files={"file": ("sample.wav", b"x" * 2000, "audio/wav")},
        )

        self.assertEqual(response.status_code, 400)

    def test_save_rejects_invalid_audio(self) -> None:
        """保存时音频校验失败应返回400。"""
        with patch(
            "app.api.v1.console.audio_processor.validate_audio_file",
            return_value=False,
        ):
            response = self.client.post(
                "/voiceprint/console/speakers",
                data={"speaker_id": "temp_user"},
                files={"file": ("bad.wav", b"x" * 2000, "audio/wav")},
            )

        self.assertEqual(response.status_code, 400)

    def test_save_accepts_legacy_existed_speaker_ids(self) -> None:
        """保存接口应兼容 existed_speaker_ids 旧字段。"""
        with patch(
            "app.api.v1.console.audio_processor.validate_audio_file",
            return_value=True,
        ), patch(
            "app.api.v1.console.voiceprint_service.register_voiceprint",
            return_value=VoiceprintRegisterResult(success=True),
        ) as register:
            response = self.client.post(
                "/voiceprint/console/speakers",
                data={
                    "speaker_id": "temp_user",
                    "existed_speaker_ids": "real_user",
                },
                files={"file": ("sample.wav", b"x" * 2000, "audio/wav")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            register.call_args.kwargs["candidate_speaker_ids"], ["real_user"]
        )

    def test_get_speaker_missing_returns_404(self) -> None:
        """详情接口说话人不存在应返回404。"""
        with patch(
            "app.api.v1.console.voiceprint_service.get_voiceprint",
            return_value=None,
        ):
            response = self.client.get("/voiceprint/console/speakers/ghost")

        self.assertEqual(response.status_code, 404)

    def test_get_audio_missing_returns_404(self) -> None:
        """音频接口说话人不存在应返回404。"""
        with patch(
            "app.api.v1.console.voiceprint_service.get_voice_data",
            return_value=None,
        ):
            response = self.client.get(
                "/voiceprint/console/speakers/ghost/audio"
            )

        self.assertEqual(response.status_code, 404)

    def test_delete_missing_returns_404(self) -> None:
        """删除不存在的说话人应返回404。"""
        with patch(
            "app.api.v1.console.voiceprint_service.delete_voiceprint",
            return_value=False,
        ):
            response = self.client.delete(
                "/voiceprint/console/speakers/ghost"
            )

        self.assertEqual(response.status_code, 404)

    def test_list_rejects_invalid_pagination(self) -> None:
        """非法分页参数应被校验拒绝（422）。"""
        offset_response = self.client.get(
            "/voiceprint/console/speakers?offset=-1"
        )
        limit_response = self.client.get(
            "/voiceprint/console/speakers?limit=501"
        )

        self.assertEqual(offset_response.status_code, 422)
        self.assertEqual(limit_response.status_code, 422)

    def test_list_empty_returns_zero_total(self) -> None:
        """总数为0时应返回空数据。"""
        with patch(
            "app.api.v1.console.voiceprint_service.get_voiceprint_count",
            return_value=0,
        ), patch(
            "app.api.v1.console.voiceprint_service.get_voiceprint_list"
        ) as get_list:
            response = self.client.get("/voiceprint/console/speakers")

        self.assertEqual(response.json()["total"], 0)
        get_list.assert_not_called()


class ConsoleApiErrorBranchTestCase(unittest.TestCase):
    """验证控制台接口的 OSError/ValueError 异常分支。"""

    def setUp(self) -> None:
        """创建最小 FastAPI 应用。"""
        app = FastAPI()
        app.include_router(router, prefix="/voiceprint")
        self.client = TestClient(app)

    def test_list_os_error_returns_500(self) -> None:
        """列表查询 OSError 应返回500。"""
        with patch(
            "app.api.v1.console.voiceprint_service.get_voiceprint_count",
            side_effect=OSError("io error"),
        ):
            response = self.client.get("/voiceprint/console/speakers")
        self.assertEqual(response.status_code, 500)

    def test_detail_value_error_returns_500(self) -> None:
        """详情查询 ValueError 应返回500。"""
        with patch(
            "app.api.v1.console.voiceprint_service.get_voiceprint",
            side_effect=ValueError("bad value"),
        ):
            response = self.client.get("/voiceprint/console/speakers/user_a")
        self.assertEqual(response.status_code, 500)

    def test_audio_os_error_returns_500(self) -> None:
        """音频查询 OSError 应返回500。"""
        with patch(
            "app.api.v1.console.voiceprint_service.get_voice_data",
            side_effect=OSError("io error"),
        ):
            response = self.client.get(
                "/voiceprint/console/speakers/user_a/audio"
            )
        self.assertEqual(response.status_code, 500)

    def test_save_failure_returns_500(self) -> None:
        """服务层注册失败应返回500。"""
        with patch(
            "app.api.v1.console.audio_processor.validate_audio_file",
            return_value=True,
        ), patch(
            "app.api.v1.console.voiceprint_service.register_voiceprint",
            return_value=VoiceprintRegisterResult(success=False),
        ):
            response = self.client.post(
                "/voiceprint/console/speakers",
                data={"speaker_id": "temp_user"},
                files={"file": ("sample.wav", b"x" * 2000, "audio/wav")},
            )
        self.assertEqual(response.status_code, 500)

    def test_save_value_error_returns_500(self) -> None:
        """保存链路 ValueError 应返回500。"""
        with patch(
            "app.api.v1.console.audio_processor.validate_audio_file",
            side_effect=ValueError("bad audio"),
        ):
            response = self.client.post(
                "/voiceprint/console/speakers",
                data={"speaker_id": "temp_user"},
                files={"file": ("sample.wav", b"x" * 2000, "audio/wav")},
            )
        self.assertEqual(response.status_code, 500)

    def test_identify_os_error_returns_500(self) -> None:
        """识别链路 OSError 应返回500。"""
        with patch(
            "app.api.v1.console.audio_processor.validate_audio_file",
            return_value=True,
        ), patch(
            "app.api.v1.console.voiceprint_service.identify_voiceprint",
            side_effect=OSError("io error"),
        ):
            response = self.client.post(
                "/voiceprint/console/identify",
                data={"speaker_ids": "user_a"},
                files={"file": ("sample.wav", b"x" * 2000, "audio/wav")},
            )
        self.assertEqual(response.status_code, 500)

    def test_delete_os_error_returns_500(self) -> None:
        """删除链路 OSError 应返回500。"""
        with patch(
            "app.api.v1.console.voiceprint_service.delete_voiceprint",
            side_effect=OSError("io error"),
        ):
            response = self.client.delete(
                "/voiceprint/console/speakers/user_a"
            )
        self.assertEqual(response.status_code, 500)


class ConsoleIdentifyThresholdTestCase(unittest.TestCase):
    """验证控制台识别最佳匹配低于阈值时的置空逻辑。"""

    def setUp(self) -> None:
        """构造挂载控制台路由的测试客户端。"""
        app = FastAPI()
        app.include_router(router, prefix="/voiceprint")
        self.client = TestClient(app)

    def test_identify_below_threshold_clears_speaker_id(self) -> None:
        """最佳匹配低于阈值时应返回空 speaker_id 但保留候选分数。"""
        with patch(
            "app.api.v1.console.audio_processor.validate_audio_file",
            return_value=True,
        ), patch(
            "app.api.v1.console.voiceprint_service.identify_voiceprint",
            return_value=[("user_a", 0.3)],
        ), patch(
            "app.api.v1.console.voiceprint_service.similarity_threshold", 0.4
        ):
            response = self.client.post(
                "/voiceprint/console/identify",
                data={"speaker_ids": "user_a"},
                files={"file": ("sample.wav", b"x" * 2000, "audio/wav")},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["speaker_id"], "")
        self.assertAlmostEqual(payload["score"], 0.3, places=5)
        self.assertEqual(payload["candidates"][0]["speaker_id"], "user_a")


if __name__ == "__main__":
    unittest.main()