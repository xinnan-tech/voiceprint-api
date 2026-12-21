import os
import unittest
from unittest.mock import patch

import numpy as np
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
            "app.api.v1.voiceprint.audio_processor.decode_and_validate",
            return_value=(np.zeros(16000, dtype=np.float32), 16000),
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



class ParseSpeakerIdsTestCase(unittest.TestCase):
    """验证说话人ID字符串解析函数。"""

    def test_none_returns_empty_list(self) -> None:
        """None 输入应返回空列表。"""
        from app.api.v1.voiceprint import parse_speaker_ids

        self.assertEqual(parse_speaker_ids(None, allow_empty=False), [])

    def test_dedupes_and_strips(self) -> None:
        """应去空白、去重且保序。"""
        from app.api.v1.voiceprint import parse_speaker_ids

        self.assertEqual(
            parse_speaker_ids(" b , a ,b, ", allow_empty=False), ["b", "a"]
        )

    def test_blank_rejected_when_not_allowed(self) -> None:
        """allow_empty=False 时全空白输入应抛出400。"""
        from fastapi import HTTPException
        from app.api.v1.voiceprint import parse_speaker_ids

        with self.assertRaises(HTTPException) as context:
            parse_speaker_ids(" , ", allow_empty=False)
        self.assertEqual(context.exception.status_code, 400)


class VoiceprintApiExtendedTestCase(unittest.TestCase):
    """验证识别、删除与异常分支的接口行为。"""

    def setUp(self) -> None:
        """创建最小 FastAPI 应用用于接口测试。"""
        app = FastAPI()
        app.include_router(router, prefix="/voiceprint")
        app.dependency_overrides[get_authorization_token] = lambda: "test-token"
        self.client = TestClient(app)
        self.valid_decoded = (np.zeros(16000, dtype=np.float32), 16000)

    def _identify(self, top_results, threshold=0.4, top_k="3"):
        """发起识别请求的快捷方法。"""
        with patch(
            "app.api.v1.voiceprint.audio_processor.decode_and_validate",
            return_value=self.valid_decoded,
        ), patch(
            "app.api.v1.voiceprint.voiceprint_service.identify_voiceprint",
            return_value=top_results,
        ) as identify, patch(
            "app.api.v1.voiceprint.voiceprint_service.similarity_threshold",
            threshold,
        ):
            response = self.client.post(
                "/voiceprint/identify",
                data={"speaker_ids": "user_a,user_b", "top_k": top_k},
                files={"file": ("sample.wav", b"x" * 2000, "audio/wav")},
            )
        return response, identify

    def test_identify_returns_best_match_and_candidates(self) -> None:
        """识别命中时应返回最佳匹配与候选评分列表。"""
        response, identify = self._identify(
            [("user_a", 0.9), ("user_b", 0.6)]
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["speaker_id"], "user_a")
        self.assertAlmostEqual(payload["score"], 0.9, places=5)
        self.assertEqual(len(payload["candidates"]), 2)
        self.assertEqual(identify.call_args.kwargs["top_k"], 3)

    def test_identify_below_threshold_clears_speaker_id(self) -> None:
        """最高分低于阈值时 speaker_id 应为空但保留候选。"""
        response, _ = self._identify([("user_a", 0.2)])

        payload = response.json()
        self.assertEqual(payload["speaker_id"], "")
        self.assertEqual(len(payload["candidates"]), 1)

    def test_identify_no_results_returns_empty(self) -> None:
        """无候选结果时应返回空 speaker_id 与0分。"""
        response, _ = self._identify([])

        payload = response.json()
        self.assertEqual(payload["speaker_id"], "")
        self.assertEqual(payload["score"], 0.0)
        self.assertEqual(payload["candidates"], [])

    def test_identify_rejects_invalid_audio(self) -> None:
        """音频解码失败时应返回400。"""
        with patch(
            "app.api.v1.voiceprint.audio_processor.decode_and_validate",
            return_value=None,
        ):
            response = self.client.post(
                "/voiceprint/identify",
                data={"speaker_ids": "user_a"},
                files={"file": ("bad.wav", b"x" * 2000, "audio/wav")},
            )

        self.assertEqual(response.status_code, 400)

    def test_identify_rejects_blank_speaker_ids(self) -> None:
        """候选ID全空白时应返回400。"""
        response = self.client.post(
            "/voiceprint/identify",
            data={"speaker_ids": " , "},
            files={"file": ("sample.wav", b"x" * 2000, "audio/wav")},
        )

        self.assertEqual(response.status_code, 400)

    def test_identify_rejects_zero_top_k(self) -> None:
        """top_k 小于1时应被参数校验拒绝（422）。"""
        response = self.client.post(
            "/voiceprint/identify",
            data={"speaker_ids": "user_a", "top_k": "0"},
            files={"file": ("sample.wav", b"x" * 2000, "audio/wav")},
        )

        self.assertEqual(response.status_code, 422)

    def test_identify_service_error_returns_500(self) -> None:
        """服务层异常时应返回500。"""
        with patch(
            "app.api.v1.voiceprint.audio_processor.decode_and_validate",
            return_value=self.valid_decoded,
        ), patch(
            "app.api.v1.voiceprint.voiceprint_service.identify_voiceprint",
            side_effect=RuntimeError("boom"),
        ):
            response = self.client.post(
                "/voiceprint/identify",
                data={"speaker_ids": "user_a"},
                files={"file": ("sample.wav", b"x" * 2000, "audio/wav")},
            )

        self.assertEqual(response.status_code, 500)

    def test_register_rejects_invalid_audio(self) -> None:
        """注册时音频解码失败应返回400。"""
        with patch(
            "app.api.v1.voiceprint.audio_processor.decode_and_validate",
            return_value=None,
        ):
            response = self.client.post(
                "/voiceprint/register",
                data={"speaker_id": "temp_user"},
                files={"file": ("bad.wav", b"x" * 2000, "audio/wav")},
            )

        self.assertEqual(response.status_code, 400)

    def test_register_failure_returns_500(self) -> None:
        """服务层注册失败应返回500。"""
        with patch(
            "app.api.v1.voiceprint.audio_processor.decode_and_validate",
            return_value=self.valid_decoded,
        ), patch(
            "app.api.v1.voiceprint.voiceprint_service.register_voiceprint",
            return_value=VoiceprintRegisterResult(success=False),
        ):
            response = self.client.post(
                "/voiceprint/register",
                data={"speaker_id": "temp_user"},
                files={"file": ("sample.wav", b"x" * 2000, "audio/wav")},
            )

        self.assertEqual(response.status_code, 500)

    def test_register_accepts_legacy_existed_speaker_ids(self) -> None:
        """未提供 candidate_speaker_ids 时应回退 existed_speaker_ids。"""
        with patch(
            "app.api.v1.voiceprint.audio_processor.decode_and_validate",
            return_value=self.valid_decoded,
        ), patch(
            "app.api.v1.voiceprint.voiceprint_service.register_voiceprint",
            return_value=VoiceprintRegisterResult(success=True),
        ) as register:
            response = self.client.post(
                "/voiceprint/speakers",
                data={
                    "speaker_id": "temp_user",
                    "existed_speaker_ids": "real_user,backup_user",
                },
                files={"file": ("sample.wav", b"x" * 2000, "audio/wav")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            register.call_args.kwargs["candidate_speaker_ids"],
            ["real_user", "backup_user"],
        )

    def test_get_voiceprint_missing_returns_404(self) -> None:
        """说话人不存在时详情接口应返回404。"""
        with patch(
            "app.api.v1.voiceprint.voiceprint_service.get_voiceprint",
            return_value=None,
        ):
            response = self.client.get("/voiceprint/speakers/ghost")

        self.assertEqual(response.status_code, 404)

    def test_get_audio_missing_returns_404(self) -> None:
        """音频不存在时应返回404。"""
        with patch(
            "app.api.v1.voiceprint.voiceprint_service.get_voice_data",
            return_value=None,
        ):
            response = self.client.get("/voiceprint/speakers/ghost/audio")

        self.assertEqual(response.status_code, 404)

    def test_delete_voiceprint_success_and_missing(self) -> None:
        """删除存在记录返回成功，不存在返回404。"""
        with patch(
            "app.api.v1.voiceprint.voiceprint_service.delete_voiceprint",
            return_value=True,
        ):
            ok_response = self.client.delete("/voiceprint/speakers/user_a")
        with patch(
            "app.api.v1.voiceprint.voiceprint_service.delete_voiceprint",
            return_value=False,
        ):
            missing_response = self.client.delete("/voiceprint/speakers/ghost")

        self.assertEqual(ok_response.status_code, 200)
        self.assertTrue(ok_response.json()["success"])
        self.assertEqual(missing_response.status_code, 404)

    def test_list_speakers_empty_returns_zero_total(self) -> None:
        """总数为0时列表接口应返回空数据且不再查询列表。"""
        with patch(
            "app.api.v1.voiceprint.voiceprint_service.get_voiceprint_count",
            return_value=0,
        ), patch(
            "app.api.v1.voiceprint.voiceprint_service.get_voiceprint_list"
        ) as get_list:
            response = self.client.get("/voiceprint/speakers")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["total"], 0)
        self.assertEqual(response.json()["data"], [])
        get_list.assert_not_called()

    def test_list_speakers_service_error_returns_500(self) -> None:
        """列表查询异常时应返回500。"""
        with patch(
            "app.api.v1.voiceprint.voiceprint_service.get_voiceprint_count",
            side_effect=RuntimeError("db down"),
        ):
            response = self.client.get("/voiceprint/speakers")

        self.assertEqual(response.status_code, 500)


class VoiceprintApiErrorBranchTestCase(unittest.TestCase):
    """验证详情、音频与删除接口的服务异常分支。"""

    def setUp(self) -> None:
        """创建最小 FastAPI 应用。"""
        app = FastAPI()
        app.include_router(router, prefix="/voiceprint")
        app.dependency_overrides[get_authorization_token] = lambda: "test-token"
        self.client = TestClient(app)

    def test_get_voiceprint_service_error_returns_500(self) -> None:
        """详情查询异常应返回500。"""
        with patch(
            "app.api.v1.voiceprint.voiceprint_service.get_voiceprint",
            side_effect=RuntimeError("db down"),
        ):
            response = self.client.get("/voiceprint/speakers/user_a")
        self.assertEqual(response.status_code, 500)

    def test_get_audio_service_error_returns_500(self) -> None:
        """音频查询异常应返回500。"""
        with patch(
            "app.api.v1.voiceprint.voiceprint_service.get_voice_data",
            side_effect=RuntimeError("db down"),
        ):
            response = self.client.get("/voiceprint/speakers/user_a/audio")
        self.assertEqual(response.status_code, 500)

    def test_delete_service_error_returns_500(self) -> None:
        """删除异常应返回500。"""
        with patch(
            "app.api.v1.voiceprint.voiceprint_service.delete_voiceprint",
            side_effect=RuntimeError("db down"),
        ):
            response = self.client.delete("/voiceprint/speakers/user_a")
        self.assertEqual(response.status_code, 500)

    def test_register_unexpected_error_returns_500(self) -> None:
        """注册链路未知异常应返回500。"""
        with patch(
            "app.api.v1.voiceprint.audio_processor.decode_and_validate",
            side_effect=RuntimeError("decode boom"),
        ):
            response = self.client.post(
                "/voiceprint/register",
                data={"speaker_id": "temp_user"},
                files={"file": ("sample.wav", b"x" * 2000, "audio/wav")},
            )
        self.assertEqual(response.status_code, 500)


if __name__ == "__main__":
    unittest.main()