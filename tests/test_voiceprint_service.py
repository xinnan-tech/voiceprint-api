import os
import unittest
import base64
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

os.environ["VOICEPRINT_SKIP_MODEL_INIT"] = "1"

from app.services.voiceprint_service import VoiceprintService
from app.utils.time_utils import current_timezone_now


class VoiceprintServiceTestCase(unittest.TestCase):
    """验证声纹服务层新增的数据结构实现。"""

    def setUp(self) -> None:
        """创建跳过模型初始化的服务实例。"""
        self.service = VoiceprintService(initialize_pipeline=False)
        self.service.sample_similarity_threshold = 0.6
        self.service.similarity_threshold = 0.4
        self.service.temp_voiceprint_retention_days = 10

    def test_register_voiceprint_sets_real_speaker_id_when_candidate_matches(self) -> None:
        """注册时命中候选正式声纹后应写入 real_speaker_id。"""
        embedding = np.array([1.0, 0.0], dtype=np.float32)

        with patch(
            "app.services.voiceprint_service.audio_processor.ensure_16k_wav",
            return_value="sample.wav",
        ), patch(
            "app.services.voiceprint_service.Path.read_bytes",
            return_value=b"normalized-audio",
        ), patch(
            "app.services.voiceprint_service.audio_processor.cleanup_temp_file"
        ), patch.object(
            self.service,
            "extract_voiceprint",
            return_value=embedding,
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            return_value=({"real_user": embedding}, {}),
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.save_voiceprint",
            return_value=True,
        ) as save_voiceprint:
            result = self.service.register_voiceprint(
                "temp_user",
                b"x" * 2000,
                is_temp=True,
                candidate_speaker_ids=["real_user"],
            )

        self.assertTrue(result.success)
        self.assertEqual(result.real_speaker_id, "real_user")
        save_voiceprint.assert_called_once_with(
            "temp_user",
            embedding,
            is_temp=True,
            real_speaker_id="real_user",
            audio_bytes=b"normalized-audio",
        )

    def test_register_voiceprint_keeps_real_speaker_id_empty_when_no_candidate_matches(self) -> None:
        """注册未命中候选正式声纹时不应写入 real_speaker_id。"""
        embedding = np.array([1.0, 0.0], dtype=np.float32)
        candidate_embedding = np.array([0.0, 1.0], dtype=np.float32)

        with patch(
            "app.services.voiceprint_service.audio_processor.ensure_16k_wav",
            return_value="sample.wav",
        ), patch(
            "app.services.voiceprint_service.Path.read_bytes",
            return_value=b"normalized-audio",
        ), patch(
            "app.services.voiceprint_service.audio_processor.cleanup_temp_file"
        ), patch.object(
            self.service,
            "extract_voiceprint",
            return_value=embedding,
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            return_value=({"real_user": candidate_embedding}, {}),
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.save_voiceprint",
            return_value=True,
        ) as save_voiceprint:
            result = self.service.register_voiceprint(
                "temp_user",
                b"x" * 2000,
                is_temp=False,
                candidate_speaker_ids=["real_user"],
            )

        self.assertTrue(result.success)
        self.assertIsNone(result.real_speaker_id)
        save_voiceprint.assert_called_once_with(
            "temp_user",
            embedding,
            is_temp=False,
            real_speaker_id=None,
            audio_bytes=b"normalized-audio",
        )

    def test_register_voiceprint_resolves_multi_level_real_speaker_id(self) -> None:
        """注册命中多级 real_speaker_id 时应返回顶层说话人ID。"""
        embedding = np.array([1.0, 0.0], dtype=np.float32)

        with patch(
            "app.services.voiceprint_service.audio_processor.ensure_16k_wav",
            return_value="sample.wav",
        ), patch(
            "app.services.voiceprint_service.Path.read_bytes",
            return_value=b"normalized-audio",
        ), patch(
            "app.services.voiceprint_service.audio_processor.cleanup_temp_file"
        ), patch.object(
            self.service,
            "extract_voiceprint",
            return_value=embedding,
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            side_effect=[
                ({"temp_alias": embedding}, {"temp_alias": "middle_user"}),
                ({"middle_user": embedding}, {"middle_user": "root_user"}),
                ({"root_user": embedding}, {}),
            ],
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.save_voiceprint",
            return_value=True,
        ) as save_voiceprint:
            result = self.service.register_voiceprint(
                "temp_user",
                b"x" * 2000,
                is_temp=True,
                candidate_speaker_ids=["temp_alias"],
            )

        self.assertTrue(result.success)
        self.assertEqual(result.real_speaker_id, "root_user")
        save_voiceprint.assert_called_once_with(
            "temp_user",
            embedding,
            is_temp=True,
            real_speaker_id="root_user",
            audio_bytes=b"normalized-audio",
        )

    def test_build_voice_data_uri_keeps_data_uri_text(self) -> None:
        """Data URI 字符串应直接返回。"""
        data_uri = "data:audio/wav;base64,UklGRi4uLg=="
        self.assertEqual(self.service._build_voice_data_uri(data_uri), data_uri)

    def test_build_voice_data_uri_keeps_data_uri_bytes_text(self) -> None:
        """Data URI 文本字节应避免二次编码。"""
        data_uri_bytes = b"data:audio/wav;base64,UklGRi4uLg=="
        self.assertEqual(
            self.service._build_voice_data_uri(data_uri_bytes),
            "data:audio/wav;base64,UklGRi4uLg==",
        )

    def test_build_voice_data_uri_wraps_base64_text(self) -> None:
        """纯 base64 文本应补齐 Data URI 前缀。"""
        self.assertEqual(
            self.service._build_voice_data_uri("UklGRi4uLg=="),
            "data:audio/wav;base64,UklGRi4uLg==",
        )


    def test_identify_voiceprint_updates_last_used_time_for_top_candidates(self) -> None:
        """识别命中候选后应刷新 last_used_at。"""
        embedding = np.array([1.0, 0.0], dtype=np.float32)

        with patch(
            "app.services.voiceprint_service.audio_processor.ensure_16k_wav",
            return_value="sample.wav",
        ), patch(
            "app.services.voiceprint_service.audio_processor.cleanup_temp_file"
        ), patch.object(
            self.service,
            "extract_voiceprint",
            return_value=embedding,
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            return_value=({"real_user": embedding}, {}),
        ), patch.object(
            self.service,
            "touch_voiceprints",
        ) as touch_voiceprints:
            result = self.service.identify_voiceprint(
                ["real_user"],
                b"x" * 2000,
                top_k=3,
            )

        self.assertEqual(result, [("real_user", 1.0)])
        touch_voiceprints.assert_called_once_with(["real_user"])

    def test_identify_voiceprint_resolves_multi_level_real_speaker_id(self) -> None:
        """识别时应将多级 real_speaker_id 聚合到顶层说话人ID。"""
        embedding = np.array([1.0, 0.0], dtype=np.float32)
        lower_score_embedding = np.array([0.8, 0.2], dtype=np.float32)

        with patch(
            "app.services.voiceprint_service.audio_processor.ensure_16k_wav",
            return_value="sample.wav",
        ), patch(
            "app.services.voiceprint_service.audio_processor.cleanup_temp_file"
        ), patch.object(
            self.service,
            "extract_voiceprint",
            return_value=embedding,
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            side_effect=[
                (
                    {"temp_alias": embedding, "root_user": lower_score_embedding},
                    {"temp_alias": "middle_user"},
                ),
                ({"middle_user": embedding}, {"middle_user": "root_user"}),
                ({"root_user": embedding}, {}),
                ({"root_user": embedding}, {}),
            ],
        ), patch.object(
            self.service,
            "touch_voiceprints",
        ) as touch_voiceprints:
            result = self.service.identify_voiceprint(
                ["temp_alias", "root_user"],
                b"x" * 2000,
                top_k=3,
            )

        self.assertEqual(result, [("root_user", 1.0)])
        touch_voiceprints.assert_called_once_with(["root_user"])

    def test_resolve_root_speaker_id_stops_when_backtrack_count_exceeds_limit(self) -> None:
        """回溯次数超过上限时应停止继续向上查找。"""
        embedding = np.array([1.0, 0.0], dtype=np.float32)

        with patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            side_effect=[
                ({"level_1": embedding}, {"level_1": "level_2"}),
                ({"level_2": embedding}, {"level_2": "level_3"}),
            ],
        ):
            result = self.service._resolve_root_speaker_id(
                "level_0",
                {"level_0": "level_1"},
                max_backtrack_count=2,
            )

        self.assertEqual(result, "level_2")

    def test_cleanup_expired_temp_voiceprints_deletes_records_before_retention_window(self) -> None:
        """清理任务应删除超过保留期的临时声纹。"""
        fixed_now = current_timezone_now()
        expected_expire_before = fixed_now - timedelta(days=10)

        with patch(
            "app.services.voiceprint_service.current_timezone_now",
            return_value=fixed_now,
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.delete_expired_temp_voiceprints",
            return_value=3,
        ) as delete_expired_temp_voiceprints:
            deleted_count = self.service.cleanup_expired_temp_voiceprints()

        self.assertEqual(deleted_count, 3)
        delete_expired_temp_voiceprints.assert_called_once_with(
            expected_expire_before
        )

    def test_get_voiceprint_list_returns_speaker_read_items(self) -> None:
        """获取说话人列表时应返回 SpeakerRead 结构。"""
        speaker_record = SimpleNamespace(
            speaker_id="temp_user",
            is_temp=True,
            real_speaker_id="real_user",
            voice_data=b"payload",
        )

        with patch(
            "app.services.voiceprint_service.voiceprint_db.list_speaker_records",
            return_value=[speaker_record],
        ) as list_speaker_records:
            speaker_list = self.service.get_voiceprint_list(["temp_user"], 5, 10)

        self.assertEqual(len(speaker_list), 1)
        self.assertEqual(speaker_list[0].speaker_id, "temp_user")
        self.assertTrue(speaker_list[0].is_temp)
        self.assertEqual(speaker_list[0].real_speaker_id, "real_user")
        self.assertNotIn("voice_data", speaker_list[0].model_dump())
        list_speaker_records.assert_called_once_with(["temp_user"], 5, 10)

    def test_get_voiceprint_returns_none_when_record_missing(self) -> None:
        """未命中说话人时应返回 None。"""
        with patch(
            "app.services.voiceprint_service.voiceprint_db.get_speaker_record",
            return_value=None,
        ) as get_speaker_record:
            speaker = self.service.get_voiceprint("missing_user")

        self.assertIsNone(speaker)
        get_speaker_record.assert_called_once_with("missing_user")

    def test_get_voiceprint_returns_speaker_read(self) -> None:
        """获取单个说话人时应返回 SpeakerRead。"""
        speaker_record = SimpleNamespace(
            speaker_id="real_user",
            is_temp=False,
            real_speaker_id=None,
            voice_data=b"payload",
        )

        with patch(
            "app.services.voiceprint_service.voiceprint_db.get_speaker_record",
            return_value=speaker_record,
        ) as get_speaker_record:
            speaker = self.service.get_voiceprint("real_user")

        self.assertIsNotNone(speaker)
        assert speaker is not None
        self.assertEqual(speaker.speaker_id, "real_user")
        self.assertFalse(speaker.is_temp)
        self.assertIsNone(speaker.real_speaker_id)
        self.assertNotIn("voice_data", speaker.model_dump())
        get_speaker_record.assert_called_once_with("real_user")


if __name__ == "__main__":
    unittest.main()