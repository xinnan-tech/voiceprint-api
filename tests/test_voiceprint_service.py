import os
import unittest
from unittest.mock import patch

import numpy as np

os.environ["VOICEPRINT_SKIP_MODEL_INIT"] = "1"

from app.services.voiceprint_service import VoiceprintService


class VoiceprintServiceTestCase(unittest.TestCase):
    """验证声纹服务层新增的数据结构实现。"""

    def setUp(self) -> None:
        """创建跳过模型初始化的服务实例。"""
        self.service = VoiceprintService(initialize_pipeline=False)
        self.service.sample_similarity_threshold = 0.8
        self.service.similarity_threshold = 0.2

    def test_register_voiceprint_sets_real_speaker_id_when_candidate_matches(self) -> None:
        """注册时命中候选正式声纹后应写入 real_speaker_id。"""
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
            return_value={"real_user": embedding},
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
        )

    def test_register_voiceprint_keeps_real_speaker_id_empty_when_no_candidate_matches(self) -> None:
        """注册未命中候选正式声纹时不应写入 real_speaker_id。"""
        embedding = np.array([1.0, 0.0], dtype=np.float32)
        candidate_embedding = np.array([0.0, 1.0], dtype=np.float32)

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
            return_value={"real_user": candidate_embedding},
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
            return_value={"real_user": embedding},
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


if __name__ == "__main__":
    unittest.main()