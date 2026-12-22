import os
import unittest
import base64
from pathlib import Path
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

os.environ["VOICEPRINT_SKIP_MODEL_INIT"] = "1"

from app.services.voiceprint_service import VoiceprintService
from app.utils.audio_utils import audio_processor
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


    def test_calculate_similarities_matches_scalar_results(self) -> None:
        """批量相似度应与逐个计算结果一致。"""
        query_embedding = np.array([1.0, 0.5, -0.2], dtype=np.float32)
        candidate_embeddings = {
            "user_a": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "user_b": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "user_c": np.array([-1.0, -0.5, 0.2], dtype=np.float32),
        }

        batch_scores = self.service.calculate_similarities(
            query_embedding, candidate_embeddings
        )

        self.assertEqual(set(batch_scores), set(candidate_embeddings))
        for speaker_id, candidate_embedding in candidate_embeddings.items():
            expected_score = self.service.calculate_similarity(
                query_embedding, candidate_embedding
            )
            self.assertAlmostEqual(batch_scores[speaker_id], expected_score, places=5)

    def test_calculate_similarities_handles_zero_and_empty_vectors(self) -> None:
        """零向量与空候选集应安全返回。"""
        query_embedding = np.array([1.0, 0.0], dtype=np.float32)

        self.assertEqual(self.service.calculate_similarities(query_embedding, {}), {})

        zero_query_scores = self.service.calculate_similarities(
            np.zeros(2, dtype=np.float32),
            {"user_a": query_embedding},
        )
        self.assertEqual(zero_query_scores, {"user_a": 0.0})

        zero_candidate_scores = self.service.calculate_similarities(
            query_embedding,
            {"user_a": np.zeros(2, dtype=np.float32)},
        )
        self.assertEqual(zero_candidate_scores, {"user_a": 0.0})

    def test_calculate_similarities_falls_back_on_dim_mismatch(self) -> None:
        """候选向量维度不一致时应回退逐个计算而不抛异常。"""
        query_embedding = np.array([1.0, 0.0], dtype=np.float32)
        candidate_embeddings = {
            "user_a": np.array([1.0, 0.0], dtype=np.float32),
            "user_b": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        }

        scores = self.service.calculate_similarities(
            query_embedding, candidate_embeddings
        )

        self.assertAlmostEqual(scores["user_a"], 1.0, places=5)
        self.assertIn("user_b", scores)

    def test_register_voiceprint_passes_decoded_audio_to_processor(self) -> None:
        """注册时预解码数据应透传给音频处理器，避免重复解码。"""
        embedding = np.array([1.0, 0.0], dtype=np.float32)
        decoded_audio = (np.zeros(16000, dtype=np.float32), 16000)

        with patch(
            "app.services.voiceprint_service.audio_processor.ensure_16k_wav",
            return_value="sample.wav",
        ) as ensure_16k_wav, patch(
            "app.services.voiceprint_service.Path.read_bytes",
            return_value=b"normalized-audio",
        ), patch(
            "app.services.voiceprint_service.audio_processor.cleanup_temp_file"
        ), patch.object(
            self.service,
            "extract_voiceprint",
            return_value=embedding,
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.save_voiceprint",
            return_value=True,
        ):
            result = self.service.register_voiceprint(
                "temp_user",
                b"x" * 2000,
                is_temp=True,
                decoded_audio=decoded_audio,
            )

        self.assertTrue(result.success)
        ensure_16k_wav.assert_called_once_with(
            b"x" * 2000, decoded_audio=decoded_audio
        )

    def test_identify_voiceprint_passes_decoded_audio_to_processor(self) -> None:
        """识别时预解码数据应透传给音频处理器。"""
        embedding = np.array([1.0, 0.0], dtype=np.float32)
        decoded_audio = (np.zeros(16000, dtype=np.float32), 16000)

        with patch(
            "app.services.voiceprint_service.audio_processor.ensure_16k_wav",
            return_value="sample.wav",
        ) as ensure_16k_wav, patch(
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
        ):
            result = self.service.identify_voiceprint(
                ["real_user"],
                b"x" * 2000,
                top_k=3,
                decoded_audio=decoded_audio,
            )

        self.assertEqual(result, [("real_user", 1.0)])
        ensure_16k_wav.assert_called_once_with(
            b"x" * 2000, decoded_audio=decoded_audio
        )


class VoiceprintServiceOnnxPoolTestCase(unittest.TestCase):
    """验证服务层 ONNX 进程池接入逻辑。"""

    def setUp(self) -> None:
        """创建跳过模型初始化的服务实例。"""
        self.service = VoiceprintService(initialize_pipeline=False)

    def test_extract_uses_pool_when_available(self) -> None:
        """进程池可用时应走池提取而不触碰 ModelScope 管线。"""
        embedding = np.ones(512, dtype=np.float32)
        fake_pool = SimpleNamespace()
        fake_pool.extract_waveform = lambda waveform, sample_rate: embedding
        self.service._inference_pool = fake_pool

        with patch(
            "soundfile.read",
            return_value=(np.zeros(16000, dtype=np.float32), 16000),
        ):
            result = self.service.extract_voiceprint("sample.wav")

        np.testing.assert_array_equal(result, embedding)
        self.assertIsNone(self.service._pipeline)

    def test_extract_falls_back_to_pipeline_without_pool(self) -> None:
        """无进程池时应保持原 ModelScope 管线提取路径。"""
        embedding = np.ones(512, dtype=np.float32)
        fake_pipeline = MagicMock(return_value={"embs": [embedding]})
        self.service._pipeline = fake_pipeline

        result = self.service.extract_voiceprint("sample.wav")

        np.testing.assert_array_equal(result, embedding)
        fake_pipeline.assert_called_once_with(["sample.wav"], output_emb=True)

    def test_shutdown_releases_pool(self) -> None:
        """shutdown 应关闭并清空进程池。"""
        fake_pool = MagicMock()
        self.service._inference_pool = fake_pool

        self.service.shutdown()

        fake_pool.shutdown.assert_called_once_with(wait=True)
        self.assertIsNone(self.service._inference_pool)

    def test_init_pool_failure_falls_back_to_modelscope(self) -> None:
        """进程池初始化失败时应回退 ModelScope 管线。"""
        with patch(
            "app.services.inference_pool.VoiceprintInferencePool",
            side_effect=FileNotFoundError("模型缺失"),
        ), patch.object(
            self.service, "_configure_torch_threads"
        ), patch.object(
            self.service, "_init_pipeline"
        ) as init_pipeline, patch.object(
            self.service, "_warmup_model"
        ):
            self.service._init_inference_pool()

        self.assertEqual(self.service._inference_backend, "modelscope")
        self.assertIsNone(self.service._inference_pool)
        init_pipeline.assert_called_once()


class VoiceprintServiceInMemoryTestCase(unittest.TestCase):
    """验证识别/注册链路的免落盘波形直传路径。"""

    def setUp(self) -> None:
        """创建带假进程池的服务实例。"""
        self.service = VoiceprintService(initialize_pipeline=False)
        self.service.similarity_threshold = 0.4
        self.embedding = np.zeros(512, dtype=np.float32)
        self.embedding[0] = 1.0
        self.fake_pool = MagicMock()
        self.fake_pool.extract_waveform.return_value = self.embedding
        self.service._inference_pool = self.fake_pool

    def test_identify_uses_in_memory_waveform_without_temp_file(self) -> None:
        """识别时进程池可用应内存直传，不创建临时文件。"""
        with patch(
            "app.services.voiceprint_service.audio_processor.ensure_16k_wav"
        ) as ensure_16k_wav, patch(
            "app.services.voiceprint_service.audio_processor.cleanup_temp_file"
        ) as cleanup_temp_file, patch(
            "app.services.voiceprint_service.audio_processor.normalize_to_16k_mono",
            return_value=(np.zeros(16000, dtype=np.float32), 16000),
        ) as normalize, patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            return_value=({"real_user": self.embedding}, {}),
        ), patch.object(self.service, "touch_voiceprints"):
            result = self.service.identify_voiceprint(
                ["real_user"], b"x" * 2000, top_k=3
            )

        self.assertEqual(result, [("real_user", 1.0)])
        normalize.assert_called_once_with(b"x" * 2000, decoded_audio=None)
        self.fake_pool.extract_waveform.assert_called_once()
        ensure_16k_wav.assert_not_called()
        cleanup_temp_file.assert_not_called()

    def test_identify_passes_decoded_audio_to_normalizer(self) -> None:
        """识别时预解码数据应透传给内存归一化。"""
        decoded_audio = (np.zeros(16000, dtype=np.float32), 16000)
        with patch(
            "app.services.voiceprint_service.audio_processor.normalize_to_16k_mono",
            return_value=(np.zeros(16000, dtype=np.float32), 16000),
        ) as normalize, patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            return_value=({"real_user": self.embedding}, {}),
        ), patch.object(self.service, "touch_voiceprints"):
            result = self.service.identify_voiceprint(
                ["real_user"], b"x" * 2000, decoded_audio=decoded_audio
            )

        self.assertEqual(result, [("real_user", 1.0)])
        normalize.assert_called_once_with(b"x" * 2000, decoded_audio=decoded_audio)

    def test_identify_falls_back_to_temp_file_without_pool(self) -> None:
        """无进程池时识别应回退临时文件链路。"""
        self.service._inference_pool = None
        with patch(
            "app.services.voiceprint_service.audio_processor.ensure_16k_wav",
            return_value="sample.wav",
        ) as ensure_16k_wav, patch(
            "app.services.voiceprint_service.audio_processor.cleanup_temp_file"
        ) as cleanup_temp_file, patch.object(
            self.service, "extract_voiceprint", return_value=self.embedding
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            return_value=({"real_user": self.embedding}, {}),
        ), patch.object(self.service, "touch_voiceprints"):
            result = self.service.identify_voiceprint(["real_user"], b"x" * 2000)

        self.assertEqual(result, [("real_user", 1.0)])
        ensure_16k_wav.assert_called_once_with(b"x" * 2000, decoded_audio=None)
        cleanup_temp_file.assert_called_once_with("sample.wav")

    def test_register_uses_in_memory_waveform_and_serializes_wav(self) -> None:
        """注册时进程池可用应内存直传并在内存中序列化存储音频。"""
        waveform = (0.1 * np.sin(np.arange(16000) * 0.05)).astype(np.float32)
        with patch(
            "app.services.voiceprint_service.audio_processor.ensure_16k_wav"
        ) as ensure_16k_wav, patch(
            "app.services.voiceprint_service.audio_processor.normalize_to_16k_mono",
            return_value=(waveform, 16000),
        ) as normalize, patch(
            "app.services.voiceprint_service.voiceprint_db.save_voiceprint",
            return_value=True,
        ) as save_voiceprint:
            result = self.service.register_voiceprint(
                "temp_user", b"x" * 2000, is_temp=True
            )

        self.assertTrue(result.success)
        normalize.assert_called_once_with(b"x" * 2000, decoded_audio=None)
        self.fake_pool.extract_waveform.assert_called_once()
        ensure_16k_wav.assert_not_called()
        saved_audio_bytes = save_voiceprint.call_args.kwargs["audio_bytes"]
        self.assertTrue(saved_audio_bytes.startswith(b"RIFF"))
        import io as io_module
        import soundfile as sf

        stored_waveform, stored_rate = sf.read(
            io_module.BytesIO(saved_audio_bytes), dtype="float32"
        )
        self.assertEqual(stored_rate, 16000)
        np.testing.assert_allclose(stored_waveform, waveform, atol=1e-4)

    def test_register_falls_back_to_temp_file_without_pool(self) -> None:
        """无进程池时注册应回退临时文件链路。"""
        self.service._inference_pool = None
        with patch(
            "app.services.voiceprint_service.audio_processor.ensure_16k_wav",
            return_value="sample.wav",
        ) as ensure_16k_wav, patch(
            "app.services.voiceprint_service.Path.read_bytes",
            return_value=b"normalized-audio",
        ), patch(
            "app.services.voiceprint_service.audio_processor.cleanup_temp_file"
        ) as cleanup_temp_file, patch.object(
            self.service, "extract_voiceprint", return_value=self.embedding
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.save_voiceprint",
            return_value=True,
        ) as save_voiceprint:
            result = self.service.register_voiceprint(
                "temp_user", b"x" * 2000, is_temp=True
            )

        self.assertTrue(result.success)
        ensure_16k_wav.assert_called_once_with(b"x" * 2000, decoded_audio=None)
        cleanup_temp_file.assert_called_once_with("sample.wav")
        self.assertEqual(
            save_voiceprint.call_args.kwargs["audio_bytes"], b"normalized-audio"
        )



class VoiceprintServiceEdgeTestCase(unittest.TestCase):
    """验证服务层输入边界、分页聚合与异常分支。"""

    def setUp(self) -> None:
        """创建跳过模型初始化的服务实例。"""
        self.service = VoiceprintService(initialize_pipeline=False)
        self.service.similarity_threshold = 0.4
        self.service.sample_similarity_threshold = 0.6
        self.embedding = np.zeros(512, dtype=np.float32)
        self.embedding[0] = 1.0

    def test_register_rejects_tiny_audio(self) -> None:
        """过小的音频应直接注册失败。"""
        result = self.service.register_voiceprint("user_a", b"x" * 10)
        self.assertFalse(result.success)

    def test_identify_rejects_tiny_audio(self) -> None:
        """过小的音频识别应返回空结果。"""
        self.assertEqual(
            self.service.identify_voiceprint(["user_a"], b"x" * 10), []
        )

    def test_identify_returns_empty_when_no_candidates_in_db(self) -> None:
        """库中无候选声纹时应返回空结果。"""
        with patch.object(
            self.service,
            "_extract_voiceprint_from_audio",
            return_value=self.embedding,
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            return_value=({}, {}),
        ):
            results = self.service.identify_voiceprint(
                ["ghost"], b"x" * 2000
            )
        self.assertEqual(results, [])

    def test_identify_paginates_large_candidate_sets(self) -> None:
        """候选超过单批上限时应分页拉取并聚合。"""
        first_batch = {
            f"user_{index}": self.embedding for index in range(100)
        }
        second_batch = {"user_best": self.embedding}
        pagination_calls = []

        def fake_get_voiceprints(speaker_ids, offset=0, limit=100, **kwargs):
            """按 offset 返回分页批次；根ID回查（limit=1）返回空。"""
            if limit != 100:
                return {}, {}
            pagination_calls.append(offset)
            if offset == 0:
                return first_batch, {}
            if offset == 100:
                return second_batch, {}
            return {}, {}

        with patch.object(
            self.service,
            "_extract_voiceprint_from_audio",
            return_value=self.embedding,
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            side_effect=fake_get_voiceprints,
        ), patch.object(
            self.service, "touch_voiceprints", return_value=1
        ):
            results = self.service.identify_voiceprint(
                list(first_batch) + ["user_best"], b"x" * 2000, top_k=1
            )

        self.assertEqual(pagination_calls, [0, 100])
        self.assertEqual(len(results), 1)

    def test_identify_merges_scores_by_root_speaker(self) -> None:
        """同一真实说话人的多条临时声纹应合并取最高分。"""
        weaker = self.embedding.copy()
        weaker[0] = 0.9
        weaker[1] = 0.1
        voiceprints = {"temp_low": weaker, "temp_high": self.embedding}
        real_map = {"temp_low": "root_user", "temp_high": "root_user"}
        with patch.object(
            self.service,
            "_extract_voiceprint_from_audio",
            return_value=self.embedding,
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            return_value=(voiceprints, real_map),
        ), patch.object(self.service, "touch_voiceprints", return_value=1):
            results = self.service.identify_voiceprint(
                ["temp_low", "temp_high"], b"x" * 2000
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0], "root_user")
        self.assertAlmostEqual(results[0][1], 1.0, places=5)

    def test_identify_below_threshold_skips_touch(self) -> None:
        """全部候选低于阈值时不应刷新使用时间。"""
        orthogonal = np.zeros(512, dtype=np.float32)
        orthogonal[1] = 1.0
        with patch.object(
            self.service,
            "_extract_voiceprint_from_audio",
            return_value=self.embedding,
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            return_value=({"user_a": orthogonal}, {}),
        ), patch.object(self.service, "touch_voiceprints") as touch:
            results = self.service.identify_voiceprint(
                ["user_a"], b"x" * 2000
            )

        self.assertEqual(results, [])
        touch.assert_not_called()

    def test_calculate_similarity_returns_zero_on_error(self) -> None:
        """维度不匹配等异常时单条相似度应返回0。"""
        self.assertEqual(
            self.service.calculate_similarity(
                self.embedding, np.ones(3, dtype=np.float32)
            ),
            0.0,
        )

    def test_looks_like_base64_text_boundaries(self) -> None:
        """base64 判定应拒绝空串、非法长度与非法字符。"""
        self.assertFalse(self.service._looks_like_base64_text(""))
        self.assertFalse(self.service._looks_like_base64_text("abc"))
        self.assertFalse(self.service._looks_like_base64_text("ab!d"))
        self.assertTrue(self.service._looks_like_base64_text("YWJj"))
        self.assertTrue(self.service._looks_like_base64_text("Y W\nJj"))

    def test_build_voice_data_uri_none_and_plain_text(self) -> None:
        """空数据返回 None，普通文本应 base64 编码包装。"""
        self.assertIsNone(self.service._build_voice_data_uri(None))
        self.assertIsNone(self.service._build_voice_data_uri(b""))
        uri = self.service._build_voice_data_uri("这不是base64文本!")
        self.assertTrue(uri.startswith("data:audio/wav;base64,"))
        encoded = uri.split(",", 1)[1]
        self.assertEqual(
            base64.b64decode(encoded).decode("utf-8"), "这不是base64文本!"
        )

    def test_get_voice_data_missing_returns_none(self) -> None:
        """音频数据不存在时应返回 None。"""
        with patch(
            "app.services.voiceprint_service.voiceprint_db.get_speaker_voice_data",
            return_value=None,
        ):
            self.assertIsNone(self.service.get_voice_data("ghost"))

    def test_get_voiceprint_count_propagates_db_error(self) -> None:
        """计数查询异常应向上传播。"""
        with patch(
            "app.services.voiceprint_service.voiceprint_db.count_voiceprints",
            side_effect=RuntimeError("db down"),
        ):
            with self.assertRaises(RuntimeError):
                self.service.get_voiceprint_count()

    def test_register_returns_failure_on_db_save_error(self) -> None:
        """数据库保存失败时注册应返回失败结果。"""
        with patch.object(
            self.service,
            "_extract_voiceprint_from_audio",
            return_value=self.embedding,
        ), patch(
            "app.services.voiceprint_service.audio_processor.normalize_to_16k_mono",
            return_value=(np.zeros(16000, dtype=np.float32), 16000),
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.save_voiceprint",
            return_value=False,
        ):
            result = self.service.register_voiceprint("user_a", b"x" * 2000)

        self.assertFalse(result.success)

    def test_register_returns_failure_on_extract_error(self) -> None:
        """特征提取异常时注册应返回失败而不是抛出。"""
        with patch.object(
            self.service,
            "_extract_voiceprint_from_audio",
            side_effect=RuntimeError("extract boom"),
        ):
            result = self.service.register_voiceprint("user_a", b"x" * 2000)

        self.assertFalse(result.success)


class VoiceprintServiceRootResolveTestCase(unittest.TestCase):
    """验证 real_speaker_id 链路解析的缓存、循环与自引用分支。"""

    def setUp(self) -> None:
        """创建跳过模型初始化的服务实例。"""
        self.service = VoiceprintService(initialize_pipeline=False)

    def test_resolve_uses_cached_root(self) -> None:
        """已缓存的根ID应直接命中，不再查库。"""
        with patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints"
        ) as get_voiceprints:
            root = self.service._resolve_root_speaker_id(
                "temp_user", {}, {"temp_user": "root_user"}
            )
        self.assertEqual(root, "root_user")
        get_voiceprints.assert_not_called()

    def test_resolve_detects_circular_reference(self) -> None:
        """循环引用应终止解析而不是死循环。"""
        real_map = {"a": "b", "b": "a"}
        with patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            return_value=({}, {}),
        ):
            root = self.service._resolve_root_speaker_id("a", real_map)
        self.assertIn(root, {"a", "b"})

    def test_resolve_self_reference_returns_self(self) -> None:
        """自引用记录应返回自身。"""
        with patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            return_value=({}, {}),
        ):
            root = self.service._resolve_root_speaker_id("a", {"a": "a"})
        self.assertEqual(root, "a")

    def test_resolve_fetches_parent_from_db(self) -> None:
        """映射缺失时应回查数据库补齐父ID。"""
        with patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            side_effect=[
                ({"temp_user": np.zeros(2, dtype=np.float32)}, {"temp_user": "root_user"}),
                ({}, {}),
            ],
        ):
            root = self.service._resolve_root_speaker_id("temp_user", {})
        self.assertEqual(root, "root_user")

    def test_find_real_speaker_returns_none_when_db_empty(self) -> None:
        """候选正式声纹为空时应返回 None。"""
        with patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            return_value=({}, {}),
        ):
            matched = self.service._find_real_speaker_id(
                np.ones(2, dtype=np.float32), ["real_user"], None
            )
        self.assertIsNone(matched)

    def test_find_real_speaker_excludes_self(self) -> None:
        """自动关联时应排除注册者自身。"""
        embedding = np.zeros(4, dtype=np.float32)
        embedding[0] = 1.0
        with patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            return_value=({"user_a": embedding}, {}),
        ):
            matched = self.service._find_real_speaker_id(
                embedding, ["user_a"], "user_a"
            )
        self.assertIsNone(matched)


class VoiceprintServiceExtractTestCase(unittest.TestCase):
    """验证特征提取的进程池文件链路与 ModelScope 回退链路。"""

    def setUp(self) -> None:
        """创建跳过模型初始化的服务实例。"""
        self.service = VoiceprintService(initialize_pipeline=False)
        self.embedding = np.zeros(512, dtype=np.float32)
        self.embedding[0] = 1.0

    def test_extract_via_pool_reads_stereo_first_channel(self) -> None:
        """进程池文件链路读取双声道时应取首声道。"""
        import io as io_module
        import soundfile as sf

        sample_rate = 16000
        left_channel = np.linspace(-0.1, 0.1, sample_rate, dtype=np.float32)
        stereo = np.stack([left_channel, np.zeros_like(left_channel)], axis=1)
        buffer = io_module.BytesIO()
        sf.write(buffer, stereo, sample_rate, format="WAV")
        wav_path = str(Path(audio_processor.tmp_dir) / "stereo_test.wav")
        Path(wav_path).write_bytes(buffer.getvalue())
        self.addCleanup(lambda: Path(wav_path).unlink(missing_ok=True))

        mock_pool = MagicMock()
        mock_pool.extract_waveform.return_value = self.embedding
        self.service._inference_pool = mock_pool

        result = self.service.extract_voiceprint(wav_path)

        np.testing.assert_array_equal(result, self.embedding)
        passed_waveform, passed_rate = mock_pool.extract_waveform.call_args.args
        self.assertEqual(passed_rate, sample_rate)
        self.assertEqual(passed_waveform.ndim, 1)
        np.testing.assert_allclose(passed_waveform, left_channel, atol=1e-4)

    def test_extract_modelscope_pipeline_path(self) -> None:
        """无进程池时应走 ModelScope 管线并转换结果。"""
        self.service._inference_pool = None
        self.service._pipeline = MagicMock(
            return_value={"embs": [self.embedding.tolist()]}
        )

        result = self.service.extract_voiceprint("sample.wav")

        np.testing.assert_array_equal(result, self.embedding)
        self.service._pipeline.assert_called_once_with(
            ["sample.wav"], output_emb=True
        )

    def test_extract_raises_when_pipeline_missing(self) -> None:
        """管线未初始化时应抛出 RuntimeError。"""
        self.service._inference_pool = None
        self.service._pipeline = None

        with self.assertRaises(RuntimeError):
            self.service.extract_voiceprint("sample.wav")

    def test_extract_pool_error_propagates(self) -> None:
        """进程池推理异常应向上传播。"""
        import io as io_module
        import soundfile as sf

        buffer = io_module.BytesIO()
        sf.write(buffer, np.zeros(16000, dtype=np.float32), 16000, format="WAV")
        wav_path = str(Path(audio_processor.tmp_dir) / "pool_error_test.wav")
        Path(wav_path).write_bytes(buffer.getvalue())
        self.addCleanup(lambda: Path(wav_path).unlink(missing_ok=True))

        mock_pool = MagicMock()
        mock_pool.extract_waveform.side_effect = RuntimeError("worker down")
        self.service._inference_pool = mock_pool

        with self.assertRaises(RuntimeError):
            self.service._extract_voiceprint_via_pool(wav_path)


class VoiceprintServiceErrorPropagateTestCase(unittest.TestCase):
    """验证查询类方法的异常传播与 Data URI 二进制分支。"""

    def setUp(self) -> None:
        """创建跳过模型初始化的服务实例。"""
        self.service = VoiceprintService(initialize_pipeline=False)

    def test_get_voiceprint_list_propagates_db_error(self) -> None:
        """列表查询异常应向上传播。"""
        with patch(
            "app.services.voiceprint_service.voiceprint_db.list_speaker_records",
            side_effect=RuntimeError("db down"),
        ):
            with self.assertRaises(RuntimeError):
                self.service.get_voiceprint_list()

    def test_get_voiceprint_propagates_db_error(self) -> None:
        """详情查询异常应向上传播。"""
        with patch(
            "app.services.voiceprint_service.voiceprint_db.get_speaker_record",
            side_effect=RuntimeError("db down"),
        ):
            with self.assertRaises(RuntimeError):
                self.service.get_voiceprint("user_a")

    def test_get_voice_data_propagates_db_error(self) -> None:
        """音频查询异常应向上传播。"""
        with patch(
            "app.services.voiceprint_service.voiceprint_db.get_speaker_voice_data",
            side_effect=RuntimeError("db down"),
        ):
            with self.assertRaises(RuntimeError):
                self.service.get_voice_data("user_a")

    def test_identify_propagates_extract_error(self) -> None:
        """识别中特征提取异常应向上传播。"""
        with patch.object(
            self.service,
            "_extract_voiceprint_from_audio",
            side_effect=RuntimeError("extract boom"),
        ):
            with self.assertRaises(RuntimeError):
                self.service.identify_voiceprint(["user_a"], b"x" * 2000)

    def test_build_voice_data_uri_binary_wav_bytes(self) -> None:
        """真实二进制 wav 应 base64 编码为 Data URI。"""
        wav_bytes = b"RIFF\x00\x01\x02\xffWAVEfmt "
        uri = self.service._build_voice_data_uri(wav_bytes)
        self.assertTrue(uri.startswith("data:audio/wav;base64,"))
        self.assertEqual(
            base64.b64decode(uri.split(",", 1)[1]), wav_bytes
        )

    def test_build_voice_data_uri_bytes_containing_data_uri_text(self) -> None:
        """字节形式存储的历史 Data URI 文本应原样返回。"""
        text = "data:audio/wav;base64,YWJj"
        self.assertEqual(
            self.service._build_voice_data_uri(text.encode("utf-8")), text
        )

    def test_build_voice_data_uri_bytes_containing_base64_text(self) -> None:
        """字节形式存储的历史 base64 文本应包装为 Data URI。"""
        uri = self.service._build_voice_data_uri(b"YWJj")
        self.assertEqual(uri, "data:audio/wav;base64,YWJj")


class ServiceRemainingBranchTestCase(unittest.TestCase):
    """验证注册失败日志分支与 top_k 边界行为。"""

    def setUp(self) -> None:
        """创建跳过模型初始化的服务实例。"""
        self.service = VoiceprintService(initialize_pipeline=False)
        self.service.similarity_threshold = 0.4
        self.service.sample_similarity_threshold = 0.6

    def test_register_returns_failure_when_db_save_returns_false(self) -> None:
        """数据库保存返回 False 时注册结果应为失败。"""
        embedding = np.array([1.0, 0.0], dtype=np.float32)
        with patch.object(
            self.service, "extract_voiceprint", return_value=embedding
        ), patch(
            "app.services.voiceprint_service.audio_processor.ensure_16k_wav",
            return_value="sample.wav",
        ), patch(
            "app.services.voiceprint_service.Path.read_bytes",
            return_value=b"normalized-audio",
        ), patch(
            "app.services.voiceprint_service.audio_processor.cleanup_temp_file"
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.save_voiceprint",
            return_value=False,
        ):
            result = self.service.register_voiceprint("user_a", b"x" * 2000)

        self.assertFalse(result.success)
        self.assertIsNone(result.real_speaker_id)

    def test_identify_top_k_zero_returns_at_least_one_candidate(self) -> None:
        """top_k 非法为0时应至少返回1个候选。"""
        embedding = np.array([1.0, 0.0], dtype=np.float32)
        with patch.object(
            self.service, "extract_voiceprint", return_value=embedding
        ), patch(
            "app.services.voiceprint_service.audio_processor.ensure_16k_wav",
            return_value="sample.wav",
        ), patch(
            "app.services.voiceprint_service.audio_processor.cleanup_temp_file"
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            return_value=({"user_a": embedding, "user_b": embedding}, {}),
        ), patch.object(self.service, "touch_voiceprints"):
            result = self.service.identify_voiceprint(
                ["user_a", "user_b"], b"x" * 2000, top_k=0
            )

        self.assertEqual(len(result), 1)

    def test_identify_all_below_threshold_returns_empty(self) -> None:
        """全部候选低于阈值时应返回空列表且不刷新使用时间。"""
        query_embedding = np.array([1.0, 0.0], dtype=np.float32)
        candidate_embedding = np.array([0.0, 1.0], dtype=np.float32)
        with patch.object(
            self.service, "extract_voiceprint", return_value=query_embedding
        ), patch(
            "app.services.voiceprint_service.audio_processor.ensure_16k_wav",
            return_value="sample.wav",
        ), patch(
            "app.services.voiceprint_service.audio_processor.cleanup_temp_file"
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            return_value=({"user_a": candidate_embedding}, {}),
        ), patch.object(self.service, "touch_voiceprints") as touch:
            result = self.service.identify_voiceprint(
                ["user_a"], b"x" * 2000
            )

        self.assertEqual(result, [])
        touch.assert_not_called()

    def test_touch_voiceprints_delegates_to_db(self) -> None:
        """touch_voiceprints 应透传数据库刷新结果。"""
        with patch(
            "app.services.voiceprint_service.voiceprint_db.touch_voiceprints",
            return_value=2,
        ) as touch_db:
            updated = self.service.touch_voiceprints(["user_a", "user_b"])

        self.assertEqual(updated, 2)
        touch_db.assert_called_once_with(["user_a", "user_b"])

    def test_delete_voiceprint_delegates_to_db(self) -> None:
        """delete_voiceprint 应透传数据库删除结果。"""
        with patch(
            "app.services.voiceprint_service.voiceprint_db.delete_voiceprint",
            return_value=True,
        ) as delete_db:
            deleted = self.service.delete_voiceprint("user_a")

        self.assertTrue(deleted)
        delete_db.assert_called_once_with("user_a")

    def test_get_voiceprint_count_returns_db_count(self) -> None:
        """get_voiceprint_count 应返回数据库统计值。"""
        with patch(
            "app.services.voiceprint_service.voiceprint_db.count_voiceprints",
            return_value=7,
        ):
            self.assertEqual(self.service.get_voiceprint_count(["user_a"]), 7)


class ServiceErrorLoggingBranchTestCase(unittest.TestCase):
    """验证进程池失败清理与各查询接口的异常日志分支。"""

    def setUp(self) -> None:
        """创建跳过模型初始化的服务实例。"""
        self.service = VoiceprintService(initialize_pipeline=False)
        self.service.similarity_threshold = 0.4

    def test_init_pool_failure_shuts_down_partial_pool(self) -> None:
        """预热失败时应关闭已创建的进程池再回退 ModelScope。"""
        mock_pool = MagicMock()
        mock_pool.warmup.side_effect = RuntimeError("warmup failed")
        with patch(
            "app.services.inference_pool.VoiceprintInferencePool",
            return_value=mock_pool,
        ), patch.object(
            self.service, "_configure_torch_threads"
        ), patch.object(self.service, "_init_pipeline"), patch.object(
            self.service, "_warmup_model"
        ):
            self.service._init_inference_pool()

        mock_pool.shutdown.assert_called_once_with(wait=False)
        self.assertIsNone(self.service._inference_pool)
        self.assertEqual(self.service._inference_backend, "modelscope")

    def test_extract_pool_error_logs_and_reraises(self) -> None:
        """进程池提取失败应记录失败日志并向上抛出。"""
        import tempfile

        import soundfile as sf

        mock_pool = MagicMock()
        mock_pool.extract_waveform.side_effect = RuntimeError("worker died")
        self.service._inference_pool = mock_pool
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            wav_path = handle.name
        try:
            sf.write(wav_path, np.zeros(16000, dtype=np.float32), 16000)
            with self.assertRaises(RuntimeError):
                self.service.extract_voiceprint(wav_path)
        finally:
            Path(wav_path).unlink(missing_ok=True)

    def test_identify_db_error_logs_and_reraises(self) -> None:
        """识别过程数据库异常应记录错误日志并向上抛出。"""
        embedding = np.array([1.0, 0.0], dtype=np.float32)
        with patch.object(
            self.service, "extract_voiceprint", return_value=embedding
        ), patch(
            "app.services.voiceprint_service.audio_processor.ensure_16k_wav",
            return_value="sample.wav",
        ), patch(
            "app.services.voiceprint_service.audio_processor.cleanup_temp_file"
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            side_effect=OSError("db down"),
        ):
            with self.assertRaises(OSError):
                self.service.identify_voiceprint(["user_a"], b"x" * 2000)

    def test_get_voiceprint_count_success_returns_count(self) -> None:
        """统计成功路径应返回数据库计数。"""
        with patch(
            "app.services.voiceprint_service.voiceprint_db.count_voiceprints",
            return_value=3,
        ):
            self.assertEqual(self.service.get_voiceprint_count(), 3)

    def test_get_voice_data_success_returns_bytes(self) -> None:
        """音频数据获取成功路径应原样返回字节。"""
        with patch(
            "app.services.voiceprint_service.voiceprint_db.get_speaker_voice_data",
            return_value=b"wav-bytes",
        ):
            self.assertEqual(
                self.service.get_voice_data("user_a"), b"wav-bytes"
            )


class IdentifyThresholdLogBranchTestCase(unittest.TestCase):
    """验证最佳匹配低于阈值时的日志返回分支。"""

    def test_identify_returns_candidates_without_touch_when_best_below_threshold(self) -> None:
        """候选通过过滤但最佳分低于阈值时应直接返回且不刷新使用时间。"""
        service = VoiceprintService(initialize_pipeline=False)
        service.similarity_threshold = 0.4
        embedding = np.array([1.0, 0.0], dtype=np.float32)

        def resolve_then_raise_threshold(speaker_id, real_map, resolved_map):
            """过滤判定完成后抬高阈值，模拟过滤与最终判定阈值不一致。"""
            service.similarity_threshold = 1.5
            return speaker_id

        with patch.object(
            service, "extract_voiceprint", return_value=embedding
        ), patch(
            "app.services.voiceprint_service.audio_processor.ensure_16k_wav",
            return_value="sample.wav",
        ), patch(
            "app.services.voiceprint_service.audio_processor.cleanup_temp_file"
        ), patch(
            "app.services.voiceprint_service.voiceprint_db.get_voiceprints",
            return_value=({"user_a": embedding}, {}),
        ), patch.object(
            service,
            "_resolve_root_speaker_id",
            side_effect=resolve_then_raise_threshold,
        ), patch.object(service, "touch_voiceprints") as touch:
            result = service.identify_voiceprint(["user_a"], b"x" * 2000)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0][0], "user_a")
        touch.assert_not_called()


if __name__ == "__main__":
    unittest.main()