"""ModelScope 回退管线的初始化、预热与推理分支测试。

全部使用 mock 管线，不加载真实模型；预热测试使用真实临时 wav
与真实音频归一化链路，验证临时文件清理行为。
"""

import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf

os.environ["VOICEPRINT_SKIP_MODEL_INIT"] = "1"

from app.services.voiceprint_service import VoiceprintService


class ModelScopePipelineTestCase(unittest.TestCase):
    """验证 ModelScope 管线的初始化、预热与异常分支。"""

    def setUp(self) -> None:
        """创建跳过模型初始化的服务实例。"""
        self.service = VoiceprintService(initialize_pipeline=False)

    def test_init_pipeline_loads_model_on_cpu(self) -> None:
        """CPU 环境应按 cpu 设备加载 ModelScope 管线。"""
        mock_pipeline = MagicMock()
        with patch(
            "app.services.voiceprint_service.torch.cuda.is_available",
            return_value=False,
        ), patch(
            "app.services.voiceprint_service.pipeline",
            return_value=mock_pipeline,
        ) as pipeline_factory:
            self.service._init_pipeline()

        self.assertIs(self.service._pipeline, mock_pipeline)
        self.assertEqual(pipeline_factory.call_args.kwargs["device"], "cpu")

    def test_init_pipeline_uses_gpu_when_available(self) -> None:
        """CUDA 可用时应按 gpu 设备加载管线。"""
        with patch(
            "app.services.voiceprint_service.torch.cuda.is_available",
            return_value=True,
        ), patch(
            "app.services.voiceprint_service.torch.cuda.get_device_name",
            return_value="MockGPU",
        ), patch(
            "app.services.voiceprint_service.pipeline",
            return_value=MagicMock(),
        ) as pipeline_factory:
            self.service._init_pipeline()

        self.assertEqual(pipeline_factory.call_args.kwargs["device"], "gpu")

    def test_init_pipeline_failure_propagates(self) -> None:
        """模型加载失败应向上抛出异常。"""
        with patch(
            "app.services.voiceprint_service.torch.cuda.is_available",
            return_value=False,
        ), patch(
            "app.services.voiceprint_service.pipeline",
            side_effect=RuntimeError("model download failed"),
        ):
            with self.assertRaises(RuntimeError):
                self.service._init_pipeline()

    def test_configure_torch_threads_ignores_repeated_interop_setup(self) -> None:
        """interop 线程池重复设置抛错时应忽略并继续。"""
        with patch(
            "app.services.voiceprint_service.torch.set_num_threads"
        ) as set_threads, patch(
            "app.services.voiceprint_service.torch.set_num_interop_threads",
            side_effect=RuntimeError("already set"),
        ):
            self.service._configure_torch_threads()

        set_threads.assert_called_once()

    def test_warmup_model_runs_all_sample_rates_and_cleans_temp_files(self) -> None:
        """预热应遍历多个采样率并清理全部临时文件。"""
        mock_pipeline = MagicMock()
        mock_pipeline.return_value = {
            "embs": [np.zeros(512, dtype=np.float32)]
        }
        self.service._pipeline = mock_pipeline
        created_paths = []
        original_named_temp = __import__("tempfile").NamedTemporaryFile

        def tracking_named_temp(*args, **kwargs):
            """记录预热创建的临时文件路径。"""
            handle = original_named_temp(*args, **kwargs)
            created_paths.append(handle.name)
            return handle

        with patch("tempfile.NamedTemporaryFile", side_effect=tracking_named_temp):
            self.service._warmup_model()

        self.assertEqual(mock_pipeline.call_count, 4)
        # 预热自身创建4个源音频临时文件，ensure_16k_wav 另建4个归一化临时文件
        self.assertGreaterEqual(len(created_paths), 4)
        for created_path in created_paths:
            self.assertFalse(Path(created_path).exists())

    def test_warmup_model_failure_is_swallowed(self) -> None:
        """预热失败只记录警告，不影响服务启动。"""
        mock_pipeline = MagicMock(side_effect=RuntimeError("warmup boom"))
        self.service._pipeline = mock_pipeline

        self.service._warmup_model()

        mock_pipeline.assert_called()

    def test_to_numpy_converts_tensor_and_list(self) -> None:
        """张量与列表输入都应转换为 numpy 数组。"""
        import torch

        tensor_result = self.service._to_numpy(torch.tensor([1.0, 2.0]))
        list_result = self.service._to_numpy([3.0, 4.0])

        np.testing.assert_array_equal(tensor_result, np.array([1.0, 2.0]))
        np.testing.assert_array_equal(list_result, np.array([3.0, 4.0]))

    def test_init_with_modelscope_backend_runs_full_pipeline(self) -> None:
        """modelscope 后端初始化应依次配置线程、加载并预热管线。"""
        with patch(
            "app.services.voiceprint_service.settings"
        ) as mock_settings:
            mock_settings.inference_backend = "modelscope"
            mock_settings.similarity_threshold = 0.4
            mock_settings.sample_similarity_threshold = 0.6
            mock_settings.temp_voiceprint_retention_days = 10
            with patch.object(
                VoiceprintService, "_configure_torch_threads"
            ) as configure_threads, patch.object(
                VoiceprintService, "_init_pipeline"
            ) as init_pipeline, patch.object(
                VoiceprintService, "_warmup_model"
            ) as warmup:
                service = VoiceprintService(initialize_pipeline=True)

        self.assertEqual(service._inference_backend, "modelscope")
        configure_threads.assert_called_once()
        init_pipeline.assert_called_once()
        warmup.assert_called_once()

    def test_init_pool_success_keeps_onnx_backend(self) -> None:
        """进程池初始化成功时应保持 onnx_pool 后端并完成预热。"""
        mock_pool = MagicMock()
        with patch(
            "app.services.inference_pool.VoiceprintInferencePool",
            return_value=mock_pool,
        ), patch(
            "app.services.voiceprint_service.settings"
        ) as mock_settings:
            mock_settings.inference_backend = "onnx_pool"
            mock_settings.similarity_threshold = 0.4
            mock_settings.sample_similarity_threshold = 0.6
            mock_settings.temp_voiceprint_retention_days = 10
            mock_settings.onnx_model_path = "fake.onnx"
            mock_settings.inference_pool_size = 2
            mock_settings.onnx_num_threads = 1
            service = VoiceprintService(initialize_pipeline=True)

        self.assertEqual(service._inference_backend, "onnx_pool")
        self.assertIs(service._inference_pool, mock_pool)
        mock_pool.warmup.assert_called_once()
        service._inference_pool = None

    def test_extract_from_audio_returns_none_without_pool(self) -> None:
        """进程池不可用时内存提取应返回 None 走回退链路。"""
        result = self.service._extract_voiceprint_from_audio(b"x" * 2000, None)
        self.assertIsNone(result)

    def test_extract_from_audio_delegates_to_pool(self) -> None:
        """进程池可用时应归一化后直传波形。"""
        mock_pool = MagicMock()
        expected = np.zeros(512, dtype=np.float32)
        mock_pool.extract_waveform.return_value = expected
        self.service._inference_pool = mock_pool
        waveform = np.zeros(16000, dtype=np.float32)
        with patch(
            "app.services.voiceprint_service.audio_processor.normalize_to_16k_mono",
            return_value=(waveform, 16000),
        ) as normalize:
            result = self.service._extract_voiceprint_from_audio(
                b"x" * 2000, (waveform, 16000)
            )

        np.testing.assert_array_equal(result, expected)
        normalize.assert_called_once_with(
            b"x" * 2000, decoded_audio=(waveform, 16000)
        )
        mock_pool.extract_waveform.assert_called_once_with(waveform, 16000)


if __name__ == "__main__":
    unittest.main()
