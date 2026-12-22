"""ONNX 引擎与 spawn 推理进程池测试。

引擎单测使用 mock 会话避免依赖真实模型文件；进程池集成测试在
真实 ONNX 模型存在时执行（缺失时跳过），验证 spawn 派发与结果一致性。
"""

import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

os.environ["VOICEPRINT_SKIP_MODEL_INIT"] = "1"

from app.services.onnx_engine import OnnxVoiceprintEngine

ONNX_MODEL_PATH = Path("data/models/campplus_cn_3dspeaker.onnx")


class OnnxVoiceprintEngineTestCase(unittest.TestCase):
    """验证 ONNX 引擎输入校验与会话调用。"""

    def _build_engine_with_mock_session(self) -> OnnxVoiceprintEngine:
        """构造使用 mock ORT 会话的引擎实例。"""
        fake_embedding = np.arange(512, dtype=np.float32).reshape(1, 512)
        mock_session = MagicMock()
        mock_session.get_inputs.return_value = [MagicMock(name="features")]
        mock_session.run.return_value = [fake_embedding]
        with patch("onnxruntime.SessionOptions"), patch(
            "onnxruntime.InferenceSession", return_value=mock_session
        ), patch.object(Path, "exists", return_value=True):
            engine = OnnxVoiceprintEngine(onnx_path=Path("fake.onnx"))
        engine._mock_session = mock_session
        return engine

    def test_missing_model_raises_file_not_found(self) -> None:
        """ONNX 模型缺失时应抛出 FileNotFoundError。"""
        with self.assertRaises(FileNotFoundError):
            OnnxVoiceprintEngine(onnx_path=Path("not-exists-model.onnx"))

    def test_rejects_non_16k_sample_rate(self) -> None:
        """非 16kHz 输入应抛出 ValueError。"""
        engine = self._build_engine_with_mock_session()
        with self.assertRaises(ValueError):
            engine.extract_from_waveform(np.zeros(8000, dtype=np.float32), 8000)

    def test_extract_returns_512_dim_float32(self) -> None:
        """提取结果应为 512 维 float32 向量。"""
        engine = self._build_engine_with_mock_session()
        waveform = np.random.default_rng(1).standard_normal(16000).astype(np.float32)
        embedding = engine.extract_from_waveform(waveform, 16000)
        self.assertEqual(embedding.shape, (512,))
        self.assertEqual(embedding.dtype, np.float32)


@unittest.skipUnless(ONNX_MODEL_PATH.exists(), "真实 ONNX 模型不存在，跳过集成测试")
class InferencePoolIntegrationTestCase(unittest.TestCase):
    """使用真实 ONNX 模型验证 spawn 进程池行为。"""

    @classmethod
    def setUpClass(cls) -> None:
        """创建单 worker 进程池并预热。"""
        from app.services.inference_pool import VoiceprintInferencePool

        cls.pool = VoiceprintInferencePool(
            onnx_path=ONNX_MODEL_PATH, pool_size=1, num_threads=1
        )
        cls.pool.warmup(timeout=180.0)

    @classmethod
    def tearDownClass(cls) -> None:
        """关闭进程池。"""
        cls.pool.shutdown(wait=True)

    def test_pool_matches_direct_engine_output(self) -> None:
        """进程池结果应与进程内引擎结果高度一致。"""
        waveform = (
            np.random.default_rng(7).standard_normal(32000).astype(np.float32) * 0.1
        )
        engine = OnnxVoiceprintEngine(onnx_path=ONNX_MODEL_PATH, num_threads=1)
        direct_embedding = engine.extract_from_waveform(waveform, 16000)
        pool_embedding = self.pool.extract_waveform(waveform, 16000, timeout=120.0)
        cosine_similarity = float(
            np.dot(direct_embedding, pool_embedding)
            / (np.linalg.norm(direct_embedding) * np.linalg.norm(pool_embedding))
        )
        self.assertGreater(cosine_similarity, 0.9999)


class WorkerFunctionTestCase(unittest.TestCase):
    """验证 worker 进程内函数的初始化守卫与派发逻辑。"""

    def test_extract_in_worker_raises_without_engine(self) -> None:
        """worker 未初始化时应抛出 RuntimeError。"""
        from app.services import inference_pool

        with patch.object(inference_pool, "_worker_engine", None):
            with self.assertRaises(RuntimeError):
                inference_pool._extract_in_worker(
                    np.zeros(16000, dtype=np.float32), 16000
                )

    def test_extract_in_worker_delegates_to_engine(self) -> None:
        """worker 已初始化时应委托引擎提取。"""
        from app.services import inference_pool

        mock_engine = MagicMock()
        expected = np.zeros(512, dtype=np.float32)
        mock_engine.extract_from_waveform.return_value = expected
        waveform = np.zeros(16000, dtype=np.float32)
        with patch.object(inference_pool, "_worker_engine", mock_engine):
            result = inference_pool._extract_in_worker(waveform, 16000)

        np.testing.assert_array_equal(result, expected)
        mock_engine.extract_from_waveform.assert_called_once_with(
            waveform, 16000
        )

    def test_init_worker_loads_engine_and_warms_up(self) -> None:
        """worker 初始化应加载引擎并执行一次预热推理。"""
        from app.services import inference_pool

        mock_engine = MagicMock()
        with patch(
            "app.services.onnx_engine.OnnxVoiceprintEngine",
            return_value=mock_engine,
        ) as engine_cls:
            inference_pool._init_worker("model.onnx", 1, 1)

        engine_cls.assert_called_once()
        mock_engine.extract_from_waveform.assert_called_once()
        warmup_waveform, warmup_rate = (
            mock_engine.extract_from_waveform.call_args.args
        )
        self.assertEqual(warmup_rate, 16000)
        self.assertEqual(len(warmup_waveform), 16000)
        self.assertIs(inference_pool._worker_engine, mock_engine)
        inference_pool._worker_engine = None


class OnnxEngineFileTestCase(unittest.TestCase):
    """验证 wav 文件提取入口与会话释放。"""

    def _build_engine_with_mock_session(self) -> OnnxVoiceprintEngine:
        """构造使用 mock ORT 会话的引擎实例。"""
        fake_embedding = np.arange(512, dtype=np.float32).reshape(1, 512)
        mock_session = MagicMock()
        mock_session.get_inputs.return_value = [MagicMock(name="features")]
        mock_session.run.return_value = [fake_embedding]
        with patch("onnxruntime.SessionOptions"), patch(
            "onnxruntime.InferenceSession", return_value=mock_session
        ), patch.object(Path, "exists", return_value=True):
            engine = OnnxVoiceprintEngine(onnx_path=Path("fake.onnx"))
        return engine

    def test_extract_from_wav_file_mono(self) -> None:
        """单声道 16kHz wav 文件应正常提取 512 维向量。"""
        import tempfile
        import soundfile as sf

        engine = self._build_engine_with_mock_session()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            wav_path = handle.name
        try:
            sf.write(wav_path, np.zeros(16000, dtype=np.float32), 16000)
            embedding = engine.extract_from_wav_file(wav_path)
        finally:
            Path(wav_path).unlink(missing_ok=True)

        self.assertEqual(embedding.shape, (512,))
        self.assertEqual(embedding.dtype, np.float32)

    def test_extract_from_wav_file_stereo_takes_first_channel(self) -> None:
        """双声道 wav 文件应取首声道提取。"""
        import tempfile
        import soundfile as sf

        engine = self._build_engine_with_mock_session()
        stereo = np.zeros((16000, 2), dtype=np.float32)
        stereo[:, 1] = 0.5
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            wav_path = handle.name
        try:
            sf.write(wav_path, stereo, 16000)
            embedding = engine.extract_from_wav_file(wav_path)
        finally:
            Path(wav_path).unlink(missing_ok=True)

        self.assertEqual(embedding.shape, (512,))

    def test_close_releases_session(self) -> None:
        """close 应释放 ORT 会话引用。"""
        engine = self._build_engine_with_mock_session()
        engine.close()
        self.assertIsNone(engine._session)


class PoolPropertyTestCase(unittest.TestCase):
    """验证进程池属性访问。"""

    def test_pool_size_property_returns_configured_size(self) -> None:
        """pool_size 属性应返回配置的 worker 数量。"""
        from app.services.inference_pool import VoiceprintInferencePool

        with patch(
            "app.services.inference_pool.ProcessPoolExecutor"
        ) as executor_cls, patch.object(Path, "exists", return_value=True):
            pool = VoiceprintInferencePool(
                onnx_path=Path("fake.onnx"), pool_size=3
            )
        self.assertEqual(pool.pool_size, 3)
        executor_cls.assert_called_once()


if __name__ == "__main__":
    unittest.main()
