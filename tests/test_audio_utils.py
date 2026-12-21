import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from app.utils.audio_utils import audio_processor


def build_wav_bytes(sample_rate: int, duration_seconds: float) -> bytes:
    """生成指定采样率与时长的正弦波 wav 字节。"""
    sample_count = int(sample_rate * duration_seconds)
    time_axis = np.arange(sample_count) / sample_rate
    waveform = (0.1 * np.sin(2 * np.pi * 440 * time_axis)).astype(np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, waveform, sample_rate, format="WAV")
    return buffer.getvalue()


class AudioProcessorTestCase(unittest.TestCase):
    """验证音频解码校验与预解码直通路径。"""

    def test_decode_and_validate_accepts_valid_audio(self) -> None:
        """合法音频应返回波形与采样率。"""
        audio_bytes = build_wav_bytes(16000, 1.0)

        decoded_audio = audio_processor.decode_and_validate(audio_bytes)

        self.assertIsNotNone(decoded_audio)
        waveform, sample_rate = decoded_audio
        self.assertEqual(sample_rate, 16000)
        self.assertEqual(len(waveform), 16000)

    def test_decode_and_validate_rejects_invalid_inputs(self) -> None:
        """非法字节、过短、过长、低采样率音频应返回 None。"""
        self.assertIsNone(audio_processor.decode_and_validate(b"not-audio"))
        self.assertIsNone(
            audio_processor.decode_and_validate(build_wav_bytes(16000, 0.2))
        )
        self.assertIsNone(
            audio_processor.decode_and_validate(build_wav_bytes(16000, 31.0))
        )
        self.assertIsNone(
            audio_processor.decode_and_validate(build_wav_bytes(4000, 1.0))
        )

    def test_ensure_16k_wav_with_decoded_target_rate_audio(self) -> None:
        """预解码且已是16kHz时应直接落盘，内容与输入一致。"""
        audio_bytes = build_wav_bytes(16000, 1.0)
        decoded_audio = audio_processor.decode_and_validate(audio_bytes)

        audio_path = audio_processor.ensure_16k_wav(
            audio_bytes, decoded_audio=decoded_audio
        )
        try:
            waveform, sample_rate = sf.read(audio_path)
            self.assertEqual(sample_rate, 16000)
            self.assertEqual(len(waveform), 16000)
        finally:
            audio_processor.cleanup_temp_file(audio_path)

    def test_ensure_16k_wav_with_decoded_audio_needs_resample(self) -> None:
        """预解码非16kHz音频应重采样到16kHz后落盘。"""
        audio_bytes = build_wav_bytes(8000, 1.0)
        decoded_audio = audio_processor.decode_and_validate(audio_bytes)

        audio_path = audio_processor.ensure_16k_wav(
            audio_bytes, decoded_audio=decoded_audio
        )
        try:
            waveform, sample_rate = sf.read(audio_path)
            self.assertEqual(sample_rate, 16000)
            self.assertAlmostEqual(len(waveform) / sample_rate, 1.0, places=1)
        finally:
            audio_processor.cleanup_temp_file(audio_path)

    def test_ensure_16k_wav_without_decoded_audio_keeps_legacy_behavior(self) -> None:
        """未提供预解码数据时保持原有落盘解码路径。"""
        audio_bytes = build_wav_bytes(44100, 1.0)

        audio_path = audio_processor.ensure_16k_wav(audio_bytes)
        try:
            waveform, sample_rate = sf.read(audio_path)
            self.assertEqual(sample_rate, 16000)
            self.assertAlmostEqual(len(waveform) / sample_rate, 1.0, places=1)
        finally:
            audio_processor.cleanup_temp_file(audio_path)

    def test_ensure_16k_wav_16k_input_without_decoded_audio(self) -> None:
        """原始路径16kHz输入应原样落盘可读取。"""
        audio_bytes = build_wav_bytes(16000, 1.0)

        audio_path = audio_processor.ensure_16k_wav(audio_bytes)
        try:
            waveform, sample_rate = sf.read(audio_path)
            self.assertEqual(sample_rate, 16000)
            self.assertEqual(len(waveform), 16000)
        finally:
            audio_processor.cleanup_temp_file(audio_path)


class NormalizeTo16kMonoTestCase(unittest.TestCase):
    """验证内存归一化路径：全程不落盘输出16kHz单声道float32波形。"""

    def test_normalize_decoded_target_rate_audio(self) -> None:
        """预解码16kHz音频应直接返回连续float32波形。"""
        audio_bytes = build_wav_bytes(16000, 1.0)
        decoded_audio = audio_processor.decode_and_validate(audio_bytes)

        waveform, sample_rate = audio_processor.normalize_to_16k_mono(
            audio_bytes, decoded_audio=decoded_audio
        )

        self.assertEqual(sample_rate, 16000)
        self.assertEqual(len(waveform), 16000)
        self.assertEqual(waveform.dtype, np.float32)
        self.assertTrue(waveform.flags["C_CONTIGUOUS"])

    def test_normalize_resamples_non_target_rate_audio(self) -> None:
        """非16kHz音频应在内存中重采样到16kHz。"""
        audio_bytes = build_wav_bytes(44100, 1.0)

        waveform, sample_rate = audio_processor.normalize_to_16k_mono(audio_bytes)

        self.assertEqual(sample_rate, 16000)
        self.assertAlmostEqual(len(waveform) / sample_rate, 1.0, places=1)

    def test_normalize_takes_first_channel_for_stereo(self) -> None:
        """双声道音频应取首声道。"""
        sample_rate = 16000
        time_axis = np.arange(sample_rate) / sample_rate
        left_channel = (0.1 * np.sin(2 * np.pi * 440 * time_axis)).astype(np.float32)
        stereo = np.stack([left_channel, np.zeros_like(left_channel)], axis=1)
        buffer = io.BytesIO()
        sf.write(buffer, stereo, sample_rate, format="WAV")

        waveform, normalized_rate = audio_processor.normalize_to_16k_mono(
            buffer.getvalue()
        )

        self.assertEqual(normalized_rate, 16000)
        self.assertEqual(waveform.ndim, 1)
        np.testing.assert_allclose(waveform, left_channel, atol=1e-4)

    def test_normalize_creates_no_temp_files(self) -> None:
        """归一化过程不应在临时目录产生任何文件。"""
        tmp_dir = Path(audio_processor.tmp_dir)
        before_files = set(tmp_dir.glob("*"))
        audio_bytes = build_wav_bytes(22050, 1.0)

        audio_processor.normalize_to_16k_mono(audio_bytes)

        self.assertEqual(set(tmp_dir.glob("*")), before_files)


class ValidateAudioFileTestCase(unittest.TestCase):
    """验证控制台链路使用的落盘校验函数。"""

    def test_validate_accepts_valid_audio(self) -> None:
        """合法音频应通过校验。"""
        self.assertTrue(
            audio_processor.validate_audio_file(build_wav_bytes(16000, 1.0))
        )

    def test_validate_rejects_invalid_inputs(self) -> None:
        """非法字节、过短、过长、低采样率音频应校验失败。"""
        self.assertFalse(audio_processor.validate_audio_file(b"not-audio"))
        self.assertFalse(
            audio_processor.validate_audio_file(build_wav_bytes(16000, 0.2))
        )
        self.assertFalse(
            audio_processor.validate_audio_file(build_wav_bytes(16000, 31.0))
        )
        self.assertFalse(
            audio_processor.validate_audio_file(build_wav_bytes(4000, 1.0))
        )

    def test_validate_cleans_up_temp_file(self) -> None:
        """校验后临时目录不应残留文件。"""
        tmp_dir = Path(audio_processor.tmp_dir)
        before_files = set(tmp_dir.glob("*"))
        audio_processor.validate_audio_file(build_wav_bytes(16000, 1.0))
        self.assertEqual(set(tmp_dir.glob("*")), before_files)

    def test_cleanup_temp_file_removes_existing_and_ignores_missing(self) -> None:
        """清理存在的文件应删除，不存在的路径应静默忽略。"""
        tmp_path = Path(audio_processor.tmp_dir) / "cleanup_test.wav"
        tmp_path.write_bytes(b"data")
        audio_processor.cleanup_temp_file(str(tmp_path))
        self.assertFalse(tmp_path.exists())
        audio_processor.cleanup_temp_file(str(tmp_path))
        audio_processor.cleanup_temp_file("")


class Ensure16kStereoTestCase(unittest.TestCase):
    """验证落盘归一化对双声道音频的处理。"""

    def test_ensure_16k_wav_stereo_resample(self) -> None:
        """非16kHz双声道应逐声道重采样后落盘可读。"""
        sample_rate = 44100
        time_axis = np.arange(sample_rate) / sample_rate
        channel = (0.1 * np.sin(2 * np.pi * 440 * time_axis)).astype(np.float32)
        stereo = np.stack([channel, channel], axis=1)
        buffer = io.BytesIO()
        sf.write(buffer, stereo, sample_rate, format="WAV")

        audio_path = audio_processor.ensure_16k_wav(buffer.getvalue())
        try:
            waveform, normalized_rate = sf.read(audio_path)
            self.assertEqual(normalized_rate, 16000)
            self.assertAlmostEqual(len(waveform) / normalized_rate, 1.0, places=1)
        finally:
            audio_processor.cleanup_temp_file(audio_path)


class AudioBoundaryTestCase(unittest.TestCase):
    """验证解码与文件校验的空数据、低采样率与清理失败分支。"""

    def _make_wav_bytes(self, samples: int, sample_rate: int) -> bytes:
        """生成指定采样数与采样率的 wav 字节。"""
        buffer = io.BytesIO()
        sf.write(
            buffer,
            np.zeros(samples, dtype=np.float32),
            sample_rate,
            format="WAV",
        )
        return buffer.getvalue()

    def test_decode_rejects_empty_audio_data(self) -> None:
        """零采样点的合法 wav 应被拒绝。"""
        empty_wav = self._make_wav_bytes(0, 16000)
        self.assertIsNone(audio_processor.decode_and_validate(empty_wav))

    def test_decode_rejects_low_sample_rate(self) -> None:
        """采样率低于 8000Hz 应被拒绝。"""
        low_rate_wav = self._make_wav_bytes(8000, 4000)
        self.assertIsNone(audio_processor.decode_and_validate(low_rate_wav))

    def test_validate_rejects_empty_audio_data(self) -> None:
        """文件校验对零采样点 wav 应返回 False。"""
        empty_wav = self._make_wav_bytes(0, 16000)
        self.assertFalse(audio_processor.validate_audio_file(empty_wav))

    def test_validate_rejects_low_sample_rate(self) -> None:
        """文件校验对低采样率 wav 应返回 False。"""
        low_rate_wav = self._make_wav_bytes(8000, 4000)
        self.assertFalse(audio_processor.validate_audio_file(low_rate_wav))

    def test_cleanup_temp_file_swallows_remove_error(self) -> None:
        """清理临时文件失败时不应抛出异常。"""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            temp_path = handle.name
        try:
            with patch(
                "app.utils.audio_utils.os.remove",
                side_effect=PermissionError("locked"),
            ):
                audio_processor.cleanup_temp_file(temp_path)
        finally:
            Path(temp_path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
