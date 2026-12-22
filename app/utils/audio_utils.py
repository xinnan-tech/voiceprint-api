import io
import os
import tempfile
import soundfile as sf
import librosa
import numpy as np
import time
from typing import Optional, Tuple
from ..core.config import settings
from ..core.logger import get_logger

logger = get_logger(__name__)


class AudioProcessor:
    """音频处理工具类"""

    def __init__(self):
        self.target_sample_rate = settings.target_sample_rate
        self.tmp_dir = settings.tmp_dir
        # 确保临时目录存在
        os.makedirs(self.tmp_dir, exist_ok=True)

    def decode_and_validate(self, audio_bytes: bytes) -> Optional[Tuple[np.ndarray, int]]:
        """
        在内存中解码并校验音频，避免注册链路上的重复磁盘读写。

        校验规则：非空、采样率不低于8000Hz、时长0.5-30秒。

        Args:
            audio_bytes: 音频字节数据

        Returns:
            Optional[Tuple[np.ndarray, int]]: 校验通过返回(波形数据, 采样率)，否则返回None
        """
        start_time = time.time()
        logger.debug(f"开始音频解码校验，输入大小: {len(audio_bytes)}字节")

        try:
            data, sample_rate = sf.read(io.BytesIO(audio_bytes))
        except (sf.LibsndfileError, RuntimeError, ValueError) as decode_error:
            logger.warning(f"音频解码失败: {decode_error}")
            return None

        if len(data) == 0:
            logger.warning("音频文件为空")
            return None

        if sample_rate < 8000:
            logger.warning(f"采样率过低: {sample_rate}Hz")
            return None

        duration = len(data) / sample_rate
        if duration < 0.5:
            logger.warning(f"音频时长过短: {duration:.2f}秒")
            return None
        if duration > 30:
            logger.warning(f"音频时长过长: {duration:.2f}秒")
            return None

        total_time = time.time() - start_time
        logger.debug(
            f"音频解码校验通过: {duration:.2f}秒, {sample_rate}Hz，耗时: {total_time:.3f}秒"
        )
        return data, sample_rate

    def normalize_to_16k_mono(
        self,
        audio_bytes: bytes,
        *,
        decoded_audio: Optional[Tuple[np.ndarray, int]] = None,
    ) -> Tuple[np.ndarray, int]:
        """在内存中完成解码、首声道提取与16kHz重采样，全程不落盘。

        供 ONNX 进程池推理链路使用：归一化后的波形直接派发给 worker，
        省掉临时 wav 文件的写入与回读。

        Args:
            audio_bytes: 音频字节数据
            decoded_audio: 已解码的(波形数据, 采样率)，提供时跳过重复解码

        Returns:
            Tuple[np.ndarray, int]: (16kHz单声道float32波形, 16000)
        """
        start_time = time.time()
        if decoded_audio is not None:
            data, sample_rate = decoded_audio
        else:
            data, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")

        if data.ndim == 2:
            data = data[:, 0]

        if sample_rate != self.target_sample_rate:
            resample_start = time.time()
            data = librosa.resample(
                data, orig_sr=sample_rate, target_sr=self.target_sample_rate
            )
            sample_rate = self.target_sample_rate
            logger.debug(
                f"内存重采样完成，耗时: {time.time() - resample_start:.3f}秒"
            )

        waveform = np.ascontiguousarray(data, dtype=np.float32)
        logger.debug(
            f"内存音频归一化完成: {len(waveform)/sample_rate:.2f}秒, "
            f"{sample_rate}Hz，总耗时: {time.time() - start_time:.3f}秒"
        )
        return waveform, sample_rate

    def ensure_16k_wav(
        self,
        audio_bytes: bytes,
        *,
        decoded_audio: Optional[Tuple[np.ndarray, int]] = None,
    ) -> str:
        """
        将任意采样率的wav bytes转为16kHz wav临时文件

        Args:
            audio_bytes: 音频字节数据
            decoded_audio: 已解码的(波形数据, 采样率)，提供时跳过原始字节的落盘与重复解码

        Returns:
            str: 临时文件路径
        """
        start_time = time.time()
        logger.debug(f"开始音频处理，输入大小: {len(audio_bytes)}字节")

        tmp_path = None
        try:
            if decoded_audio is not None:
                data, sr = decoded_audio
            else:
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=".wav", dir=self.tmp_dir
                ) as tmpf:
                    tmpf.write(audio_bytes)
                    tmp_path = tmpf.name

                # 读取原采样率
                read_start = time.time()
                data, sr = sf.read(tmp_path)
                read_time = time.time() - read_start
                logger.debug(
                    f"音频文件读取完成，采样率: {sr}Hz，时长: {len(data)/sr:.2f}秒，耗时: {read_time:.3f}秒"
                )

            if sr != self.target_sample_rate:
                # librosa重采样，支持多通道
                resample_start = time.time()
                logger.debug(f"开始音频重采样: {sr}Hz -> {self.target_sample_rate}Hz")

                if data.ndim == 1:
                    data = librosa.resample(
                        data, orig_sr=sr, target_sr=self.target_sample_rate
                    )
                else:
                    data = np.vstack(
                        [
                            librosa.resample(
                                data[:, ch],
                                orig_sr=sr,
                                target_sr=self.target_sample_rate,
                            )
                            for ch in range(data.shape[1])
                        ]
                    ).T
                sr = self.target_sample_rate

                resample_time = time.time() - resample_start
                logger.debug(f"音频重采样完成，耗时: {resample_time:.3f}秒")
                resampled = True
            else:
                resampled = False

            if tmp_path is None or decoded_audio is not None or resampled:
                # 预解码路径尚未落盘；重采样后需写回最终音频
                if tmp_path is None:
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=".wav", dir=self.tmp_dir
                    ) as tmpf:
                        tmp_path = tmpf.name
                write_start = time.time()
                sf.write(tmp_path, data, sr)
                write_time = time.time() - write_start
                logger.debug(f"音频写入完成，耗时: {write_time:.3f}秒")

            total_time = time.time() - start_time
            logger.debug(f"音频处理完成，总耗时: {total_time:.3f}秒")
            return tmp_path

        except (sf.LibsndfileError, RuntimeError, ValueError) as process_error:
            # 清理临时文件
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)
            total_time = time.time() - start_time
            logger.error(f"音频处理失败，总耗时: {total_time:.3f}秒，错误: {process_error}")
            raise

    def validate_audio_file(self, audio_bytes: bytes) -> bool:
        """
        验证音频文件格式是否有效（简化版本）

        Args:
            audio_bytes: 音频字节数据

        Returns:
            bool: 音频文件是否有效
        """
        start_time = time.time()
        logger.debug(f"开始音频文件验证，输入大小: {len(audio_bytes)}字节")

        try:
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".wav", dir=self.tmp_dir
            ) as tmpf:
                tmpf.write(audio_bytes)
                tmp_path = tmpf.name

            # 尝试读取音频文件
            read_start = time.time()
            data, sr = sf.read(tmp_path)
            read_time = time.time() - read_start
            logger.debug(
                f"音频文件读取完成，采样率: {sr}Hz，数据长度: {len(data)}，耗时: {read_time:.3f}秒"
            )

            # 检查音频数据
            if len(data) == 0:
                logger.warning("音频文件为空")
                return False

            # 检查采样率
            if sr < 8000:  # 最低采样率要求
                logger.warning(f"采样率过低: {sr}Hz")
                return False

            # 检查音频时长（至少0.5秒，最多30秒）
            duration = len(data) / sr
            if duration < 0.5:
                logger.warning(f"音频时长过短: {duration:.2f}秒")
                return False
            elif duration > 30:
                logger.warning(f"音频时长过长: {duration:.2f}秒")
                return False

            total_time = time.time() - start_time
            logger.debug(
                f"音频验证通过: {duration:.2f}秒, {sr}Hz，总耗时: {total_time:.3f}秒"
            )
            return True

        except Exception as e:
            total_time = time.time() - start_time
            logger.error(f"音频文件验证失败，总耗时: {total_time:.3f}秒，错误: {e}")
            return False
        finally:
            # 清理临时文件
            if "tmp_path" in locals() and os.path.exists(tmp_path):
                os.remove(tmp_path)

    def cleanup_temp_file(self, file_path: str) -> None:
        """
        清理临时文件

        Args:
            file_path: 临时文件路径
        """
        try:
            if file_path and os.path.exists(file_path):
                os.remove(file_path)
                logger.debug(f"临时文件已清理: {file_path}")
        except Exception as e:
            logger.debug(f"清理临时文件失败 {file_path}: {e}")


# 全局音频处理器实例
audio_processor = AudioProcessor()
