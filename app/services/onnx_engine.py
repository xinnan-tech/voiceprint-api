"""ONNX Runtime 声纹推理引擎。

在独立 worker 进程内运行：torchaudio Kaldi Fbank 特征提取（与 ModelScope
原管线完全一致）+ ONNX Runtime 执行 CAMPPlus embedding 网络。
本模块不依赖 FastAPI/数据库，可安全用于 spawn 子进程。
"""

from pathlib import Path
from typing import Optional

import numpy as np

from ..core.logger import get_logger

logger = get_logger(__name__)

MODEL_ID = "iic/speech_campplus_sv_zh-cn_3dspeaker_16k"
DEFAULT_ONNX_PATH = Path("data/models/campplus_cn_3dspeaker.onnx")


class OnnxVoiceprintEngine:
    """基于 ONNX Runtime 的声纹特征提取引擎。"""

    def __init__(
        self,
        onnx_path: Optional[Path] = None,
        num_threads: int = 1,
        feature_num_threads: int = 1,
    ):
        """初始化引擎：限制 torch 线程并创建 ONNX Runtime 会话。

        Args:
            onnx_path: ONNX 模型路径，None 时使用默认路径
            num_threads: ONNX Runtime intra-op 线程数
            feature_num_threads: Fbank 特征提取的 torch 线程数
        """
        import torch
        import onnxruntime as ort

        self._torch = torch
        torch.set_num_threads(feature_num_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # interop 线程池只能设置一次，重复初始化时忽略
            logger.debug("torch interop 线程数已设置，跳过重复配置")

        model_path = Path(onnx_path) if onnx_path is not None else DEFAULT_ONNX_PATH
        if not model_path.exists():
            raise FileNotFoundError(
                f"ONNX 模型不存在: {model_path}，请先执行 python scripts/export_onnx.py"
            )

        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = num_threads
        session_options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        logger.info(
            f"ONNX 声纹引擎已加载: {model_path}，intra_op 线程数: {num_threads}"
        )

    def extract_from_waveform(
        self, waveform: np.ndarray, sample_rate: int
    ) -> np.ndarray:
        """从 16kHz 单声道波形提取声纹特征向量。

        Args:
            waveform: 一维 float32 波形数据
            sample_rate: 采样率，必须为 16000

        Returns:
            np.ndarray: 512 维声纹特征向量
        """
        if sample_rate != 16000:
            raise ValueError(f"引擎仅接受16kHz音频，收到: {sample_rate}Hz")

        import torchaudio.compliance.kaldi as kaldi

        audio_tensor = self._torch.from_numpy(
            np.ascontiguousarray(waveform, dtype=np.float32)
        ).unsqueeze(0)
        features = kaldi.fbank(audio_tensor, num_mel_bins=80)
        features = features - features.mean(dim=0, keepdim=True)
        feature_array = features.unsqueeze(0).numpy()

        embedding = self._session.run(None, {self._input_name: feature_array})[0]
        return np.asarray(embedding[0], dtype=np.float32)

    def extract_from_wav_file(self, wav_path: str) -> np.ndarray:
        """从 16kHz wav 文件提取声纹特征向量（多声道取首声道）。"""
        import soundfile as sf

        waveform, sample_rate = sf.read(wav_path, dtype="float32")
        if waveform.ndim == 2:
            waveform = waveform[:, 0]
        return self.extract_from_waveform(waveform, sample_rate)

    def close(self) -> None:
        """释放 ONNX Runtime 会话。"""
        self._session = None
