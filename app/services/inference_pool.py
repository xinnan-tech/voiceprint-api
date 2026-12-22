"""声纹推理 spawn 进程池。

主进程通过 spawn 上下文创建独立 worker 进程，每个 worker 加载一份
OnnxVoiceprintEngine；推理请求以 (waveform, sample_rate) 形式派发，
绕开 GIL 与 torch 线程争抢，实现多请求并行推理。

使用 ProcessPoolExecutor + spawn 上下文，避免 macOS 上 fork 与
多线程运行时（torch/ORT/loguru）混用导致的死锁风险。
"""

import multiprocessing
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np

from ..core.logger import get_logger

logger = get_logger(__name__)

_worker_engine = None


def _init_worker(onnx_path: str, num_threads: int, feature_num_threads: int) -> None:
    """worker 进程初始化：加载 ONNX 引擎并预热一次推理。"""
    global _worker_engine
    from .onnx_engine import OnnxVoiceprintEngine

    _worker_engine = OnnxVoiceprintEngine(
        onnx_path=Path(onnx_path),
        num_threads=num_threads,
        feature_num_threads=feature_num_threads,
    )
    warmup_waveform = np.zeros(16000, dtype=np.float32)
    _worker_engine.extract_from_waveform(warmup_waveform, 16000)


def _extract_in_worker(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    """worker 进程内执行声纹特征提取。"""
    if _worker_engine is None:
        raise RuntimeError("推理 worker 未初始化")
    return _worker_engine.extract_from_waveform(waveform, sample_rate)


class VoiceprintInferencePool:
    """管理声纹推理 worker 进程池的生命周期与任务派发。"""

    def __init__(
        self,
        onnx_path: Path,
        pool_size: int = 2,
        num_threads: int = 1,
        feature_num_threads: int = 1,
    ):
        """创建 spawn 进程池。

        Args:
            onnx_path: ONNX 模型路径
            pool_size: worker 进程数量
            num_threads: 每个 worker 的 ONNX Runtime intra-op 线程数
            feature_num_threads: 每个 worker 的 Fbank torch 线程数
        """
        self._onnx_path = Path(onnx_path)
        self._pool_size = max(1, pool_size)
        spawn_context = multiprocessing.get_context("spawn")
        self._executor = ProcessPoolExecutor(
            max_workers=self._pool_size,
            mp_context=spawn_context,
            initializer=_init_worker,
            initargs=(str(self._onnx_path), num_threads, feature_num_threads),
        )
        logger.info(
            f"声纹推理进程池已创建: workers={self._pool_size}, "
            f"ort_threads={num_threads}, feature_threads={feature_num_threads}"
        )

    @property
    def pool_size(self) -> int:
        """worker 进程数量。"""
        return self._pool_size

    def submit_waveform(
        self, waveform: np.ndarray, sample_rate: int
    ) -> "Future[np.ndarray]":
        """提交波形推理任务，返回可等待的 Future。"""
        return self._executor.submit(_extract_in_worker, waveform, sample_rate)

    def extract_waveform(
        self, waveform: np.ndarray, sample_rate: int, timeout: Optional[float] = None
    ) -> np.ndarray:
        """同步提取声纹特征（阻塞等待 worker 结果）。"""
        future = self.submit_waveform(waveform, sample_rate)
        return future.result(timeout=timeout)

    def warmup(self, timeout: float = 120.0) -> None:
        """向每个 worker 派发一次预热任务，确保全部进程完成模型加载。"""
        warmup_waveform = np.zeros(16000, dtype=np.float32)
        futures = [
            self.submit_waveform(warmup_waveform, 16000)
            for _ in range(self._pool_size * 2)
        ]
        for future in futures:
            future.result(timeout=timeout)
        logger.info("声纹推理进程池预热完成")

    def shutdown(self, wait: bool = True) -> None:
        """关闭进程池并回收 worker 进程。"""
        self._executor.shutdown(wait=wait, cancel_futures=True)
        logger.info("声纹推理进程池已关闭")
