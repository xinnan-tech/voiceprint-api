# P0：ONNX Runtime 多进程推理池改造

## 背景与实测依据

现状：`voiceprint_service.py` 所有推理走 `with self._pipeline_lock`，`start_server.py` 为 workers=1 单进程。实测 10 线程并发推理加速比 0.94x——torch CPU 推理在 Python 线程层面无法并行，全局锁串行化本身合理，但吞吐被钉死在约 39 次/秒。

**重要：纯 PyTorch 多进程方案已被实测否决**（4 进程×2 线程仅 1.02x）。正确路径是 ONNX Runtime 消除算子调度开销后再多进程扩展：

| 方案 | 吞吐（次/秒） | 相对基线 |
|---|---|---|
| 现状 PyTorch 单进程 4 线程 | 39.3 | 1.0x |
| PyTorch 4 进程×2 线程 | 39.9 | 1.02x |
| ONNX 1 进程×4 线程 | 92.1 | 2.3x |
| ONNX 2 进程×2 线程 | 128.6 | 3.3x |
| **ONNX 4 进程×2 线程（选定）** | **148.1** | **3.8x** |

数值安全性：ONNX 导出特征与 PyTorch 原模型余弦一致性 1.000000。

## 目标架构

- FastAPI 主进程不加载模型，只做编排；启动秒级完成。
- CPU 部署：spawn 进程池，每 worker 独立 ONNX session（intra_op=2），worker 数默认 min(4, cpu_count//2)。
- IPC 只传 numpy 波形（3 秒 16k float32 约 192KB，pickle 开销 <1ms）；fbank 在 worker 内做（0.84ms）。
- GPU 部署：`torch.cuda.is_available()` 时走现有 PyTorch pipeline + 锁路径，行为不变。
- 回退：ONNX 文件缺失或 onnxruntime 不可用时自动回退 PyTorch 路径，服务不中断。

## 文件级改动清单

| 文件 | 操作 | 内容 |
|---|---|---|
| scripts/export_onnx.py | 新增 | 一次性导出 + 一致性校验闸门 |
| app/services/inference_pool.py | 新增 | InferencePool：spawn 进程池 + worker 初始化 + submit + shutdown |
| app/services/voiceprint_service.py | 修改 | extract_voiceprint_from_audio 委托进程池；GPU 回退保留原路径；预热改为向池提交任务 |
| app/core/config.py | 修改 | 新增 inference 配置段读取 |
| voiceprint.yaml | 修改 | 新增 inference 配置段 |
| requirements.txt | 修改 | 增加 onnxruntime>=1.20.0 |
| requirements-dev.txt | 新增 | onnx（仅导出用） |
| Dockerfile | 修改 | 构建阶段执行导出脚本，ONNX 烧入镜像 |
| tests/test_inference_pool.py | 新增 | 并发正确性、特征一致性、崩溃恢复、回退路径 |
| doc/voiceprint-api.md | 修改 | 推理架构与配置说明 |

## 配置设计（voiceprint.yaml 新增段）

```yaml
inference:
  backend: auto          # auto | onnx_pool | torch；auto：CUDA 可用→torch，否则→onnx_pool
  onnx_model_path: data/campplus.onnx
  pool_workers: 4        # 0 表示自动：min(4, cpu_count // 2)
  worker_threads: 2      # 每个 ONNX session 的 intra_op 线程数
  task_timeout_seconds: 10
```

## 核心实现要点

### 1. 导出脚本 scripts/export_onnx.py

- 加载 modelscope pipeline，取 `pipe.model.embedding_model`（SpeakerVerificationCAMPPlus 内部的 CAMPPlus 网络）。
- 输入构造：`Kaldi.fbank(wav, num_mel_bins=80)` → 减均值 → `unsqueeze(0)` 得 [1, T, 80]。
- 导出参数（torch 2.10 必须显式 dynamo=False）：

```python
torch.onnx.export(
    emb_model, feat, onnx_path,
    input_names=["fbank"], output_names=["embedding"],
    dynamic_axes={"fbank": {0: "batch", 1: "time"}, "embedding": {0: "batch"}},
    opset_version=17,
    dynamo=False,
)
```

- 校验闸门：随机音频跑 PyTorch 与 ONNX 双后端，余弦 ≥ 0.9999 才写产物；否则非零退出。
- 产物 data/campplus.onnx 约 28MB；data/ 为挂载卷（./data:/app/data），天然持久化。

### 2. 推理池 app/services/inference_pool.py

```python
"""多进程 ONNX 声纹推理池。"""

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..core.config import settings
from ..core.logger import get_logger

logger = get_logger(__name__)

_worker_session = None
_worker_kaldi = None


def _init_worker(onnx_model_path: str, worker_threads: int) -> None:
    """子进程初始化：创建 ONNX session 并预热。"""
    global _worker_session, _worker_kaldi
    import onnxruntime as ort
    import torch
    import torchaudio.compliance.kaldi as kaldi

    torch.set_num_threads(1)  # fbank 单线程足够（实测 0.84ms）
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = worker_threads
    session_options.inter_op_num_threads = 1
    _worker_session = ort.InferenceSession(
        onnx_model_path, session_options, providers=["CPUExecutionProvider"]
    )
    _worker_kaldi = kaldi
    _extract_embedding_impl(np.zeros(16000, dtype=np.float32))


def _extract_embedding_impl(audio: np.ndarray) -> np.ndarray:
    """子进程内执行 fbank + ONNX 推理，返回 512 维特征。"""
    import torch

    waveform = torch.from_numpy(audio).unsqueeze(0)
    feature = _worker_kaldi.fbank(waveform, num_mel_bins=80)
    feature = (feature - feature.mean(dim=0, keepdim=True)).unsqueeze(0).numpy()
    embedding = _worker_session.run(None, {"fbank": feature})[0][0]
    return embedding.astype(np.float32)


class InferencePool:
    """声纹推理进程池，主进程通过 submit 派发 numpy 波形。"""

    def __init__(self) -> None:
        worker_count = settings.inference_pool_workers or min(4, (mp.cpu_count() or 2) // 2)
        onnx_path = Path(settings.inference_onnx_model_path)
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX 模型不存在: {onnx_path}，请先运行 scripts/export_onnx.py")
        start_time = time.time()
        self._executor = ProcessPoolExecutor(
            max_workers=worker_count,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker,
            initargs=(str(onnx_path), settings.inference_worker_threads),
        )
        warmup_audio = np.zeros(16000, dtype=np.float32)
        futures = [self._executor.submit(_extract_embedding_impl, warmup_audio)
                   for _ in range(worker_count * 2)]
        for future in futures:
            future.result(timeout=120)
        logger.complete(f"推理池启动（{worker_count} workers）", time.time() - start_time)

    def submit(self, audio: np.ndarray):
        """提交推理任务，返回 Future。"""
        return self._executor.submit(_extract_embedding_impl, audio)

    def shutdown(self) -> None:
        """关闭进程池。"""
        self._executor.shutdown(wait=True)
```

注意：worker 函数必须是模块级顶层函数（spawn pickle 要求）；initializer 内完成加载与预热，避免首请求冷启动。

### 3. 服务层接入

- `VoiceprintService.__init__`：backend 决策——CUDA 可用或 backend=torch → 现有 `_init_pipeline()`；否则创建 InferencePool，不加载 modelscope。
- 新增 `extract_voiceprint_from_audio(audio: np.ndarray)`：池路径 `future.result(timeout=…)`；GPU 路径保持 `_pipeline_lock` + numpy 直传。
- API 层用 `await run_in_executor(...)` 包同步调用，不阻塞事件循环。
- `_warmup_model` 池路径改为提交 worker_count×2 个预热任务（已在池构造中完成，可简化）。
- lifespan finally 中调用 `inference_pool.shutdown()`。

### 4. Dockerfile

构建阶段（builder）追加：安装 requirements-dev.txt → 执行 `python scripts/export_onnx.py`（需网络下载 modelscope 模型，构建机已有缓存可复用）→ 运行阶段 COPY 产物到 /app/data/campplus.onnx。运行时不再依赖 modelscope 下载。

## 实施批次与验收

| 批次 | 内容 | 验收 |
|---|---|---|
| ① | 导出脚本 + requirements + 配置段 | 导出成功，余弦校验 ≥ 0.9999 |
| ② | inference_pool.py + 单元测试 | 并发 16 任务与串行结果一致；kill worker 后池自动重建（ProcessPoolExecutor 默认行为需验证，必要时加健康检查重建逻辑） |
| ③ | service/API 接入 | 现有 4 个测试文件全绿；注册→识别端到端分数与改造前偏差 ≤ 1e-4 |
| ④ | 压测 + 文档 + Dockerfile | 本机吞吐 ≥ 120/s；8 并发 P99 < 200ms；GPU 回退冒烟通过 |

## 风险与回退

- 数值风险：实测余弦 1.000000 + 导出校验闸门；线上配置 backend: torch 一键回退。
- 内存：每 worker ONNX session 约 60~100MB RSS，4 worker 增量约 300MB，低于 4 份 PyTorch+modelscope（每份 500MB+）。
- 冷启动：ONNX 加载 <1s/worker，总启动约 2~3s。
- 生产核数差异：pool_workers: 0 自动适配；x86 服务器压测后定 4×2 或 8×1。
- 前置依赖：P2（numpy 波形接口）、P3（线程配置经验）。
