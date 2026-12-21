# P3：显式配置 torch 线程数

## 背景与实测依据

当前未显式设置，环境默认 get_num_threads()=4、get_num_interop_threads()=10，与部署核数不匹配且随环境漂移。线程扫描实测（3 秒音频单次推理）：

| torch 线程数 | 单次耗时 | 串行吞吐 |
|---|---|---|
| 1 | 30.3ms | 33.0/s |
| 2 | 27.5ms | 36.3/s |
| 4 | 25.7ms | 38.8/s |
| 8 | 38.8ms | 25.8/s（负优化） |

结论：该模型 4 线程即饱和，更多线程因调度开销反而变慢。必须显式固定，避免不同部署环境表现不一致。

## 改动范围

| 文件 | 操作 |
|---|---|
| voiceprint.yaml / app/core/config.py | 新增 inference.torch_num_threads（默认 4，0=自动 min(4, cpu_count)） |
| app/services/voiceprint_service.py | _init_pipeline 开头显式 torch.set_num_threads；interop 保持默认（单推理场景无影响） |
| start_server.py / app/main.py | 进程入口处设置 OMP_NUM_THREADS 环境变量兜底（在 import torch 之前） |

## 实现

```python
def _configure_torch_threads() -> None:
    """按配置显式设置 torch 推理线程数，避免环境默认值漂移。"""
    import torch

    configured = settings.inference_torch_num_threads
    thread_count = configured or min(4, os.cpu_count() or 1)
    torch.set_num_threads(thread_count)
    logger.info(f"torch 推理线程数: {thread_count}")
```

在 `_init_pipeline` 加载模型前调用。注意 `set_num_interop_threads` 只能在并行工作启动前调用一次，本场景不改 interop，避免 RuntimeError。

## 与 P0 的关系

- P0 落地后 CPU 主路径为 ONNX（线程由 SessionOptions.intra_op_num_threads 控制，worker 内 torch.set_num_threads(1) 仅用于 fbank）。
- 本项仍独立有价值：GPU 回退路径、torch backend 模式、以及 P0 未实施期间立即生效。

## 测试与验收

1. 配置 torch_num_threads: 2 启动后断言 torch.get_num_threads() == 2。
2. 配置 0 时按 min(4, cpu_count) 自动取值。
3. 现有测试全绿；单次推理耗时不劣化（本机 4 线程约 26ms）。

## 风险

极低。仅显式化既有默认行为；回退即删除配置与调用。
