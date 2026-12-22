# voiceprint-api CPU 性能优化实施计划总览

> 生成日期：2026-12-21。所有数据来自本机实测（darwin/arm64，10 逻辑核，conda 环境 voiceprint，torch 2.10.0，3 秒 16kHz 音频）。
> 实施时先执行 `conda activate voiceprint`，依赖统一走 requirements.txt。

## 问题清单与优先级

| 编号 | 问题 | 实测证据 | 预期收益 | 计划文档 |
|---|---|---|---|---|
| P0 | 单进程 + 全局线程锁把推理串行化，多核闲置 | 10 线程并发推理加速比仅 0.94x；吞吐钉死约 39 次/秒 | 吞吐 3.8x（148 次/秒） | [p0-inference-pool.md](p0-inference-pool.md) |
| P1 | 相似度逐候选计算，未向量化 | 1000 候选：逐个 1.537ms vs 向量化 0.023ms（67.7x） | 候选量大时相似度阶段 CPU 降约 98% | [p1-vectorized-similarity.md](p1-vectorized-similarity.md) |
| P2 | 每次请求 2~3 次临时文件写读 | ensure_16k_wav 落盘→读回→重采样→写回→pipeline 再读 | 消除磁盘 I/O，降低延迟与 I/O 等待 | [p2-inmemory-audio.md](p2-inmemory-audio.md) |
| P3 | torch 线程配置不协调 | get_num_threads()=4 / interop=10 / 逻辑核 10；8 线程反而慢 33% | 稳定多核利用，消除环境差异 | [p3-torch-threads.md](p3-torch-threads.md) |
| P4 | 音频重复解码 | validate_audio_file 与 ensure_16k_wav 各 sf.read 一次 | 每请求省一次完整解码 | [p4-dedup-decode.md](p4-dedup-decode.md) |

## 关键实测结论（决定方案走向）

1. **PyTorch 多进程池对该模型无收益**：4 进程×2 线程吞吐 39.9/s、4 进程×1 线程 40.5/s、6 进程×1 线程 37.1/s，均与单进程基线 39.3/s 持平。campplus 模型太小（forward 约 26ms），PyTorch CPU 算子调度开销占主导。
2. **batch 推理无收益**：batch=4 均摊 28.3ms/条、batch=8 均摊 54.8ms/条，比单条更慢。
3. **ONNX Runtime 是正确路径**：导出特征与 PyTorch 余弦一致性 1.000000；单进程 4 线程 92.1/s，4 进程×2 线程 148.1/s（基线 3.8x）。
4. **modelscope pipeline 支持 numpy 数组直传**，结果与文件路径方式余弦一致性 1.000000，可彻底去掉临时文件。
5. **模型 forward 输入为原始波形 [N, T]**，fbank 在模型内部提取（Kaldi.fbank，num_mel_bins=80，默认参数）；fbank 本身仅 0.84ms。
6. **torch 2.10 导出 ONNX 必须显式 `dynamo=False`**（默认 dynamo 导出器要求 onnxscript，环境未装）。

## 实施顺序与依赖

```mermaid
graph LR
    P3["P3 torch线程配置（极低风险）"] --> P0
    P4["P4 合并音频解码（低风险）"] --> P2["P2 内存音频处理"]
    P2 --> P0["P0 ONNX进程池（核心改造）"]
    P1["P1 相似度向量化（独立）"] --> V["统一压测验收"]
    P0 --> V
```

- 第一批：P3 + P4 + P1（三项相互独立、改动小、可并行实施，各自带测试）。
- 第二批：P2（依赖 P4 的解码合并成果）。
- 第三批：P0（依赖 P2 的 numpy 波形接口；P3 的线程配置经验用于 worker 配比）。
- 收尾：统一并发压测 + 文档同步（doc/voiceprint-api.md）。

## 统一验收基线

- 功能回归：tests/ 下现有 4 个测试文件全部通过。
- 数值一致：改造前后同一音频的注册→识别分数偏差 ≤ 1e-4。
- 性能目标：本机吞吐 ≥ 120 次/秒（基线 39）；8 并发下 P99 延迟 < 200ms。
- GPU 路径：CUDA 可用时行为与改造前完全一致（冒烟验证）。
