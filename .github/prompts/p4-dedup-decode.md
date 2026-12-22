# P4：合并音频校验与解码，消除重复 sf.read

## 背景

注册接口当前先 `validate_audio_file(audio_bytes)`（写临时文件 + sf.read 解码一次 + finally 删除），随后 `register_voiceprint → ensure_16k_wav` 再写临时文件 + sf.read 解码一次。同一份音频被完整解码两遍，纯属重复 CPU 与 I/O 开销。

## 改动范围

| 文件 | 操作 |
|---|---|
| app/utils/audio_utils.py | 新增 decode_and_validate(audio_bytes) -> np.ndarray：内存解码 + 校验一步完成；validate_audio_file 保留为薄包装（兼容旧调用） |
| app/api/v1/voiceprint.py | register 接口改调 decode_and_validate，校验失败抛 400；解码结果向下传递（P2 落地后直接传波形；P2 前暂存内存不重复解码） |
| app/services/voiceprint_service.py | register_voiceprint 增加可选参数 preloaded_audio: Optional[np.ndarray]，有则跳过内部解码 |

## 实现

```python
def decode_and_validate(self, audio_bytes: bytes) -> np.ndarray:
    """内存解码并校验音频（时长 0.5~30 秒、采样率 ≥8000），返回原始采样率波形。

    Raises:
        ValueError: 音频无效（空数据、采样率过低、时长越界、解码失败）。
    """
    import io

    try:
        data, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    except (sf.LibsndfileError, RuntimeError) as exc:
        raise ValueError(f"音频解码失败: {exc}") from exc
    if len(data) == 0:
        raise ValueError("音频文件为空")
    if sample_rate < 8000:
        raise ValueError(f"采样率过低: {sample_rate}Hz")
    duration = len(data) / sample_rate
    if duration < 0.5:
        raise ValueError(f"音频时长过短: {duration:.2f}秒")
    if duration > 30:
        raise ValueError(f"音频时长过长: {duration:.2f}秒")
    return data
```

API 层：

```python
try:
    decoded_audio = audio_processor.decode_and_validate(audio_bytes)
except ValueError as exc:
    raise HTTPException(status_code=400, detail=f"无效的音频文件: {exc}")
```

## 校验规则对齐

与旧 validate_audio_file 完全一致：非空、sr ≥ 8000、0.5s ≤ 时长 ≤ 30s。旧实现异常吞掉返回 False，新实现抛 ValueError 携带原因，API 层 400 detail 更可读（对外行为仍是 400）。

## 分阶段策略

- 阶段一（本项独立落地）：API 层用 decode_and_validate 替换 validate_audio_file；register_voiceprint 接受 preloaded_audio 避免二次解码。identify 接口当前无校验，可顺带补上同一校验，需评审确认是否收紧行为（默认不补，保持行为不变）。
- 阶段二（P2）：preloaded_audio 直接演进为全内存链路，临时文件彻底消失。

## 测试

1. 合法音频：返回波形与 sf.read 直接结果一致。
2. 空音频/低采样率/过短/过长/损坏字节：分别抛 ValueError，API 返回 400。
3. 注册全流程 sf.read 调用次数从 2 降为 1（mock 计数断言）。
4. 现有测试全绿。

## 风险

低。identify 是否补校验需产品确认（默认不补）；其余为纯内部优化，回退即还原调用点。
