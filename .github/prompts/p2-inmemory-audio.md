# P2：音频处理去临时文件（内存化）

## 背景

`ensure_16k_wav` 当前流程：上传字节写临时文件 → sf.read 读回 → librosa 重采样 → sf.write 写回 → pipeline 再从文件读。一次请求 2~3 次磁盘写读。已实测 modelscope pipeline 支持 numpy 数组直传，结果与文件路径方式余弦一致性 1.000000，落盘完全多余。

## 前置依赖

P4（合并校验与解码）先行；本计划在其产物 `decode_and_validate` 基础上扩展。

## 改动范围

| 文件 | 操作 |
|---|---|
| app/utils/audio_utils.py | 新增 decode_to_16k_mono；ensure_16k_wav 标记 deprecated 并内部委托新函数（过渡期保留） |
| app/services/voiceprint_service.py | register/identify 改用 numpy 波形；注册保存的 audio_bytes 用内存编码 WAV |
| app/api/v1/voiceprint.py | 调用链改为 bytes → np.ndarray，不再产生临时路径 |

## 实现

```python
def decode_to_16k_mono(self, audio_bytes: bytes) -> np.ndarray:
    """内存解码音频并重采样为 16kHz 单声道 float32 波形，全程无临时文件。"""
    import io

    data, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)  # 多通道取均值（模型只支持单通道，取均值更正确）
    if sample_rate != self.target_sample_rate:
        data = librosa.resample(
            data, orig_sr=sample_rate, target_sr=self.target_sample_rate
        )
    return data.astype(np.float32)
```

注册时保存的规范化音频（voice_data 字段）改为内存编码：

```python
def encode_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """将波形编码为 WAV 字节（替代旧实现从临时文件 read_bytes）。"""
    import io

    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()
```

服务层：

- `register_voiceprint`：`audio = decode_to_16k_mono(audio_bytes)` → `emb = extract_voiceprint_from_audio(audio)` → `normalized_audio_bytes = encode_wav_bytes(audio, 16000)`。删除 audio_path 与 finally 清理逻辑。
- `identify_voiceprint`：同上，删除临时文件路径与清理计时。
- `extract_voiceprint(audio_path)` 保留为兼容包装（读文件→波形→新接口），供旧测试与脚本使用。

## 行为差异说明（需评审确认）

1. **多通道处理**：旧实现逐通道重采样后保留多通道写盘，模型侧实际按单通道处理；新实现显式取均值。对立体声输入特征可能有微小差异，需在测试中用真实立体声样本对比识别分数（预期偏差 < 1e-3）。
2. **WAV 编码格式**：旧实现 sf.write 默认 subtype 由输入决定；新实现固定 PCM_16，与 16k 语音场景匹配，存储体积可能变化。voice_data 仅用于回放，不影响特征。

## 测试

1. 8k/22.05k/44.1k/16k 四种采样率输入：decode_to_16k_mono 输出长度与采样率正确。
2. 立体声输入：输出为单声道，识别分数与旧实现偏差 < 1e-3。
3. 注册→get_voiceprint_audio 回放：WAV 可被 sf.read 正常解码。
4. 全流程无临时文件产生（断言 tmp_dir 文件数不变）。
5. 现有 4 个测试文件全绿。

## 验收与回退

- 验收：注册/识别端到端分数与改造前偏差 ≤ 1e-4（单声道输入）；tmp 目录零写入。
- 回退：ensure_16k_wav 过渡期保留，配置或代码还原调用点即可。
