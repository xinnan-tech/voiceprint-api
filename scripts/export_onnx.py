"""将 ModelScope CAM++ 声纹模型导出为 ONNX。

用法（voiceprint 环境）：
    python scripts/export_onnx.py [--output data/models/campplus_cn_3dspeaker.onnx]

导出内容仅包含 CAMPPlus embedding 网络（输入为均值归一化后的 80 维 Fbank，
形状 [B, T, 80]，时间维动态），Kaldi Fbank 特征提取仍由 torch/torchaudio
在推理进程内完成，保证与 ModelScope 原管线特征完全一致。

导出后自动用随机 Fbank 对比 PyTorch 与 ONNX Runtime 输出的余弦相似度，
低于 0.9999 视为导出失败。
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

MODEL_ID = "iic/speech_campplus_sv_zh-cn_3dspeaker_16k"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "models" / "campplus_cn_3dspeaker.onnx"
MIN_COSINE_SIMILARITY = 0.9999


def export_onnx(output_path: Path) -> None:
    """加载 ModelScope CAM++ 模型并导出为动态时间维的 ONNX 文件。"""
    from modelscope.pipelines import pipeline
    from modelscope.utils.constant import Tasks

    torch.set_num_threads(4)
    sv_pipeline = pipeline(
        task=Tasks.speaker_verification, model=MODEL_ID, device="cpu"
    )
    embedding_model = sv_pipeline.model.embedding_model
    embedding_model.eval()

    feat_dim = sv_pipeline.model.feature_dim
    dummy_features = torch.randn(1, 200, feat_dim)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        embedding_model,
        dummy_features,
        str(output_path),
        input_names=["features"],
        output_names=["embedding"],
        dynamic_axes={"features": {0: "batch", 1: "time"}, "embedding": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"ONNX 模型已导出: {output_path}")
    verify_onnx(embedding_model, output_path, feat_dim)


def verify_onnx(embedding_model, output_path: Path, feat_dim: int) -> None:
    """用多组随机 Fbank 验证 ONNX 输出与 PyTorch 输出的余弦相似度。"""
    import onnxruntime as ort

    session = ort.InferenceSession(
        str(output_path), providers=["CPUExecutionProvider"]
    )
    rng = np.random.default_rng(42)
    for time_steps in (100, 298, 1000):
        features = rng.standard_normal((1, time_steps, feat_dim)).astype(np.float32)
        with torch.no_grad():
            torch_embedding = embedding_model(torch.from_numpy(features)).numpy()[0]
        onnx_embedding = session.run(
            ["embedding"], {"features": features}
        )[0][0]
        cosine_similarity = float(
            np.dot(torch_embedding, onnx_embedding)
            / (np.linalg.norm(torch_embedding) * np.linalg.norm(onnx_embedding))
        )
        print(f"T={time_steps}: 余弦相似度 = {cosine_similarity:.8f}")
        if cosine_similarity < MIN_COSINE_SIMILARITY:
            raise RuntimeError(
                f"ONNX 导出校验失败: 相似度 {cosine_similarity} < {MIN_COSINE_SIMILARITY}"
            )
    print("ONNX 导出校验通过")


def main() -> None:
    """解析命令行参数并执行导出。"""
    parser = argparse.ArgumentParser(description="导出 CAM++ 声纹模型为 ONNX")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"ONNX 输出路径，默认 {DEFAULT_OUTPUT}",
    )
    args = parser.parse_args()
    export_onnx(args.output)


if __name__ == "__main__":
    main()
