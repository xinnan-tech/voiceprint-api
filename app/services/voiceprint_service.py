import base64
import io
import os
import re
import numpy as np
from pydantic import BaseModel
import torch
import time
import threading
from datetime import timedelta
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from ..core.config import settings
from ..core.logger import get_logger
from ..database.models import VoicePrint
from ..database.voiceprint_db import voiceprint_db
from ..utils.audio_utils import audio_processor
from ..utils.time_utils import current_timezone_now

logger = get_logger(__name__)


@dataclass
class VoiceprintRegisterResult:
    """声纹注册执行结果。"""

    success: bool
    real_speaker_id: Optional[str] = None

class SpeakerRead(BaseModel):
    """说话人信息响应模型"""

    speaker_id: str
    """说话人ID"""

    is_temp: bool
    """是否临时声纹"""

    real_speaker_id: Optional[str] = None
    """关联的真实说话人ID（如果是临时声纹且已关联）"""


class VoiceprintService:
    """声纹识别服务类"""

    def __init__(self, initialize_pipeline: bool = True):
        self._pipeline = None
        self._inference_pool = None
        self._inference_backend = settings.inference_backend
        self.similarity_threshold = settings.similarity_threshold
        self.sample_similarity_threshold = settings.sample_similarity_threshold
        self.temp_voiceprint_retention_days = settings.temp_voiceprint_retention_days
        self._pipeline_lock = threading.Lock()  # 添加线程锁
        if initialize_pipeline:
            if self._inference_backend == "onnx_pool":
                self._init_inference_pool()
            else:
                self._configure_torch_threads()
                self._init_pipeline()
                self._warmup_model()  # 添加模型预热

    def _init_inference_pool(self) -> None:
        """初始化 ONNX spawn 推理进程池并完成预热。

        ONNX 模型缺失或进程池启动失败时回退到 ModelScope 原管线，
        保证服务可用性优先。
        """
        from .inference_pool import VoiceprintInferencePool

        start_time = time.time()
        logger.start("初始化 ONNX 声纹推理进程池")
        onnx_path = Path(settings.onnx_model_path)
        try:
            self._inference_pool = VoiceprintInferencePool(
                onnx_path=onnx_path,
                pool_size=settings.inference_pool_size,
                num_threads=settings.onnx_num_threads,
                feature_num_threads=1,
            )
            self._inference_pool.warmup()
            init_time = time.time() - start_time
            logger.complete("ONNX 声纹推理进程池初始化", init_time)
        except (OSError, ValueError, RuntimeError, FileNotFoundError) as exc:
            logger.warning(f"ONNX 推理进程池初始化失败，回退 ModelScope 管线: {exc}")
            if self._inference_pool is not None:
                self._inference_pool.shutdown(wait=False)
                self._inference_pool = None
            self._inference_backend = "modelscope"
            self._configure_torch_threads()
            self._init_pipeline()
            self._warmup_model()

    def shutdown(self) -> None:
        """释放推理进程池资源（应用退出时调用）。"""
        if self._inference_pool is not None:
            self._inference_pool.shutdown(wait=True)
            self._inference_pool = None

    def _configure_torch_threads(self) -> None:
        """按配置设置 PyTorch CPU 线程数，避免默认满核抢占导致推理变慢。"""
        num_threads = settings.torch_num_threads
        torch.set_num_threads(num_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # interop 线程池只能设置一次，重复初始化时忽略
            logger.debug("torch interop 线程数已设置，跳过重复配置")
        logger.info(f"PyTorch 推理线程数: {num_threads}")

    def _init_pipeline(self) -> None:
        """初始化声纹识别模型"""
        start_time = time.time()
        logger.start("初始化声纹识别模型")

        try:
            # 检查CUDA可用性
            if torch.cuda.is_available():
                device = "gpu"
                logger.info(f"使用GPU设备: {torch.cuda.get_device_name(0)}")
            else:
                device = "cpu"
                logger.info("使用CPU设备")

            logger.info("开始加载模型: iic/speech_campplus_sv_zh-cn_3dspeaker_16k")
            self._pipeline = pipeline(
                task=Tasks.speaker_verification,
                model="iic/speech_campplus_sv_zh-cn_3dspeaker_16k",
                device=device,
            )

            init_time = time.time() - start_time
            logger.complete("初始化声纹识别模型", init_time)
        except Exception as e:
            init_time = time.time() - start_time
            logger.fail(f"声纹模型加载失败，耗时: {init_time:.3f}秒，错误: {e}")
            raise

    def _warmup_model(self) -> None:
        """模型预热，避免第一次推理的延迟"""
        start_time = time.time()
        logger.start("开始模型预热")

        try:
            # 预热librosa重采样组件
            logger.debug("预热librosa重采样组件...")
            import librosa
            import soundfile as sf
            import tempfile

            # 生成一个更真实的测试音频（1秒的随机音频，模拟真实语音）
            sample_rate = 16000
            duration = 1.0  # 1秒
            samples = int(sample_rate * duration)

            # 生成随机音频数据，模拟真实语音
            np.random.seed(42)  # 固定随机种子，确保可重现
            test_audio = (
                np.random.randn(samples).astype(np.float32) * 0.1
            )  # 小幅度随机音频

            # 创建不同采样率的音频文件进行预热
            test_rates = [8000, 22050, 44100, 16000]  # 测试不同采样率

            for test_rate in test_rates:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmpf:
                    # 生成测试采样率的音频
                    test_samples = int(test_rate * duration)
                    test_audio_resampled = librosa.resample(
                        test_audio, orig_sr=sample_rate, target_sr=test_rate
                    )
                    sf.write(tmpf.name, test_audio_resampled, test_rate)
                    temp_audio_path = tmpf.name

                try:
                    # 使用音频处理器处理这个文件（预热音频处理流程）
                    with open(temp_audio_path, "rb") as f:
                        audio_bytes = f.read()

                    # 预热音频处理
                    processed_path = audio_processor.ensure_16k_wav(audio_bytes)

                    # 预热模型推理
                    with self._pipeline_lock:
                        result = self._pipeline([processed_path], output_emb=True)
                        emb = self._to_numpy(result["embs"][0]).astype(np.float32)
                        logger.debug(
                            f"模型预热完成 ({test_rate}Hz -> 16kHz)，特征维度: {emb.shape}"
                        )

                    # 清理处理后的文件
                    audio_processor.cleanup_temp_file(processed_path)

                finally:
                    # 清理临时文件
                    import os

                    if os.path.exists(temp_audio_path):
                        os.unlink(temp_audio_path)

            warmup_time = time.time() - start_time
            logger.complete("模型预热完成", warmup_time)

        except Exception as e:
            warmup_time = time.time() - start_time
            logger.warning(f"模型预热失败，耗时: {warmup_time:.3f}秒，错误: {e}")
            # 预热失败不影响服务启动，只记录警告

    def _to_numpy(self, x) -> np.ndarray:
        """
        将torch tensor或其他类型转为numpy数组

        Args:
            x: 输入数据

        Returns:
            np.ndarray: numpy数组
        """
        return x.cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

    def _extract_voiceprint_via_pool(self, audio_path: str) -> np.ndarray:
        """通过 ONNX 进程池提取声纹特征，主进程只做解码与派发。"""
        import soundfile as sf

        waveform, sample_rate = sf.read(audio_path, dtype="float32")
        if waveform.ndim == 2:
            waveform = waveform[:, 0]
        return self._inference_pool.extract_waveform(
            np.ascontiguousarray(waveform, dtype=np.float32), sample_rate
        )

    def _extract_voiceprint_from_audio(
        self,
        audio_bytes: bytes,
        decoded_audio: Optional[Tuple[np.ndarray, int]],
    ) -> Optional[np.ndarray]:
        """内存归一化后直传进程池提取声纹，全程免落盘。

        进程池不可用（ModelScope 回退模式）时返回 None，
        由调用方走原有临时文件链路。

        Args:
            audio_bytes: 音频字节数据
            decoded_audio: 接口层已解码校验的(波形数据, 采样率)

        Returns:
            Optional[np.ndarray]: 声纹特征向量；进程池不可用时返回 None
        """
        if self._inference_pool is None:
            return None
        waveform, sample_rate = audio_processor.normalize_to_16k_mono(
            audio_bytes, decoded_audio=decoded_audio
        )
        return self._inference_pool.extract_waveform(waveform, sample_rate)

    def extract_voiceprint(self, audio_path: str) -> np.ndarray:
        """
        从音频文件中提取声纹特征

        Args:
            audio_path: 音频文件路径

        Returns:
            np.ndarray: 声纹特征向量
        """
        start_time = time.time()
        logger.start(f"提取声纹特征，音频文件: {audio_path}")

        if self._inference_pool is not None:
            try:
                emb = self._extract_voiceprint_via_pool(audio_path)
                total_time = time.time() - start_time
                logger.complete(f"提取声纹特征，维度: {emb.shape}", total_time)
                return emb
            except (OSError, ValueError, RuntimeError) as exc:
                total_time = time.time() - start_time
                logger.fail(
                    f"声纹特征提取失败，总耗时: {total_time:.3f}秒，错误: {exc}"
                )
                raise

        try:
            # 使用线程锁确保模型推理的线程安全
            with self._pipeline_lock:
                pipeline_start = time.time()
                logger.debug("开始模型推理...")

                # 检查pipeline是否可用
                if self._pipeline is None:
                    raise RuntimeError("声纹模型未初始化")

                result = self._pipeline([audio_path], output_emb=True)
                pipeline_time = time.time() - pipeline_start
                logger.debug(f"模型推理完成，耗时: {pipeline_time:.3f}秒")

            convert_start = time.time()
            emb = self._to_numpy(result["embs"][0]).astype(np.float32)
            convert_time = time.time() - convert_start
            logger.debug(f"数据转换完成，耗时: {convert_time:.3f}秒")

            total_time = time.time() - start_time
            logger.complete(f"提取声纹特征，维度: {emb.shape}", total_time)
            return emb
        except Exception as e:
            total_time = time.time() - start_time
            logger.fail(f"声纹特征提取失败，总耗时: {total_time:.3f}秒，错误: {e}")
            raise

    def calculate_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        计算两个声纹特征的相似度

        Args:
            emb1: 声纹特征1
            emb2: 声纹特征2

        Returns:
            float: 相似度分数 (0-1)
        """
        try:
            # 使用余弦相似度
            similarity = np.dot(emb1, emb2) / (
                np.linalg.norm(emb1) * np.linalg.norm(emb2)
            )
            return float(similarity)
        except Exception as e:
            logger.error(f"相似度计算失败: {e}")
            return 0.0

    def calculate_similarities(
        self, emb: np.ndarray, candidate_embs: Dict[str, np.ndarray]
    ) -> Dict[str, float]:
        """
        批量计算查询声纹与候选声纹的余弦相似度（矩阵化，一次算完）。

        Args:
            emb: 查询声纹特征向量
            candidate_embs: 候选说话人ID到特征向量的映射

        Returns:
            Dict[str, float]: 说话人ID到相似度分数的映射
        """
        if not candidate_embs:
            return {}

        speaker_names = list(candidate_embs.keys())
        query_vector = np.asarray(emb, dtype=np.float32)
        query_norm = float(np.linalg.norm(query_vector))
        if query_norm == 0.0:
            return {speaker_name: 0.0 for speaker_name in speaker_names}

        try:
            candidate_matrix = np.stack(
                [
                    np.asarray(candidate_embs[speaker_name], dtype=np.float32)
                    for speaker_name in speaker_names
                ]
            )
        except ValueError as stack_error:
            # 候选向量维度不一致时回退为逐个计算
            logger.warning(f"候选声纹维度不一致，回退逐个计算: {stack_error}")
            return {
                speaker_name: self.calculate_similarity(
                    query_vector, candidate_embs[speaker_name]
                )
                for speaker_name in speaker_names
            }

        candidate_norms = np.linalg.norm(candidate_matrix, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = candidate_matrix @ query_vector / (candidate_norms * query_norm)
        scores = np.where(candidate_norms == 0.0, 0.0, scores)
        scores = np.nan_to_num(scores, nan=0.0)
        return {
            speaker_name: float(score)
            for speaker_name, score in zip(speaker_names, scores)
        }

    def _resolve_root_speaker_id(
        self,
        speaker_id: str,
        real_speaker_map: Dict[str, str],
        resolved_speaker_map: Optional[Dict[str, str]] = None,
        max_backtrack_count: int = 10,
    ) -> str:
        """沿 real_speaker_id 链路向上解析顶层说话人ID。"""
        current_speaker_id = speaker_id
        visited_speaker_ids = set()
        traversed_speaker_ids: List[str] = []
        resolved_speaker_map = resolved_speaker_map or {}

        while True:
            if len(traversed_speaker_ids) >= max_backtrack_count:
                logger.warning(
                    "real_speaker_id 回溯次数超过上限，"
                    f"speaker_id: {speaker_id}, max_backtrack_count: {max_backtrack_count}"
                )
                root_speaker_id = current_speaker_id
                break

            cached_root_speaker_id = resolved_speaker_map.get(current_speaker_id)
            if cached_root_speaker_id:
                root_speaker_id = cached_root_speaker_id
                break

            if current_speaker_id in visited_speaker_ids:
                logger.warning(
                    f"检测到 real_speaker_id 循环引用，speaker_id: {speaker_id}"
                )
                root_speaker_id = current_speaker_id
                break

            visited_speaker_ids.add(current_speaker_id)
            traversed_speaker_ids.append(current_speaker_id)

            parent_speaker_id = real_speaker_map.get(current_speaker_id)
            if not parent_speaker_id:
                _, fetched_real_speaker_map = voiceprint_db.get_voiceprints(
                    [current_speaker_id],
                    0,
                    1,
                )
                parent_speaker_id = fetched_real_speaker_map.get(current_speaker_id)
                if parent_speaker_id:
                    real_speaker_map[current_speaker_id] = parent_speaker_id
                else:
                    root_speaker_id = current_speaker_id
                    break

            if parent_speaker_id == current_speaker_id:
                root_speaker_id = current_speaker_id
                break

            current_speaker_id = parent_speaker_id

        for traversed_speaker_id in traversed_speaker_ids:
            resolved_speaker_map[traversed_speaker_id] = root_speaker_id

        return root_speaker_id

    def _find_real_speaker_id(
        self,
        emb: np.ndarray,
        candidate_speaker_ids: Optional[List[str]],
        exclude_speaker_id: Optional[str],
    ) -> Optional[str]:
        """从候选正式声纹中匹配真实说话人。"""
        if not candidate_speaker_ids:
            return None

        voiceprints, real_speaker_map = voiceprint_db.get_voiceprints(
            candidate_speaker_ids,
            0,
            max(1, len(candidate_speaker_ids)),
            is_temp=False,
        )
        if not voiceprints:
            return None

        filtered_voiceprints = {
            candidate_speaker_id: candidate_emb
            for candidate_speaker_id, candidate_emb in voiceprints.items()
            if candidate_speaker_id != exclude_speaker_id
        }
        similarity_scores = self.calculate_similarities(emb, filtered_voiceprints)
        matched_speakers = [
            (candidate_speaker_id, similarity)
            for candidate_speaker_id, similarity in similarity_scores.items()
            if similarity >= self.sample_similarity_threshold
        ]

        sorted_speakers = sorted(matched_speakers, key=lambda x: x[1], reverse=True)
        if sorted_speakers:
            matched_speaker_id = self._resolve_root_speaker_id(
                sorted_speakers[0][0],
                real_speaker_map,
            )
        else:
            matched_speaker_id = None
        return matched_speaker_id

    def register_voiceprint(
        self,
        speaker_id: str,
        audio_bytes: bytes,
        *,
        is_temp: bool = True,
        candidate_speaker_ids: Optional[List[str]] = None,
        decoded_audio: Optional[Tuple[np.ndarray, int]] = None,
    ) -> VoiceprintRegisterResult:
        """
        注册声纹

        Args:
            speaker_id: 说话人ID
            audio_bytes: 音频字节数据
            is_temp: 是否保存为临时声纹
            candidate_speaker_ids: 自动关联时使用的候选说话人ID列表
            decoded_audio: 接口层已解码校验的(波形数据, 采样率)，避免重复解码

        Returns:
            VoiceprintRegisterResult: 注册是否成功及自动关联结果
        """
        audio_path = None
        try:
            # 简化音频验证，只做基本检查
            if len(audio_bytes) < 1000:  # 文件太小
                logger.warning(f"音频文件过小: {speaker_id}")
                return VoiceprintRegisterResult(success=False)

            # 提取声纹特征：进程池可用时内存直传，免临时文件读写
            if self._inference_pool is not None:
                import soundfile as sf

                # 归一化一次，推理与存储复用同一波形
                waveform, sample_rate = audio_processor.normalize_to_16k_mono(
                    audio_bytes, decoded_audio=decoded_audio
                )
                emb = self._inference_pool.extract_waveform(waveform, sample_rate)
                wav_buffer = io.BytesIO()
                sf.write(wav_buffer, waveform, sample_rate, format="WAV")
                normalized_audio_bytes = wav_buffer.getvalue()
            else:
                audio_path = audio_processor.ensure_16k_wav(
                    audio_bytes, decoded_audio=decoded_audio
                )
                emb = self.extract_voiceprint(audio_path)
                normalized_audio_bytes = Path(audio_path).read_bytes()

            # 获取真实说话人ID（如果候选列表提供了）
            real_speaker_id = self._find_real_speaker_id(
                emb, candidate_speaker_ids, speaker_id
            )

            # 保存到数据库
            success = voiceprint_db.save_voiceprint(
                speaker_id, emb,
                is_temp=is_temp,
                real_speaker_id=real_speaker_id,
                audio_bytes=normalized_audio_bytes,
            )

            if success:
                logger.info(
                    f"声纹注册成功: {speaker_id}, 自动关联: {real_speaker_id or '无'}"
                )
            else:
                logger.error(f"声纹注册失败: {speaker_id}")

            return VoiceprintRegisterResult(
                success=success,
                real_speaker_id=real_speaker_id,
            )

        except Exception as e:
            logger.error(f"声纹注册异常 {speaker_id}: {e}")
            return VoiceprintRegisterResult(success=False)
        finally:
            # 清理临时文件
            if audio_path:
                audio_processor.cleanup_temp_file(audio_path)

    def identify_voiceprint(
        self, speaker_ids: List[str],
        audio_bytes: bytes,
        top_k: int = 3,
        decoded_audio: Optional[Tuple[np.ndarray, int]] = None,
    ) -> List[Tuple[str, float]]:
        """
        识别声纹

        Args:
            speaker_ids: 候选说话人ID列表
            audio_bytes: 音频字节数据
            decoded_audio: 接口层已解码校验的(波形数据, 采样率)，避免重复解码

        Returns:
            List[Tuple[str, float]]: 按分数降序排列的前top_k条评估结果
        """
        start_time = time.time()
        logger.info(f"开始声纹识别流程，候选说话人数量: {len(speaker_ids)}")

        audio_path = None
        try:
            # 简化音频验证
            if len(audio_bytes) < 1000:
                logger.warning("音频文件过小")
                return []

            # 提取声纹特征：进程池可用时内存直传，免临时文件读写
            extract_start = time.time()
            logger.debug("开始提取声纹特征...")
            test_emb = self._extract_voiceprint_from_audio(
                audio_bytes, decoded_audio
            )
            if test_emb is None:
                audio_path = audio_processor.ensure_16k_wav(
                    audio_bytes, decoded_audio=decoded_audio
                )
                test_emb = self.extract_voiceprint(audio_path)
            extract_time = time.time() - extract_start
            logger.debug(f"声纹特征提取完成，耗时: {extract_time:.3f}秒")

            # 获取候选声纹特征
            db_query_start = time.time()
            logger.debug("开始查询数据库获取候选声纹特征...")
            max_limit = 100 # 每次查询的最大记录数
            curr_offset = 0
            voiceprints = {}
            real_speaker_map = {}
            while True:
                batch_voiceprints, batch_real_speaker_map = voiceprint_db.get_voiceprints(
                    speaker_ids, curr_offset, max_limit
                )
                if not batch_voiceprints:
                    break
                voiceprints.update(batch_voiceprints)
                real_speaker_map.update(batch_real_speaker_map)
                if len(batch_voiceprints) < max_limit:
                    break  # 已经查询完所有记录
                curr_offset += max_limit

            db_query_time = time.time() - db_query_start
            logger.debug(
                f"数据库查询完成，获取到{len(voiceprints)}个声纹特征，耗时: {db_query_time:.3f}秒"
            )

            if not voiceprints:
                logger.info("未找到候选说话人声纹")
                return []

            # 计算相似度
            similarity_start = time.time()
            logger.debug("开始计算相似度...")
            similarities = {}
            resolved_speaker_map = {}
            similarity_scores = self.calculate_similarities(test_emb, voiceprints)
            for name, similarity in similarity_scores.items():
                if similarity >= self.similarity_threshold:
                    resolved_speaker_id = self._resolve_root_speaker_id(
                        real_speaker_map.get(name, name),
                        real_speaker_map,
                        resolved_speaker_map,
                    )
                    previous_similarity = similarities.get(resolved_speaker_id)
                    if (
                        previous_similarity is None
                        or similarity > previous_similarity
                    ):
                        similarities[resolved_speaker_id] = similarity

            # 记录相似度计算耗时和结果数量
            similarity_time = time.time() - similarity_start
            logger.debug(
                f"相似度计算完成，共计算{len(similarities)}个，耗时: {similarity_time:.3f}秒"
            )

            # 找到最佳匹配
            if not similarities:
                return []

            # 生成前top_k个候选（按分数降序）
            sorted_candidates = sorted(
                similarities.items(), key=lambda item: item[1], reverse=True
            )
            effective_top_k = max(1, top_k)
            top_candidates = sorted_candidates[:effective_top_k]

            # 记录最佳匹配结果
            match_name, match_score = top_candidates[0]

            # 检查是否超过阈值
            if match_score < self.similarity_threshold:
                logger.info(
                    f"未识别到说话人，最高分: {match_score:.4f}，阈值: {self.similarity_threshold}"
                )
                total_time = time.time() - start_time
                logger.info(f"声纹识别流程完成，总耗时: {total_time:.3f}秒")
                return top_candidates

            total_time = time.time() - start_time
            logger.info(
                f"识别到说话人: {match_name}, 分数: {match_score:.4f}, TopK: {len(top_candidates)}, 总耗时: {total_time:.3f}秒"
            )
            self.touch_voiceprints([speaker_id for speaker_id, _ in top_candidates])
            return top_candidates

        except Exception as e:
            total_time = time.time() - start_time
            logger.error(f"声纹识别异常，总耗时: {total_time:.3f}秒，错误: {e}")
            raise e
        finally:
            # 清理临时文件
            cleanup_start = time.time()
            if audio_path:
                audio_processor.cleanup_temp_file(audio_path)
            cleanup_time = time.time() - cleanup_start
            logger.debug(f"临时文件清理完成，耗时: {cleanup_time:.3f}秒")

    def delete_voiceprint(self, speaker_id: str) -> bool:
        """
        删除声纹

        Args:
            speaker_id: 说话人ID

        Returns:
            bool: 删除是否成功
        """
        return voiceprint_db.delete_voiceprint(speaker_id)

    def get_voiceprint_count(self, speaker_ids: Optional[List[str]] = None) -> int:
        """
        获取声纹总数

        Args:
            speaker_ids: 说话人ID列表（可选）

        Returns:
            int: 声纹总数
        """
        start_time = time.time()
        logger.info("开始获取声纹总数...")

        try:
            count = voiceprint_db.count_voiceprints(speaker_ids)
            total_time = time.time() - start_time
            logger.info(f"声纹总数获取完成: {count}，耗时: {total_time:.3f}秒")
            return count
        except Exception as e:
            total_time = time.time() - start_time
            logger.error(f"获取声纹总数失败，总耗时: {total_time:.3f}秒，错误: {e}")
            raise

    def get_voiceprint_list(
        self, speaker_ids: Optional[List[str]] = None,
        offset: int = 0, limit: int = 100
    ) -> List[SpeakerRead]:
        """
        获取声纹列表

        Args:
            speaker_ids: 说话人ID列表（可选）

        Returns:
            List[SpeakerRead]: 说话人信息列表
        """
        start_time = time.time()
        logger.info("开始获取声纹列表...")

        try:
            speaker_records = voiceprint_db.list_speaker_records(
                speaker_ids,
                offset,
                limit,
            )
            total_time = time.time() - start_time
            logger.info(
                f"声纹列表获取完成，共{len(speaker_records)}个，耗时: {total_time:.3f}秒"
            )
            return [
                self._build_speaker_read(speaker_record)
                for speaker_record in speaker_records
            ]
        except Exception as e:
            total_time = time.time() - start_time
            logger.error(f"获取声纹列表失败，总耗时: {total_time:.3f}秒，错误: {e}")
            raise

    def get_voiceprint(self, speaker_id: str) -> Optional[SpeakerRead]:
        """获取单个说话人信息。"""
        start_time = time.time()
        logger.info(f"开始获取单个说话人信息: {speaker_id}")

        try:
            speaker_record = voiceprint_db.get_speaker_record(speaker_id)
            total_time = time.time() - start_time
            if speaker_record is None:
                logger.info(
                    f"未找到说话人信息: {speaker_id}，耗时: {total_time:.3f}秒"
                )
                return None

            logger.info(f"单个说话人信息获取完成，耗时: {total_time:.3f}秒")
            return self._build_speaker_read(speaker_record)
        except Exception as e:
            total_time = time.time() - start_time
            logger.error(
                f"获取单个说话人信息失败，总耗时: {total_time:.3f}秒，错误: {e}"
            )
            raise

    def get_voice_data(self, speaker_id: str) -> Optional[bytes]:
        """获取单个说话人的原始音频数据。"""
        start_time = time.time()
        logger.info(f"开始获取说话人音频数据: {speaker_id}")

        try:
            voice_data = voiceprint_db.get_speaker_voice_data(speaker_id)
            total_time = time.time() - start_time
            if voice_data is None:
                logger.info(f"未找到说话人音频数据: {speaker_id}，耗时: {total_time:.3f}秒")
                return None

            logger.info(
                f"说话人音频数据获取完成，speaker_id: {speaker_id}，耗时: {total_time:.3f}秒"
            )
            return voice_data
        except Exception as e:
            total_time = time.time() - start_time
            logger.error(
                f"获取说话人音频数据失败，总耗时: {total_time:.3f}秒，错误: {e}"
            )
            raise

    def _looks_like_base64_text(self, voice_data_text: str) -> bool:
        """判断文本是否为 base64 编码片段。"""
        compact_text = "".join(voice_data_text.split())
        if not compact_text or len(compact_text) % 4 != 0:
            return False
        return bool(re.fullmatch(r"[A-Za-z0-9+/]*={0,2}", compact_text))

    def _build_voice_data_uri(self, voice_data: Optional[bytes | str]) -> Optional[str]:
        """将音频数据转换为 Data URI，兼容 bytes 与历史字符串数据。"""
        if not voice_data:
            return None

        if isinstance(voice_data, str):
            normalized_text = voice_data.strip()
            if normalized_text.startswith("data:audio/"):
                return normalized_text
            if self._looks_like_base64_text(normalized_text):
                return f"data:audio/wav;base64,{''.join(normalized_text.split())}"
            encoded_text = base64.b64encode(normalized_text.encode("utf-8")).decode("ascii")
            return f"data:audio/wav;base64,{encoded_text}"

        voice_data_bytes = voice_data.tobytes() if isinstance(voice_data, memoryview) else bytes(voice_data)

        try:
            decoded_text = voice_data_bytes.decode("utf-8").strip()
        except UnicodeDecodeError:
            decoded_text = ""

        if decoded_text.startswith("data:audio/"):
            return decoded_text
        if decoded_text and self._looks_like_base64_text(decoded_text):
            return f"data:audio/wav;base64,{''.join(decoded_text.split())}"

        encoded_voice_data = base64.b64encode(voice_data_bytes).decode("ascii")
        return f"data:audio/wav;base64,{encoded_voice_data}"

    def _build_speaker_read(self, speaker_record: VoicePrint) -> SpeakerRead:
        """将数据库记录转换为接口响应模型。"""
        return SpeakerRead(
            speaker_id=speaker_record.speaker_id,
            is_temp=bool(speaker_record.is_temp),
            real_speaker_id=speaker_record.real_speaker_id,
        )

    def touch_voiceprints(self, speaker_ids: List[str]) -> int:
        """刷新指定说话人的最后使用时间。"""
        return voiceprint_db.touch_voiceprints(speaker_ids)

    def cleanup_expired_temp_voiceprints(self) -> int:
        """清理超过保留天数未使用的临时声纹。"""
        start_time = time.time()
        retention_days = self.temp_voiceprint_retention_days
        expire_before = current_timezone_now() - timedelta(days=retention_days)
        logger.info(
            f"开始清理过期临时声纹，保留天数: {retention_days}，截止时间: {expire_before.isoformat()}"
        )

        deleted_count = voiceprint_db.delete_expired_temp_voiceprints(expire_before)
        total_time = time.time() - start_time
        logger.info(
            f"过期临时声纹清理完成，删除数量: {deleted_count}，耗时: {total_time:.3f}秒"
        )
        return deleted_count

# 全局声纹服务实例
voiceprint_service = VoiceprintService(
    initialize_pipeline=os.environ.get("VOICEPRINT_SKIP_MODEL_INIT", "").lower()
    not in {"1", "true", "yes"}
)
