"""控制台专用接口路由。

挂载在 /voiceprint/console 下，供 app/html/dash.html 控制台页面使用。
与主接口共用服务层逻辑，但不要求 Bearer 鉴权（页面内令牌为可选项）。
"""

from typing import List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel

from ...core.logger import get_logger
from ...models.voiceprint import (
    VoiceprintCandidateScore,
    VoiceprintIdentifyResponse,
    VoiceprintRegisterResponse,
    VoiceprintSpeakerPageResponse,
)
from ...services.voiceprint_service import SpeakerRead, voiceprint_service
from ...utils.audio_utils import audio_processor
from .voiceprint import parse_speaker_ids

logger = get_logger(__name__)

router = APIRouter(prefix="/console")


class ConsoleSpeakerDetail(SpeakerRead):
    """控制台说话人详情模型，附带可直接播放的音频 Data URI。"""

    voice_data: Optional[str] = None
    """音频 Data URI，可直接赋值给前端音频标签的 src"""


def _parse_filter_speaker_ids(raw_speaker_id: Optional[str]) -> Optional[List[str]]:
    """解析控制台列表过滤参数，支持逗号分隔；未提供时返回 None 表示不过滤。"""
    if raw_speaker_id is None or not raw_speaker_id.strip():
        return None
    return parse_speaker_ids(raw_speaker_id, allow_empty=True) or None


@router.get(
    "/speakers",
    summary="控制台说话人列表",
    response_model=VoiceprintSpeakerPageResponse,
)
async def list_console_speakers(
    speaker_id: Optional[str] = Query(None, description="按说话人ID过滤，支持逗号分隔"),
    offset: int = Query(0, ge=0, description="分页起始位置"),
    limit: int = Query(100, ge=1, le=500, description="分页大小"),
):
    """获取控制台说话人列表。"""
    try:
        filter_speaker_ids = _parse_filter_speaker_ids(speaker_id)
        speaker_total = voiceprint_service.get_voiceprint_count(filter_speaker_ids)
        if speaker_total == 0:
            return VoiceprintSpeakerPageResponse(offset=offset, total=0, data=[])

        speaker_list = voiceprint_service.get_voiceprint_list(
            filter_speaker_ids, offset, limit
        )
        return VoiceprintSpeakerPageResponse(
            offset=offset,
            total=speaker_total,
            data=speaker_list,
        )
    except (OSError, ValueError) as exc:
        logger.error(f"控制台获取说话人列表失败: {exc}")
        raise HTTPException(status_code=500, detail=f"获取说话人列表失败: {exc}") from exc


@router.get(
    "/speakers/{speaker_id}",
    summary="控制台说话人详情",
    response_model=ConsoleSpeakerDetail,
)
async def get_console_speaker(speaker_id: str):
    """获取控制台单个说话人详情，voice_data 为可直接播放的 Data URI。"""
    try:
        speaker = voiceprint_service.get_voiceprint(speaker_id)
        if speaker is None:
            raise HTTPException(status_code=404, detail=f"未找到说话人: {speaker_id}")

        voiceprint_service.touch_voiceprints([speaker_id])
        raw_voice_data = voiceprint_service.get_voice_data(speaker_id)
        voice_data_uri = voiceprint_service._build_voice_data_uri(raw_voice_data)
        return ConsoleSpeakerDetail(
            speaker_id=speaker.speaker_id,
            is_temp=speaker.is_temp,
            real_speaker_id=speaker.real_speaker_id,
            voice_data=voice_data_uri,
        )
    except HTTPException:
        raise
    except (OSError, ValueError) as exc:
        logger.error(f"控制台获取说话人详情失败 {speaker_id}: {exc}")
        raise HTTPException(status_code=500, detail=f"获取说话人详情失败: {exc}") from exc


@router.get(
    "/speakers/{speaker_id}/audio",
    summary="控制台说话人音频",
    response_class=Response,
)
async def get_console_speaker_audio(speaker_id: str):
    """返回控制台指定说话人的已保存音频（audio/wav）。"""
    try:
        voice_data = voiceprint_service.get_voice_data(speaker_id)
        if voice_data is None:
            raise HTTPException(status_code=404, detail=f"未找到说话人: {speaker_id}")

        voiceprint_service.touch_voiceprints([speaker_id])
        return Response(content=voice_data, media_type="audio/wav")
    except HTTPException:
        raise
    except (OSError, ValueError) as exc:
        logger.error(f"控制台获取说话人音频失败 {speaker_id}: {exc}")
        raise HTTPException(status_code=500, detail=f"获取说话人音频失败: {exc}") from exc


@router.post(
    "/speakers",
    summary="控制台声纹注册",
    response_model=VoiceprintRegisterResponse,
)
async def save_console_speaker(
    speaker_id: str = Form(..., description="说话人ID"),
    is_temp: bool = Form(True, description="是否保存为临时声纹"),
    candidate_speaker_ids: Optional[str] = Form(
        None, description="用于自动关联的候选说话人ID，逗号分隔"
    ),
    existed_speaker_ids: Optional[str] = Form(
        None, description="兼容旧字段名，含义同 candidate_speaker_ids"
    ),
    file: UploadFile = File(..., description="WAV音频文件"),
):
    """控制台注册或覆盖保存声纹，兼容 candidate_speaker_ids 与 existed_speaker_ids。"""
    try:
        audio_bytes = await file.read()
        raw_candidate_speaker_ids = candidate_speaker_ids
        if raw_candidate_speaker_ids is None:
            raw_candidate_speaker_ids = existed_speaker_ids
        parsed_candidate_speaker_ids = parse_speaker_ids(
            raw_candidate_speaker_ids,
            allow_empty=raw_candidate_speaker_ids is None,
        )

        if not audio_processor.validate_audio_file(audio_bytes):
            raise HTTPException(
                status_code=400, detail="无效的音频文件，请检查格式、采样率和时长"
            )

        register_result = voiceprint_service.register_voiceprint(
            speaker_id,
            audio_bytes,
            is_temp=is_temp,
            candidate_speaker_ids=parsed_candidate_speaker_ids,
        )
        if not register_result.success:
            raise HTTPException(status_code=500, detail="声纹注册失败")

        return VoiceprintRegisterResponse(
            code=0,
            message="声纹登记成功",
            speaker_id=speaker_id,
            real_speaker_id=register_result.real_speaker_id,
        )
    except HTTPException:
        raise
    except (OSError, ValueError) as exc:
        logger.error(f"控制台声纹注册失败: {exc}")
        raise HTTPException(status_code=500, detail=f"声纹注册失败: {exc}") from exc


@router.post(
    "/identify",
    summary="控制台声纹识别",
    response_model=VoiceprintIdentifyResponse,
)
async def identify_console_speaker(
    speaker_ids: str = Form(..., description="候选说话人ID，逗号分隔"),
    top_k: int = Form(3, ge=1, description="返回前K个候选评分"),
    file: UploadFile = File(..., description="WAV音频文件"),
):
    """控制台上传音频并在候选集合中执行识别。"""
    try:
        audio_bytes = await file.read()
        candidate_ids = parse_speaker_ids(speaker_ids, allow_empty=False)

        if not audio_processor.validate_audio_file(audio_bytes):
            raise HTTPException(
                status_code=400, detail="无效的音频文件，请检查格式、采样率和时长"
            )

        top_results = voiceprint_service.identify_voiceprint(
            candidate_ids,
            audio_bytes,
            top_k=top_k,
        )

        if top_results:
            match_name, match_score = top_results[0]
            if match_score < voiceprint_service.similarity_threshold:
                match_name = ""
        else:
            match_name, match_score = "", 0.0

        return VoiceprintIdentifyResponse(
            speaker_id=match_name,
            score=match_score,
            candidates=[
                VoiceprintCandidateScore(speaker_id=name, score=score)
                for name, score in top_results
            ],
        )
    except HTTPException:
        raise
    except (OSError, ValueError) as exc:
        logger.error(f"控制台声纹识别失败: {exc}")
        raise HTTPException(status_code=500, detail=f"声纹识别失败: {exc}") from exc


@router.delete(
    "/speakers/{speaker_id}",
    summary="控制台删除声纹",
)
async def delete_console_speaker(speaker_id: str):
    """控制台删除指定说话人的声纹记录。"""
    try:
        success = voiceprint_service.delete_voiceprint(speaker_id)
        if success:
            return {"success": True, "msg": f"已删除: {speaker_id}"}

        raise HTTPException(status_code=404, detail=f"未找到说话人: {speaker_id}")
    except HTTPException:
        raise
    except (OSError, ValueError) as exc:
        logger.error(f"控制台删除声纹失败 {speaker_id}: {exc}")
        raise HTTPException(status_code=500, detail=f"删除声纹失败: {exc}") from exc
