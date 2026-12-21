from typing import List, Optional
import time

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.security import HTTPBearer

from ...api.dependencies import AuthorizationToken
from ...core.logger import get_logger
from ...models.voiceprint import (
    VoiceprintCandidateScore,
    VoiceprintIdentifyResponse,
    VoiceprintRegisterResponse,
    VoiceprintSpeakerPageResponse,
)
from ...services.voiceprint_service import SpeakerRead, voiceprint_service
from ...utils.audio_utils import audio_processor

# 创建安全模式，允许不提供令牌（auto_error=False），在依赖函数中进行自定义验证
security = HTTPBearer(description="接口令牌", auto_error=False)

logger = get_logger(__name__)

router = APIRouter()


def parse_speaker_ids(raw_speaker_ids: Optional[str], *, allow_empty: bool) -> List[str]:
    """解析逗号分隔的说话人ID字符串。"""
    if raw_speaker_ids is None:
        return []

    speaker_ids = [item.strip() for item in raw_speaker_ids.split(",") if item.strip()]
    deduped_speaker_ids = list(dict.fromkeys(speaker_ids))
    if not allow_empty and not deduped_speaker_ids:
        raise HTTPException(status_code=400, detail="候选说话人ID不能为空")
    return deduped_speaker_ids


@router.get(
    "/speakers",
    summary="获取说话人列表",
    response_model=VoiceprintSpeakerPageResponse,
    description="获取已注册的说话人列表",
    dependencies=[Depends(security)],
)
async def list_speakers(
    token: AuthorizationToken,
    speaker_id: Optional[list[str] | None] = Query(None, description="候选说话人ID"),
    offset: int = Query(0, description="分页起始位置"),
    limit: int = Query(100, description="分页大小"),
):
    """获取说话人列表接口。"""
    try:
        speaker_total = voiceprint_service.get_voiceprint_count(speaker_id)
        if speaker_total == 0:
            return VoiceprintSpeakerPageResponse(offset=offset, total=0, data=[])

        speaker_list = voiceprint_service.get_voiceprint_list(speaker_id, offset, limit)
        return VoiceprintSpeakerPageResponse(
            offset=offset,
            total=speaker_total,
            data=speaker_list,
        )
    except Exception as e:
        logger.error(f"获取说话人列表异常: {e}")
        raise HTTPException(status_code=500, detail=f"获取说话人列表失败: {str(e)}")


@router.get(
    "/speakers/{speaker_id}",
    summary="获取指定声纹",
    response_model=SpeakerRead,
    description="获取指定说话人的声纹特征",
    dependencies=[Depends(security)],
)
async def get_voiceprint(
    token: AuthorizationToken,
    speaker_id: str,
):
    """获取指定说话人信息接口。"""
    try:
        voiceprint = voiceprint_service.get_voiceprint(speaker_id)
        if voiceprint is None:
            raise HTTPException(status_code=404, detail=f"未找到说话人: {speaker_id}")

        voiceprint_service.touch_voiceprints([speaker_id])
        return voiceprint
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"获取声纹异常 {speaker_id}: {e}")
        raise HTTPException(status_code=500, detail=f"获取声纹失败: {str(e)}")


@router.get(
    "/speakers/{speaker_id}/audio",
    summary="获取指定说话人音频",
    description="返回指定说话人的已保存音频（audio/wav）",
    dependencies=[Depends(security)],
)
async def get_voiceprint_audio(
    token: AuthorizationToken,
    speaker_id: str,
):
    """获取指定说话人的音频数据。"""
    try:
        voice_data = voiceprint_service.get_voice_data(speaker_id)
        if voice_data is None:
            raise HTTPException(status_code=404, detail=f"未找到说话人: {speaker_id}")

        voiceprint_service.touch_voiceprints([speaker_id])
        return Response(content=voice_data, media_type="audio/wav")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"获取说话人音频异常 {speaker_id}: {e}")
        raise HTTPException(status_code=500, detail=f"获取说话人音频失败: {str(e)}")


@router.post(
    "/speakers",
    summary="声纹注册",
    response_model=VoiceprintRegisterResponse,
    description="注册新的声纹特征",
    dependencies=[Depends(security)],
)
async def create_voiceprint(
    token: AuthorizationToken,
    speaker_id: str = Form(..., description="说话人ID"),
    is_temp: bool = Form(True, description="是否保存为临时声纹"),
    candidate_speaker_ids: Optional[str] = Form(
        None,
        description="用于自动关联的候选说话人ID，逗号分隔",
    ),
    existed_speaker_ids: Optional[str] = Form(
        None,
        description="用于自动关联的候选说话人ID，逗号分隔",
    ),
    file: UploadFile = File(..., description="WAV音频文件"),
):
    return await register_voiceprint(
        token,
        speaker_id,
        is_temp,
        candidate_speaker_ids,
        existed_speaker_ids,
        file,
    )


@router.post(
    "/register",
    summary="声纹注册",
    response_model=VoiceprintRegisterResponse,
    description="注册新的声纹特征",
    dependencies=[Depends(security)],
    deprecated=True,
)
async def register_voiceprint(
    token: AuthorizationToken,
    speaker_id: str = Form(..., description="说话人ID"),
    is_temp: bool = Form(True, description="是否保存为临时声纹"),
    candidate_speaker_ids: Optional[str] = Form(
        None,
        description="用于自动关联的候选说话人ID，逗号分隔",
    ),
    existed_speaker_ids: Optional[str] = Form(
        None,
        description="用于自动关联的候选说话人ID，逗号分隔",
    ),
    file: UploadFile = File(..., description="WAV音频文件"),
):
    """注册声纹接口。"""
    try:
        audio_bytes = await file.read()
        raw_candidate_speaker_ids = candidate_speaker_ids
        if raw_candidate_speaker_ids is None:
            raw_candidate_speaker_ids = existed_speaker_ids
        parsed_candidate_speaker_ids = parse_speaker_ids(
            raw_candidate_speaker_ids,
            allow_empty=raw_candidate_speaker_ids is None,
        )

        decoded_audio = audio_processor.decode_and_validate(audio_bytes)
        if decoded_audio is None:
            raise HTTPException(status_code=400, detail="无效的音频文件，请检查格式、采样率和时长")

        register_result = voiceprint_service.register_voiceprint(
            speaker_id,
            audio_bytes,
            is_temp=is_temp,
            candidate_speaker_ids=parsed_candidate_speaker_ids,
            decoded_audio=decoded_audio,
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
    except Exception as e:
        logger.fail(f"声纹注册异常: {e}")
        raise HTTPException(status_code=500, detail=f"声纹注册失败: {str(e)}")


@router.post(
    "/identify",
    summary="声纹识别",
    response_model=VoiceprintIdentifyResponse,
    description="识别音频中的说话人",
    dependencies=[Depends(security)],
)
async def identify_voiceprint(
    token: AuthorizationToken,
    speaker_ids: str = Form(..., description="候选说话人ID，逗号分隔"),
    top_k: int = Form(3, ge=1, description="返回前K个候选评分"),
    file: UploadFile = File(..., description="WAV音频文件"),
):
    """声纹识别接口。"""
    start_time = time.time()
    logger.info(f"开始声纹识别请求 - 候选说话人: {speaker_ids}, 文件: {file.filename}")

    try:
        audio_bytes = await file.read()

        parse_start = time.time()
        candidate_ids = parse_speaker_ids(speaker_ids, allow_empty=False)
        parse_time = time.time() - parse_start
        logger.info(
            f"候选说话人ID解析完成，共{len(candidate_ids)}个，耗时: {parse_time:.3f}秒"
        )

        decoded_audio = audio_processor.decode_and_validate(audio_bytes)
        if decoded_audio is None:
            raise HTTPException(status_code=400, detail="无效的音频文件，请检查格式、采样率和时长")

        identify_start = time.time()
        logger.info("开始调用声纹识别服务...")
        top_results = voiceprint_service.identify_voiceprint(
            candidate_ids,
            audio_bytes,
            top_k=top_k,
            decoded_audio=decoded_audio,
        )
        identify_time = time.time() - identify_start
        logger.info(f"声纹识别服务调用完成，耗时: {identify_time:.3f}秒")

        if top_results:
            match_name, match_score = top_results[0]
            if match_score < voiceprint_service.similarity_threshold:
                match_name = ""
        else:
            match_name, match_score = "", 0.0

        total_time = time.time() - start_time
        logger.info(
            f"声纹识别请求完成，总耗时: {total_time:.3f}秒，TopK: {len(top_results)}, 识别结果: {match_name}, 分数: {match_score:.4f}"
        )

        return VoiceprintIdentifyResponse(
            speaker_id=match_name,
            score=match_score,
            candidates=[
                VoiceprintCandidateScore(speaker_id=name, score=score)
                for name, score in top_results
            ],
        )
    except HTTPException:
        total_time = time.time() - start_time
        logger.error(f"声纹识别请求失败，总耗时: {total_time:.3f}秒")
        raise
    except Exception as e:
        total_time = time.time() - start_time
        logger.error(f"声纹识别异常，总耗时: {total_time:.3f}秒，错误: {e}")
        raise HTTPException(status_code=500, detail=f"声纹识别失败: {str(e)}")


@router.delete(
    "/speakers/{speaker_id}",
    summary="删除声纹",
    description="删除指定说话人的声纹特征",
    dependencies=[Depends(security)],
)
async def delete_voiceprint(
    token: AuthorizationToken,
    speaker_id: str,
):
    """删除声纹接口。"""
    try:
        success = voiceprint_service.delete_voiceprint(speaker_id)

        if success:
            return {"success": True, "msg": f"已删除: {speaker_id}"}

        raise HTTPException(status_code=404, detail=f"未找到说话人: {speaker_id}")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"删除声纹异常 {speaker_id}: {e}")
        raise HTTPException(status_code=500, detail=f"删除声纹失败: {str(e)}")
