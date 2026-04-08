from fastapi import APIRouter, File, Query, UploadFile, Form, HTTPException, Depends
from fastapi.security import HTTPBearer
from typing import List, Optional
import time
from ...utils.audio_utils import audio_processor
from ...services.voiceprint_service import voiceprint_service
from ...api.dependencies import AuthorizationToken
from ...models.voiceprint import (
    VoiceprintRegisterResponse,
    VoiceprintIdentifyResponse,
    VoiceprintCandidateScore,
    VoiceprintSpeakerPageResponse
)
from ...core.logger import get_logger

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
    """
    获取说话人列表接口

    Args:
        token: 接口令牌（Header）

    Returns:
        List[str]: 已注册的说话人ID列表
    """
    try:
        sparker_total = voiceprint_service.get_voiceprint_count(speaker_id)  # 获取指定说话人ID的声纹总数
        if sparker_total == 0:
            return VoiceprintSpeakerPageResponse(
                offset=offset,
                total=0,
                data=[]
            )
        speaker_list, real_speaker_map = voiceprint_service.get_voiceprint_list(
            speaker_id, offset, limit
        )  # 获取指定说话人ID的声纹列表
        return VoiceprintSpeakerPageResponse(
            offset=offset,
            total=sparker_total,
            data=speaker_list,
            real_speaker_map=real_speaker_map
        )
    except Exception as e:
        logger.error(f"获取说话人列表异常: {e}")
        raise HTTPException(status_code=500, detail=f"获取说话人列表失败: {str(e)}")

@router.get(
    "/speakers/{speaker_id}",
    summary="获取指定声纹",
    description="获取指定说话人的声纹特征",
    dependencies=[Depends(security)],
)
async def get_voiceprint(
    token: AuthorizationToken,
    speaker_id: str,
):
    """
    获取指定声纹接口

    Args:
        token: 接口令牌（Header）
        speaker_id: 说话人ID
    Returns:
        dict: 声纹特征数据
    """
    try:
        voiceprint_list, real_speaker_map = voiceprint_service.get_voiceprint_list([speaker_id], 0, 1)  # 获取指定说话人ID的声纹列表，分页参数固定为0和1
        if not voiceprint_list or len(voiceprint_list) == 0:
            raise HTTPException(status_code=404, detail=f"未找到说话人: {speaker_id}")
        voiceprint_service.touch_voiceprints([speaker_id])
        return {
            "code": 0,
            "message": "获取声纹成功",
            "speaker_id": speaker_id,
            "real_speaker_id": real_speaker_map.get(speaker_id, None)
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"获取声纹异常 {speaker_id}: {e}")
        raise HTTPException(status_code=500, detail=f"获取声纹失败: {str(e)}")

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
        existed_speaker_ids,
        file,
    )

@router.post(
    "/register",
    summary="声纹注册",
    response_model=VoiceprintRegisterResponse,
    description="注册新的声纹特征",
    dependencies=[Depends(security)],
    deprecated=True
)
async def register_voiceprint(
    token: AuthorizationToken,
    speaker_id: str = Form(..., description="说话人ID"),
    is_temp: bool = Form(True, description="是否保存为临时声纹"),
    existed_speaker_ids: Optional[str] = Form(
        None,
        description="用于自动关联的候选说话人ID，逗号分隔",
    ),
    file: UploadFile = File(..., description="WAV音频文件"),
):
    """
    注册声纹接口

    Args:
        token: 接口令牌（Header）
        speaker_id: 说话人ID
        file: 说话人音频文件（WAV）

    Returns:
        VoiceprintRegisterResponse: 注册结果
    """
    try:
        # 读取音频数据
        audio_bytes = await file.read()
        parsed_candidate_speaker_ids = parse_speaker_ids(
            existed_speaker_ids,
            allow_empty=existed_speaker_ids is None,
        )

        if not audio_processor.validate_audio_file(audio_bytes):
            raise HTTPException(status_code=400, detail="无效的音频文件，请检查格式、采样率和时长")

        # 注册声纹
        register_result = voiceprint_service.register_voiceprint(
            speaker_id, audio_bytes, is_temp=is_temp,
            candidate_speaker_ids=parsed_candidate_speaker_ids,
        )

        if register_result.success:
            message = "声纹登记成功"
            return VoiceprintRegisterResponse(
                code=0, message=message,
                speaker_id=speaker_id,
                real_speaker_id=register_result.real_speaker_id
            )
        else:
            raise HTTPException(status_code=500, detail="声纹注册失败")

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
    """
    声纹识别接口

    Args:
        token: 接口令牌（Header）
        speaker_ids: 候选说话人ID，逗号分隔
        file: 待识别音频文件（WAV）

    Returns:
        VoiceprintIdentifyResponse: 识别结果
    """
    start_time = time.time()
    logger.info(f"开始声纹识别请求 - 候选说话人: {speaker_ids}, 文件: {file.filename}")

    try:
        # 读取音频数据
        audio_bytes = await file.read()

        # 解析候选说话人ID
        parse_start = time.time()
        candidate_ids = parse_speaker_ids(speaker_ids, allow_empty=False)
        parse_time = time.time() - parse_start
        logger.info(
            f"候选说话人ID解析完成，共{len(candidate_ids)}个，耗时: {parse_time:.3f}秒"
        )

        # 识别声纹
        identify_start = time.time()
        logger.info("开始调用声纹识别服务...")
        top_results = voiceprint_service.identify_voiceprint(
            candidate_ids, audio_bytes, top_k=top_k
        )
        identify_time = time.time() - identify_start
        logger.info(f"声纹识别服务调用完成，耗时: {identify_time:.3f}秒")

        if top_results:
            match_name, match_score = top_results[0]
            # 保持兼容：当最高分低于阈值时，speaker_id返回空字符串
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
    """
    删除声纹接口

    Args:
        token: 接口令牌（Header）
        speaker_id: 说话人ID

    Returns:
        dict: 删除结果
    """
    try:
        success = voiceprint_service.delete_voiceprint(speaker_id)

        if success:
            return {"success": True, "msg": f"已删除: {speaker_id}"}
        else:
            raise HTTPException(status_code=404, detail=f"未找到说话人: {speaker_id}")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"删除声纹异常 {speaker_id}: {e}")
        raise HTTPException(status_code=500, detail=f"删除声纹失败: {str(e)}")
