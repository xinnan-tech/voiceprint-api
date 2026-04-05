from pydantic import BaseModel, Field
from typing import List, Optional


class VoiceprintRegisterRequest(BaseModel):
    """声纹注册请求模型"""

    speaker_id: str

    class Config:
        json_schema_extra = {"example": {"speaker_id": "user_001"}}


class VoiceprintRegisterResponse(BaseModel):
    """声纹注册响应模型"""

    success: bool
    msg: str
    id: str

    class Config:
        json_schema_extra = {"example": {"success": True, "msg": "已登记: user_001"}}

class VoiceprintSpeakerPageResponse(BaseModel):
    """说话人列表响应模型"""

    offset: int
    total: int
    data: List[str]


class VoiceprintIdentifyRequest(BaseModel):
    """声纹识别请求模型"""

    speaker_ids: str  # 逗号分隔的候选说话人ID

    class Config:
        json_schema_extra = {"example": {"speaker_ids": "user_001,user_002,user_003"}}


class VoiceprintCandidateScore(BaseModel):
    """声纹候选评分模型"""

    speaker_id: str
    score: float

    class Config:
        json_schema_extra = {"example": {"speaker_id": "user_001", "score": 0.85}}


class VoiceprintIdentifyResponse(BaseModel):
    """声纹识别响应模型"""

    speaker_id: str
    score: float
    candidates: List[VoiceprintCandidateScore] = Field(default_factory=list)

    class Config:
        json_schema_extra = {
            "example": {
                "speaker_id": "user_001",
                "score": 0.85,
                "candidates": [
                    {"speaker_id": "user_001", "score": 0.85},
                    {"speaker_id": "user_002", "score": 0.72},
                    {"speaker_id": "user_003", "score": 0.61},
                ],
            }
        }
