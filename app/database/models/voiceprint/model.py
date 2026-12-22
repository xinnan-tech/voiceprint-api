
from datetime import datetime
from uuid import uuid4, UUID

from sqlalchemy import VARCHAR, Boolean
from sqlmodel import Column, DateTime, Field, SQLModel
from sqlalchemy.dialects.postgresql import BYTEA

from app.utils.time_utils import current_timezone_now

class VoicePrint(SQLModel, table=True):
    """声纹特征模型，映射到数据库中的voiceprints表"""

    __tablename__ = "voiceprints"

    id: UUID = Field(default_factory=uuid4, primary_key=True, nullable=False)
    """唯一标识一个声纹记录，使用UUID格式，自动生成"""

    speaker_id: str = Field(
        sa_column=Column(
            "speaker_id", VARCHAR(255),
            unique=True, nullable=False, index=True
        )
    )
    """说话人ID，唯一标识一个说话人"""

    voice_data: bytes = Field(
        sa_column=Column("voice_data", BYTEA, nullable=True)
    )
    """语音原始数据，供后续分析使用"""

    feature_vector: bytes = Field(
        sa_column=Column("feature_vector", BYTEA, nullable=False)
    )
    """声纹特征向量，供识别使用"""

    is_temp: bool = Field(
        sa_column=Column("is_temp", Boolean, nullable=True, default=True, index=True)
    )
    """是否为临时声纹，临时的则自动删除"""

    created_at: datetime | None = Field(
        sa_column=Column(DateTime(timezone=True), nullable=True),
        default_factory=current_timezone_now
    )
    """记录创建时间，默认为当前时间"""

    updated_at: datetime | None = Field(
        sa_column=Column(DateTime(timezone=True), nullable=True),
        default_factory=current_timezone_now
    )
    """记录更新时间，默认为当前时间，更新时自动修改"""

    last_used_at: datetime | None = Field(
        sa_column=Column(DateTime(timezone=True), nullable=True),
        default_factory=current_timezone_now
    )
    """上次使用时间，默认为当前时间，识别时自动修改"""

    real_speaker_id: str | None = Field(
        sa_column=Column(
            "real_speaker_id", VARCHAR(255),
            nullable=True, index=True
        )
    )
    """真实说话人ID，用于后台定时任务处理临时声纹时进行关联"""
