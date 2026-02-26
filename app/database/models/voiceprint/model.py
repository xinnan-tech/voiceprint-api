
from datetime import datetime
from uuid import uuid4, UUID

from sqlalchemy import VARCHAR
from sqlmodel import Column, DateTime, Field, SQLModel
from sqlalchemy.dialects.postgresql import BYTEA

from app.utils.time_utils import current_timezone_now

class VoicePrint(SQLModel, table=True):
    """声纹特征模型，映射到数据库中的voiceprints表"""

    __tablename__ = "voiceprints"

    id: UUID = Field(default_factory=uuid4, primary_key=True, nullable=False)

    speaker_id: str = Field(
        sa_column=Column("speaker_id", VARCHAR(255),
        unique=True, nullable=False)
    )

    feature_vector: bytes = Field(
        sa_column=Column("feature_vector", BYTEA, nullable=False)
    )

    created_at: datetime | None = Field(
        sa_column=Column(DateTime(timezone=True), nullable=True),
        default_factory=current_timezone_now
    )
    updated_at: datetime | None = Field(
        sa_column=Column(DateTime(timezone=True), nullable=True),
        default_factory=current_timezone_now
    )

# CREATE TABLE voiceprints (
#     id CHAR(36) PRIMARY KEY,
#     speaker_id VARCHAR(255) NOT NULL UNIQUE,
#     feature_vector BYTEA NOT NULL,
#     created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
#     updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
#     INDEX idx_speaker_id (speaker_id)
# )
