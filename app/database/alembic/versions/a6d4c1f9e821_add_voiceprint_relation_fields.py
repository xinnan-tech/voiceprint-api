"""add voiceprint relation fields

Revision ID: a6d4c1f9e821
Revises: 289442e9b00c
Create Date: 2026-04-08 00:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "a6d4c1f9e821"
down_revision: Union[str, None] = "289442e9b00c"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _get_table_columns(table_name: str) -> set[str]:
    """获取数据表已有字段集合。"""
    inspector = sa.inspect(op.get_bind())
    if table_name not in inspector.get_table_names():
        return set()
    return {column["name"] for column in inspector.get_columns(table_name)}


def _get_table_indexes(table_name: str) -> set[str]:
    """获取数据表已有索引集合。"""
    inspector = sa.inspect(op.get_bind())
    if table_name not in inspector.get_table_names():
        return set()
    return {index["name"] for index in inspector.get_indexes(table_name)}


def upgrade() -> None:
    """为声纹表补充临时声纹关联字段。"""
    columns = _get_table_columns("voiceprints")
    if not columns:
        return

    if "voice_data" not in columns:
        op.add_column("voiceprints", sa.Column("voice_data", sa.LargeBinary(), nullable=True))
    if "is_temp" not in columns:
        op.add_column(
            "voiceprints",
            sa.Column("is_temp", sa.Boolean(), nullable=True, server_default=sa.true()),
        )
    if "last_used_at" not in columns:
        op.add_column(
            "voiceprints",
            sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        )
    if "real_speaker_id" not in columns:
        op.add_column(
            "voiceprints",
            sa.Column("real_speaker_id", sa.String(length=255), nullable=True),
        )

    indexes = _get_table_indexes("voiceprints")
    if "ix_voiceprints_speaker_id" not in indexes:
        op.create_index("ix_voiceprints_speaker_id", "voiceprints", ["speaker_id"], unique=False)
    if "ix_voiceprints_is_temp" not in indexes:
        op.create_index("ix_voiceprints_is_temp", "voiceprints", ["is_temp"], unique=False)
    if "ix_voiceprints_real_speaker_id" not in indexes:
        op.create_index("ix_voiceprints_real_speaker_id", "voiceprints", ["real_speaker_id"], unique=False)


def downgrade() -> None:
    """回滚声纹表新增的临时声纹关联字段。"""
    columns = _get_table_columns("voiceprints")
    if not columns:
        return

    indexes = _get_table_indexes("voiceprints")
    if "ix_voiceprints_real_speaker_id" in indexes:
        op.drop_index("ix_voiceprints_real_speaker_id", table_name="voiceprints")
    if "ix_voiceprints_is_temp" in indexes:
        op.drop_index("ix_voiceprints_is_temp", table_name="voiceprints")

    columns = _get_table_columns("voiceprints")
    if "real_speaker_id" in columns:
        op.drop_column("voiceprints", "real_speaker_id")
    if "last_used_at" in columns:
        op.drop_column("voiceprints", "last_used_at")
    if "is_temp" in columns:
        op.drop_column("voiceprints", "is_temp")
    if "voice_data" in columns:
        op.drop_column("voiceprints", "voice_data")