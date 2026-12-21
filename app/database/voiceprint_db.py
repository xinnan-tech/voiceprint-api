import numpy as np
import time
from datetime import datetime
from typing import Dict, List, Optional

from sqlalchemy import delete, func, select, update
from ..core.logger import get_logger
from .service import db_service
from .models import VoicePrint
from ..utils.time_utils import current_timezone_now

logger = get_logger(__name__)

class VoiceprintDB:
    """声纹数据库操作类，负责声纹特征的存储与读取"""

    def _unwrap_voiceprint_row(self, row: VoicePrint | tuple[VoicePrint]) -> VoicePrint:
        """从查询结果中提取 VoicePrint 实体。"""
        return row if isinstance(row, VoicePrint) else row[0]

    def save_voiceprint(
        self,
        speaker_id: str,
        emb: np.ndarray,
        *,
        is_temp: bool = True,
        real_speaker_id: Optional[str] = None,
        audio_bytes: Optional[bytes] = None,
    ) -> bool:
        """
        保存或更新声纹特征

        Args:
            speaker_id: 说话人ID
            emb: 声纹特征向量
            is_temp: 是否为临时声纹
            real_speaker_id: 自动匹配到的真实说话人ID
            audio_bytes: 音频文件的字节数据
        Returns:
            bool: 操作是否成功
        """
        from sqlalchemy.dialects.postgresql import insert

        try:
            with db_service.with_session() as session:
                now = current_timezone_now()
                insert_stmt = insert(VoicePrint).values(
                    speaker_id=speaker_id,
                    feature_vector=emb.tobytes(),
                    is_temp=is_temp,
                    real_speaker_id=real_speaker_id,
                    voice_data=audio_bytes,
                    updated_at=now,
                    last_used_at=now,
                ).on_conflict_do_update(
                    index_elements=["speaker_id"],
                    set_={
                        "feature_vector": emb.tobytes(),
                        "is_temp": is_temp,
                        "real_speaker_id": real_speaker_id,
                        "voice_data": audio_bytes,
                        "updated_at": now,
                        "last_used_at": now,
                    },
                )
                session.exec(insert_stmt)
                session.commit()
                logger.success(f"声纹特征保存成功: {speaker_id}")
                return True
        except Exception as e:
            logger.fail(f"保存声纹特征失败 {speaker_id}: {e}")
            return False

    def get_voiceprints(
        self,
        speaker_ids: Optional[List[str]] = None,
        offset: int = 0,
        limit: int = 100,
        is_temp: Optional[bool] = None,
    ) -> Dict[str, np.ndarray]:
        """
        获取指定说话人ID的声纹特征（如未指定则获取全部）

        Args:
            speaker_ids: 说话人ID列表
            is_temp: 是否筛选临时记录

        Returns:
            Dict[str, np.ndarray]: {speaker_id: 特征向量}
        """
        start_time = time.time()
        query_type = (
            f"指定ID查询({len(speaker_ids) if speaker_ids else 0}个)"
            if speaker_ids
            else "全量查询"
        )
        logger.info(f"开始数据库查询: {query_type}")
        try:
            with db_service.with_session() as session:
                select_stmt = select(VoicePrint)
                if speaker_ids:
                    select_stmt = select_stmt.where(VoicePrint.speaker_id.in_(speaker_ids))
                if is_temp is not None:
                    select_stmt = select_stmt.where(VoicePrint.is_temp == is_temp)

                select_stmt = select_stmt.offset(offset)
                select_stmt = select_stmt.limit(limit)
                results = session.exec(select_stmt).all()

                # 将数据库中的二进制特征转为numpy数组
                convert_start = time.time()
                voiceprint_rows = [self._unwrap_voiceprint_row(row) for row in results]
                voiceprints = {
                    voiceprint.speaker_id: np.frombuffer(
                        voiceprint.feature_vector,
                        dtype=np.float32,
                    )
                    for voiceprint in voiceprint_rows
                }
                real_speaker_map = {
                    voiceprint.speaker_id: voiceprint.real_speaker_id
                    for voiceprint in voiceprint_rows if voiceprint.real_speaker_id
                }
                convert_time = time.time() - convert_start
                logger.info(f"数据转换完成，转换耗时: {convert_time:.3f}秒")

                total_time = time.time() - start_time
                logger.info(
                    f"获取到 {len(voiceprints)} 个声纹特征，总耗时: {total_time:.3f}秒"
                )
                return voiceprints, real_speaker_map
        except Exception as e:
            total_time = time.time() - start_time
            logger.error(f"获取声纹特征失败，总耗时: {total_time:.3f}秒，错误: {e}")
            return {}, {}

    def list_speaker_records(
        self,
        speaker_ids: Optional[List[str]] = None,
        offset: int = 0,
        limit: int = 100,
    ) -> List[VoicePrint]:
        """获取说话人记录列表。"""
        try:
            with db_service.with_session() as session:
                select_stmt = select(VoicePrint)
                if speaker_ids:
                    select_stmt = select_stmt.where(VoicePrint.speaker_id.in_(speaker_ids))

                select_stmt = (
                    select_stmt.order_by(VoicePrint.speaker_id)
                    .offset(offset)
                    .limit(limit)
                )
                results = session.exec(select_stmt).all()
                return [self._unwrap_voiceprint_row(row) for row in results]
        except Exception as e:
            logger.error(f"获取说话人记录列表失败: {e}")
            return []

    def get_speaker_record(self, speaker_id: str) -> Optional[VoicePrint]:
        """获取单个说话人记录。"""
        records = self.list_speaker_records([speaker_id], 0, 1)
        if not records:
            return None
        return records[0]

    def get_speaker_voice_data(self, speaker_id: str) -> Optional[bytes]:
        """获取单个说话人的原始音频数据。"""
        speaker_record = self.get_speaker_record(speaker_id)
        if speaker_record is None:
            return None
        return speaker_record.voice_data
    
    def delete_voiceprint(self, speaker_id: str) -> bool:
        """
        删除指定说话人的声纹特征

        Args:
            speaker_id: 说话人ID

        Returns:
            bool: 操作是否成功
        """
        try:
            with db_service.with_session() as session:
                delete_stmt = (
                    select(VoicePrint).where(VoicePrint.speaker_id == speaker_id)
                )
                result = session.exec(delete_stmt).first()
                if result:
                    session.delete(self._unwrap_voiceprint_row(result))
                    session.commit()
                    logger.info(f"声纹特征删除成功: {speaker_id}")
                    return True
                else:
                    logger.warning(f"未找到要删除的声纹特征: {speaker_id}")
                    return False
        except Exception as e:
            logger.error(f"删除声纹特征失败 {speaker_id}: {e}")
            return False

    def touch_voiceprints(self, speaker_ids: List[str]) -> int:
        """更新指定说话人记录的最后使用时间。"""
        if not speaker_ids:
            return 0

        deduped_speaker_ids = list(dict.fromkeys(speaker_ids))
        now = current_timezone_now()
        try:
            with db_service.with_session() as session:
                update_stmt = (
                    update(VoicePrint)
                    .where(VoicePrint.speaker_id.in_(deduped_speaker_ids))
                    .values(last_used_at=now, updated_at=now)
                )
                result = session.exec(update_stmt)
                session.commit()
                touched_count = result.rowcount or 0
                logger.info(f"已更新 {touched_count} 条声纹使用时间")
                return touched_count
        except Exception as e:
            logger.error(f"更新声纹使用时间失败: {e}")
            return 0

    def delete_expired_temp_voiceprints(self, expire_before: datetime) -> int:
        """删除超过保留期限未使用的临时声纹。"""
        try:
            with db_service.with_session() as session:
                delete_stmt = (
                    delete(VoicePrint)
                    .where(VoicePrint.is_temp.is_(True))
                    .where(VoicePrint.last_used_at.is_not(None))
                    .where(VoicePrint.last_used_at < expire_before)
                )
                result = session.exec(delete_stmt)
                session.commit()
                deleted_count = result.rowcount or 0
                logger.info(f"已删除 {deleted_count} 条过期临时声纹")
                return deleted_count
        except Exception as e:
            logger.error(f"删除过期临时声纹失败: {e}")
            return 0

    def count_voiceprints(self, speaker_ids: Optional[List[str]] = None) -> int:
        """
        获取声纹特征总数

        Args:
            speaker_ids: 说话人ID列表（可选）

        Returns:
            int: 声纹特征总数
        """
        start_time = time.time()
        logger.info("开始查询声纹特征总数...")

        try:
            with db_service.with_session() as session:
                count_smts = select(func.count(VoicePrint.id))
                if speaker_ids:
                    count_smts = count_smts.where(VoicePrint.speaker_id.in_(speaker_ids))
                count_result = session.exec(count_smts).first()
                count = count_result[0] if count_result else 0
                total_time = time.time() - start_time
                logger.info(f"声纹特征总数查询完成: {count}，耗时: {total_time:.3f}秒")
                return count
        except Exception as e:
            total_time = time.time() - start_time
            logger.error(f"获取声纹特征总数失败，总耗时: {total_time:.3f}秒，错误: {e}")
            return 0


# 全局声纹数据库操作实例
voiceprint_db = VoiceprintDB()
