import numpy as np
import time
from typing import Dict, List, Optional

from sqlalchemy import func, select
from ..core.logger import get_logger
from .service import db_service
from .models import VoicePrint

logger = get_logger(__name__)

class VoiceprintDB:
    """声纹数据库操作类，负责声纹特征的存储与读取"""

    def save_voiceprint(self, speaker_id: str, emb: np.ndarray) -> bool:
        """
        保存或更新声纹特征

        Args:
            speaker_id: 说话人ID
            emb: 声纹特征向量

        Returns:
            bool: 操作是否成功
        """
        from sqlalchemy.dialects.postgresql import insert

        try:
            with db_service.with_session() as session:
                insert_stmt = insert(VoicePrint).values(
                    speaker_id=speaker_id,
                    feature_vector=emb.tobytes()
                ).on_conflict_do_nothing("voiceprints_speaker_id_key")  # 避免重复插入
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
    ) -> Dict[str, np.ndarray]:
        """
        获取指定说话人ID的声纹特征（如未指定则获取全部）

        Args:
            speaker_ids: 说话人ID列表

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

                select_stmt = select_stmt.offset(offset)
                select_stmt = select_stmt.limit(limit)
                results = session.exec(select_stmt).all()

                # 将数据库中的二进制特征转为numpy数组
                convert_start = time.time()
                voiceprints = {
                    row[0].speaker_id: np.frombuffer(row[0].feature_vector, dtype=np.float32) for row in results
                }
                convert_time = time.time() - convert_start
                logger.info(f"数据转换完成，转换耗时: {convert_time:.3f}秒")

                total_time = time.time() - start_time
                logger.info(
                    f"获取到 {len(voiceprints)} 个声纹特征，总耗时: {total_time:.3f}秒"
                )
                return voiceprints
        except Exception as e:
            total_time = time.time() - start_time
            logger.error(f"获取声纹特征失败，总耗时: {total_time:.3f}秒，错误: {e}")
            return {}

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
                    session.delete(result)
                    session.commit()
                    logger.info(f"声纹特征删除成功: {speaker_id}")
                    return True
                else:
                    logger.warning(f"未找到要删除的声纹特征: {speaker_id}")
                    return False
        except Exception as e:
            logger.error(f"删除声纹特征失败 {speaker_id}: {e}")
            return False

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
