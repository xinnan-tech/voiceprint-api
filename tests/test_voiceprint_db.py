"""声纹数据库层集成测试。

使用 SQLite 内存库替换全局 db_service 引擎，验证真实的 ORM 读写、
upsert 覆盖、过期清理与使用时间刷新逻辑（不依赖 PostgreSQL）。
BYTEA 列通过 sqlite 方言编译适配为 BLOB。
"""

import os
import unittest
from contextlib import contextmanager
from datetime import timedelta
from unittest.mock import patch

import numpy as np
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.dialects.postgresql import BYTEA
from sqlmodel import Session, SQLModel, create_engine

os.environ["VOICEPRINT_SKIP_MODEL_INIT"] = "1"


@compiles(BYTEA, "sqlite")
def _compile_bytea_for_sqlite(element, compiler, **kw):
    """让 PostgreSQL BYTEA 列在 SQLite 测试库中编译为 BLOB。"""
    return compiler.visit_large_binary(element, **kw)


from app.database.models import VoicePrint
from app.database.voiceprint_db import VoiceprintDB
from app.utils.time_utils import current_timezone_now


class VoiceprintDBTestCase(unittest.TestCase):
    """基于 SQLite 内存库验证 VoiceprintDB 全部数据操作。"""

    def setUp(self) -> None:
        """创建内存库并替换 db_service.with_session。"""
        self.engine = create_engine("sqlite://")
        SQLModel.metadata.create_all(self.engine)
        self.db = VoiceprintDB()
        self.embedding = np.arange(512, dtype=np.float32)

        @contextmanager
        def _test_session():
            """提供绑定内存库的会话。"""
            with Session(self.engine) as session:
                yield session

        self.session_patcher = patch(
            "app.database.voiceprint_db.db_service.with_session",
            side_effect=_test_session,
        )
        self.session_patcher.start()
        self.addCleanup(self.session_patcher.stop)
        self.addCleanup(self.engine.dispose)

    def _save(self, speaker_id: str, **kwargs) -> bool:
        """保存一条声纹记录的快捷方法。"""
        return self.db.save_voiceprint(
            speaker_id, self.embedding, **kwargs
        )

    def test_save_and_get_voiceprints_roundtrip(self) -> None:
        """保存后应能读回一致的 float32 特征向量。"""
        self.assertTrue(
            self._save("user_a", is_temp=False, audio_bytes=b"wav-bytes")
        )

        voiceprints, real_speaker_map = self.db.get_voiceprints(["user_a"])

        self.assertIn("user_a", voiceprints)
        np.testing.assert_array_equal(voiceprints["user_a"], self.embedding)
        self.assertEqual(real_speaker_map, {})

    def test_save_voiceprint_upserts_on_conflict(self) -> None:
        """重复保存同一 speaker_id 应覆盖而不是新增。"""
        self.assertTrue(self._save("user_a", is_temp=True))
        new_embedding = np.zeros(512, dtype=np.float32)
        self.assertTrue(
            self.db.save_voiceprint(
                "user_a", new_embedding, is_temp=False, real_speaker_id="root"
            )
        )

        voiceprints, real_speaker_map = self.db.get_voiceprints(["user_a"])
        record = self.db.get_speaker_record("user_a")

        self.assertEqual(len(voiceprints), 1)
        np.testing.assert_array_equal(voiceprints["user_a"], new_embedding)
        self.assertFalse(record.is_temp)
        self.assertEqual(real_speaker_map["user_a"], "root")

    def test_get_voiceprints_filters_by_ids_and_is_temp(self) -> None:
        """按ID列表与临时标记过滤应只返回匹配记录。"""
        self._save("temp_user", is_temp=True)
        self._save("formal_user", is_temp=False)

        temp_only, _ = self.db.get_voiceprints(is_temp=True)
        formal_only, _ = self.db.get_voiceprints(is_temp=False)
        by_ids, _ = self.db.get_voiceprints(["formal_user"])

        self.assertEqual(set(temp_only), {"temp_user"})
        self.assertEqual(set(formal_only), {"formal_user"})
        self.assertEqual(set(by_ids), {"formal_user"})

    def test_get_voiceprints_pagination(self) -> None:
        """offset/limit 分页应正确切片。"""
        for index in range(5):
            self._save(f"user_{index}")

        page, _ = self.db.get_voiceprints(offset=2, limit=2)

        self.assertEqual(len(page), 2)

    def test_list_speaker_records_sorted_and_paged(self) -> None:
        """记录列表应按 speaker_id 排序并支持分页。"""
        for name in ["charlie", "alice", "bob"]:
            self._save(name)

        records = self.db.list_speaker_records(offset=0, limit=2)

        self.assertEqual(
            [record.speaker_id for record in records], ["alice", "bob"]
        )

    def test_get_speaker_record_missing_returns_none(self) -> None:
        """不存在的说话人应返回 None。"""
        self.assertIsNone(self.db.get_speaker_record("ghost"))
        self.assertIsNone(self.db.get_speaker_voice_data("ghost"))

    def test_get_speaker_voice_data_returns_saved_bytes(self) -> None:
        """音频数据应原样读回。"""
        self._save("user_a", audio_bytes=b"wav-bytes")

        self.assertEqual(
            self.db.get_speaker_voice_data("user_a"), b"wav-bytes"
        )

    def test_delete_voiceprint_existing_and_missing(self) -> None:
        """删除存在记录返回 True，不存在返回 False。"""
        self._save("user_a")

        self.assertTrue(self.db.delete_voiceprint("user_a"))
        self.assertFalse(self.db.delete_voiceprint("user_a"))
        self.assertIsNone(self.db.get_speaker_record("user_a"))

    def test_touch_voiceprints_updates_last_used(self) -> None:
        """刷新使用时间应更新记录并返回命中数量。"""
        old_time = current_timezone_now() - timedelta(days=3)
        self._save("user_a")
        with Session(self.engine) as session:
            record = session.get(VoicePrint, self.db.get_speaker_record("user_a").id)
            record.last_used_at = old_time
            session.add(record)
            session.commit()

        touched = self.db.touch_voiceprints(["user_a", "user_a", "ghost"])

        self.assertEqual(touched, 1)
        refreshed = self.db.get_speaker_record("user_a")
        self.assertGreater(
            refreshed.last_used_at.replace(tzinfo=None),
            old_time.replace(tzinfo=None),
        )

    def test_touch_voiceprints_empty_list_returns_zero(self) -> None:
        """空ID列表应直接返回0。"""
        self.assertEqual(self.db.touch_voiceprints([]), 0)

    def test_delete_expired_temp_voiceprints_only_removes_expired_temp(self) -> None:
        """过期清理只删除超期未使用的临时声纹，保留正式与活跃记录。"""
        now = current_timezone_now()
        old_time = now - timedelta(days=30)
        self._save("expired_temp", is_temp=True)
        self._save("expired_formal", is_temp=False)
        self._save("active_temp", is_temp=True)
        with Session(self.engine) as session:
            for record in session.query(VoicePrint).all():
                if record.speaker_id != "active_temp":
                    record.last_used_at = old_time
                    session.add(record)
            session.commit()

        deleted = self.db.delete_expired_temp_voiceprints(
            now - timedelta(days=10)
        )

        self.assertEqual(deleted, 1)
        remaining, _ = self.db.get_voiceprints()
        self.assertEqual(
            set(remaining), {"expired_formal", "active_temp"}
        )

    def test_count_voiceprints_total_and_filtered(self) -> None:
        """计数应支持全量与按ID过滤。"""
        self._save("user_a")
        self._save("user_b")

        self.assertEqual(self.db.count_voiceprints(), 2)
        self.assertEqual(self.db.count_voiceprints(["user_a"]), 1)
        self.assertEqual(self.db.count_voiceprints(["ghost"]), 0)

    def test_get_voiceprints_returns_empty_on_db_error(self) -> None:
        """数据库异常时应返回空结果而不是抛出。"""
        self.session_patcher.stop()
        with patch(
            "app.database.voiceprint_db.db_service.with_session",
            side_effect=RuntimeError("db down"),
        ):
            voiceprints, real_speaker_map = self.db.get_voiceprints()
        self.session_patcher.start()

        self.assertEqual(voiceprints, {})
        self.assertEqual(real_speaker_map, {})

    def test_save_voiceprint_returns_false_on_db_error(self) -> None:
        """保存失败时应返回 False 而不是抛出。"""
        self.session_patcher.stop()
        with patch(
            "app.database.voiceprint_db.db_service.with_session",
            side_effect=RuntimeError("db down"),
        ):
            success = self._save("user_a")
        self.session_patcher.start()

        self.assertFalse(success)


class VoiceprintDBErrorBranchTestCase(unittest.TestCase):
    """验证数据库层其余方法的异常容错。"""

    def setUp(self) -> None:
        """构造 DB 实例并注入会话异常。"""
        self.db = VoiceprintDB()
        self.session_patcher = patch(
            "app.database.voiceprint_db.db_service.with_session",
            side_effect=RuntimeError("db down"),
        )
        self.session_patcher.start()
        self.addCleanup(self.session_patcher.stop)

    def test_list_speaker_records_returns_empty_on_error(self) -> None:
        """列表查询异常应返回空列表。"""
        self.assertEqual(self.db.list_speaker_records(), [])

    def test_delete_voiceprint_returns_false_on_error(self) -> None:
        """删除异常应返回 False。"""
        self.assertFalse(self.db.delete_voiceprint("user_a"))

    def test_touch_voiceprints_returns_zero_on_error(self) -> None:
        """刷新使用时间异常应返回0。"""
        self.assertEqual(self.db.touch_voiceprints(["user_a"]), 0)

    def test_delete_expired_returns_zero_on_error(self) -> None:
        """过期清理异常应返回0。"""
        self.assertEqual(
            self.db.delete_expired_temp_voiceprints(current_timezone_now()), 0
        )

    def test_count_voiceprints_returns_zero_on_error(self) -> None:
        """计数异常应返回0。"""
        self.assertEqual(self.db.count_voiceprints(), 0)


if __name__ == "__main__":
    unittest.main()
