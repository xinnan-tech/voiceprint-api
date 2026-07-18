import pymysql
from contextlib import contextmanager
from typing import Callable, Optional
from dbutils.pooled_db import PooledDB
from ..core.config import settings
from ..core.logger import get_logger

logger = get_logger(__name__)


class DatabaseConnection:
    """数据库连接管理类

    使用连接池管理 MySQL 连接，每次操作从池中借用独立连接，避免全局单连接
    在并发下被多个请求共享的问题。连接池按需惰性创建，构造时不建立任何连接，
    因此在没有数据库的环境下也可以安全导入本模块。

    Args:
        connection_factory: 可选的连接工厂（返回一个 DB-API 连接）。用于测试注入，
            默认使用内部惰性创建的连接池。
    """

    def __init__(self, connection_factory: Optional[Callable[[], object]] = None):
        self._pool: Optional[PooledDB] = None
        self._connection_factory = connection_factory or self._pooled_connection

    def _build_pool(self) -> PooledDB:
        """按配置构建连接池（首次使用时调用）"""
        mysql_config = settings.mysql
        password = (
            str(mysql_config["password"])
            if mysql_config.get("password") is not None
            else ""
        )

        pool = PooledDB(
            creator=pymysql,
            maxconnections=10,  # 连接池最大连接数
            mincached=1,  # 启动时预建连接数
            blocking=True,  # 池满时阻塞等待而非报错
            ping=1,  # 每次取用时检测连接可用性
            host=mysql_config["host"],
            port=mysql_config["port"],
            user=mysql_config["user"],
            password=password,
            database=mysql_config["database"],
            charset="utf8mb4",
            autocommit=True,
            max_allowed_packet=16777216,  # 16MB
            connect_timeout=10,
            read_timeout=30,
            write_timeout=30,
        )
        logger.success("数据库连接池创建成功")
        return pool

    def _pooled_connection(self) -> object:
        """从连接池借用一个连接（惰性创建连接池）"""
        if self._pool is None:
            self._pool = self._build_pool()
        return self._pool.connection()

    @contextmanager
    def get_cursor(self):
        """获取数据库游标的上下文管理器

        从连接池借用一个独立连接，退出时关闭游标并归还连接到池中。
        """
        conn = self._connection_factory()
        cursor = None
        try:
            cursor = conn.cursor()
            yield cursor
        except Exception as e:
            logger.fail(f"数据库操作失败: {e}")
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()  # 归还连接到池

    def close(self) -> None:
        """关闭连接池"""
        if self._pool is not None:
            self._pool.close()
            self._pool = None
            logger.info("数据库连接池已关闭")


# 全局数据库连接实例（构造时不建立连接，惰性创建连接池）
db_connection = DatabaseConnection()
