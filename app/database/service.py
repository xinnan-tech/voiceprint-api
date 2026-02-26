import time
from datetime import datetime
from pathlib import Path

from alembic import command, util
from alembic.config import Config
import sqlalchemy as sa
from sqlmodel import Sequence, Session, SQLModel, create_engine, text
from sqlalchemy.exc import OperationalError, NoInspectionAvailable
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.engine import Engine
from contextlib import asynccontextmanager, contextmanager


from ..utils.time_utils import current_timezone
from ..core.config import settings
from ..core.logger import get_logger

logger = get_logger(__name__)

class DatabaseService:

    def __init__(self):
        self.database_url = settings.database_url
        self.pool_size = settings.pool_size
        self.max_overflow = settings.max_overflow
        self.database_echo = settings.database_echo
        self._sanitize_database_url()
        database_dir = Path(__file__).parent
        self.script_location = database_dir / "alembic"
        self.alembic_cfg_path = database_dir / "alembic.ini"
        self.alembic_log_path = database_dir / "alembic.log"
        self.alembic_table_name = "voiceprint_version"
        self.engine = self._create_engine()
        self.async_engine = self._create_async_engine()

    def _sanitize_database_url(self):
        if self.database_url.startswith("postgres://"):
            self.database_url = self.database_url.replace("postgres://", "postgresql://")

    def _create_engine(self) -> Engine:
        """Create the engine for the database."""
        return create_engine(
            self.database_url,
            connect_args={},
            pool_size=self.pool_size,
            max_overflow=self.max_overflow,
            echo=self.database_echo
        )

    def _create_async_engine(self) -> AsyncEngine:
        """Create the engine for the database."""
        url_components = self.database_url.split("://", maxsplit=1)
        if url_components[0].startswith("sqlite"):
            database_url = "sqlite+aiosqlite://"
            kwargs = {}
        else:
            kwargs = {
                "pool_size": self.pool_size,
                "max_overflow": self.max_overflow,
                "echo": self.database_echo,
            }
            database_url = "postgresql+psycopg://" if url_components[0].startswith("postgresql") else url_components[0]
        database_url += url_components[1]
        return create_async_engine(
            database_url,
            connect_args={},
            **kwargs,
        )

    def init_alembic_cfg(self) -> tuple[Config, bool, str]:
        """Initialize alembic if needed."""
        buffer = self.alembic_log_path.open("w", encoding="utf-8")
        alembic_cfg = Config(stdout=buffer)

        # alembic_cfg.attributes["connection"] = session
        alembic_cfg.set_main_option("script_location", str(self.script_location))
        alembic_cfg.set_main_option("sqlalchemy.url", self.database_url.replace("%", "%%"))
        alembic_cfg.set_main_option("version_table", self.alembic_table_name)

        should_initialize_alembic = False
        database_alembic_version = None
        with self.with_session() as session:
            # If the table does not exist it throws an error
            # so we need to catch it
            try:
                database_alembic_version = session.exec(text(
                    f"SELECT * FROM {self.alembic_table_name}"
                )).first()
            except Exception:  # noqa: BLE001
                logger.debug("数据结构未初始化")
                should_initialize_alembic = True
        return alembic_cfg, should_initialize_alembic, database_alembic_version


    def check_schema_health(self) -> bool:
        inspector = sa.inspect(self.engine)

        model_mapping = self._prepare_model_mapping()
        for table, model in model_mapping.items():
            expected_columns = list(model.model_fields.keys())

            try:
                available_columns = [col["name"] for col in inspector.get_columns(table)]
            except sa.exc.NoSuchTableError:
                logger.debug(f"缺少数据表: {table}")
                return False

            for column in expected_columns:
                if column not in available_columns:
                    logger.debug(f"数据表{table}缺少字段: {column}")
                    return False

        return True

    def _prepare_model_mapping(self) -> dict[str, type[SQLModel]]:
        from .models import VoicePrint
        return  {
            "voiceprints": VoicePrint,
        }

    def run_migrations(self, *, fix=False) -> None:
        # First we need to check if alembic has been initialized
        # If not, we need to initialize it
        # if not self.script_location.exists(): # this is not the correct way to check if alembic has been initialized
        # We need to check if the alembic_version table exists
        # if not, we need to initialize alembic
        # stdout should be something like sys.stdout
        # which is a buffer
        # I don't want to output anything
        # subprocess.DEVNULL is an int
        alembic_cfg, should_initialize_alembic, _ = self.init_alembic_cfg()
        try:
            if should_initialize_alembic:
                try:
                    command.ensure_version(alembic_cfg)
                    # alembic_cfg.attributes["connection"].commit()
                    command.upgrade(alembic_cfg, "head")
                except Exception as exc:
                    alembic_cfg.stdout.close()
                    msg = "初始化数据结构时出错"
                    logger.exception(msg)
                    raise RuntimeError(msg) from exc

            logger.info(f"在“..{str(self.script_location)[-30:]}”目录运行数据结构检测操作...")
            try:
                alembic_cfg.stdout.write(
                    f"{datetime.now(tz=current_timezone()).astimezone()}: 检查数据结构升级...\n"
                )
                command.check(alembic_cfg)
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"数据结构升级检查时发现问题: {exc}")
                if isinstance(exc, util.exc.CommandError | util.exc.AutogenerateDiffsDetected):
                    command.upgrade(alembic_cfg, "head")
                    time.sleep(3)

            try:
                alembic_cfg.stdout.write(
                    f"{datetime.now(tz=current_timezone()).astimezone()}: 检查数据结构升级...\n"
                )
                command.check(alembic_cfg)
            except util.exc.AutogenerateDiffsDetected as exc:
                if not fix:
                    logger.warning(f"数据模型与数据库结构不一致：\n{exc}")
                    return

            if fix:
                self.try_downgrade_upgrade_until_success(alembic_cfg)
        finally:
            # Close the buffer
            alembic_cfg.stdout.close()

    def create_db_and_tables(self) -> None:
        from sqlalchemy import inspect

        inspector = inspect(self.engine)
        table_names = inspector.get_table_names()
        current_tables = self._prepare_model_mapping().keys()

        if table_names and all(table in table_names for table in current_tables):
            logger.debug("数据库表结构已存在")
            return

        alembic_cfg, should_initialize_alembic, database_alembic_version = self.init_alembic_cfg()
        if should_initialize_alembic:
            command.ensure_version(alembic_cfg)

        alembic_cfg.stdout.close()

        if database_alembic_version is not None:
            return

        logger.debug("创建数据库表结构...")
        for table in SQLModel.metadata.sorted_tables:
            try:
                table.create(self.engine, checkfirst=True)
            except OperationalError as oe:
                logger.warning(f"数据表{table}已存在，已忽略创建，异常信息: {oe}")
            except Exception as exc:
                msg = f"创建数据表{table}时出错"
                logger.exception(msg)
                raise RuntimeError(msg) from exc

        with self.with_session() as session:
            # TODO: 每次升级结构时一定要把最新的版本放这里
            last_version = "289442e9b00c"
            session.exec(text(f"insert into {self.alembic_table_name} (version_num) values ('{last_version}');"))
            session.commit()

        # Now check if the required tables exist, if not, something went wrong.
        inspector = inspect(self.engine)
        table_names = inspector.get_table_names()
        for table in current_tables:
            if table not in table_names:
                logger.error("创建数据库和数据表时出错")
                logger.error("请检查数据库配置")
                msg = "创建数据库和数据表时出错"
                raise RuntimeError(msg)

        logger.debug("数据库和数据表创建成功")


    def try_downgrade_upgrade_until_success(self, alembic_cfg, retries=5) -> None:
        # Try -1 then head, if it fails, try -2 then head, etc.
        # until we reach the number of retries
        for i in range(1, retries + 1):
            try:
                command.check(alembic_cfg)
                break
            except util.exc.AutogenerateDiffsDetected as exc:
                # downgrade to base and upgrade again
                logger.warning("数据结构差异比较检测到不一致")
                command.downgrade(alembic_cfg, f"-{i}")
                # wait for the database to be ready
                time.sleep(3)
                command.upgrade(alembic_cfg, "head")

    @contextmanager
    def with_session(self):
        with Session(self.engine) as session:
            yield session

    @asynccontextmanager
    async def with_async_session(self):
        async with AsyncSession(self.async_engine, expire_on_commit=False) as session:
            yield session

db_service = DatabaseService()
