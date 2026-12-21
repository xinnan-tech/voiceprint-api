import os
import unittest
from unittest.mock import MagicMock, PropertyMock, patch

from fastapi.testclient import TestClient

os.environ["VOICEPRINT_SKIP_MODEL_INIT"] = "1"

from app.application import create_app, create_cleanup_scheduler


class ApplicationTestCase(unittest.TestCase):
    """验证应用层调度器装配逻辑。"""

    def test_create_cleanup_scheduler_registers_daily_cleanup_job(self) -> None:
        """启用自动清理时应注册每日定时任务。"""
        with patch.object(
            type(__import__("app.application", fromlist=["settings"]).settings),
            "temp_voiceprint_cleanup_enabled",
            new_callable=PropertyMock,
            return_value=True,
        ), patch.object(
            type(__import__("app.application", fromlist=["settings"]).settings),
            "temp_voiceprint_cleanup_hour",
            new_callable=PropertyMock,
            return_value=2,
        ), patch.object(
            type(__import__("app.application", fromlist=["settings"]).settings),
            "temp_voiceprint_cleanup_minute",
            new_callable=PropertyMock,
            return_value=30,
        ), patch(
            "app.application.current_timezone",
            return_value="Asia/Shanghai",
        ), patch("app.application.BackgroundScheduler") as scheduler_cls:
            scheduler = MagicMock()
            scheduler_cls.return_value = scheduler

            result = create_cleanup_scheduler()

        self.assertIs(result, scheduler)
        scheduler_cls.assert_called_once_with(timezone="Asia/Shanghai")
        scheduler.add_job.assert_called_once()
        add_job_call = scheduler.add_job.call_args
        self.assertEqual(add_job_call.kwargs["trigger"], "cron")
        self.assertEqual(add_job_call.kwargs["hour"], 2)
        self.assertEqual(add_job_call.kwargs["minute"], 30)
        self.assertEqual(add_job_call.kwargs["id"], "temp_voiceprint_cleanup")
        self.assertTrue(add_job_call.kwargs["replace_existing"])

    def test_create_cleanup_scheduler_returns_none_when_disabled(self) -> None:
        """禁用自动清理时不应创建调度器。"""
        with patch.object(
            type(__import__("app.application", fromlist=["settings"]).settings),
            "temp_voiceprint_cleanup_enabled",
            new_callable=PropertyMock,
            return_value=False,
        ), patch("app.application.BackgroundScheduler") as scheduler_cls:
            result = create_cleanup_scheduler()

        self.assertIsNone(result)
        scheduler_cls.assert_not_called()

    def test_console_page_is_available(self) -> None:
        """控制台入口页应可访问。"""
        with patch("app.application.initialize_services"), patch(
            "app.application.create_cleanup_scheduler",
            return_value=None,
        ):
            app = create_app()
            with TestClient(app) as client:
                response = client.get("/console")

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("声纹控制台", response.text)


class ApplicationAssemblyTestCase(unittest.TestCase):
    """验证应用装配、生命周期与静态页面路由。"""

    def setUp(self) -> None:
        """屏蔽数据库初始化与模型关闭，构造可测试的应用。"""
        self.init_patcher = patch(
            "app.application.initialize_services"
        )
        self.shutdown_patcher = patch(
            "app.application.voiceprint_service.shutdown"
        )
        self.scheduler_patcher = patch(
            "app.application.create_cleanup_scheduler", return_value=None
        )
        self.mock_init = self.init_patcher.start()
        self.mock_shutdown = self.shutdown_patcher.start()
        self.scheduler_patcher.start()
        self.addCleanup(self.init_patcher.stop)
        self.addCleanup(self.shutdown_patcher.stop)
        self.addCleanup(self.scheduler_patcher.stop)

    def test_lifespan_initializes_and_shuts_down(self) -> None:
        """应用生命周期应初始化服务并在退出时释放资源。"""
        app = create_app()
        with TestClient(app) as client:
            response = client.get("/openapi.json")
            self.assertEqual(response.status_code, 200)
        self.mock_init.assert_called_once()
        self.mock_shutdown.assert_called_once()

    def test_lifespan_starts_and_stops_scheduler(self) -> None:
        """存在调度器时应启动并在退出时关闭。"""
        mock_scheduler = MagicMock()
        with patch(
            "app.application.create_cleanup_scheduler",
            return_value=mock_scheduler,
        ):
            app = create_app()
            with TestClient(app):
                mock_scheduler.start.assert_called_once()
            mock_scheduler.shutdown.assert_called_once_with(wait=False)

    def test_lifespan_failure_raises_runtime_error(self) -> None:
        """初始化失败时应用启动应抛出 RuntimeError。"""
        self.mock_init.side_effect = RuntimeError("db down")
        app = create_app()
        with self.assertRaises(RuntimeError):
            with TestClient(app):
                pass

    def test_static_pages_and_docs_routes(self) -> None:
        """首页、控制台与文档路由应可访问。"""
        app = create_app()
        with TestClient(app) as client:
            for path in ["/", "/index", "/console", "/dash"]:
                response = client.get(path)
                self.assertEqual(response.status_code, 200, path)
            docs_response = client.get("/docs")
            self.assertEqual(docs_response.status_code, 200)
            redoc_response = client.get("/redoc")
            self.assertEqual(redoc_response.status_code, 200)
            redirect_response = client.get(
                "/voiceprint/", follow_redirects=False
            )
            self.assertIn(redirect_response.status_code, (302, 307))

    def test_openapi_schema_is_cached(self) -> None:
        """OpenAPI schema 应缓存复用。"""
        app = create_app()
        with TestClient(app) as client:
            first = client.get("/openapi.json").json()
            second = client.get("/openapi.json").json()
        self.assertEqual(first, second)
        self.assertIsNotNone(app.openapi_schema)


class InitializeServicesTestCase(unittest.TestCase):
    """验证 initialize_services 的数据库初始化容错分支。"""

    def test_ignores_already_exists_error(self) -> None:
        """表已存在错误应被忽略。"""
        from app.application import initialize_services

        with patch(
            "app.application.db_service.create_db_and_tables",
            side_effect=RuntimeError("table already exists"),
        ), patch(
            "app.application.db_service.check_schema_health"
        ), patch(
            "app.application.db_service.run_migrations"
        ):
            initialize_services()

    def test_raises_on_other_create_error(self) -> None:
        """其他建表错误应包装为 RuntimeError 抛出。"""
        from app.application import initialize_services

        with patch(
            "app.application.db_service.create_db_and_tables",
            side_effect=RuntimeError("connection refused"),
        ):
            with self.assertRaises(RuntimeError):
                initialize_services()

    def test_schema_health_failure_raises(self) -> None:
        """结构健康检查失败应抛出 RuntimeError。"""
        from app.application import initialize_services

        with patch(
            "app.application.db_service.create_db_and_tables"
        ), patch(
            "app.application.db_service.check_schema_health",
            side_effect=RuntimeError("bad schema"),
        ):
            with self.assertRaises(RuntimeError):
                initialize_services()

    def test_cleanup_job_swallows_service_error(self) -> None:
        """清理任务异常应被捕获而不是向调度器抛出。"""
        from app.application import _run_temp_voiceprint_cleanup_job

        with patch(
            "app.application.voiceprint_service.cleanup_expired_temp_voiceprints",
            side_effect=RuntimeError("cleanup boom"),
        ):
            _run_temp_voiceprint_cleanup_job()


class MigrationRecoveryTestCase(unittest.TestCase):
    """验证数据库迁移错误修订的自动恢复分支。"""

    def test_wrong_revision_drops_alembic_table_and_retries(self) -> None:
        """错误修订版本应删除 alembic 版本表后重试迁移。"""
        from alembic.util import CommandError
        from app.application import initialize_services

        mock_session = MagicMock()
        session_cm = MagicMock()
        session_cm.__enter__ = MagicMock(return_value=mock_session)
        session_cm.__exit__ = MagicMock(return_value=False)
        with patch("app.application.db_service") as mock_db:
            mock_db.alembic_table_name = "voiceprint_version"
            mock_db.with_session.return_value = session_cm
            mock_db.run_migrations.side_effect = [
                CommandError("Can't locate revision identified by 'abc123'"),
                None,
            ]
            initialize_services()

        self.assertEqual(mock_db.run_migrations.call_count, 2)
        mock_session.exec.assert_called_once()
        drop_sql = str(mock_session.exec.call_args.args[0])
        self.assertIn("DROP TABLE voiceprint_version", drop_sql)

    def test_unrelated_command_error_propagates(self) -> None:
        """无关的 CommandError 应直接向上传播。"""
        from alembic.util import CommandError
        from app.application import initialize_services

        with patch("app.application.db_service") as mock_db:
            mock_db.run_migrations.side_effect = CommandError("syntax error")
            with self.assertRaises(CommandError):
                initialize_services()

        mock_db.run_migrations.assert_called_once()

    def test_migration_already_exists_error_propagates(self) -> None:
        """迁移遇到表已存在错误时仍应向上抛出。"""
        from app.application import initialize_services

        with patch("app.application.db_service") as mock_db:
            mock_db.run_migrations.side_effect = RuntimeError(
                "table voiceprints already exists"
            )
            with self.assertRaises(RuntimeError):
                initialize_services()


class MigrationUnknownErrorTestCase(unittest.TestCase):
    """验证迁移阶段未知异常的日志与传播。"""

    def test_migration_unknown_error_propagates(self) -> None:
        """迁移遇到未知异常应记录日志并向上抛出。"""
        from app.application import initialize_services

        with patch("app.application.db_service") as mock_db:
            mock_db.run_migrations.side_effect = RuntimeError("network down")
            with self.assertRaises(RuntimeError):
                initialize_services()


class OpenApiRouteTestCase(unittest.TestCase):
    """验证自定义 OpenAPI 路由的生成与缓存。"""

    def _find_openapi_endpoint(self, app):
        """从路由表中找到自定义 openapi 路由函数（排除内置 setup 路由）。"""
        for route in app.routes:
            if getattr(route, "path", None) != "/openapi.json":
                continue
            endpoint = getattr(route, "endpoint", None)
            if endpoint is not None and endpoint.__name__ == "custom_openapi":
                return endpoint
        raise AssertionError("未找到自定义 /openapi.json 路由")

    def test_openapi_generated_when_cache_empty(self) -> None:
        """缓存为空时应生成 schema 并写入缓存。"""
        import asyncio

        app = create_app()
        endpoint = self._find_openapi_endpoint(app)
        app.openapi_schema = None

        schema = asyncio.run(endpoint())

        self.assertIn("openapi", schema)
        self.assertIs(app.openapi_schema, schema)

    def test_openapi_returns_cached_schema(self) -> None:
        """缓存存在时应直接返回缓存对象。"""
        import asyncio

        app = create_app()
        endpoint = self._find_openapi_endpoint(app)
        cached = {"openapi": "3.1.0", "cached": True}
        app.openapi_schema = cached

        schema = asyncio.run(endpoint())

        self.assertIs(schema, cached)


if __name__ == "__main__":
    unittest.main()