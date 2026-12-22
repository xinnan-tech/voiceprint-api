from contextlib import asynccontextmanager
from pathlib import Path

from alembic.util import CommandError
from fastapi import FastAPI, Request
from fastapi.security import HTTPBearer
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from apscheduler.schedulers.background import BackgroundScheduler
from fastapi.openapi.docs import get_swagger_ui_html, get_redoc_html
from fastapi.openapi.utils import get_openapi
from sqlalchemy import text

from .api.v1.api import api_router
from .core.config import settings
from .core.version import VERSION
from .core.logger import get_logger
from .database.service import db_service
from .services.voiceprint_service import voiceprint_service
from .utils.time_utils import current_timezone

logger = get_logger(__name__)
HTML_DIR = Path(__file__).resolve().parent / "html"
CONSOLE_INDEX_PATH = HTML_DIR / "dash.html"
HOME_INDEX_PATH = HTML_DIR / "index.html"

def _run_temp_voiceprint_cleanup_job() -> None:
    """执行临时声纹清理任务。"""
    try:
        voiceprint_service.cleanup_expired_temp_voiceprints()
    except Exception as exc:
        logger.error(f"临时声纹清理任务执行失败: {exc}")


def create_cleanup_scheduler() -> BackgroundScheduler | None:
    """创建并配置临时声纹清理调度器。"""
    if not settings.temp_voiceprint_cleanup_enabled:
        logger.info("临时声纹自动清理已禁用")
        return None

    scheduler = BackgroundScheduler(timezone=current_timezone())
    scheduler.add_job(
        _run_temp_voiceprint_cleanup_job,
        trigger="cron",
        hour=settings.temp_voiceprint_cleanup_hour,
        minute=settings.temp_voiceprint_cleanup_minute,
        id="temp_voiceprint_cleanup",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    return scheduler

def initialize_services(*, fix_migration: bool = False, clean_old_data: bool = False) -> None:

    # 初始化数据库
    try:
        db_service.create_db_and_tables()
    except Exception as exc:
        # if the exception involves tables already existing
        # we can ignore it
        if "already exists" not in str(exc):
            msg = "创建数据数据结构失败"
            logger.exception(msg)
            raise RuntimeError(msg) from exc

    try:
        db_service.check_schema_health()
    except Exception as exc:
        msg = "检查数据结构失败"
        logger.exception(msg)
        raise RuntimeError(msg) from exc

    try:
        db_service.run_migrations(fix=False)
    except CommandError as exc:
        # if "overlaps with other requested revisions" or "Can't locate revision identified by"
        # are not in the exception, we can't handle it
        if "overlaps with other requested revisions" not in str(
            exc
        ) and "Can't locate revision identified by" not in str(exc):
            raise
        # This means there's wrong revision in the DB
        # We need to delete the alembic_version table
        # and run the migrations again
        logger.warning("数据库中存在错误的修订版本，准备删除alembic_version表并重新运行升级")
        with db_service.with_session() as session:
            session.exec(text(f"DROP TABLE {db_service.alembic_table_name}"))
        db_service.run_migrations(fix=False)
    except Exception as exc:
        # if the exception involves tables already existing
        # we can ignore it
        if "already exists" not in str(exc):
            logger.exception(exc)
        raise
    logger.debug("数据库已初始化")
    
def get_lifespan(*, fix_migration=False):

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        scheduler = None
        try:
            initialize_services(fix_migration=fix_migration)
            scheduler = create_cleanup_scheduler()
            if scheduler is not None:
                scheduler.start()
                _app.state.scheduler = scheduler
                logger.info(
                    "临时声纹清理任务已启动，每日执行时间: "
                    f"{settings.temp_voiceprint_cleanup_hour:02d}:"
                    f"{settings.temp_voiceprint_cleanup_minute:02d}"
                )
            yield
        except Exception as exc:
            logger.exception("应用启动失败")
            raise RuntimeError("应用启动失败") from exc
        finally:
            if scheduler is not None:
                scheduler.shutdown(wait=False)
                logger.info("临时声纹清理调度器已停止")
            voiceprint_service.shutdown()
    return lifespan

def create_app() -> FastAPI:
    """创建FastAPI应用实例"""

    # 创建安全模式
    security = HTTPBearer(description="接口令牌", auto_error=False)
    lifespan = get_lifespan()

    # 创建应用
    app = FastAPI(
        lifespan=lifespan,
        title="3D-Speaker 声纹识别API",
        description="基于3D-Speaker的声纹注册与识别服务",
        version=VERSION,
        docs_url=None,  # 禁用默认的docs路径
        redoc_url=None,  # 禁用默认的redoc路径
    )

    # 添加CORS中间件
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # 生产环境中应该限制具体域名
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 注册API路由
    app.include_router(api_router, prefix="/voiceprint")

    # 自定义OpenAPI文档路径
    @app.get("/openapi.json", include_in_schema=False)
    async def custom_openapi():
        """自定义OpenAPI JSON路径"""
        if app.openapi_schema:
            return app.openapi_schema
        app.openapi_schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
        )
        return app.openapi_schema

    # 自定义Swagger UI文档
    @app.get("/docs", include_in_schema=False)
    async def custom_swagger_ui_html():
        """自定义Swagger UI文档页面"""
        return get_swagger_ui_html(
            openapi_url="/openapi.json",
            title=app.title + " - Swagger UI",
            swagger_js_url="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.9.0/swagger-ui-bundle.js",
            swagger_css_url="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.9.0/swagger-ui.css",
        )

    # 自定义ReDoc文档
    @app.get("/redoc", include_in_schema=False)
    async def custom_redoc_html():
        """自定义ReDoc文档页面"""
        return get_redoc_html(
            openapi_url="/openapi.json",
            title=app.title + " - ReDoc",
            redoc_js_url="https://cdn.jsdelivr.net/npm/redoc@2.1.3/bundles/redoc.standalone.js",
        )

    # 根路径
    @app.get("/", include_in_schema=False)
    def root():
        """根路径，返回首页。"""
        return FileResponse(HOME_INDEX_PATH)

    @app.get("/index", include_in_schema=False)
    @app.get("/index.html", include_in_schema=False)
    def index_page():
        """主页入口。"""
        return FileResponse(HOME_INDEX_PATH)

    @app.get("/console", include_in_schema=False)
    @app.get("/dash", include_in_schema=False)
    @app.get("/dash.html", include_in_schema=False)
    def dash_page():
        """控制台页面入口。"""
        return FileResponse(CONSOLE_INDEX_PATH)

    # /voiceprint/ 跳转到 /voiceprint/docs
    @app.get("/voiceprint/", include_in_schema=False)
    def voiceprint_root():
        return RedirectResponse(url="/")

    return app

# 创建应用实例
app = create_app()
