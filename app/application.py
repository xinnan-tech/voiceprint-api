import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.security import HTTPBearer
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.openapi.docs import get_swagger_ui_html, get_redoc_html
from fastapi.openapi.utils import get_openapi

from .api.v1.api import api_router
from .services.voiceprint_service import voiceprint_service
from .database.connection import db_connection
from .utils.audio_utils import audio_processor
from .core.config import settings
from loguru import logger
from .core.version import VERSION
import time


def build_cors_config(origins, allow_credentials: bool) -> dict:
    """构建 CORS 中间件参数，并强制修正不安全组合。

    根据 CORS 规范，通配来源 ``"*"`` 不能与 ``allow_credentials=True`` 同时使用
    （浏览器会拒绝，且存在安全风险）。此处在检测到该组合时自动关闭凭证。
    """
    if "*" in origins and allow_credentials:
        logger.warning(
            "CORS 配置不安全：通配来源 '*' 与 allow_credentials=True 不兼容，已自动关闭凭证"
        )
        allow_credentials = False
    return {
        "allow_origins": origins,
        "allow_credentials": allow_credentials,
        "allow_methods": ["*"],
        "allow_headers": ["*"],
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期。

    启动时：清理上次运行遗留的过期临时文件；预热模型（加载并做一次推理，消除
    首个请求的延迟）。关闭时：关闭数据库连接池（替代原 __del__ 清理）。

    设置环境变量 ``VOICEPRINT_SKIP_WARMUP=1`` 可跳过预热（用于测试，避免加载模型）。
    """
    # 启动：清理残留临时文件
    audio_processor.cleanup_stale_temp_files()

    if os.getenv("VOICEPRINT_SKIP_WARMUP") != "1":
        voiceprint_service.warmup()

    try:
        yield
    finally:
        # 关闭：释放数据库连接池
        db_connection.close()


def create_app() -> FastAPI:
    """创建FastAPI应用实例"""

    # 创建安全模式
    security = HTTPBearer(description="接口令牌")

    # 创建应用
    app = FastAPI(
        title="3D-Speaker 声纹识别API",
        description="基于3D-Speaker的声纹注册与识别服务",
        version=VERSION,
        docs_url=None,  # 禁用默认的docs路径
        redoc_url=None,  # 禁用默认的redoc路径
        lifespan=lifespan,
    )

    # 添加CORS中间件（来源与凭证由配置决定，并强制修正不安全组合）
    app.add_middleware(
        CORSMiddleware,
        **build_cors_config(
            settings.cors_origins, settings.cors_allow_credentials
        ),
    )

    # 注册API路由
    app.include_router(api_router, prefix="/voiceprint")

    # 自定义OpenAPI文档路径
    @app.get("/voiceprint/openapi.json", include_in_schema=False)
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
    @app.get("/voiceprint/docs", include_in_schema=False)
    async def custom_swagger_ui_html():
        """自定义Swagger UI文档页面"""
        return get_swagger_ui_html(
            openapi_url="/voiceprint/openapi.json",
            title=app.title + " - Swagger UI",
            swagger_js_url="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.9.0/swagger-ui-bundle.js",
            swagger_css_url="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.9.0/swagger-ui.css",
        )

    # 自定义ReDoc文档
    @app.get("/voiceprint/redoc", include_in_schema=False)
    async def custom_redoc_html():
        """自定义ReDoc文档页面"""
        return get_redoc_html(
            openapi_url="/voiceprint/openapi.json",
            title=app.title + " - ReDoc",
            redoc_js_url="https://cdn.jsdelivr.net/npm/redoc@2.1.3/bundles/redoc.standalone.js",
        )

    # 根路径
    @app.get("/", include_in_schema=False)
    def root():
        """根路径，自动跳转到API文档"""
        return RedirectResponse(url="/voiceprint/docs")

    # /voiceprint/ 跳转到 /voiceprint/docs
    @app.get("/voiceprint/", include_in_schema=False)
    def voiceprint_root():
        return RedirectResponse(url="/voiceprint/docs")

    return app


# 创建应用实例
app = create_app()
