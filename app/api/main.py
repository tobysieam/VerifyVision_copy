"""FastAPI 应用入口。

启动方式：
    uvicorn app.api.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app import __version__
from app.api.routers import admin, auth, detect, images, records, reports
from app.db.connection import get_database
from app.errors import AppError


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用启动时确保数据库表已初始化。"""
    try:
        get_database().initialize()
    except Exception:
        # 具体错误会在请求访问数据库时通过统一异常处理暴露
        pass
    yield


def create_app() -> FastAPI:
    """构建 FastAPI 应用并注册路由与异常处理器。"""
    application = FastAPI(
        title="VerifyVision 图像伪造检测系统 API",
        description="基于深度学习的图像伪造检测系统后端接口（I1-I6）",
        version=__version__,
        lifespan=lifespan,
    )

    @application.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {"loc": [str(part) for part in error.get("loc", [])], "msg": str(error.get("msg", ""))}
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "请求参数校验失败",
                    "details": details,
                }
            },
        )

    application.include_router(auth.router)
    application.include_router(images.router)
    application.include_router(detect.router)
    application.include_router(records.router)
    application.include_router(reports.router)
    application.include_router(admin.router)
    application.include_router(admin.cases_router)

    @application.get("/api/health", tags=["系统"])
    def health() -> dict:
        database = get_database()
        return {
            "status": "ok",
            "name": "VerifyVision",
            "version": __version__,
            "database": database.health_check(),
        }

    return application


app = create_app()
