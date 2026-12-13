"""Run with: python -m uvicorn app.main:app --host 127.0.0.1 --port 8000."""

from collections.abc import Sequence
from contextlib import asynccontextmanager
import logging
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartException

from app.api.routes import BODY_LIMIT_MARKER, router
from app.api.calibration_routes import router as calibration_router
from app.api.geometry_routes import router as geometry_router
from app.api.reconstruction_routes import router as reconstruction_router
from app.config import PROJECT_ROOT, Settings
from app.modules.base import BaseProcessor
from app.services.pipeline import Pipeline
from app.services.image_collection import ImageCollectionService


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


class UploadBodyLimitMiddleware:
    """Bound the incoming multipart body before it can fill temporary storage."""

    def __init__(self, app, limit: int):
        self.app = app
        self.limit = limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/api/v1/objects":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers", []))
        try:
            declared_size = int(headers.get(b"content-length", b"0"))
        except ValueError:
            declared_size = 0
        if declared_size > self.limit:
            response = JSONResponse(status_code=413, content={"detail": {
                "code": "upload_too_large", "message": "上传请求超过总大小限制。"}})
            await response(scope, receive, send)
            return
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.limit:
                    # The multipart parser closes its spool files on MultiPartException.
                    raise MultiPartException(BODY_LIMIT_MARKER)
            return message

        await self.app(scope, limited_receive, send)


def create_app(settings: Settings | None = None,
               processors: Sequence[BaseProcessor] | None = None,
               *, pipeline: Pipeline | None = None,
               reconstruction_service=None) -> FastAPI:
    settings = settings or Settings()
    collection_service = ImageCollectionService(settings, processors, pipeline=pipeline)
    if reconstruction_service is None and settings.reconstruction_enabled:
        # Imported lazily so a project without COLMAP never pays for the backend.
        from app.modules.reconstruction.colmap_backend import ColmapBackend
        from app.services.reconstruction_service import ReconstructionService

        command = (settings.colmap_binary,) if settings.colmap_binary else ("colmap",)
        backends = [ColmapBackend(command, timeout_seconds=settings.reconstruction_timeout_seconds,
                                  max_images=settings.reconstruction_max_images)]
        if settings.hunyuan_secret_id and settings.hunyuan_secret_key:
            from app.modules.reconstruction.hunyuan_backend import HunyuanBackend
            from app.modules.reconstruction.hunyuan_client import HunyuanClient

            client = HunyuanClient(settings.hunyuan_secret_id, settings.hunyuan_secret_key,
                                   region=settings.hunyuan_region)
            backends.append(HunyuanBackend(
                client, version=settings.hunyuan_version, face_count=settings.hunyuan_face_count,
                enable_pbr=settings.hunyuan_enable_pbr, max_views=settings.hunyuan_max_views,
                pick_views=settings.hunyuan_pick_views,
                poll_seconds=settings.hunyuan_poll_seconds,
                timeout_seconds=settings.hunyuan_timeout_seconds))
        reconstruction_service = ReconstructionService(
            settings,
            backends=tuple(backends),
            job_timeout_seconds=settings.reconstruction_timeout_seconds,
            max_artifact_bytes=settings.reconstruction_max_artifact_bytes,
        )
        reconstruction_service.recover()
    holder = {"service": reconstruction_service}

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        yield
        if holder["service"] is not None:
            holder["service"].shutdown()

    application = FastAPI(title="其命维新 · 物体信息输入与数字化模块", version="0.1.0",
                          description="旧物改造主项目的基础模块：图片输入、元数据、质量筛查及可切换后端的可选框选前景分割。",
                          lifespan=lifespan)
    application.state.settings = settings
    application.state.storage = collection_service.storage
    application.state.collection_service = collection_service
    application.state.reconstruction_service = reconstruction_service
    application.add_middleware(UploadBodyLimitMiddleware, limit=settings.max_request_bytes)
    application.mount("/static", StaticFiles(directory=PROJECT_ROOT / "app" / "web"), name="static")
    application.include_router(router)
    # Before the generic /geometry/{kind} download, otherwise "stl" is read as a kind.
    application.include_router(geometry_router)
    application.include_router(reconstruction_router)
    application.include_router(calibration_router)
    @application.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={"detail": {
            "code": "invalid_request", "message": "请求参数不符合要求，请检查名称、图片和物体 ID。"}})

    @application.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        detail = exc.detail if isinstance(exc.detail, dict) else {
            "code": "http_error", "message": "请求的资源不存在或当前请求不可用。"}
        return JSONResponse(status_code=exc.status_code, content={"detail": detail}, headers=exc.headers)

    @application.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception):
        error_id = str(uuid4())
        logger.error("Request failed, error_id=%s", error_id, exc_info=exc)
        return JSONResponse(status_code=500, content={"detail": {
            "code": "internal_error", "message": "处理或保存失败，请重试或查看服务日志。", "error_id": error_id}})

    return application


app = create_app()
