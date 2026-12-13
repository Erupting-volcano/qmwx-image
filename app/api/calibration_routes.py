"""HTTP surface for scale calibration: measured millimetres in, calibrated mesh out."""

import logging
from uuid import UUID

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.services.scale_calibration import (
    MeshMissingError, ScaleCalibrationError, ScaleCalibrationService,
)
from app.storage.local_storage import CorruptProfileError, ProfileNotFoundError

logger = logging.getLogger(__name__)
router = APIRouter()


class CalibrationBody(BaseModel):
    """At least the length is required; the other two check that the mapping is sane."""

    length_mm: float = Field(gt=0, le=10_000)
    width_mm: float | None = Field(default=None, gt=0, le=10_000)
    thickness_mm: float | None = Field(default=None, gt=0, le=10_000)
    note: str | None = Field(default=None, max_length=200)


def api_error(status_code: int, code: str, message: str):
    from fastapi import HTTPException
    return HTTPException(status_code=status_code, detail={"code": code, "message": message})


@router.post("/api/v1/objects/{object_id}/geometry/calibration")
async def calibrate_geometry(request: Request, object_id: UUID, body: CalibrationBody) -> dict:
    settings = request.app.state.settings
    service = ScaleCalibrationService(request.app.state.storage,
                                      max_artifact_bytes=settings.reconstruction_max_artifact_bytes)
    try:
        outcome = await run_in_threadpool(
            service.calibrate, object_id,
            length_mm=body.length_mm, width_mm=body.width_mm,
            thickness_mm=body.thickness_mm, note=body.note)
    except ProfileNotFoundError as exc:
        raise api_error(404, "object_not_found", "未找到该物体档案。") from exc
    except CorruptProfileError as exc:
        raise api_error(500, "profile_unavailable", "档案读取校验失败，请查看服务日志。") from exc
    except MeshMissingError as exc:
        raise api_error(409, "mesh_missing", str(exc)) from exc
    except ScaleCalibrationError as exc:
        raise api_error(422, "calibration_rejected", str(exc)) from exc

    return {
        "scale_mm_per_unit": round(outcome.scale_mm_per_unit, 6),
        "measured_mm": outcome.measured_mm,
        "model_extents": [round(value, 6) for value in outcome.model_extents],
        "mapping": outcome.mapping,
        "discrepancy_percent": round(outcome.discrepancy_percent, 2),
        "mesh_path": outcome.mesh_path,
        "warnings": list(outcome.warnings),
    }
