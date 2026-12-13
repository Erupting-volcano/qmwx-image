"""Geometry exports: a print-ready STL and a measurement report for one object."""

import logging
import os
import struct
import tempfile
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from app.services.mesh_export import MeshExportError, measure, measure_axes, write_binary_stl
from app.storage.local_storage import CorruptProfileError, ProfileNotFoundError, resolve_artifact_path

logger = logging.getLogger(__name__)
router = APIRouter()


def api_error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"code": code, "message": message})


def _mesh_path(request: Request, object_id: UUID) -> tuple[Path, object]:
    settings = request.app.state.settings
    storage = request.app.state.storage
    profile, _ = storage.read_profile(object_id)
    relative = profile.geometry.mesh_path
    if not relative:
        raise api_error(409, "mesh_missing", "这个物体还没有网格模型。")
    path = resolve_artifact_path(storage.data_dir, object_id, relative,
                                 max_bytes=settings.reconstruction_max_artifact_bytes,
                                 expected_kind="mesh")
    if path.suffix.lower() != ".obj":
        raise api_error(422, "unsupported_mesh", "当前只支持从 OBJ 网格导出。")
    return path, profile


@router.get("/api/v1/objects/{object_id}/geometry/stl")
async def download_stl(request: Request, object_id: UUID):
    """Convert the stored OBJ to binary STL on demand so both formats stay available."""
    try:
        path, _ = await run_in_threadpool(_mesh_path, request, object_id)
        handle, name = tempfile.mkstemp(suffix=".stl")
        os.close(handle)
        target = Path(name)
        facts = await run_in_threadpool(write_binary_stl, path, target)
    except ProfileNotFoundError as exc:
        raise api_error(404, "object_not_found", "未找到该物体档案。") from exc
    except CorruptProfileError as exc:
        raise api_error(500, "profile_unavailable", "档案读取校验失败。") from exc
    except (MeshExportError, ValueError, OSError) as exc:
        logger.warning("STL export failed for %s: %s", object_id, exc)
        raise api_error(422, "export_failed", "无法把这个网格转换为 STL。") from exc

    logger.info("STL export for %s: %d faces", object_id, facts.faces)
    return FileResponse(target, media_type="model/stl", filename=f"{object_id}.stl",
                        background=BackgroundTask(target.unlink, missing_ok=True))


@router.get("/api/v1/objects/{object_id}/geometry/dimensions")
async def geometry_dimensions(request: Request, object_id: UUID) -> dict:
    """Per-axis extents and which axis each measured role would use."""
    try:
        path, profile = await run_in_threadpool(_mesh_path, request, object_id)
        axes, roles = await run_in_threadpool(measure_axes, path)
    except ProfileNotFoundError as exc:
        raise api_error(404, "object_not_found", "未找到该物体档案。") from exc
    except CorruptProfileError as exc:
        raise api_error(500, "profile_unavailable", "档案读取校验失败。") from exc
    except (MeshExportError, ValueError, OSError) as exc:
        raise api_error(422, "measure_failed", "无法读取这个网格的尺寸。") from exc

    return {
        "axes": {name: round(value, 4) for name, value in axes.items()},
        "mapping": roles,
        "scale_status": profile.geometry.scale_status,
        "scale_mm_per_unit": profile.geometry.scale_mm_per_unit,
    }


@router.get("/api/v1/objects/{object_id}/geometry/report")
async def geometry_report(request: Request, object_id: UUID) -> dict:
    """Everything the archive knows about size, in one readable record."""
    try:
        path, profile = await run_in_threadpool(_mesh_path, request, object_id)
        facts = await run_in_threadpool(measure, path)
    except ProfileNotFoundError as exc:
        raise api_error(404, "object_not_found", "未找到该物体档案。") from exc
    except CorruptProfileError as exc:
        raise api_error(500, "profile_unavailable", "档案读取校验失败。") from exc
    except (MeshExportError, ValueError, OSError) as exc:
        raise api_error(422, "report_failed", "无法读取这个网格的尺寸。") from exc

    geometry = profile.geometry
    # Calibration rewrites the mesh into millimetres, so a calibrated mesh is
    # already metric; scale_mm_per_unit only describes the units before that.
    calibrated = geometry.scale_status == "calibrated"
    dimensions = [round(value, 2) for value in facts.extents] if calibrated else None
    scale = geometry.scale_mm_per_unit if calibrated else None

    return {
        "object_id": str(object_id),
        "name": profile.name,
        "mesh_path": geometry.mesh_path,
        "vertices": geometry.mesh_vertices or facts.vertices,
        "faces": geometry.mesh_faces or facts.faces,
        "model_extents": [round(value, 4) for value in facts.extents],
        "units": "mm" if dimensions else "unitless",
        "scale_status": geometry.scale_status,
        "scale_mm_per_unit": scale,
        "scale_reference": geometry.scale_reference,
        "dimensions_mm": dimensions,
        "quality_notes": list(geometry.quality_notes),
    }
