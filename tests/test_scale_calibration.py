"""Scale calibration: measure, derive a scale, rewrite the mesh, update the profile."""

from io import BytesIO
from pathlib import Path

import pytest

from app.models.object_profile import ObjectProfile
from app.services.image_collection import ImageCollectionService, ImageInput
from app.services.scale_calibration import (
    MeshMissingError, ScaleCalibrationError, ScaleCalibrationService,
    compute_scale, measure_obj_extents, write_scaled_obj,
)
from app.storage.local_storage import LocalStorage

CUBE = b"""v 0 0 0
v 10 0 0
v 10 2 0
v 0 2 0
v 0 0 4
v 10 0 4
v 10 2 4
v 0 2 4
f 1 2 3
f 1 3 4
"""


def make_obj(tmp_path: Path, content: bytes = CUBE) -> Path:
    path = tmp_path / "model.obj"
    path.write_bytes(content)
    return path


def attach_mesh(storage: LocalStorage, object_id, mesh: Path) -> None:
    with storage.update_transaction(object_id) as transaction:
        profile = transaction.read_profile()
        profile.geometry.mesh_path = transaction.save_artifact("mesh", mesh, max_bytes=10 * 1024 * 1024)
        profile.geometry.model_status = "ready"
        transaction.save_profile(profile)
        transaction.commit()


def test_measure_extents_orders_longest_first(tmp_path):
    extents = measure_obj_extents(make_obj(tmp_path))
    assert extents == pytest.approx((10.0, 4.0, 2.0))


def test_compute_scale_matches_length_and_reports_agreement(tmp_path):
    extents = measure_obj_extents(make_obj(tmp_path))
    scale, measured, spread = compute_scale(extents, length_mm=65.0, width_mm=26.0, thickness_mm=13.0)
    assert scale == pytest.approx(6.5)
    assert measured == {"length": 65.0, "width": 26.0, "thickness": 13.0}
    assert spread == pytest.approx(0.0)


def test_compute_scale_flags_a_mismatched_measurement(tmp_path):
    extents = measure_obj_extents(make_obj(tmp_path))
    _, _, spread = compute_scale(extents, length_mm=65.0, width_mm=10.0)
    assert spread > 0.35


def test_compute_scale_rejects_non_positive_length(tmp_path):
    extents = measure_obj_extents(make_obj(tmp_path))
    with pytest.raises(ScaleCalibrationError):
        compute_scale(extents, length_mm=0)


def test_write_scaled_obj_multiplies_vertices_only(tmp_path):
    source = make_obj(tmp_path)
    target = tmp_path / "scaled.obj"
    write_scaled_obj(source, target, 2.5)
    lines = target.read_text().splitlines()
    assert lines[0] == "v 0.000000 0.000000 0.000000"
    assert lines[1] == "v 25.000000 0.000000 0.000000"
    assert "f 1 2 3" in lines


def test_service_calibrates_and_republishes_the_mesh(settings, png_bytes, tmp_path):
    collection = ImageCollectionService(settings)
    profile = collection.collect("校准测试", [ImageInput("front.png", BytesIO(png_bytes))])
    storage = LocalStorage(settings.data_dir)
    attach_mesh(storage, profile.object_id, make_obj(tmp_path))

    outcome = ScaleCalibrationService(storage).calibrate(
        profile.object_id, length_mm=65.0, width_mm=26.0, thickness_mm=13.0, note="卡尺")

    assert outcome.scale_mm_per_unit == pytest.approx(6.5)
    assert outcome.discrepancy_percent == pytest.approx(0.0)
    assert outcome.warnings == ()

    updated, _ = storage.read_profile(profile.object_id)
    assert updated.geometry.scale_status == "calibrated"
    assert "卡尺实测" in (updated.geometry.scale_reference or "")
    assert updated.geometry.mesh_path == outcome.mesh_path
    assert updated.geometry.mesh_path.endswith(".obj")

    calibrated = storage.data_dir / updated.geometry.mesh_path
    assert measure_obj_extents(calibrated) == pytest.approx((65.0, 26.0, 13.0), rel=1e-3)


def test_service_rejects_inconsistent_measurements(settings, png_bytes, tmp_path):
    collection = ImageCollectionService(settings)
    profile = collection.collect("校准冲突", [ImageInput("front.png", BytesIO(png_bytes))])
    storage = LocalStorage(settings.data_dir)
    attach_mesh(storage, profile.object_id, make_obj(tmp_path))

    with pytest.raises(ScaleCalibrationError, match="对不上"):
        ScaleCalibrationService(storage).calibrate(profile.object_id, length_mm=65.0, width_mm=5.0)


def test_service_needs_a_mesh_first(settings, png_bytes):
    collection = ImageCollectionService(settings)
    profile = collection.collect("没有网格", [ImageInput("front.png", BytesIO(png_bytes))])
    storage = LocalStorage(settings.data_dir)

    with pytest.raises(MeshMissingError):
        ScaleCalibrationService(storage).calibrate(profile.object_id, length_mm=65.0)


def test_route_reports_missing_mesh(client, png_bytes):
    created = client.post("/api/v1/objects", data={"name": "路由校准"},
                          files={"images": ("front.png", png_bytes, "image/png")})
    object_id = created.json()["object_id"]

    response = client.post(f"/api/v1/objects/{object_id}/geometry/calibration",
                           json={"length_mm": 65.0})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "mesh_missing"


def test_route_rejects_bad_measurement(client):
    response = client.post("/api/v1/objects/00000000-0000-0000-0000-000000000000/geometry/calibration",
                           json={"length_mm": -1})
    assert response.status_code == 422
