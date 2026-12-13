"""STL export and the measurement report built from the stored mesh."""

from io import BytesIO
from pathlib import Path
import struct

import pytest

from app.services.image_collection import ImageCollectionService, ImageInput
from app.services.mesh_export import MeshExportError, measure, write_binary_stl
from app.storage.local_storage import LocalStorage

OBJ = b"""v 0 0 0
v 10 0 0
v 10 4 0
v 0 4 0
v 0 0 2
v 10 0 2
v 10 4 2
v 0 4 2
f 1 2 3
f 1 3 4
"""


def make_object(settings, png_bytes, tmp_path: Path, *, calibrate: bool = False):
    profile = ImageCollectionService(settings).collect(
        "导出测试", [ImageInput("front.png", BytesIO(png_bytes))])
    storage = LocalStorage(settings.data_dir)
    mesh = tmp_path / "model.obj"
    mesh.write_bytes(OBJ)
    with storage.update_transaction(profile.object_id) as transaction:
        staged = transaction.read_profile()
        staged.geometry.mesh_path = transaction.save_artifact("mesh", mesh, max_bytes=10 * 1024 * 1024)
        staged.geometry.model_status = "ready"
        transaction.save_profile(staged)
        transaction.commit()
    return storage, profile.object_id


def test_measure_reads_counts_and_extents(tmp_path):
    path = tmp_path / "model.obj"
    path.write_bytes(OBJ)
    facts = measure(path)
    assert facts.vertices == 8
    assert facts.faces == 2
    assert facts.extents == pytest.approx((10.0, 4.0, 2.0))


def test_binary_stl_has_a_header_and_the_right_triangle_count(tmp_path):
    source = tmp_path / "model.obj"
    source.write_bytes(OBJ)
    target = tmp_path / "model.stl"
    write_binary_stl(source, target)

    raw = target.read_bytes()
    assert raw[:5] == b"STL b"
    count = struct.unpack("<I", raw[80:84])[0]
    assert count == 2
    assert len(raw) == 84 + count * 50


def test_mesh_without_faces_is_rejected(tmp_path):
    source = tmp_path / "empty.obj"
    source.write_text("v 0 0 0\nv 1 0 0\n", encoding="utf-8")
    with pytest.raises(MeshExportError):
        measure(source)


def test_report_is_unitless_before_calibration(client, png_bytes, settings, tmp_path):
    storage, object_id = make_object(settings, png_bytes, tmp_path)
    response = client.get(f"/api/v1/objects/{object_id}/geometry/report")
    assert response.status_code == 200
    body = response.json()
    assert body["units"] == "unitless"
    assert body["dimensions_mm"] is None
    assert body["faces"] == 2


def test_report_and_stl_after_calibration(client, png_bytes, settings, tmp_path):
    storage, object_id = make_object(settings, png_bytes, tmp_path)
    calibrated = client.post(f"/api/v1/objects/{object_id}/geometry/calibration",
                             json={"length_mm": 65.0, "width_mm": 26.0, "thickness_mm": 13.0})
    assert calibrated.status_code == 200

    report = client.get(f"/api/v1/objects/{object_id}/geometry/report").json()
    assert report["units"] == "mm"
    assert report["scale_mm_per_unit"] == pytest.approx(6.5, rel=1e-3)
    assert report["dimensions_mm"] == pytest.approx([65.0, 26.0, 13.0], rel=1e-2)

    stl = client.get(f"/api/v1/objects/{object_id}/geometry/stl")
    assert stl.status_code == 200
    assert stl.headers["content-type"] == "model/stl"
    assert len(stl.content) == 84 + 2 * 50


def test_dimensions_endpoint_maps_each_role_to_an_axis(client, png_bytes, settings, tmp_path):
    storage, object_id = make_object(settings, png_bytes, tmp_path)
    body = client.get(f"/api/v1/objects/{object_id}/geometry/dimensions").json()
    assert body["axes"]["X"] == pytest.approx(10.0)
    assert body["mapping"] == {"length": "X", "width": "Y", "thickness": "Z"}


def test_calibration_response_says_which_axis_each_length_used(client, png_bytes, settings, tmp_path):
    storage, object_id = make_object(settings, png_bytes, tmp_path)
    response = client.post(f"/api/v1/objects/{object_id}/geometry/calibration",
                           json={"length_mm": 65.0, "width_mm": 26.0, "thickness_mm": 13.0})
    assert response.status_code == 200
    assert response.json()["mapping"] == {"length": "X", "width": "Y", "thickness": "Z"}


def test_stl_needs_a_mesh(client, png_bytes):
    created = client.post("/api/v1/objects", data={"name": "无网格"},
                          files={"images": ("front.png", png_bytes, "image/png")})
    object_id = created.json()["object_id"]
    response = client.get(f"/api/v1/objects/{object_id}/geometry/stl")
    assert response.status_code == 409
