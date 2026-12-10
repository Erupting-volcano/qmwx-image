"""Prove the calibration endpoint with a real mesh, without spending any credits.

The mesh is attached to a freshly created object exactly the way a finished
reconstruction job would attach it, then the HTTP endpoint calibrates it.
"""

from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402

MESH = ROOT / "var" / "hunyuan-smoke" / "20261210-203030" / "model" / "eb40a2f936881091f74a61de33ad845e.obj"
IMAGE = Path(r"D:\图像模块\图像采集\混元多视图\front.jpg")
LENGTH_MM = 65.0


def main() -> int:
    if not MESH.exists():
        print("缺少网格:", MESH)
        return 2
    if not IMAGE.exists():
        print("缺少图片:", IMAGE)
        return 2

    with tempfile.TemporaryDirectory() as scratch:
        settings = Settings(data_dir=Path(scratch) / "data", reconstruction_enabled=False,
                            segmentation_enabled=False)
        app = create_app(settings)
        with TestClient(app) as client:
            created = client.post("/api/v1/objects", data={"name": "校准演示"},
                                  files={"images": ("front.jpg", IMAGE.read_bytes(), "image/jpeg")})
            object_id = created.json()["object_id"]
            print("object:", object_id)

            storage = app.state.storage
            with storage.update_transaction(__import__("uuid").UUID(object_id)) as transaction:
                profile = transaction.read_profile()
                profile.geometry.mesh_path = transaction.save_artifact(
                    "mesh", MESH, max_bytes=settings.reconstruction_max_artifact_bytes)
                profile.geometry.model_status = "ready"
                mirror = MESH.parent / "material.mtl"
                texture = next(MESH.parent.glob("texture_*"), None)
                transaction.save_profile(profile)
                transaction.commit()
            print("mesh attached:", profile.geometry.mesh_path)

            before = client.get(f"/api/v1/objects/{object_id}").json()["geometry"]
            print("before: scale_status=%s model_status=%s" % (before["scale_status"], before["model_status"]))

            response = client.post(f"/api/v1/objects/{object_id}/geometry/calibration",
                                   json={"length_mm": LENGTH_MM, "note": "演示：只量了长度"})
            print("calibration:", response.status_code)
            print(response.json())

            after = client.get(f"/api/v1/objects/{object_id}").json()["geometry"]
            print("after : scale_status=%s" % after["scale_status"])
            print("reference:", after["scale_reference"])
            print("mesh:", after["mesh_path"])

            download = client.get(f"/api/v1/objects/{object_id}/geometry/mesh")
            print("download calibrated mesh:", download.status_code, "%d bytes" % len(download.content))
            return 0 if response.status_code == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
