"""End-to-end check: HTTP upload -> Hunyuan backend -> stored mesh -> calibration.

Costs one Hunyuan job (20 credits at the default face count). Run it when the
credentials are in place; it prints every state transition so a failure shows
which stage broke.
"""

from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402

IMAGE = Path(r"D:\图像模块\图像采集\混元多视图\front.jpg")
LENGTH_MM = 65.0
TIMEOUT = 420.0


def main() -> int:
    if not IMAGE.exists():
        print("缺少输入图片:", IMAGE)
        return 2

    with tempfile.TemporaryDirectory() as scratch:
        settings = Settings(data_dir=Path(scratch) / "data", reconstruction_enabled=True,
                            segmentation_enabled=False)
        app = create_app(settings)
        with TestClient(app) as client:
            created = client.post("/api/v1/objects", data={"name": "E2E 混元"},
                                  files={"images": ("front.jpg", IMAGE.read_bytes(), "image/jpeg")})
            if created.status_code != 201:
                print("创建物体失败:", created.status_code, created.text[:300])
                return 1
            object_id = created.json()["object_id"]
            print("object:", object_id)

            submitted = client.post(f"/api/v1/objects/{object_id}/reconstructions",
                                    json={"backend": "hunyuan"})
            if submitted.status_code != 202:
                print("提交任务失败:", submitted.status_code, submitted.text[:300])
                return 1
            job = submitted.json()
            job_id = job["job_id"]
            print("job:", job_id, "status:", job["status"])

            started = time.monotonic()
            state = {}
            while time.monotonic() - started < TIMEOUT:
                time.sleep(5)
                response = client.get(f"/api/v1/reconstructions/{job_id}")
                if response.status_code != 200:
                    print("查询失败:", response.status_code, response.text[:300])
                    return 1
                state = response.json()
                print("  %5.1fs  %s / %s" % (time.monotonic() - started,
                                             state.get("status"), state.get("stage")))
                if state.get("status") in {"succeeded", "failed", "canceled", "interrupted"}:
                    break

            if state.get("status") != "succeeded":
                print("任务未成功:", state.get("status"), state.get("error_message"))
                return 1
            result = state.get("result") or {}
            print("mesh:", result.get("mesh_path"), "faces:", result.get("mesh_faces"))

            download = client.get(f"/api/v1/objects/{object_id}/geometry/mesh")
            print("download:", download.status_code, "%d bytes" % len(download.content))
            if download.status_code != 200:
                return 1

            calibration = client.post(f"/api/v1/objects/{object_id}/geometry/calibration",
                                      json={"length_mm": LENGTH_MM, "note": "E2E 演示"})
            print("calibration:", calibration.status_code, calibration.json())

            profile = client.get(f"/api/v1/objects/{object_id}").json()
            geometry = profile["geometry"]
            print("scale_status:", geometry["scale_status"])
            print("scale_reference:", geometry["scale_reference"])
            return 0 if calibration.status_code == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
