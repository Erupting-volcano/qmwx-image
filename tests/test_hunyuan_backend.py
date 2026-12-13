"""Hunyuan backend and client: signing, submission, polling and error mapping."""

from pathlib import Path
import base64
from io import BytesIO
import json
import uuid
import pytest

from app.models.reconstruction import ReconstructionRequest
from app.modules.reconstruction.base import ReconstructionBackendError, ReconstructionCancelled, ReconstructionWorkspace
from app.modules.reconstruction.hunyuan_backend import HunyuanBackend
from app.modules.reconstruction.hunyuan_client import HunyuanClient, HunyuanError

OBJ_BYTES = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"


class FakeTransport:
    """Answers a scripted list of JSON responses and returns a fixed artifact."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.downloads = []

    def post(self, url, headers, body):
        self.requests.append((url, dict(headers), body))
        payload = self.responses.pop(0)
        return 200, json.dumps(payload).encode("utf-8")

    def get(self, url):
        self.downloads.append(url)
        return OBJ_BYTES


def make_client(responses):
    return HunyuanClient("id", "key", transport=FakeTransport(responses), clock=lambda: 1_700_000_000)


def make_workspace(tmp_path: Path, count: int = 2) -> ReconstructionWorkspace:
    images = tmp_path / "images"
    images.mkdir()
    for index in range(count):
        (images / f"image-{index}.jpg").write_bytes(b"\xff\xd8\xff" + bytes([index]))
    output = tmp_path / "output"
    output.mkdir()
    return ReconstructionWorkspace(root=tmp_path, images_dir=images, masks_dir=tmp_path / "masks",
                                   output_dir=output, image_files=tuple(sorted(images.glob("*.jpg"))))


def make_request(count: int = 2) -> ReconstructionRequest:
    return ReconstructionRequest(object_id=uuid.uuid4(), asset_ids=[uuid.uuid4() for _ in range(count)],
                                 backend_id="hunyuan")


def test_submit_single_image_sends_base64_and_returns_job():
    client = make_client([{"Response": {"JobId": "job-1", "RequestId": "r"}}])
    assert client.submit({"front": b"abc"}) == "job-1"
    _, headers, body = client.transport.requests[0]
    assert headers["X-TC-Action"] == "SubmitHunyuanTo3DProJob"
    assert headers["Authorization"].startswith("TC3-HMAC-SHA256 Credential=id/")
    payload = json.loads(body)
    assert payload["ImageBase64"] == "YWJj"
    assert payload["Model"] == "3.1"


def test_submit_multiview_sends_front_as_main_image_and_labels_the_rest():
    client = make_client([{"Response": {"JobId": "job-2", "RequestId": "r"}}])
    client.submit({"left": b"l", "front": b"f", "top": b"t"})
    _, _, body = client.transport.requests[0]
    payload = json.loads(body)
    assert payload["ImageBase64"] == "Zg=="
    views = [(item["ViewType"], item["ViewImageBase64"]) for item in payload["MultiViewImages"]]
    assert views == [("left", "bA=="), ("top", "dA==")]
    assert all("ImageBase64" not in item for item in payload["MultiViewImages"])


def test_submit_rejects_view_that_needs_3_1():
    client = make_client([])
    with pytest.raises(ValueError, match="3.1"):
        client.submit({"front": b"f", "top": b"t"}, model="3.0")


def test_submit_rejects_unknown_view():
    client = make_client([])
    with pytest.raises(ValueError, match="不支持的视角"):
        client.submit({"sideways": b"x"})


def test_query_reads_status_and_files():
    client = make_client([{"Response": {"Status": "DONE", "ResultFile3Ds": [
        {"Type": "OBJ", "Url": "https://example.com/model.obj"}], "RequestId": "r"}}])
    job = client.query("job-1")
    assert job.status == "DONE" and job.finished
    assert job.files[0].file_type == "OBJ"


def test_error_code_is_translated_to_chinese():
    client = make_client([{"Response": {"Error": {"Code": "LimitExceeded", "Message": "quota"}}}])
    with pytest.raises(HunyuanError) as info:
        client.query("job-1")
    assert "额度" in str(info.value)


def test_backend_downloads_mesh_and_counts_faces(tmp_path):
    client = make_client([
        {"Response": {"JobId": "job-3", "RequestId": "r"}},
        {"Response": {"Status": "RUN", "RequestId": "r"}},
        {"Response": {"Status": "DONE", "ResultFile3Ds": [
            {"Type": "OBJ", "Url": "https://example.com/model.obj"}], "RequestId": "r"}},
    ])
    backend = HunyuanBackend(client, version="3.1", face_count=500_000, sleep=lambda _: None)
    workspace = make_workspace(tmp_path)

    output = backend.run(workspace, make_request(), lambda *_: None, lambda: False)

    assert output.mesh_file is not None and output.mesh_file.exists()
    assert output.mesh_file.suffix == ".obj"
    assert output.mesh_vertices == 3 and output.mesh_faces == 1
    assert any("未校准" in warning for warning in output.warnings)


def test_backend_stops_when_cancelled(tmp_path):
    client = make_client([
        {"Response": {"JobId": "job-4", "RequestId": "r"}},
        {"Response": {"Status": "RUN", "RequestId": "r"}},
    ])
    backend = HunyuanBackend(client, sleep=lambda _: None)
    with pytest.raises(ReconstructionCancelled):
        backend.run(make_workspace(tmp_path), make_request(), lambda *_: None, lambda: True)


def test_backend_reports_provider_failure(tmp_path):
    client = make_client([
        {"Response": {"JobId": "job-5", "RequestId": "r"}},
        {"Response": {"Status": "FAIL", "ErrorMessage": "图片里没有明确主体", "RequestId": "r"}},
    ])
    backend = HunyuanBackend(client, sleep=lambda _: None)
    with pytest.raises(ReconstructionBackendError) as info:
        backend.run(make_workspace(tmp_path), make_request(), lambda *_: None, lambda: False)
    assert "主体" in str(info.value)


def test_backend_unpacks_zip_bundle(tmp_path):
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("bundle/out.obj", OBJ_BYTES)
        archive.writestr("bundle/out.jpg", b"\xff\xd8")
    zip_bytes = buffer.getvalue()

    class ZipTransport(FakeTransport):
        def get(self, url):
            self.downloads.append(url)
            return zip_bytes

    client = HunyuanClient("id", "key", transport=ZipTransport([
        {"Response": {"JobId": "job-zip", "RequestId": "r"}},
        {"Response": {"Status": "DONE", "ResultCreditConsumed": 40, "RequestId": "r",
                      "ResultFile3Ds": [{"Type": "OBJ", "Url": "https://example.com/model.zip"}]}},
    ]), clock=lambda: 1_700_000_000)

    output = HunyuanBackend(client, sleep=lambda _: None).run(
        make_workspace(tmp_path), make_request(), lambda *_: None, lambda: False)

    assert output.mesh_file is not None
    assert output.mesh_file.suffix == ".obj"
    assert output.mesh_faces == 1
    assert (output.mesh_file.parent / "out.jpg").exists()
    assert any("积分" in warning for warning in output.warnings)


def test_backend_omits_face_count_to_avoid_the_surcharge(tmp_path):
    client = make_client([
        {"Response": {"JobId": "job-6", "RequestId": "r"}},
        {"Response": {"Status": "DONE", "RequestId": "r", "ResultFile3Ds": [
            {"Type": "OBJ", "Url": "https://example.com/model.obj"}]}},
    ])
    backend = HunyuanBackend(client, face_count=500_000, sleep=lambda _: None)
    backend.run(make_workspace(tmp_path), make_request(), lambda *_: None, lambda: False)
    body = json.loads(client.transport.requests[0][2])
    assert "FaceCount" not in body


def test_backend_sends_a_face_count_that_differs_from_the_default(tmp_path):
    client = make_client([
        {"Response": {"JobId": "job-7", "RequestId": "r"}},
        {"Response": {"Status": "DONE", "RequestId": "r", "ResultFile3Ds": [
            {"Type": "OBJ", "Url": "https://example.com/model.obj"}]}},
    ])
    backend = HunyuanBackend(client, face_count=100_000, sleep=lambda _: None)
    backend.run(make_workspace(tmp_path), make_request(), lambda *_: None, lambda: False)
    body = json.loads(client.transport.requests[0][2])
    assert body["FaceCount"] == 100_000


def test_backend_prefers_obj_over_glb(tmp_path):
    client = make_client([
        {"Response": {"JobId": "job-8", "RequestId": "r"}},
        {"Response": {"Status": "DONE", "RequestId": "r", "ResultFile3Ds": [
            {"Type": "GLB", "Url": "https://example.com/model.glb"},
            {"Type": "OBJ", "Url": "https://example.com/model.obj"}]}},
    ])
    backend = HunyuanBackend(client, sleep=lambda _: None)
    output = backend.run(make_workspace(tmp_path), make_request(), lambda *_: None, lambda: False)
    assert output.mesh_file is not None and output.mesh_file.suffix == ".obj"
    assert client.transport.downloads[-1].endswith("model.obj")


def write_pngs(folder: Path, count: int) -> None:
    from PIL import Image
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        colour = ((index * 40) % 256, (index * 90) % 256, (index * 150) % 256)
        Image.new("RGB", (64, 64), colour).save(folder / f"frame-{index:03d}.png")


def test_backend_picks_distinct_frames_from_a_long_batch(tmp_path):
    client = make_client([
        {"Response": {"JobId": "job-9", "RequestId": "r"}},
        {"Response": {"Status": "DONE", "RequestId": "r", "ResultFile3Ds": [
            {"Type": "OBJ", "Url": "https://example.com/model.obj"}]}},
    ])
    workspace = make_workspace(tmp_path, count=0)
    write_pngs(workspace.images_dir, 6)
    workspace = ReconstructionWorkspace(
        root=workspace.root, images_dir=workspace.images_dir, masks_dir=workspace.masks_dir,
        output_dir=workspace.output_dir, image_files=tuple(sorted(workspace.images_dir.glob("*.png"))))

    backend = HunyuanBackend(client, sleep=lambda _: None)
    output = backend.run(workspace, make_request(6), lambda *_: None, lambda: False)

    body = json.loads(client.transport.requests[0][2])
    assert "ImageBase64" in body
    assert 1 <= len(body["MultiViewImages"]) <= 3
    assert any("挑出" in warning for warning in output.warnings)


def test_backend_downscales_a_large_photo_before_upload(tmp_path):
    from PIL import Image
    image = Image.effect_noise((3000, 2000), 40).convert("RGB")
    source = tmp_path / "big.jpg"
    image.save(source, quality=95)
    assert source.stat().st_size > 500_000

    client = make_client([
        {"Response": {"JobId": "job-10", "RequestId": "r"}},
        {"Response": {"Status": "DONE", "RequestId": "r", "ResultFile3Ds": [
            {"Type": "OBJ", "Url": "https://example.com/model.obj"}]}},
    ])
    workspace = make_workspace(tmp_path, count=0)
    workspace = ReconstructionWorkspace(
        root=workspace.root, images_dir=workspace.images_dir, masks_dir=workspace.masks_dir,
        output_dir=workspace.output_dir, image_files=(source,))

    HunyuanBackend(client, sleep=lambda _: None).run(workspace, make_request(1), lambda *_: None, lambda: False)
    body = json.loads(client.transport.requests[0][2])
    raw = base64.b64decode(body["ImageBase64"])

    with Image.open(BytesIO(raw)) as sent:
        assert max(sent.size) <= 1600
    assert len(body["ImageBase64"]) < 6 * 1024 * 1024


def test_validate_rejects_too_many_views():
    client = make_client([])
    backend = HunyuanBackend(client, max_views=2)
    problems = backend.validate(make_request(3), None)
    assert any("过多" in problem for problem in problems)
