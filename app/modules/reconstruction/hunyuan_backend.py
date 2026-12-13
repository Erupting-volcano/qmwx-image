"""Hunyuan 3D backend: upload views, poll the cloud job, download the mesh.

Unlike COLMAP this engine runs in the cloud, so the backend's job is to hand
the images over, wait in a cancel-aware loop, then copy the artifact into the
workspace before the download link expires.
"""

from collections.abc import Callable, Sequence
from io import BytesIO
import time
from pathlib import Path

from PIL import Image, ImageOps

from app.models.object_profile import ObjectProfile
from app.models.reconstruction import ReconstructionRequest
from app.modules.reconstruction.base import (
    BackendOutput, ReconstructionBackendError, ReconstructionCancelled, ReconstructionWorkspace,
)
from app.modules.reconstruction.hunyuan_client import (
    FRONT_VIEW, HunyuanClient, HunyuanError, VIEW_ORDER,
)
from app.services.frame_selection import select_diverse_frames

MIN_VIEWS = 1
# Views the endpoint accepts with a label; the front view travels as the main image.
MAX_LABELLED_VIEWS = 4
MAX_IMAGE_SIDE = 1600
MAX_ENCODED_IMAGE_BYTES = 1_400_000
DEFAULT_FACE_COUNT = 500_000
MAX_FACE_COUNT = 1_500_000
# The service charges 10 extra credits whenever FaceCount is present, so the
# default is omitted instead of sent: 20 credits and 500k faces, the cheapest
# combination observed on the live API.
SERVICE_DEFAULT_FACE_COUNT = 500_000


class HunyuanBackend:
    """Image-to-mesh through Tencent Hunyuan 3D.

    Results carry no real-world scale: the caller must calibrate before any
    dimension is used, which is why every run reports a warning.
    """

    backend_id = "hunyuan"

    def __init__(self, client: HunyuanClient, *, version: str = "3.1",
                 face_count: int = DEFAULT_FACE_COUNT, enable_pbr: bool = True,
                 max_views: int = len(VIEW_ORDER), poll_seconds: float = 3.0,
                 timeout_seconds: float = 900.0, pick_views: int = MAX_LABELLED_VIEWS,
                 sleep: Callable[[float], None] = time.sleep):
        if not MIN_VIEWS <= max_views <= len(VIEW_ORDER):
            raise ValueError("多视图数量必须在 1 到 7 之间")
        if not 1 <= pick_views <= MAX_LABELLED_VIEWS:
            raise ValueError("长视频挑帧数量必须在 1 到 4 之间")
        if not 3_000 <= face_count <= MAX_FACE_COUNT:
            raise ValueError("面数必须在 3000 到 1500000 之间")
        self.client = client
        self.version = version
        self.face_count = face_count
        self.enable_pbr = enable_pbr
        self.max_views = max_views
        self.pick_views = pick_views
        self.poll_seconds = poll_seconds
        self.timeout_seconds = timeout_seconds
        self._sleep = sleep
        self.backend_version = f"hunyuan3d-{version}"

    # -- contract ---------------------------------------------------------

    def validate(self, request: ReconstructionRequest, profile: ObjectProfile) -> list[str]:
        problems = []
        count = len(request.asset_ids)
        if count < MIN_VIEWS:
            problems.append("至少需要一张图片才能生成模型")
        if count > self.max_views:
            problems.append(f"图片过多：混元多视图最多 {self.max_views} 张，当前 {count} 张")
        return problems

    def run(self, workspace: ReconstructionWorkspace, request: ReconstructionRequest,
            report: Callable[[str, float], None], cancel: Callable[[], bool]) -> BackendOutput:
        started = time.monotonic()
        files = list(workspace.image_files)[: self.max_views]
        if not files:
            raise ReconstructionBackendError("工作区里没有图片")

        extra_warnings = []
        if len(files) > MAX_LABELLED_VIEWS:
            # More than four pictures are almost always video frames. Keep the
            # sharpest and most distinct ones instead of an arbitrary slice.
            files = select_diverse_frames(files, self.pick_views)
            extra_warnings.append(
                f"素材 {len(workspace.image_files)} 张（多为视频抽帧），已按清晰度与视角差异挑出 "
                f"{len(files)} 张；多视图标签按挑选顺序对应正面、背面、左、右")

        report("preflight", 0.05)
        images = self._encode(files)
        requested_faces = None if self.face_count == SERVICE_DEFAULT_FACE_COUNT else self.face_count
        try:
            job_id = self.client.submit(images, model=self.version, face_count=requested_faces,
                                        enable_pbr=self.enable_pbr)
        except (HunyuanError, ValueError) as error:
            raise ReconstructionBackendError(str(error)) from error

        report("export", 0.20)
        job = self._poll(job_id, report, cancel, started)
        result = self._pick(job.files)
        try:
            payload = self.client.download(result.url)
        except HunyuanError as error:
            raise ReconstructionBackendError(str(error)) from error

        target = self._materialise(payload, result.file_type, result.url, workspace.output_dir)

        vertices, faces = self._count_mesh(target)
        warnings = ["模型由云端生成，尺寸未校准，不能直接用于测量",
                    f"混元版本 {self.version}，面数上限 {self.face_count}",
                    *extra_warnings]
        if job.credits:
            warnings.append(f"本次生成消耗 {job.credits:g} 积分")
        return BackendOutput(
            mesh_file=target,
            mesh_vertices=vertices,
            mesh_faces=faces,
            processing_seconds=round(time.monotonic() - started, 2),
            warnings=tuple(warnings),
        )

    # -- internals --------------------------------------------------------

    def _encode(self, files: Sequence[Path]) -> dict[str, bytes]:
        # The first picture is the front view; the rest follow the documented order.
        images = {FRONT_VIEW: self._prepare(files[0])}
        for view, path in zip(VIEW_ORDER, files[1:]):
            images[view] = self._prepare(path)
        return images

    @staticmethod
    def _prepare(path: Path) -> bytes:
        """Downscale a phone photo before base64: the endpoint caps the payload.

        A 4 MB photo becomes about 5.5 MB once base64-encoded, so sending seven of
        them can never fit the 6 MB limit. 1600 px on the long side keeps every
        detail a generator uses while making four views fit comfortably.
        """
        try:
            with Image.open(path) as handle:
                image = ImageOps.exif_transpose(handle).convert("RGB")
                image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.LANCZOS)
                buffer = BytesIO()
                for quality in (88, 80, 72, 64):
                    buffer.seek(0)
                    buffer.truncate()
                    image.save(buffer, format="JPEG", quality=quality, optimize=True)
                    if buffer.tell() <= MAX_ENCODED_IMAGE_BYTES:
                        return buffer.getvalue()
                return buffer.getvalue()
        except (OSError, ValueError):
            # Unreadable here means the endpoint will reject it too; let it speak.
            return Path(path).read_bytes()
    def _poll(self, job_id: str, report: Callable[[str, float], None],
              cancel: Callable[[], bool], started: float):
        deadline = started + self.timeout_seconds
        while True:
            if cancel():
                raise ReconstructionCancelled("任务已取消")
            if time.monotonic() > deadline:
                raise ReconstructionBackendError(f"生成超时：超过 {int(self.timeout_seconds)} 秒仍未完成")
            try:
                job = self.client.query(job_id)
            except HunyuanError as error:
                raise ReconstructionBackendError(str(error)) from error

            if job.status == "DONE":
                if not job.files:
                    raise ReconstructionBackendError("生成完成但没有返回模型文件")
                return job
            if job.status == "FAIL":
                raise ReconstructionBackendError(job.message or "生成失败，请换一张图重试")

            elapsed = time.monotonic() - started
            report("export", min(0.9, 0.2 + 0.7 * elapsed / self.timeout_seconds))
            self._sleep(self.poll_seconds)

    @staticmethod
    def _pick(files):
        # OBJ first: it is the format the archive, the statistics and the scale
        # calibration can all read; GLB is smaller but opaque to us for now.
        for preferred in ("OBJ", "STL", "GLB"):
            for item in files:
                if item.file_type == preferred:
                    return item
        return files[0]

    def _materialise(self, payload: bytes, file_type: str, url: str, output_dir: Path) -> Path:
        """Write the downloaded result; the provider sometimes returns a ZIP bundle."""
        target = output_dir / "model"
        target.mkdir(parents=True, exist_ok=True)
        if payload[:2] == b"PK" or url.split("?")[0].lower().endswith(".zip"):
            return self._extract_bundle(payload, target)
        path = target / f"model{self._extension(file_type, url)}"
        path.write_bytes(payload)
        return path

    @staticmethod
    def _extract_bundle(payload: bytes, target: Path) -> Path:
        import io
        import zipfile

        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            for member in archive.namelist():
                name = Path(member)
                if name.is_absolute() or ".." in name.parts:
                    continue
                destination = target / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(archive.read(member))

        for suffix in (".obj", ".glb", ".gltf", ".stl"):
            candidates = sorted(target.rglob(f"*{suffix}"), key=lambda item: item.stat().st_size,
                                reverse=True)
            if candidates:
                return candidates[0]
        raise ReconstructionBackendError("生成结果压缩包里没有可用的模型文件")

    @staticmethod
    def _extension(file_type: str, url: str) -> str:
        lowered = url.split("?")[0].lower()
        for suffix in (".glb", ".obj", ".stl", ".ply"):
            if lowered.endswith(suffix):
                return suffix
        return {"GLB": ".glb", "OBJ": ".obj", "STL": ".stl"}.get(file_type, ".glb")

    @staticmethod
    def _count_mesh(path: Path) -> tuple[int | None, int | None]:
        if path.suffix.lower() != ".obj":
            return None, None
        vertices = faces = 0
        with path.open("rb") as handle:
            for line in handle:
                if line.startswith(b"v "):
                    vertices += 1
                elif line.startswith(b"f "):
                    faces += 1
        return vertices or None, faces or None
