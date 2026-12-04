"""Hunyuan 3D backend: upload views, poll the cloud job, download the mesh.

Unlike COLMAP this engine runs in the cloud, so the backend's job is to hand
the images over, wait in a cancel-aware loop, then copy the artifact into the
workspace before the download link expires.
"""

from collections.abc import Callable, Sequence
import time
from pathlib import Path

from app.models.object_profile import ObjectProfile
from app.models.reconstruction import ReconstructionRequest
from app.modules.reconstruction.base import (
    BackendOutput, ReconstructionBackendError, ReconstructionCancelled, ReconstructionWorkspace,
)
from app.modules.reconstruction.hunyuan_client import (
    HunyuanClient, HunyuanError, VIEW_ORDER,
)

MIN_VIEWS = 1
DEFAULT_FACE_COUNT = 500_000
MAX_FACE_COUNT = 1_500_000


class HunyuanBackend:
    """Image-to-mesh through Tencent Hunyuan 3D.

    Results carry no real-world scale: the caller must calibrate before any
    dimension is used, which is why every run reports a warning.
    """

    backend_id = "hunyuan"

    def __init__(self, client: HunyuanClient, *, version: str = "3.1",
                 face_count: int = DEFAULT_FACE_COUNT, enable_pbr: bool = True,
                 max_views: int = len(VIEW_ORDER), poll_seconds: float = 3.0,
                 timeout_seconds: float = 900.0,
                 sleep: Callable[[float], None] = time.sleep):
        if not MIN_VIEWS <= max_views <= len(VIEW_ORDER):
            raise ValueError("多视图数量必须在 1 到 7 之间")
        if not 3_000 <= face_count <= MAX_FACE_COUNT:
            raise ValueError("面数必须在 3000 到 1500000 之间")
        self.client = client
        self.version = version
        self.face_count = face_count
        self.enable_pbr = enable_pbr
        self.max_views = max_views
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

        report("preflight", 0.05)
        images = self._encode(files)
        try:
            job_id = self.client.submit(images, face_count=self.face_count,
                                        enable_pbr=self.enable_pbr)
        except HunyuanError as error:
            raise ReconstructionBackendError(str(error)) from error

        report("export", 0.20)
        result = self._poll(job_id, report, cancel, started)
        try:
            payload = self.client.download(result.url)
        except HunyuanError as error:
            raise ReconstructionBackendError(str(error)) from error

        target = workspace.output_dir / f"model{self._extension(result.file_type, result.url)}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)

        vertices, faces = self._count_mesh(target)
        return BackendOutput(
            mesh_file=target,
            mesh_vertices=vertices,
            mesh_faces=faces,
            processing_seconds=round(time.monotonic() - started, 2),
            warnings=(
                "模型由云端生成，尺寸未校准，不能直接用于测量",
                f"混元版本 {self.version}，面数上限 {self.face_count}",
            ),
        )

    # -- internals --------------------------------------------------------

    def _encode(self, files: Sequence[Path]) -> dict[str, bytes]:
        if len(files) == 1:
            return {"front": Path(files[0]).read_bytes()}
        return {view: Path(path).read_bytes() for view, path in zip(VIEW_ORDER, files)}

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
                return self._pick(job.files)
            if job.status == "FAIL":
                raise ReconstructionBackendError(job.message or "生成失败，请换一张图重试")

            elapsed = time.monotonic() - started
            report("export", min(0.9, 0.2 + 0.7 * elapsed / self.timeout_seconds))
            self._sleep(self.poll_seconds)

    @staticmethod
    def _pick(files):
        # Prefer an editable mesh over a packaged scene.
        for preferred in ("GLB", "OBJ", "STL"):
            for item in files:
                if item.file_type == preferred:
                    return item
        return files[0]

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
