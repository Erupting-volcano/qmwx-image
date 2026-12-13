"""Give a mesh real millimetres: measure its extents, derive a scale, rewrite the file.

A reconstruction or a cloud model arrives in arbitrary units. Calibration is the
single step that turns it into something a designer can measure: the caller
supplies one or more dimensions taken with a caliper, the service matches each to
the corresponding mesh extent, and the mesh is written back scaled so later tools
read millimetres directly.
"""

from dataclasses import dataclass
from pathlib import Path
import shutil
import tempfile
from uuid import UUID

from app.services.mesh_export import measure_axes
from app.storage.local_storage import (
    LocalStorage, ProfileNotFoundError, resolve_artifact_path, storage_io_path,
)


class ScaleCalibrationError(RuntimeError):
    """A user-facing reason the mesh cannot be calibrated."""


class MeshMissingError(ScaleCalibrationError):
    """The object has no mesh yet."""


@dataclass(frozen=True)
class CalibrationOutcome:
    """What the calibration produced, in the units the caller supplied."""

    scale_mm_per_unit: float
    model_extents: tuple[float, float, float]
    measured_mm: dict[str, float]
    discrepancy_percent: float
    mesh_path: str
    warnings: tuple[str, ...]
    mapping: dict[str, str] = None  # role -> model axis, e.g. {"length": "X"}


def measure_obj_extents(path: Path) -> tuple[float, float, float]:
    """Return the bounding-box extents ordered longest to shortest."""
    low = [float("inf")] * 3
    high = [float("-inf")] * 3
    seen = 0
    with path.open("rb") as handle:
        for line in handle:
            if not line.startswith(b"v "):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            for index in range(3):
                value = float(parts[index + 1])
                low[index] = min(low[index], value)
                high[index] = max(high[index], value)
            seen += 1
    if seen == 0:
        raise ScaleCalibrationError("网格里没有顶点，无法校准")
    extents = tuple(high[i] - low[i] for i in range(3))
    ordered = tuple(sorted(extents, reverse=True))
    if ordered[0] <= 0:
        raise ScaleCalibrationError("网格尺寸为零，无法校准")
    return ordered


def compute_scale(extents: tuple[float, float, float], *, length_mm: float,
                  width_mm: float | None = None, thickness_mm: float | None = None
                  ) -> tuple[float, dict[str, float], float]:
    """Match measurements to extents; return the scale and the disagreement between them.

    The longest measurement drives the scale. Further measurements are used only
    to check consistency, because a single wrong pairing would otherwise distort
    every axis silently.
    """
    if length_mm <= 0:
        raise ScaleCalibrationError("长度必须是正数")
    candidates = {"length": length_mm / extents[0]}
    measured = {"length": length_mm}
    if width_mm is not None:
        if width_mm <= 0:
            raise ScaleCalibrationError("宽度必须是正数")
        candidates["width"] = width_mm / extents[1]
        measured["width"] = width_mm
    if thickness_mm is not None:
        if thickness_mm <= 0:
            raise ScaleCalibrationError("厚度必须是正数")
        candidates["thickness"] = thickness_mm / extents[2]
        measured["thickness"] = thickness_mm

    scale = candidates["length"]
    spread = max(abs(value - scale) / scale for value in candidates.values())
    return scale, measured, spread


def write_scaled_obj(source: Path, target: Path, scale: float) -> None:
    """Copy an OBJ, multiplying vertex positions; materials and faces stay untouched."""
    with source.open("rb") as reader, target.open("wb") as writer:
        for line in reader:
            if line.startswith(b"v "):
                parts = line.split()
                if len(parts) >= 4:
                    values = [float(part) * scale for part in parts[1:4]]
                    writer.write(b"v " + b" ".join(("%.6f" % value).encode() for value in values) + b"\n")
                    continue
            writer.write(line)


class ScaleCalibrationService:
    """Calibrate and republish the mesh of one object."""

    def __init__(self, storage: LocalStorage, *, max_artifact_bytes: int = 536_870_912,
                 max_discrepancy: float = 0.35):
        self.storage = storage
        self.max_artifact_bytes = max_artifact_bytes
        self.max_discrepancy = max_discrepancy

    def calibrate(self, object_id: UUID, *, length_mm: float, width_mm: float | None = None,
                  thickness_mm: float | None = None, note: str | None = None) -> CalibrationOutcome:
        profile, _ = self.storage.read_profile(object_id)
        mesh_relative = profile.geometry.mesh_path
        if not mesh_relative:
            raise MeshMissingError("这个物体还没有网格模型，先完成一次重建再校准")

        source = resolve_artifact_path(self.storage.data_dir, object_id, mesh_relative,
                                       max_bytes=self.max_artifact_bytes, expected_kind="mesh")
        if source.suffix.lower() != ".obj":
            raise ScaleCalibrationError("当前只支持 OBJ 网格的尺度校准，请先转换格式")

        extents = measure_obj_extents(source)
        _, axis_roles = measure_axes(source)
        scale, measured, spread = compute_scale(extents, length_mm=length_mm, width_mm=width_mm,
                                                thickness_mm=thickness_mm)
        warnings = []
        if spread > self.max_discrepancy:
            raise ScaleCalibrationError(
                "实测尺寸与模型比例对不上，相差 "
                f"{spread * 100:.0f}%：可能是量错了边（长>宽>厚），"
                "也可能这个模型本身的尺寸就失真（云端生成常见），"
                "建议只用长度校准，或换一个更可信的模型")
        if spread > 0.10:
            warnings.append(f"各方向推算的比例相差 {spread * 100:.0f}%，建议复核实测值")

        staging = self.storage.data_dir / ".staging"
        storage_io_path(staging).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=staging) as scratch:
            scaled = Path(scratch) / "calibrated.obj"
            write_scaled_obj(source, scaled, scale)
            for sibling in source.parent.iterdir():
                if sibling.name != source.name and sibling.suffix.lower() in {".mtl", ".png", ".jpg", ".jpeg"}:
                    shutil.copy2(storage_io_path(sibling), Path(scratch) / sibling.name)

            with self.storage.update_transaction(object_id) as transaction:
                staged_profile = transaction.read_profile()
                new_path = transaction.save_artifact("mesh", scaled, max_bytes=self.max_artifact_bytes)
                staged_profile.geometry.mesh_path = new_path
                staged_profile.geometry.scale_status = "calibrated"
                staged_profile.geometry.scale_mm_per_unit = scale
                staged_profile.geometry.scale_reference = self._reference(measured, note)
                staged_profile.geometry.quality_notes = (
                    list(staged_profile.geometry.quality_notes)
                    + [f"尺度校准：{scale:.4f} mm/单位"] + warnings
                )
                transaction.save_profile(staged_profile)
                transaction.commit()

        return CalibrationOutcome(scale_mm_per_unit=scale, model_extents=extents,
                                  measured_mm=measured, discrepancy_percent=spread * 100,
                                  mesh_path=new_path, warnings=tuple(warnings),
                                  mapping=dict(axis_roles))

    @staticmethod
    def _reference(measured: dict[str, float], note: str | None) -> str:
        parts = {"length": "长", "width": "宽", "thickness": "厚"}
        text = "卡尺实测：" + "，".join(f"{parts[key]} {value:g} mm" for key, value in measured.items())
        if note:
            text += f"（{note}）"
        return text
