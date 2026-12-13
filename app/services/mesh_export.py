"""Turn an archive mesh into print-ready STL and a human-readable measurement report."""

from dataclasses import dataclass
from pathlib import Path
import struct


class MeshExportError(RuntimeError):
    """The mesh cannot be converted or measured."""


@dataclass(frozen=True)
class MeshFacts:
    """What the mesh itself says, independent of any scale."""

    vertices: int
    faces: int
    extents: tuple[float, float, float]


def read_obj(path: Path) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Read positions and triangles from an OBJ, ignoring everything else."""
    positions: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    positions.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                indices = []
                for token in line.split()[1:]:
                    raw = token.split("/")[0]
                    if raw:
                        indices.append(int(raw) - 1)
                for index in range(1, len(indices) - 1):
                    triangles.append((indices[0], indices[index], indices[index + 1]))
    if not positions or not triangles:
        raise MeshExportError("网格里没有可用的三角面片")
    return positions, triangles


def measure(path: Path) -> MeshFacts:
    """Counts plus bounding-box extents ordered longest first."""
    positions, triangles = read_obj(path)
    low = [min(p[i] for p in positions) for i in range(3)]
    high = [max(p[i] for p in positions) for i in range(3)]
    extents = tuple(sorted((high[i] - low[i] for i in range(3)), reverse=True))
    return MeshFacts(vertices=len(positions), faces=len(triangles), extents=extents)


AXIS_NAMES = ("X", "Y", "Z")
ROLE_NAMES = ("length", "width", "thickness")


def measure_axes(path: Path) -> tuple[dict[str, float], dict[str, str]]:
    """Per-axis extents plus the axis each measured role maps to.

    The mapping is the whole point: a user typing 65 mm needs to know whether
    that lands on the model's X, Y or Z edge, so the UI can show the pairing
    instead of silently assuming an order.
    """
    positions, _ = read_obj(path)
    low = [min(p[i] for p in positions) for i in range(3)]
    high = [max(p[i] for p in positions) for i in range(3)]
    extents = {AXIS_NAMES[i]: high[i] - low[i] for i in range(3)}
    ranked = sorted(AXIS_NAMES, key=lambda name: extents[name], reverse=True)
    roles = {role: axis for role, axis in zip(ROLE_NAMES, ranked)}
    return extents, roles


def write_binary_stl(source: Path, target: Path) -> MeshFacts:
    """Write a binary STL; normals are recomputed because OBJ ones are optional."""
    positions, triangles = read_obj(source)
    facts = measure(source)
    with target.open("wb") as handle:
        handle.write(b"STL binary made by qmwx-image".ljust(80, b" "))
        handle.write(struct.pack("<I", len(triangles)))
        for a, b, c in triangles:
            pa, pb, pc = positions[a], positions[b], positions[c]
            ux, uy, uz = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
            vx, vy, vz = (pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2])
            nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            length = (nx * nx + ny * ny + nz * nz) ** 0.5 or 1.0
            handle.write(struct.pack("<3f", nx / length, ny / length, nz / length))
            for point in (pa, pb, pc):
                handle.write(struct.pack("<3f", *point))
            handle.write(b"\x00\x00")
    return facts
