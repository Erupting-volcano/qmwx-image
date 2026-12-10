"""Compare the two smoke runs: bbox and proportions per mesh."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
VAR = ROOT / "var" / "hunyuan-smoke"


def bbox(path: Path) -> tuple[float, float, float]:
    low = [float("inf")] * 3
    high = [float("-inf")] * 3
    with path.open("rb") as handle:
        for line in handle:
            if not line.startswith(b"v "):
                continue
            parts = line.split()
            for index in range(3):
                value = float(parts[index + 1])
                low[index] = min(low[index], value)
                high[index] = max(high[index], value)
    return tuple(high[i] - low[i] for i in range(3))


def main() -> int:
    meshes = sorted(VAR.glob("*/model/**/*.obj"))
    if not meshes:
        print("no meshes under", VAR)
        return 2
    for mesh in meshes:
        span = bbox(mesh)
        ordered = sorted(span, reverse=True)
        length, width, thickness = ordered
        print("%s" % mesh.parent.name)
        print("  bbox: %.4f x %.4f x %.4f" % span)
        print("  L/W %.2f  L/T %.2f  T/L %.3f" % (length / width, length / thickness, thickness / length))
        print("  file: %.1f MB" % (mesh.stat().st_size / 1024 / 1024))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
