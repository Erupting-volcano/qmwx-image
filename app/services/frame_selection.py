"""Pick a handful of frames from a video sweep: sharp first, then as different as possible.

A video gives dozens of near-duplicates. For a cloud generator the useful subset
is small: frames that are not blurry and that do not look like each other, since
near-identical views add cost without adding information. Selection works on the
already-extracted frames, so no second decode is needed.
"""

from pathlib import Path

from PIL import Image, ImageFilter, ImageStat


def _descriptor(path: Path, size: int = 16) -> list[float]:
    """Coarse greyscale thumbnail, normalised so brightness alone does not dominate."""
    with Image.open(path) as handle:
        image = handle.convert("L").resize((size, size), Image.BILINEAR)
    pixels = list(image.tobytes())
    mean = sum(pixels) / len(pixels)
    variance = (sum((value - mean) ** 2 for value in pixels) / len(pixels)) ** 0.5 or 1.0
    return [(value - mean) / variance for value in pixels]


def _sharpness(path: Path, size: int = 200) -> float:
    with Image.open(path) as handle:
        image = handle.convert("L")
        image.thumbnail((size, size))
        return ImageStat.Stat(image.filter(ImageFilter.FIND_EDGES)).stddev[0]


def _distance(a: list[float], b: list[float]) -> float:
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def select_diverse_frames(paths: list[Path], count: int = 4, sharp_cut: float = 0.4) -> list[Path]:
    """Return at most ``count`` paths: the sharpest frame, then the most distinct ones.

    Frames below ``sharp_cut`` of the sharpest score are skipped unless that would
    leave too few, because a distinct but blurred frame helps nobody.
    """
    if count <= 0 or not paths:
        return []
    if len(paths) <= count:
        return list(paths)

    scored = [(path, _sharpness(path)) for path in paths]
    best = max(score for _, score in scored) or 1.0
    usable = [(path, score) for path, score in scored if score >= best * sharp_cut] or scored

    descriptors = {path: _descriptor(path) for path, _ in usable}
    usable.sort(key=lambda item: item[1], reverse=True)
    chosen = [usable[0][0]]

    while len(chosen) < count and len(chosen) < len(usable):
        candidate = None
        candidate_score = -1.0
        for path, score in usable:
            if path in chosen:
                continue
            variety = min(_distance(descriptors[path], descriptors[other]) for other in chosen)
            combined = variety * (0.5 + 0.5 * score / best)
            if combined > candidate_score:
                candidate, candidate_score = path, combined
        if candidate is None:
            break
        chosen.append(candidate)

    return sorted(chosen)
