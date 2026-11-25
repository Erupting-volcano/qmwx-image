"""Turn one video sweep into the sharpest frame of each time window."""

from dataclasses import dataclass
from io import BytesIO
import math
from pathlib import Path
from typing import BinaryIO

import av
from PIL import Image, ImageFilter, ImageStat


DEFAULT_FPS = 1.5
MIN_FRAMES = 5
MAX_FRAME_SIDE = 2048
SHARPNESS_SAMPLE_SIDE = 320
JPEG_QUALITY = 95


class VideoFrameError(ValueError):
    """A safe explanation for a video that cannot be turned into frames."""

    def __init__(self, code: str, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True)
class ExtractedFrame:
    filename: str
    stream: BytesIO
    timestamp: float
    sharpness: float = 0.0


def _open(source: Path | BinaryIO):
    if hasattr(source, "seek"):
        try:
            source.seek(0)
        except (OSError, ValueError):
            pass
    return av.open(source)


def _sharpness(image: Image.Image) -> float:
    """Edge contrast of a small grayscale copy; blurred frames score low."""
    sample = image.convert("L")
    sample.thumbnail((SHARPNESS_SAMPLE_SIDE, SHARPNESS_SAMPLE_SIDE))
    edges = sample.filter(ImageFilter.FIND_EDGES)
    return float(ImageStat.Stat(edges).stddev[0])


def _jpeg_bytes(image: Image.Image) -> BytesIO:
    if max(image.size) > MAX_FRAME_SIDE:
        image = image.copy()
        image.thumbnail((MAX_FRAME_SIDE, MAX_FRAME_SIDE), Image.LANCZOS)
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    buffer.seek(0)
    return buffer


def extract_frames(source: Path | BinaryIO, *, max_frames: int, max_seconds: float,
                   max_pixels: int, fps: float = DEFAULT_FPS,
                   min_frames: int = MIN_FRAMES) -> list[ExtractedFrame]:
    """Keep the sharpest frame of each evenly spaced window, with a floor on the count."""
    if max_frames < 1:
        raise ValueError("抽帧数量上限必须为正整数")
    try:
        container = _open(source)
    except (av.FFmpegError, OSError, ValueError) as exc:
        raise VideoFrameError("invalid_video", "无法读取该视频文件，请确认格式受支持。") from exc

    try:
        if not container.streams.video:
            raise VideoFrameError("video_stream_missing", "文件中没有视频画面，无法抽帧。")
        stream = container.streams.video[0]
        duration = float(container.duration / av.time_base) if container.duration else 0.0
        if duration <= 0:
            raise VideoFrameError("video_duration_unknown", "无法确定视频时长，请换一个文件或格式。")
        if duration > max_seconds:
            raise VideoFrameError(
                "video_too_long",
                f"视频时长 {duration:.1f} 秒，超过 {max_seconds:.0f} 秒上限；请分段拍摄或先裁剪。",
            )
        if stream.codec_context.width * stream.codec_context.height > max_pixels:
            raise VideoFrameError("video_resolution_too_large", "视频分辨率超过安全上限，请降低分辨率后重试。")

        required = min(min_frames, max_frames)
        # One window per wanted frame; each window contributes its sharpest frame.
        windows = min(max_frames, max(required, math.ceil(duration * fps)))
        best: list[tuple[float, int] | None] = [None] * windows
        for index, frame in enumerate(container.decode(stream)):
            timestamp = float(frame.time or 0.0)
            window = min(int(timestamp / duration * windows), windows - 1)
            score = _sharpness(frame.to_image())
            current = best[window]
            if current is None or score > current[0]:
                best[window] = (score, index)
    except av.FFmpegError as exc:
        raise VideoFrameError("video_decode_failed", "视频解码失败，文件可能损坏。") from exc
    finally:
        container.close()

    chosen = sorted((entry for entry in best if entry is not None), key=lambda item: item[1])
    if len(chosen) < required:
        raise VideoFrameError(
            "too_few_frames",
            f"视频只解出 {len(chosen)} 个可用画面，至少需要 {required} 个；请录长一点或调低 DIGITIZER_VIDEO_FPS。",
        )

    wanted = {index: position for position, (_, index) in enumerate(chosen)}
    frames: list[ExtractedFrame] = []
    container = _open(source)
    try:
        stream = container.streams.video[0]
        for index, frame in enumerate(container.decode(stream)):
            position = wanted.get(index)
            if position is None:
                continue
            timestamp = float(frame.time or 0.0)
            seconds = round(timestamp, 1)
            frames.append(ExtractedFrame(
                filename=f"frame-{position:03d}-t{seconds:05.1f}s.jpg",
                stream=_jpeg_bytes(frame.to_image()),
                timestamp=timestamp,
                sharpness=chosen[position][0],
            ))
            if len(frames) == len(chosen):
                break
    except av.FFmpegError as exc:
        raise VideoFrameError("video_decode_failed", "视频解码失败，文件可能损坏。") from exc
    finally:
        container.close()

    if not frames:
        raise VideoFrameError("video_empty", "视频中没有可解码的画面。")
    return frames
