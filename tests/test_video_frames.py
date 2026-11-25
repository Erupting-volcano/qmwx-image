"""Video sweeps become evenly spaced frames, then follow the normal image path."""

from io import BytesIO

import pytest
from PIL import Image

import av
from PIL import ImageFilter, ImageStat

from app.services.video_frames import VideoFrameError, extract_frames
from video_helpers import make_video


def test_frames_are_evenly_spaced_jpegs():
    frames = extract_frames(make_video(4.0), max_frames=6, max_seconds=60, max_pixels=40_000_000)
    assert 2 <= len(frames) <= 6
    timestamps = [frame.timestamp for frame in frames]
    assert timestamps == sorted(timestamps)
    assert timestamps[-1] > timestamps[0]
    for frame in frames:
        assert frame.filename.startswith("frame-") and frame.filename.endswith(".jpg")
        image = Image.open(frame.stream)
        assert image.format == "JPEG"
        assert image.size == (160, 120)


def test_short_video_still_yields_the_minimum_frames():
    frames = extract_frames(make_video(2.0), max_frames=20, max_seconds=60, max_pixels=40_000_000, fps=1.5)
    assert len(frames) == 5  # two seconds falls below the rate, so the floor applies


def test_frame_count_is_capped_by_max_frames():
    frames = extract_frames(make_video(6.0), max_frames=2, max_seconds=60, max_pixels=40_000_000)
    assert len(frames) == 2


def test_long_video_is_rejected():
    with pytest.raises(VideoFrameError) as info:
        extract_frames(make_video(3.0), max_frames=5, max_seconds=1, max_pixels=1_000_000)
    assert info.value.code == "video_too_long"


def test_non_video_input_is_rejected():
    with pytest.raises(VideoFrameError) as info:
        extract_frames(BytesIO(b"definitely not a video"), max_frames=5, max_seconds=10,
                       max_pixels=1_000_000)
    assert info.value.code == "invalid_video"


def test_tall_frames_are_downscaled_to_a_safe_side():
    frames = extract_frames(make_video(1.0, size=(2400, 1200)), max_frames=2, max_seconds=60,
                            max_pixels=40_000_000)
    image = Image.open(frames[0].stream)
    assert max(image.size) <= 2048


def test_blurred_frames_are_skipped():
    """Alternating sharp/noisy and flat frames: the flat ones must never win."""
    buffer = BytesIO()
    container = av.open(buffer, mode="w", format="mp4")
    stream = container.add_stream("libx264", rate=10)
    stream.width, stream.height, stream.pix_fmt = 320, 240, "yuv420p"
    for index in range(20):
        image = (Image.effect_noise((320, 240), 140).convert("RGB") if index % 2 == 0
                 else Image.new("RGB", (320, 240), (128, 128, 128)))
        for packet in stream.encode(av.VideoFrame.from_image(image)):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    buffer.seek(0)

    frames = extract_frames(buffer, max_frames=5, max_seconds=60, max_pixels=40_000_000)
    assert len(frames) == 5
    for frame in frames:
        edges = Image.open(frame.stream).convert("L").filter(ImageFilter.FIND_EDGES)
        assert ImageStat.Stat(edges).stddev[0] > 5.0, "a flat frame was selected"
