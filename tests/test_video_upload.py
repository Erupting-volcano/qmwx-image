"""Uploading a sweep instead of photos: service and HTTP behaviour."""

from io import BytesIO

import pytest
from PIL import Image

from app.services.image_collection import CollectionError, ImageCollectionService
from video_helpers import make_video


def test_collect_accepts_a_video_sweep(settings):
    profile = ImageCollectionService(settings).collect(
        "视频物体", [], video=make_video(2.0), video_filename="sweep.mp4")
    assert len(profile.images) == 5
    assert all(image.filename.startswith("frame-") for image in profile.images)
    for image in profile.images:
        assert image.width == 160 and image.height == 120


def test_upload_with_video_creates_an_archive(client):
    payload = make_video(2.0).getvalue()
    response = client.post("/api/v1/objects", data={"name": "视频物体"},
                           files={"video": ("sweep.mp4", payload, "video/mp4")})
    assert response.status_code == 201, response.text
    body = response.json()
    assert len(body["profile"]["images"]) == 5
    assert body["profile"]["images"][0]["filename"].startswith("frame-")


def test_photos_and_video_are_combined_into_one_archive(client, png_bytes):
    response = client.post("/api/v1/objects", data={"name": "混合素材"},
                           files={"images": ("close.png", png_bytes, "image/png"),
                                  "video": ("sweep.mp4", make_video(2.0).getvalue(), "video/mp4")})
    assert response.status_code == 201, response.text
    images = response.json()["profile"]["images"]
    assert len(images) == 6  # one photo plus five extracted frames
    assert images[0]["filename"] == "close.png"
    assert images[1]["filename"].startswith("frame-")


def test_combined_input_fits_the_remaining_budget(client_factory, png_bytes):
    client, _ = client_factory(max_files=3)
    response = client.post("/api/v1/objects", data={"name": "限额内"},
                           files={"images": ("close.png", png_bytes, "image/png"),
                                  "video": ("sweep.mp4", make_video(2.0).getvalue(), "video/mp4")})
    assert response.status_code == 201, response.text
    # One photo plus two remaining frame slots, never more than the limit.
    assert len(response.json()["profile"]["images"]) == 3


def test_photos_alone_over_the_limit_name_the_counts(settings, png_bytes):
    from app.config import Settings
    from app.services.image_collection import ImageInput
    small = Settings(data_dir=settings.data_dir, max_files=1)
    images = [ImageInput("a.png", BytesIO(png_bytes)), ImageInput("b.png", BytesIO(png_bytes))]
    with pytest.raises(CollectionError) as info:
        ImageCollectionService(small).collect("照片超限", images)
    assert info.value.code == "too_many_images"
    assert "2" in str(info.value) and "1" in str(info.value)


def test_video_is_rejected_when_photos_use_the_whole_budget(settings, png_bytes):
    from app.config import Settings
    from app.services.image_collection import ImageInput
    small = Settings(data_dir=settings.data_dir, max_files=2)
    images = [ImageInput("a.png", BytesIO(png_bytes)), ImageInput("b.png", BytesIO(png_bytes))]
    with pytest.raises(CollectionError) as info:
        ImageCollectionService(small).collect("额度已满", images,
                                              video=make_video(1.0), video_filename="sweep.mp4")
    assert info.value.code == "too_many_images"
    assert "已达上限" in str(info.value)


def test_archive_requires_photos_or_video(settings):
    with pytest.raises(CollectionError):
        ImageCollectionService(settings).collect("空档案", [])


def test_broken_video_returns_a_clear_error(client):
    response = client.post("/api/v1/objects", data={"name": "坏视频"},
                           files={"video": ("bad.mp4", b"not a video", "video/mp4")})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_video"


def test_extracted_frames_are_real_jpegs(client):
    payload = make_video(2.0).getvalue()
    created = client.post("/api/v1/objects", data={"name": "帧检查"},
                          files={"video": ("sweep.mp4", payload, "video/mp4")}).json()
    object_id = created["object_id"]
    asset = created["profile"]["images"][0]
    preview = client.get(f"/api/v1/objects/{object_id}/images/{asset['asset_id']}/original")
    assert preview.status_code == 200
    image = Image.open(BytesIO(preview.content))
    assert image.format == "JPEG"
