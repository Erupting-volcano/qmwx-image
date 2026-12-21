"""Listing archived objects: newest first, readable even when one profile is broken."""

from pathlib import Path


def test_empty_archive_lists_nothing(client):
    response = client.get("/api/v1/objects")
    assert response.status_code == 200
    assert response.json() == {"objects": []}


def test_a_new_object_appears_in_the_list(client, png_bytes):
    created = client.post("/api/v1/objects", data={"name": "指甲刀"},
                          files={"images": ("front.png", png_bytes, "image/png")})
    object_id = created.json()["object_id"]

    items = client.get("/api/v1/objects").json()["objects"]
    assert len(items) == 1
    assert items[0]["object_id"] == object_id
    assert items[0]["name"] == "指甲刀"
    assert items[0]["images"] == 1
    assert items[0]["model_status"] == "not_started"
    assert items[0]["scale_status"] == "uncalibrated"
    assert items[0]["thumbnail"].endswith("/original")


def test_unreadable_profile_is_skipped_not_fatal(client, png_bytes, settings):
    client.post("/api/v1/objects", data={"name": "正常"},
                files={"images": ("front.png", png_bytes, "image/png")})
    broken = Path(settings.data_dir) / "objects" / "00000000-0000-0000-0000-000000000000"
    broken.mkdir(parents=True)
    (broken / "profile.json").write_text("{not json", encoding="utf-8")

    response = client.get("/api/v1/objects")
    assert response.status_code == 200
    assert [item["name"] for item in response.json()["objects"]] == ["正常"]
