"""Credential resolution: environment beats the private file beats the shared one."""

from pathlib import Path

import pytest

from app.credentials import credential_source, resolve_credential


def write_private(path: Path, value: str) -> None:
    path.write_text(f"DIGITIZER_HUNYUAN_SECRET_ID={value}\n", encoding="utf-8")


def write_shared(path: Path, value: str) -> None:
    path.write_text('{"DIGITIZER_HUNYUAN_SECRET_ID": "%s"}' % value, encoding="utf-8")


def test_environment_wins(tmp_path, monkeypatch):
    private = tmp_path / ".env.hunyuan"
    shared = tmp_path / "shared.json"
    write_private(private, "from-private")
    write_shared(shared, "from-shared")
    monkeypatch.setenv("DIGITIZER_HUNYUAN_SECRET_ID", "from-env")

    assert resolve_credential("DIGITIZER_HUNYUAN_SECRET_ID", private=private,
                              shared=shared) == "from-env"
    assert credential_source("DIGITIZER_HUNYUAN_SECRET_ID", private=private,
                             shared=shared) == "environment"


def test_private_file_wins_over_shared(tmp_path, monkeypatch):
    private = tmp_path / ".env.hunyuan"
    shared = tmp_path / "shared.json"
    write_private(private, "from-private")
    write_shared(shared, "from-shared")
    monkeypatch.delenv("DIGITIZER_HUNYUAN_SECRET_ID", raising=False)

    assert resolve_credential("DIGITIZER_HUNYUAN_SECRET_ID", private=private,
                              shared=shared) == "from-private"
    assert credential_source("DIGITIZER_HUNYUAN_SECRET_ID", private=private,
                             shared=shared) == "private-file"


def test_shared_file_is_the_last_resort(tmp_path, monkeypatch):
    private = tmp_path / ".env.hunyuan"
    shared = tmp_path / "shared.json"
    write_shared(shared, "from-shared")
    monkeypatch.delenv("DIGITIZER_HUNYUAN_SECRET_ID", raising=False)

    assert resolve_credential("DIGITIZER_HUNYUAN_SECRET_ID", private=private,
                              shared=shared) == "from-shared"
    assert credential_source("DIGITIZER_HUNYUAN_SECRET_ID", private=private,
                             shared=shared) == "shared-file"


def test_missing_everywhere_returns_empty(tmp_path, monkeypatch):
    monkeypatch.delenv("DIGITIZER_HUNYUAN_SECRET_ID", raising=False)
    assert resolve_credential("DIGITIZER_HUNYUAN_SECRET_ID", private=tmp_path / "none",
                              shared=tmp_path / "none.json") == ""
    assert credential_source("DIGITIZER_HUNYUAN_SECRET_ID", private=tmp_path / "none",
                             shared=tmp_path / "none.json") == "missing"


def test_quotes_and_blank_lines_are_tolerated(tmp_path, monkeypatch):
    private = tmp_path / ".env.hunyuan"
    private.write_text('\n# comment\nDIGITIZER_HUNYUAN_SECRET_ID="quoted"\n', encoding="utf-8")
    monkeypatch.delenv("DIGITIZER_HUNYUAN_SECRET_ID", raising=False)
    assert resolve_credential("DIGITIZER_HUNYUAN_SECRET_ID", private=private,
                              shared=tmp_path / "none.json") == "quoted"
