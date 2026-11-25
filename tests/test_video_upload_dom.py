"""The page must let you keep photos while adding a video sweep."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_photo_and_video_can_be_chosen_together():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Optional DOM checks require local Node.js")
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run([node, str(root / "tests" / "video_upload_dom.cjs")],
                               cwd=root, capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "video upload DOM checks passed" in completed.stdout
