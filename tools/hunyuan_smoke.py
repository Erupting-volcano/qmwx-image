"""One-shot Hunyuan 3D check: submit, poll, download, and report what it cost.

Run with --dry-run first: it builds the exact request body without spending
credits or needing real credentials. A real run needs DIGITIZER_HUNYUAN_SECRET_ID
and DIGITIZER_HUNYUAN_SECRET_KEY in the environment.

Usage:
    python tools/hunyuan_smoke.py --dry-run --image path/to/front.jpg
    python tools/hunyuan_smoke.py --image path/to/front.jpg --face-count 100000
    python tools/hunyuan_smoke.py --image front.jpg --image back.jpg --face-count 300000
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.modules.reconstruction.hunyuan_backend import HunyuanBackend  # noqa: E402
from app.modules.reconstruction.hunyuan_client import (  # noqa: E402
    FRONT_VIEW, HunyuanClient, HunyuanError,
)


class RecordingTransport:
    """Captures the request instead of sending it, for --dry-run."""

    def __init__(self) -> None:
        self.bodies: list[dict] = []

    def post(self, url, headers, body):
        self.bodies.append({"url": url, "action": headers.get("X-TC-Action"),
                            "authorization": headers.get("Authorization", "")[:48] + "...",
                            "body": json.loads(body)})
        return 200, json.dumps({"Response": {"JobId": "dry-run", "RequestId": "dry-run"}}).encode()

    def get(self, url):
        raise RuntimeError("dry-run must not download")


def load_env_file(path: Path) -> None:
    """Read KEY=VALUE lines; the file is gitignored so keys never reach the repo."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def build_images(paths: list[Path]) -> dict[str, bytes]:
    """First picture is the front view; the rest follow the documented order."""
    labels = [FRONT_VIEW, "back", "left", "right", "top", "bottom", "left_front", "right_front"]
    return {label: path.read_bytes() for label, path in zip(labels, paths)}


def summarise_body(body: dict) -> dict:
    """Same body with base64 payloads replaced by their sizes."""
    summary = {}
    for key, value in body.items():
        if key in {"ImageBase64"}:
            summary[key] = "<%d bytes base64>" % len(value)
        elif key == "MultiViewImages":
            summary[key] = [
                {"ViewType": item["ViewType"], "ViewImageBase64": "<%d bytes>" % len(item["ViewImageBase64"])}
                for item in value
            ]
        else:
            summary[key] = value
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the Hunyuan 3D API end to end.")
    parser.add_argument("--image", action="append", required=True,
                        help="image path; repeat to add views (first one is the front view)")
    parser.add_argument("--face-count", type=int, default=100_000)
    parser.add_argument("--model", default=os.environ.get("DIGITIZER_HUNYUAN_VERSION", "3.1"))
    parser.add_argument("--pbr", action="store_true", help="enable PBR (costs extra credits)")
    parser.add_argument("--out", default=str(ROOT / "var" / "hunyuan-smoke"))
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--poll", type=float, default=3.0)
    parser.add_argument("--dry-run", action="store_true", help="print the request, call nothing")
    args = parser.parse_args()

    paths = [Path(item) for item in args.image]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        print("图片不存在:", ", ".join(missing))
        return 2
    if len(paths) > 8:
        print("最多 8 张图")
        return 2

    load_env_file(ROOT / ".env.hunyuan")

    images = build_images(paths)
    print("views:", ", ".join(images), "| face_count:", args.face_count,
          "| pbr:", args.pbr, "| model:", args.model)

    if args.dry_run:
        transport = RecordingTransport()
        client = HunyuanClient("dry-run-id", "dry-run-key", transport=transport,
                               version="2025-05-13")
        client.submit(images, model=args.model, face_count=args.face_count,
                      enable_pbr=args.pbr)
        captured = transport.bodies[0]
        print("action:", captured["action"])
        print("authorization:", captured["authorization"])
        print("body:")
        print(json.dumps(summarise_body(captured["body"]), ensure_ascii=False, indent=2))
        print("dry-run only: nothing was charged")
        return 0

    secret_id = os.environ.get("DIGITIZER_HUNYUAN_SECRET_ID", "").strip()
    secret_key = os.environ.get("DIGITIZER_HUNYUAN_SECRET_KEY", "").strip()
    if not secret_id or not secret_key:
        print("缺少凭证：请先设置 DIGITIZER_HUNYUAN_SECRET_ID 与 DIGITIZER_HUNYUAN_SECRET_KEY")
        return 2

    client = HunyuanClient(secret_id, secret_key,
                           region=os.environ.get("DIGITIZER_HUNYUAN_REGION", "ap-guangzhou"))
    started = time.monotonic()

    try:
        job_id = client.submit(images, model=args.model, face_count=args.face_count,
                               enable_pbr=args.pbr)
    except (HunyuanError, ValueError) as error:
        print("提交失败:", error)
        return 1
    print("job id:", job_id, "| submitted in %.1fs" % (time.monotonic() - started))

    deadline = started + args.timeout
    job = None
    while time.monotonic() < deadline:
        time.sleep(args.poll)
        try:
            job = client.query(job_id)
        except HunyuanError as error:
            print("查询失败:", error)
            return 1
        print("  %.1fs  status=%s  credits=%s" % (time.monotonic() - started, job.status,
                                                  job.credits if job.credits is not None else "-"))
        if job.finished:
            break

    if job is None or job.status != "DONE":
        print("任务没有成功:", job.status if job else "timeout", job.message if job else "")
        return 1

    if not job.files:
        print("任务完成但没有返回文件")
        return 1
    print("files:", [(item.file_type, Path(item.url).name) for item in job.files])

    payload = client.download(job.files[0].url)
    backend = HunyuanBackend(client, version=args.model, face_count=args.face_count,
                             enable_pbr=args.pbr)
    out_dir = Path(args.out) / time.strftime("%Y%m%d-%H%M%S")
    mesh = backend._materialise(payload, job.files[0].file_type, job.files[0].url, out_dir)
    vertices, faces = backend._count_mesh(mesh)

    print("saved:", mesh, "| %.1f MB" % (mesh.stat().st_size / 1024 / 1024))
    print("vertices:", vertices, "| faces:", faces)
    print("elapsed: %.1fs" % (time.monotonic() - started))
    print("credits: %s" % job.credits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
