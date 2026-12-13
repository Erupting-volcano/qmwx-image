"""Show which frames the selector would keep from a real video sweep."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw  # noqa: E402

from app.services.frame_selection import select_diverse_frames  # noqa: E402

FRAMES = ROOT.parent / "_eval_newvideo" / "images"
OUT = ROOT / "_compare" / "video_selection.png"


def main() -> int:
    frames = sorted(FRAMES.glob("*.jpg"))
    if not frames:
        print("没有找到抽好的帧:", FRAMES)
        return 2
    chosen = select_diverse_frames(frames, 4)
    print("总帧数:", len(frames))
    for path in chosen:
        print("  选中:", path.name)

    thumb = 260
    sheet = Image.new("RGB", (thumb * len(chosen), thumb + 26), (250, 250, 248))
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(chosen):
        with Image.open(path) as handle:
            image = handle.convert("RGB")
            image.thumbnail((thumb, thumb))
        sheet.paste(image, (index * thumb, 0))
        draw.text((index * thumb + 4, thumb + 4), path.name, fill=(30, 30, 30))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT)
    print("saved", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
