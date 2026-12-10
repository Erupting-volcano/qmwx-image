"""Query a finished Hunyuan job again to read the credit breakdown string."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.credentials import resolve_credential  # noqa: E402
from app.modules.reconstruction.hunyuan_client import HunyuanClient  # noqa: E402


def main() -> int:
    job_id = sys.argv[1] if len(sys.argv) > 1 else ""
    if not job_id:
        print("usage: python tools/hunyuan_job.py <job_id>")
        return 2
    client = HunyuanClient(resolve_credential("DIGITIZER_HUNYUAN_SECRET_ID"),
                           resolve_credential("DIGITIZER_HUNYUAN_SECRET_KEY"))
    response = client._call("QueryHunyuanTo3DProJob", {"JobId": job_id})
    print("status:", response.get("Status"))
    print("credits:", response.get("ResultCreditConsumed"))
    print("breakdown:", response.get("ResultCreditDetails"))
    for item in response.get("ResultFile3Ds") or []:
        print("file:", item.get("Type"), str(item.get("Url", ""))[:60])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
