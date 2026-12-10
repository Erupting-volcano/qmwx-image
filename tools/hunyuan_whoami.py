"""Ask Tencent Cloud who this key belongs to, without revealing the key.

sts:GetCallerIdentity returns the principal type, so we can tell a root-account
key from a sub-user key before spending credits.
"""

import base64
import datetime as dt
import hashlib
import hmac
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.credentials import resolve_credential  # noqa: E402


def sign(secret_id: str, secret_key: str, action: str, payload: dict, host: str,
         service: str, version: str, region: str) -> tuple[dict, bytes]:
    body = json.dumps(payload, separators=(",", ":")).encode()
    timestamp = int(dt.datetime.now(dt.timezone.utc).timestamp())
    date = dt.datetime.fromtimestamp(timestamp, dt.timezone.utc).strftime("%Y-%m-%d")
    content_type = "application/json; charset=utf-8"
    canonical_headers = (f"content-type:{content_type}\nhost:{host}\nx-tc-action:{action.lower()}\n")
    signed_headers = "content-type;host;x-tc-action"
    canonical_request = "\n".join([
        "POST", "/", "", canonical_headers, signed_headers, hashlib.sha256(body).hexdigest(),
    ])
    scope = f"{date}/{service}/tc3_request"
    string_to_sign = "\n".join([
        "TC3-HMAC-SHA256", str(timestamp), scope,
        hashlib.sha256(canonical_request.encode()).hexdigest(),
    ])

    def hmac_sha(key: bytes, message: str) -> bytes:
        return hmac.new(key, message.encode(), hashlib.sha256).digest()

    secret_date = hmac_sha(("TC3" + secret_key).encode(), date)
    secret_service = hmac_sha(secret_date, service)
    secret_signing = hmac_sha(secret_service, "tc3_request")
    signature = hmac.new(secret_signing, string_to_sign.encode(), hashlib.sha256).hexdigest()

    headers = {
        "Content-Type": content_type,
        "Host": host,
        "X-TC-Action": action,
        "X-TC-Version": version,
        "X-TC-Timestamp": str(timestamp),
        "X-TC-Region": region,
        "Authorization": (f"TC3-HMAC-SHA256 Credential={secret_id}/{scope}, "
                          f"SignedHeaders={signed_headers}, Signature={signature}"),
    }
    return headers, body


def main() -> int:
    secret_id = resolve_credential("DIGITIZER_HUNYUAN_SECRET_ID")
    secret_key = resolve_credential("DIGITIZER_HUNYUAN_SECRET_KEY")
    if not secret_id or not secret_key:
        print("没有找到密钥")
        return 2

    headers, body = sign(secret_id, secret_key, "GetCallerIdentity", {},
                         "sts.tencentcloudapi.com", "sts", "2018-08-13", "ap-guangzhou")
    request = urllib.request.Request("https://sts.tencentcloudapi.com", data=body, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            document = json.loads(response.read().decode())
    except Exception as error:  # noqa: BLE001
        print("身份查询失败:", type(error).__name__, error)
        return 1

    result = document.get("Response", {})
    if result.get("Error"):
        print("身份查询被拒绝:", result["Error"].get("Code"))
        return 1

    account_id = result.get("AccountId", "")
    print("账户 ID:", account_id[:6] + "****" if account_id else "(未知)")
    print("身份类型:", result.get("Type", "(未知)"))
    print("主体:", result.get("Arn", ""))
    if result.get("Type") == "CAMUser":
        print("=> 这是子账号密钥，权限受策略限制")
    else:
        print("=> 警告：这不是普通子账号密钥，请确认权限范围")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
