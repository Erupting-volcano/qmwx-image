"""Tencent Hunyuan 3D API client: sign a request, submit a job, poll it, fetch the model.

The API is asynchronous: SubmitHunyuanTo3DProJob returns a JobId and the caller
polls QueryHunyuanTo3DProJob until Status is DONE or FAIL. Results are handed
back as download URLs that expire, so the backend copies them immediately.

Only the standard library is used: signing is a few HMAC steps and the call is
a plain JSON POST, so an extra SDK would add weight without adding safety.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import base64
import datetime as dt
import hashlib
import hmac
import json
import time
from typing import Protocol
import urllib.request

from app.modules.reconstruction.base import ReconstructionBackendError

SERVICE = "ai3d"
ALGORITHM = "TC3-HMAC-SHA256"
CONTENT_TYPE = "application/json; charset=utf-8"

# The front view travels as the main image; only the remaining views are labelled.
FRONT_VIEW = "front"
VIEW_ORDER = ("back", "left", "right", "top", "bottom", "left_front", "right_front")
MODEL_VERSIONS = ("3.0", "3.1")
# 3.1 adds these; 3.0 rejects them, so the client refuses early with a clear message.
VERSION_31_VIEWS = {"top", "bottom", "left_front", "right_front"}
# The endpoint accepts 6 MB of base64 across all views (8 MB of raw bytes).
MAX_BASE64_BYTES = 6 * 1024 * 1024

# Codes worth explaining to a user; unknown codes keep the provider's wording.
ERROR_MESSAGES = {
    "InvalidParameter.NoInputSpecified": "没有收到图片，请重新上传",
    "InvalidParameterValue": "生成参数不合法，请降低面数或检查视角标签",
    "ImageDecodeError": "图片无法解析，请换成标准 JPG 或 PNG",
    "RequestLimitExceeded": "请求过于频繁，请稍后再试",
    "LimitExceeded": "生成额度不足，请到控制台充值",
    "InternalError": "生成服务内部错误，请重试",
    "ServiceUnavailable": "生成服务暂时不可用，请稍后再试",
}


class HunyuanError(ReconstructionBackendError):
    """A failed Hunyuan call carrying the provider's error code."""

    def __init__(self, code: str, message: str = ""):
        self.code = code
        text = ERROR_MESSAGES.get(code) or message or code
        super().__init__(text)


@dataclass(frozen=True)
class HunyuanFile:
    """One downloadable artifact returned by a finished job."""

    file_type: str
    url: str


@dataclass(frozen=True)
class HunyuanJob:
    """Snapshot of a job: status is one of WAIT, RUN, DONE, FAIL."""

    status: str
    files: tuple[HunyuanFile, ...] = ()
    message: str = ""
    credits: float | None = None

    @property
    def finished(self) -> bool:
        return self.status in {"DONE", "FAIL"}


class HttpTransport(Protocol):
    """Minimal HTTP surface so tests never open a socket."""

    def post(self, url: str, headers: Mapping[str, str], body: bytes) -> tuple[int, bytes]:
        """Send the signed request and return (status_code, body)."""

    def get(self, url: str) -> bytes:
        """Download a result file."""


class UrllibTransport:
    """Default transport; timeouts are short because the API answers quickly."""

    def __init__(self, timeout: float = 30.0):
        self.timeout = timeout

    def post(self, url: str, headers: Mapping[str, str], body: bytes) -> tuple[int, bytes]:
        request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return response.status, response.read()

    def get(self, url: str) -> bytes:
        with urllib.request.urlopen(url, timeout=self.timeout) as response:
            return response.read()


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hmac(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()


class HunyuanClient:
    """Signed JSON client for the Hunyuan 3D professional endpoint."""

    def __init__(self, secret_id: str, secret_key: str, *, region: str = "ap-guangzhou",
                 endpoint: str = "ai3d.tencentcloudapi.com", version: str = "2025-05-13",
                 transport: HttpTransport | None = None,
                 clock: Callable[[], float] | None = None):
        if not secret_id or not secret_key:
            raise ValueError("必须配置混元 API 的 SecretId 与 SecretKey")
        self.secret_id = secret_id
        self.secret_key = secret_key
        self.region = region
        self.endpoint = endpoint
        self.version = version
        self.transport = transport or UrllibTransport()
        self._clock = clock or time.time

    # -- public API -------------------------------------------------------

    def submit(self, images: Mapping[str, bytes], *, model: str = "3.1",
               face_count: int | None = None, enable_pbr: bool = False,
               generate_type: str = "Normal", result_format: str | None = None) -> str:
        """Send one or more labelled views and return the provider's JobId.

        The front view is uploaded as the main image; the other views go into
        MultiViewImages with their ViewType, which is how the engine knows
        which side of the object each picture shows.
        """
        if not images:
            raise ValueError("至少需要一张图片")
        if model not in MODEL_VERSIONS:
            raise ValueError(f"混元模型版本必须是 {MODEL_VERSIONS} 之一")
        unknown = set(images) - ({FRONT_VIEW} | set(VIEW_ORDER))
        if unknown:
            raise ValueError(f"不支持的视角：{', '.join(sorted(unknown))}")
        if model == "3.0" and set(images) & VERSION_31_VIEWS:
            raise ValueError("top / bottom / 斜视图需要混元 3.1 版本")

        encoded = {view: base64.b64encode(data).decode("ascii") for view, data in images.items()}
        total = sum(len(value) for value in encoded.values())
        if total > MAX_BASE64_BYTES:
            raise ValueError(f"多视图图片过大：编码后 {total // 1024 // 1024} MB，上限 6 MB")

        payload: dict = {"Model": model, "GenerateType": generate_type}
        front = encoded.get(FRONT_VIEW)
        if front is None and len(encoded) == 1:
            front = next(iter(encoded.values()))
        if front is not None:
            payload["ImageBase64"] = front

        views = [view for view in VIEW_ORDER if view in encoded]
        if views:
            payload["MultiViewImages"] = [
                {"ViewType": view, "ViewImageBase64": encoded[view]} for view in views
            ]
        if not payload.get("ImageBase64") and not payload.get("MultiViewImages"):
            raise ValueError("至少需要一张正面图或一个可识别的视角")

        if face_count is not None:
            payload["FaceCount"] = int(face_count)
        payload["EnablePBR"] = bool(enable_pbr)
        if result_format:
            payload["ResultFormat"] = result_format

        response = self._call("SubmitHunyuanTo3DProJob", payload)
        job_id = response.get("JobId")
        if not isinstance(job_id, str) or not job_id:
            raise HunyuanError("MissingJobId", "生成任务没有返回任务号")
        return job_id

    def query(self, job_id: str) -> HunyuanJob:
        """Read the current state of a submitted job."""
        response = self._call("QueryHunyuanTo3DProJob", {"JobId": job_id})
        status = str(response.get("Status", "")).upper()
        files = tuple(
            HunyuanFile(file_type=str(item.get("Type", "")).upper(), url=str(item.get("Url", "")))
            for item in response.get("ResultFile3Ds") or []
            if item.get("Url")
        )
        return HunyuanJob(status=status or "UNKNOWN", files=files,
                          message=str(response.get("ErrorMessage", "")),
                          credits=response.get("ResultCreditConsumed"))

    def download(self, url: str) -> bytes:
        """Fetch a finished artifact; URLs expire, so call this immediately."""
        if not url.startswith(("https://", "http://")):
            raise HunyuanError("InvalidResultUrl", "结果下载链接无效")
        return self.transport.get(url)

    # -- signing ----------------------------------------------------------

    def _call(self, action: str, payload: dict) -> dict:
        body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        timestamp = int(self._clock())
        headers = {
            "Content-Type": CONTENT_TYPE,
            "Host": self.endpoint,
            "X-TC-Action": action,
            "X-TC-Version": self.version,
            "X-TC-Timestamp": str(timestamp),
            "X-TC-Region": self.region,
            "Authorization": self._authorization(action, body, timestamp),
        }
        status, raw = self.transport.post("https://" + self.endpoint, headers, body)
        if status != 200:
            raise HunyuanError("HttpError", f"生成接口返回 HTTP {status}")
        return self._unwrap(raw)

    def _authorization(self, action: str, body: bytes, timestamp: int) -> str:
        headers = {
            "content-type": CONTENT_TYPE,
            "host": self.endpoint,
            "x-tc-action": action.lower(),
        }
        signed_headers = ";".join(sorted(headers))
        canonical_headers = "".join(f"{name}:{headers[name]}\n" for name in sorted(headers))
        canonical_request = "\n".join([
            "POST", "/", "", canonical_headers, signed_headers, _sha256_hex(body),
        ])
        date = dt.datetime.fromtimestamp(timestamp, dt.timezone.utc).strftime("%Y-%m-%d")
        scope = f"{date}/{SERVICE}/tc3_request"
        string_to_sign = "\n".join([ALGORITHM, str(timestamp), scope,
                                    _sha256_hex(canonical_request.encode("utf-8"))])

        secret_date = _hmac(("TC3" + self.secret_key).encode("utf-8"), date)
        secret_service = _hmac(secret_date, SERVICE)
        secret_signing = _hmac(secret_service, "tc3_request")
        signature = hmac.new(secret_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
        return (f"{ALGORITHM} Credential={self.secret_id}/{scope}, "
                f"SignedHeaders={signed_headers}, Signature={signature}")

    @staticmethod
    def _unwrap(raw: bytes) -> dict:
        try:
            document = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise HunyuanError("InvalidResponse", "生成接口返回了无法解析的内容") from error
        response = document.get("Response") or {}
        error = response.get("Error")
        if error:
            raise HunyuanError(str(error.get("Code", "UnknownError")), str(error.get("Message", "")))
        return response
