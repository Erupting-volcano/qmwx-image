"""Resolve provider keys in a deliberate order: environment, private file, shared file.

Team deployments often need the key available without per-machine setup, which
means keeping one copy in the repository. That is convenient and weak, so the
resolution order lets a machine or a CI job override it without touching code:

1. environment variable          -- the safe default, never committed
2. .env.hunyuan in the project   -- gitignored, per developer
3. deploy/hunyuan.credentials.json -- committed on purpose, shared fallback

The shared file is the documented exception, not the recommended path: use a
dedicated sub-account limited to the 3D service so a leak costs quota, not the
whole cloud account.
"""

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRIVATE_ENV_FILE = PROJECT_ROOT / ".env.hunyuan"
SHARED_CREDENTIAL_FILE = PROJECT_ROOT / "deploy" / "hunyuan.credentials.json"


def _read_env_style(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _read_json_style(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {str(key): str(value) for key, value in document.items() if value}


def resolve_credential(name: str, *, private: Path | None = None,
                       shared: Path | None = None) -> str:
    """Return the first non-empty value for ``name`` across the three sources."""
    from_environment = os.environ.get(name, "").strip()
    if from_environment:
        return from_environment

    private_values = _read_env_style(private or PRIVATE_ENV_FILE)
    if private_values.get(name, "").strip():
        return private_values[name].strip()

    shared_values = _read_json_style(shared or SHARED_CREDENTIAL_FILE)
    return shared_values.get(name, "").strip()


def credential_source(name: str, *, private: Path | None = None,
                      shared: Path | None = None) -> str:
    """Name the source that would be used, for logs that must not print the value."""
    if os.environ.get(name, "").strip():
        return "environment"
    if _read_env_style(private or PRIVATE_ENV_FILE).get(name, "").strip():
        return "private-file"
    if _read_json_style(shared or SHARED_CREDENTIAL_FILE).get(name, "").strip():
        return "shared-file"
    return "missing"
