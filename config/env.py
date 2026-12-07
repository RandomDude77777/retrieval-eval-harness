from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = REPO_ROOT / ".env"


def parse_env(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        values[key] = value
    return values


def load_env(path: Path | str | None = None, override: bool = False) -> dict[str, str]:
    env_path = Path(path) if path is not None else DEFAULT_ENV_PATH
    if not env_path.is_file():
        return {}

    applied: dict[str, str] = {}
    for key, value in parse_env(env_path.read_text(encoding="utf-8")).items():
        if not override and key in os.environ:
            continue
        os.environ[key] = value
        applied[key] = value
    return applied


def describe_keys() -> str:
    known = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "HF_TOKEN")
    lines = []
    for key in known:
        value = os.environ.get(key)
        lines.append(
            f"  {key:<22} {'set (' + str(len(value)) + ' chars)' if value else 'not set'}"
        )
    return "\n".join(lines)
