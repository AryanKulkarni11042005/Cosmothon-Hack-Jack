"""Load config.yaml (+ optional git-ignored config.local.yaml override)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]  # astro-data/
PLACEHOLDER_EMAIL = "CHANGE_ME@example.com"


class ConfigError(RuntimeError):
    pass


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config() -> dict[str, Any]:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    local = ROOT / "config.local.yaml"
    if local.exists():
        with open(local, encoding="utf-8") as f:
            cfg = _deep_merge(cfg, yaml.safe_load(f) or {})
    return cfg


def user_agent(cfg: dict) -> str:
    h = cfg["http"]
    return h["user_agent"].format(repo_url=cfg["project"]["repo_url"], contact_email=h["contact_email"])


def contact_is_set(cfg: dict) -> bool:
    return cfg["http"]["contact_email"] not in ("", None, PLACEHOLDER_EMAIL)


def require_contact(cfg: dict) -> None:
    """Website fetchers (NASA, Wikipedia) must not run with the placeholder contact."""
    if not contact_is_set(cfg):
        raise ConfigError(
            "http.contact_email is still the placeholder. Set a real contact email in "
            "astro-data/config.local.yaml, e.g.\n  http:\n    contact_email: you@example.org"
        )


def path(cfg: dict, key: str) -> Path:
    p = ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p
