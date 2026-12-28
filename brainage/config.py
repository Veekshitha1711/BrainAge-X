"""Configuration loading.

Configs are YAML files (see ``configs/``). They are loaded into plain nested dicts;
``Config`` adds attribute access and a ``get`` with dotted keys for convenience.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Config(dict):
    """A dict with attribute access (``cfg.model.channels``) and dotted ``get``."""

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc
        return Config(value) if isinstance(value, dict) and not isinstance(value, Config) else value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def resolve(self, rel: str | Path) -> Path:
        """Resolve a path relative to the project root (absolute paths pass through)."""
        p = Path(rel)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def to_dict(self) -> dict:
        return copy.deepcopy(dict(self))


def _deep_update(base: dict, other: dict) -> dict:
    for k, v in other.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | Path) -> Config:
    """Load a YAML config. A top-level ``inherit: other.yaml`` key merges a parent config."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    parent = data.pop("inherit", None)
    if parent:
        base = load_config(path.parent / parent).to_dict()
        data = _deep_update(base, data)
    cfg = Config(data)
    cfg["_config_path"] = str(path)
    return cfg
