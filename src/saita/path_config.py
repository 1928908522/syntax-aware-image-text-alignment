"""Shared path aliases for command-line tools. / 命令行工具的统一路径别名。"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


_ALIAS_PATTERN = re.compile(
    r"^@(?P<key>[A-Za-z0-9_.-]+)(?P<suffix>[\\/].*)?$"
)


class PathConfigError(ValueError):
    """Raised when a path configuration or alias is invalid."""


@dataclass(frozen=True)
class PathConfig:
    """Resolve dotted aliases from one JSON path registry."""

    values: Mapping[str, Any]
    source: Path

    @classmethod
    def load(cls, path: Path) -> "PathConfig":
        source = path.expanduser().resolve()
        try:
            values = json.loads(source.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise PathConfigError(f"Path config does not exist: {source}") from error
        except json.JSONDecodeError as error:
            raise PathConfigError(
                f"Invalid JSON in path config {source}: {error}"
            ) from error
        if not isinstance(values, dict):
            raise PathConfigError("The path config root must be a JSON object")
        return cls(values=values, source=source)

    def resolve(self, value: str | Path) -> Path:
        raw = str(value)
        match = _ALIAS_PATTERN.fullmatch(raw)
        if match is None:
            return Path(os.path.expandvars(raw)).expanduser()

        configured = self._lookup(match.group("key"))
        expanded = Path(os.path.expandvars(configured)).expanduser()
        if not expanded.is_absolute():
            expanded = self.source.parent / expanded

        suffix = match.group("suffix")
        if suffix:
            parts = [part for part in re.split(r"[\\/]", suffix) if part]
            expanded = expanded.joinpath(*parts)
        return expanded

    def _lookup(self, dotted_key: str) -> str:
        value: Any = self.values
        for part in dotted_key.split("."):
            if not isinstance(value, dict) or part not in value:
                raise PathConfigError(
                    f"Unknown path alias '@{dotted_key}' in {self.source}"
                )
            value = value[part]
        if not isinstance(value, str):
            raise PathConfigError(
                f"Path alias '@{dotted_key}' must refer to a string value"
            )
        return value


def add_path_config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--path-config",
        type=Path,
        help=(
            "JSON path registry used by @aliases. / "
            "用于解析 @别名 的 JSON 路径配置文件。"
        ),
    )


def resolve_namespace_paths(namespace: argparse.Namespace) -> argparse.Namespace:
    config_path = getattr(namespace, "path_config", None)
    config = PathConfig.load(config_path) if config_path is not None else None

    for name, value in vars(namespace).items():
        if name == "path_config":
            if config is not None:
                setattr(namespace, name, config.source)
            continue
        setattr(namespace, name, _resolve_value(value, config))
    return namespace


def parse_args_with_paths(
    parser: argparse.ArgumentParser,
) -> argparse.Namespace:
    namespace = parser.parse_args()
    try:
        return resolve_namespace_paths(namespace)
    except PathConfigError as error:
        parser.error(str(error))
        raise AssertionError("argparse.error() must terminate parsing") from error


def _resolve_value(value: Any, config: PathConfig | None) -> Any:
    if isinstance(value, Path):
        return _resolve_path(value, config)
    if isinstance(value, str):
        if value.startswith("@"):
            return str(_resolve_path(Path(value), config))
        label, separator, path_value = value.partition("=")
        if separator and path_value.startswith("@"):
            return f"{label}={_resolve_path(Path(path_value), config)}"
        return value
    if isinstance(value, list):
        return [_resolve_value(item, config) for item in value]
    if isinstance(value, tuple):
        return tuple(_resolve_value(item, config) for item in value)
    return value


def _resolve_path(value: Path, config: PathConfig | None) -> Path:
    if str(value).startswith("@"):
        if config is None:
            raise PathConfigError(
                f"Path alias '{value}' requires --path-config"
            )
        return config.resolve(value)
    return Path(os.path.expandvars(str(value))).expanduser()
