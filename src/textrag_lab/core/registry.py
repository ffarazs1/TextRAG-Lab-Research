"""YAML registry loading utilities for TextRAG-Lab."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


REGISTRY_FILES = {
    "datasets": "datasets.yaml",
    "techniques": "techniques.yaml",
    "benchmarks": "benchmarks.yaml",
    "metrics": "metrics.yaml",
    "models": "models.yaml",
    "embeddings": "embeddings.yaml",
    "rerankers": "rerankers.yaml",
}


class RegistryError(Exception):
    """Raised when a registry file cannot be loaded."""


def default_registry_dir() -> Path:
    """Use checkout registries, falling back to resources bundled in wheels."""
    checkout = Path(__file__).resolve().parents[3] / "registry"
    return checkout if (checkout / "benchmarks.yaml").is_file() else Path(__file__).resolve().parents[1] / "_registry"


def load_yaml_registry(path: Path) -> dict[str, Any]:
    """Load one YAML registry file and return its contents as a dictionary."""
    if not path.exists():
        raise RegistryError(f"Registry file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        raise RegistryError(f"Invalid YAML in registry file {path}: {exc}") from exc

    if data is None:
        return {}

    if not isinstance(data, dict):
        raise RegistryError(
            f"Registry file {path} must contain a YAML mapping at the top level."
        )

    return data


def load_registries(registry_dir: Path) -> dict[str, dict[str, Any]]:
    """Load all TextRAG-Lab registry YAML files."""
    registries: dict[str, dict[str, Any]] = {}

    for registry_name, filename in REGISTRY_FILES.items():
        registries[registry_name] = load_yaml_registry(registry_dir / filename)

    return registries


def get_registry_names(registry: dict[str, Any], key: str) -> list[str]:
    """Extract display names from a registry list such as datasets or techniques."""
    entries = registry.get(key, [])
    names: list[str] = []

    if not isinstance(entries, list):
        raise RegistryError(f"Registry key '{key}' must contain a list of entries.")

    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise RegistryError(f"Entry {index} in registry key '{key}' must be a mapping.")

        name = (
            entry.get("name")
            or entry.get("technique_id")
            or entry.get("benchmark_id")
            or entry.get("metric_id")
            or entry.get("display_name")
        )
        if not isinstance(name, str) or not name.strip():
            raise RegistryError(
                f"Entry {index} in registry key '{key}' must include a non-empty name."
            )

        names.append(name)

    return names
