"""Custom RAG technique plugin loading and validation."""

from __future__ import annotations

import ast
import inspect
import importlib.util
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml


REQUIRED_MANIFEST_FIELDS = {
    "name",
    "version",
    "author",
    "description",
    "compatible_task_types",
}
REQUIRED_RESULT_FIELDS = {"answer", "retrieved_docs", "citations", "metadata"}
PLUGIN_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


class PluginValidationError(Exception):
    """Raised when a custom technique plugin is invalid."""


def get_plugin_dir(plugins_dir: Path, plugin_name: str) -> Path:
    """Return a validated plugin directory inside the project plugins folder."""
    if not PLUGIN_NAME_PATTERN.fullmatch(plugin_name):
        raise PluginValidationError(
            "Plugin name may only contain letters, numbers, underscores, and hyphens."
        )

    base_dir = plugins_dir.resolve()
    plugin_dir = (base_dir / plugin_name).resolve()
    if base_dir != plugin_dir and base_dir not in plugin_dir.parents:
        raise PluginValidationError("Plugin path must stay inside the plugins folder.")

    return plugin_dir


def discover_plugins(plugins_dir: Path) -> list[dict[str, Any]]:
    """Return valid-looking plugin folders and their manifests."""
    if not plugins_dir.exists():
        return []

    plugins = []
    for plugin_dir in sorted(path for path in plugins_dir.iterdir() if path.is_dir()):
        manifest_path = plugin_dir / "manifest.yaml"
        technique_path = plugin_dir / "technique.py"
        if not manifest_path.exists() or not technique_path.exists():
            continue

        try:
            manifest = load_manifest(manifest_path)
        except PluginValidationError:
            continue

        plugins.append(
            {
                "name": plugin_dir.name,
                "path": plugin_dir,
                "manifest": manifest,
            }
        )

    return plugins


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load and validate a plugin manifest."""
    if not manifest_path.exists():
        raise PluginValidationError(f"Missing manifest file: {manifest_path}")

    try:
        raw_manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise PluginValidationError(f"Invalid plugin manifest YAML: {exc}") from exc

    if not isinstance(raw_manifest, dict):
        raise PluginValidationError("Plugin manifest must be a YAML mapping.")

    missing_fields = sorted(REQUIRED_MANIFEST_FIELDS - set(raw_manifest))
    if missing_fields:
        raise PluginValidationError(
            "Plugin manifest is missing required fields: "
            + ", ".join(missing_fields)
        )

    manifest = dict(raw_manifest)
    for field in ("name", "version", "author", "description"):
        if not isinstance(manifest[field], str) or not manifest[field].strip():
            raise PluginValidationError(
                f"Plugin manifest field '{field}' must be a non-empty string."
            )

    task_types = manifest["compatible_task_types"]
    if (
        not isinstance(task_types, list)
        or not task_types
        or not all(isinstance(item, str) and item.strip() for item in task_types)
    ):
        raise PluginValidationError(
            "Plugin manifest field 'compatible_task_types' must be a non-empty list "
            "of strings."
        )

    return manifest


def validate_plugin_files(plugin_dir: Path) -> dict[str, Any]:
    """Validate required plugin files before importing Python code."""
    manifest_path = plugin_dir / "manifest.yaml"
    technique_path = plugin_dir / "technique.py"

    if not plugin_dir.exists():
        raise PluginValidationError(f"Plugin folder not found: {plugin_dir}")
    if not technique_path.exists():
        raise PluginValidationError(f"Missing technique file: {technique_path}")

    manifest = load_manifest(manifest_path)
    validate_technique_source(technique_path)
    return manifest


def validate_technique_source(technique_path: Path) -> None:
    """Check that technique.py has the expected class and no top-level work."""
    try:
        source = technique_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(technique_path))
    except SyntaxError as exc:
        raise PluginValidationError(f"Invalid Python syntax in technique.py: {exc}") from exc

    class_node = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "CustomRAGTechnique"
        ),
        None,
    )
    if class_node is None:
        raise PluginValidationError("technique.py must define class CustomRAGTechnique.")

    has_run_query = any(
        isinstance(node, ast.FunctionDef) and node.name == "run_query"
        for node in class_node.body
    )
    if not has_run_query:
        raise PluginValidationError(
            "CustomRAGTechnique must define run_query(self, question, config)."
        )

    allowed_top_level = (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef)
    for node in tree.body:
        is_docstring = (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
        is_safe_assignment = (
            isinstance(node, ast.Assign)
            and is_safe_constant_node(node.value)
        ) or (
            isinstance(node, ast.AnnAssign)
            and node.value is not None
            and is_safe_constant_node(node.value)
        )
        if (
            not is_docstring
            and not is_safe_assignment
            and not isinstance(node, allowed_top_level)
        ):
            raise PluginValidationError(
                "technique.py should not run top-level code outside imports, "
                "simple constants, functions, and classes."
            )


def is_safe_constant_node(node: ast.AST) -> bool:
    """Return whether an AST node is safe to evaluate at import time."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(is_safe_constant_node(item) for item in node.elts)
    if isinstance(node, ast.Dict):
        return all(
            key is not None
            and is_safe_constant_node(key)
            and is_safe_constant_node(value)
            for key, value in zip(node.keys, node.values)
        )
    return False


def load_custom_technique(plugin_dir: Path) -> Any:
    """Import and instantiate CustomRAGTechnique from a validated plugin folder."""
    validate_plugin_files(plugin_dir)
    module = load_plugin_module(plugin_dir / "technique.py", plugin_dir.name)
    technique_class = getattr(module, "CustomRAGTechnique", None)

    if not isinstance(technique_class, type):
        raise PluginValidationError("CustomRAGTechnique must be a class.")

    technique = technique_class()
    run_query = getattr(technique, "run_query", None)
    if not callable(run_query):
        raise PluginValidationError("CustomRAGTechnique.run_query must be callable.")

    parameters = inspect.signature(run_query).parameters
    if list(parameters)[:2] != ["question", "config"]:
        raise PluginValidationError(
            "CustomRAGTechnique.run_query must accept question and config arguments."
        )

    return technique


def load_plugin_module(technique_path: Path, plugin_name: str) -> ModuleType:
    """Load a plugin module without adding the plugin folder to sys.path."""
    module_name = f"textrag_lab_custom_plugin_{plugin_name.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(module_name, technique_path)
    if spec is None or spec.loader is None:
        raise PluginValidationError(f"Unable to load plugin module: {technique_path}")

    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise PluginValidationError(f"Plugin import failed: {exc}") from exc

    return module


def run_plugin_query(plugin_dir: Path, question: str, config: dict[str, Any]) -> dict[str, Any]:
    """Run a custom plugin query and validate the returned result shape."""
    technique = load_custom_technique(plugin_dir)

    try:
        result = technique.run_query(question, config)
    except Exception as exc:
        raise PluginValidationError(f"Plugin run_query failed: {exc}") from exc

    return validate_plugin_result(result)


def validate_plugin_result(result: Any) -> dict[str, Any]:
    """Validate that run_query returns the standard RAG result dictionary."""
    if not isinstance(result, dict):
        raise PluginValidationError("run_query must return a dictionary.")

    missing_fields = sorted(REQUIRED_RESULT_FIELDS - set(result))
    if missing_fields:
        raise PluginValidationError(
            "run_query result is missing required fields: "
            + ", ".join(missing_fields)
        )

    if not isinstance(result["answer"], str):
        raise PluginValidationError("run_query result field 'answer' must be a string.")
    if not isinstance(result["retrieved_docs"], list):
        raise PluginValidationError(
            "run_query result field 'retrieved_docs' must be a list."
        )
    if not isinstance(result["citations"], list):
        raise PluginValidationError("run_query result field 'citations' must be a list.")
    if not isinstance(result["metadata"], dict):
        raise PluginValidationError(
            "run_query result field 'metadata' must be a dictionary."
        )

    return result
