"""Streamlit entrypoint for TextRAG-Lab."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from textrag_lab.core.registry import (  # noqa: E402
    RegistryError,
    get_registry_names,
    load_registries,
)
from textrag_lab import __version__  # noqa: E402
from textrag_lab.core.settings import SettingsError, load_user_settings  # noqa: E402
from textrag_lab.datasets.status import (  # noqa: E402
    DatasetStatusError,
    load_all_dataset_statuses,
)
from textrag_lab.ui.pages import (  # noqa: E402
    render_benchmark_library_page,
    render_comparison_page,
    render_custom_plugin_page,
    render_dataset_manager_page,
    render_leaderboard_page,
    render_results_page,
    render_run_experiment_page,
    render_settings_page,
    render_technique_library_page,
)


PAGES = (
    "Run Experiment",
    "Technique Library",
    "Benchmark Library",
    "Dataset Manager",
    "Results",
    "Leaderboard",
    "Comparison",
    "Custom Technique Upload",
    "Settings",
)


def render_sidebar() -> str:
    """Render top-level navigation."""
    st.sidebar.title("TextRAG-Lab")
    st.sidebar.caption(f"Version {__version__}")
    return st.sidebar.radio("Page", list(PAGES))


def main() -> None:
    """Run the Streamlit app."""
    st.set_page_config(page_title="TextRAG-Lab", layout="wide")

    try:
        registries = load_registries(PROJECT_ROOT / "registry")
        dataset_names = get_registry_names(registries["datasets"], "datasets")
        technique_names = get_registry_names(registries["techniques"], "techniques")
        benchmark_names = get_registry_names(registries["benchmarks"], "benchmarks")
        dataset_statuses = load_all_dataset_statuses(
            PROJECT_ROOT / "datasets",
            registries["datasets"].get("datasets", []),
        )
        settings = load_user_settings(PROJECT_ROOT)
    except (RegistryError, DatasetStatusError, SettingsError) as exc:
        st.error(str(exc))
        st.stop()

    page = render_sidebar()
    if page == "Run Experiment":
        render_run_experiment_page(
            PROJECT_ROOT,
            dataset_statuses,
            technique_names,
            benchmark_names,
            registries,
            settings,
        )
    elif page == "Technique Library":
        render_technique_library_page(registries)
    elif page == "Benchmark Library":
        render_benchmark_library_page(registries)
    elif page == "Dataset Manager":
        render_dataset_manager_page(PROJECT_ROOT, dataset_statuses, settings, registries)
    elif page == "Results":
        render_results_page(PROJECT_ROOT)
    elif page == "Leaderboard":
        render_leaderboard_page(PROJECT_ROOT)
    elif page == "Comparison":
        render_comparison_page(PROJECT_ROOT)
    elif page == "Custom Technique Upload":
        render_custom_plugin_page(PROJECT_ROOT)
    elif page == "Settings":
        render_settings_page(PROJECT_ROOT, settings, registries)


if __name__ == "__main__":
    main()
