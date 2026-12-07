"""Local ToyRAG-Demo dataset preparation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from textrag_lab.datasets.status import processed_paths_for_mode, update_dataset_status
from textrag_lab.datasets.validity import (
    DEFAULT_RANDOM_SEED,
    apply_dataset_metadata,
    dataset_validity_metadata,
    metadata_for_status,
)


DATASET_ID = "toyrag_demo"


CORPUS = [
    {"id": "doc_001", "title": "Solar Panels", "text": "Solar panels convert sunlight into electricity using photovoltaic cells."},
    {"id": "doc_002", "title": "Wind Turbines", "text": "Wind turbines generate electricity when moving air turns their blades."},
    {"id": "doc_003", "title": "Hydropower", "text": "Hydropower plants use flowing or falling water to spin turbines."},
    {"id": "doc_004", "title": "Battery Storage", "text": "Battery storage systems save electricity for later use when demand rises."},
    {"id": "doc_005", "title": "Electric Cars", "text": "Electric cars use rechargeable batteries to power electric motors."},
    {"id": "doc_006", "title": "Public Transit", "text": "Public transit can reduce traffic congestion and lower per-person emissions."},
    {"id": "doc_007", "title": "Urban Trees", "text": "Urban trees provide shade, cool streets, and help absorb carbon dioxide."},
    {"id": "doc_008", "title": "Composting", "text": "Composting turns food scraps and yard waste into nutrient-rich soil material."},
    {"id": "doc_009", "title": "Recycling Aluminum", "text": "Recycling aluminum saves energy compared with producing new aluminum."},
    {"id": "doc_010", "title": "Water Conservation", "text": "Low-flow fixtures and leak repairs help households conserve water."},
    {"id": "doc_011", "title": "Smart Thermostats", "text": "Smart thermostats can reduce energy use by adjusting heating and cooling."},
    {"id": "doc_012", "title": "LED Lighting", "text": "LED bulbs use less electricity and last longer than incandescent bulbs."},
    {"id": "doc_013", "title": "Green Roofs", "text": "Green roofs use vegetation to manage stormwater and insulate buildings."},
    {"id": "doc_014", "title": "Heat Pumps", "text": "Heat pumps move heat rather than creating it directly from fuel combustion."},
    {"id": "doc_015", "title": "Bicycle Lanes", "text": "Protected bicycle lanes make cycling safer and encourage short car-free trips."},
    {"id": "doc_016", "title": "Air Quality Sensors", "text": "Air quality sensors measure pollutants such as particulate matter and ozone."},
    {"id": "doc_017", "title": "Rain Gardens", "text": "Rain gardens capture runoff and let water soak slowly into the ground."},
    {"id": "doc_018", "title": "Efficient Appliances", "text": "Efficient appliances provide the same service while using less electricity."},
    {"id": "doc_019", "title": "Community Solar", "text": "Community solar lets multiple customers share electricity from one solar array."},
    {"id": "doc_020", "title": "Food Miles", "text": "Food miles describe the distance food travels from production to consumers."},
]


QUERIES = [
    {"id": "q_001", "question": "How do solar panels make electricity?", "reference_answer": "They convert sunlight into electricity with photovoltaic cells."},
    {"id": "q_002", "question": "What causes a wind turbine to generate power?", "reference_answer": "Moving air turns the turbine blades to generate electricity."},
    {"id": "q_003", "question": "Why are batteries useful for the electric grid?", "reference_answer": "They store electricity for later use when demand increases."},
    {"id": "q_004", "question": "How can public transit help cities?", "reference_answer": "It can reduce traffic congestion and per-person emissions."},
    {"id": "q_005", "question": "What environmental benefits do urban trees provide?", "reference_answer": "They provide shade, cool streets, and absorb carbon dioxide."},
    {"id": "q_006", "question": "What does composting produce?", "reference_answer": "It produces nutrient-rich soil material from organic waste."},
    {"id": "q_007", "question": "Why recycle aluminum?", "reference_answer": "Recycling aluminum saves energy compared with making new aluminum."},
    {"id": "q_008", "question": "How do smart thermostats save energy?", "reference_answer": "They adjust heating and cooling to reduce energy use."},
    {"id": "q_009", "question": "What are green roofs used for?", "reference_answer": "They manage stormwater and help insulate buildings."},
    {"id": "q_010", "question": "What do air quality sensors measure?", "reference_answer": "They measure pollutants such as particulate matter and ozone."},
]


QRELS = [
    ("q_001", "doc_001", 1),
    ("q_001", "doc_019", 1),
    ("q_002", "doc_002", 1),
    ("q_003", "doc_004", 1),
    ("q_004", "doc_006", 1),
    ("q_005", "doc_007", 1),
    ("q_006", "doc_008", 1),
    ("q_007", "doc_009", 1),
    ("q_008", "doc_011", 1),
    ("q_009", "doc_013", 1),
    ("q_010", "doc_016", 1),
]


def prepare_toyrag_demo(datasets_dir: Path, sample_size: int | None = None, mode: str | None = None) -> dict[str, Path]:
    """Create the local ToyRAG-Demo processed files and mark it prepared."""
    profile_mode = mode or "demo"
    paths = get_toyrag_demo_paths(datasets_dir, profile_mode)
    paths["corpus"].parent.mkdir(parents=True, exist_ok=True)

    query_limit = len(QUERIES) if sample_size is None else max(0, min(int(sample_size), len(QUERIES)))
    selected_queries = QUERIES[:query_limit]
    selected_query_ids = {str(query["id"]) for query in selected_queries}
    selected_qrels = [row for row in QRELS if row[0] in selected_query_ids]
    selected_doc_ids = {doc_id for _, doc_id, _ in selected_qrels}
    selected_corpus = [doc for doc in CORPUS if str(doc["id"]) in selected_doc_ids]
    validity = toyrag_validity_metadata()

    write_jsonl(paths["corpus"], apply_dataset_metadata(selected_corpus, validity))
    write_jsonl(paths["queries"], apply_dataset_metadata(selected_queries, validity))
    write_qrels(paths["qrels"], selected_qrels)

    update_dataset_status(
        datasets_dir,
        DATASET_ID,
        mode=profile_mode,
        downloaded=True,
        processed=True,
        sample_size=len(selected_queries),
        corpus_rows=len(selected_corpus),
        query_rows=len(selected_queries),
        qrels_rows=len(selected_qrels),
        dataset_validity=metadata_for_status(validity),
    )

    return paths


def toyrag_validity_metadata() -> dict[str, object]:
    return dataset_validity_metadata(
        evaluation_split="demo",
        corpus_type="synthetic",
        source_dataset="TextRAG-Lab built-in ToyRAG-Demo",
        source_revision="",
        sampling_method="deterministic_static_demo_rows",
        random_seed=DEFAULT_RANDOM_SEED,
        leakage_status="handwritten_demo_documents_without_reference_answer_fields",
        publication_valid=False,
        benchmark_limitations=[
            "ToyRAG-Demo is a synthetic teaching dataset and not a publication benchmark.",
        ],
    )


def get_toyrag_demo_paths(datasets_dir: Path, mode: str | None = None) -> dict[str, Path]:
    """Return expected ToyRAG-Demo processed file paths."""
    return processed_paths_for_mode(datasets_dir, DATASET_ID, mode or "demo")


def load_jsonl(path: Path) -> list[dict[str, str]]:
    """Load a JSONL file for small preview tables."""
    if not path.exists():
        return []

    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))

    return rows


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    """Write dictionaries to JSONL."""
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=True))
            file.write("\n")


def write_qrels(path: Path, rows: list[tuple[str, str, int]]) -> None:
    """Write qrels as a tab-separated file."""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(["query_id", "doc_id", "relevance"])
        writer.writerows(rows)
