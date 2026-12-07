#!/usr/bin/env python3
"""Validate CITATION.cff release metadata for the CFF 1.2.0 shape used here."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import yaml


PERSON_FIELDS = {"given-names", "family-names", "name-particle", "name-suffix", "affiliation", "orcid"}
REQUIRED_TOP_LEVEL = {
    "cff-version",
    "message",
    "title",
    "authors",
    "version",
    "date-released",
    "repository-code",
    "license",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=Path("CITATION.cff"))
    args = parser.parse_args()

    errors = validate_citation(args.path)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"{args.path} is valid for TextRAG-Lab's CFF 1.2.0 release gate.")
    return 0


def validate_citation(path: Path) -> list[str]:
    if not path.exists():
        return [f"{path} does not exist"]
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        return [f"{path} is not valid YAML: {exc}"]
    if not isinstance(data, dict):
        return [f"{path} must contain a YAML mapping"]

    errors: list[str] = []
    missing = sorted(field for field in REQUIRED_TOP_LEVEL if not data.get(field))
    errors.extend(f"missing required top-level field: {field}" for field in missing)
    if data.get("cff-version") != "1.2.0":
        errors.append("cff-version must be 1.2.0")
    if data.get("type") and data.get("type") != "software":
        errors.append("top-level type must be software when present")
    if data.get("date-released") and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(data["date-released"])):
        errors.append("date-released must use YYYY-MM-DD")
    if data.get("doi"):
        errors.append("doi is present; do not add one until an archive service assigns it")

    errors.extend(validate_authors(data.get("authors"), "authors"))
    preferred = data.get("preferred-citation")
    if preferred is not None:
        if not isinstance(preferred, dict):
            errors.append("preferred-citation must be a mapping")
        else:
            if preferred.get("type") != "software":
                errors.append("preferred-citation.type must be software")
            if preferred.get("doi"):
                errors.append("preferred-citation.doi is present; do not invent a DOI")
            errors.extend(validate_authors(preferred.get("authors"), "preferred-citation.authors"))
    return errors


def validate_authors(authors: Any, field_name: str) -> list[str]:
    if not isinstance(authors, list) or not authors:
        return [f"{field_name} must be a non-empty list"]
    errors: list[str] = []
    for index, author in enumerate(authors):
        location = f"{field_name}[{index}]"
        if not isinstance(author, dict):
            errors.append(f"{location} must be a mapping")
            continue
        has_entity_name = bool(author.get("name"))
        has_person_fields = any(author.get(field) for field in PERSON_FIELDS)
        if has_entity_name and has_person_fields:
            errors.append(f"{location} mixes entity field 'name' with person-name fields")
        if not has_entity_name and not has_person_fields:
            errors.append(f"{location} must contain either entity 'name' or person-name fields")
        if author.get("orcid") and not re.fullmatch(r"https://orcid\.org/\d{4}-\d{4}-\d{4}-\d{3}[\dX]", str(author["orcid"])):
            errors.append(f"{location}.orcid must be a full ORCID URI")
    return errors


if __name__ == "__main__":
    raise SystemExit(main())
