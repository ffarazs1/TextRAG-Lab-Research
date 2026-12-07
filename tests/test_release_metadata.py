from __future__ import annotations

from pathlib import Path

from scripts.validate_citation_cff import validate_citation


def test_citation_cff_validates_release_metadata() -> None:
    errors = validate_citation(Path("CITATION.cff"))

    assert errors == []


def test_citation_validator_rejects_mixed_person_and_entity_name(tmp_path: Path) -> None:
    citation = tmp_path / "CITATION.cff"
    citation.write_text(
        "\n".join(
            [
                "cff-version: 1.2.0",
                'message: "Please cite this software."',
                'title: "Fixture"',
                'version: "0.1.0"',
                'date-released: "2026-08-06"',
                'repository-code: "https://example.com/repo"',
                'license: "MIT"',
                "authors:",
                '  - name: "Fixture Entity"',
                '    given-names: "Fixture"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    errors = validate_citation(citation)

    assert any("mixes entity field 'name'" in error for error in errors)
