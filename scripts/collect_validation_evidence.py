#!/usr/bin/env python3
"""Summarize executed JUnit/coverage reports without inferring missing outcomes."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from textrag_lab.core.manifest import execution_identity, git_state, utc_now


def collect(directory: Path) -> dict:
    junit = ET.parse(directory / "tests.xml").getroot()
    cases = list(junit.iter("testcase"))
    counts = {"collected_test_cases": len(cases), "passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    files = {}
    for case in cases:
        outcome = "failed" if case.find("failure") is not None else "errors" if case.find("error") is not None else "skipped" if case.find("skipped") is not None else "passed"
        counts[outcome] += 1
        name = case.get("classname", "unknown").split(".")[0]
        files.setdefault(name, {k: 0 for k in ("passed", "failed", "errors", "skipped")})[outcome] += 1
    counts["executed_test_cases"] = counts["passed"] + counts["failed"] + counts["errors"]
    coverage = json.loads((directory / "coverage.json").read_text())
    pipcheck = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"], capture_output=True, text=True, check=True)
    (directory / "environment-freeze.txt").write_text(freeze.stdout)
    result = {"recorded_at": utc_now(), "test_counts": counts, "test_modules": files,
        "coverage_totals": coverage["totals"], "coverage_scope": "branch-aware coverage over src and scripts per .coveragerc; includes imports",
        "runtime": {"python": sys.version, "executable": sys.executable, "platform": platform.platform(), "machine": platform.machine()},
        "supported_runtime_tested": sys.version_info[:2] == (3, 12), "pip_check": {"exit_code": pipcheck.returncode, "stdout": pipcheck.stdout, "stderr": pipcheck.stderr},
        "execution": execution_identity(), "git": git_state(ROOT),
        "hosted_ci_status": "Collector does not query hosted CI. Consult the separately recorded workflow outcome and compare its complete source identity with this working tree.",
        "clean_python312_install": "Collector does not execute installation; see clean-installation.json when present",
        "installation_evidence": json.loads((directory / "clean-installation.json").read_text()) if (directory / "clean-installation.json").is_file() else None}
    (directory / "validation-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# Executed software validation", "", f"Recorded: {result['recorded_at']}", "",
        f"Python: {platform.python_version()} ({platform.machine()})", "", "| Test module | Passed | Failed | Errors | Skipped |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {name} | {c['passed']} | {c['failed']} | {c['errors']} | {c['skipped']} |" for name, c in sorted(files.items())]
    lines += ["", f"Totals: {counts}", "", f"Whole configured source branch-aware coverage: {coverage['totals']['percent_covered']:.2f}%.",
        "", "Coverage includes imports; it does not establish every mode or provider was tested.", "",
        result["hosted_ci_status"], "", result["clean_python312_install"]]
    (directory / "software-validation.md").write_text("\n".join(lines) + "\n")
    return result


def checksums(directory: Path) -> None:
    rows = []
    for p in sorted(directory.rglob("*")):
        if not p.is_file() or p.name == "SHA256SUMS" or p.name.startswith(".coverage") or "__pycache__" in p.parts:
            continue
        rows.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(directory).as_posix()}")
    (directory / "SHA256SUMS").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--checksums-only", action="store_true")
    args = parser.parse_args()
    if not args.checksums_only:
        print(json.dumps(collect(args.evidence_dir)["test_counts"]))
    checksums(args.evidence_dir)
