from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

EXPECTED = {
    "pipeline_scripts": 7,
    "main_figure_files": 4,
    "supplementary_figure_files": 10,
    "main_source_files": 2,
    "supplementary_source_files": 5,
}

FORBIDDEN_CSV_FIELDS = {
    "id",
    "unique_id",
    "householdid",
    "communityid",
    "participant_id",
    "person_id",
    "address",
    "latitude",
    "longitude",
}

ABSOLUTE_PATH_PATTERNS = [
    re.compile(r"[A-Za-z]:\\Users\\", re.IGNORECASE),
    re.compile(r"[A-Za-z]:\\5\."),
    re.compile(r"/home/[^/]+/"),
]


def count_files(path: str, patterns: tuple[str, ...]) -> int:
    folder = ROOT / path
    return sum(1 for pattern in patterns for _ in folder.glob(pattern))


def csv_headers() -> list[tuple[Path, set[str]]]:
    rows: list[tuple[Path, set[str]]] = []
    for path in ROOT.rglob("*.csv"):
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle), [])
        rows.append((path, {item.strip().lower() for item in header}))
    return rows


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def find_estimate(rows: list[dict[str, str]], label: str) -> float:
    for row in rows:
        searchable = " | ".join(str(value) for value in row.values())
        if label.lower() in searchable.lower():
            return float(row["estimate"])
    raise KeyError(label)


def main() -> int:
    counts = {
        "pipeline_scripts": count_files("pipeline", ("*.py",)) - 1,
        "main_figure_files": count_files("figures/main", ("*.png", "*.pdf")),
        "supplementary_figure_files": count_files("figures/supplementary", ("*.png", "*.pdf")),
        "main_source_files": count_files("source_data/main", ("*.csv",)),
        "supplementary_source_files": count_files("source_data/supplementary", ("*.csv",)),
    }
    errors = [f"{key}: expected {EXPECTED[key]}, found {value}" for key, value in counts.items() if value != EXPECTED[key]]

    privacy_findings = []
    for path, fields in csv_headers():
        forbidden = sorted(fields & FORBIDDEN_CSV_FIELDS)
        if forbidden:
            privacy_findings.append({"file": str(path.relative_to(ROOT)), "fields": forbidden})
    if privacy_findings:
        errors.append("Restricted-looking CSV fields were found")

    path_findings = []
    for path in list(ROOT.rglob("*.py")) + list(ROOT.rglob("*.md")) + list(ROOT.rglob("*.yml")) + list(ROOT.rglob("*.cff")):
        if ".git" in path.parts:
            continue
        if path == Path(__file__).resolve():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if any(pattern.search(text) for pattern in ABSOLUTE_PATH_PATTERNS):
            path_findings.append(str(path.relative_to(ROOT)))
    if path_findings:
        errors.append("Local absolute paths were found")

    primary = read_rows(ROOT / "outputs" / "analysis" / "restructured_model_results.csv")
    external = read_rows(ROOT / "outputs" / "derived" / "external_product_era5_model_results.csv")
    difference = read_rows(ROOT / "outputs" / "derived" / "chap_acag_coefficient_difference_inference.csv")
    benchmarks = {
        "china_high": find_estimate(primary, "Primary LPM"),
        "acag": find_estimate(external, "External ACAG product LPM"),
        "product_difference": float(difference[0]["difference"]),
    }
    targets = {"china_high": 0.0106, "acag": 0.0224, "product_difference": 0.0118}
    for key, target in targets.items():
        if abs(benchmarks[key] - target) > 5e-5:
            errors.append(f"{key}: expected approximately {target}, found {benchmarks[key]}")

    report = {
        "status": "PASS" if not errors else "FAIL",
        "counts": counts,
        "benchmarks": benchmarks,
        "privacy_findings": privacy_findings,
        "absolute_path_findings": path_findings,
        "errors": errors,
    }
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
