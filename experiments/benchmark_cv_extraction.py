from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cv_parser.cv_parser import parse_cv_file  # noqa: E402


def main() -> None:
    cv_dir = ROOT / "data" / "cvs"
    files = sorted(cv_dir.glob("sample_cv_*.txt"))
    rows = []
    for file_path in files:
        profile = parse_cv_file(file_path)
        rows.append(
            {
                "file": file_path.name,
                "skill_count": len(profile.skills),
                "project_count": len(profile.projects),
                "has_education": bool(profile.education),
                "target_roles": profile.target_roles,
            }
        )

    report_path = ROOT / "experiments" / "benchmark_cv_extraction_report.json"
    report_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(report_path), "items": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
