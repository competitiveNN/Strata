#!/usr/bin/env python3
"""Server log analyzer: detects errors, warnings, and device loss in Strata logs."""
import re
import sys
from pathlib import Path
from collections import Counter

ERROR_PATTERNS = [
    (r"UR_RESULT_ERROR_DEVICE_LOST", "CRITICAL", "Level Zero device loss detected"),
    (r"DEVICE_LOST", "CRITICAL", "Device lost error"),
    (r"Traceback", "ERROR", "Python traceback detected"),
    (r"ERROR", "ERROR", "Generic error"),
    (r"CRITICAL", "CRITICAL", "Critical error"),
    (r"segfault|SIGSEGV", "CRITICAL", "Segmentation fault"),
    (r"out of memory|OOM", "ERROR", "Out of memory"),
    (r"timeout|Timeout", "WARNING", "Timeout detected"),
    (r"WARNING", "WARNING", "Generic warning"),
]

def analyze_log(path: Path) -> dict:
    if not path.exists():
        return {"error": f"Log file not found: {path}"}

    lines = path.read_text().splitlines()
    findings = []
    counts = Counter()

    for i, line in enumerate(lines, 1):
        for pattern, level, desc in ERROR_PATTERNS:
            if re.search(pattern, line, re.IGNORECASE):
                findings.append({"line": i, "level": level, "description": desc, "text": line[:200]})
                counts[level] += 1
                break  # only match first pattern per line

    return {
        "file": str(path),
        "total_lines": len(lines),
        "findings_count": len(findings),
        "level_counts": dict(counts),
        "findings": findings[:50],  # cap at 50
        "has_critical": counts.get("CRITICAL", 0) > 0,
        "has_errors": counts.get("ERROR", 0) > 0,
    }

def main():
    if len(sys.argv) < 2:
        print("Usage: log_analyzer.py <log_file>")
        sys.exit(1)

    path = Path(sys.argv[1])
    result = analyze_log(path)
    print(json.dumps(result, indent=2) if False else None)

    import json
    print(json.dumps(result, indent=2))

    if result.get("has_critical"):
        print("\n[analyzer] CRITICAL issues found! Review immediately.")
        sys.exit(2)
    if result.get("has_errors"):
        print("\n[analyzer] Errors found. Review recommended.")
        sys.exit(1)
    print("\n[analyzer] No critical issues or errors found.")

if __name__ == "__main__":
    main()
