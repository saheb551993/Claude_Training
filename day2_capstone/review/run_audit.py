"""CLI: python -m review.run_audit [--json] [--fail-on LEVEL]   (LEVEL = that severity or worse; default high)

Static audit of the project against the skills' rules. Exit code 1 if blocking findings exist.
"""
from __future__ import annotations

import argparse
import json
import sys

from review.rules_engine import SEVERITY_ORDER, at_or_above, load_rules, project_root, scan_project


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--fail-on", default="high", choices=sorted(SEVERITY_ORDER, key=SEVERITY_ORDER.get))
    args = ap.parse_args(argv)
    root = project_root()
    rs = load_rules(root)
    findings = scan_project(root, rs)
    bad = at_or_above(findings, args.fail_on)
    if args.json:
        print(json.dumps({"rules": len(rs.rules), "findings": [f.as_dict() for f in findings]}, indent=2))
    else:
        print(f"rules loaded: {len(rs.rules)}   findings: {len(findings)}   failing(>= {args.fail_on}): {len(bad)}")
        for f in findings:
            print(f"  [{f.severity:8}] {f.rule_id:8} {f.path}:{f.line}  {f.message}")
        print("RESULT:", "FAIL" if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
