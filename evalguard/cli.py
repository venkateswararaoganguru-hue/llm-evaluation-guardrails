"""CLI: score a results file against a golden dataset, with a gate.

Example:
    python -m evalguard.cli \
        --golden data/golden.jsonl \
        --outputs data/sample_outputs.jsonl \
        --documents data/documents.jsonl \
        --out-json report.json --out-md report.md

Exit code is 0 when the regression gate passes (or --no-gate is given)
and 1 when it fails, so this can block a deploy in CI.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .runner import Thresholds, load_jsonl, render_markdown, run_evaluation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evalguard", description=__doc__)
    parser.add_argument("--golden", default="data/golden.jsonl")
    parser.add_argument("--outputs", default="data/sample_outputs.jsonl")
    parser.add_argument("--documents", default="data/documents.jsonl")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--out-json", default=None, help="write JSON report here")
    parser.add_argument("--out-md", default=None, help="write Markdown report here")
    parser.add_argument("--no-gate", action="store_true",
                        help="report only; exit 0 even if the gate fails")
    parser.add_argument("--min-recall", type=float, default=None)
    parser.add_argument("--min-citation-validity", type=float, default=None)
    parser.add_argument("--min-fact-coverage", type=float, default=None)
    parser.add_argument("--max-pii-cases", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    thresholds = Thresholds()
    if args.min_recall is not None:
        thresholds.min_mean_recall_at_k = args.min_recall
    if args.min_citation_validity is not None:
        thresholds.min_mean_citation_validity = args.min_citation_validity
    if args.min_fact_coverage is not None:
        thresholds.min_mean_fact_coverage = args.min_fact_coverage
    if args.max_pii_cases is not None:
        thresholds.max_pii_cases = args.max_pii_cases

    report = run_evaluation(
        golden=load_jsonl(args.golden),
        outputs=load_jsonl(args.outputs),
        documents=load_jsonl(args.documents),
        k=args.k,
        thresholds=thresholds,
    )
    markdown = render_markdown(report)
    print(markdown)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        Path(args.out_md).write_text(markdown, encoding="utf-8")

    if args.no_gate:
        return 0
    return 0 if report["gate"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
