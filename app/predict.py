"""Command-line interface (CLI) for VulnBERT vulnerability inference and static scanning.

Usage examples:
    python -m app.predict --model codebert --code "import os\nos.system(cmd)"
    python -m app.predict --static --code "import os\nos.system(user_input)"
    python -m app.predict --model structural_rf --file sample.py
    python -m app.predict --model all --code "def safe_func(): return True"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.services.inference import inference_service
from app.services.model_loader import model_registry
from security.static_analysis.engine import default_static_engine


def run_cli() -> None:
    """Execute CLI vulnerability prediction or static scanning."""
    parser = argparse.ArgumentParser(
        description="VulnBERT Local Inference CLI — Static Vulnerability Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--model",
        type=str,
        default="codebert",
        choices=["codebert", "structural_rf", "tfidf_svm", "all"],
        help="Model backend to use for prediction (default: codebert)",
    )

    parser.add_argument(
        "--static",
        action="store_true",
        help="Execute deterministic static analysis & heuristic scanner (AST taint, entropy, rules)",
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--code",
        type=str,
        help="Raw Python code snippet to analyze (as a string)",
    )
    group.add_argument(
        "--file",
        type=str,
        help="Path to Python file to read and analyze (read as text, never executed)",
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Output raw JSON format only",
    )

    args = parser.parse_args()

    # Extract source code as text
    if args.code:
        code_text = args.code
    else:
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"Error: File not found: {file_path}", file=sys.stderr)
            sys.exit(1)
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                code_text = f.read()
        except Exception as e:
            print(f"Error reading file '{file_path}': {e}", file=sys.stderr)
            sys.exit(1)

    if not code_text.strip():
        print("Error: Input code is empty.", file=sys.stderr)
        sys.exit(1)

    # Branch 1: Static Analysis Scan Mode
    if args.static:
        scan_result = default_static_engine.scan(code_text)
        output = scan_result.model_dump()

        if args.json:
            print(json.dumps(output, indent=2))
        else:
            print("\n=======================================================")
            print("  VulnBERT Static Analysis & Heuristic Scan Report")
            print("=======================================================")
            verdict = "VULNERABLE" if scan_result.is_vulnerable else "SAFE"
            print(f"Verdict:         {verdict}")
            print(f"Total Findings:  {scan_result.total_findings}")
            print(f"Scanned Lines:   {scan_result.scanned_lines}")
            print(f"Scan Duration:   {scan_result.scan_duration_ms} ms")
            print(f"Syntax Valid:    {scan_result.syntax_valid}")
            print(f"Summary:         {scan_result.summary}")

            if scan_result.findings:
                print("\nDetailed Findings:")
                print("-------------------------------------------------------")
                for idx, f in enumerate(scan_result.findings, start=1):
                    sev_str = f.severity.value.upper() if hasattr(f.severity, "value") else str(f.severity).upper()
                    print(f"[{idx}] {f.cwe_id} - {f.cwe_name}")
                    print(f"    Line {f.line_number} | Severity: {sev_str} | Confidence: {f.confidence}")
                    print(f"    Snippet:     {f.snippet}")
                    print(f"    Description: {f.description}")
                    print(f"    Remediation: {f.remediation}")
                    print()
            print("=======================================================\n")
        return

    # Branch 2: Machine Learning Inference Mode
    model_registry.load_models()

    try:
        if args.model == "all":
            result = inference_service.predict_all(code_text)
            output = result.model_dump()
        else:
            result = inference_service.predict(code_text, args.model)
            output = result.model_dump()

        if args.json:
            print(json.dumps(output, indent=2))
        else:
            print("\n=======================================================")
            print("  VulnBERT Static Vulnerability Prediction")
            print("=======================================================")
            if args.model == "all":
                for m_name, pred in output.get("predictions", {}).items():
                    print(f"\nModel: {m_name}")
                    print(f"  Classification: {pred['label']} (Label ID: {pred['label_id']})")
                    print(f"  Score:          {pred['score']} ({pred['score_type']})")
                    print(f"  Risk Level:     {pred['risk_level'].upper()}")
                    print(f"  Latency:        {pred['latency_ms']} ms")
                print(f"\nTotal Latency:    {output.get('total_latency_ms')} ms")
            else:
                print(f"Model:          {output['model']}")
                print(f"Classification: {output['label']} (Label ID: {output['label_id']})")
                print(f"Score:          {output['score']} ({output['score_type']})")
                print(f"Risk Level:     {output['risk_level'].upper()}")
                print(f"Latency:        {output['latency_ms']} ms")
            print("=======================================================\n")

    except Exception as e:
        print(f"Inference Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    run_cli()
