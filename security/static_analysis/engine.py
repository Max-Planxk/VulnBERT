"""Unified Static Analysis & Heuristic Engine for VulnBERT.

Orchestrates:
1. Intra-procedural AST Taint Analysis (security.ast.taint)
2. Shannon Entropy Credential & Secret Scanner (security.static_analysis.entropy)
3. Heuristic Regex Rule Matcher (security.static_analysis.rules)
4. Sanitizer & Defense Verification (security.static_analysis.sanitizers)

Provides finding deduplication, multi-engine correlation, syntax-error resilience,
and structured report aggregation.
"""

from __future__ import annotations

import ast
import time
from typing import Dict, List, Optional, Set

from security.ast.taint import ASTTaintTracker
from security.cwe.models import SeverityLevel
from security.static_analysis.entropy import EntropyScanner
from security.static_analysis.models import StaticFinding, StaticScanResult
from security.static_analysis.rules import RuleMatcher
from security.static_analysis.sanitizers import SanitizerRegistry, default_sanitizer_registry


class StaticAnalysisEngine:
    """Master static analysis orchestrator executing multi-engine vulnerability scanning."""

    def __init__(
        self,
        sanitizer_registry: SanitizerRegistry = default_sanitizer_registry,
        entropy_scanner: Optional[EntropyScanner] = None,
        rule_matcher: Optional[RuleMatcher] = None,
        taint_tracker: Optional[ASTTaintTracker] = None,
    ) -> None:
        self.sanitizers = sanitizer_registry
        self.entropy_scanner = entropy_scanner or EntropyScanner()
        self.rule_matcher = rule_matcher or RuleMatcher()
        self.taint_tracker = taint_tracker or ASTTaintTracker(sanitizer_registry=self.sanitizers)

    def scan(self, code: str, filename: Optional[str] = None) -> StaticScanResult:
        """Execute comprehensive static analysis across submitted Python source code.

        The code is parsed as data; it is NEVER executed.
        """
        start_time = time.perf_counter()

        stripped_code = code.strip()
        if not stripped_code:
            return StaticScanResult(
                is_vulnerable=False,
                total_findings=0,
                findings=[],
                cwe_counts={},
                severity_counts={},
                scanned_lines=0,
                scan_duration_ms=0.0,
                syntax_valid=True,
                summary="Empty source code provided. No security findings.",
            )

        lines = code.splitlines()
        scanned_lines = len(lines)

        # Step 1: Syntax Validation
        syntax_valid = True
        try:
            ast.parse(code)
        except SyntaxError:
            syntax_valid = False

        all_findings: List[StaticFinding] = []

        # Step 2: AST Taint Tracking (executed if syntax is valid)
        if syntax_valid:
            taint_findings = self.taint_tracker.scan(code)
            all_findings.extend(taint_findings)

        # Step 3: Shannon Entropy & Credential Scanning
        entropy_findings = self.entropy_scanner.scan(code)
        all_findings.extend(entropy_findings)

        # Step 4: Deterministic Regex & Pattern Rule Matching
        rule_findings = self.rule_matcher.scan(code)
        all_findings.extend(rule_findings)

        # Step 5: Correlation and Deduplication
        deduped_findings = self._correlate_and_deduplicate(all_findings)

        # Sort findings by line number, then descending severity
        severity_rank = {
            SeverityLevel.CRITICAL: 4,
            SeverityLevel.HIGH: 3,
            SeverityLevel.MEDIUM: 2,
            SeverityLevel.LOW: 1,
        }
        sorted_findings = sorted(
            deduped_findings,
            key=lambda f: (f.line_number, -severity_rank.get(f.severity, 0), -f.confidence),
        )

        # Step 6: Compute Metrics & Aggregate Summaries
        cwe_counts: Dict[str, int] = {}
        severity_counts: Dict[str, int] = {}

        for f in sorted_findings:
            cwe_counts[f.cwe_id] = cwe_counts.get(f.cwe_id, 0) + 1
            severity_counts[f.severity.value] = severity_counts.get(f.severity.value, 0) + 1

        # is_vulnerable policy: True if any CRITICAL or HIGH finding detected,
        # or if medium findings have confidence >= 0.85
        is_vulnerable = any(
            f.severity in (SeverityLevel.CRITICAL, SeverityLevel.HIGH)
            or (f.severity == SeverityLevel.MEDIUM and f.confidence >= 0.85)
            for f in sorted_findings
        )

        scan_duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        summary = self._generate_summary(
            total_findings=len(sorted_findings),
            is_vulnerable=is_vulnerable,
            cwe_counts=cwe_counts,
            severity_counts=severity_counts,
            syntax_valid=syntax_valid,
        )

        return StaticScanResult(
            is_vulnerable=is_vulnerable,
            total_findings=len(sorted_findings),
            findings=sorted_findings,
            cwe_counts=cwe_counts,
            severity_counts=severity_counts,
            scanned_lines=scanned_lines,
            scan_duration_ms=scan_duration_ms,
            syntax_valid=syntax_valid,
            summary=summary,
        )

    def _correlate_and_deduplicate(self, findings: List[StaticFinding]) -> List[StaticFinding]:
        """Merge findings sharing the same line number and CWE identifier."""
        # Key: (line_number, cwe_id) -> Primary StaticFinding
        merged_map: Dict[tuple[int, str], StaticFinding] = {}

        for finding in findings:
            key = (finding.line_number, finding.cwe_id)
            if key not in merged_map:
                merged_map[key] = finding
            else:
                existing = merged_map[key]
                # Compare and merge
                higher_confidence = max(existing.confidence, finding.confidence)
                # Keep more specific AST taint description if available
                preferred = existing if "TAINT" in existing.rule_id else finding
                preferred.confidence = higher_confidence

                # Record multi-engine verification in metadata
                preferred.metadata["multi_engine_verified"] = True
                preferred.metadata["correlated_rules"] = list(
                    set(
                        existing.metadata.get("correlated_rules", [existing.rule_id])
                        + [finding.rule_id]
                    )
                )
                merged_map[key] = preferred

        return list(merged_map.values())

    def _generate_summary(
        self,
        total_findings: int,
        is_vulnerable: bool,
        cwe_counts: Dict[str, int],
        severity_counts: Dict[str, int],
        syntax_valid: bool,
    ) -> str:
        """Construct human-readable scan summary."""
        if total_findings == 0:
            if not syntax_valid:
                return "Syntax validation warning: Code could not be fully parsed into AST. No static pattern matches found."
            return "Static analysis completed: Zero security vulnerabilities identified. Code appears SAFE."

        severity_breakdown = ", ".join(f"{count} {sev}" for sev, count in severity_counts.items())
        cwe_breakdown = ", ".join(f"{cwe} ({count})" for cwe, count in cwe_counts.items())

        verdict = "VULNERABLE" if is_vulnerable else "CAUTION (Low/Informational Findings)"
        return (
            f"Static Analysis Verdict: {verdict}. Identified {total_findings} security finding(s) "
            f"[{severity_breakdown}] across: {cwe_breakdown}."
        )


# Global default instance
default_static_engine = StaticAnalysisEngine()
