"""Data models and schemas for static analysis findings, rules, and scan results.

Provides strongly-typed definitions for:
- StaticFinding: An individual finding produced by AST taint analysis, entropy scanner, or rule matcher.
- FindingType: The provenance/mechanism of the finding.
- StaticScanResult: Complete aggregated result of a static scan over a code snippet.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from security.cwe.models import SeverityLevel


class FindingType(str, Enum):
    """Categorical origin of a static finding."""

    PATTERN_MATCH = "PATTERN_MATCH"
    HIGH_ENTROPY_SECRET = "HIGH_ENTROPY_SECRET"
    TAINT_SINK_FLOW = "TAINT_SINK_FLOW"
    UNSANITIZED_PARAMETER = "UNSANITIZED_PARAMETER"
    DANGEROUS_API = "DANGEROUS_API"
    DANGEROUS_CONFIG = "DANGEROUS_CONFIG"


class StaticFinding(BaseModel):
    """Structured representation of a static security finding."""

    finding_id: str = Field(
        ...,
        description="Unique deterministic or random finding identifier.",
    )
    cwe_id: str = Field(
        ...,
        description="Associated MITRE CWE identifier (e.g., 'CWE-89', 'CWE-78', 'CWE-798').",
    )
    cwe_name: str = Field(
        ...,
        description="Canonical descriptive name of the CWE.",
    )
    severity: SeverityLevel = Field(
        ...,
        description="Baseline or context-adjusted severity level (LOW, MEDIUM, HIGH, CRITICAL).",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score for this finding between 0.0 (unlikely) and 1.0 (certain).",
    )
    finding_type: FindingType = Field(
        ...,
        description="Detection mechanism that flagged this issue.",
    )
    rule_id: str = Field(
        ...,
        description="Identifier of the specific heuristic rule or taint sink pattern.",
    )
    line_number: int = Field(
        ...,
        ge=1,
        description="1-indexed source code line number where the finding occurs.",
    )
    end_line_number: Optional[int] = Field(
        default=None,
        ge=1,
        description="Ending line number for multi-line findings.",
    )
    snippet: str = Field(
        ...,
        description="Source code line or sanitized token snippet illustrating the finding.",
    )
    description: str = Field(
        ...,
        description="Detailed explanation of the security risk and why it was flagged.",
    )
    remediation: str = Field(
        ...,
        description="Concrete, actionable guidance on mitigating this vulnerability.",
    )
    source_variable: Optional[str] = Field(
        default=None,
        description="Tainted variable or source origin identifier if identified by dataflow.",
    )
    sink_call: Optional[str] = Field(
        default=None,
        description="Dangerous target function or method call sink (e.g., 'cursor.execute', 'subprocess.run').",
    )
    sanitizer_applied: Optional[str] = Field(
        default=None,
        description="Sanitizer or validator checked (if partially applied or missing).",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary additional context (e.g., entropy value, character set, AST node type).",
    )


class StaticScanResult(BaseModel):
    """Aggregated report summarizing static analysis over source code."""

    is_vulnerable: bool = Field(
        ...,
        description="True if any high or critical findings were identified, or findings exceed threshold.",
    )
    total_findings: int = Field(
        ...,
        ge=0,
        description="Total number of discrete findings.",
    )
    findings: List[StaticFinding] = Field(
        default_factory=list,
        description="Complete list of static findings sorted by line number and severity.",
    )
    cwe_counts: Dict[str, int] = Field(
        default_factory=dict,
        description="Frequency count of findings broken down by CWE ID.",
    )
    severity_counts: Dict[str, int] = Field(
        default_factory=dict,
        description="Frequency count of findings broken down by severity level.",
    )
    scanned_lines: int = Field(
        ...,
        ge=0,
        description="Total lines of code scanned.",
    )
    scan_duration_ms: float = Field(
        ...,
        ge=0.0,
        description="Scan execution duration in milliseconds.",
    )
    syntax_valid: bool = Field(
        ...,
        description="Whether the analyzed code snippet passed Python AST syntax validation.",
    )
    summary: str = Field(
        ...,
        description="High-level human-readable summary of the static scan outcome.",
    )
