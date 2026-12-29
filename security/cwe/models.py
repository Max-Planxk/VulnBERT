"""Domain models and enumerations for the Common Weakness Enumeration (CWE) registry.

This module defines structured, immutable representations of vulnerability categories,
baseline severity ratings, and CWE metadata according to the MITRE CWE specification.

Architectural Note on Severity & Confidence:
- `baseline_severity` represents the intrinsic, domain-standard severity of a flaw class
  in typical threat models (distinct from CVSS metrics or contextual environmental metrics).
- This is explicitly separated from:
  1. `model_confidence`: Probabilistic softmax output from deep learning inference [0.0, 1.0].
  2. `risk_score`: Calibrated fusion score calculated by the Risk Fusion Engine.
  3. `security_severity`: Contextual evaluation combining presence of exploitable sinks with confidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Tuple


class VulnerabilityCategory(str, Enum):
    """Enumeration of core software vulnerability categories targeted by VulnBERT."""

    SQL_INJECTION = "SQL_INJECTION"
    CROSS_SITE_SCRIPTING = "CROSS_SITE_SCRIPTING"
    COMMAND_INJECTION = "COMMAND_INJECTION"
    PATH_TRAVERSAL = "PATH_TRAVERSAL"
    HARDCODED_CREDENTIALS = "HARDCODED_CREDENTIALS"

    def __str__(self) -> str:
        return self.value


class SeverityLevel(str, Enum):
    """Baseline severity level representing intrinsic impact of a vulnerability category.

    Note: This is an internal categorical classification, not a formal CVSS score.
    """

    INFORMATIONAL = "INFORMATIONAL"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class CWEMetadata:
    """Immutable data record encapsulating MITRE CWE specification and detection attributes.

    Attributes:
        cwe_id: Standard MITRE identifier (e.g., 'CWE-89').
        name: Formal weakness name from MITRE taxonomy.
        description: Concise technical definition of the weakness mechanism.
        category: Associated VulnBERT vulnerability category.
        baseline_severity: Standardized intrinsic severity rating.
        common_sources: Typical program entry points introducing untrusted data.
        common_sinks: Dangerous execution sinks where unneutralized data triggers flaws.
        mitigations: Concrete, defensible engineering remediation strategies.
        detection_notes: Key detection challenges for ML, AST, and static analysis.
    """

    cwe_id: str
    name: str
    description: str
    category: VulnerabilityCategory
    baseline_severity: SeverityLevel
    common_sources: Tuple[str, ...]
    common_sinks: Tuple[str, ...]
    mitigations: Tuple[str, ...]
    detection_notes: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize metadata to a dictionary for API payloads or database storage."""
        return {
            "cwe_id": self.cwe_id,
            "name": self.name,
            "description": self.description,
            "category": self.category.value,
            "baseline_severity": self.baseline_severity.value,
            "common_sources": list(self.common_sources),
            "common_sinks": list(self.common_sinks),
            "mitigations": list(self.mitigations),
            "detection_notes": self.detection_notes,
        }
