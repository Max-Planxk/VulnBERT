"""Static analysis and heuristic security engine for VulnBERT."""

from security.static_analysis.engine import StaticAnalysisEngine, default_static_engine
from security.static_analysis.entropy import (
    EntropyCandidate,
    EntropyScanner,
    calculate_shannon_entropy,
    classify_charset,
    mask_secret,
)
from security.static_analysis.models import (
    FindingType,
    StaticFinding,
    StaticScanResult,
)
from security.static_analysis.rules import RegexRule, RuleMatcher, STATIC_RULES
from security.static_analysis.sanitizers import (
    SanitizerCategory,
    SanitizerDefinition,
    SanitizerRegistry,
    default_sanitizer_registry,
)

__all__ = [
    "StaticAnalysisEngine",
    "default_static_engine",
    "EntropyScanner",
    "EntropyCandidate",
    "calculate_shannon_entropy",
    "classify_charset",
    "mask_secret",
    "FindingType",
    "StaticFinding",
    "StaticScanResult",
    "RegexRule",
    "RuleMatcher",
    "STATIC_RULES",
    "SanitizerCategory",
    "SanitizerDefinition",
    "SanitizerRegistry",
    "default_sanitizer_registry",
]
