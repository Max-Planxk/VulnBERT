"""Common Weakness Enumeration (CWE) package for VulnBERT.

Provides structured MITRE CWE metadata, vulnerability classifications, and registry lookup services.
"""

from security.cwe.models import CWEMetadata, SeverityLevel, VulnerabilityCategory
from security.cwe.registry import (
    CWE_REGISTRY,
    CWERegistry,
    get_cwe_metadata,
)

__all__ = [
    "CWEMetadata",
    "CWERegistry",
    "CWE_REGISTRY",
    "SeverityLevel",
    "VulnerabilityCategory",
    "get_cwe_metadata",
]
