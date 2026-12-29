"""Canonical normalized sample schema for VulnBERT dataset engineering.

Decouples upstream dataset specifics from internal processing, feature extraction,
and model training.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from typing import Any, Dict, Optional


@dataclass
class NormalizedSample:
    """Canonical representation of a single code sample across all vulnerability datasets.

    Attributes:
        sample_id: Unique UUIDv4 identifier.
        dataset_source: Upstream source name (e.g., 'cvefixes', 'nist_sard').
        repository_id: Canonical repository identifier (e.g. 'owner/repo') for disjoint splitting.
        repository_url: Upstream source repository URL or None.
        commit_hash: Git commit hash or None.
        file_path: Relative file path within repository or None.
        function_name: Name of extracted function or None.
        language: Programming language identifier ('python').
        code: Normalized function source code.
        code_hash_sha256: Cryptographic SHA-256 hash of normalized code for deduplication.
        is_vulnerable: Ground truth binary label (True = Vulnerable, False = Safe).
        vulnerability_category: Category string matching VulnerabilityCategory or 'SAFE' / 'OTHER'.
        cwe_id: Normalized MITRE CWE ID (e.g., 'CWE-89') or None.
        cve_id: Associated NVD CVE identifier (e.g., 'CVE-2021-1234') or None.
        source_type: Category of source ('real_world_cve', 'synthetic_control', 'manual_audit').
        paired_sample_id: ID of paired pre/post patch sample to enforce atomic co-splitting.
        split: Assigned partition ('train', 'validation', 'test', 'synthetic_control', or None).
    """

    sample_id: str
    dataset_source: str
    repository_id: Optional[str]
    repository_url: Optional[str]
    commit_hash: Optional[str]
    file_path: Optional[str]
    function_name: Optional[str]
    language: str
    code: str
    code_hash_sha256: str
    is_vulnerable: bool
    vulnerability_category: str
    cwe_id: Optional[str] = None
    cve_id: Optional[str] = None
    source_type: str = "real_world_cve"
    paired_sample_id: Optional[str] = None
    split: Optional[str] = None

    @staticmethod
    def compute_hash(code_str: str) -> str:
        """Compute standardized SHA-256 hash of code string after whitespace normalization."""
        # Standardize CRLF to LF and strip outer whitespace for hash stability
        normalized = "\n".join(line.rstrip() for line in code_str.strip().splitlines())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def validate(self) -> bool:
        """Validate sample integrity and invariants.

        Raises:
            ValueError: If required fields are missing, invalid, or hash does not match.
        """
        if not self.sample_id or not self.sample_id.strip():
            raise ValueError("sample_id must be non-empty.")
        if not self.code or not self.code.strip():
            raise ValueError("code must be non-empty.")
        if self.language.lower() != "python":
            raise ValueError(f"Unsupported language: {self.language}")
        if not isinstance(self.is_vulnerable, bool):
            raise ValueError("is_vulnerable must be a boolean.")
        expected_hash = self.compute_hash(self.code)
        if self.code_hash_sha256 != expected_hash:
            raise ValueError(
                f"code_hash_sha256 mismatch for sample {self.sample_id}. "
                f"Expected {expected_hash}, got {self.code_hash_sha256}"
            )
        return True

    def to_dict(self) -> Dict[str, Any]:
        """Convert sample to standard dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> NormalizedSample:
        """Create sample instance from dictionary."""
        return cls(**data)
