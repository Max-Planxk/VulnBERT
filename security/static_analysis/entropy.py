"""Shannon entropy analysis and heuristic credential/secret scanner for VulnBERT.

Implements:
1. Pure Shannon entropy calculation over string literals:
   H(X) = - sum(P(x_i) * log2(P(x_i)))
2. Character set classification (hexadecimal, base64, alphanumeric, printable ascii).
3. Context-aware false positive suppression:
   - Filter out URLs, filesystem paths, standard UUIDs, format templates, and test dummy placeholders.
4. Semantic variable name affinity detection (e.g., 'api_key', 'jwt_secret', 'password').
5. Known credential signatures (AWS, GitHub, Slack, Stripe, JWT, PEM Private Keys).
6. Safe redaction/masking of detected secrets in finding snippets.
"""

from __future__ import annotations

import ast
import math
import re
import uuid
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

from security.cwe.models import SeverityLevel
from security.static_analysis.models import FindingType, StaticFinding

# Regex patterns for known credential structures
KNOWN_CREDENTIAL_PATTERNS: List[Tuple[str, re.Pattern, SeverityLevel, float]] = [
    (
        "AWS Access Key ID",
        re.compile(r"\b(AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b"),
        SeverityLevel.CRITICAL,
        0.98,
    ),
    (
        "GitHub Personal Access Token",
        re.compile(r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{36,255}\b"),
        SeverityLevel.CRITICAL,
        0.98,
    ),
    (
        "Slack API Token",
        re.compile(r"\bxox[baprs]-[0-9a-zA-Z-]{24,}\b"),
        SeverityLevel.HIGH,
        0.95,
    ),
    (
        "Stripe API Secret Key",
        re.compile(r"\b(sk|rk)_(live|test)_[0-9a-zA-Z]{24,}\b"),
        SeverityLevel.CRITICAL,
        0.95,
    ),
    (
        "RSA/EC/DSA Private Key Header",
        re.compile(r"-----BEGIN\s+(?:[A-Z0-9_-]+\s+)?PRIVATE\s+KEY-----"),
        SeverityLevel.CRITICAL,
        0.99,
    ),
    (
        "JSON Web Token (JWT)",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
        SeverityLevel.HIGH,
        0.90,
    ),
]

# Sensitive variable names indicating credential context
SENSITIVE_VARIABLE_REGEX = re.compile(
    r"(?i)(password|passwd|pwd|secret|api_key|apikey|access_token|auth_token|"
    r"private_key|client_secret|jwt_secret|bearer_token|auth_secret|encryption_key)"
)

# Benign dummy / mock values commonly found in tests or configuration templates
BENIGN_PLACEHOLDER_WORDS: Set[str] = {
    "password",
    "passwd",
    "admin",
    "root",
    "test",
    "testing",
    "dummy",
    "example",
    "sample",
    "changeme",
    "change_me",
    "placeholder",
    "secret",
    "your_key_here",
    "your_secret_here",
    "123456",
    "12345678",
    "qwerty",
    "default",
    "null",
    "none",
    "undefined",
    "not_a_secret",
}

# Standard UUID v4/v1 regex
UUID_REGEX = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)

# URL and path suppressors
URL_REGEX = re.compile(r"^https?://[^\s]+$")
PATH_REGEX = re.compile(r"^(?:/[a-zA-Z0-9_.-]+)+/?$|^[a-zA-Z]:\\[^\s]+$")


def calculate_shannon_entropy(data: str) -> float:
    """Calculate Shannon entropy H(X) in bits per character.

    H(X) = - sum(P(x_i) * log2(P(x_i)))
    Returns 0.0 for empty or single-character strings.
    """
    if not data or len(data) <= 1:
        return 0.0

    length = len(data)
    counts = Counter(data)
    entropy = 0.0

    for count in counts.values():
        p = count / length
        entropy -= p * math.log2(p)

    return entropy


def classify_charset(data: str) -> str:
    """Identify the predominant character set of a candidate secret."""
    if not data:
        return "empty"
    if all(c in "0123456789abcdefABCDEF" for c in data):
        return "hex"
    if all(c.isalnum() for c in data):
        return "alphanumeric"
    if all(c.isalnum() or c in "+/=-_" for c in data):
        return "base64"
    if all(32 <= ord(c) <= 126 for c in data):
        return "ascii_printable"
    return "general"


def mask_secret(secret: str, unmasked_prefix: int = 4, unmasked_suffix: int = 2) -> str:
    """Mask sensitive string content for safe inclusion in logs and reports.

    Example: 'AKIA1234567890ABCDEF' -> 'AKIA**************EF'
    """
    if len(secret) <= (unmasked_prefix + unmasked_suffix):
        return "*" * len(secret)
    prefix = secret[:unmasked_prefix]
    suffix = secret[-unmasked_suffix:]
    masked_middle = "*" * (len(secret) - unmasked_prefix - unmasked_suffix)
    return f"{prefix}{masked_middle}{suffix}"


def is_benign_candidate(candidate: str) -> bool:
    """Check if candidate string is a known benign placeholder, path, URL, or UUID."""
    stripped = candidate.strip()
    if len(stripped) < 8:
        return True

    lower = stripped.lower()
    if lower in BENIGN_PLACEHOLDER_WORDS or any(
        lower.startswith(prefix)
        for prefix in ("test", "dummy", "sample", "example", "changeme", "placeholder")
    ):
        return True

    # Check for simple repetitive sequences (e.g. "aaaaaaa", "00000000")
    if len(set(stripped)) <= 2:
        return True

    # Check for URL or filesystem path
    if URL_REGEX.match(stripped) or PATH_REGEX.match(stripped):
        return True

    # Check for UUID
    if UUID_REGEX.match(stripped):
        return True

    # Check for SQL or template formatting syntax
    if "{" in stripped and "}" in stripped:
        return True
    if any(k in lower for k in ("select ", "insert into", "delete from", "update ")):
        return True

    return False


class EntropyCandidate:
    """Represents a potential secret candidate string extracted from source code."""

    def __init__(
        self,
        value: str,
        line_number: int,
        variable_name: Optional[str] = None,
        context_line: Optional[str] = None,
    ) -> None:
        self.value = value
        self.line_number = line_number
        self.variable_name = variable_name
        self.context_line = context_line or value
        self.entropy = calculate_shannon_entropy(value)
        self.charset = classify_charset(value)


class EntropyScanner:
    """Scanner for hard-coded credentials using Shannon entropy, regex, and AST heuristics."""

    def __init__(
        self,
        hex_entropy_threshold: float = 3.0,
        base64_entropy_threshold: float = 4.2,
        general_entropy_threshold: float = 3.8,
        min_secret_length: int = 12,
    ) -> None:
        self.hex_entropy_threshold = hex_entropy_threshold
        self.base64_entropy_threshold = base64_entropy_threshold
        self.general_entropy_threshold = general_entropy_threshold
        self.min_secret_length = min_secret_length

    def extract_candidates_ast(self, code: str) -> List[EntropyCandidate]:
        """Extract candidate strings and their associated variable assignments via AST."""
        candidates: List[EntropyCandidate] = []
        lines = code.splitlines()

        try:
            tree = ast.parse(code)
        except SyntaxError:
            # Fall back to regex-based literal extraction for malformed code
            return self.extract_candidates_regex(code)

        for node in ast.walk(tree):
            # Assignment: x = "secret"
            if isinstance(node, ast.Assign):
                var_names = []
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        var_names.append(target.id)
                    elif isinstance(target, ast.Attribute):
                        var_names.append(target.attr)
                var_name = var_names[0] if var_names else None

                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    val = node.value.value
                    lineno = getattr(node, "lineno", 1)
                    ctx = lines[lineno - 1] if 0 < lineno <= len(lines) else val
                    candidates.append(
                        EntropyCandidate(
                            value=val,
                            line_number=lineno,
                            variable_name=var_name,
                            context_line=ctx,
                        )
                    )

            # Annotated assignment: x: str = "secret"
            elif isinstance(node, ast.AnnAssign):
                var_name = None
                if isinstance(node.target, ast.Name):
                    var_name = node.target.id
                elif isinstance(node.target, ast.Attribute):
                    var_name = node.target.attr

                if node.value and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    val = node.value.value
                    lineno = getattr(node, "lineno", 1)
                    ctx = lines[lineno - 1] if 0 < lineno <= len(lines) else val
                    candidates.append(
                        EntropyCandidate(
                            value=val,
                            line_number=lineno,
                            variable_name=var_name,
                            context_line=ctx,
                        )
                    )

            # Dictionary literal: {"api_key": "secret"}
            elif isinstance(node, ast.Dict):
                for k, v in zip(node.keys, node.values):
                    key_name = None
                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                        key_name = k.value
                    if isinstance(v, ast.Constant) and isinstance(v.value, str):
                        val = v.value
                        lineno = getattr(v, "lineno", getattr(node, "lineno", 1))
                        ctx = lines[lineno - 1] if 0 < lineno <= len(lines) else val
                        candidates.append(
                            EntropyCandidate(
                                value=val,
                                line_number=lineno,
                                variable_name=key_name,
                                context_line=ctx,
                            )
                        )

            # Function call arguments: client.login(password="secret")
            elif isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        val = kw.value.value
                        lineno = getattr(kw.value, "lineno", getattr(node, "lineno", 1))
                        ctx = lines[lineno - 1] if 0 < lineno <= len(lines) else val
                        candidates.append(
                            EntropyCandidate(
                                value=val,
                                line_number=lineno,
                                variable_name=kw.arg,
                                context_line=ctx,
                            )
                        )

        return candidates

    def extract_candidates_regex(self, code: str) -> List[EntropyCandidate]:
        """Fallback regex extraction of string literals for non-parseable code."""
        candidates: List[EntropyCandidate] = []
        lines = code.splitlines()

        string_lit_pattern = re.compile(
            r'(?:(?P<var>[a-zA-Z_][a-zA-Z0-9_]*)\s*[:=]\s*)?["\'](?P<str>[^"\'\n]{8,})["\']'
        )

        for idx, line in enumerate(lines, start=1):
            for match in string_lit_pattern.finditer(line):
                val = match.group("str")
                var_name = match.group("var")
                candidates.append(
                    EntropyCandidate(
                        value=val,
                        line_number=idx,
                        variable_name=var_name,
                        context_line=line,
                    )
                )

        return candidates

    def scan(self, code: str) -> List[StaticFinding]:
        """Scan source code for high-entropy secrets and hard-coded credentials (CWE-798)."""
        findings: List[StaticFinding] = []
        lines = code.splitlines()

        # Step 1: Scan for known regex signatures first (highest precision)
        for pattern_name, pattern, severity, confidence in KNOWN_CREDENTIAL_PATTERNS:
            for idx, line in enumerate(lines, start=1):
                match = pattern.search(line)
                if match:
                    matched_val = match.group(0)
                    masked = mask_secret(matched_val)
                    finding = StaticFinding(
                        finding_id=f"cwe-798-pattern-{uuid.uuid4().hex[:8]}",
                        cwe_id="CWE-798",
                        cwe_name="Use of Hard-coded Credentials",
                        severity=severity,
                        confidence=confidence,
                        finding_type=FindingType.PATTERN_MATCH,
                        rule_id=f"CRED-SIG-{pattern_name.replace(' ', '-').upper()}",
                        line_number=idx,
                        snippet=line.replace(matched_val, masked).strip(),
                        description=(
                            f"Identified hard-coded {pattern_name} matching known signature format. "
                            f"Value: '{masked}'."
                        ),
                        remediation=(
                            "Extract credentials into runtime environment variables (os.environ) "
                            "or integrate an enterprise secrets vault (AWS Secrets Manager, Vault)."
                        ),
                        metadata={
                            "signature_type": pattern_name,
                            "masked_value": masked,
                            "raw_length": len(matched_val),
                        },
                    )
                    findings.append(finding)

        # Step 2: Extract candidate literals and evaluate Shannon entropy
        candidates = self.extract_candidates_ast(code)

        for candidate in candidates:
            # Filter benign candidates
            if is_benign_candidate(candidate.value):
                continue

            val_len = len(candidate.value)
            has_sensitive_var = bool(
                candidate.variable_name and SENSITIVE_VARIABLE_REGEX.search(candidate.variable_name)
            )

            # Determine appropriate entropy threshold based on character set
            if candidate.charset == "hex":
                threshold = self.hex_entropy_threshold
                min_len = 16
            elif candidate.charset == "base64":
                threshold = self.base64_entropy_threshold
                min_len = 16
            else:
                threshold = self.general_entropy_threshold
                min_len = self.min_secret_length

            # Lower length & entropy requirement if assigned to explicit sensitive variable
            if has_sensitive_var:
                threshold = max(2.8, threshold - 0.6)
                min_len = max(8, min_len - 4)

            # Check if candidate qualifies as high-entropy secret
            if val_len >= min_len and candidate.entropy >= threshold:
                masked = mask_secret(candidate.value)
                line_snippet = candidate.context_line.replace(candidate.value, masked).strip()

                # Adjust confidence based on variable name and entropy
                confidence = 0.85 if has_sensitive_var else 0.70
                if candidate.entropy > 4.5:
                    confidence = min(1.0, confidence + 0.10)

                severity = SeverityLevel.HIGH if has_sensitive_var else SeverityLevel.MEDIUM

                finding = StaticFinding(
                    finding_id=f"cwe-798-entropy-{uuid.uuid4().hex[:8]}",
                    cwe_id="CWE-798",
                    cwe_name="Use of Hard-coded Credentials",
                    severity=severity,
                    confidence=round(confidence, 2),
                    finding_type=FindingType.HIGH_ENTROPY_SECRET,
                    rule_id="CRED-ENTROPY-SHANNON",
                    line_number=candidate.line_number,
                    snippet=line_snippet,
                    description=(
                        f"Detected high-entropy string literal (H={candidate.entropy:.2f} bits/char, "
                        f"length={val_len}, charset={candidate.charset}) assigned to "
                        f"{'variable ' + repr(candidate.variable_name) if candidate.variable_name else 'literal'}."
                    ),
                    remediation=(
                        "Never commit plaintext secrets or cryptographic keys to source code. "
                        "Store credentials in environment variables or an enterprise secret store."
                    ),
                    source_variable=candidate.variable_name,
                    metadata={
                        "entropy": round(candidate.entropy, 3),
                        "charset": candidate.charset,
                        "length": val_len,
                        "variable_name": candidate.variable_name,
                        "masked_value": masked,
                    },
                )
                findings.append(finding)

        # Step 3: De-duplicate findings occurring on the same line for CWE-798
        deduped: List[StaticFinding] = []
        seen_lines: Set[int] = set()

        # Sort findings so higher confidence / CRITICAL findings take precedence
        sorted_findings = sorted(
            findings,
            key=lambda f: (f.line_number, -f.confidence),
        )

        for f in sorted_findings:
            if f.line_number not in seen_lines:
                seen_lines.add(f.line_number)
                deduped.append(f)

        return deduped
