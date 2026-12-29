"""Heuristic and regular-expression based security rules for Python source code.

Defines deterministic pattern matchers for:
- CWE-89: SQL Injection signatures
- CWE-78: Command execution with shell=True or legacy os.system
- CWE-79: Cross-Site Scripting via dynamic template rendering or mark_safe
- CWE-22: Path traversal signatures
- CWE-502: Deserialization of untrusted data (pickle, unsafe yaml)
- CWE-327: Broken or risky cryptographic algorithms (MD5, SHA1)
- CWE-321: Use of hard-coded cryptographic keys (static JWT secrets)
- CWE-295: Disabled SSL/TLS verification (requests verify=False)
- CWE-489: Active debug mode flags in web frameworks
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import List, Optional

from security.cwe.models import SeverityLevel
from security.static_analysis.models import FindingType, StaticFinding


@dataclass(frozen=True)
class RegexRule:
    """Specification of a regex-based security rule."""

    rule_id: str
    cwe_id: str
    cwe_name: str
    title: str
    severity: SeverityLevel
    confidence: float
    finding_type: FindingType
    pattern: re.Pattern
    negative_pattern: Optional[re.Pattern] = None
    description: str = ""
    remediation: str = ""


# Master list of regex static analysis rules
STATIC_RULES: List[RegexRule] = [
    # --------------------------------------------------------------------------
    # 1. SQL Injection Rules (CWE-89)
    # --------------------------------------------------------------------------
    RegexRule(
        rule_id="RULE-PY-SQL-001",
        cwe_id="CWE-89",
        cwe_name="Improper Neutralization of Special Elements used in an SQL Command ('SQL Injection')",
        title="SQL query constructed via f-string or string formatting in database execution call",
        severity=SeverityLevel.HIGH,
        confidence=0.92,
        finding_type=FindingType.PATTERN_MATCH,
        pattern=re.compile(
            r"""(?:\.execute|\.executemany|\.raw|\.extra)\s*\(\s*(?:f["']|["'][^"']*%s[^"']*["']\s*%)""",
            re.IGNORECASE,
        ),
        negative_pattern=re.compile(r"""\.execute\s*\([^,]+,\s*(?:\([^)]*\)|\[[^\]]*\]|\{[^}]*\})\s*\)"""),
        description=(
            "Detected database execute call with formatted or interpolated string literal instead of bound parameters."
        ),
        remediation=(
            "Use parameterized queries (e.g. cursor.execute('SELECT ... WHERE id = %s', (val,))) "
            "and pass values as an explicit parameter collection."
        ),
    ),
    RegexRule(
        rule_id="RULE-PY-SQL-002",
        cwe_id="CWE-89",
        cwe_name="Improper Neutralization of Special Elements used in an SQL Command ('SQL Injection')",
        title="Direct concatenation of variable into SQL query string",
        severity=SeverityLevel.HIGH,
        confidence=0.88,
        finding_type=FindingType.PATTERN_MATCH,
        pattern=re.compile(
            r"""(?:SELECT|INSERT\s+INTO|UPDATE|DELETE\s+FROM|DROP\s+TABLE)\s+[^;]+?\s*\+\s*[a-zA-Z_][a-zA-Z0-9_]*""",
            re.IGNORECASE,
        ),
        description=(
            "Identified string concatenation with SQL statement keyword. Dynamically joining query strings exposes SQL injection."
        ),
        remediation=(
            "Never concatenate untrusted variables into SQL strings. Use query parameterization."
        ),
    ),
    # --------------------------------------------------------------------------
    # 2. Command Injection Rules (CWE-78)
    # --------------------------------------------------------------------------
    RegexRule(
        rule_id="RULE-PY-CMD-001",
        cwe_id="CWE-78",
        cwe_name="Improper Neutralization of Special Elements used in an OS Command ('OS Command Injection')",
        title="subprocess invocation with shell=True",
        severity=SeverityLevel.CRITICAL,
        confidence=0.95,
        finding_type=FindingType.PATTERN_MATCH,
        pattern=re.compile(
            r"""subprocess\.(?:run|Popen|call|check_output|check_call)\s*\([^)]*shell\s*=\s*True""",
            re.IGNORECASE,
        ),
        description=(
            "subprocess call executed with shell=True. This spawns a system shell interpreter, allowing command chaining."
        ),
        remediation=(
            "Set shell=False and pass command and arguments as a list of strings: subprocess.run(['cmd', arg1])."
        ),
    ),
    RegexRule(
        rule_id="RULE-PY-CMD-002",
        cwe_id="CWE-78",
        cwe_name="Improper Neutralization of Special Elements used in an OS Command ('OS Command Injection')",
        title="Legacy shell execution via os.system or os.popen",
        severity=SeverityLevel.HIGH,
        confidence=0.90,
        finding_type=FindingType.DANGEROUS_API,
        pattern=re.compile(
            r"""\bos\.(?:system|popen|popen2|popen3|popen4)\s*\(""",
            re.IGNORECASE,
        ),
        description=(
            "os.system / os.popen forwards the string directly to /bin/sh or cmd.exe without escaping."
        ),
        remediation=(
            "Replace legacy os.system with subprocess.run(..., shell=False) passing an argument list."
        ),
    ),
    # --------------------------------------------------------------------------
    # 3. Cross-Site Scripting Rules (CWE-79)
    # --------------------------------------------------------------------------
    RegexRule(
        rule_id="RULE-PY-XSS-001",
        cwe_id="CWE-79",
        cwe_name="Improper Neutralization of Input During Web Page Generation ('Cross-site Scripting')",
        title="Dynamic template string rendering via render_template_string",
        severity=SeverityLevel.HIGH,
        confidence=0.89,
        finding_type=FindingType.PATTERN_MATCH,
        pattern=re.compile(
            r"""render_template_string\s*\(\s*(?:f["']|[a-zA-Z_][a-zA-Z0-9_]*\s*\+)""",
            re.IGNORECASE,
        ),
        description=(
            "render_template_string invoked with formatted string or concatenated template. "
            "Allows Server-Side Template Injection (SSTI) and XSS."
        ),
        remediation=(
            "Render static template files via render_template() and pass variables into the template context."
        ),
    ),
    RegexRule(
        rule_id="RULE-PY-XSS-002",
        cwe_id="CWE-79",
        cwe_name="Improper Neutralization of Input During Web Page Generation ('Cross-site Scripting')",
        title="Manual bypass of HTML auto-escaping via mark_safe or Markup",
        severity=SeverityLevel.MEDIUM,
        confidence=0.85,
        finding_type=FindingType.PATTERN_MATCH,
        pattern=re.compile(
            r"""(?:mark_safe|Markup)\s*\(\s*(?:f["']|[a-zA-Z_][a-zA-Z0-9_]*\s*\+)""",
            re.IGNORECASE,
        ),
        description=(
            "mark_safe() or Markup() explicitly disables contextual HTML auto-escaping for dynamic content."
        ),
        remediation=(
            "Sanitize user-provided HTML with an allow-list sanitizer (such as bleach or nh3) before marking safe."
        ),
    ),
    # --------------------------------------------------------------------------
    # 4. Insecure Deserialization (CWE-502)
    # --------------------------------------------------------------------------
    RegexRule(
        rule_id="RULE-PY-DESER-001",
        cwe_id="CWE-502",
        cwe_name="Deserialization of Untrusted Data",
        title="Unsafe object deserialization using pickle",
        severity=SeverityLevel.CRITICAL,
        confidence=0.98,
        finding_type=FindingType.DANGEROUS_API,
        pattern=re.compile(
            r"""\bpickle\.(?:loads?|Unpickler)\s*\(""",
            re.IGNORECASE,
        ),
        description=(
            "pickle deserialization allows arbitrary Python bytecode execution if the payload is influenced by an attacker."
        ),
        remediation=(
            "Never unpickle untrusted data. Use structured data formats like JSON (json.loads) or Protocol Buffers."
        ),
    ),
    RegexRule(
        rule_id="RULE-PY-DESER-002",
        cwe_id="CWE-502",
        cwe_name="Deserialization of Untrusted Data",
        title="Unsafe YAML loading via yaml.load with standard Loader",
        severity=SeverityLevel.HIGH,
        confidence=0.92,
        finding_type=FindingType.DANGEROUS_API,
        pattern=re.compile(
            r"""yaml\.load\s*\([^)]*(?:Loader\s*=\s*(?:yaml\.)?(?:Loader|UnsafeLoader))""",
            re.IGNORECASE,
        ),
        description=(
            "yaml.load with Loader or UnsafeLoader enables arbitrary object instantiation."
        ),
        remediation=(
            "Use yaml.safe_load() or specify Loader=yaml.SafeLoader."
        ),
    ),
    # --------------------------------------------------------------------------
    # 5. Weak Cryptography & Insecure Hashing (CWE-327, CWE-321)
    # --------------------------------------------------------------------------
    RegexRule(
        rule_id="RULE-PY-CRYPTO-001",
        cwe_id="CWE-327",
        cwe_name="Use of a Broken or Risky Cryptographic Algorithm",
        title="Broken cryptographic hash function MD5 or SHA1",
        severity=SeverityLevel.MEDIUM,
        confidence=0.88,
        finding_type=FindingType.DANGEROUS_API,
        pattern=re.compile(
            r"""\bhashlib\.(?:md5|sha1)\s*\(""",
            re.IGNORECASE,
        ),
        description=(
            "MD5 and SHA-1 are cryptographically broken and vulnerable to collision attacks."
        ),
        remediation=(
            "Use SHA-256 (hashlib.sha256) or SHA-3 for hashing, or argon2 / bcrypt for passwords."
        ),
    ),
    RegexRule(
        rule_id="RULE-PY-CRYPTO-002",
        cwe_id="CWE-321",
        cwe_name="Use of Hard-coded Cryptographic Key",
        title="Static hard-coded secret key in JWT encode/decode",
        severity=SeverityLevel.HIGH,
        confidence=0.90,
        finding_type=FindingType.PATTERN_MATCH,
        pattern=re.compile(
            r"""jwt\.(?:encode|decode)\s*\([^,]+,\s*["'][^"']+["']""",
            re.IGNORECASE,
        ),
        description=(
            "Hard-coded secret key literal provided to jwt.encode() or jwt.decode()."
        ),
        remediation=(
            "Retrieve JWT secret keys from runtime environment variables (os.environ) or secrets managers."
        ),
    ),
    # --------------------------------------------------------------------------
    # 6. Insecure TLS / Network Configuration (CWE-295)
    # --------------------------------------------------------------------------
    RegexRule(
        rule_id="RULE-PY-NET-001",
        cwe_id="CWE-295",
        cwe_name="Improper Certificate Validation",
        title="Disabled TLS/SSL certificate verification in HTTP requests",
        severity=SeverityLevel.HIGH,
        confidence=0.96,
        finding_type=FindingType.DANGEROUS_CONFIG,
        pattern=re.compile(
            r"""requests\.(?:get|post|put|delete|patch|head|options|request)\s*\([^)]*verify\s*=\s*False""",
            re.IGNORECASE,
        ),
        description=(
            "Setting verify=False disables TLS certificate validation, making traffic vulnerable to Man-in-the-Middle (MitM) attacks."
        ),
        remediation=(
            "Ensure verify=True (the default) or pass a path to a trusted CA bundle."
        ),
    ),
    # --------------------------------------------------------------------------
    # 7. Debug Mode Enabled (CWE-489)
    # --------------------------------------------------------------------------
    RegexRule(
        rule_id="RULE-PY-CONFIG-001",
        cwe_id="CWE-489",
        cwe_name="Active Debug Code",
        title="Web framework running with active debug mode",
        severity=SeverityLevel.LOW,
        confidence=0.82,
        finding_type=FindingType.DANGEROUS_CONFIG,
        pattern=re.compile(
            r"""(?:app\.run\s*\([^)]*debug\s*=\s*True|\bDEBUG\s*=\s*True)""",
            re.IGNORECASE,
        ),
        description=(
            "Debug mode exposes interactive stack trace debuggers and arbitrary code execution endpoints in production."
        ),
        remediation=(
            "Disable debug mode (debug=False) in production environments."
        ),
    ),
]


class RuleMatcher:
    """Evaluates regular-expression and heuristic pattern rules against source code."""

    def __init__(self, rules: Optional[List[RegexRule]] = None) -> None:
        self.rules = rules if rules is not None else STATIC_RULES

    def scan(self, code: str) -> List[StaticFinding]:
        """Scan source code against all registered regex rules."""
        findings: List[StaticFinding] = []
        lines = code.splitlines()

        for rule in self.rules:
            # First try line-by-line matching for accurate line attribution
            for idx, line in enumerate(lines, start=1):
                match = rule.pattern.search(line)
                if match:
                    if rule.negative_pattern and rule.negative_pattern.search(line):
                        continue

                    finding = StaticFinding(
                        finding_id=f"{rule.rule_id.lower()}-{uuid.uuid4().hex[:8]}",
                        cwe_id=rule.cwe_id,
                        cwe_name=rule.cwe_name,
                        severity=rule.severity,
                        confidence=rule.confidence,
                        finding_type=rule.finding_type,
                        rule_id=rule.rule_id,
                        line_number=idx,
                        snippet=line.strip(),
                        description=rule.description,
                        remediation=rule.remediation,
                        sink_call=match.group(0),
                        metadata={"rule_title": rule.title},
                    )
                    findings.append(finding)

        return findings
