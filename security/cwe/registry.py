"""Centralized MITRE CWE registry and lookup service for VulnBERT.

This registry provides a single source of truth for vulnerability taxonomy, baseline severity,
mitigations, and sink/source mappings across the platform.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from security.cwe.models import CWEMetadata, SeverityLevel, VulnerabilityCategory

# Initial Target CWE Definitions
_DEFAULT_CWE_DATA: List[CWEMetadata] = [
    CWEMetadata(
        cwe_id="CWE-89",
        name="Improper Neutralization of Special Elements used in an SQL Command ('SQL Injection')",
        description=(
            "The software constructs all or part of an SQL command using externally-influenced "
            "input from an upstream component, but it does not neutralize or incorrectly "
            "neutralizes special elements that could modify the intended SQL command when it is "
            "sent to a downstream database component."
        ),
        category=VulnerabilityCategory.SQL_INJECTION,
        baseline_severity=SeverityLevel.HIGH,
        common_sources=(
            "request.args",
            "request.form",
            "request.json",
            "request.headers",
            "request.cookies",
            "sys.argv",
        ),
        common_sinks=(
            "cursor.execute",
            "cursor.executemany",
            "cursor.executescript",
            "session.execute",
            "engine.execute",
            "Model.objects.raw",
        ),
        mitigations=(
            "Use parameterized queries (prepared statements) with bound variables.",
            "Utilize object-relational mapping (ORM) libraries that handle parameterization automatically.",
            "Apply strict in-memory allow-list validation for dynamic table and column identifiers.",
        ),
        detection_notes=(
            "ML must distinguish between safe parameterized strings and raw string formatting. "
            "AST analysis must track string interpolation (ast.JoinedStr, %-formatting) into database execution calls."
        ),
    ),
    CWEMetadata(
        cwe_id="CWE-79",
        name="Improper Neutralization of Input During Web Page Generation ('Cross-site Scripting')",
        description=(
            "The software does not neutralize or incorrectly neutralizes user-controllable input "
            "before it is placed in output that is used as a web page that is served to other users."
        ),
        category=VulnerabilityCategory.CROSS_SITE_SCRIPTING,
        baseline_severity=SeverityLevel.MEDIUM,
        common_sources=(
            "request.args",
            "request.form",
            "request.json",
            "request.headers",
            "untrusted database records",
        ),
        common_sinks=(
            "flask.render_template_string",
            "markupsafe.Markup",
            "django.utils.safestring.mark_safe",
            "flask.Response(..., mimetype='text/html')",
        ),
        mitigations=(
            "Enable and maintain contextual auto-escaping across all template engines.",
            "Avoid bypassing template escaping with mark_safe(), Markup(), or | safe filters.",
            "Use context-aware HTML entity encoders or HTML sanitizers like nh3 or bleach for rich markup.",
            "Implement a strict Content-Security-Policy (CSP) HTTP header.",
        ),
        detection_notes=(
            "Requires identifying whether dynamic HTML string construction reaches response emission "
            "or bypasses template auto-escaping."
        ),
    ),
    CWEMetadata(
        cwe_id="CWE-78",
        name="Improper Neutralization of Special Elements used in an OS Command ('OS Command Injection')",
        description=(
            "The software constructs all or part of an OS command using externally-influenced input "
            "from an upstream component, but it does not neutralize or incorrectly neutralizes "
            "special elements that could modify the intended OS command when it is sent to a "
            "downstream system shell."
        ),
        category=VulnerabilityCategory.COMMAND_INJECTION,
        baseline_severity=SeverityLevel.CRITICAL,
        common_sources=(
            "request.args",
            "request.form",
            "request.json",
            "webhook payloads",
            "CLI arguments",
        ),
        common_sinks=(
            "subprocess.run(..., shell=True)",
            "subprocess.Popen(..., shell=True)",
            "os.system",
            "os.popen",
            "asyncio.create_subprocess_shell",
        ),
        mitigations=(
            "Avoid invoking a system shell; execute binaries directly with shell=False.",
            "Pass command arguments as an immutable list of separate strings rather than a concatenated string.",
            "Validate inputs against strict allow-lists or semantic validators (e.g., ipaddress, int).",
            "If dynamic shell invocation is strictly unavoidable, escape arguments with shlex.quote() on POSIX.",
        ),
        detection_notes=(
            "Key AST indicator is the presence of shell=True combined with dynamic string formatting "
            "(ast.JoinedStr, ast.BinOp) in the first argument."
        ),
    ),
    CWEMetadata(
        cwe_id="CWE-22",
        name="Improper Limitation of a Pathname to a Restricted Directory ('Path Traversal')",
        description=(
            "The software uses external input to construct a pathname that is intended to identify "
            "a file or directory that is located underneath a restricted parent directory, but the "
            "software does not properly neutralize special elements such as '..' sequences that can "
            "resolve to a location outside of the restricted directory."
        ),
        category=VulnerabilityCategory.PATH_TRAVERSAL,
        baseline_severity=SeverityLevel.HIGH,
        common_sources=(
            "request.args (file, doc, path)",
            "request.files (uploaded filename)",
            "request.headers",
            "archive entry names (Zip Slip)",
        ),
        common_sinks=(
            "open",
            "io.open",
            "pathlib.Path.read_text",
            "pathlib.Path.write_text",
            "os.remove",
            "os.unlink",
            "shutil.rmtree",
            "flask.send_file",
        ),
        mitigations=(
            "Resolve paths to absolute canonical form using Path.resolve() or os.path.realpath().",
            "Explicitly verify containment inside the base directory using Path.relative_to() or os.path.commonpath().",
            "Strip path elements with os.path.basename() or werkzeug.utils.secure_filename().",
            "Store files using random UUID keys in the filesystem and map them via an internal database.",
        ),
        detection_notes=(
            "Common false assumption is that os.path.join prevents traversal; AST checks must verify "
            "whether containment checks (e.g. relative_to or commonpath) follow path construction."
        ),
    ),
    CWEMetadata(
        cwe_id="CWE-798",
        name="Use of Hard-coded Credentials",
        description=(
            "The software contains hard-coded credentials, such as a password or cryptographic key, "
            "which it uses for its own inbound authentication, outbound communication to external "
            "components, or encryption of internal data."
        ),
        category=VulnerabilityCategory.HARDCODED_CREDENTIALS,
        baseline_severity=SeverityLevel.HIGH,
        common_sources=(
            "Source code string literals assigned to credential variables (password, api_key, secret, token)",
            "Configuration settings and constants",
        ),
        common_sinks=(
            "Third-party SDK initialization (stripe.api_key, boto3.client)",
            "Database connection calls (psycopg2.connect)",
            "Cryptographic signing (jwt.encode)",
            "Authentication equality comparisons",
        ),
        mitigations=(
            "Extract credentials into environment variables accessed via os.environ at runtime.",
            "Use centralized enterprise secret managers (AWS Secrets Manager, HashiCorp Vault, Azure Key Vault).",
            "Employ automated pre-commit secret scanners in CI/CD pipelines.",
            "Immediately revoke and rotate any secret that has been committed to version control.",
        ),
        detection_notes=(
            "Non-dataflow vulnerability. Detection relies on variable name semantics, regex pattern matching, "
            "and Shannon entropy measurement of string literals."
        ),
    ),
]


class CWERegistry:
    """Registry maintaining authorized CWE definitions, metadata, and query interfaces."""

    def __init__(self, initial_entries: Optional[List[CWEMetadata]] = None) -> None:
        self._registry: Dict[str, CWEMetadata] = {}
        entries = initial_entries if initial_entries is not None else _DEFAULT_CWE_DATA
        for entry in entries:
            self.register(entry)

    @staticmethod
    def normalize_id(cwe_id: str) -> str:
        """Normalize CWE ID to uppercase standard format (e.g., 'cwe-89' -> 'CWE-89')."""
        normalized = cwe_id.strip().upper()
        if not normalized.startswith("CWE-"):
            if normalized.isdigit():
                normalized = f"CWE-{normalized}"
        return normalized

    def register(self, metadata: CWEMetadata) -> None:
        """Register a new CWE entry.

        Raises:
            ValueError: If an entry with the same normalized CWE ID is already registered.
        """
        norm_id = self.normalize_id(metadata.cwe_id)
        if norm_id in self._registry:
            raise ValueError(f"CWE '{norm_id}' is already registered in CWERegistry.")
        self._registry[norm_id] = metadata

    def get(self, cwe_id: str) -> Optional[CWEMetadata]:
        """Retrieve CWE metadata by ID, returning None if not found."""
        return self._registry.get(self.normalize_id(cwe_id))

    def get_or_raise(self, cwe_id: str) -> CWEMetadata:
        """Retrieve CWE metadata by ID, raising KeyError if not found."""
        norm_id = self.normalize_id(cwe_id)
        if norm_id not in self._registry:
            raise KeyError(f"CWE '{norm_id}' not found in registry.")
        return self._registry[norm_id]

    def get_by_category(self, category: VulnerabilityCategory) -> List[CWEMetadata]:
        """Retrieve all registered CWE definitions belonging to a specific vulnerability category."""
        return [entry for entry in self._registry.values() if entry.category == category]

    def list_all(self) -> List[CWEMetadata]:
        """Return a list of all registered CWE metadata records."""
        return list(self._registry.values())

    def list_cwe_ids(self) -> List[str]:
        """Return a sorted list of all registered CWE identifiers."""
        return sorted(self._registry.keys())

    def __contains__(self, cwe_id: object) -> bool:
        if not isinstance(cwe_id, str):
            return False
        return self.normalize_id(cwe_id) in self._registry

    def __len__(self) -> int:
        return len(self._registry)


# Global singleton registry instance
CWE_REGISTRY = CWERegistry()


def get_cwe_metadata(cwe_id: str) -> Optional[CWEMetadata]:
    """Convenience helper to retrieve CWE metadata from the global registry."""
    return CWE_REGISTRY.get(cwe_id)
