"""Sanitizer and defense verification catalog for static security analysis.

Maintains an authoritative registry of input sanitizers, type-coercion validators,
and safe API usage patterns across all primary target CWEs:
- CWE-89 (SQL Injection): Parameterized placeholders, ORM query builders, allow-list checks.
- CWE-78 (Command Injection): shlex.quote, type validation (int, ipaddress), shell=False with arg list.
- CWE-79 (Cross-Site Scripting): html.escape, bleach.clean, nh3.clean, markupsafe.escape.
- CWE-22 (Path Traversal): secure_filename, os.path.basename, Path.relative_to, os.path.commonpath.
- CWE-798 (Hard-coded Credentials): os.environ.get, os.getenv, secrets manager retrieval.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set


class SanitizerCategory(str, Enum):
    """Category of defensive security mechanism."""

    SQL_PARAMETERIZATION = "SQL_PARAMETERIZATION"
    SHELL_ESCAPING = "SHELL_ESCAPING"
    PATH_CANONICALIZATION = "PATH_CANONICALIZATION"
    HTML_ESCAPING = "HTML_ESCAPING"
    TYPE_VALIDATION = "TYPE_VALIDATION"
    RUNTIME_SECRET_RETRIEVAL = "RUNTIME_SECRET_RETRIEVAL"


@dataclass(frozen=True)
class SanitizerDefinition:
    """Specification of an authoritative sanitization or validation construct."""

    name: str
    category: SanitizerCategory
    target_cwes: Set[str]
    description: str
    is_call: bool = True
    aliases: Set[str] = field(default_factory=set)


# Master catalog of recognized security sanitizers and validators in Python
DEFAULT_SANITIZERS: List[SanitizerDefinition] = [
    # 1. Command Injection Sanitizers (CWE-78)
    SanitizerDefinition(
        name="shlex.quote",
        category=SanitizerCategory.SHELL_ESCAPING,
        target_cwes={"CWE-78"},
        description="POSIX shell-safe argument quoter.",
        aliases={"quote"},
    ),
    SanitizerDefinition(
        name="shlex.split",
        category=SanitizerCategory.SHELL_ESCAPING,
        target_cwes={"CWE-78"},
        description="Splits string using shell-like syntax into an argument list.",
        aliases={"split"},
    ),
    SanitizerDefinition(
        name="int",
        category=SanitizerCategory.TYPE_VALIDATION,
        target_cwes={"CWE-78", "CWE-89", "CWE-22"},
        description="Integer type cast eliminates shell/SQL meta-characters.",
    ),
    SanitizerDefinition(
        name="float",
        category=SanitizerCategory.TYPE_VALIDATION,
        target_cwes={"CWE-78", "CWE-89", "CWE-22"},
        description="Floating-point type cast eliminates dangerous meta-characters.",
    ),
    SanitizerDefinition(
        name="ipaddress.ip_address",
        category=SanitizerCategory.TYPE_VALIDATION,
        target_cwes={"CWE-78"},
        description="Validates that string strictly conforms to an IPv4/IPv6 address.",
        aliases={"ip_address"},
    ),
    SanitizerDefinition(
        name="uuid.UUID",
        category=SanitizerCategory.TYPE_VALIDATION,
        target_cwes={"CWE-78", "CWE-89", "CWE-22"},
        description="Validates that input strictly conforms to standard UUID format.",
        aliases={"UUID"},
    ),
    # 2. Path Traversal Sanitizers (CWE-22)
    SanitizerDefinition(
        name="werkzeug.utils.secure_filename",
        category=SanitizerCategory.PATH_CANONICALIZATION,
        target_cwes={"CWE-22"},
        description="Strips directory traversal sequences ('../') and dangerous characters from filenames.",
        aliases={"secure_filename"},
    ),
    SanitizerDefinition(
        name="os.path.basename",
        category=SanitizerCategory.PATH_CANONICALIZATION,
        target_cwes={"CWE-22"},
        description="Extracts the trailing path component, stripping any parent traversal references.",
        aliases={"basename"},
    ),
    SanitizerDefinition(
        name="os.path.commonpath",
        category=SanitizerCategory.PATH_CANONICALIZATION,
        target_cwes={"CWE-22"},
        description="Verifies that constructed path shares base directory without escaping.",
        aliases={"commonpath"},
    ),
    SanitizerDefinition(
        name="Path.relative_to",
        category=SanitizerCategory.PATH_CANONICALIZATION,
        target_cwes={"CWE-22"},
        description="Asserts path containment within a parent directory; raises ValueError on traversal.",
        aliases={"relative_to"},
    ),
    # 3. Cross-Site Scripting (XSS) Sanitizers (CWE-79)
    SanitizerDefinition(
        name="html.escape",
        category=SanitizerCategory.HTML_ESCAPING,
        target_cwes={"CWE-79"},
        description="Converts special characters (&, <, >, ', \") to HTML-safe sequences.",
        aliases={"escape"},
    ),
    SanitizerDefinition(
        name="markupsafe.escape",
        category=SanitizerCategory.HTML_ESCAPING,
        target_cwes={"CWE-79"},
        description="Fast C/Python HTML escaping used by Jinja2 and Flask.",
        aliases={"escape"},
    ),
    SanitizerDefinition(
        name="bleach.clean",
        category=SanitizerCategory.HTML_ESCAPING,
        target_cwes={"CWE-79"},
        description="HTML sanitizer that strips disallowed tags and attributes from rich markup.",
        aliases={"clean"},
    ),
    SanitizerDefinition(
        name="nh3.clean",
        category=SanitizerCategory.HTML_ESCAPING,
        target_cwes={"CWE-79"},
        description="High-performance Ammonia-based HTML sanitizer.",
        aliases={"clean"},
    ),
    # 4. Runtime Secret Retrieval (CWE-798 Mitigations)
    SanitizerDefinition(
        name="os.environ.get",
        category=SanitizerCategory.RUNTIME_SECRET_RETRIEVAL,
        target_cwes={"CWE-798"},
        description="Dynamically fetches credentials from runtime environment.",
        aliases={"get"},
    ),
    SanitizerDefinition(
        name="os.getenv",
        category=SanitizerCategory.RUNTIME_SECRET_RETRIEVAL,
        target_cwes={"CWE-798"},
        description="Dynamically fetches credentials from runtime environment.",
        aliases={"getenv"},
    ),
]


class SanitizerRegistry:
    """Registry maintaining active sanitizer definitions and matching logic."""

    def __init__(self, sanitizers: Optional[List[SanitizerDefinition]] = None) -> None:
        self._sanitizers: List[SanitizerDefinition] = (
            sanitizers if sanitizers is not None else DEFAULT_SANITIZERS
        )
        self._name_map: Dict[str, List[SanitizerDefinition]] = {}
        self._cwe_map: Dict[str, List[SanitizerDefinition]] = {}

        for s in self._sanitizers:
            all_names = {s.name, *s.aliases}
            for name in all_names:
                self._name_map.setdefault(name, []).append(s)
            for cwe in s.target_cwes:
                self._cwe_map.setdefault(cwe, []).append(s)

    def is_sanitizer_for_cwe(self, callee_name: str, cwe_id: str) -> bool:
        """Check if a callee function/method acts as an authorized sanitizer for a given CWE."""
        candidates = self._name_map.get(callee_name, [])
        for defn in candidates:
            if cwe_id in defn.target_cwes:
                return True
        return False

    def get_sanitizer(self, callee_name: str) -> Optional[SanitizerDefinition]:
        """Look up sanitizer definition by function or method name."""
        candidates = self._name_map.get(callee_name, [])
        return candidates[0] if candidates else None

    def get_sanitizers_for_cwe(self, cwe_id: str) -> List[SanitizerDefinition]:
        """Return all registered sanitizers for a specific CWE identifier."""
        return self._cwe_map.get(cwe_id, [])


default_sanitizer_registry = SanitizerRegistry()


def get_call_callee_name(call_node: ast.Call) -> str:
    """Extract human-readable dotted or bare name from an ast.Call node."""
    func = call_node.func
    if isinstance(func, ast.Name):
        return func.id
    elif isinstance(func, ast.Attribute):
        base_name = ""
        if isinstance(func.value, ast.Name):
            base_name = func.value.id + "."
        elif isinstance(func.value, ast.Attribute):
            if isinstance(func.value.value, ast.Name):
                base_name = f"{func.value.value.id}.{func.value.attr}."
        return f"{base_name}{func.attr}"
    return ""


def is_parameterized_sql_call(call_node: ast.Call) -> bool:
    """Evaluate whether an execute-like database call uses parameterized arguments.

    e.g., cursor.execute(query, (arg1, arg2)) or cursor.execute(query, {'id': arg1})
    """
    # Standard DB-API execute takes (operation, parameters=None)
    if len(call_node.args) >= 2:
        return True
    for kw in call_node.keywords:
        if kw.arg in ("parameters", "params", "vars", "args"):
            return True
    return False
