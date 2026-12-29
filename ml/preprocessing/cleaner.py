"""Python source code syntax validation, diff artifact cleaning, and classification.

Every candidate code snippet must be verified with ast.parse() before inclusion
in training, evaluation, or benchmarking.
"""

from __future__ import annotations

import ast
from enum import Enum
import re
from typing import Optional, Tuple


class CodeSyntaxStatus(str, Enum):
    """Classification of candidate source code snippets."""

    VALID_PYTHON = "VALID_PYTHON"
    INVALID_PYTHON = "INVALID_PYTHON"
    EMPTY = "EMPTY"
    MALFORMED = "MALFORMED"
    NON_CODE = "NON_CODE"

    def __str__(self) -> str:
        return self.value


class PythonSyntaxCleaner:
    """Validator and cleaner for candidate Python source code snippets."""

    # Heuristic markers for non-code files or raw git diff headers
    DIFF_HEADER_PATTERN = re.compile(
        r"^(diff --git|index [0-9a-f]+\.\.[0-9a-f]+|--- [ab]/|\+\+\+ [ab]/|@@ -\d+,\d+ \+\d+,\d+ @@)",
        re.MULTILINE,
    )
    HTML_OR_XML_PATTERN = re.compile(r"^\s*<!DOCTYPE\s+html|<\?xml|<html\b", re.IGNORECASE)

    @classmethod
    def clean_diff_markers(cls, raw_code: str) -> str:
        """Strip unified diff markers (+, -) from patch-derived code if present.

        If the code is already valid Python or does not contain diff markers,
        it returns the original stripped code.
        """
        if not raw_code:
            return ""

        # If it parses directly as Python, no cleaning required
        try:
            ast.parse(raw_code)
            return raw_code.strip()
        except SyntaxError:
            pass

        lines = raw_code.splitlines()
        cleaned_lines = []

        for line in lines:
            # Skip unified diff headers
            if cls.DIFF_HEADER_PATTERN.match(line):
                continue
            # Strip leading '+' indicator from additions in patch
            if line.startswith("+") and not line.startswith("+++"):
                cleaned_lines.append(line[1:])
            # Omit '-' deletion lines (keep only candidate code)
            elif line.startswith("-") and not line.startswith("---"):
                continue
            else:
                cleaned_lines.append(line)

        candidate = "\n".join(cleaned_lines).strip()
        return candidate

    @classmethod
    def validate_syntax(cls, code: str) -> Tuple[CodeSyntaxStatus, Optional[str], Optional[str]]:
        """Validate and classify candidate Python code string.

        Args:
            code: Source code candidate string.

        Returns:
            Tuple of (status, cleaned_code, error_message).
        """
        if not code or not code.strip():
            return CodeSyntaxStatus.EMPTY, None, "Code is empty or only whitespace."

        stripped = code.strip()

        # Check for HTML/XML or obvious non-code content
        if cls.HTML_OR_XML_PATTERN.search(stripped):
            return CodeSyntaxStatus.NON_CODE, None, "Content appears to be HTML/XML documentation."

        # First attempt: direct parse
        try:
            ast.parse(stripped)
            return CodeSyntaxStatus.VALID_PYTHON, stripped, None
        except SyntaxError as first_err:
            first_msg = f"{first_err.msg} (line {first_err.lineno})"
        except Exception as exc:
            return CodeSyntaxStatus.MALFORMED, None, f"Unexpected parse error: {exc}"

        # Second attempt: try cleaning diff artifacts if present
        cleaned = cls.clean_diff_markers(stripped)
        if cleaned and cleaned != stripped:
            try:
                ast.parse(cleaned)
                return CodeSyntaxStatus.VALID_PYTHON, cleaned, None
            except SyntaxError as second_err:
                second_msg = f"{second_err.msg} (line {second_err.lineno})"
                return (
                    CodeSyntaxStatus.INVALID_PYTHON,
                    None,
                    f"SyntaxError after diff cleaning: {second_msg}",
                )

        return CodeSyntaxStatus.INVALID_PYTHON, None, f"SyntaxError: {first_msg}"
