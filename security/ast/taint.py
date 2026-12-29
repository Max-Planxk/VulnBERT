"""Intra-procedural Abstract Syntax Tree (AST) Taint Analysis Engine for Python.

Traces dataflow from untrusted sources (function parameters, web request inputs, sys.argv)
through assignments, string concatenations, f-strings, and string formatting,
evaluating whether data reaches security-sensitive sinks without defensive sanitization.

Covers:
- CWE-89: SQL Injection (cursor.execute with interpolated/tainted query and missing parameters)
- CWE-78: Command Injection (subprocess with shell=True, os.system with tainted arguments)
- CWE-79: Cross-Site Scripting (render_template_string, mark_safe with tainted input)
- CWE-22: Path Traversal (open, os.remove with unsanitized file paths)
- CWE-94: Dynamic Code Execution (eval, exec with tainted strings)
"""

from __future__ import annotations

import ast
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from security.cwe.models import SeverityLevel
from security.static_analysis.models import FindingType, StaticFinding
from security.static_analysis.sanitizers import (
    SanitizerRegistry,
    default_sanitizer_registry,
    get_call_callee_name,
    is_parameterized_sql_call,
)

# Common request attribute patterns in web frameworks (Flask, Django, FastAPI)
REQUEST_SOURCE_NAMES: Set[str] = {
    "args",
    "form",
    "json",
    "values",
    "params",
    "data",
    "files",
    "headers",
    "cookies",
    "GET",
    "POST",
    "body",
}


@dataclass
class TaintState:
    """Tracks active tainted variables and their sanitized CWE dimensions."""

    # Variable name -> Set of CWE IDs for which the variable is currently TAINTED
    tainted_vars: Dict[str, Set[str]] = field(default_factory=dict)
    # Variable name -> Source name where taint originated (e.g., parameter or request.args)
    source_origins: Dict[str, str] = field(default_factory=dict)
    # Variable name -> Set of CWE IDs for which this variable has been neutralized by a sanitizer
    sanitized_cwes: Dict[str, Set[str]] = field(default_factory=dict)

    def mark_tainted(self, var_name: str, cwes: Set[str], origin: str) -> None:
        """Mark a variable as tainted for a set of CWE vulnerabilities."""
        if not var_name:
            return
        active_cwes = cwes - self.sanitized_cwes.get(var_name, set())
        if active_cwes:
            self.tainted_vars.setdefault(var_name, set()).update(active_cwes)
            self.source_origins.setdefault(var_name, origin)

    def is_tainted(self, var_name: str, cwe_id: str) -> bool:
        """Check if variable is actively tainted for a specific CWE."""
        if not var_name:
            return False
        if cwe_id in self.sanitized_cwes.get(var_name, set()):
            return False
        return cwe_id in self.tainted_vars.get(var_name, set())

    def mark_sanitized(self, var_name: str, cwe_id: str) -> None:
        """Record that a variable has been sanitized against a specific CWE."""
        if not var_name:
            return
        self.sanitized_cwes.setdefault(var_name, set()).add(cwe_id)
        if var_name in self.tainted_vars:
            self.tainted_vars[var_name].discard(cwe_id)


class ASTTaintVisitor(ast.NodeVisitor):
    """AST visitor executing intra-procedural taint propagation and sink verification."""

    ALL_CWES: Set[str] = {"CWE-89", "CWE-78", "CWE-79", "CWE-22", "CWE-94"}

    def __init__(
        self,
        code_lines: List[str],
        sanitizer_registry: SanitizerRegistry = default_sanitizer_registry,
    ) -> None:
        self.code_lines = code_lines
        self.sanitizers = sanitizer_registry
        self.state = TaintState()
        self.findings: List[StaticFinding] = []

    def _get_line_snippet(self, lineno: int) -> str:
        """Safely fetch source code line content by 1-indexed line number."""
        if 0 < lineno <= len(self.code_lines):
            return self.code_lines[lineno - 1].strip()
        return ""

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Seed function parameters as untrusted taint sources."""
        # Function parameters are the standard entry point for user input
        for arg in node.args.args:
            # 'self' and 'cls' are instance bindings, not untrusted input
            if arg.arg not in ("self", "cls"):
                self.state.mark_tainted(
                    arg.arg,
                    self.ALL_CWES,
                    origin=f"parameter '{arg.arg}'",
                )

        # Visit body
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        """Seed async function parameters as untrusted taint sources."""
        for arg in node.args.args:
            if arg.arg not in ("self", "cls"):
                self.state.mark_tainted(
                    arg.arg,
                    self.ALL_CWES,
                    origin=f"parameter '{arg.arg}'",
                )
        self.generic_visit(node)

    def _is_request_source(self, expr: ast.AST) -> bool:
        """Check if an expression accesses a web framework request object."""
        # e.g., request.args, request.form, request.json, request.GET
        if isinstance(expr, ast.Attribute):
            if isinstance(expr.value, ast.Name) and expr.value.id in ("request", "req"):
                return True
            if expr.attr in REQUEST_SOURCE_NAMES:
                return True
        elif isinstance(expr, ast.Call):
            # request.args.get(...) or request.form.get(...)
            func = expr.func
            if isinstance(func, ast.Attribute) and func.attr == "get":
                if self._is_request_source(func.value):
                    return True
        return False

    def _evaluate_expression_taint(self, expr: ast.AST) -> Tuple[Set[str], Optional[str]]:
        """Evaluate which CWE taints and origin apply to an expression."""
        cwes: Set[str] = set()
        origin: Optional[str] = None

        if isinstance(expr, ast.Name):
            for cwe in self.ALL_CWES:
                if self.state.is_tainted(expr.id, cwe):
                    cwes.add(cwe)
                    origin = self.state.source_origins.get(expr.id, f"variable '{expr.id}'")

        elif self._is_request_source(expr):
            cwes.update(self.ALL_CWES)
            origin = "HTTP request input"

        elif isinstance(expr, ast.JoinedStr):
            # f-string: inspect all interpolated values
            for part in expr.values:
                if isinstance(part, ast.FormattedValue):
                    sub_cwes, sub_origin = self._evaluate_expression_taint(part.value)
                    if sub_cwes:
                        cwes.update(sub_cwes)
                        origin = sub_origin or origin

        elif isinstance(expr, ast.BinOp):
            # Binary operations: '+' (concatenation) or '%' (string formatting)
            left_cwes, left_orig = self._evaluate_expression_taint(expr.left)
            right_cwes, right_orig = self._evaluate_expression_taint(expr.right)
            cwes.update(left_cwes)
            cwes.update(right_cwes)
            origin = left_orig or right_orig or origin

        elif isinstance(expr, ast.Call):
            callee = get_call_callee_name(expr)
            # Check if call is a known sanitizer
            sanitizer = self.sanitizers.get_sanitizer(callee)
            if sanitizer:
                # Sanitizer neutralizes specific CWEs
                sub_cwes = set()
                for arg in expr.args:
                    arg_cwes, _ = self._evaluate_expression_taint(arg)
                    sub_cwes.update(arg_cwes)
                # Remove sanitized CWEs from resulting taint
                cwes = sub_cwes - sanitizer.target_cwes
                origin = f"sanitized via {sanitizer.name}"
            elif callee.endswith(".format") or callee == "format":
                # '...'.format(user_input)
                for arg in expr.args:
                    arg_cwes, sub_orig = self._evaluate_expression_taint(arg)
                    if arg_cwes:
                        cwes.update(arg_cwes)
                        origin = sub_orig or origin
                for kw in expr.keywords:
                    arg_cwes, sub_orig = self._evaluate_expression_taint(kw.value)
                    if arg_cwes:
                        cwes.update(arg_cwes)
                        origin = sub_orig or origin
            else:
                # Ordinary function call: inspect arguments
                for arg in expr.args:
                    arg_cwes, sub_orig = self._evaluate_expression_taint(arg)
                    if arg_cwes:
                        cwes.update(arg_cwes)
                        origin = sub_orig or origin

        return cwes, origin

    def _is_expression_sanitized(self, expr: ast.AST, cwe_id: str) -> bool:
        """Check if an expression or its components have been sanitized for a specific CWE."""
        if isinstance(expr, ast.Name):
            return cwe_id in self.state.sanitized_cwes.get(expr.id, set())

        if isinstance(expr, ast.Call):
            callee = get_call_callee_name(expr)
            if self.sanitizers.is_sanitizer_for_cwe(callee, cwe_id):
                return True

        if isinstance(expr, ast.BinOp):
            return self._is_expression_sanitized(expr.left, cwe_id) or self._is_expression_sanitized(expr.right, cwe_id)

        if isinstance(expr, ast.JoinedStr):
            formatted_vals = [p.value for p in expr.values if isinstance(p, ast.FormattedValue)]
            if formatted_vals:
                return all(self._is_expression_sanitized(v, cwe_id) for v in formatted_vals)

        return False

    def visit_Assign(self, node: ast.Assign) -> None:
        """Track variable assignments and sanitizer applications."""
        cwes, origin = self._evaluate_expression_taint(node.value)

        # Mark targets sanitized if right-hand side has a sanitizer applied
        for cwe in self.ALL_CWES:
            if self._is_expression_sanitized(node.value, cwe):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.state.mark_sanitized(target.id, cwe)

        for target in node.targets:
            if isinstance(target, ast.Name):
                if cwes:
                    self.state.mark_tainted(target.id, cwes, origin or f"assignment '{target.id}'")

        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        """Inspect function calls for dangerous sinks."""
        callee = get_call_callee_name(node)
        lineno = getattr(node, "lineno", 1)
        snippet = self._get_line_snippet(lineno)

        # -------------------------------------------------------------
        # Sink 1: SQL Injection (CWE-89)
        # Sinks: cursor.execute, session.execute, engine.execute, raw, extra
        # -------------------------------------------------------------
        if any(sink in callee for sink in ("execute", "executemany", "executescript", "raw", "extra")):
            if node.args:
                sql_arg = node.args[0]
                is_param = is_parameterized_sql_call(node)
                is_sanitized = self._is_expression_sanitized(sql_arg, "CWE-89")
                is_constant = isinstance(sql_arg, ast.Constant)

                if not is_param and not is_sanitized and not is_constant:
                    is_interpolated = isinstance(sql_arg, (ast.JoinedStr, ast.BinOp))
                    cwes, origin = self._evaluate_expression_taint(sql_arg)

                    if is_interpolated or "CWE-89" in cwes:
                        self.findings.append(
                            StaticFinding(
                                finding_id=f"cwe-89-taint-{uuid.uuid4().hex[:8]}",
                                cwe_id="CWE-89",
                                cwe_name="Improper Neutralization of Special Elements used in an SQL Command ('SQL Injection')",
                                severity=SeverityLevel.HIGH,
                                confidence=0.95 if "CWE-89" in cwes else 0.85,
                                finding_type=FindingType.TAINT_SINK_FLOW,
                                rule_id="TAINT-SQL-UNPARAMETERIZED-SINK",
                                line_number=lineno,
                                snippet=snippet,
                                description=(
                                    f"SQL execution sink '{callee}' invokes dynamic query constructed with "
                                    f"{origin or 'untrusted/interpolated string'} without bound parameterization."
                                ),
                                remediation=(
                                    "Use parameterized query placeholders (?, %s, :param) and pass variables "
                                    "in the second argument tuple/dictionary. Never format variables directly into SQL queries."
                                ),
                                source_variable=origin,
                                sink_call=callee,
                                metadata={"is_parameterized": is_param, "callee": callee},
                            )
                        )

        # -------------------------------------------------------------
        # Sink 2: Command Injection (CWE-78)
        # Sinks: subprocess.run/Popen/call with shell=True, or os.system/popen
        # -------------------------------------------------------------
        if "subprocess" in callee or callee in ("os.system", "os.popen", "pty.spawn", "system", "popen"):
            has_shell_true = False
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    has_shell_true = True

            is_direct_shell = callee in ("os.system", "os.popen", "pty.spawn", "system", "popen")
            requires_shell_check = has_shell_true or is_direct_shell

            if requires_shell_check and node.args:
                cmd_arg = node.args[0]
                is_sanitized = self._is_expression_sanitized(cmd_arg, "CWE-78")
                is_constant = isinstance(cmd_arg, ast.Constant)

                if not is_sanitized and not is_constant:
                    cwes, origin = self._evaluate_expression_taint(cmd_arg)
                    is_dynamic = isinstance(cmd_arg, (ast.JoinedStr, ast.BinOp, ast.Name))

                    if ("CWE-78" in cwes) or is_dynamic:
                        self.findings.append(
                            StaticFinding(
                                finding_id=f"cwe-78-taint-{uuid.uuid4().hex[:8]}",
                                cwe_id="CWE-78",
                                cwe_name="Improper Neutralization of Special Elements used in an OS Command ('OS Command Injection')",
                                severity=SeverityLevel.CRITICAL,
                                confidence=0.96 if "CWE-78" in cwes else 0.88,
                                finding_type=FindingType.TAINT_SINK_FLOW,
                                rule_id="TAINT-CMD-SHELL-EXEC-SINK",
                                line_number=lineno,
                                snippet=snippet,
                                description=(
                                    f"OS command execution sink '{callee}' executes shell command containing "
                                    f"{origin or 'dynamically formatted variable'} with shell invocation enabled."
                                ),
                                remediation=(
                                    "Disable shell invocation (shell=False) and pass arguments as an explicit list "
                                    "(e.g., ['/bin/ping', '-c', '1', host]). If shell is strictly required, sanitize with shlex.quote()."
                                ),
                                source_variable=origin,
                                sink_call=callee,
                                metadata={"shell_enabled": requires_shell_check, "callee": callee},
                            )
                        )

        # -------------------------------------------------------------
        # Sink 3: Path Traversal (CWE-22)
        # Sinks: open, os.remove, os.unlink, shutil.rmtree, Path.read_text
        # -------------------------------------------------------------
        if callee in (
            "open",
            "io.open",
            "os.remove",
            "os.unlink",
            "os.rmdir",
            "shutil.rmtree",
            "send_file",
            "flask.send_file",
        ) or callee.endswith((".read_text", ".write_text", ".read_bytes", ".write_bytes")):
            if node.args:
                path_arg = node.args[0]
                is_sanitized = self._is_expression_sanitized(path_arg, "CWE-22")
                if not is_sanitized:
                    cwes, origin = self._evaluate_expression_taint(path_arg)
                    if "CWE-22" in cwes:
                        self.findings.append(
                            StaticFinding(
                                finding_id=f"cwe-22-taint-{uuid.uuid4().hex[:8]}",
                                cwe_id="CWE-22",
                                cwe_name="Improper Limitation of a Pathname to a Restricted Directory ('Path Traversal')",
                                severity=SeverityLevel.HIGH,
                                confidence=0.90,
                                finding_type=FindingType.TAINT_SINK_FLOW,
                                rule_id="TAINT-PATH-TRAVERSAL-SINK",
                                line_number=lineno,
                                snippet=snippet,
                                description=(
                                    f"Filesystem sink '{callee}' opens or modifies path originating from "
                                    f"{origin} without directory containment or filename sanitization."
                                ),
                                remediation=(
                                    "Validate path containment using Path.resolve() combined with Path.relative_to() "
                                    "or sanitize untrusted uploaded filenames using werkzeug.utils.secure_filename()."
                                ),
                                source_variable=origin,
                                sink_call=callee,
                                metadata={"callee": callee},
                            )
                        )

        # -------------------------------------------------------------
        # Sink 4: Cross-Site Scripting (CWE-79)
        # Sinks: render_template_string, mark_safe, Markup
        # -------------------------------------------------------------
        if any(sink in callee for sink in ("render_template_string", "mark_safe", "Markup")):
            if node.args:
                arg = node.args[0]
                is_sanitized = self._is_expression_sanitized(arg, "CWE-79")
                is_constant = isinstance(arg, ast.Constant)
                if not is_sanitized and not is_constant:
                    cwes, origin = self._evaluate_expression_taint(arg)
                    is_dynamic = isinstance(arg, (ast.JoinedStr, ast.BinOp, ast.Name))
                    if ("CWE-79" in cwes) or is_dynamic:
                        self.findings.append(
                            StaticFinding(
                                finding_id=f"cwe-79-taint-{uuid.uuid4().hex[:8]}",
                                cwe_id="CWE-79",
                                cwe_name="Improper Neutralization of Input During Web Page Generation ('Cross-site Scripting')",
                                severity=SeverityLevel.MEDIUM,
                                confidence=0.92 if "CWE-79" in cwes else 0.80,
                                finding_type=FindingType.TAINT_SINK_FLOW,
                                rule_id="TAINT-XSS-UNESCAPED-RENDER-SINK",
                                line_number=lineno,
                                snippet=snippet,
                                description=(
                                    f"Web template/HTML emission sink '{callee}' receives unescaped or tainted input "
                                    f"from {origin or 'dynamic string construction'} bypassing auto-escaping."
                                ),
                                remediation=(
                                    "Never construct HTML strings dynamically using f-strings or mark_safe(). "
                                    "Rely on standard Jinja template files with automatic contextual escaping, or escape with html.escape()."
                                ),
                                source_variable=origin,
                                sink_call=callee,
                                metadata={"callee": callee},
                            )
                        )

        # -------------------------------------------------------------
        # Sink 5: Dynamic Code Execution (CWE-94)
        # Sinks: eval, exec
        # -------------------------------------------------------------
        if callee in ("eval", "exec"):
            if node.args:
                arg = node.args[0]
                cwes, origin = self._evaluate_expression_taint(arg)
                is_literal = isinstance(arg, ast.Constant)
                if not is_literal:
                    self.findings.append(
                        StaticFinding(
                            finding_id=f"cwe-94-taint-{uuid.uuid4().hex[:8]}",
                            cwe_id="CWE-94",
                            cwe_name="Improper Control of Generation of Code ('Code Injection')",
                            severity=SeverityLevel.CRITICAL,
                            confidence=0.98 if "CWE-94" in cwes else 0.85,
                            finding_type=FindingType.DANGEROUS_API,
                            rule_id="TAINT-DYNAMIC-CODE-EXECUTION",
                            line_number=lineno,
                            snippet=snippet,
                            description=(
                                f"Dynamic code execution sink '{callee}' called with dynamic/tainted expression "
                                f"originating from {origin or 'variable expression'}."
                            ),
                            remediation=(
                                "Avoid eval() and exec() entirely. Use safe serialization parsers like json.loads() "
                                "or ast.literal_eval() for literals."
                            ),
                            source_variable=origin,
                            sink_call=callee,
                            metadata={"callee": callee},
                        )
                    )

        self.generic_visit(node)


class ASTTaintTracker:
    """Taint tracking analysis engine operating on Python source code."""

    def __init__(self, sanitizer_registry: SanitizerRegistry = default_sanitizer_registry) -> None:
        self.sanitizers = sanitizer_registry

    def scan(self, code: str) -> List[StaticFinding]:
        """Execute intra-procedural taint analysis across Python code snippet."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            # Code cannot be parsed into AST; caller should rely on regex scanner
            return []

        lines = code.splitlines()
        visitor = ASTTaintVisitor(lines, sanitizer_registry=self.sanitizers)
        visitor.visit(tree)
        return visitor.findings
