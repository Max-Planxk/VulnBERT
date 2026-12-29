"""AST-based structural and security-relevant feature extraction module for VulnBERT.

Extracts three feature groups from Python source code:
1. AST Node Distribution: Frequency of 46 distinct syntax node types (statements,
   expressions, control flow, declarations).
2. Code Complexity & Structure: LOC, AST tree depth, cyclomatic-like branch counts,
   nesting depth, and per-line normalization ratios.
3. Security-Relevant API Patterns: Frequency and category counts of security-sensitive
   calls (command execution, dynamic eval, unsafe deserialization, filesystem, crypto, db).

All extractors fail safely: syntax errors or empty inputs return consistent zero/default
vectors without crashing.
"""

from __future__ import annotations

import ast
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from security.apis.models import SecurityAPICategory
from security.apis.registry import SecurityAPIRegistry, default_security_api_registry

# Standard 46 AST node types to track
TRACKED_AST_NODE_TYPES: List[str] = [
    # Statements & Structure
    "FunctionDef",
    "AsyncFunctionDef",
    "ClassDef",
    "Return",
    "Assign",
    "AugAssign",
    "AnnAssign",
    "If",
    "For",
    "AsyncFor",
    "While",
    "Try",
    "ExceptHandler",
    "With",
    "AsyncWith",
    "Raise",
    "Assert",
    "Import",
    "ImportFrom",
    "Pass",
    "Break",
    "Continue",
    "Delete",
    "Global",
    "Nonlocal",
    "Expr",
    # Expressions & Operations
    "Call",
    "Attribute",
    "Subscript",
    "BinOp",
    "UnaryOp",
    "BoolOp",
    "Compare",
    "Lambda",
    "ListComp",
    "SetComp",
    "DictComp",
    "GeneratorExp",
    "Yield",
    "YieldFrom",
    "Await",
    "FormattedValue",
    "JoinedStr",
    "Constant",
    "Name",
    "List",
    "Tuple",
    "Set",
    "Dict",
]

# Block node types for structural nesting depth computation
BLOCK_NODE_TYPES: Tuple[type, ...] = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.With,
    ast.AsyncWith,
)


def get_callee_dotted_name(node: ast.AST) -> str:
    """Recursively resolve dotted callee expression from an AST node."""
    if isinstance(node, ast.Name):
        return node.id
    elif isinstance(node, ast.Attribute):
        parent = get_callee_dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def compute_ast_depth(node: ast.AST, current_depth: int = 1) -> int:
    """Compute maximum depth of the AST hierarchy."""
    max_d = current_depth
    for child in ast.iter_child_nodes(node):
        d = compute_ast_depth(child, current_depth + 1)
        if d > max_d:
            max_d = d
    return max_d


def compute_nesting_depth(node: ast.AST, current_depth: int = 0) -> int:
    """Compute maximum nesting depth of code blocks (functions, loops, branches, try)."""
    is_block = isinstance(node, BLOCK_NODE_TYPES)
    next_depth = current_depth + (1 if is_block else 0)
    max_d = next_depth
    for child in ast.iter_child_nodes(node):
        d = compute_nesting_depth(child, next_depth)
        if d > max_d:
            max_d = d
    return max_d


class PythonASTFeatureExtractor:
    """Extracts deterministic AST, complexity, and security API features from Python code."""

    def __init__(
        self,
        api_registry: Optional[SecurityAPIRegistry] = None,
        include_ast_nodes: bool = True,
        include_complexity: bool = True,
        include_security_apis: bool = True,
    ) -> None:
        self.api_registry = api_registry or default_security_api_registry
        self.include_ast_nodes = include_ast_nodes
        self.include_complexity = include_complexity
        self.include_security_apis = include_security_apis

        self.ast_node_feature_names: List[str] = [
            f"ast_node_{nt}" for nt in TRACKED_AST_NODE_TYPES
        ]
        self.complexity_feature_names: List[str] = [
            "lines_of_code",
            "total_ast_nodes",
            "max_ast_depth",
            "branch_count",
            "cyclomatic_complexity",
            "total_calls",
            "total_exceptions",
            "max_nesting_depth",
            "calls_per_line",
            "branches_per_line",
            "ast_nodes_per_line",
            "exceptions_per_line",
        ]

        # Security API features: one per registered API, one total, and one per category
        self.security_api_feature_names: List[str] = list(self.api_registry.all_feature_ids())
        self.security_category_feature_names: List[str] = [
            f"security_cat_{cat.value}" for cat in SecurityAPICategory
        ]
        self.security_summary_feature_names: List[str] = [
            "total_security_api_calls",
        ]

        # Compile full feature names list
        self.feature_names: List[str] = []
        if self.include_ast_nodes:
            self.feature_names.extend(self.ast_node_feature_names)
        if self.include_complexity:
            self.feature_names.extend(self.complexity_feature_names)
        if self.include_security_apis:
            self.feature_names.extend(self.security_api_feature_names)
            self.feature_names.extend(self.security_category_feature_names)
            self.feature_names.extend(self.security_summary_feature_names)

        # Failure flag
        self.feature_names.append("ast_parse_error")

    def get_feature_names(self) -> List[str]:
        """Return the fixed list of feature names in deterministic order."""
        return list(self.feature_names)

    def get_feature_schema(self) -> List[Dict[str, str]]:
        """Return machine-readable feature schema metadata for documentation/manifest."""
        schema: List[Dict[str, str]] = []
        for name in self.feature_names:
            if name.startswith("ast_node_"):
                node_type = name.replace("ast_node_", "")
                schema.append({
                    "name": name,
                    "type": "integer",
                    "description": f"Occurrences of {node_type} nodes in Python AST",
                    "source": "python_ast_node",
                })
            elif name in self.complexity_feature_names:
                f_type = "float" if "per_line" in name else "integer"
                schema.append({
                    "name": name,
                    "type": f_type,
                    "description": f"Code complexity metric: {name.replace('_', ' ')}",
                    "source": "code_complexity",
                })
            elif name.startswith("security_api_"):
                api_def = self.api_registry._by_feature_id.get(name)
                desc = api_def.description if api_def else "Security API invocation"
                schema.append({
                    "name": name,
                    "type": "integer",
                    "description": desc,
                    "source": "security_api_registry",
                })
            elif name.startswith("security_cat_"):
                cat_name = name.replace("security_cat_", "")
                schema.append({
                    "name": name,
                    "type": "integer",
                    "description": f"Total security API calls in category '{cat_name}'",
                    "source": "security_api_category",
                })
            elif name == "total_security_api_calls":
                schema.append({
                    "name": name,
                    "type": "integer",
                    "description": "Total security-relevant API invocations detected",
                    "source": "security_api_summary",
                })
            elif name == "ast_parse_error":
                schema.append({
                    "name": name,
                    "type": "integer",
                    "description": "Binary flag indicating whether AST parsing failed (1=error, 0=clean)",
                    "source": "ast_parser_health",
                })
            else:
                schema.append({
                    "name": name,
                    "type": "float",
                    "description": "Structural source code feature",
                    "source": "structural_analysis",
                })
        return schema

    def extract_features(self, code: str) -> Dict[str, float]:
        """Extract all configured structural, complexity, and API features for a snippet."""
        features: Dict[str, float] = {name: 0.0 for name in self.feature_names}

        # Handle empty/whitespace code
        if not code or not code.strip():
            return features

        try:
            tree = ast.parse(code)
        except Exception:
            # Safe failure: record error flag, leave other features at zero
            features["ast_parse_error"] = 1.0
            return features

        # Compute lines of code (non-empty)
        non_empty_lines = [line for line in code.splitlines() if line.strip()]
        loc = max(len(non_empty_lines), 1)

        # 1. AST Node Counts & Security API Detection via Node Traversal
        node_counts: Dict[str, int] = {nt: 0 for nt in TRACKED_AST_NODE_TYPES}
        api_counts: Dict[str, int] = {fid: 0 for fid in self.security_api_feature_names}
        cat_counts: Dict[str, int] = {f"security_cat_{c.value}": 0 for c in SecurityAPICategory}
        total_nodes = 0
        total_calls = 0
        total_exceptions = 0
        total_sec_calls = 0

        for node in ast.walk(tree):
            total_nodes += 1
            node_type = type(node).__name__
            if node_type in node_counts:
                node_counts[node_type] += 1

            if isinstance(node, (ast.ExceptHandler, ast.Raise)):
                total_exceptions += 1

            if isinstance(node, ast.Call):
                total_calls += 1
                callee_str = get_callee_dotted_name(node.func)
                if callee_str:
                    matched_api = self.api_registry.match_call(callee_str)
                    if matched_api:
                        api_counts[matched_api.feature_id] += 1
                        cat_counts[f"security_cat_{matched_api.category.value}"] += 1
                        total_sec_calls += 1

        # 2. Structural & Complexity Computations
        ast_depth = compute_ast_depth(tree)
        nesting_depth = compute_nesting_depth(tree)
        branches = (
            node_counts.get("If", 0)
            + node_counts.get("For", 0)
            + node_counts.get("AsyncFor", 0)
            + node_counts.get("While", 0)
            + node_counts.get("ExceptHandler", 0)
            + node_counts.get("ListComp", 0)
            + node_counts.get("SetComp", 0)
            + node_counts.get("DictComp", 0)
            + node_counts.get("GeneratorExp", 0)
        )
        cyclomatic = branches + 1

        # Populate features dictionary
        if self.include_ast_nodes:
            for nt, count in node_counts.items():
                features[f"ast_node_{nt}"] = float(count)

        if self.include_complexity:
            features["lines_of_code"] = float(loc)
            features["total_ast_nodes"] = float(total_nodes)
            features["max_ast_depth"] = float(ast_depth)
            features["branch_count"] = float(branches)
            features["cyclomatic_complexity"] = float(cyclomatic)
            features["total_calls"] = float(total_calls)
            features["total_exceptions"] = float(total_exceptions)
            features["max_nesting_depth"] = float(nesting_depth)
            features["calls_per_line"] = round(float(total_calls / loc), 4)
            features["branches_per_line"] = round(float(branches / loc), 4)
            features["ast_nodes_per_line"] = round(float(total_nodes / loc), 4)
            features["exceptions_per_line"] = round(float(total_exceptions / loc), 4)

        if self.include_security_apis:
            for fid, count in api_counts.items():
                features[fid] = float(count)
            for ckey, count in cat_counts.items():
                features[ckey] = float(count)
            features["total_security_api_calls"] = float(total_sec_calls)

        features["ast_parse_error"] = 0.0
        return features

    def transform(self, codes: List[str]) -> np.ndarray:
        """Extract features across a batch of source code strings into a 2D NumPy array."""
        matrix = np.zeros((len(codes), len(self.feature_names)), dtype=np.float32)
        for i, code in enumerate(codes):
            feat_dict = self.extract_features(code)
            for j, fname in enumerate(self.feature_names):
                matrix[i, j] = feat_dict[fname]
        return matrix
