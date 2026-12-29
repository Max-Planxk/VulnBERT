"""Centralized Security-Relevant Python API Registry.

Maintains a controlled catalog of security-sensitive standard library and third-party
API calls across 7 functional categories:
1. Command Execution
2. Dynamic Code Execution
3. Unsafe Deserialization
4. SQL / Database Interfaces
5. Filesystem Operations
6. Weak / Legacy Cryptography
7. Network / HTTP Requests

IMPORTANT:
These APIs are structural descriptors. Recording their presence or frequency
does NOT classify code as vulnerable.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set

from security.apis.models import SecurityAPICategory, SecurityAPIDefinition

_DEFAULT_SECURITY_APIS: List[SecurityAPIDefinition] = [
    # 1. Command Execution
    SecurityAPIDefinition(
        api="os.system",
        category=SecurityAPICategory.COMMAND_EXECUTION,
        description="Execute the command (a string) in a subshell.",
        feature_id="security_api_os_system",
    ),
    SecurityAPIDefinition(
        api="os.popen",
        category=SecurityAPICategory.COMMAND_EXECUTION,
        description="Open a pipe to or from command.",
        feature_id="security_api_os_popen",
    ),
    SecurityAPIDefinition(
        api="subprocess.run",
        category=SecurityAPICategory.COMMAND_EXECUTION,
        description="Run command with arguments and wait for completion.",
        feature_id="security_api_subprocess_run",
    ),
    SecurityAPIDefinition(
        api="subprocess.Popen",
        category=SecurityAPICategory.COMMAND_EXECUTION,
        description="Execute a child program in a new process.",
        feature_id="security_api_subprocess_popen",
    ),
    SecurityAPIDefinition(
        api="subprocess.call",
        category=SecurityAPICategory.COMMAND_EXECUTION,
        description="Run command with arguments, return exit code.",
        feature_id="security_api_subprocess_call",
    ),
    SecurityAPIDefinition(
        api="subprocess.check_output",
        category=SecurityAPICategory.COMMAND_EXECUTION,
        description="Run command with arguments and return its output.",
        feature_id="security_api_subprocess_check_output",
    ),
    SecurityAPIDefinition(
        api="subprocess.check_call",
        category=SecurityAPICategory.COMMAND_EXECUTION,
        description="Run command with arguments, raise on non-zero exit.",
        feature_id="security_api_subprocess_check_call",
    ),
    SecurityAPIDefinition(
        api="pty.spawn",
        category=SecurityAPICategory.COMMAND_EXECUTION,
        description="Spawn a process and connect its controlling terminal.",
        feature_id="security_api_pty_spawn",
    ),
    # 2. Dynamic Execution
    SecurityAPIDefinition(
        api="eval",
        category=SecurityAPICategory.DYNAMIC_EXECUTION,
        description="Evaluate the given Python expression string dynamically.",
        feature_id="security_api_eval",
    ),
    SecurityAPIDefinition(
        api="exec",
        category=SecurityAPICategory.DYNAMIC_EXECUTION,
        description="Execute dynamically constructed Python code.",
        feature_id="security_api_exec",
    ),
    SecurityAPIDefinition(
        api="compile",
        category=SecurityAPICategory.DYNAMIC_EXECUTION,
        description="Compile source string into a code or AST object.",
        feature_id="security_api_compile",
    ),
    SecurityAPIDefinition(
        api="__import__",
        category=SecurityAPICategory.DYNAMIC_EXECUTION,
        description="Invoked by import statement or programmatic module resolution.",
        feature_id="security_api_dunder_import",
    ),
    # 3. Unsafe Deserialization
    SecurityAPIDefinition(
        api="pickle.loads",
        category=SecurityAPICategory.UNSAFE_DESERIALIZATION,
        description="Read a pickled object hierarchy from a bytes object.",
        feature_id="security_api_pickle_loads",
    ),
    SecurityAPIDefinition(
        api="pickle.load",
        category=SecurityAPICategory.UNSAFE_DESERIALIZATION,
        description="Read a pickled object hierarchy from an open file.",
        feature_id="security_api_pickle_load",
    ),
    SecurityAPIDefinition(
        api="_pickle.loads",
        category=SecurityAPICategory.UNSAFE_DESERIALIZATION,
        description="C-accelerated pickle deserialization.",
        feature_id="security_api_c_pickle_loads",
    ),
    SecurityAPIDefinition(
        api="yaml.load",
        category=SecurityAPICategory.UNSAFE_DESERIALIZATION,
        description="Parse the first YAML document (unsafe if without Loader=SafeLoader).",
        feature_id="security_api_yaml_load",
    ),
    SecurityAPIDefinition(
        api="yaml.unsafe_load",
        category=SecurityAPICategory.UNSAFE_DESERIALIZATION,
        description="Explicitly unsafe PyYAML loader.",
        feature_id="security_api_yaml_unsafe_load",
    ),
    SecurityAPIDefinition(
        api="shelve.open",
        category=SecurityAPICategory.UNSAFE_DESERIALIZATION,
        description="Open a persistent dictionary backed by pickle.",
        feature_id="security_api_shelve_open",
    ),
    # 4. SQL / Database Interfaces
    SecurityAPIDefinition(
        api="cursor.execute",
        category=SecurityAPICategory.SQL_DATABASE,
        description="Execute a database operation or query.",
        feature_id="security_api_cursor_execute",
    ),
    SecurityAPIDefinition(
        api="cursor.executemany",
        category=SecurityAPICategory.SQL_DATABASE,
        description="Execute a database query against multiple parameter sequences.",
        feature_id="security_api_cursor_executemany",
    ),
    SecurityAPIDefinition(
        api="session.execute",
        category=SecurityAPICategory.SQL_DATABASE,
        description="SQLAlchemy session statement execution.",
        feature_id="security_api_session_execute",
    ),
    SecurityAPIDefinition(
        api="engine.execute",
        category=SecurityAPICategory.SQL_DATABASE,
        description="SQLAlchemy direct engine execution.",
        feature_id="security_api_engine_execute",
    ),
    SecurityAPIDefinition(
        api="objects.raw",
        category=SecurityAPICategory.SQL_DATABASE,
        description="Django raw SQL query execution.",
        feature_id="security_api_django_raw",
    ),
    # 5. Filesystem Operations
    SecurityAPIDefinition(
        api="open",
        category=SecurityAPICategory.FILESYSTEM,
        description="Standard built-in file open.",
        feature_id="security_api_builtin_open",
    ),
    SecurityAPIDefinition(
        api="os.open",
        category=SecurityAPICategory.FILESYSTEM,
        description="Low-level OS file descriptor open.",
        feature_id="security_api_os_open",
    ),
    SecurityAPIDefinition(
        api="pathlib.Path",
        category=SecurityAPICategory.FILESYSTEM,
        description="Object-oriented filesystem path constructor.",
        feature_id="security_api_pathlib_path",
    ),
    SecurityAPIDefinition(
        api="shutil.rmtree",
        category=SecurityAPICategory.FILESYSTEM,
        description="Recursively delete an entire directory tree.",
        feature_id="security_api_shutil_rmtree",
    ),
    SecurityAPIDefinition(
        api="os.remove",
        category=SecurityAPICategory.FILESYSTEM,
        description="Remove a file path.",
        feature_id="security_api_os_remove",
    ),
    SecurityAPIDefinition(
        api="os.chmod",
        category=SecurityAPICategory.FILESYSTEM,
        description="Change file permissions mode.",
        feature_id="security_api_os_chmod",
    ),
    # 6. Weak / Legacy Cryptography
    SecurityAPIDefinition(
        api="hashlib.md5",
        category=SecurityAPICategory.WEAK_CRYPTOGRAPHY,
        description="MD5 message digest constructor (vulnerable to collisions).",
        feature_id="security_api_hashlib_md5",
    ),
    SecurityAPIDefinition(
        api="hashlib.sha1",
        category=SecurityAPICategory.WEAK_CRYPTOGRAPHY,
        description="SHA-1 message digest constructor (vulnerable to collisions).",
        feature_id="security_api_hashlib_sha1",
    ),
    SecurityAPIDefinition(
        api="Crypto.Cipher.DES",
        category=SecurityAPICategory.WEAK_CRYPTOGRAPHY,
        description="Legacy 56-bit DES symmetric cipher.",
        feature_id="security_api_crypto_des",
    ),
    SecurityAPIDefinition(
        api="ARC4.new",
        category=SecurityAPICategory.WEAK_CRYPTOGRAPHY,
        description="Legacy RC4 stream cipher constructor.",
        feature_id="security_api_arc4_new",
    ),
    # 7. Network / HTTP Requests
    SecurityAPIDefinition(
        api="requests.get",
        category=SecurityAPICategory.NETWORK_REQUESTS,
        description="HTTP GET request via requests library.",
        feature_id="security_api_requests_get",
    ),
    SecurityAPIDefinition(
        api="requests.post",
        category=SecurityAPICategory.NETWORK_REQUESTS,
        description="HTTP POST request via requests library.",
        feature_id="security_api_requests_post",
    ),
    SecurityAPIDefinition(
        api="urllib.request.urlopen",
        category=SecurityAPICategory.NETWORK_REQUESTS,
        description="Open network URL resource via urllib standard library.",
        feature_id="security_api_urllib_urlopen",
    ),
]


class SecurityAPIRegistry:
    """Registry maintaining security-relevant API definitions and matchers."""

    def __init__(self, definitions: Optional[List[SecurityAPIDefinition]] = None) -> None:
        self._definitions = list(definitions or _DEFAULT_SECURITY_APIS)
        self._by_api: Dict[str, SecurityAPIDefinition] = {d.api: d for d in self._definitions}
        self._by_feature_id: Dict[str, SecurityAPIDefinition] = {
            d.feature_id: d for d in self._definitions
        }

    def register(self, definition: SecurityAPIDefinition) -> None:
        """Register a new API definition. Raises ValueError on duplicate."""
        if definition.api in self._by_api:
            raise ValueError(f"API already registered: '{definition.api}'")
        if definition.feature_id in self._by_feature_id:
            raise ValueError(f"Feature ID already registered: '{definition.feature_id}'")
        self._definitions.append(definition)
        self._by_api[definition.api] = definition
        self._by_feature_id[definition.feature_id] = definition

    def get(self, api_name: str) -> Optional[SecurityAPIDefinition]:
        """Lookup definition by API string (exact match or trailing suffix match)."""
        if api_name in self._by_api:
            return self._by_api[api_name]
        return None

    def match_call(self, dotted_name: str) -> Optional[SecurityAPIDefinition]:
        """Match a dotted callee expression against registered APIs.

        Handles exact matches (e.g. 'os.system') and suffix matches
        (e.g., 'self.cursor.execute' -> 'cursor.execute').
        """
        # Exact match
        if dotted_name in self._by_api:
            return self._by_api[dotted_name]

        # Suffix matching for object instances: e.g. db.cursor.execute -> cursor.execute
        parts = dotted_name.split(".")
        for i in range(1, len(parts)):
            suffix = ".".join(parts[i:])
            if suffix in self._by_api:
                return self._by_api[suffix]

        return None

    def all_definitions(self) -> List[SecurityAPIDefinition]:
        """Return all registered API definitions in deterministic order."""
        return list(self._definitions)

    def all_feature_ids(self) -> List[str]:
        """Return all feature IDs in deterministic order."""
        return [d.feature_id for d in self._definitions]

    def __len__(self) -> int:
        return len(self._definitions)


# Default global instance
default_security_api_registry = SecurityAPIRegistry()
