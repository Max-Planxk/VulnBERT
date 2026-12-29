"""Domain models for security-relevant API registry."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Dict


class SecurityAPICategory(str, Enum):
    """Categorization of security-sensitive Python APIs."""

    COMMAND_EXECUTION = "command_execution"
    DYNAMIC_EXECUTION = "dynamic_execution"
    UNSAFE_DESERIALIZATION = "unsafe_deserialization"
    SQL_DATABASE = "sql_database"
    FILESYSTEM = "filesystem"
    WEAK_CRYPTOGRAPHY = "weak_cryptography"
    NETWORK_REQUESTS = "network_requests"


@dataclass(frozen=True)
class SecurityAPIDefinition:
    """Encapsulates metadata for a security-sensitive Python API pattern.

    IMPORTANT:
    The presence of an API is recorded purely as a structural/contextual feature.
    It does NOT imply that a code snippet is inherently vulnerable.
    """

    api: str
    category: SecurityAPICategory
    description: str
    feature_id: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize definition to dictionary."""
        d = asdict(self)
        d["category"] = self.category.value
        return d
