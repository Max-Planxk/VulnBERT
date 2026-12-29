"""Tokenizer wrapper and token length auditing module for Phase 5.

Provides:
1. CodeTokenizer: Hugging Face tokenizer abstraction for source code models (CodeBERT).
2. TokenLengthAuditor: Token length distribution analysis across dataset partitions.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np


@dataclass
class TokenLengthStats:
    """Summary statistics for token sequence lengths."""

    sample_count: int
    min_length: int
    max_length: int
    mean_length: float
    median_length: float
    p90_length: float
    p95_length: float
    p99_length: float
    exceeding_128_count: int
    exceeding_128_pct: float
    exceeding_256_count: int
    exceeding_256_pct: float
    exceeding_512_count: int
    exceeding_512_pct: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert statistics to dictionary."""
        return asdict(self)


class CodeTokenizer:
    """Encapsulates Hugging Face tokenizer with source code preprocessing defaults."""

    def __init__(
        self,
        tokenizer: Any,
        pretrained_name: str = "microsoft/codebert-base",
        max_length: int = 256,
    ) -> None:
        self.tokenizer = tokenizer
        self.pretrained_name = pretrained_name
        self.max_length = max_length

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str = "microsoft/codebert-base",
        max_length: int = 256,
        **kwargs: Any,
    ) -> CodeTokenizer:
        """Load tokenizer from Hugging Face Hub or local path."""
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path, **kwargs)
        return cls(tokenizer=tokenizer, pretrained_name=pretrained_model_name_or_path, max_length=max_length)

    def count_tokens(self, code: str) -> int:
        """Calculate the unconstrained token count of raw source code without truncation."""
        if not code or not isinstance(code, str):
            return 0
        tokens = self.tokenizer.encode(code, truncation=False, add_special_tokens=True)
        return len(tokens)

    def tokenize_code(
        self,
        code: Union[str, Sequence[str]],
        max_length: Optional[int] = None,
        padding: Union[bool, str] = "max_length",
        truncation: bool = True,
        return_tensors: Optional[str] = "pt",
    ) -> Dict[str, Any]:
        """Tokenize source code into model inputs (input_ids, attention_mask)."""
        length = max_length if max_length is not None else self.max_length
        return self.tokenizer(
            code,
            max_length=length,
            padding=padding,
            truncation=truncation,
            return_tensors=return_tensors,
        )


class TokenLengthAuditor:
    """Audits token length distributions across dataset splits."""

    def __init__(self, tokenizer: CodeTokenizer) -> None:
        self.tokenizer = tokenizer

    def compute_stats(self, code_samples: Sequence[str]) -> TokenLengthStats:
        """Compute token length distribution statistics for a sequence of code samples."""
        if not code_samples:
            return TokenLengthStats(
                sample_count=0,
                min_length=0,
                max_length=0,
                mean_length=0.0,
                median_length=0.0,
                p90_length=0.0,
                p95_length=0.0,
                p99_length=0.0,
                exceeding_128_count=0,
                exceeding_128_pct=0.0,
                exceeding_256_count=0,
                exceeding_256_pct=0.0,
                exceeding_512_count=0,
                exceeding_512_pct=0.0,
            )

        lengths = [self.tokenizer.count_tokens(code) for code in code_samples]
        arr = np.asarray(lengths, dtype=float)
        n = len(lengths)

        c128 = int(np.sum(arr > 128))
        c256 = int(np.sum(arr > 256))
        c512 = int(np.sum(arr > 512))

        return TokenLengthStats(
            sample_count=n,
            min_length=int(np.min(arr)),
            max_length=int(np.max(arr)),
            mean_length=round(float(np.mean(arr)), 2),
            median_length=round(float(np.median(arr)), 2),
            p90_length=round(float(np.percentile(arr, 90)), 2),
            p95_length=round(float(np.percentile(arr, 95)), 2),
            p99_length=round(float(np.percentile(arr, 99)), 2),
            exceeding_128_count=c128,
            exceeding_128_pct=round(float(c128 / n * 100), 2),
            exceeding_256_count=c256,
            exceeding_256_pct=round(float(c256 / n * 100), 2),
            exceeding_512_count=c512,
            exceeding_512_pct=round(float(c512 / n * 100), 2),
        )

    def audit_all_splits(
        self,
        train_code: Sequence[str],
        val_code: Sequence[str],
        test_code: Sequence[str],
        control_code: Optional[Sequence[str]] = None,
        selected_max_length: int = 256,
        selection_rationale: str = "",
    ) -> Dict[str, Any]:
        """Perform comprehensive token audit across all dataset partitions."""
        train_stats = self.compute_stats(train_code)
        val_stats = self.compute_stats(val_code)
        test_stats = self.compute_stats(test_code)

        all_primary_code = list(train_code) + list(val_code) + list(test_code)
        overall_stats = self.compute_stats(all_primary_code)

        # Calculate truncation impact under selected_max_length
        all_lengths = np.asarray([self.tokenizer.count_tokens(c) for c in all_primary_code])
        truncated_count = int(np.sum(all_lengths > selected_max_length))
        truncated_pct = round(float(truncated_count / len(all_lengths) * 100), 2) if len(all_lengths) > 0 else 0.0

        audit_report: Dict[str, Any] = {
            "tokenizer": self.tokenizer.pretrained_name,
            "selected_max_length": selected_max_length,
            "truncation_summary": {
                "total_primary_samples": len(all_primary_code),
                "truncated_samples_count": truncated_count,
                "truncated_samples_pct": truncated_pct,
                "retained_complete_samples_pct": round(100.0 - truncated_pct, 2),
                "rationale": selection_rationale
                or (
                    f"Selected sequence length of {selected_max_length} retains {100.0 - truncated_pct:.1f}% "
                    f"of samples without truncation while fitting comfortably within the 6 GB VRAM budget "
                    f"of the NVIDIA RTX 3050 Laptop GPU."
                ),
            },
            "splits": {
                "train": train_stats.to_dict(),
                "validation": val_stats.to_dict(),
                "test": test_stats.to_dict(),
                "overall_primary": overall_stats.to_dict(),
            },
        }

        if control_code:
            control_stats = self.compute_stats(control_code)
            audit_report["splits"]["synthetic_control"] = control_stats.to_dict()

        return audit_report

    def save_report(self, report: Dict[str, Any], output_path: Union[str, Path]) -> None:
        """Save token length audit report to JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
