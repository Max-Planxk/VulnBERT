"""Repository-disjoint dataset splitting with atomic vulnerable/fixed pair binding.

Guarantees:
1. Strict repository disjointness: Repos(train) ∩ Repos(val) ∩ Repos(test) = ∅.
2. Atomic pair binding: paired_sample_id variants are never split across partitions.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import random
from typing import Dict, List, Set, Tuple

from ml.datasets.schema import NormalizedSample


@dataclass
class SplitMetrics:
    """Summary metrics of the repository-disjoint partition."""

    total_samples: int
    train_samples: int
    val_samples: int
    test_samples: int
    train_pct: float
    val_pct: float
    test_pct: float
    train_repos: int
    val_repos: int
    test_repos: int
    train_vuln_count: int
    train_safe_count: int
    val_vuln_count: int
    val_safe_count: int
    test_vuln_count: int
    test_safe_count: int


class RepositoryDisjointSplitter:
    """Partitions samples at the repository and atomic pair level."""

    def __init__(
        self,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_seed: int = 42,
    ) -> None:
        if round(train_ratio + val_ratio + test_ratio, 4) != 1.0:
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_seed = random_seed

    def split(
        self, samples: List[NormalizedSample]
    ) -> Tuple[List[NormalizedSample], List[NormalizedSample], List[NormalizedSample], SplitMetrics]:
        """Execute repository-disjoint split respecting atomic pair constraints.

        Returns:
            Tuple of (train_samples, val_samples, test_samples, SplitMetrics).
        """
        # Step 1: Group samples by atomic repository/project key
        repo_groups: Dict[str, List[NormalizedSample]] = defaultdict(list)
        sample_by_id = {s.sample_id: s for s in samples}

        # Build pair mapping to ensure paired samples are assigned the same group
        for sample in samples:
            # Group key prioritizes repository_id; fallback to cve_id or commit_hash
            group_key = (
                sample.repository_id
                or sample.cve_id
                or sample.commit_hash
                or f"single_{sample.sample_id}"
            )
            # If paired, normalize to a joint group key
            if sample.paired_sample_id and sample.paired_sample_id in sample_by_id:
                partner = sample_by_id[sample.paired_sample_id]
                partner_key = (
                    partner.repository_id
                    or partner.cve_id
                    or partner.commit_hash
                    or f"single_{partner.sample_id}"
                )
                group_key = min(group_key, partner_key)

            repo_groups[group_key].append(sample)

        # Step 2: Deterministic shuffle of repository groups
        rng = random.Random(self.random_seed)
        group_keys = sorted(repo_groups.keys())
        rng.shuffle(group_keys)

        total_samples_count = len(samples)
        target_train = int(total_samples_count * self.train_ratio)
        target_val = int(total_samples_count * self.val_ratio)

        train_samples: List[NormalizedSample] = []
        val_samples: List[NormalizedSample] = []
        test_samples: List[NormalizedSample] = []

        train_repo_set: Set[str] = set()
        val_repo_set: Set[str] = set()
        test_repo_set: Set[str] = set()

        # Step 3: Allocate entire repository groups to target partitions
        for k in group_keys:
            group = repo_groups[k]
            if len(train_samples) + len(group) <= target_train or (
                len(val_samples) >= target_val and len(test_samples) >= (total_samples_count - target_train - target_val)
            ):
                train_samples.extend(group)
                train_repo_set.add(k)
                for s in group:
                    s.split = "train"
            elif len(val_samples) + len(group) <= target_val:
                val_samples.extend(group)
                val_repo_set.add(k)
                for s in group:
                    s.split = "validation"
            else:
                test_samples.extend(group)
                test_repo_set.add(k)
                for s in group:
                    s.split = "test"

        # Step 4: Strict Formal Invariant Verification
        overlap_train_val = train_repo_set.intersection(val_repo_set)
        overlap_train_test = train_repo_set.intersection(test_repo_set)
        overlap_val_test = val_repo_set.intersection(test_repo_set)

        if overlap_train_val or overlap_train_test or overlap_val_test:
            raise AssertionError(
                f"Repository leakage detected! Overlaps: "
                f"Train/Val: {overlap_train_val}, "
                f"Train/Test: {overlap_train_test}, "
                f"Val/Test: {overlap_val_test}"
            )

        # Verify atomic pairs
        for s in samples:
            if s.paired_sample_id and s.paired_sample_id in sample_by_id:
                partner = sample_by_id[s.paired_sample_id]
                if s.split != partner.split:
                    raise AssertionError(
                        f"Atomic pair split violation: sample {s.sample_id} is in {s.split} "
                        f"while partner {partner.sample_id} is in {partner.split}!"
                    )

        # Compute metrics
        metrics = SplitMetrics(
            total_samples=len(samples),
            train_samples=len(train_samples),
            val_samples=len(val_samples),
            test_samples=len(test_samples),
            train_pct=round(len(train_samples) / len(samples) * 100, 2) if samples else 0.0,
            val_pct=round(len(val_samples) / len(samples) * 100, 2) if samples else 0.0,
            test_pct=round(len(test_samples) / len(samples) * 100, 2) if samples else 0.0,
            train_repos=len(train_repo_set),
            val_repos=len(val_repo_set),
            test_repos=len(test_repo_set),
            train_vuln_count=sum(1 for s in train_samples if s.is_vulnerable),
            train_safe_count=sum(1 for s in train_samples if not s.is_vulnerable),
            val_vuln_count=sum(1 for s in val_samples if s.is_vulnerable),
            val_safe_count=sum(1 for s in val_samples if not s.is_vulnerable),
            test_vuln_count=sum(1 for s in test_samples if s.is_vulnerable),
            test_safe_count=sum(1 for s in test_samples if not s.is_vulnerable),
        )

        return train_samples, val_samples, test_samples, metrics
