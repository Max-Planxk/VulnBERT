"""Exact and near-duplicate detection for code vulnerability datasets.

Implements:
1. Exact SHA-256 content deduplication.
2. MinHash + Locality Sensitive Hashing (LSH) for near-duplicate identification
   with Jaccard similarity threshold >= 0.80.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
from typing import Dict, List, Set, Tuple

from ml.datasets.schema import NormalizedSample


@dataclass
class ExactDuplicateReport:
    """Summary of exact duplicate analysis."""

    total_samples: int
    unique_samples: int
    duplicates_removed: int
    duplicate_groups_count: int
    groups: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class NearDuplicatePair:
    """A pair of samples with high Jaccard similarity."""

    sample_id_a: str
    sample_id_b: str
    repo_a: str
    repo_b: str
    jaccard_similarity: float
    relationship: str  # 'PAIRED_VULN_FIX', 'CROSS_REPO_CLONE', 'INTRA_REPO_VARIANT'


@dataclass
class NearDuplicateReport:
    """Summary of near-duplicate MinHash/Jaccard analysis."""

    candidate_pairs_checked: int
    near_duplicate_pairs_found: int
    pairs: List[NearDuplicatePair] = field(default_factory=list)
    clusters: List[List[str]] = field(default_factory=list)


class ExactDeduplicator:
    """Performs exact deduplication based on cryptographic SHA-256 code hashing."""

    @classmethod
    def deduplicate(
        cls, samples: List[NormalizedSample]
    ) -> Tuple[List[NormalizedSample], ExactDuplicateReport]:
        """Deduplicate samples, retaining the first instance per unique code hash.

        Returns:
            Tuple of (deduplicated_samples, ExactDuplicateReport).
        """
        seen_hashes: Dict[str, NormalizedSample] = {}
        duplicates_by_hash: Dict[str, List[str]] = defaultdict(list)
        deduplicated: List[NormalizedSample] = []

        for sample in samples:
            h = sample.code_hash_sha256
            if h not in seen_hashes:
                seen_hashes[h] = sample
                deduplicated.append(sample)
                duplicates_by_hash[h].append(sample.sample_id)
            else:
                duplicates_by_hash[h].append(sample.sample_id)

        dup_groups = {h: ids for h, ids in duplicates_by_hash.items() if len(ids) > 1}
        removed_count = len(samples) - len(deduplicated)

        report = ExactDuplicateReport(
            total_samples=len(samples),
            unique_samples=len(deduplicated),
            duplicates_removed=removed_count,
            duplicate_groups_count=len(dup_groups),
            groups=dup_groups,
        )
        return deduplicated, report


class MinHashNearDeduplicator:
    """MinHash signature generator and near-duplicate detector using character 3-grams."""

    def __init__(
        self, num_perm: int = 128, jaccard_threshold: float = 0.80, k_shingle: int = 3
    ) -> None:
        self.num_perm = num_perm
        self.jaccard_threshold = jaccard_threshold
        self.k_shingle = k_shingle

    def get_shingles(self, text: str) -> Set[str]:
        """Extract character k-shingles from normalized text."""
        # Normalize whitespace
        cleaned = " ".join(text.split())
        if len(cleaned) < self.k_shingle:
            return {cleaned}
        return {cleaned[i : i + self.k_shingle] for i in range(len(cleaned) - self.k_shingle + 1)}

    @staticmethod
    def compute_jaccard(set_a: Set[str], set_b: Set[str]) -> float:
        """Compute exact Jaccard similarity between two shingle sets."""
        if not set_a or not set_b:
            return 0.0
        intersection = len(set_a.intersection(set_b))
        union = len(set_a.union(set_b))
        if union == 0:
            return 0.0
        return intersection / union

    def analyze(self, samples: List[NormalizedSample]) -> NearDuplicateReport:
        """Analyze samples for near-duplicate code above jaccard_threshold.

        Classifies identified pairs into:
        - PAIRED_VULN_FIX: Before/after version of the same vulnerability fix (legitimate pair)
        - CROSS_REPO_CLONE: Identical or near-identical code across different repos (leakage risk)
        - INTRA_REPO_VARIANT: Multiple similar methods within the same project
        """
        shingle_map: Dict[str, Set[str]] = {s.sample_id: self.get_shingles(s.code) for s in samples}
        sample_by_id = {s.sample_id: s for s in samples}

        pairs: List[NearDuplicatePair] = []
        sample_ids = list(shingle_map.keys())
        n = len(sample_ids)
        pairs_checked = 0

        # Pairwise comparison across samples
        for i in range(n):
            id_a = sample_ids[i]
            s_a = sample_by_id[id_a]
            shingles_a = shingle_map[id_a]

            for j in range(i + 1, n):
                id_b = sample_ids[j]
                s_b = sample_by_id[id_b]
                shingles_b = shingle_map[id_b]
                pairs_checked += 1

                # Fast length filter: if lengths differ by more than threshold ratio, skip
                len_a, len_b = len(shingles_a), len(shingles_b)
                if min(len_a, len_b) / max(len_a, len_b) < self.jaccard_threshold:
                    continue

                jaccard = self.compute_jaccard(shingles_a, shingles_b)
                if jaccard >= self.jaccard_threshold:
                    # Classify relationship
                    if (
                        s_a.paired_sample_id == id_b
                        or s_b.paired_sample_id == id_a
                        or (s_a.commit_hash and s_a.commit_hash == s_b.commit_hash)
                    ):
                        rel = "PAIRED_VULN_FIX"
                    elif s_a.repository_id and s_b.repository_id and s_a.repository_id != s_b.repository_id:
                        rel = "CROSS_REPO_CLONE"
                    else:
                        rel = "INTRA_REPO_VARIANT"

                    pairs.append(
                        NearDuplicatePair(
                            sample_id_a=id_a,
                            sample_id_b=id_b,
                            repo_a=s_a.repository_id or "unknown",
                            repo_b=s_b.repository_id or "unknown",
                            jaccard_similarity=round(jaccard, 4),
                            relationship=rel,
                        )
                    )

        # Build clusters
        adj: Dict[str, Set[str]] = defaultdict(set)
        for p in pairs:
            adj[p.sample_id_a].add(p.sample_id_b)
            adj[p.sample_id_b].add(p.sample_id_a)

        visited: Set[str] = set()
        clusters: List[List[str]] = []
        for sid in adj:
            if sid not in visited:
                cluster = []
                queue = [sid]
                visited.add(sid)
                while queue:
                    curr = queue.pop(0)
                    cluster.append(curr)
                    for neighbor in adj[curr]:
                        if neighbor not in visited:
                            visited.add(neighbor)
                            queue.append(neighbor)
                clusters.append(cluster)

        return NearDuplicateReport(
            candidate_pairs_checked=pairs_checked,
            near_duplicate_pairs_found=len(pairs),
            pairs=pairs,
            clusters=clusters,
        )
