"""Dataset loader and integrity validator for Phase 3 experiments.

Enforces:
1. Complete separation of source code (X) from metadata (meta).
2. Explicit binary label mapping: SAFE = 0, VULNERABLE = 1.
3. Pre-flight integrity verification:
   - Verifies train/val/test parquet files exist.
   - Formally verifies zero repository overlap.
   - Verifies zero duplicate code hashes across partitions.
   - Verifies atomic pair co-assignment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import pandas as pd

# Centralized Label Mapping
LABEL_TO_INT: Dict[str, int] = {
    "SAFE": 0,
    "VULNERABLE": 1,
}
INT_TO_LABEL: Dict[int, str] = {v: k for k, v in LABEL_TO_INT.items()}


@dataclass
class DatasetPartition:
    """Encapsulates code inputs, integer targets, and isolated metadata for a split."""

    split_name: str
    code: List[str]
    labels: List[int]
    sample_ids: List[str]
    metadata: pd.DataFrame

    def __len__(self) -> int:
        return len(self.code)


class ExperimentDataLoader:
    """Loads and validates frozen dataset partitions for machine learning training."""

    def __init__(self, data_root: str = "data") -> None:
        self.data_root = Path(data_root)
        self.train_path = self.data_root / "train" / "dataset.parquet"
        self.val_path = self.data_root / "validation" / "dataset.parquet"
        self.test_path = self.data_root / "test" / "dataset.parquet"
        self.control_path = self.data_root / "test" / "synthetic_control" / "control_dataset.parquet"

    def verify_integrity(self) -> Dict[str, Any]:
        """Perform pre-flight verification on the frozen dataset.

        Raises:
            FileNotFoundError: If any partition file is missing.
            AssertionError: If repository leakage, hash overlap, or pair splitting occurs.
        """
        for p in [self.train_path, self.val_path, self.test_path]:
            if not p.exists():
                raise FileNotFoundError(f"Required frozen dataset partition missing: {p}")

        df_train = pd.read_parquet(self.train_path)
        df_val = pd.read_parquet(self.val_path)
        df_test = pd.read_parquet(self.test_path)

        train_repos = set(df_train["repository_id"].dropna())
        val_repos = set(df_val["repository_id"].dropna())
        test_repos = set(df_test["repository_id"].dropna())

        # 1. Repository Disjointness Check
        ov_tv = train_repos.intersection(val_repos)
        ov_tt = train_repos.intersection(test_repos)
        ov_vt = val_repos.intersection(test_repos)

        if ov_tv or ov_tt or ov_vt:
            raise AssertionError(
                f"Dataset integrity failure: Repository leakage detected! "
                f"Train/Val: {ov_tv}, Train/Test: {ov_tt}, Val/Test: {ov_vt}"
            )

        # 2. Hash Overlap Check
        train_hashes = set(df_train["code_hash_sha256"])
        val_hashes = set(df_val["code_hash_sha256"])
        test_hashes = set(df_test["code_hash_sha256"])

        h_tv = train_hashes.intersection(val_hashes)
        h_tt = train_hashes.intersection(test_hashes)
        h_vt = val_hashes.intersection(test_hashes)

        if h_tv or h_tt or h_vt:
            raise AssertionError(
                f"Dataset integrity failure: Code hash overlap detected across splits! "
                f"Train/Val: {len(h_tv)}, Train/Test: {len(h_tt)}, Val/Test: {len(h_vt)}"
            )

        # 3. Atomic Pair Co-assignment Check
        combined = pd.concat([df_train, df_val, df_test], ignore_index=True)
        id_to_split = dict(zip(combined["sample_id"], combined["split"]))

        for _, row in combined.iterrows():
            partner_id = row.get("paired_sample_id")
            if partner_id and partner_id in id_to_split:
                my_split = row.get("split")
                partner_split = id_to_split[partner_id]
                if my_split != partner_split:
                    raise AssertionError(
                        f"Dataset integrity failure: Atomic pair violation! Sample {row['sample_id']} "
                        f"is in split '{my_split}' while partner {partner_id} is in '{partner_split}'."
                    )

        return {
            "train_samples": len(df_train),
            "val_samples": len(df_val),
            "test_samples": len(df_test),
            "train_repos": len(train_repos),
            "val_repos": len(val_repos),
            "test_repos": len(test_repos),
            "zero_repo_leakage": True,
            "zero_hash_overlap": True,
            "atomic_pair_binding": True,
        }

    def _load_partition(self, path: Path, split_name: str) -> DatasetPartition:
        df = pd.read_parquet(path)
        code_list = df["code"].tolist()
        # Explicit binary mapping: True -> 1 (VULNERABLE), False -> 0 (SAFE)
        labels = [1 if is_vuln else 0 for is_vuln in df["is_vulnerable"]]
        sample_ids = df["sample_id"].tolist()

        # Metadata frame (exclude raw code to prevent inadvertent leakage into models)
        meta_df = df.drop(columns=["code"]).copy()

        return DatasetPartition(
            split_name=split_name,
            code=code_list,
            labels=labels,
            sample_ids=sample_ids,
            metadata=meta_df,
        )

    def load_all_splits(
        self,
    ) -> Tuple[DatasetPartition, DatasetPartition, DatasetPartition]:
        """Verify integrity and return (train, val, test) DatasetPartition objects."""
        self.verify_integrity()
        train_part = self._load_partition(self.train_path, "train")
        val_part = self._load_partition(self.val_path, "validation")
        test_part = self._load_partition(self.test_path, "test")
        return train_part, val_part, test_part

    def load_control_suite(self) -> DatasetPartition:
        """Load isolated synthetic control suite for separate sanity checking."""
        if not self.control_path.exists():
            raise FileNotFoundError(f"Synthetic control dataset not found at {self.control_path}")
        return self._load_partition(self.control_path, "synthetic_control")
