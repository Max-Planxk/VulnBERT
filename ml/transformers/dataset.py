"""PyTorch Dataset and DataLoader abstractions for vulnerability detection.

Enforces:
1. Strict metadata exclusion: Only raw/normalized source code is tokenized.
2. Binary target representation: SAFE = 0, VULNERABLE = 1.
3. Deterministic collation and device readiness.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from ml.experiments.data_loader import DatasetPartition
from ml.transformers.tokenizer import CodeTokenizer


class VulnerabilityCodeDataset(Dataset):
    """PyTorch Dataset wrapping source code strings and binary vulnerability targets."""

    def __init__(
        self,
        code_samples: Sequence[str],
        labels: Sequence[int],
        sample_ids: Sequence[str],
        tokenizer: CodeTokenizer,
        max_length: int = 256,
        padding: str = "max_length",
        truncation: bool = True,
    ) -> None:
        if not (len(code_samples) == len(labels) == len(sample_ids)):
            raise ValueError(
                f"Mismatched dataset lengths: code={len(code_samples)}, "
                f"labels={len(labels)}, sample_ids={len(sample_ids)}"
            )

        self.code_samples = list(code_samples)
        self.labels = [int(l) for l in labels]
        self.sample_ids = list(sample_ids)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding = padding
        self.truncation = truncation

    def __len__(self) -> int:
        return len(self.code_samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Return tokenized model inputs and target label.

        Strictly excludes any CVE, CWE, repository, commit, or pair metadata.
        """
        code = self.code_samples[idx]
        label = self.labels[idx]
        sample_id = self.sample_ids[idx]

        encoding = self.tokenizer.tokenize_code(
            code,
            max_length=self.max_length,
            padding=self.padding,
            truncation=self.truncation,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
            "sample_id": sample_id,
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collates a list of dataset items into batched PyTorch tensors."""
    input_ids = torch.stack([item["input_ids"] for item in batch])
    attention_mask = torch.stack([item["attention_mask"] for item in batch])
    labels = torch.stack([item["labels"] for item in batch])
    sample_ids = [item["sample_id"] for item in batch]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "sample_ids": sample_ids,
    }


def create_data_loaders(
    train_partition: DatasetPartition,
    val_partition: DatasetPartition,
    test_partition: DatasetPartition,
    control_partition: Optional[DatasetPartition],
    tokenizer: CodeTokenizer,
    max_length: int = 256,
    train_batch_size: int = 2,
    eval_batch_size: int = 4,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, Optional[DataLoader]]:
    """Construct PyTorch DataLoaders for all splits."""
    train_dataset = VulnerabilityCodeDataset(
        code_samples=train_partition.code,
        labels=train_partition.labels,
        sample_ids=train_partition.sample_ids,
        tokenizer=tokenizer,
        max_length=max_length,
    )

    val_dataset = VulnerabilityCodeDataset(
        code_samples=val_partition.code,
        labels=val_partition.labels,
        sample_ids=val_partition.sample_ids,
        tokenizer=tokenizer,
        max_length=max_length,
    )

    test_dataset = VulnerabilityCodeDataset(
        code_samples=test_partition.code,
        labels=test_partition.labels,
        sample_ids=test_partition.sample_ids,
        tokenizer=tokenizer,
        max_length=max_length,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    control_loader = None
    if control_partition is not None:
        control_dataset = VulnerabilityCodeDataset(
            code_samples=control_partition.code,
            labels=control_partition.labels,
            sample_ids=control_partition.sample_ids,
            tokenizer=tokenizer,
            max_length=max_length,
        )
        control_loader = DataLoader(
            control_dataset,
            batch_size=eval_batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    return train_loader, val_loader, test_loader, control_loader
