"""Pretrained Code Transformer Sequence Classifier for Vulnerability Detection.

Supports:
1. Hugging Face pretrained models (microsoft/codebert-base, graphcodebert, unixcoder).
2. Binary sequence classification (SAFE = 0, VULNERABLE = 1).
3. Class-weighted Cross-Entropy loss computed strictly from training labels.
4. Flexible CPU fallback and CUDA execution with mixed-precision support.
5. Save/load model checkpoints.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForSequenceClassification

logger = logging.getLogger(__name__)


def compute_class_weights(train_labels: Sequence[int], device: Optional[torch.device] = None) -> torch.Tensor:
    """Calculate balanced class weights strictly from training set labels.

    Formula:
        w_c = N / (C * N_c)
        where N = total training samples, C = number of classes (2), N_c = samples in class c.

    Ensures zero leakage by strictly requiring training partition labels only.
    """
    labels_arr = np.asarray(train_labels, dtype=int)
    n_samples = len(labels_arr)
    classes = np.unique(labels_arr)

    if len(classes) < 2:
        return torch.tensor([1.0, 1.0], dtype=torch.float, device=device)

    weights = []
    for c in [0, 1]:
        count = int(np.sum(labels_arr == c))
        if count == 0:
            w = 1.0
        else:
            w = float(n_samples / (2.0 * count))
        weights.append(w)

    weight_tensor = torch.tensor(weights, dtype=torch.float, device=device)
    logger.info(
        "Computed class weights from training labels: SAFE (0)=%.4f, VULNERABLE (1)=%.4f",
        weights[0],
        weights[1],
    )
    return weight_tensor


class CodeTransformerClassifier(nn.Module):
    """Transformer classifier wrapping Hugging Face sequence classification models."""

    def __init__(
        self,
        pretrained_model_name_or_path: str = "microsoft/codebert-base",
        num_labels: int = 2,
        class_weights: Optional[torch.Tensor] = None,
        classifier_dropout: Optional[float] = 0.1,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.model_name = pretrained_model_name_or_path
        self.num_labels = num_labels

        config = AutoConfig.from_pretrained(
            pretrained_model_name_or_path,
            num_labels=num_labels,
            finetuning_task="vulnerability-detection",
        )
        if classifier_dropout is not None and hasattr(config, "classifier_dropout"):
            config.classifier_dropout = classifier_dropout

        self.model = AutoModelForSequenceClassification.from_pretrained(
            pretrained_model_name_or_path,
            config=config,
        )

        if gradient_checkpointing and hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()

        self.register_buffer("class_weights", class_weights if class_weights is not None else None)

    def set_class_weights(self, class_weights: Optional[torch.Tensor]) -> None:
        """Update or register class weights buffer."""
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.clone().detach())
        else:
            self.class_weights = None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Forward pass through the transformer encoder and classification head.

        Returns:
            (loss, logits, probabilities)
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        logits = outputs.logits  # Shape: (batch_size, num_labels)
        probs = torch.softmax(logits, dim=-1)  # Shape: (batch_size, num_labels)

        loss = None
        if labels is not None:
            if self.class_weights is not None:
                loss_fct = nn.CrossEntropyLoss(weight=self.class_weights)
            else:
                loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        return loss, logits, probs

    def save_checkpoint(self, output_dir: Union[str, Path]) -> None:
        """Save model weights and configuration."""
        save_path = Path(output_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(save_path)
        if self.class_weights is not None:
            torch.save(self.class_weights, save_path / "class_weights.pt")

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint_dir: Union[str, Path],
        device: Optional[torch.device] = None,
    ) -> CodeTransformerClassifier:
        """Load fine-tuned model checkpoint."""
        load_path = Path(checkpoint_dir)
        weights_path = load_path / "class_weights.pt"
        class_weights = None
        if weights_path.exists():
            class_weights = torch.load(weights_path, map_location=device or "cpu")

        instance = cls(
            pretrained_model_name_or_path=str(load_path),
            class_weights=class_weights,
        )
        if device is not None:
            instance.to(device)
        return instance
