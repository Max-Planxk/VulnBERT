"""Training loop and checkpoint management for Phase 5 Transformer models.

Optimized for:
1. Low-memory hardware (NVIDIA RTX 3050 Laptop GPU, 6 GB VRAM).
2. Gradient accumulation and mixed precision (FP16/AMP).
3. Weight decay exclusion on bias and normalization layers.
4. Validation-driven checkpoint selection and early stopping.
5. CPU fallback capability.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from ml.models.transformer_classifier import CodeTransformerClassifier
from ml.transformers.evaluation import ModelEvaluationResult, TransformerEvaluator

logger = logging.getLogger(__name__)


@dataclass
class TrainingHistory:
    """Stores per-epoch training and validation trajectory."""

    epochs: List[int]
    train_loss: List[float]
    val_loss: List[float]
    val_accuracy: List[float]
    val_macro_f1: List[float]
    val_vulnerable_recall: List[float]
    val_false_positive_rate: List[float]
    val_false_negative_rate: List[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TransformerTrainer:
    """Orchestrates fine-tuning, validation evaluation, and checkpoint saving."""

    def __init__(
        self,
        model: CodeTransformerClassifier,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        output_dir: Union[str, Path] = "experiments/phase5",
        checkpoint_name: str = "codebert_seed42_best",
        learning_rate: float = 2.0e-5,
        num_epochs: int = 5,
        gradient_accumulation_steps: int = 4,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.1,
        max_grad_norm: float = 1.0,
        adam_epsilon: float = 1.0e-8,
        mixed_precision: bool = True,
        early_stopping: bool = True,
        early_stopping_metric: str = "macro_f1",
        early_stopping_patience: int = 3,
        early_stopping_mode: str = "max",
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.output_dir = Path(output_dir)
        self.checkpoint_dir = self.output_dir / "models" / checkpoint_name
        self.plots_dir = self.output_dir / "reports" / "plots"

        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.gradient_accumulation_steps = max(1, gradient_accumulation_steps)
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        self.max_grad_norm = max_grad_norm
        self.adam_epsilon = adam_epsilon
        self.mixed_precision = mixed_precision and (device.type == "cuda")

        self.early_stopping = early_stopping
        self.early_stopping_metric = early_stopping_metric
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_mode = early_stopping_mode

        self.model.to(self.device)

    def _build_optimizer_and_scheduler(self) -> Tuple[torch.optim.Optimizer, Any]:
        """Configure AdamW with decoupled weight decay and linear warmup schedule."""
        no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [
                    p for n, p in self.model.named_parameters()
                    if not any(nd in n for nd in no_decay) and p.requires_grad
                ],
                "weight_decay": self.weight_decay,
            },
            {
                "params": [
                    p for n, p in self.model.named_parameters()
                    if any(nd in n for nd in no_decay) and p.requires_grad
                ],
                "weight_decay": 0.0,
            },
        ]

        optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters,
            lr=self.learning_rate,
            eps=self.adam_epsilon,
        )

        steps_per_epoch = max(1, len(self.train_loader) // self.gradient_accumulation_steps)
        total_training_steps = steps_per_epoch * self.num_epochs
        num_warmup_steps = int(total_training_steps * self.warmup_ratio)

        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=total_training_steps,
        )

        return optimizer, scheduler

    def train(self) -> Tuple[CodeTransformerClassifier, ModelEvaluationResult, TrainingHistory]:
        """Execute full training loop with validation checkpoint selection."""
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

        optimizer, scheduler = self._build_optimizer_and_scheduler()
        scaler = torch.amp.GradScaler("cuda", enabled=self.mixed_precision)

        history = TrainingHistory(
            epochs=[],
            train_loss=[],
            val_loss=[],
            val_accuracy=[],
            val_macro_f1=[],
            val_vulnerable_recall=[],
            val_false_positive_rate=[],
            val_false_negative_rate=[],
        )

        best_score = -float("inf") if self.early_stopping_mode == "max" else float("inf")
        best_val_result: Optional[ModelEvaluationResult] = None
        patience_counter = 0

        logger.info(
            "Starting training: %d epochs, batch_size=%d, grad_accum=%d, mixed_precision=%s, device=%s",
            self.num_epochs,
            self.train_loader.batch_size,
            self.gradient_accumulation_steps,
            self.mixed_precision,
            self.device,
        )

        for epoch in range(1, self.num_epochs + 1):
            self.model.train()
            running_loss = 0.0
            optimizer.zero_grad()

            for step, batch in enumerate(self.train_loader):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                with torch.amp.autocast("cuda", enabled=self.mixed_precision):
                    loss, logits, probs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                    if loss is None:
                        raise RuntimeError("Model returned None for loss during training step.")
                    loss_scaled = loss / self.gradient_accumulation_steps

                scaler.scale(loss_scaled).backward()
                running_loss += loss.item()

                if (step + 1) % self.gradient_accumulation_steps == 0 or (step + 1) == len(self.train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad()

            epoch_train_loss = float(running_loss / len(self.train_loader))

            # Evaluate on validation split
            val_result = TransformerEvaluator.evaluate(
                model=self.model,
                data_loader=self.val_loader,
                device=self.device,
                split_name="validation",
                threshold=0.5,
            )

            # Record history
            history.epochs.append(epoch)
            history.train_loss.append(round(epoch_train_loss, 4))
            history.val_loss.append(val_result.loss)
            history.val_accuracy.append(val_result.metrics.accuracy)
            history.val_macro_f1.append(val_result.metrics.macro_f1)
            history.val_vulnerable_recall.append(val_result.metrics.vulnerability_recall)
            history.val_false_positive_rate.append(val_result.metrics.false_positive_rate)
            history.val_false_negative_rate.append(val_result.metrics.false_negative_rate)

            logger.info(
                "Epoch %d/%d: Train Loss=%.4f | Val Loss=%.4f | Val Macro-F1=%.4f | Val Vuln-Recall=%.4f | Val Acc=%.4f",
                epoch,
                self.num_epochs,
                epoch_train_loss,
                val_result.loss,
                val_result.metrics.macro_f1,
                val_result.metrics.vulnerability_recall,
                val_result.metrics.accuracy,
            )

            # Model selection logic
            current_score = (
                val_result.loss
                if self.early_stopping_metric == "loss"
                else getattr(val_result.metrics, self.early_stopping_metric, val_result.metrics.macro_f1)
            )

            is_better = (
                (current_score > best_score)
                if self.early_stopping_mode == "max"
                else (current_score < best_score)
            )

            if is_better:
                best_score = current_score
                best_val_result = val_result
                patience_counter = 0
                logger.info(
                    "Validation score improved (%.4f). Saving checkpoint to %s",
                    current_score,
                    self.checkpoint_dir,
                )
                self.model.save_checkpoint(self.checkpoint_dir)
            else:
                patience_counter += 1
                logger.info("Validation score did not improve. Patience: %d/%d", patience_counter, self.early_stopping_patience)
                if self.early_stopping and (patience_counter >= self.early_stopping_patience):
                    logger.info("Early stopping triggered at epoch %d.", epoch)
                    break

        # Save training history JSON
        history_path = self.output_dir / "results" / "training_history.json"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history.to_dict(), f, indent=2)

        # Generate plots
        self._plot_curves(history)

        # Reload best checkpoint for return
        logger.info("Loading best checkpoint from %s for final evaluation...", self.checkpoint_dir)
        best_model = CodeTransformerClassifier.load_checkpoint(self.checkpoint_dir, device=self.device)

        if best_val_result is None:
            best_val_result = val_result

        return best_model, best_val_result, history

    def _plot_curves(self, history: TrainingHistory) -> None:
        """Render loss and metric trajectory plots."""
        # 1. Loss curve
        plt.figure(figsize=(7, 5))
        plt.plot(history.epochs, history.train_loss, label="Train Loss", marker="o", color="#1f77b4")
        plt.plot(history.epochs, history.val_loss, label="Validation Loss", marker="s", color="#ff7f0e")
        plt.title("CodeBERT Vulnerability Detection: Loss Curves")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.savefig(self.plots_dir / "loss_curve.png", dpi=150)
        plt.close()

        # 2. Metric curves
        plt.figure(figsize=(7, 5))
        plt.plot(history.epochs, history.val_macro_f1, label="Val Macro-F1", marker="^", color="#2ca02c")
        plt.plot(history.epochs, history.val_vulnerable_recall, label="Val Vulnerability Recall", marker="D", color="#d62728")
        plt.plot(history.epochs, history.val_accuracy, label="Val Accuracy", marker="v", color="#9467bd")
        plt.title("CodeBERT Vulnerability Detection: Validation Metrics")
        plt.xlabel("Epoch")
        plt.ylabel("Score")
        plt.ylim(0.0, 1.05)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.savefig(self.plots_dir / "metric_curve.png", dpi=150)
        plt.close()
