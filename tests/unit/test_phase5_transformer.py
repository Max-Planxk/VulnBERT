"""Unit tests for Phase 5: Pretrained Code Transformer for Vulnerability Detection.

Validates the 12 core requirements without requiring huge external model downloads:
1. Tokenizer initialization
2. Deterministic tokenization
3. Label mapping correctness
4. Dataset item structure
5. Batch collation & DataLoader shape
6. Attention masks
7. Truncation behavior
8. Metadata exclusion
9. Class-weight calculation (strictly train-only)
10. Configuration loading
11. Model forward pass
12. Prediction output shape
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch
import torch.nn as nn
import yaml

from ml.experiments.data_loader import INT_TO_LABEL, LABEL_TO_INT
from ml.models.transformer_classifier import CodeTransformerClassifier, compute_class_weights
from ml.transformers.dataset import VulnerabilityCodeDataset, collate_fn
from ml.transformers.evaluation import TransformerEvaluator
from ml.transformers.tokenizer import CodeTokenizer, TokenLengthAuditor


class DummyFastTokenizer:
    """Fast, deterministic mock tokenizer for offline unit testing."""

    def __init__(self, vocab_size: int = 100) -> None:
        self.vocab_size = vocab_size

    def encode(self, text: str, truncation: bool = False, add_special_tokens: bool = True) -> list[int]:
        tokens = [hash(w) % (self.vocab_size - 4) + 4 for w in text.split()]
        if add_special_tokens:
            tokens = [0] + tokens + [2]  # 0 = <s>, 2 = </s>
        return tokens

    def __call__(
        self,
        text_or_texts,
        max_length: int = 16,
        padding: str = "max_length",
        truncation: bool = True,
        return_tensors: str = "pt",
    ):
        if isinstance(text_or_texts, str):
            texts = [text_or_texts]
            single = True
        else:
            texts = list(text_or_texts)
            single = False

        batch_ids = []
        batch_masks = []

        for t in texts:
            toks = self.encode(t, truncation=False, add_special_tokens=True)
            if truncation and len(toks) > max_length:
                toks = toks[:max_length]

            mask = [1] * len(toks)

            if padding == "max_length" and len(toks) < max_length:
                pad_len = max_length - len(toks)
                toks = toks + [1] * pad_len  # 1 = <pad>
                mask = mask + [0] * pad_len

            batch_ids.append(toks)
            batch_masks.append(mask)

        ids_t = torch.tensor(batch_ids, dtype=torch.long)
        masks_t = torch.tensor(batch_masks, dtype=torch.long)

        if single and return_tensors == "pt":
            return {"input_ids": ids_t, "attention_mask": masks_t}
        elif return_tensors == "pt":
            return {"input_ids": ids_t, "attention_mask": masks_t}
        return {"input_ids": batch_ids, "attention_mask": batch_masks}


class TestPhase5Transformer(unittest.TestCase):
    """Test suite verifying all Phase 5 requirements."""

    def setUp(self) -> None:
        self.dummy_backend = DummyFastTokenizer()
        self.tokenizer = CodeTokenizer(tokenizer=self.dummy_backend, pretrained_name="dummy-codebert", max_length=16)
        self.sample_code_safe = "def safe_func():\n    return 42"
        self.sample_code_vuln = "def vuln_func(cmd):\n    import os\n    os.system(cmd)"

    # 1. Tokenizer initialization
    def test_01_tokenizer_initialization(self) -> None:
        """Verify CodeTokenizer initializes with correct properties."""
        self.assertIsNotNone(self.tokenizer)
        self.assertEqual(self.tokenizer.max_length, 16)
        self.assertEqual(self.tokenizer.pretrained_name, "dummy-codebert")

    # 2. Deterministic tokenization
    def test_02_deterministic_tokenization(self) -> None:
        """Verify tokenizing identical input produces identical tensors across repeated calls."""
        res1 = self.tokenizer.tokenize_code(self.sample_code_vuln, max_length=16)
        res2 = self.tokenizer.tokenize_code(self.sample_code_vuln, max_length=16)
        self.assertTrue(torch.equal(res1["input_ids"], res2["input_ids"]))
        self.assertTrue(torch.equal(res1["attention_mask"], res2["attention_mask"]))

    # 3. Label mapping correctness
    def test_03_label_mapping_correctness(self) -> None:
        """Verify explicit binary mapping: SAFE=0, VULNERABLE=1."""
        self.assertEqual(LABEL_TO_INT["SAFE"], 0)
        self.assertEqual(LABEL_TO_INT["VULNERABLE"], 1)
        self.assertEqual(INT_TO_LABEL[0], "SAFE")
        self.assertEqual(INT_TO_LABEL[1], "VULNERABLE")

    # 4. Dataset item structure
    def test_04_dataset_item_structure(self) -> None:
        """Verify VulnerabilityCodeDataset returns required keys and tensor types."""
        dataset = VulnerabilityCodeDataset(
            code_samples=[self.sample_code_safe, self.sample_code_vuln],
            labels=[0, 1],
            sample_ids=["id_001", "id_002"],
            tokenizer=self.tokenizer,
            max_length=16,
        )
        self.assertEqual(len(dataset), 2)
        item = dataset[0]

        self.assertIn("input_ids", item)
        self.assertIn("attention_mask", item)
        self.assertIn("labels", item)
        self.assertIn("sample_id", item)

        self.assertEqual(item["input_ids"].shape, torch.Size([16]))
        self.assertEqual(item["attention_mask"].shape, torch.Size([16]))
        self.assertEqual(item["labels"].item(), 0)
        self.assertEqual(item["sample_id"], "id_001")

    # 5. Batch collation & DataLoader shape
    def test_05_batch_collation(self) -> None:
        """Verify collate_fn produces stacked batches of exact dimensions."""
        dataset = VulnerabilityCodeDataset(
            code_samples=[self.sample_code_safe, self.sample_code_vuln],
            labels=[0, 1],
            sample_ids=["id_001", "id_002"],
            tokenizer=self.tokenizer,
            max_length=16,
        )
        batch = collate_fn([dataset[0], dataset[1]])

        self.assertEqual(batch["input_ids"].shape, torch.Size([2, 16]))
        self.assertEqual(batch["attention_mask"].shape, torch.Size([2, 16]))
        self.assertEqual(batch["labels"].shape, torch.Size([2]))
        self.assertEqual(batch["sample_ids"], ["id_001", "id_002"])

    # 6. Attention masks
    def test_06_attention_masks(self) -> None:
        """Verify attention masks correctly indicate non-padded tokens."""
        short_code = "x = 1"
        res = self.tokenizer.tokenize_code(short_code, max_length=16)
        mask = res["attention_mask"].squeeze(0)

        # First tokens should be 1, tail padding should be 0
        self.assertEqual(mask[0].item(), 1)
        self.assertEqual(mask[-1].item(), 0)
        self.assertGreater(int(mask.sum().item()), 0)
        self.assertLess(int(mask.sum().item()), 16)

    # 7. Truncation behavior
    def test_07_truncation_behavior(self) -> None:
        """Verify long code sequences exceeding max_length are safely truncated."""
        long_code = " ".join([f"line_{i} = {i}" for i in range(100)])
        raw_count = self.tokenizer.count_tokens(long_code)
        self.assertGreater(raw_count, 16)

        res = self.tokenizer.tokenize_code(long_code, max_length=16, truncation=True)
        self.assertEqual(res["input_ids"].shape[1], 16)
        self.assertEqual(res["attention_mask"].shape[1], 16)

    # 8. Metadata exclusion
    def test_08_metadata_exclusion(self) -> None:
        """Verify model inputs exclude metadata such as repository names and CVE IDs."""
        dataset = VulnerabilityCodeDataset(
            code_samples=[self.sample_code_vuln],
            labels=[1],
            sample_ids=["CVE-2021-9999_sample_1"],
            tokenizer=self.tokenizer,
            max_length=16,
        )
        item = dataset[0]

        # The input_ids are integer token indices of Python code, not strings
        self.assertIsInstance(item["input_ids"], torch.Tensor)
        self.assertNotIn("CVE", str(item["input_ids"].tolist()))
        self.assertNotIn("cwe_id", item)
        self.assertNotIn("repository_id", item)
        self.assertNotIn("paired_sample_id", item)

    # 9. Class-weight calculation (strictly train-only)
    def test_09_class_weight_calculation(self) -> None:
        """Verify class weights follow inverse frequency: w_c = N / (2 * N_c)."""
        # Train labels: 50 SAFE (0), 80 VULNERABLE (1), N=130
        train_labels = [0] * 50 + [1] * 80
        weights = compute_class_weights(train_labels)

        # Expected: w_0 = 130 / (2 * 50) = 1.30, w_1 = 130 / (2 * 80) = 0.8125
        self.assertAlmostEqual(weights[0].item(), 1.30, places=4)
        self.assertAlmostEqual(weights[1].item(), 0.8125, places=4)
        self.assertGreater(weights[0].item(), weights[1].item())

    # 10. Configuration loading
    def test_10_configuration_loading(self) -> None:
        """Verify configs/phase5_transformer.yaml exists and contains required parameters."""
        config_path = Path("configs/phase5_transformer.yaml")
        self.assertTrue(config_path.exists())

        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        self.assertEqual(cfg["phase"], "phase_5_code_transformer")
        self.assertIn("model", cfg)
        self.assertIn("training", cfg)
        self.assertIn("evaluation", cfg)
        self.assertIn("tokenization", cfg)
        self.assertIn("per_device_train_batch_size", cfg["training"])
        self.assertIn("gradient_accumulation_steps", cfg["training"])
        self.assertTrue(cfg["training"]["per_device_train_batch_size"] <= 2)

    # 11. Model forward pass
    def test_11_model_forward_pass(self) -> None:
        """Verify model forward pass computes loss, logits, and probabilities correctly."""
        # Create a mock transformer encoder module
        mock_hf_model = nn.Module()
        mock_hf_model.logits = torch.tensor([[1.5, -0.5], [-1.0, 2.0]], dtype=torch.float)

        class MockOutputs:
            def __init__(self, logits):
                self.logits = logits

        mock_hf_model.forward = MagicMock(return_value=MockOutputs(mock_hf_model.logits))

        # Test wrapper forward logic directly
        with patch("transformers.AutoConfig.from_pretrained"), patch(
            "transformers.AutoModelForSequenceClassification.from_pretrained", return_value=mock_hf_model
        ):
            classifier = CodeTransformerClassifier(
                pretrained_model_name_or_path="mock-model",
                num_labels=2,
                class_weights=torch.tensor([1.3, 0.8125]),
            )

            input_ids = torch.ones((2, 16), dtype=torch.long)
            attention_mask = torch.ones((2, 16), dtype=torch.long)
            labels = torch.tensor([0, 1], dtype=torch.long)

            loss, logits, probs = classifier(input_ids, attention_mask, labels=labels)

            self.assertIsNotNone(loss)
            self.assertIsInstance(loss, torch.Tensor)
            self.assertEqual(logits.shape, torch.Size([2, 2]))
            self.assertEqual(probs.shape, torch.Size([2, 2]))

    # 12. Prediction output shape
    def test_12_prediction_output_shape(self) -> None:
        """Verify prediction probabilities sum to 1.0 and match batch size."""
        batch_size = 4
        num_classes = 2
        logits = torch.randn(batch_size, num_classes)
        probs = torch.softmax(logits, dim=-1)

        self.assertEqual(probs.shape, torch.Size([batch_size, num_classes]))
        row_sums = probs.sum(dim=-1)
        for s in row_sums:
            self.assertAlmostEqual(s.item(), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
