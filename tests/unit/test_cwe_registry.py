"""Unit tests for the CWE Registry and domain models."""

import unittest

from security.cwe import (
    CWE_REGISTRY,
    CWEMetadata,
    CWERegistry,
    SeverityLevel,
    VulnerabilityCategory,
    get_cwe_metadata,
)


class TestCWERegistry(unittest.TestCase):
    """Test suite verifying correctness, immutability, and retrieval behavior of CWERegistry."""

    EXPECTED_CWES = {
        "CWE-89": VulnerabilityCategory.SQL_INJECTION,
        "CWE-79": VulnerabilityCategory.CROSS_SITE_SCRIPTING,
        "CWE-78": VulnerabilityCategory.COMMAND_INJECTION,
        "CWE-22": VulnerabilityCategory.PATH_TRAVERSAL,
        "CWE-798": VulnerabilityCategory.HARDCODED_CREDENTIALS,
    }

    def test_target_cwes_exist(self) -> None:
        """Verify that all five initial target CWEs exist in the registry."""
        for cwe_id in self.EXPECTED_CWES:
            self.assertIn(cwe_id, CWE_REGISTRY, f"Expected {cwe_id} to be present in registry.")
            meta = CWE_REGISTRY.get(cwe_id)
            self.assertIsNotNone(meta, f"Registry failed to retrieve {cwe_id}.")
            self.assertEqual(meta.cwe_id, cwe_id)

    def test_expected_categories(self) -> None:
        """Verify that each target CWE maps to its designated VulnerabilityCategory."""
        for cwe_id, expected_category in self.EXPECTED_CWES.items():
            meta = CWE_REGISTRY.get_or_raise(cwe_id)
            self.assertEqual(
                meta.category,
                expected_category,
                f"{cwe_id} category mismatch: expected {expected_category}, got {meta.category}",
            )

    def test_cwe_uniqueness_and_count(self) -> None:
        """Verify that registered CWE identifiers are unique and count matches."""
        all_ids = CWE_REGISTRY.list_cwe_ids()
        self.assertEqual(len(all_ids), len(set(all_ids)), "Duplicate CWE IDs detected.")
        self.assertEqual(len(CWE_REGISTRY), 5, "Expected exactly 5 target CWEs in registry.")

    def test_required_metadata_non_empty(self) -> None:
        """Verify that all required metadata fields are populated and meaningful."""
        for meta in CWE_REGISTRY.list_all():
            self.assertTrue(meta.cwe_id.startswith("CWE-"), f"Malformed ID: {meta.cwe_id}")
            self.assertTrue(len(meta.name.strip()) > 0, f"Empty name in {meta.cwe_id}")
            self.assertTrue(
                len(meta.description.strip()) > 20, f"Description too short in {meta.cwe_id}"
            )
            self.assertIsInstance(meta.baseline_severity, SeverityLevel)
            self.assertTrue(len(meta.common_sources) > 0, f"No sources for {meta.cwe_id}")
            self.assertTrue(len(meta.common_sinks) > 0, f"No sinks for {meta.cwe_id}")
            self.assertTrue(len(meta.mitigations) > 0, f"No mitigations for {meta.cwe_id}")
            self.assertTrue(
                len(meta.detection_notes.strip()) > 10, f"No detection notes for {meta.cwe_id}"
            )

    def test_id_normalization(self) -> None:
        """Verify that lookups succeed regardless of case, whitespace, or missing prefix."""
        test_cases = [
            ("cwe-89", "CWE-89"),
            ("  CWE-89  ", "CWE-89"),
            ("89", "CWE-89"),
            ("cwe-798", "CWE-798"),
            ("798", "CWE-798"),
        ]
        for input_id, expected_norm in test_cases:
            meta = CWE_REGISTRY.get(input_id)
            self.assertIsNotNone(meta, f"Lookup failed for normalized input: '{input_id}'")
            self.assertEqual(meta.cwe_id, expected_norm)

    def test_invalid_cwe_lookup_fails_cleanly(self) -> None:
        """Verify that invalid CWE IDs return None on .get() and raise KeyError on .get_or_raise()."""
        invalid_ids = ["CWE-9999", "INVALID", "", "CWE-XYZ", "0000"]
        for invalid_id in invalid_ids:
            self.assertIsNone(CWE_REGISTRY.get(invalid_id))
            self.assertNotIn(invalid_id, CWE_REGISTRY)
            with self.assertRaises(KeyError):
                CWE_REGISTRY.get_or_raise(invalid_id)

    def test_get_by_category(self) -> None:
        """Verify category filtering returns the appropriate items."""
        sqli_entries = CWE_REGISTRY.get_by_category(VulnerabilityCategory.SQL_INJECTION)
        self.assertEqual(len(sqli_entries), 1)
        self.assertEqual(sqli_entries[0].cwe_id, "CWE-89")

        cred_entries = CWE_REGISTRY.get_by_category(VulnerabilityCategory.HARDCODED_CREDENTIALS)
        self.assertEqual(len(cred_entries), 1)
        self.assertEqual(cred_entries[0].cwe_id, "CWE-798")

    def test_to_dict_serialization(self) -> None:
        """Verify that CWEMetadata serializes cleanly into a standard dictionary."""
        meta = CWE_REGISTRY.get_or_raise("CWE-89")
        d = meta.to_dict()
        self.assertIsInstance(d, dict)
        self.assertEqual(d["cwe_id"], "CWE-89")
        self.assertEqual(d["category"], "SQL_INJECTION")
        self.assertEqual(d["baseline_severity"], "HIGH")
        self.assertIsInstance(d["common_sources"], list)
        self.assertIsInstance(d["common_sinks"], list)
        self.assertIsInstance(d["mitigations"], list)

    def test_duplicate_registration_rejected(self) -> None:
        """Verify that registering a duplicate CWE ID raises ValueError."""
        duplicate = CWEMetadata(
            cwe_id="CWE-89",
            name="Duplicate",
            description="Duplicate test",
            category=VulnerabilityCategory.SQL_INJECTION,
            baseline_severity=SeverityLevel.HIGH,
            common_sources=("source",),
            common_sinks=("sink",),
            mitigations=("mitigation",),
            detection_notes="notes",
        )
        custom_registry = CWERegistry()
        with self.assertRaises(ValueError):
            custom_registry.register(duplicate)

    def test_convenience_helper(self) -> None:
        """Verify top-level get_cwe_metadata helper mirrors registry output."""
        self.assertIs(get_cwe_metadata("CWE-78"), CWE_REGISTRY.get("CWE-78"))
        self.assertIsNone(get_cwe_metadata("CWE-NONEXISTENT"))


if __name__ == "__main__":
    unittest.main()
