# VulnBERT Phase 3 — Classical Machine Learning Baselines Report

**Document Status:** COMPLETE & VERIFIED  
**Phase:** 3 — Classical Machine Learning Baselines  
**Timestamp:** 2026-09-26T22:52:20Z  
**Execution Environment:** Linux x86_64, Python 3.11.16, scikit-learn 1.9.1, NumPy 2.4.6, pandas 3.0.6, joblib 1.6.0  
**Deterministic Random Seed:** `42`  

---

## 1. Objective

Phase 3 establishes rigorous, scientifically defensible classical machine learning baselines for Python source code vulnerability detection. Prior to training deep transformer models (such as CodeBERT in Phase 4), classical statistical models (Logistic Regression, Linear Support Vector Machines, and Random Forest ensembles over token and subword n-gram TF-IDF representations) must be evaluated.

These baselines serve three vital engineering and scientific functions:
1. **Defensible Benchmark:** Quantify the predictive capacity of surface-level lexical tokens and character fragments before introducing high-capacity deep neural networks.
2. **Leakage & Pipeline Hardening:** Stress-test the repository-disjoint partition invariants and train-only preprocessing transformations within coupled scikit-learn `Pipeline` objects.
3. **Domain Diagnostic:** Dissect false negative (missed vulnerability) and false positive (developer alarm) patterns to reveal where syntax-only representations fail and deep semantic/graph representations are strictly required.

---

## 2. Dataset & Integrity Status

Phase 3 operates under an **absolute dataset freeze** using the finalized Phase 2 artifacts:

```text
Total Normalized Samples: 187
SAFE:                      70 (37.43%)
VULNERABLE:               117 (62.57%)
Total Repositories:       123
```

### Partition Distribution (Strictly Disjoint by Repository)

| Partition | Total Samples | Repositories | SAFE Samples | VULNERABLE Samples |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 130 | 82 | 50 (38.5%) | 80 (61.5%) |
| **Validation** | 28 | 19 | 9 (32.1%) | 19 (67.9%) |
| **Test** | 29 | 22 | 11 (37.9%) | 18 (62.1%) |
| **Synthetic Control (Sanity Check)** | 10 | N/A (Isolated) | 5 (50.0%) | 5 (50.0%) |

### Pre-Flight Integrity Invariants Verified Programmatically
Before model training, [`ExperimentDataLoader.verify_integrity()`](file:///home/manas/Projects/vulnbert/ml/experiments/data_loader.py) executed and confirmed:
- `Repos(train) ∩ Repos(validation) = ∅` (0 overlapping repositories)
- `Repos(train) ∩ Repos(test) = ∅` (0 overlapping repositories)
- `Repos(validation) ∩ Repos(test) = ∅` (0 overlapping repositories)
- `Hashes(train) ∩ Hashes(val) ∩ Hashes(test) = ∅` (0 exact code hash collisions across splits)
- **Atomic Pair Binding:** 100% of vulnerable/fixed code pairs are atomically assigned to the same partition.

---

## 3. Anti-Leakage Protocol

To ensure strict scientific validity:
1. **Train-Only Preprocessing:** TF-IDF vectorizers are fitted **strictly on training code** (`X_train`). The validation and test splits are strictly transformed using the fitted training vectorizer (`vectorizer.transform()`) through scikit-learn `Pipeline` instances.
2. **Metadata Isolation:** Metadata columns (`cve_id`, `repository_id`, `commit_hash`, `cwe_id`, `paired_sample_id`, `code_hash_sha256`) are quarantined in an isolated DataFrame and never passed to the vectorizer or model.
3. **Untouched Test Set Discipline:** Model configurations were compared and frozen on the validation set. The test set was evaluated **exactly once** on the frozen pipelines.
4. **Synthetic Control Quarantine:** The synthetic control dataset (`data/test/synthetic_control/control_dataset.parquet`) was evaluated in complete isolation as an external sanity check and never mixed with train/val/test data.

---

## 4. Feature Engineering

Two distinct, non-overlapping TF-IDF representations were constructed:

### A. Word-Level TF-IDF (`word_tfidf`)
- **Analyzer:** `word`
- **N-gram Range:** `(1, 2)` (unigrams and bigrams)
- **Token Pattern:** `r"(?u)\b\w+\b|[^\w\s]"` — custom regex designed to retain language keywords, identifiers, and syntax symbols (e.g., `+`, `(`, `)`, `;`, `/`, `*`, `!`).
- **Min Document Frequency (`min_df`):** `2`
- **Sublinear TF Scaling:** `True` ($1 + \log(\text{tf})$ to prevent high-frequency loop repetition from dominating).
- **Active Fitted Vocabulary:** `1,078` features.

### B. Character-Level TF-IDF (`char_tfidf`)
- **Analyzer:** `char`
- **N-gram Range:** `(3, 5)` (3-character to 5-character sequences).
- **Min Document Frequency (`min_df`):** `2`
- **Sublinear TF Scaling:** `True`.
- **Active Fitted Vocabulary:** `8,517` features.

---

## 5. Model Implementations & Configurations

All models use a deterministic random seed (`42`):

1. **Majority Class Baseline (`DummyClassifier`):**
   - Strategy: `most_frequent` (predicts class `1` [VULNERABLE]).
   - Serves as the zero-intelligence reference point.
2. **Logistic Regression (`LogisticRegression`):**
   - `C = 1.0`, `solver = "lbfgs"`, `max_iter = 2000`, `class_weight = "balanced"`.
3. **Linear Support Vector Machine (`LinearSVC`):**
   - `C = 1.0`, `dual = "auto"`, `max_iter = 2000`, `class_weight = "balanced"`.
4. **Random Forest (`RandomForestClassifier`):**
   - `n_estimators = 300`, `max_depth = None`, `class_weight = "balanced"`, `n_jobs = -1`.

---

## 6. Evaluation Metrics

Metrics are defined for binary target encoding ($0 = \text{SAFE}$, $1 = \text{VULNERABLE}$):

- **Accuracy:** $\frac{TP + TN}{TP + TN + FP + FN}$
- **Precision:** $\frac{TP}{TP + FP}$ (Positive predictive value for vulnerabilities)
- **Recall (Vulnerability Recall / Sensitivity):** $\frac{TP}{TP + FN}$ (Detection rate of real vulnerabilities)
- **F1-Score:** $2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$
- **Macro F1:** Unweighted mean of SAFE F1 and VULNERABLE F1.
- **Weighted F1:** F1 weighted by true class prevalence.
- **False Negative Rate (FNR):** $\frac{FN}{FN + TP}$ — **Primary cybersecurity risk metric** (proportion of actual vulnerabilities that slipped through undetected).
- **False Positive Rate (FPR):** $\frac{FP}{FP + TN}$ — Developer friction metric (proportion of benign functions incorrectly flagged).

---

## 7. Measured Benchmark Results

All values represent actual measured metrics from [`experiments/phase3/results/results.json`](file:///home/manas/Projects/vulnbert/experiments/phase3/results/results.json).

### Phase 3A: Validation Set Comparison ($N = 28$, SAFE=9, VULNERABLE=19)

| Experiment ID | Features | Model | Accuracy | Precision | Recall | F1 | Macro F1 | FNR | FPR |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `word_tfidf_majority` | Word (1-2) | Majority | 0.6786 | 0.6786 | 1.0000 | 0.8085 | 0.4043 | 0.0000 | 1.0000 |
| `word_tfidf_logistic_regression` | Word (1-2) | LogReg | 0.7500 | 0.9286 | 0.6842 | 0.7879 | 0.7418 | 0.3158 | 0.1111 |
| `word_tfidf_linear_svm` | Word (1-2) | Linear SVC | 0.6786 | 0.8571 | 0.6316 | 0.7273 | 0.6680 | 0.3684 | 0.2222 |
| `word_tfidf_random_forest` | Word (1-2) | Rand Forest | 0.8571 | 0.8947 | 0.8947 | 0.8947 | 0.8363 | 0.1053 | 0.2222 |
| `char_tfidf_logistic_regression` | Char (3-5) | LogReg | 0.7143 | 0.8235 | 0.7368 | 0.7778 | 0.6889 | 0.2632 | 0.3333 |
| `char_tfidf_linear_svm` | Char (3-5) | Linear SVC | 0.7500 | 0.8333 | 0.7895 | 0.8108 | 0.7212 | 0.2105 | 0.3333 |
| `char_tfidf_random_forest` | Char (3-5) | Rand Forest | 0.8214 | 0.8182 | 0.9474 | 0.8780 | 0.7724 | 0.0526 | 0.4444 |

---

### Phase 3B: Final Test Set Evaluation ($N = 29$, SAFE=11, VULNERABLE=18)

> **Important:** Evaluated once on frozen configurations without test-based re-tuning.

| Experiment ID | Features | Model | Accuracy | Precision | Recall | F1 | Macro F1 | Vuln Recall | FNR | FPR |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `word_tfidf_majority` | Word (1-2) | Majority | 0.6207 | 0.6207 | 1.0000 | 0.7660 | 0.3830 | 1.0000 | 0.0000 | 1.0000 |
| `word_tfidf_logistic_regression` | Word (1-2) | LogReg | 0.6897 | 0.8000 | 0.6667 | 0.7273 | 0.6836 | 0.6667 | 0.3333 | 0.2727 |
| `word_tfidf_linear_svm` | Word (1-2) | Linear SVC | **0.7586** | **0.8235** | 0.7778 | 0.8000 | **0.7478** | 0.7778 | 0.2222 | **0.2727** |
| `word_tfidf_random_forest` | Word (1-2) | Rand Forest | 0.7241 | 0.7500 | 0.8333 | 0.7895 | 0.6947 | 0.8333 | 0.1667 | 0.4545 |
| `char_tfidf_logistic_regression` | Char (3-5) | LogReg | 0.7241 | 0.7500 | 0.8333 | 0.7895 | 0.6947 | 0.8333 | 0.1667 | 0.4545 |
| `char_tfidf_linear_svm` | Char (3-5) | Linear SVC | 0.6897 | 0.7368 | 0.7778 | 0.7568 | 0.6641 | 0.7778 | 0.2222 | 0.4545 |
| `char_tfidf_random_forest` | Char (3-5) | Rand Forest | **0.7586** | 0.7619 | **0.8889** | **0.8205** | 0.7260 | **0.8889** | **0.1111** | 0.4545 |

---

### Detailed Test Set Confusion Matrices

| Experiment | True Negatives (TN) | False Positives (FP) | False Negatives (FN) | True Positives (TP) |
| :--- | :---: | :---: | :---: | :---: |
| `word_tfidf_majority` | 0 | 11 | 0 | 18 |
| `word_tfidf_logistic_regression` | 8 | 3 | 6 | 12 |
| `word_tfidf_linear_svm` | 8 | 3 | 4 | 14 |
| `word_tfidf_random_forest` | 6 | 5 | 3 | 15 |
| `char_tfidf_logistic_regression` | 6 | 5 | 3 | 15 |
| `char_tfidf_linear_svm` | 6 | 5 | 4 | 14 |
| `char_tfidf_random_forest` | 6 | 5 | 2 | 16 |

Confusion matrix plot artifacts:
- [`experiments/phase3/reports/confusion_matrices/word_tfidf_linear_svm_test.png`](file:///home/manas/Projects/vulnbert/experiments/phase3/reports/confusion_matrices/word_tfidf_linear_svm_test.png)
- [`experiments/phase3/reports/confusion_matrices/word_tfidf_logistic_regression_test.png`](file:///home/manas/Projects/vulnbert/experiments/phase3/reports/confusion_matrices/word_tfidf_logistic_regression_test.png)
- [`experiments/phase3/reports/confusion_matrices/word_tfidf_random_forest_test.png`](file:///home/manas/Projects/vulnbert/experiments/phase3/reports/confusion_matrices/word_tfidf_random_forest_test.png)
- [`experiments/phase3/reports/confusion_matrices/char_tfidf_linear_svm_test.png`](file:///home/manas/Projects/vulnbert/experiments/phase3/reports/confusion_matrices/char_tfidf_linear_svm_test.png)
- [`experiments/phase3/reports/confusion_matrices/char_tfidf_logistic_regression_test.png`](file:///home/manas/Projects/vulnbert/experiments/phase3/reports/confusion_matrices/char_tfidf_logistic_regression_test.png)
- [`experiments/phase3/reports/confusion_matrices/char_tfidf_random_forest_test.png`](file:///home/manas/Projects/vulnbert/experiments/phase3/reports/confusion_matrices/char_tfidf_random_forest_test.png)

---

### Phase 3C: Synthetic Control Suite Sanity Check ($N = 10$, SAFE=5, VULNERABLE=5)

The synthetic control suite contains isolated NIST/synthetic micro-benchmarks designed to test extreme lexical edge cases:

| Experiment ID | Features | Model | Accuracy | Precision | Recall | F1 | Macro F1 | FNR | FPR |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `word_tfidf_majority` | Word | Majority | 0.5000 | 0.5000 | 1.0000 | 0.6667 | 0.3333 | 0.0000 | 1.0000 |
| `word_tfidf_logistic_regression` | Word | LogReg | 0.5000 | 0.5000 | 0.8000 | 0.6154 | 0.4505 | 0.2000 | 0.8000 |
| `word_tfidf_linear_svm` | Word | Linear SVC | 0.4000 | 0.4286 | 0.6000 | 0.5000 | 0.3750 | 0.4000 | 0.8000 |
| `word_tfidf_random_forest` | Word | Rand Forest | 0.4000 | 0.4444 | 0.8000 | 0.5714 | 0.2857 | 0.2000 | 1.0000 |
| `char_tfidf_logistic_regression` | Char | LogReg | 0.5000 | 0.5000 | 1.0000 | 0.6667 | 0.3333 | 0.0000 | 1.0000 |
| `char_tfidf_linear_svm` | Char | Linear SVC | **0.6000** | **0.5556** | **1.0000** | **0.7143** | **0.5238** | **0.0000** | 0.8000 |
| `char_tfidf_random_forest` | Char | Rand Forest | 0.4000 | 0.4444 | 0.8000 | 0.5714 | 0.2857 | 0.2000 | 1.0000 |

**Sanity Check Finding:** Classical models trained on CVEFixes achieve near-random accuracy ($40\% - 60\%$) and high false alarm rates ($80\% - 100\%$) on synthetic control pairs. Because synthetic test cases hold code structure constant and vary only tiny sanitizer statements, n-gram TF-IDF lacks the syntactic and semantic sensitivity to discern vulnerability state without contextual token semantics.

---

## 8. Feature Analysis (Linear Models)

Coefficients were extracted from [`ml/evaluation/reports.py`](file:///home/manas/Projects/vulnbert/ml/evaluation/reports.py) for the linear models.

### Top Influential Features for `word_tfidf_linear_svm`:

**Correlated with VULNERABLE ($\text{coef} > 0$):**
1. `user` (+0.7229)
2. `" /` (+0.5887) — Path formatting / division
3. `12` (+0.5766)
4. `+` (+0.5748) — String concatenation (classic injection vector)
5. `True )` (+0.5196)
6. `2 )` (+0.5139)
7. `path =` (+0.4762) — Path manipulation
8. `name :` (+0.4488)
9. `, user` (+0.4459)
10. `user ,` (+0.4212)
11. `;` (+0.4182) — SQL / shell separators
12. `mode` (+0.4124) — Permissions / execution mode
13. `) else` (+0.4056)
14. `content` (+0.4026)
15. `Loader` (+0.4008) — PyYAML unsafe deserialization loader
16. `!` (+0.3972)
17. `) +` (+0.3739) — Dynamic concatenation
18. `an` (+0.3736)
19. `environ` (+0.3696) — Environment variable access
20. `. environ` (+0.3696)

**Correlated with SAFE ($\text{coef} < 0$):**
1. `( )` (-1.1337) — Clean function call / instantiation
2. `to` (-0.8993)
3. `= =` (-0.8609) — Equality / validation check
4. `"` (-0.8106)
5. `is` (-0.7704)
6. `= True` (-0.7534)
7. `, "` (-0.7421)
8. `__version__ =` (-0.6761) — Metadata / non-executable definitions
9. `__version__` (-0.6761)
10. `False )` (-0.6530)
11. `yaml` (-0.6330)
12. `True` (-0.6175)
13. `self` (-0.6159) — Object-oriented encapsulation
14. `. "` (-0.6096)
15. `not` (-0.6069) — Defensive conditional checks (`if not ...`)
16. `path )` (-0.5837) — Enclosed path sanitizer calls
17. `self .` (-0.5803)

### Interpretation (Model Lexical Behavior vs. Causality)
These features reflect statistical correlations rather than intrinsic vulnerability semantics:
- The presence of `+`, `path =`, `Loader`, and `eval` frequently appears in unpatched code where developers dynamically construct SQL queries, shell commands, or deserialize untrusted objects.
- Conversely, `==`, `not`, `assert`, and `( )` correlate with defensive programming paradigms (precondition checks, assertions, structured calls).

---

## 9. Error Analysis on Test Split

Detailed analysis was generated in [`experiments/phase3/reports/error_analysis.json`](file:///home/manas/Projects/vulnbert/experiments/phase3/reports/error_analysis.json).

### False Negatives (Missed Vulnerabilities — High Cybersecurity Risk)
Across the linear and forest models, several recurring failure modes emerge:

1. **Assertion/Test-Wrapped Vulnerabilities:**
   - Sample `ec26cc39-5a63-49af-99b1-bdab9099cb0a` (`cloudfoundry/php-buildpack`):
     ```python
     self.assert_exists(self.build_dir, 'manifest.yml')
     ```
     *Reason for Miss:* The presence of `self.` and `assert` strongly activates the negative (SAFE) coefficients, masking the vulnerability in test utility code.

2. **Custom Cryptographic Implementations:**
   - Sample `8a15af37-c1cc-47de-92fd-2c19a7494a42` (`Morgan-Phoenix/EnroCrypt`, CWE-326):
     ```python
     def MD5(self, data: str):
         sha = hashlib.md5(bytes(data.encode()))
         hash = str(sha.digest())
         return self.__Salt(hash, salt=self.salt)
     ```
     *Reason for Miss:* Uses structured method syntax (`def ... self`, `return self.__Salt`) without dynamic concatenation operators. A bag-of-words model does not "know" that `hashlib.md5` is broken for cryptographic security unless explicitly matched in n-grams.

3. **Subtle Path Operations:**
   - Sample `a1a91c6d-6a22-46d0-8e82-c098d3172c46` (`woduq1414/munhak-moa`, CWE-22):
     ```python
     abs_file_path = os.path.join(script_dir, rel_path)
     ```
     *Reason for Miss:* `os.path.join` looks like standard Python library code. Without semantic taint tracking of `rel_path` originating from untrusted HTTP input, the model scores it as safe.

### False Positives (Benign Functions Flagged as Vulnerable)
1. **Complex Regex Matching:**
   - Sample `63d651b8-301c-43a8-8964-529ab7aec07d` (`pypa/setuptools`):
     ```python
     REL = re.compile(r"""<([^>]*\srel\s{0,10}=\s{0,10}['"]?([^'\" >]+)[^>]*)>""", re.I)
     ```
     *Reason for False Alarm:* The dense concentration of regex syntax characters (`<`, `>`, `\`, `*`, `+`, `?`) mimics shell or injection patterns.
2. **Database Migration / Bus Name Definitions:**
   - Sample `05e039f8-e981-44a3-a48b-390cf108775d` (`bit-team/backintime`):
     ```python
     ('system-bus-name', {'name': dbus.String(sender, variant_level=1)}),
     ```
     *Reason for False Alarm:* Contains `name`, `system-bus-name`, and `sender`, which overlap with privilege escalation/system call tokens.

---

## 10. Model Comparison & Trade-Offs

- **`word_tfidf_linear_svm`** achieved the most balanced performance on the test set:
  - Highest Macro F1 (**0.7478**), highest Accuracy (**0.7586**), high Precision (**0.8235**), and lowest False Positive Rate (**0.2727**).
  - Its linear decision boundary provides interpretable coefficient weights, making it a reliable classical baseline.
- **`char_tfidf_random_forest`** achieved the highest vulnerability recall:
  - Vulnerability Recall = **0.8889**, FNR = **0.1111** (only 2 missed vulnerabilities out of 18).
  - *Trade-off:* Achieved at the expense of a high False Positive Rate (**0.4545**), flagging 5 out of 11 benign test samples as vulnerable.
- **`word_tfidf_logistic_regression`** exhibited conservative predictions:
  - Precision = 0.8000, but lower recall (0.6667) and higher FNR (0.3333).

---

## 11. Reproducibility & Serialized Artifacts

The entire Phase 3 pipeline is fully automated and reproducible via a single command:

```bash
.venv/bin/python -m ml.experiments.run_baselines --config configs/phase3_baselines.yaml
```

All artifacts are persisted under `experiments/phase3/`:
- **Results:**
  - [`experiments/phase3/results/results.json`](file:///home/manas/Projects/vulnbert/experiments/phase3/results/results.json)
  - [`experiments/phase3/results/results.csv`](file:///home/manas/Projects/vulnbert/experiments/phase3/results/results.csv)
- **Reports:**
  - Feature Importance: [`experiments/phase3/reports/feature_importance.json`](file:///home/manas/Projects/vulnbert/experiments/phase3/reports/feature_importance.json)
  - Test Error Analysis: [`experiments/phase3/reports/error_analysis.json`](file:///home/manas/Projects/vulnbert/experiments/phase3/reports/error_analysis.json)
  - Synthetic Control Sanity Check: [`experiments/phase3/reports/control_sanity_check.json`](file:///home/manas/Projects/vulnbert/experiments/phase3/reports/control_sanity_check.json)
  - Confusion Matrices: [`experiments/phase3/reports/confusion_matrices/`](file:///home/manas/Projects/vulnbert/experiments/phase3/reports/confusion_matrices/)
- **Serialized Pipelines (Vectorizer + Classifier):**
  - `experiments/phase3/models/*.joblib`
- **Manifest:**
  - [`experiments/phase3/manifest.json`](file:///home/manas/Projects/vulnbert/experiments/phase3/manifest.json)

---

## 12. Limitations

1. **Dataset Scale:** 187 total normalized samples across 123 repositories is modest; statistical power on the 29-sample test split is bounded.
2. **Cross-Repository Variance:** Source code vocabulary shifts dramatically across repositories; n-grams that signal vulnerabilities in one codebase may be entirely absent or benign in another.
3. **Lexical Blindness:** Bag-of-words and character n-grams cannot track dataflow, taint propagation, or variable scopes.
4. **Synthetic Incompatibility:** Classical baselines fail to generalize to synthetic control test suites where benign and vulnerable functions share identical syntax.

These empirical limitations formally motivate **Phase 4 (Deep Learning / CodeBERT Fine-Tuning)**.
