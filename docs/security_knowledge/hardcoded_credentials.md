# CWE-798: Use of Hard-coded Credentials

## 1. Definition
The Use of Hard-coded Credentials occurs when an application embeds sensitive authentication or authorization secrets—such as passwords, cryptographic keys, database credentials, API access tokens, private keys, or OAuth secrets—directly within its source code, configuration files, or build scripts rather than externalizing them into secure credential stores or runtime environment variables.

## 2. Security Impact
* **Permanent Secret Exposure:** Once committed to a version control system (Git, SVN), secrets remain in the repository history indefinitely, accessible to anyone with repository read access or if the repository becomes public.
* **Impersonation & Account Takeover:** Attackers can extract API keys or cloud provider tokens (AWS, GCP, Azure) to access backend services, create rogue infrastructure, or impersonate administrators.
* **Database Compromise:** Hard-coded database passwords allow unauthorized direct access to sensitive data stores bypassing application authorization layers.
* **Inability to Rotate Credentials:** Hard-coded secrets make immediate credential rotation difficult and costly, requiring code modification, regression testing, and redeployment.

## 3. How the Vulnerability Occurs
Unlike injection vulnerabilities that involve dataflow propagation from external user input to dangerous execution sinks, hard-coded credentials are an **invariant semantic vulnerability**:
1. A developer places secrets directly in code for local convenience or rapid prototyping (e.g., `API_KEY = "sk_live_12345..."`).
2. The credential is checked into version control without being sanitized.
3. The credential variable is subsequently passed to client initialization functions or authorization checks.

## 4. Typical Attack / Secret-Flow Concept
```
Static Secret Definition in Source Code
  ├── Invariable String Literal: AWS_SECRET = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
  ├── Database Connection String: DB_URI = "postgres://admin:SuperSecret123@prod-db:5432/main"
  └── JWT Signing Key: JWT_SECRET = "my_fixed_company_secret_2024"
       │
       ▼
Version Control Ingestion
  └── git commit -m "add payment integration" -> Pushed to GitHub / GitLab
       │
       ▼
Adversary Discovery
  ├── Automated GitHub Scrapers / TruffleHog / GitGuardian
  └── Decompiled Client Binaries or Open Source Packages
       │
       ▼
Direct Service Exploitation
  └── Access AWS APIs, Cloud Buckets, Production Databases
```

## 5. Vulnerable Python Example
```python
import psycopg2
import stripe

# VULNERABLE: Critical payment API key hard-coded into source file
STRIPE_API_KEY = "sk_live_51Oz9xZ2eZvKYlo2CLm1O..."
stripe.api_key = STRIPE_API_KEY

# VULNERABLE: Production database credentials committed in plain text
DATABASE_CONFIG = {
    "host": "prod-db.internal.company.com",
    "port": 5432,
    "dbname": "users_production",
    "user": "db_admin",
    "password": "SuperSecretProductionPassword!2024",  # Invariable secret
}


def connect_production_database():
    """VULNERABLE: Connects to database using hard-coded credentials dictionary."""
    return psycopg2.connect(**DATABASE_CONFIG)
```

## 6. Safe Python Example
```python
import os
import psycopg2
import stripe
from typing import Optional


def initialize_payment_gateway() -> None:
    """SAFE: Retrieves secrets from environment variables or a secrets manager."""
    # Step 1: Read secret from environment variable at runtime
    stripe_key: Optional[str] = os.environ.get("STRIPE_API_KEY")

    if not stripe_key:
        raise RuntimeError("STRIPE_API_KEY environment variable is not configured.")

    stripe.api_key = stripe_key


def connect_production_database_safe() -> psycopg2.extensions.connection:
    """SAFE: Database connection parameters loaded from runtime environment."""
    db_password: Optional[str] = os.environ.get("DB_PASSWORD")

    if not db_password:
        raise RuntimeError("DB_PASSWORD environment variable is missing.")

    return psycopg2.connect(
        host=os.environ.get("DB_HOST", "localhost"),
        port=int(os.environ.get("DB_PORT", "5432")),
        dbname=os.environ.get("DB_NAME", "users_production"),
        user=os.environ.get("DB_USER", "app_user"),
        password=db_password,
    )
```

## 7. Relevant CWE
* **CWE-798:** Use of Hard-coded Credentials
  * Parent: CWE-287 (Improper Authentication)
  * Related: CWE-259 (Use of Hard-coded Password), CWE-321 (Use of Hard-coded Cryptographic Key), CWE-522 (Insufficiently Protected Credentials)

## 8. Common Sources / Inputs
* Invariable string literals assigned to variables with semantic naming:
  * `password`, `passwd`, `pwd`
  * `api_key`, `apikey`, `secret_key`, `access_token`
  * `private_key`, `jwt_secret`, `auth_token`
  * `aws_secret_access_key`, `gcp_service_account`
* Hard-coded database URIs (`mysql://user:pass@host/db`)
* Configuration dictionaries, settings files (`settings.py`, `config.py`)

## 9. Dangerous Sinks / Uses
* Initializing third-party SDKs (`stripe.api_key = ...`, `boto3.client(aws_secret_access_key=...)`)
* Database connection initializers (`psycopg2.connect(..., password=...)`)
* Cryptographic signing calls (`jwt.encode(payload, "hardcoded_secret", algorithm="HS256")`)
* Comparing incoming user passwords against a static string:
  ```python
  if user_password == "admin123":  # Hardcoded backdoor credential
      grant_access()
  ```

## 10. Sanitization / Validation Concepts
* **Environment Variables:** Load secrets via `os.environ.get()` or a `.env` file loaded strictly by `python-dotenv` during local development (with `.env` explicitly ignored in `.gitignore`).
* **Cloud Secrets Managers:** Fetch credentials dynamically from enterprise secrets vaults (AWS Secrets Manager, HashiCorp Vault, Azure Key Vault, GCP Secret Manager).
* **Entropy Analysis:** Measure the Shannon entropy of candidate strings:
  $$H(X) = -\sum_{i=1}^{n} P(x_i) \log_2 P(x_i)$$
  Random alphanumeric keys (e.g., base64 or hex tokens) exhibit high entropy ($H > 4.5$).

## 11. Common False Positives
* **Test Mock Credentials & Placeholders:** Strings like `password = "test1234"`, `api_key = "dummy_key_for_testing"`, or `token = "CHANGEME"`.
* **UUIDs and Non-Secret Hashes:** Public identifiers (e.g., database entity UUIDs, CSS hashes, git commit SHAs) that have high Shannon entropy but zero authentication privilege.
* **Public Cryptographic Constants:** Public keys, IV initialization vectors, or well-known salt constants that are intended to be public.

## 12. ML Detection Challenges
* **Lack of Dataflow:** Unlike injection flaws where a flow from source to sink is tracked, hard-coded credentials depend on lexical identifiers and string randomness. Transformers may struggle to distinguish between a mock test string and a live production secret if variable names are identical.
* **Token Fragmentation:** Long, random secret strings are split by Byte-Pair Encoding (BPE) tokenizers into arbitrary subword fragments, losing cohesive representation.

## 13. AST Detection Challenges
* An AST can easily find `ast.Assign` nodes with target `password = ...` and value `ast.Constant(value="...")`.
* However, the AST alone cannot evaluate whether the string value represents a genuine high-entropy secret, a benign test placeholder, or a generic configuration label.

## 14. Static-Analysis Challenges
* Balancing precision and recall: Regexes alone produce high false positive rates on UUIDs and commit hashes; entropy checks alone miss structured or low-entropy passwords (`"Password123!"`).
* Hybrid static detectors must combine variable name semantics, regex pattern matching, and Shannon entropy calculations.

## 15. Dataset-Labeling Considerations
* **Avoid Leaking Real Secrets in Datasets:** Raw training datasets must never contain active production secrets. Real secrets in commits must be masked or substituted with realistic synthetic tokens before training.
* **Test File Distinction:** Samples located in `test/`, `mock/`, or `fixture/` directories should either be excluded or explicitly labeled with context to prevent the model from flagging test suites as critical vulnerabilities.

## 16. Remediation Guidance
1. Immediately revoke and rotate any compromised credential that was committed to source control.
2. Purge secrets from git commit history using tools like `git-filter-repo` or BFG Repo-Cleaner.
3. Migrate all secrets to environment variables (`os.environ`) or a centralized cloud secrets manager.
4. Integrate pre-commit hooks (e.g., `git-secrets`, `trufflehog`, or custom AST scanners) to prevent future secret commits.

## 17. References
* [MITRE CWE-798: Use of Hard-coded Credentials](https://cwe.mitre.org/data/definitions/798.html)
* [OWASP Secrets Management Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html)
* [12-Factor App: Config & Strict Separation of Config from Code](https://12factor.net/config)
