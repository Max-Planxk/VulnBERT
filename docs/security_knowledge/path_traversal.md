# CWE-22: Path Traversal (Directory Traversal)

## 1. Definition
Path Traversal (also known as Directory Traversal or "dot-dot-slash" climbing) occurs when an application accepts user-supplied input to construct filesystem paths without adequately neutralizing directory traversal sequences (such as `../` on POSIX or `..\` on Windows) or verifying that the resolved path resides within an intended, restricted base directory.

## 2. Security Impact
* **Arbitrary File Read (Information Disclosure):** Reading sensitive system and application files, such as `/etc/passwd`, private SSH keys, `.env` environment files containing database passwords, and source code files.
* **Arbitrary File Write / Overwrite:** Overwriting critical configuration files, system binaries, cron jobs, or `.bashrc` scripts, potentially leading to local privilege escalation or denial of service.
* **Remote Code Execution (RCE):** Writing files into web roots (e.g., uploading a `.py` script or template file into an active web path) or overwriting shared libraries.

## 3. How the Vulnerability Occurs
1. **The Fallacy of `os.path.join`:**
   A common developer misconception in Python is that `os.path.join("/var/data", user_input)` guarantees containment inside `/var/data`.
   * If `user_input` contains traversal sequences like `../../etc/passwd`, the resulting path navigates above `/var/data`.
   * Worse, in Python's `os.path.join()`, if any component is an **absolute path** (e.g., `/etc/passwd`), all previous components are discarded:
     ```python
     os.path.join("/var/data", "/etc/passwd")  # Returns "/etc/passwd"!
     ```
2. **Missing Canonicalization:**
   Checking for `../` with string methods (`in` or `.replace("../", "")`) fails against nested or encoded representations (e.g., `....//`, URL-encoded `%2e%2e%2f`, or null bytes).

## 4. Typical Attack / Data-Flow Concept
```
Source (Untrusted Path Input)
  ├── Filename Query Param: request.args.get("file")
  ├── Download Target: request.args.get("report_name")
  └── Upload Name: request.files["upload"].filename
       │
       ▼
Dataflow Propagation
  ├── Insecure Join: os.path.join(BASE_DIR, user_filename)
  └── Format String: f"/var/www/uploads/{user_filename}"
       │
       ▼
Dangerous Sink
  ├── open(path, "r") / open(path, "w")
  ├── os.remove(path) / os.unlink(path)
  ├── send_file(path) (Flask) / FileResponse(path) (FastAPI)
  └── shutil.copyfile(src, dst)
```

## 5. Vulnerable Python Example
```python
import os
from typing import Optional

BASE_DIRECTORY = "/var/www/public_files"


def read_user_file(filename: str) -> Optional[str]:
    """VULNERABLE: Direct path joining without canonicalization or boundary checking.

    If an attacker submits `filename = "../../etc/passwd"`, the application reads
    and returns sensitive operating system files outside BASE_DIRECTORY.
    If filename is `/etc/shadow`, os.path.join discards BASE_DIRECTORY entirely.
    """
    # Dangerous: os.path.join does not enforce directory jail
    target_path = os.path.join(BASE_DIRECTORY, filename)

    # Sink: File read sink directly opens the unvalidated path
    if os.path.exists(target_path):
        with open(target_path, "r", encoding="utf-8") as f:
            return f.read()
    return None
```

## 6. Safe Python Example
```python
import os
from pathlib import Path
from typing import Optional

BASE_DIRECTORY = Path("/var/www/public_files").resolve()


def read_user_file_safe(filename: str) -> Optional[str]:
    """SAFE: Uses strict canonicalization and boundary verification.

    1. Resolves symlinks and normalizes relative sequences (resolve()).
    2. Enforces that the resolved path starts with the trusted base directory.
    3. Strips directory elements using os.path.basename when only a bare filename is expected.
    """
    # Step 1: Strip directory separators if only a flat filename is expected
    safe_basename = os.path.basename(filename)

    # Step 2: Construct the candidate path
    candidate_path = (BASE_DIRECTORY / safe_basename).resolve()

    # Step 3: Strict boundary verification (Canonical prefix check)
    # In Python 3.9+, candidate_path.is_relative_to(BASE_DIRECTORY) can be used
    try:
        candidate_path.relative_to(BASE_DIRECTORY)
    except ValueError as exc:
        # Path climbed outside BASE_DIRECTORY
        raise PermissionError(f"Access denied: Path traversal attempt detected.") from exc

    # Step 4: Safe sink execution
    if candidate_path.is_file():
        return candidate_path.read_text(encoding="utf-8")
    return None
```

## 7. Relevant CWE
* **CWE-22:** Improper Limitation of a Pathname to a Restricted Directory ('Path Traversal')
  * Parent: CWE-706 (Use of Incorrectly-Resolved Name or Reference)
  * Related: CWE-23 (Relative Path Traversal), CWE-36 (Absolute Path Traversal), CWE-73 (External Control of File Name or Path)

## 8. Common Sources / Inputs
* File download and document retrieval handlers (`?file=`, `?doc=`, `?template=`)
* Profile avatar or file upload endpoints (`request.files['avatar'].filename`)
* Archive extraction operations (Zip Slip vulnerability when extracting `.zip` or `.tar` entries)
* Image processing and asset delivery endpoints

## 9. Dangerous Sinks
* File I/O operations:
  * `open(...)`, `io.open(...)`
  * `pathlib.Path.read_text(...)`, `pathlib.Path.write_text(...)`
* Filesystem manipulation:
  * `os.remove(...)`, `os.unlink(...)`, `os.rmdir(...)`
  * `shutil.rmtree(...)`, `shutil.copy(...)`, `shutil.move(...)`
* Web framework file responders:
  * `flask.send_file(...)`, `flask.send_from_directory(...)` (when misused)
  * `fastapi.responses.FileResponse(...)`
  * `django.http.FileResponse(...)`

## 10. Sanitization / Validation Concepts
* **Path Canonicalization (`resolve()` / `os.path.realpath()`):** Normalize symbolic links and relative path markers (`../`) before performing security checks.
* **Prefix / Containment Validation:** Verify that the canonical candidate path starts with the canonical base directory using `Path.relative_to()` or `commonpath`:
  ```python
  # Safe check using os.path.commonpath
  if os.path.commonpath([base_dir, resolved_path]) != base_dir:
      raise PermissionError("Traversal detected")
  ```
* **Filename Stripping:** If subdirectories should never be accessible, pass the input through `os.path.basename(user_input)` or `werkzeug.utils.secure_filename(user_input)` to strip directory slashes entirely.
* **Storage via Indirect Keys:** Instead of storing files using user-supplied names, store them with random UUIDs in the filesystem and maintain a database mapping user-friendly names to internal UUID keys.

## 11. Common False Positives
* **Hard-coded Internal Files:** `open(os.path.join(PROJECT_ROOT, "config.json"))` where `PROJECT_ROOT` and the filename are static literals.
* **Safe Built-in Handlers:** Calls to `flask.send_from_directory(BASE_DIR, filename)` where `send_from_directory` internally enforces path traversal protections.
* **File Operations on System Temp Dirs:** Creating files in `/tmp` using standard Python library functions like `tempfile.NamedTemporaryFile`.

## 12. ML Detection Challenges
* **Subtle Boundary Checks:** A model must distinguish between code that merely calls `os.path.abspath(path)` (which does not prevent traversal on its own) and code that actually compares the prefix against `base_dir`.
* **The `os.path.join` Deception:** Because `os.path.join` is the recommended method for joining paths cross-platform, NLP models frequently associate it with "good practices" and fail to recognize when it is used insecurely with untrusted inputs.

## 13. AST Detection Challenges
* **Multi-Step Sanitization:** Path verification often spans 4–6 statements (create path, call realpath, extract prefix, compare with base). The AST analyzer must track variable assignments across this entire block rather than flagging on the `open()` call alone.
* **Identifying Variable Origins:** Determining whether the second argument to `os.path.join` originated from an HTTP request or an internal configuration constant.

## 14. Static-Analysis Challenges
* Accurately tracking symbolic link resolution and filesystem aliasing.
* Handling zip/tar extraction loops (`tarfile.extractall()`) that fail to validate individual member filenames (Zip Slip).

## 15. Dataset-Labeling Considerations
* **Verify Execution Sinks:** Ensure samples contain the filesystem sink (`open()`, `read()`, `remove()`). Code that only builds a path without interacting with the filesystem is an incomplete vulnerability context.
* **Require Both Relative and Absolute Cases:** Training data must include cases demonstrating both `../` relative traversal and leading slash `/` absolute path injection.

## 16. Remediation Guidance
1. Always resolve paths to absolute canonical paths using `Path.resolve()` or `os.path.realpath()`.
2. Explicitly verify containment using `Path.relative_to()` or `os.path.commonpath()`.
3. If subdirectories are not required, enforce `os.path.basename()` or `werkzeug.utils.secure_filename()`.
4. Run application workers in chroot jails, containers, or non-root accounts with restrictive filesystem permissions.

## 17. References
* [MITRE CWE-22: Path Traversal](https://cwe.mitre.org/data/definitions/22.html)
* [OWASP Path Traversal Prevention](https://owasp.org/www-community/attacks/Path_Traversal)
* [Python pathlib Documentation](https://docs.python.org/3/library/pathlib.html)
