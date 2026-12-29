# CWE-78: OS Command Injection

## 1. Definition
OS Command Injection occurs when an application passes untrusted, user-supplied data to a system shell or command execution API without adequate sanitization, escaping, or argument isolation. This allows an external adversary to execute arbitrary operating system commands with the privileges of the running application process.

## 2. Security Impact
* **Remote Code Execution (RCE):** Complete compromise of the underlying host operating system.
* **Privilege Escalation:** Exploiting local system vulnerabilities or lateral movement across internal networks.
* **Data Exfiltration:** Accessing local configuration files, environment variables, credentials, database backups, and private keys.
* **Malware Deployment / Persistence:** Installing reverse shells, backdoors, rootkits, or cryptocurrency miners.
* **Denial of Service (DoS):** Terminating critical operating system processes or corrupting system files.

## 3. How the Vulnerability Occurs
In Python, command execution APIs typically fall into two categories:
1. **Shell-Invoking Execution (`shell=True`, `os.system`, `os.popen`):**
   When `shell=True` is passed to `subprocess.run()` or `os.system()` is called, the runtime spawns a system shell (`/bin/sh` on Unix or `cmd.exe` on Windows). Shell metacharacters such as `;`, `&`, `|`, `` ` ``, `$()`, and `\n` enable command chaining. If user input contains these characters, the shell interprets them as command delimiters and executes appended attacker commands.
2. **Argument Injection / Misuse with `shell=False`:**
   Even when `shell=False` is used, if user input is passed as a command argument or flag that internally triggers subcommands (e.g., passing `--config` or `git` options that execute hooks), argument injection can still occur.

## 4. Typical Attack / Data-Flow Concept
```
Source (Untrusted Input)
  ├── Hostname / IP: request.args.get("target_host")
  ├── Filename / Path: request.form.get("filename")
  └── User Option: sys.argv[1]
       │
       ▼
Dataflow Propagation
  ├── String Formatting: f"ping -c 4 {target_host}"
  └── String Concatenation: "convert input.jpg " + user_options + " output.png"
       │
       ▼
Dangerous Sink
  ├── subprocess.run(cmd, shell=True)
  ├── os.system(cmd) / os.popen(cmd)
  └── subprocess.Popen(cmd, shell=True)
```

## 5. Vulnerable Python Example
```python
import os
import subprocess


def check_host_availability(target_host: str) -> str:
    """VULNERABLE: Executes ping via system shell with concatenated input.

    If target_host is `127.0.0.1; whoami` or `127.0.0.1 && cat /etc/passwd`,
    the shell executes the ping command and then executes the injected command.
    """
    # Dangerous: Constructing shell command string using user-controlled input
    command_str = f"ping -c 1 {target_host}"

    # Sink: Invoking system shell with shell=True
    result = subprocess.run(
        command_str,
        shell=True,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout


def list_directory_contents_vulnerable(path: str) -> None:
    """VULNERABLE: Using os.system() which always invokes a system shell."""
    # Sink: os.system evaluates shell metacharacters
    os.system(f"ls -la {path}")
```

## 6. Safe Python Example
```python
import ipaddress
import subprocess


def check_host_availability_safe(target_host: str) -> str:
    """SAFE: Disables shell invocation and validates input semantics.

    1. Validates that the input strictly conforms to an IPv4/IPv6 address.
    2. Uses shell=False (default) and passes arguments as an immutable list.
    No shell interpreter is invoked; the OS kernel executes /bin/ping directly.
    """
    # Step 1: Strict input validation
    try:
        validated_ip = str(ipaddress.ip_address(target_host))
    except ValueError as exc:
        raise ValueError(f"Invalid IP address provided: {target_host}") from exc

    # Step 2: Safe execution without shell. Arguments passed as an explicit list.
    command_args = ["ping", "-c", "1", validated_ip]

    result = subprocess.run(
        command_args,
        shell=False,  # Crucial: shell execution disabled
        capture_output=True,
        text=True,
        check=True,
        timeout=5.0,  # Defense-in-depth: Execution timeout
    )
    return result.stdout
```

## 7. Relevant CWE
* **CWE-78:** Improper Neutralization of Special Elements used in an OS Command ('OS Command Injection')
  * Parent: CWE-77 (Improper Neutralization of Special Elements used in a Command)
  * Related: CWE-88 (Improper Neutralization of Argument Delimiters in a Command), CWE-20 (Improper Input Validation)

## 8. Common Sources / Inputs
* Web endpoints taking network utilities, backup targets, media converters, or CLI tools
* Webhook payloads containing repository branch or tag names
* System administration scripts receiving configuration inputs from CLI arguments (`sys.argv`, `argparse`, `click`)

## 9. Dangerous Sinks
* Standard library `subprocess`:
  * `subprocess.run(..., shell=True)`
  * `subprocess.Popen(..., shell=True)`
  * `subprocess.call(..., shell=True)`
  * `subprocess.check_output(..., shell=True)`
* Deprecated or legacy system functions:
  * `os.system(...)`
  * `os.popen(...)`
  * `os.popen2(...)`, `os.popen3(...)`, `os.popen4(...)`
  * `os.spawnl(...)`, `os.spawnlp(...)`
* Asynchronous execution:
  * `asyncio.create_subprocess_shell(...)`

## 10. Sanitization / Validation Concepts
* **Primary Defense — Avoid Shell Invocation:** Set `shell=False` (or omit `shell` since False is default in `subprocess.run`) and pass commands as a list of strings:
  ```python
  subprocess.run(["tar", "-xzf", filename, "-C", target_dir], check=True)
  ```
* **Strict Allow-lists & Semantic Validation:** Validate that input conforms strictly to expected types (e.g., regex `^[a-zA-Z0-9_\-]+$`, integers, or IP addresses).
* **Escaping with `shlex.quote()` (Fallback when shell is strictly necessary):** If dynamic shell features (pipes, redirects) are unavoidable, escape all arguments with `shlex.quote()`:
  ```python
  import shlex

  safe_arg = shlex.quote(user_supplied_arg)
  subprocess.run(f"echo {safe_arg} | wc -l", shell=True)
  ```
  *Note:* `shlex.quote()` is only safe on POSIX systems; on Windows, command escaping semantics differ significantly.

## 11. Common False Positives
* **Static Shell Commands:** `subprocess.run("ls -l /tmp", shell=True)` where the entire command string is a compile-time constant. While non-idiomatic, it cannot be manipulated by an external adversary.
* **Internal Constant Formats:** Commands constructed from validated internal configuration constants (e.g., `f"python {SCRIPT_PATH}"`).
* **Safe Subprocess Lists:** Calls such as `subprocess.run(["grep", user_input, "file.txt"])` flagged purely because `subprocess.run` was called, even though `shell=False` prevents command injection.

## 12. ML Detection Challenges
* **`shell=True` Keyword Sensitivity:** Models often rely on the presence of `shell=True` as a shortcut. However, `subprocess.run(command_list, shell=False)` can still be vulnerable to argument injection, while `subprocess.run("date", shell=True)` is benign.
* **Tracking Argument List Assembly:** When arguments are appended iteratively (`cmd = ["prog"]; cmd.append(user_val)`), transformers must maintain token dependencies across multiple statements to see that `cmd` is safe from shell injection.

## 13. AST Detection Challenges
* **Checking the `shell` Keyword Argument:** AST visitors must inspect the `keywords` list of an `ast.Call` node for `keyword(arg='shell', value=ast.Constant(value=True))`.
* **Argument Type Inspection:** Distinguishing whether the first argument (`args[0]`) is an `ast.List` vs an `ast.JoinedStr` or `ast.BinOp`.

## 14. Static-Analysis Challenges
* Accurately determining whether an input string has passed through regex validation or `shlex.quote()` before reaching the sink.
* Handling platform-specific shell differences (Windows `cmd.exe` vs Linux `/bin/sh`).

## 15. Dataset-Labeling Considerations
* **Distinguish Shell Injection from Safe Process Execution:** Do not label every occurrence of `subprocess.run` or `os.system` as vulnerable. Label as vulnerable only when untrusted input is interpolated into the shell command string without validation.
* **Pair with Refactored Safe Code:** In training pairs, the vulnerable code should use `shell=True` with string concatenation, and the safe counterpart should demonstrate the refactored list form with `shell=False`.

## 16. Remediation Guidance
1. Never invoke system shell execution (`shell=True`, `os.system`) with dynamic user input.
2. Refactor commands to execute binaries directly by passing arguments as an immutable list of strings.
3. Validate user input with strict allow-lists or semantic validators prior to command dispatch.
4. Enforce strict process timeouts and resource limits (`ulimit`).

## 17. References
* [MITRE CWE-78: OS Command Injection](https://cwe.mitre.org/data/definitions/78.html)
* [OWASP Command Injection Prevention Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/OS_Command_Injection_Defense_Cheat_Sheet.html)
* [Python Subprocess Security Considerations](https://docs.python.org/3/library/subprocess.html#security-considerations)
