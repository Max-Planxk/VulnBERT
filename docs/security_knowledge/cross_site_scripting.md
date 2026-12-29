# CWE-79: Cross-Site Scripting (XSS)

## 1. Definition
Cross-Site Scripting (XSS) occurs when an application receives untrusted, user-supplied data and includes it in a web page or HTTP response sent to a browser without adequate validation or context-aware output encoding. This allows an attacker to inject client-side scripts (typically JavaScript) that execute within the victim's browser context under the trust boundary of the vulnerable web application.

## 2. Security Impact
* **Session Hijacking:** Stealing session tokens, cookies (`document.cookie`), or local storage authorization headers (JWTs) to impersonate authenticated users.
* **Account Takeover:** Forcing actions on behalf of the victim through Client-Side Request Forgery or manipulating application DOM state.
* **Credential Harvesting:** Injecting fake authentication forms or phishing interfaces directly within the legitimate site.
* **Malware Distribution / Defacement:** Redirecting users to malicious domains or altering visible page content and trust indicators.

## 3. How the Vulnerability Occurs
In Python web applications (Flask, Django, FastAPI), XSS predominantly manifests on the server side when:
1. Dynamic HTML responses are constructed by manually formatting or concatenating strings with untrusted inputs rather than using safe template engines.
2. Template auto-escaping is deliberately bypassed (e.g., using `Markup()`, `| safe` in Jinja2, or `mark_safe()` in Django).
3. HTTP responses are emitted with `text/html` Content-Type containing reflection of user input without HTML entity encoding.

## 4. Typical Attack / Data-Flow Concept
```
Source (Untrusted Web Input)
  ├── Search Query / URL Param: request.args.get("query")
  ├── Comment / Forum Body: request.form.get("comment")
  └── Header Reflection: request.headers.get("User-Agent")
       │
       ▼
Dataflow Propagation
  ├── String Concatenation: "<h1>Search results for: " + query + "</h1>"
  ├── Python f-string: f"<div>Welcome, {username}</div>"
  └── Unsafe Template Filter: render_template_string("Hello {{ name | safe }}", name=user_input)
       │
       ▼
Dangerous Sink
  ├── Flask render_template_string(template_str)
  ├── mark_safe(user_string) (Django) / Markup(user_string) (markupsafe)
  └── Direct Response: Response(html_string, mimetype="text/html")
```

## 5. Vulnerable Python Example
```python
from flask import Flask, Response, request
from markupsafe import Markup

app = Flask(__name__)


@app.route("/search")
def search() -> Response:
    """VULNERABLE: Reflects unescaped user input directly into an HTML response.

    An attacker submitting `query=<script>alert(1)</script>` or
    `query=<img src=x onerror=alert(document.cookie)>` will cause the browser
    to execute arbitrary client-side script in the user's session.
    """
    user_query = request.args.get("q", "")

    # Dangerous: Manual HTML concatenation with user input
    html_content = f"""
    <html>
        <body>
            <h2>Search Results</h2>
            <p>You searched for: {user_query}</p>
        </body>
    </html>
    """

    # Sink: Emitting unencoded HTML content directly to the client browser
    return Response(html_content, mimetype="text/html")


@app.route("/profile")
def view_profile() -> str:
    """VULNERABLE: Deliberately bypasses template auto-escaping."""
    bio = request.args.get("bio", "")

    # Dangerous: Wrapping user input in Markup() marks it as pre-escaped safe HTML
    safe_bio = Markup(bio)
    return f"<div>User Bio: {safe_bio}</div>"
```

## 6. Safe Python Example
```python
from flask import Flask, render_template, request
from markupsafe import escape

app = Flask(__name__)


@app.route("/search")
def search_safe() -> str:
    """SAFE: Uses automatic context-aware escaping.

    Special HTML characters (<, >, &, ", ') are converted to HTML entities
    (&lt;, &gt;, &amp;, &quot;, &#x27;), preventing browser script execution.
    """
    user_query = request.args.get("q", "")

    # Option 1: Explicit manual escaping when constructing raw strings
    escaped_query = escape(user_query)
    html_content = f"<p>You searched for: {escaped_query}</p>"

    # Option 2 (Best Practice): Render through Jinja2 template file with auto-escaping active
    # return render_template("search_results.html", query=user_query)
    return html_content
```

## 7. Relevant CWE
* **CWE-79:** Improper Neutralization of Input During Web Page Generation ('Cross-site Scripting')
  * Parent: CWE-74 (Improper Neutralization of Special Elements in Output Used by a Downstream Component)
  * Sub-types:
    * CWE-80: Improper Neutralization of Script-Related HTML Tags in a Web Page (Basic XSS)
    * CWE-83: Improper Neutralization of Script in Attributes in a Web Page
    * CWE-87: Improper Neutralization of Alternate XSS Syntax

## 8. Common Sources / Inputs
* Query parameters (`request.args`)
* Form parameters (`request.form`)
* JSON request payloads displayed in administrative dashboards
* Database records previously submitted by untrusted users (Stored XSS)
* Referer / User-Agent headers reflected in analytics panels

## 9. Dangerous Sinks
* Flask / Jinja2:
  * `render_template_string(...)`
  * `Markup(...)` / `markupsafe.Markup(...)`
  * Jinja filter `| safe`
* Django:
  * `django.utils.safestring.mark_safe(...)`
  * `format_html` misuse
* Raw HTTP Responses:
  * `Response(html, mimetype="text/html")`
  * `HttpResponse(html)`
  * `HTMLResponse(content=html)` (FastAPI)

## 10. Sanitization / Validation Concepts
* **Context-Aware Output Encoding:** Characters must be encoded according to where they are rendered:
  * HTML Body: Encode `<`, `>`, `&`, `"`, `'`
  * HTML Attribute: Stricter attribute encoding
  * JavaScript Context: Unicode escaping (`\u003C`)
* **Auto-Escaping Templates:** Keep template engine auto-escaping enabled by default (standard in Jinja2 and Django).
* **HTML Sanitization (for Rich Text):** If the application intentionally accepts HTML formatting (e.g., Markdown or rich comments), use a hardened HTML sanitizer such as `bleach` or `nh3` with an explicit tag and attribute whitelist:
  ```python
  import bleach

  clean_html = bleach.clean(
      user_input, tags=["b", "i", "u", "em", "strong"], strip=True
  )
  ```

## 11. Common False Positives
* **Hard-coded Template Strings:** Use of `render_template_string()` where the template string is a static, internally defined literal with no user interpolation.
* **Non-HTML Responses:** String formatting emitted with `mimetype="application/json"` or `mimetype="text/plain"`. Browsers do not parse HTML/JavaScript in plain JSON payloads unless mime-sniffing occurs.
* **Safe Markup Literals:** Code wrapping static internal HTML fragments in `Markup()` or `mark_safe()`.

## 12. ML Detection Challenges
* **MIME-Type Awareness:** A model looking only at string interpolation cannot always determine whether the surrounding framework handler will return `text/html` or `application/json`.
* **Template Separation:** In production codebases, the Python backend passes raw dictionaries to templates, and the XSS flaw exists solely in the `.html` Jinja file (e.g., `{{ bio | safe }}`). Pure Python source scanners cannot see the sink without analyzing multi-file context.

## 13. AST Detection Challenges
* **Tracking Framework Wrappers:** Detecting calls to `render_template_string` or `mark_safe` is straightforward in an AST, but verifying whether the argument is a literal string vs. a dynamically formatted string requires inspecting the argument's AST node type (`ast.JoinedStr`, `ast.Call`, `ast.BinOp`).
* **HTML Context Recognition:** ASTs cannot parse HTML structure inside Python string literals to verify if an injection point is inside an HTML tag, an attribute, or a `<script>` block.

## 14. Static-Analysis Challenges
* Distinguishing between intentional rich-text rendering sanitized with `bleach` and unvalidated unsafe markup.
* Tracing user-controlled data flow across asynchronous tasks or database roundtrips (Stored XSS).

## 15. Dataset-Labeling Considerations
* **Avoid Non-Web Python Code:** Python snippets that construct HTML for offline reporting or command-line help files must not be falsely labeled as XSS unless exposed to a browser context.
* **Explicit Safe Pairings:** The dataset must feature both `mark_safe(user_input)` (vulnerable) and `mark_safe(STATIC_BANNER)` or `escape(user_input)` (safe) to prevent the model from treating any occurrence of `mark_safe` as an automatic vulnerability indicator.

## 16. Remediation Guidance
1. Rely on template engine auto-escaping by storing templates in separate `.html` files and using `render_template()`.
2. Never pass user-controlled data to `Markup()`, `mark_safe()`, or `render_template_string()`.
3. If rich HTML formatting is required, sanitize user content using `nh3` or `bleach` against a strict allow-list of safe tags and attributes.
4. Set modern security headers: `Content-Security-Policy (CSP)` and `X-Content-Type-Options: nosniff`.

## 17. References
* [MITRE CWE-79: Cross-site Scripting](https://cwe.mitre.org/data/definitions/79.html)
* [OWASP Cross-Site Scripting (XSS) Prevention Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Cross_Site_Scripting_Prevention_Cheat_Sheet.html)
* [Jinja2 Template Auto-Escaping Documentation](https://jinja.palletsprojects.com/en/latest/templates/#html-escaping)
