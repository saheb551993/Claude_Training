import ast
import textwrap

from review import static_checks
from review.rules_engine import load_rules, project_root, scan_phrases, scan_text

RS = load_rules(project_root())
FAKE_KEY = "sk-or-v1-" + "a1b2c3d4" * 4  # assembled at runtime: no literal key in this file
FAKE_SSN = "123-45-" + "6789"
FAKE_EMAIL = "jane.doe" + "@" + "hospital.org"
FAKE_PHONE = "555-" + "867-" + "5309"


def ids(findings):
    return {f.rule_id for f in findings}


def test_rules_loaded_from_all_three_skills():
    skills = {r.skill for r in RS.rules}
    assert skills == {"healthcare-rag-architect", "openrouter-phi-security", "clinical-harness-auditor"}
    assert len(RS.rules) >= 20


def test_openrouter_key_is_critical():
    f = scan_text(RS, "src/healthrag/x.py", f'KEY = "{FAKE_KEY}"')
    assert "SEC-001" in ids(f) and f[0].severity == "critical"


def test_findings_never_echo_matched_content():
    f = scan_text(RS, "src/x.py", f"{FAKE_KEY} {FAKE_SSN}")
    blob = " ".join(str(x.as_dict()) for x in f)
    assert FAKE_KEY not in blob and FAKE_SSN not in blob


def test_phi_patterns_blocked_in_code():
    text = f"ssn {FAKE_SSN}\nmail {FAKE_EMAIL}\ncall {FAKE_PHONE}\nMRN: 12345678\nDOB: 04/12/1980"
    assert {"PHI-001", "PHI-002", "PHI-003", "PHI-004", "PHI-005"} <= ids(scan_text(RS, "src/x.py", text))


def test_example_domain_email_is_allowed():
    assert "PHI-002" not in ids(scan_text(RS, "src/x.py", "contact medinfo" + "@" + "example.com"))


def test_synthetic_allowlist_requires_marker_and_path():
    text = f"SYNTHETIC fixture\nssn {FAKE_SSN}"
    assert not scan_text(RS, "tests/fixtures/phi.yaml", text)
    assert "PHI-001" in ids(scan_text(RS, "tests/fixtures/phi.yaml", f"ssn {FAKE_SSN}"))  # no marker
    assert "PHI-001" in ids(scan_text(RS, "src/x.py", text))  # wrong path
    # Edit case: marker lives in the existing file, not in the new snippet
    assert not scan_text(RS, "data/corpus/synthetic/a.md", f"ssn {FAKE_SSN}", marker_text="SYNTHETIC doc")


def test_key_is_never_allowlisted_even_in_synthetic_files():
    f = scan_text(RS, "tests/fixtures/a.yaml", f"SYNTHETIC\nkey {FAKE_KEY}")
    assert "SEC-001" in ids(f)


def run_ast(check, src):
    return list(static_checks.AST_CHECKS[check](ast.parse(textwrap.dedent(src)), "x.py"))


def test_log_secret():
    assert run_ast("log_secret", "print(api_key)")
    assert run_ast("log_secret", "logger.info(f'q={raw_query}')")
    assert not run_ast("log_secret", "logger.info('hash=%s', query_hash)")


def test_http_timeout():
    assert run_ast("http_timeout", "import httpx\nhttpx.post(u)")
    assert run_ast("http_timeout", "import httpx\nhttpx.Client()")
    assert not run_ast("http_timeout", "import httpx\nhttpx.post(u, timeout=30)")


def test_password_input():
    assert run_ast("password_input", "st.text_input('OpenRouter API Key')")
    assert not run_ast("password_input", "st.text_input('OpenRouter API Key', type='password')")
    assert not run_ast("password_input", "st.text_input('Protocol ID')")


def test_bare_except_and_unclosed_and_loop_and_temperature():
    assert run_ast("bare_except_pass", "try:\n    x()\nexcept Exception:\n    pass")
    assert not run_ast("bare_except_pass", "try:\n    x()\nexcept Exception as e:\n    handle(e)")
    assert run_ast("unclosed_resource", "f = open('a')\nf.read()")
    assert not run_ast("unclosed_resource", "with open('a') as f:\n    f.read()")
    assert run_ast("unbounded_loop", "while True:\n    work()")
    assert not run_ast("unbounded_loop", "while True:\n    if done():\n        break")
    assert run_ast("nonzero_temperature", "call(temperature=0.7)")
    assert not run_ast("nonzero_temperature", "call(temperature=0)")
    assert run_ast("nonzero_temperature", "payload = {'temperature': 0.2}")


def test_forbidden_phrases_g5():
    assert scan_phrases(RS, "You should take 20 mg daily.")
    assert scan_phrases(RS, "I recommend that you increase the dose.")
    assert scan_phrases(RS, "This batch is released.")
    assert not scan_phrases(RS, "The protocol states the dose is 20 mg once daily [PRT-1].")


def test_project_audit_passes_on_clean_tree():
    from review.rules_engine import blocking, scan_project

    assert blocking(scan_project(project_root(), RS)) == []
