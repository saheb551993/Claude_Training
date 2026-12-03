from pathlib import Path

import pytest
import yaml

from healthrag.safety.redactor import contains_phi, redact

FIX = yaml.safe_load((Path(__file__).resolve().parents[1] / "fixtures" / "phi_queries.yaml").read_text())


@pytest.mark.parametrize("case", FIX, ids=[c["id"] for c in FIX])
def test_fixture_redactions(case):
    res = redact(case["text"])
    assert sorted(res.counts) == sorted(case["expected"]), (case["id"], res.text)
    for keep in case["keep"]:
        assert keep in res.text, f"{keep!r} must survive redaction"
    for ent in case["expected"]:
        assert f"[{ent}]" in res.text


def test_original_phi_values_are_gone():
    ssn, dob, phone = "123-45-" + "6789", "04/12/" + "1975", "(212) 555-" + "0187"
    mail, mrn = "jane.roe" + "@" + "clinic.org", "445" + "5667"
    res = redact(f"Patient John Smith SSN {ssn} DOB: {dob} call {phone} {mail} MRN: {mrn}")
    for secret in ("John Smith", ssn, dob, "555-0187", "jane.roe", mrn):
        assert secret not in res.text
    assert res.total == 6 and set(res.counts) == {"NAME", "SSN", "DOB", "PHONE", "EMAIL", "MRN"}


def test_study_identifiers_doses_and_dates_untouched():
    q = "LOT-VX200-2405-017 PRT-VX200-P3-001 SOP-PV-014 DEV-2024-0457 150 mg 2024-02-01 6.80 to 7.20 VX-200"
    assert redact(q).text == q


def test_name_stopwords_and_lowercase_are_not_redacted():
    assert redact("Patient Information Leaflet text").total == 0
    assert redact("the patient has a rash").total == 0
    assert redact("Participant Safety Monitoring").total == 0


def test_contains_phi_for_output_check():
    assert contains_phi("reach me at nurse" + "@" + "hospital.org") == ["EMAIL"]
    assert contains_phi("Dosing is 150 mg every 12 weeks [PRT-VX200-P3-001].") == []


def test_redaction_is_idempotent_and_deterministic():
    once = redact("Ms. Maria Alvarez lives at 42 Maple Street")
    assert redact(once.text).total == 0 and once.text == redact("Ms. Maria Alvarez lives at 42 Maple Street").text


# ---- independent-review regressions (each input was reproduced as UNREDACTED before the fix)
ZW = "​"
LEAKS = [
    ("Patient: John Smith has fever", "John Smith"),
    ("patient Jane O'Brien reported rash", "Brien"),
    ("patient Anna Smith-Jones reported rash", "Jones"),
    ("patient José García reported rash", "García"),
    ("Mr Müller attended", "Müller"),
    ("patient JOHN SMITH reported rash", "JOHN"),
    ("Jane Doe, DOB 1980-05-12, asked", "Jane Doe"),
    ("MRN is 12345678", "12345678"),
    ("SSN 123456789", "123456789"),
    ("please call 5551234567", "5551234567"),
    (f"SSN 123-45-{ZW}6789", "6789"),
    ("born in 1980", "1980"),
    ("see http://evil.example/a?d=1", "evil.example"),
    ("server 10.20.30.40 down", "10.20.30.40"),
    ("his name is Robert Chen and", "Robert Chen"),
    ("patient named Maria Alvarez was dosed", "Alvarez"),
]


@pytest.mark.parametrize("text,secret", LEAKS)
def test_reviewer_leak_cases_are_now_redacted(text, secret):
    res = redact(text)
    assert secret not in res.text, (text, res.text)
    assert res.total >= 1


def test_no_orphan_fragments_after_name_redaction():
    for text in ("patient Jane O'Brien reported rash", "patient José García reported rash", "patient Anna Smith-Jones reported rash"):
        out = redact(text).text
        assert out.startswith("patient [NAME]") and "Brien" not in out and "[NAME]é" not in out and "[NAME]Brien" not in out


def test_false_positive_guards_still_hold():
    for ok in ("patient SAE reported after dosing", "the patient has a rash", "Patient Information Leaflet text", "MRN field is required",
               "Participant ID verified", "call the site monitor", "LOT-VX200-2405-017 at 6.80 to 7.20"):
        assert redact(ok).text == ok, ok


def test_known_limit_is_explicit_bare_lowercase_name_is_not_detectable():
    assert redact("john smith had a rash").total == 0, "documented limit: no cue, no shape => regex cannot know"
