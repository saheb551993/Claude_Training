from datetime import date, timedelta

import pytest

from app import storage
from app.models import AE, PQC
from app.validation import validate_report


def pqc(**kw):
    d = dict(report_type=PQC, product_name="Examplamab (fictional)", batch_lot="LOT-001",
             date_received=date.today(), reporter_type="Consumer", description="Cracked tablet.")
    d.update(kw)
    return d


def ae(**kw):
    d = pqc(report_type=AE, event_description="Mild headache.",
            event_onset_date=date.today() - timedelta(days=1))
    d.update(kw)
    return d


@pytest.fixture
def conn(tmp_path):
    return storage.connect(tmp_path / "t.db")


def test_valid_reports_have_no_errors():
    assert validate_report(pqc()) == []
    assert validate_report(ae()) == []


@pytest.mark.parametrize("field", ["product_name", "batch_lot", "description"])
def test_common_required_fields(field):
    assert validate_report(pqc(**{field: "  "}))


def test_ae_requires_event_fields_but_pqc_does_not():
    assert validate_report(ae(event_description=""))
    assert validate_report(ae(event_onset_date=None))
    assert validate_report(pqc(event_description="", event_onset_date=None)) == []


def test_date_rules():
    assert validate_report(pqc(date_received=date.today() + timedelta(days=1)))
    assert validate_report(ae(event_onset_date=date.today() + timedelta(days=1)))
    assert validate_report(ae(date_received=date.today() - timedelta(days=5)))  # onset after received


def test_create_report_generates_unique_refs_and_audit(conn):
    r1 = storage.create_report(conn, ae())
    r2 = storage.create_report(conn, pqc())
    assert r1 != r2 and r1.startswith("PSI-")
    audit = storage.list_audit(conn)
    assert {a["action"] for a in audit} == {"CREATED"} and len(audit) == 2


def test_invalid_report_not_saved(conn):
    with pytest.raises(storage.ValidationError):
        storage.create_report(conn, pqc(product_name=""))
    assert storage.list_reports(conn) == [] and storage.list_audit(conn) == []


def test_status_flow_and_audit(conn):
    ref = storage.create_report(conn, pqc())
    storage.update_status(conn, ref, "In Review")
    storage.update_status(conn, ref, "Closed")
    assert storage.list_reports(conn)[0]["status"] == "Closed"
    changes = [a for a in storage.list_audit(conn) if a["action"] == "STATUS_CHANGED"]
    assert [(a["from_status"], a["to_status"]) for a in reversed(changes)] == [
        ("New", "In Review"), ("In Review", "Closed")]


@pytest.mark.parametrize("target", ["Closed", "New", "Bogus"])
def test_invalid_transitions_rejected(conn, target):
    ref = storage.create_report(conn, pqc())
    with pytest.raises(storage.StatusError):
        storage.update_status(conn, ref, target)


def test_closed_cannot_reopen(conn):
    ref = storage.create_report(conn, pqc())
    storage.update_status(conn, ref, "In Review")
    storage.update_status(conn, ref, "Closed")
    with pytest.raises(storage.StatusError):
        storage.update_status(conn, ref, "In Review")


def test_audit_contains_no_report_text(conn):
    storage.create_report(conn, pqc(description="UNIQUE-SECRET-TEXT"))
    assert "UNIQUE-SECRET-TEXT" not in str([dict(a) for a in storage.list_audit(conn)])


def test_whitespace_event_description_rejected():
    assert validate_report(ae(event_description="   "))


def test_overlong_text_rejected():
    assert validate_report(pqc(description="x" * 1001))


def test_unknown_types_rejected():
    assert validate_report(pqc(report_type="Other"))
    assert validate_report(pqc(reporter_type="Alien"))


@pytest.mark.parametrize("text", ["call me on +44 20 7946 0958", "mail jane.doe@example.com"])
def test_personal_contact_details_rejected(text):
    assert validate_report(pqc(description=text))
    assert validate_report(ae(event_description=text))


def test_batch_number_not_flagged_as_phone():
    assert validate_report(pqc(description="Lot LOT-20261031 looked discoloured.")) == []


def test_references_increment_within_a_day(conn):
    r1 = storage.create_report(conn, pqc())
    r2 = storage.create_report(conn, pqc())
    assert r1.endswith("-0001") and r2.endswith("-0002")


def test_audit_is_append_only(conn):
    import sqlite3
    storage.create_report(conn, pqc())
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("UPDATE audit SET action='X'")
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("DELETE FROM audit")


def test_failed_status_change_writes_no_audit(conn):
    ref = storage.create_report(conn, pqc())
    with pytest.raises(storage.StatusError):
        storage.update_status(conn, ref, "Closed")
    assert len(storage.list_audit(conn)) == 1


def test_concurrent_connections_get_distinct_refs(tmp_path):
    db = tmp_path / "shared.db"
    c1, c2 = storage.connect(db), storage.connect(db)
    refs = {storage.create_report(c1, pqc()), storage.create_report(c2, pqc())}
    assert len(refs) == 2


def test_unknown_ref_status_change_rejected(conn):
    with pytest.raises(storage.StatusError):
        storage.update_status(conn, "PSI-NOPE", "In Review")


def test_email_in_product_or_batch_rejected():
    assert validate_report(pqc(product_name="x@example.com"))
    assert validate_report(pqc(batch_lot="x@example.com"))


def test_non_text_field_rejected_and_nothing_saved(conn):
    assert validate_report(pqc(product_name=123)) == ["Product name must be text."]
    with pytest.raises(storage.ValidationError):
        storage.create_report(conn, pqc(product_name=123))
    assert storage.list_reports(conn) == [] and storage.list_audit(conn) == []


def test_exact_validation_messages():
    errs = validate_report(pqc(product_name="", batch_lot=""))
    assert errs == ["Product name is required.", "Batch/lot number is required."]
    errs = validate_report(ae(event_description="", event_onset_date=None))
    assert errs == ["Event description is required for a suspected adverse event.",
                    "Event onset date is required for a suspected adverse event."]
