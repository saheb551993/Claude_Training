"""Pure validation: returns a list of human-readable messages (empty list = valid)."""
import re
from datetime import date

from .models import AE, MAX_TEXT_LEN, REPORT_TYPES, REPORTER_TYPES


# Light guard against real personal data in free text; not a complete PII detector.
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"\+?\d[\d\s().-]{7,}\d")


def _blank(value) -> bool:
    return value is None or (isinstance(value, str) and value.strip() == "")


def validate_report(data: dict, today: date | None = None) -> list[str]:
    today = today or date.today()
    errors: list[str] = []

    for field in ("product_name", "batch_lot", "description", "event_description"):
        if data.get(field) is not None and not isinstance(data[field], str):
            return [f"{field.replace('_', ' ').capitalize()} must be text."]

    if data.get("report_type") not in REPORT_TYPES:
        errors.append("Select a report type.")
    if _blank(data.get("product_name")):
        errors.append("Product name is required.")
    if _blank(data.get("batch_lot")):
        errors.append("Batch/lot number is required.")
    if data.get("reporter_type") not in REPORTER_TYPES:
        errors.append("Select a reporter type.")
    if _blank(data.get("description")):
        errors.append("Short description is required.")

    received = data.get("date_received")
    if not isinstance(received, date):
        errors.append("Date received is required.")
    elif received > today:
        errors.append("Date received cannot be in the future.")

    if data.get("report_type") == AE:
        if _blank(data.get("event_description")):
            errors.append("Event description is required for a suspected adverse event.")
        onset = data.get("event_onset_date")
        if not isinstance(onset, date):
            errors.append("Event onset date is required for a suspected adverse event.")
        elif onset > today:
            errors.append("Event onset date cannot be in the future.")
        elif isinstance(received, date) and onset > received:
            errors.append("Event onset date cannot be after the date received.")

    for field in ("product_name", "batch_lot", "description", "event_description"):
        if len(str(data.get(field) or "")) > MAX_TEXT_LEN:
            errors.append(f"{field.replace('_', ' ').capitalize()} must be {MAX_TEXT_LEN} characters or fewer.")

    for field in ("description", "event_description"):
        text = str(data.get(field) or "")
        if _EMAIL.search(text) or _PHONE.search(text):
            errors.append(
                f"{field.replace('_', ' ').capitalize()} appears to contain an email address or phone number. "
                "Remove it - use fictional data only."
            )

    for field in ("product_name", "batch_lot"):
        if _EMAIL.search(str(data.get(field) or "")):
            errors.append(f"{field.replace('_', ' ').capitalize()} appears to contain an email address. Remove it.")

    return errors
