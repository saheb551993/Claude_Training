"""Constants for the Pharma Safety Intake Tracker (training prototype, fictional data only)."""

AE = "Suspected Adverse Event"
PQC = "Product Quality Complaint"
REPORT_TYPES = [AE, PQC]

REPORTER_TYPES = ["Healthcare Professional", "Consumer", "Other"]

NEW = "New"
IN_REVIEW = "In Review"
CLOSED = "Closed"
STATUSES = [NEW, IN_REVIEW, CLOSED]

# Only forward, one step at a time. No skipping, no reopening.
ALLOWED_TRANSITIONS = {NEW: IN_REVIEW, IN_REVIEW: CLOSED}

MAX_TEXT_LEN = 1000
