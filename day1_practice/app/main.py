"""Streamlit UI only. Run: streamlit run app/main.py

Training prototype - fictional data only. Not a pharmacovigilance system; makes no
clinical, causality or reportability decisions.
"""
import logging
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from app import storage
from app.models import ALLOWED_TRANSITIONS, AE, REPORT_TYPES, REPORTER_TYPES, MAX_TEXT_LEN

st.set_page_config(page_title="Pharma Safety Intake Tracker", layout="wide")
st.title("Pharma Safety Intake Tracker")
st.warning(
    "Training prototype - use fictional data only. Do not enter real patient identifiers. "
    "This tool makes no clinical, causality or reportability decisions."
)

conn = storage.connect()

intake_tab, list_tab, audit_tab = st.tabs(["New report", "Reports", "Audit log"])

with intake_tab:
    # Type selector sits outside the form so AE-only fields appear immediately.
    report_type = st.radio("Report type", REPORT_TYPES, horizontal=True)
    with st.form("intake", clear_on_submit=False):
        product_name = st.text_input("Product name (fictional) *")
        batch_lot = st.text_input("Batch/lot number *")
        date_received = st.date_input("Date received *", value=date.today(), max_value=date.today())
        reporter_type = st.selectbox("Reporter type *", REPORTER_TYPES)
        description = st.text_area("Short description *", max_chars=MAX_TEXT_LEN)
        event_description, event_onset = "", None
        if report_type == AE:
            st.markdown("**Adverse event details**")
            event_description = st.text_area("Event description *", max_chars=MAX_TEXT_LEN)
            event_onset = st.date_input("Event onset date *", value=None, max_value=date.today())
        submitted = st.form_submit_button("Submit report")

    if submitted:
        data = {
            "report_type": report_type,
            "product_name": product_name,
            "batch_lot": batch_lot,
            "date_received": date_received,
            "reporter_type": reporter_type,
            "description": description,
            "event_description": event_description,
            "event_onset_date": event_onset,
        }
        try:
            ref = storage.create_report(conn, data)
            st.success(f"Report saved with reference {ref} (status: New).")
        except storage.ValidationError as e:
            st.error("Report not saved. Please fix:\n\n" + "\n".join(f"- {m}" for m in e.messages))
        except Exception as e:
            logging.getLogger(__name__).error("Save failed: %s", type(e).__name__)  # type only, no report content
            st.error("Report could not be saved due to an unexpected error. Nothing was recorded; please retry.")

with list_tab:
    reports = storage.list_reports(conn)
    if not reports:
        st.info("No reports yet.")
    for r in reports:
        c = st.columns([2, 3, 3, 2, 2, 2])
        c[0].write(r["ref"])
        c[1].write(r["report_type"])
        c[2].write(r["product_name"])
        c[3].write(r["date_received"])
        c[4].write(f"**{r['status']}**")
        nxt = ALLOWED_TRANSITIONS.get(r["status"])
        if nxt:
            if c[5].button(f"Move to {nxt}", key=f"btn_{r['ref']}"):
                try:
                    storage.update_status(conn, r["ref"], nxt)
                    st.rerun()
                except storage.StatusError as e:
                    st.error(str(e))
        else:
            c[5].write("Final")

with audit_tab:
    rows = storage.list_audit(conn)
    st.dataframe([dict(a) for a in rows], width="stretch")
