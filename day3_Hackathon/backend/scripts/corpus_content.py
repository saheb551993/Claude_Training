"""Content of the SYNTHETIC sample corpus.

Every document is fictional. Section / rule / paragraph numbers are invented and are NOT real
statutory references. Entities and numbers are deliberately cross-linked across documents so that
multi-hop questions can be asked (see the 'Cross-document links' note at the bottom of this file).

Block types: ("h1", text) ("p", text) ("bullets", [text, ...]) ("table", [[header...], [row...], ...])
"""

# --------------------------------------------------------------------------------------
# TAX & REGULATORY SERVICES
# --------------------------------------------------------------------------------------
CBDT_CIRCULAR = dict(
    doc_id="TAX-001",
    file="tax/cbdt_circular_12_2024.pdf",
    fmt="pdf",
    title="CBDT Circular No. 12/2024 - TDS on Payments for Digital Services under Section 194Z",
    practice_area="tax",
    doc_type="circular",
    authority="Central Board of Direct Taxes (CBDT)",
    issue_date="2024-03-15",
    effective_date="2024-03-15",
    amendment_type="retrospective_clarification",
    blocks=[
        ("h1", "1. Background"),
        ("p", "The Central Board of Direct Taxes (CBDT), part of the Income Tax Department, issues this Circular "
              "No. 12/2024 dated 15 March 2024 to clarify the scope of Section 194Z. References in this Circular to "
              "the Income Tax Department, the Tax Authority or the Department are references to the CBDT and its "
              "field formations. Representations were received from industry bodies about whether payments to "
              "non-resident vendors for cloud hosting attract tax deduction at source."),
        ("h1", "2. Section 194Z - Deduction of tax at source on digital services"),
        ("p", "Under Section 194Z, any person responsible for paying a non-resident for digital services shall deduct "
              "tax at the rate of 2 percent (two percent) where the aggregate payments to that payee in a financial "
              "year exceed INR 5,00,000 (five lakh rupees). Section 194Z has been in force with effect from "
              "1 April 2022. The tax so deducted shall be deposited with the Central Government by the 7th day of the "
              "month following the month of deduction."),
        ("h1", "3. Clarification on cloud hosting (retrospective)"),
        ("p", "Explanation 2 to Section 194Z is clarificatory in nature. Cloud hosting charges, data storage "
              "charges, software-as-a-service subscriptions and online advertising are 'digital services' within the "
              "meaning of Section 194Z. This clarification applies retrospectively with effect from 1 April 2022, "
              "being the date on which Section 194Z came into force. Payers who did not deduct tax on cloud hosting "
              "payments made on or after 1 April 2022 are treated as payers who failed to deduct tax."),
        ("h1", "4. Compliance statement - Rule 37Z and Form 26Z"),
        ("p", "Under Rule 37Z, every payer shall furnish a quarterly statement in Form 26Z. The statement is due "
              "31 days after the end of each quarter. The requirement to file Form 26Z quarterly applies "
              "prospectively from 1 April 2024; no Form 26Z is required for quarters ending before that date."),
        ("h1", "5. Consequences of default"),
        ("bullets", [
            "Section 201Z: interest at 1 percent per month (or part of a month) from the date the tax was deductible "
            "until the date it is deducted or paid.",
            "Section 271Z: penalty equal to 100 percent of the tax that was not deducted.",
            "Section 156Z: the Assessing Officer issues a notice of demand; the amount must be paid within 30 days "
            "of service of the notice.",
        ]),
        ("h1", "6. Future amendments"),
        ("p", "The monetary threshold in Section 194Z and the quantum of penalty under Section 271Z may be revised by "
              "a Finance (Amendment) measure. Taxpayers should track subsequent amendment memoranda issued by the "
              "Ministry of Finance."),
    ],
)

GST_MINUTES = dict(
    doc_id="TAX-002",
    file="tax/gst_council_57th_minutes.pdf",
    fmt="pdf",
    title="Minutes of the 57th GST Council Meeting - E-invoicing and Input Service Distributor Rules",
    practice_area="tax",
    doc_type="minutes",
    authority="GST Council / Central Board of Indirect Taxes and Customs (CBIC)",
    issue_date="2024-12-03",
    effective_date="2025-04-01",
    amendment_type="prospective",
    blocks=[
        ("h1", "1. Meeting details"),
        ("p", "The 57th meeting of the GST Council was held on 3 December 2024. The Central Board of Indirect Taxes "
              "and Customs (CBIC), also referred to as the Indirect Tax Authority, will give effect to the "
              "recommendations through Circular No. 205/2024-GST."),
        ("h1", "2. E-invoicing threshold"),
        ("p", "The Council recommended that mandatory e-invoicing apply to every registered person whose aggregate "
              "turnover exceeds INR 5 crore in any preceding financial year. The earlier threshold was INR 10 crore. "
              "The revised threshold applies prospectively from 1 April 2025. An invoice issued without an "
              "Invoice Reference Number (IRN) by a person covered by the mandate is not a valid tax invoice."),
        ("h1", "3. Input Service Distributor (ISD) - Rule 39S"),
        ("p", "Under Rule 39S, a person with a common-service cost pool shared among multiple GSTIN registrations "
              "must register as an Input Service Distributor (ISD) and distribute input tax credit only through an "
              "ISD invoice. ISD registration becomes mandatory with effect from 1 April 2025 (prospective)."),
        ("p", "Clarification (retrospective): ISD credit distributed through ordinary cross-charge invoices "
              "before 1 April 2025 shall not be denied solely on the ground that the distributor was not "
              "registered as an ISD, with effect from 1 July 2017. This is a clarificatory change."),
        ("h1", "4. Penalty for non-compliance - Section 122Z"),
        ("p", "Failure to issue an e-invoice where mandated attracts a penalty of INR 10,000 per invoice under "
              "Section 122Z, or the amount of tax evaded, whichever is higher."),
        ("h1", "5. Other decisions"),
        ("bullets", [
            "The Council noted that no change was recommended to the GST rate on cloud services at this meeting.",
            "Trade facilitation: a 30-day grace period for e-invoice reporting on the Invoice Registration Portal "
            "applies to taxpayers with turnover below INR 10 crore.",
        ]),
    ],
)

TAX_AMENDMENT_MEMO = dict(
    doc_id="TAX-004",
    file="tax/finance_amendment_memo_am03_2024.docx",
    fmt="docx",
    title="Finance (Amendment) Memorandum AM-03/2024 - Revision of Section 194Z Threshold and Section 271Z Penalty",
    practice_area="tax",
    doc_type="memo",
    authority="Ministry of Finance / Department of Revenue",
    issue_date="2024-11-05",
    effective_date="2025-04-01",
    amendment_type="prospective",
    blocks=[
        ("h1", "1. Purpose"),
        ("p", "This Finance (Amendment) Memorandum AM-03/2024 dated 5 November 2024 explains the changes proposed to "
              "Section 194Z and Section 271Z. The Central Board of Direct Taxes (CBDT) will notify implementing "
              "rules. The Income Tax Department will update its compliance forms accordingly."),
        ("h1", "2. Changes in Section 194Z"),
        ("p", "The aggregate payment threshold for tax deduction at source under Section 194Z is raised from "
              "INR 5,00,000 to INR 10,00,000 per payee per financial year. The rate of 2 percent is unchanged. "
              "The change applies prospectively from 1 April 2025 and does not affect payments made in any "
              "financial year ending on or before 31 March 2025."),
        ("h1", "3. Changes in Section 271Z"),
        ("p", "For a first default, the penalty under Section 271Z is reduced from 100 percent to 50 percent of the tax "
              "not deducted, provided the payer deposits the tax with interest within 30 days of receiving a notice. "
              "This relief applies prospectively from 1 April 2025. No relief applies to defaults relating to "
              "financial years ending on or before 31 March 2025."),
        ("h1", "4. Summary of changes"),
        ("table", [
            ["Provision", "Before amendment", "After amendment", "Effective from", "Nature"],
            ["Section 194Z threshold", "INR 5,00,000", "INR 10,00,000", "1 April 2025", "Prospective"],
            ["Section 194Z rate", "2 percent", "2 percent (unchanged)", "-", "-"],
            ["Section 271Z penalty (first default)", "100 percent of tax", "50 percent if cured within 30 days",
             "1 April 2025", "Prospective"],
            ["Section 201Z interest", "1 percent per month", "1 percent per month (unchanged)", "-", "-"],
        ]),
        ("h1", "5. Transitional note"),
        ("p", "Cloud hosting payments made before 1 April 2025 continue to be governed by the threshold of "
              "INR 5,00,000 and the penalty of 100 percent, consistent with CBDT Circular No. 12/2024, which "
              "clarified retrospectively that cloud hosting is a digital service."),
    ],
)

TAX_NOTICE = dict(
    doc_id="TAX-005",
    file="tax/notice_of_demand_zenith_2024.docx",
    fmt="docx",
    title="Notice of Demand under Section 156Z - Zenith Components Private Limited (AY 2024-25)",
    practice_area="tax",
    doc_type="notice",
    authority="Income Tax Department - Assessing Officer, Ward 3(1), New Delhi",
    issue_date="2024-12-02",
    effective_date="2024-12-02",
    amendment_type="none",
    blocks=[
        ("h1", "1. Notice details"),
        ("p", "Notice of Demand under Section 156Z dated 2 December 2024, issued by the Assessing Officer, Ward 3(1), "
              "New Delhi, of the Income Tax Department (the Tax Authority) to Zenith Components Private Limited "
              "(PAN: SYNTH1234Z) for Assessment Year 2024-25 (Financial Year 2023-24)."),
        ("h1", "2. Grounds"),
        ("p", "During the financial year 2023-24, Zenith Components Private Limited paid an aggregate of "
              "INR 15.75 crore to Nimbus Cloud Pte Ltd, Singapore, for cloud hosting services. The payments exceed "
              "the threshold of INR 5,00,000 under Section 194Z. No tax was deducted at source. Relying on "
              "CBDT Circular No. 12/2024, which clarifies retrospectively with effect from 1 April 2022 that cloud "
              "hosting is a digital service, the Assessing Officer treats the assessee as an assessee in default."),
        ("h1", "3. Computation of demand"),
        ("table", [
            ["Component", "Basis", "Amount (INR)"],
            ["Tax not deducted", "2 percent of INR 15.75 crore (Section 194Z)", "31,50,000"],
            ["Interest", "Section 201Z: 1 percent per month for 18 months", "5,67,000"],
            ["Penalty", "Section 271Z: 100 percent of tax not deducted", "31,50,000"],
            ["Total demand", "", "68,67,000"],
        ]),
        ("h1", "4. Payment and appeal"),
        ("p", "The total demand of INR 68,67,000 (INR 68.67 lakh) must be paid within 30 days of service of this "
              "notice, that is, on or before 1 January 2025. The assessee may file an appeal under Section 246Z "
              "within 30 days. An appeal does not by itself stay recovery unless a stay is granted."),
        ("h1", "5. Note to the assessee"),
        ("p", "The Tax Authority records that the assessee's TDS compliance procedures did not list cloud hosting "
              "among the categories of payments subject to deduction at source."),
    ],
)

TAX_SOP = dict(
    doc_id="TAX-006",
    file="tax/zenith_tds_compliance_sop_v2_1.docx",
    fmt="docx",
    title="Zenith Components Pvt Ltd - TDS Compliance Standard Operating Procedure v2.1",
    practice_area="tax",
    doc_type="sop",
    authority="Zenith Components Private Limited - Finance Department (internal)",
    issue_date="2023-01-01",
    effective_date="2023-01-01",
    amendment_type="none",
    blocks=[
        ("h1", "1. Purpose and ownership"),
        ("p", "This Standard Operating Procedure (SOP) v2.1 dated 1 January 2023 governs tax deduction at source "
              "(TDS) for Zenith Components Private Limited. The process owner is Priya Nair, Head of Finance. "
              "The SOP is reviewed annually; the last review was January 2023."),
        ("h1", "2. Payments in scope for Section 194Z"),
        ("p", "Finance shall deduct tax at 2 percent under Section 194Z on payments above INR 5,00,000 in a financial "
              "year to non-resident vendors for the following digital services:"),
        ("bullets", [
            "Software licensing and software subscriptions",
            "Online advertising and marketing platforms",
            "Streaming and digital content services",
        ]),
        ("h1", "3. Procedure"),
        ("bullets", [
            "Step 1: Accounts Payable flags every non-resident vendor at onboarding.",
            "Step 2: Before payment, the Finance Analyst checks the nature of service against the in-scope list.",
            "Step 3: Where in scope, deduct tax at 2 percent and deposit by the 7th of the following month.",
            "Step 4: Maintain deduction records for 8 years.",
        ]),
        ("h1", "4. Escalation"),
        ("p", "Queries about whether a payment is in scope are escalated to the Head of Finance. Correspondence from "
              "the Income Tax Department (the Tax Authority) must be forwarded to the Head of Finance and the "
              "Company Secretary within 2 working days."),
        ("h1", "5. Known limitations"),
        ("p", "This version of the SOP does not list cloud hosting or data storage as in-scope services and has not "
              "been updated for CBDT Circular No. 12/2024."),
    ],
)

TAX_RATES_TABLE = dict(
    doc_id="TAX-003",
    file="tax/tax_rates_table.json",
    fmt="json",
    title="Reference Table - Direct and Indirect Tax Rates, Thresholds and Penalties (Synthetic)",
    practice_area="tax",
    doc_type="table",
    authority="Compiled from CBDT Circular 12/2024, Memorandum AM-03/2024 and 57th GST Council minutes",
    issue_date="2024-12-03",
    effective_date="2022-04-01",
    amendment_type="mixed",
    records=[
        dict(record_id="TR-01", reference="Section 194Z", nature="TDS on digital services paid to non-residents - threshold and rate (original)",
             threshold_inr=500000, rate_percent=2, effective_from="2022-04-01", effective_to="2025-03-31",
             amendment_type="original", source="CBDT Circular 12/2024"),
        dict(record_id="TR-02", reference="Section 194Z (as amended)", nature="TDS on digital services paid to non-residents - revised threshold",
             threshold_inr=1000000, rate_percent=2, effective_from="2025-04-01", effective_to=None,
             amendment_type="prospective", source="Memorandum AM-03/2024"),
        dict(record_id="TR-03", reference="Explanation 2 to Section 194Z", nature="Cloud hosting is a digital service (clarification)",
             threshold_inr=None, rate_percent=2, effective_from="2022-04-01", effective_to=None,
             amendment_type="retrospective_clarification", source="CBDT Circular 12/2024"),
        dict(record_id="TR-04", reference="Section 201Z", nature="Interest on failure to deduct tax",
             threshold_inr=None, rate_percent=1, unit="per month", effective_from="2022-04-01", effective_to=None,
             amendment_type="original", source="CBDT Circular 12/2024"),
        dict(record_id="TR-05", reference="Section 271Z", nature="Penalty for failure to deduct tax - 100 percent of tax not deducted",
             threshold_inr=None, rate_percent=100, effective_from="2022-04-01", effective_to="2025-03-31",
             amendment_type="original", source="CBDT Circular 12/2024"),
        dict(record_id="TR-06", reference="Section 271Z (as amended)", nature="Penalty for first default cured within 30 days - 50 percent of tax not deducted",
             threshold_inr=None, rate_percent=50, effective_from="2025-04-01", effective_to=None,
             amendment_type="prospective", source="Memorandum AM-03/2024"),
        dict(record_id="TR-07", reference="Rule 37Z / Form 26Z", nature="Quarterly TDS statement due 31 days after quarter end",
             threshold_inr=None, rate_percent=None, effective_from="2024-04-01", effective_to=None,
             amendment_type="prospective", source="CBDT Circular 12/2024"),
        dict(record_id="TR-08", reference="E-invoicing (GST)", nature="Mandatory e-invoicing where aggregate turnover exceeds INR 5 crore",
             threshold_inr=50000000, rate_percent=None, effective_from="2025-04-01", effective_to=None,
             amendment_type="prospective", source="57th GST Council minutes"),
        dict(record_id="TR-09", reference="E-invoicing (GST) - earlier", nature="Mandatory e-invoicing where aggregate turnover exceeds INR 10 crore",
             threshold_inr=100000000, rate_percent=None, effective_from="2023-08-01", effective_to="2025-03-31",
             amendment_type="original", source="57th GST Council minutes"),
        dict(record_id="TR-10", reference="Rule 39S (ISD)", nature="Mandatory ISD registration for distribution of common-service input tax credit",
             threshold_inr=None, rate_percent=None, effective_from="2025-04-01", effective_to=None,
             amendment_type="prospective", source="57th GST Council minutes"),
        dict(record_id="TR-11", reference="Section 122Z", nature="Penalty per invoice for failure to issue e-invoice: INR 10,000 or tax evaded, whichever is higher",
             threshold_inr=10000, rate_percent=None, effective_from="2025-04-01", effective_to=None,
             amendment_type="prospective", source="57th GST Council minutes"),
    ],
)

# --------------------------------------------------------------------------------------
# RISK ADVISORY & GOVERNANCE (GRC)
# --------------------------------------------------------------------------------------
RBI_KYC = dict(
    doc_id="GRC-001",
    file="grc/rbi_kyc_master_direction.pdf",
    fmt="pdf",
    title="Reserve Bank of India - Master Direction on Know Your Customer (KYC) and PMLA Obligations",
    practice_area="grc",
    doc_type="master_direction",
    authority="Reserve Bank of India (RBI)",
    issue_date="2025-02-20",
    effective_date="2025-04-01",
    amendment_type="prospective",
    blocks=[
        ("h1", "1. Applicability"),
        ("p", "This Master Direction issued by the Reserve Bank of India (RBI), also referred to as the Reserve Bank "
              "or the Regulator, applies to every Regulated Entity (RE), including banks and non-banking financial "
              "companies. It takes effect on 1 April 2025 and applies prospectively to customer relationships "
              "from that date, subject to the retrospective clarification in paragraph 12."),
        ("h1", "2. Paragraph 16 - Customer Due Diligence (CDD)"),
        ("p", "An RE shall undertake Customer Due Diligence before establishing an account-based relationship. CDD "
              "includes verification of identity, address and the purpose and intended nature of the relationship."),
        ("h1", "3. Paragraph 18 - Beneficial Owner"),
        ("p", "Where the customer is a company, the RE shall identify the beneficial owner, being the natural person "
              "who, alone or together, holds 10 percent or more of the ownership of the company or exercises "
              "control through other means."),
        ("h1", "4. Paragraph 21 - Periodic KYC updation"),
        ("table", [
            ["Customer risk category", "Maximum interval for KYC updation"],
            ["High risk", "Every 2 years"],
            ["Medium risk", "Every 8 years"],
            ["Low risk", "Every 10 years"],
        ]),
        ("h1", "5. Paragraph 29 - Suspicious Transaction Reports (STR)"),
        ("p", "An RE shall furnish a Suspicious Transaction Report to the Financial Intelligence Unit - India "
              "(FIU-IND) within 7 working days of arriving at a conclusion that a transaction is suspicious."),
        ("h1", "6. Paragraph 30 - Cash Transaction Reports"),
        ("p", "Cash Transaction Reports shall be filed with FIU-IND by the 15th day of the succeeding month."),
        ("h1", "7. Paragraph 33 - Record retention"),
        ("p", "Records of identification and transactions shall be preserved for at least 5 years after the "
              "business relationship has ended."),
        ("h1", "8. Paragraph 41 - Penalties"),
        ("p", "Failure to comply attracts penalties under Section 13 of the Prevention of Money Laundering Act (PMLA) "
              "of INR 10,000 to INR 1,00,000 for each failure. In addition the RBI may impose a monetary penalty of up "
              "to INR 1 crore per breach on the RE."),
        ("h1", "9. Paragraph 12 - Video-based customer identification (retrospective clarification)"),
        ("p", "Accounts opened through Video-based Customer Identification Process (V-CIP) on or after 1 January 2021 "
              "are treated as validly KYC-compliant, with retrospective effect from that date. This is a "
              "clarificatory change and requires no re-verification."),
    ],
)

SEBI_BRSR = dict(
    doc_id="GRC-002",
    file="grc/sebi_brsr_guidelines.pdf",
    fmt="pdf",
    title="SEBI Circular - Business Responsibility and Sustainability Reporting (BRSR) and BRSR Core",
    practice_area="grc",
    doc_type="circular",
    authority="Securities and Exchange Board of India (SEBI)",
    issue_date="2024-07-10",
    effective_date="2024-04-01",
    amendment_type="prospective",
    blocks=[
        ("h1", "1. Applicability"),
        ("p", "This SEBI circular dated 10 July 2024 requires the top 1000 listed entities by market capitalisation to "
              "file the Business Responsibility and Sustainability Report (BRSR) as part of the annual report. BRSR "
              "Core is a subset of 9 key performance attributes that are subject to assurance."),
        ("h1", "2. Phased reasonable assurance of BRSR Core"),
        ("table", [
            ["Market-cap band", "Reasonable assurance of BRSR Core from"],
            ["Top 150 listed entities", "FY 2024-25"],
            ["Top 250 listed entities", "FY 2025-26"],
            ["Top 500 listed entities", "FY 2026-27"],
            ["Top 1000 listed entities", "FY 2027-28"],
        ]),
        ("h1", "3. Value-chain disclosures"),
        ("p", "The top 250 listed entities shall make value-chain disclosures for their upstream and downstream "
              "partners accounting for 2 percent or more of purchases or sales, from FY 2025-26 (prospective). "
              "Value-chain assurance is voluntary for the first two years."),
        ("h1", "4. Penalty for non-compliance"),
        ("p", "Non-filing or incomplete filing of the BRSR attracts a penalty under Section 15A(b) of the SEBI Act of "
              "INR 1,00,000 per day of default, subject to a maximum of INR 1 crore."),
        ("h1", "5. Risk management linkage"),
        ("p", "Listed entities are encouraged to align ESG risk identification with the ISO 31000 risk management "
              "framework: establish context, identify, analyse, evaluate and treat risks, and monitor and review."),
    ],
)

GRC_CONTROLS = dict(
    doc_id="GRC-003",
    file="grc/northbridge_controls_and_risk_register.docx",
    fmt="docx",
    title="Northbridge Finance Limited - Internal Controls Matrix and ISO 31000 Risk Register (Q3 FY2024-25)",
    practice_area="grc",
    doc_type="controls_matrix",
    authority="Northbridge Finance Limited - Compliance and Internal Audit (internal)",
    issue_date="2025-01-15",
    effective_date="2025-01-15",
    amendment_type="none",
    blocks=[
        ("h1", "1. Entity profile"),
        ("p", "Northbridge Finance Limited (the Regulated Entity, or RE) is a non-banking financial company listed on "
              "the NSE. By market capitalisation it ranks 312th among listed entities. The Chief Compliance Officer "
              "is Ananya Rao. The RE has 2,100 customers classified as high risk."),
        ("h1", "2. Controls matrix"),
        ("table", [
            ["Control ID", "Control description", "Regulatory obligation", "Owner", "Effectiveness (Q3)"],
            ["CTL-KYC-01", "Customer Due Diligence at onboarding", "RBI KYC Master Direction, Para 16",
             "Head of Operations", "Effective"],
            ["CTL-KYC-02", "Beneficial owner identification at 10 percent ownership", "RBI KYC Master Direction, Para 18",
             "Head of Operations", "Effective"],
            ["CTL-KYC-03", "Periodic KYC updation: high-risk every 2 years", "RBI KYC Master Direction, Para 21",
             "Chief Compliance Officer", "Partially effective: 340 of 2,100 high-risk accounts overdue"],
            ["CTL-STR-01", "File STR with FIU-IND within 7 working days", "RBI KYC Master Direction, Para 29",
             "Chief Compliance Officer", "Partially effective: 9 of 54 STRs filed late in Q3"],
            ["CTL-ESG-01", "BRSR Core reasonable assurance readiness", "SEBI BRSR circular, assurance phasing",
             "Head of Sustainability", "Not yet required"],
        ]),
        ("h1", "3. ISO 31000 risk register"),
        ("table", [
            ["Risk ID", "Risk", "Likelihood (1-5)", "Impact (1-5)", "Inherent score", "Treatment"],
            ["R-02", "KYC updation backlog for high-risk accounts", "4", "4", "16",
             "Mitigate: clear backlog by 31 March 2025 via automated re-KYC outreach"],
            ["R-07", "Delayed STR filing", "3", "5", "15",
             "Mitigate: automated alert at day 5 of the 7-working-day window"],
            ["R-11", "BRSR assurance readiness", "2", "3", "6",
             "Accept and monitor: assurance applies from FY 2026-27 for the top 500 band"],
        ]),
        ("h1", "4. Penalty exposure assessment"),
        ("p", "For the 340 overdue high-risk KYC accounts, PMLA Section 13 exposure is up to INR 1,00,000 per failure, "
              "equal to a maximum of INR 3.4 crore. For the 9 late STRs the exposure is up to INR 9,00,000. "
              "Separately the RBI may impose up to INR 1 crore per breach. The Audit Committee has asked for a "
              "remediation plan for CTL-KYC-03 and CTL-STR-01."),
    ],
)

GRC_PENALTY_CSV = dict(
    doc_id="GRC-004",
    file="grc/grc_penalty_schedule.csv",
    fmt="csv",
    title="Penalty Schedule - KYC, PMLA and SEBI Obligations (Synthetic)",
    practice_area="grc",
    doc_type="table",
    authority="Compiled from RBI KYC Master Direction and SEBI BRSR circular",
    issue_date="2025-02-20",
    effective_date="2025-04-01",
    amendment_type="prospective",
    header=["obligation_id", "regulation", "reference", "obligation", "penalty_basis", "min_penalty_inr", "max_penalty_inr"],
    rows=[
        ["PS-01", "RBI KYC Master Direction", "Para 16", "Customer Due Diligence before account opening", "PMLA Section 13 per failure", "10000", "100000"],
        ["PS-02", "RBI KYC Master Direction", "Para 18", "Identify beneficial owner at 10 percent ownership", "PMLA Section 13 per failure", "10000", "100000"],
        ["PS-03", "RBI KYC Master Direction", "Para 21", "Periodic KYC updation (high risk every 2 years)", "PMLA Section 13 per failure", "10000", "100000"],
        ["PS-04", "RBI KYC Master Direction", "Para 29", "STR to FIU-IND within 7 working days", "PMLA Section 13 per failure", "10000", "100000"],
        ["PS-05", "RBI KYC Master Direction", "Para 30", "Cash Transaction Report by 15th of next month", "PMLA Section 13 per failure", "10000", "100000"],
        ["PS-06", "RBI KYC Master Direction", "Para 41", "Any breach - RBI monetary penalty on the RE", "RBI penalty per breach", "0", "10000000"],
        ["PS-07", "SEBI BRSR circular", "Section 15A(b) SEBI Act", "File BRSR and BRSR Core assurance as phased", "INR 1,00,000 per day of default", "100000", "10000000"],
    ],
)

# --------------------------------------------------------------------------------------
# DEAL ADVISORY & CORPORATE FINANCE
# --------------------------------------------------------------------------------------
SPA = dict(
    doc_id="DEAL-001",
    file="deals/spa_project_falcon.docx",
    fmt="docx",
    title="Share Purchase Agreement - Project Falcon (Acme Global Holdings Pte Ltd / Zenith Components Pvt Ltd)",
    practice_area="deals",
    doc_type="spa",
    authority="Parties to the agreement",
    issue_date="2024-11-12",
    effective_date="2024-11-12",
    amendment_type="none",
    blocks=[
        ("h1", "Clause 1. Parties and definitions"),
        ("p", "This Share Purchase Agreement dated 12 November 2024 is made between Acme Global Holdings Pte Ltd, "
              "Singapore (the Buyer), Rohan Mehta and the Mehta Family Trust (the Sellers), and Zenith Components "
              "Private Limited (the Target) in respect of Project Falcon."),
        ("p", "'Tax Authority' means the Central Board of Direct Taxes, the Income Tax Department and any other "
              "authority that administers direct or indirect tax in India. 'Governmental Authority' includes the "
              "Tax Authority and the Reserve Bank of India."),
        ("h1", "Clause 3. Purchase Price"),
        ("p", "The Buyer shall acquire 74 percent of the issued equity share capital of the Target for a purchase "
              "price of INR 518 crore (the Purchase Price), payable in cash at Closing, of which INR 51.8 crore "
              "(10 percent) shall be placed in escrow for 18 months. The Purchase Price is based on an equity value of "
              "INR 700 crore determined by a Registered Valuer under the Companies Act 2013 valuation standards."),
        ("h1", "Clause 4. Conditions Precedent"),
        ("bullets", [
            "4.1 The Buyer's acquisition of 74 percent is made under the automatic route under the FEMA "
            "Non-debt Instruments framework; any acquisition above 74 percent requires prior Government approval.",
            "4.2 Delivery of a valuation certificate by a Registered Valuer confirming that the price is not "
            "less than fair value.",
            "4.3 No Material Adverse Change has occurred between signing and Closing.",
            "4.4 Target Closing Date is 31 January 2025. Long Stop Date is 30 April 2025.",
        ]),
        ("h1", "Clause 6. Warranties"),
        ("p", "6.4 Tax warranty: the Sellers warrant that the Target has deducted and deposited all tax at source "
              "required by law, including under Section 194Z, and that it has received no notice of demand from the "
              "Tax Authority except as disclosed in the Disclosure Letter. The Disclosure Letter dated "
              "12 November 2024 discloses no tax notices."),
        ("h1", "Clause 8. Indemnities"),
        ("p", "8.1 General indemnity: the Sellers shall indemnify the Buyer for losses arising from breach of any "
              "warranty. The Sellers are not liable for a claim until aggregate losses exceed INR 1 crore "
              "(the Basket, operating as a deductible). The aggregate liability of the Sellers under clause 8.1 is "
              "capped at 20 percent of the Purchase Price, that is INR 103.6 crore (the Cap)."),
        ("p", "8.2 Specific Tax Indemnity: the Sellers shall indemnify the Buyer, on a rupee-for-rupee basis, for "
              "all taxes, interest and penalties of the Target relating to periods before Closing, including any "
              "demand raised by the Tax Authority after Closing or before. The Basket and the Cap in clause 8.1 do not "
              "apply to clause 8.2. Liability under clause 8.2 is limited to the Purchase Price and survives for "
              "7 years."),
        ("p", "8.3 Claims procedure: the Buyer shall give written notice of a claim within 90 days of becoming aware "
              "of it."),
        ("h1", "Clause 9. Material Adverse Change (MAC)"),
        ("p", "9.1 'Material Adverse Change' means any event or circumstance occurring between signing and Closing "
              "that results in or is reasonably likely to result in any of the following:"),
        ("bullets", [
            "(a) a decline of more than 15 percent in the Target's EBITDA compared with the EBITDA of "
            "INR 80 crore for FY 2023-24 (that is, a decline of more than INR 12 crore);",
            "(b) a Regulatory Event, meaning any demand, assessment or penalty raised by the Tax Authority or any "
            "Governmental Authority against the Target exceeding INR 50,00,000 (INR 50 lakh) individually or in the "
            "aggregate;",
            "(c) termination of, or reduction by more than 30 percent in revenue from, the Target's largest "
            "customer, Varuna Auto Ltd.",
        ]),
        ("p", "9.2 Upon a Material Adverse Change the Buyer may, by written notice, terminate this Agreement or "
              "renegotiate the Purchase Price. If the Buyer terminates for a Material Adverse Change, the Sellers "
              "shall reimburse the Buyer's documented costs up to INR 2 crore. If the Sellers withdraw from the "
              "transaction without cause, the Sellers shall pay a break fee of INR 10 crore."),
        ("h1", "Clause 11. Governing law and disputes"),
        ("p", "This Agreement is governed by the laws of India. Disputes shall be referred to arbitration seated in "
              "Singapore under the SIAC rules."),
    ],
)

FEMA_NOTE = dict(
    doc_id="DEAL-002",
    file="deals/fema_fcra_advisory_note.pdf",
    fmt="pdf",
    title="Advisory Note - FEMA Foreign Investment Rules and FCRA (Project Falcon)",
    practice_area="deals",
    doc_type="advisory_note",
    authority="Deal Advisory team (prepared for Project Falcon)",
    issue_date="2024-10-30",
    effective_date="2024-10-30",
    amendment_type="none",
    blocks=[
        ("h1", "1. Scope"),
        ("p", "This note summarises foreign exchange rules relevant to the proposed acquisition by Acme Global "
              "Holdings Pte Ltd, Singapore, of equity in Zenith Components Private Limited (Project Falcon)."),
        ("h1", "2. Sectoral cap and route"),
        ("p", "Zenith Components operates in precision engineering components. Foreign investment in this sector is "
              "permitted under the automatic route up to 74 percent of equity. Investment above 74 percent requires "
              "prior approval of the Government of India. The proposed acquisition of exactly 74 percent therefore "
              "falls within the automatic route."),
        ("h1", "3. Pricing guidelines"),
        ("p", "Where equity is transferred from a resident to a non-resident, the price shall not be less than the "
              "fair value determined by a Registered Valuer or a Merchant Banker using an internationally "
              "accepted pricing methodology. The independent valuation report for Zenith Components values the "
              "equity at INR 700 crore, so the price for a 74 percent stake must not be lower than INR 518 crore."),
        ("h1", "4. Reporting - Form FC-TRS"),
        ("p", "The transfer must be reported in Form FC-TRS within 60 days of the receipt of consideration or the "
              "transfer of shares, whichever is earlier. Deferred consideration, including escrow, is permitted up to "
              "25 percent of the total consideration for a period not exceeding 18 months."),
        ("h1", "5. Consequences of contravention"),
        ("p", "Contravention of FEMA attracts a penalty under Section 13 of FEMA of up to three times the sum "
              "involved, where quantifiable. Contraventions may be compounded with the Reserve Bank of India."),
        ("h1", "6. FCRA - foreign contribution"),
        ("p", "The Foreign Contribution (Regulation) Act (FCRA) applies to associations and persons that accept "
              "foreign contribution for cultural, economic, educational, religious or social programmes, and "
              "requires prior registration or permission. FCRA does not apply to a commercial acquisition of "
              "equity by a foreign company. This note does not assess whether the Mehta Family Trust, as a "
              "Seller, receives any foreign contribution."),
    ],
)

VALUATION_REPORT = dict(
    doc_id="DEAL-003",
    file="deals/valuation_report_zenith.pdf",
    fmt="pdf",
    title="Independent Valuation Report - Zenith Components Private Limited",
    practice_area="deals",
    doc_type="valuation_report",
    authority="Prism Valuation Advisors LLP (Registered Valuer)",
    issue_date="2024-10-25",
    effective_date="2024-09-30",
    amendment_type="none",
    blocks=[
        ("h1", "1. Engagement"),
        ("p", "Prism Valuation Advisors LLP, a Registered Valuer under the Companies Act 2013 valuation framework, "
              "was engaged by Acme Global Holdings Pte Ltd to value 100 percent of the equity of Zenith Components "
              "Private Limited as at 30 September 2024. The report is dated 25 October 2024."),
        ("h1", "2. Summary of valuation"),
        ("table", [
            ["Item", "Value"],
            ["Revenue FY 2023-24", "INR 640 crore"],
            ["EBITDA FY 2023-24", "INR 80 crore"],
            ["Enterprise value (9.0x EV/EBITDA)", "INR 720 crore"],
            ["Net debt", "INR 20 crore"],
            ["Equity value (point estimate)", "INR 700 crore"],
            ["Equity value (range)", "INR 680 crore to INR 720 crore"],
        ]),
        ("h1", "3. Methodology"),
        ("p", "The valuation uses the discounted cash flow method and the comparable companies method, weighted "
              "equally. The discount rate is 13 percent. The terminal growth rate is 4 percent."),
        ("h1", "4. Key risks and contingent items"),
        ("bullets", [
            "Customer concentration: Varuna Auto Ltd accounts for 34 percent of revenue. Loss of this customer "
            "would materially reduce EBITDA.",
            "Tax contingency: payments of INR 15.75 crore to Nimbus Cloud Pte Ltd, Singapore, for cloud hosting "
            "were made without deduction of tax at source under Section 194Z. The potential tax of INR 31.5 lakh "
            "is not provided for in the valuation. Interest and penalty could add to the exposure.",
            "Working capital is seasonal and peaks in the third quarter.",
        ]),
        ("h1", "5. Limitations"),
        ("p", "The valuer relied on information provided by management and has not audited it. The valuation does "
              "not account for events after 30 September 2024."),
    ],
)

ALL_DOCS = [
    CBDT_CIRCULAR, GST_MINUTES, TAX_RATES_TABLE, TAX_AMENDMENT_MEMO, TAX_NOTICE, TAX_SOP,
    RBI_KYC, SEBI_BRSR, GRC_CONTROLS, GRC_PENALTY_CSV,
    SPA, FEMA_NOTE, VALUATION_REPORT,
]

# Cross-document links (for later multi-hop evaluation):
#  * TAX-005 notice (Zenith, Nimbus Cloud, INR 68.67 lakh)  -> TAX-001 circular (retrospective clarification)
#    -> DEAL-001 SPA clause 9.1(b) MAC (> INR 50 lakh) and clause 8.2 Specific Tax Indemnity (no basket / cap).
#  * TAX-006 SOP omits cloud hosting -> root cause of the TAX-005 demand.
#  * DEAL-003 valuation report flags the same Nimbus Cloud payments (INR 31.5 lakh potential tax) and Varuna Auto (SPA 9.1(c)).
#  * DEAL-002 FEMA note: 74 percent automatic route, FC-TRS 60 days, price floor INR 518 crore = SPA clause 3.
#  * GRC-003 controls matrix -> GRC-001 Para 16/18/21/29 -> GRC-004 penalty schedule (PMLA Section 13) and
#    GRC-002 BRSR (rank 312 -> Top 500 band -> assurance from FY 2026-27).
#  * TAX-004 memo amends TAX-001 / TAX-003 values prospectively (threshold 5 lakh -> 10 lakh from 1 April 2025).
