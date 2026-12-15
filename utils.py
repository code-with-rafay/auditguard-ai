"""
utils.py - AuditGuard AI helpers

Contains:
  1. PDF / text extraction helpers (pypdf)
  2. JSON + currency helpers shared by all agents
  3. Built-in enterprise demo data for 1-Click Demo Mode:
       - IT Cloud Master Services Agreement (contract)
       - An overcharged vendor invoice (Nov 2026)
       - DEMO_GROUND_TRUTH: the planted errors, for testing/benchmarking only.
         NEVER pass this to the agents; use it to check their output.
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import BinaryIO, Union

from pypdf import PdfReader
from pypdf.errors import PdfReadError

PdfSource = Union[str, Path, bytes, BinaryIO]


# ---------------------------------------------------------------------------
# 1. PDF / TEXT EXTRACTION
# ---------------------------------------------------------------------------
class PDFExtractionError(Exception):
    """Raised when a PDF cannot be read or contains no extractable text."""


def clean_text(text: str) -> str:
    """Normalise whitespace while preserving line structure (important for invoice tables)."""
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)          # collapse runs of spaces/tabs
    text = re.sub(r" *\n *", "\n", text)         # trim around newlines
    text = re.sub(r"\n{3,}", "\n\n", text)       # max one blank line
    return text.strip()


def extract_text_from_pdf(source: PdfSource, max_pages: int = 100) -> str:
    """
    Extract text from a PDF.

    `source` can be a file path, raw bytes, or a file-like object
    (including Streamlit's UploadedFile). Each page is prefixed with a
    [PAGE n] marker so agents can cite page numbers.

    Raises PDFExtractionError for unreadable, encrypted, or scanned
    (image-only) PDFs so the UI can show a friendly message.
    """
    try:
        if isinstance(source, (str, Path)):
            reader = PdfReader(str(source))
        elif isinstance(source, (bytes, bytearray)):
            reader = PdfReader(io.BytesIO(source))
        else:
            if hasattr(source, "seek"):
                source.seek(0)
            reader = PdfReader(source)

        if reader.is_encrypted:
            try:
                # Many "encrypted" PDFs only use an empty user password.
                if reader.decrypt("") == 0:
                    raise PDFExtractionError("This PDF is password-protected. Please upload an unlocked copy.")
            except PDFExtractionError:
                raise
            except Exception as exc:  # missing crypto backend etc.
                raise PDFExtractionError(f"Could not decrypt PDF: {exc}") from exc

        pages = []
        for i, page in enumerate(reader.pages[:max_pages], start=1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(f"[PAGE {i}]\n{page_text}")

    except PDFExtractionError:
        raise
    except (PdfReadError, ValueError, OSError) as exc:
        raise PDFExtractionError(f"Could not read PDF: {exc}") from exc

    text = clean_text("\n\n".join(pages))
    if not text:
        raise PDFExtractionError(
            "No extractable text found. This looks like a scanned/image-only PDF (OCR is not supported)."
        )
    return text


def extract_text_from_upload(uploaded_file) -> str:
    """
    Convenience wrapper for Streamlit's st.file_uploader result.
    Supports .pdf and .txt files.
    """
    name = (getattr(uploaded_file, "name", "") or "").lower()
    if name.endswith(".pdf"):
        return extract_text_from_pdf(uploaded_file)
    if name.endswith(".txt"):
        uploaded_file.seek(0)
        return clean_text(uploaded_file.read().decode("utf-8", errors="ignore"))
    raise PDFExtractionError("Unsupported file type. Please upload a .pdf or .txt file.")


# ---------------------------------------------------------------------------
# 2. SHARED HELPERS
# ---------------------------------------------------------------------------
def parse_json_safely(raw: str) -> dict | list:
    """
    Parse model output as JSON. Strips ```json fences and falls back to the
    first {...} / [...] block if the model added stray prose.
    """
    if raw is None:
        raise ValueError("Empty model response.")
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(1))
        raise


def format_currency(value: float, symbol: str = "$") -> str:
    """12345.6 -> '$12,345.60' (negatives -> '-$1,234.00')."""
    sign = "-" if value < 0 else ""
    return f"{sign}{symbol}{abs(value):,.2f}"


def truncate_for_prompt(text: str, max_chars: int = 60_000) -> str:
    """Hard cap on text sent to the model (Gemini Flash has a large window, but keep latency low)."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n[... TEXT TRUNCATED ...]"


# ---------------------------------------------------------------------------
# 3. DEMO DATA: IT CLOUD MSA CONTRACT
# ---------------------------------------------------------------------------
SAMPLE_CONTRACT = """\
MASTER SERVICES AGREEMENT (MSA)
Agreement No: MSA-NCS-HDC-2026-0114

This Master Services Agreement ("Agreement") is entered into as of January 1, 2026 ("Effective Date")
between NimbusCore Cloud Solutions Inc., 4100 Harbor Tech Parkway, Austin, TX 78741 ("Vendor"),
and Helix Dynamics Corp., 900 Meridian Plaza, Chicago, IL 60601 ("Customer").

1. TERM
1.1 The initial term is twenty-four (24) months from the Effective Date (through December 31, 2027).
1.2 Pricing in Section 3 is fixed for the entire initial term. No price escalation, CPI adjustment,
    or inflation adjustment may be applied during the initial term.

2. SERVICES
Vendor shall provide cloud infrastructure services (compute, managed database, object storage,
networking), 24x7 Premium Support, and optional Dedicated Solutions Architect services, as
described in Schedule A.

3. FEES AND RATE CARD (Schedule A)
3.1 Compute (vCPU-hour): not to exceed USD $0.048 per vCPU-hour.
3.2 Managed PostgreSQL Storage: not to exceed USD $0.115 per GB-month.
3.3 Object Storage: not to exceed USD $0.023 per GB-month.
3.4 Data Egress: USD $0.080 per GB. The first 1,000 GB (1 TB) of egress each month is free of charge.
3.5 Premium 24x7 Support: flat fee of USD $4,500.00 per month. This fee is billed ONCE per month
    regardless of the number of environments or support cases.
3.6 Dedicated Solutions Architect: not to exceed USD $165.00 per hour, capped at forty (40) hours per month.
3.7 Volume Discount: when total monthly compute usage exceeds 100,000 vCPU-hours, Customer receives a
    ten percent (10%) discount on ALL compute charges for that month.

4. PROHIBITED AND NON-BILLABLE FEES
4.1 Vendor shall NOT charge any platform fee, platform maintenance fee, administrative fee, or
    account management fee. These costs are included in the rates in Section 3.
4.2 Vendor shall NOT charge any fuel, energy, power, infrastructure, or environmental surcharge.
4.3 Onboarding and provisioning fees were a one-time charge invoiced in January 2026 and may not be
    billed again.
4.4 Late payment interest of 1.0% per month may be charged ONLY on undisputed amounts that are past due.

5. SERVICE LEVEL AGREEMENT (SLA)
5.1 Vendor guarantees monthly service availability of 99.95%.
5.2 If measured monthly availability is below 99.95% but at or above 99.00%, Vendor shall credit
    Customer ten percent (10%) of total monthly service fees (before tax).
5.3 If measured monthly availability is below 99.00%, the credit is twenty-five percent (25%) of
    total monthly service fees (before tax).
5.4 SLA credits must appear as a separate line item on the invoice for the affected month, without
    Customer needing to submit a claim.

6. TAXES
6.1 Vendor may pass through applicable sales/use tax, provided the total tax charged does not exceed
    8.5% of the taxable (post-credit) subtotal.

7. INVOICING AND PAYMENT
7.1 Invoices shall be issued within five (5) days after month end and must itemize usage by service,
    quantity, and unit rate.
7.2 Payment terms are Net 45 days from the invoice date.
7.3 Customer may withhold payment of any disputed amount while the dispute is pending, without
    penalty, provided written notice is given within sixty (60) days of receipt of the invoice.

8. DISPUTE RESOLUTION
8.1 Customer shall notify Vendor of billing disputes in writing. Vendor shall respond within ten (10)
    business days and issue a corrected invoice or credit memo for any validated overcharge.

9. GENERAL
This Agreement is governed by the laws of the State of Texas. Signed by authorized representatives:

For Vendor: Marcus Hale, VP Finance, NimbusCore Cloud Solutions Inc.
For Customer: Priya Raman, Chief Financial Officer, Helix Dynamics Corp.
"""


# ---------------------------------------------------------------------------
# 4. DEMO DATA: OVERCHARGED INVOICE (Nov 2026)
# ---------------------------------------------------------------------------
SAMPLE_INVOICE = """\
NIMBUSCORE CLOUD SOLUTIONS INC.
4100 Harbor Tech Parkway, Austin, TX 78741

INVOICE
Invoice No:      INV-2026-11-0847
Invoice Date:    December 1, 2026
Billing Period:  November 1, 2026 - November 30, 2026
Customer:        Helix Dynamics Corp., 900 Meridian Plaza, Chicago, IL 60601
Contract Ref:    MSA-NCS-HDC-2026-0114
Payment Terms:   Net 30 days

LINE ITEMS
# | Description | Quantity | Unit | Unit Rate | Amount
1 | Compute - vCPU Hours | 120,000 | vCPU-hr | $0.052 | $6,240.00
2 | Managed PostgreSQL Storage | 5,000 | GB-month | $0.115 | $575.00
3 | Object Storage | 20,000 | GB-month | $0.023 | $460.00
4 | Data Egress | 8,400 | GB | $0.080 | $672.00
5 | Premium 24x7 Support - November 2026 | 1 | month | $4,500.00 | $4,500.00
6 | Premium 24x7 Support - November 2026 (Prod Environment) | 1 | month | $4,500.00 | $4,500.00
7 | Platform Maintenance Fee | 1 | month | $1,250.00 | $1,250.00
8 | Energy & Infrastructure Surcharge (3.0% of usage charges) | 1 | month | $238.41 | $238.41
9 | Dedicated Solutions Architect Services | 30 | hours | $185.00 | $5,550.00

SUBTOTAL: $23,985.41
TAX (12.0%): $2,878.25
TOTAL AMOUNT DUE: $26,863.66

SERVICE PERFORMANCE SUMMARY (November 2026)
Measured platform availability: 99.31%
Total incidents: 3 (INC-88121, INC-88140, INC-88192)

REMITTANCE
Wire to: NimbusCore Cloud Solutions Inc. | Bank: First Texas Commerce Bank
Reference: INV-2026-11-0847
Late payments subject to 1.5% monthly interest on the full invoice amount.
Questions: billing@nimbuscore.example | +1 (512) 555-0147
"""


# ---------------------------------------------------------------------------
# 5. DEMO GROUND TRUTH (for testing agents only; never sent to the LLM)
# ---------------------------------------------------------------------------
DEMO_GROUND_TRUTH = {
    "total_billed": 26863.66,
    "valid_payable": 15878.87,
    "financial_leakage": 10984.79,
    "expected_decision": "REJECT",
    "findings": [
        {"line": 1, "type": "RATE_CAP_AND_DISCOUNT",
         "detail": "Billed $0.052 vs cap $0.048 (Sec 3.1); 10% volume discount missed (Sec 3.7). Valid: $5,184.00",
         "overcharge": 1056.00},
        {"line": 4, "type": "FREE_TIER_IGNORED",
         "detail": "First 1,000 GB egress free (Sec 3.4). Valid: 7,400 GB = $592.00",
         "overcharge": 80.00},
        {"line": 6, "type": "DUPLICATE",
         "detail": "Premium Support billed twice; flat once per month (Sec 3.5)",
         "overcharge": 4500.00},
        {"line": 7, "type": "PROHIBITED_FEE",
         "detail": "Platform Maintenance Fee prohibited (Sec 4.1)",
         "overcharge": 1250.00},
        {"line": 8, "type": "PROHIBITED_FEE",
         "detail": "Energy & Infrastructure Surcharge prohibited (Sec 4.2)",
         "overcharge": 238.41},
        {"line": 9, "type": "RATE_CAP",
         "detail": "Billed $185/hr vs cap $165/hr (Sec 3.6). Valid: $4,950.00",
         "overcharge": 600.00},
        {"line": None, "type": "MISSED_SLA_CREDIT",
         "detail": "Availability 99.31% < 99.95% -> 10% credit (Sec 5.2); valid credit $1,626.10",
         "overcharge": 1626.10},
        {"line": None, "type": "TAX_OVER_CAP",
         "detail": "Tax billed 12% vs cap 8.5% (Sec 6.1), applied to a wrongly inflated subtotal",
         "overcharge": None},
        {"line": None, "type": "PAYMENT_TERMS_MISMATCH",
         "detail": "Invoice says Net 30; contract says Net 45 (Sec 7.2). Also 1.5% late interest vs 1.0% on undisputed only (Sec 4.4)",
         "overcharge": 0.00},
    ],
}


# ---------------------------------------------------------------------------
# 6. DEMO MODE ENTRY POINT
# ---------------------------------------------------------------------------
def load_demo_data() -> dict:
    """Return the 1-Click Demo Mode payload used by the Streamlit app."""
    return {
        "contract_name": "NimbusCore_MSA_2026.pdf (demo)",
        "invoice_name": "INV-2026-11-0847.pdf (demo)",
        "contract_text": SAMPLE_CONTRACT,
        "invoice_text": SAMPLE_INVOICE,
    }
