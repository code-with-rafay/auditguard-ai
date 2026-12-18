# 🛡️ AuditGuard AI — Multi-Agent Contract & Invoice Forensic Auditor

> **Built for GenHacks 2026** · **[Live on Deployxa](https://auditguard-ai.deployxa.online/)** · Turning complex B2B contracts and vendor invoices into evidence-grounded financial decisions in seconds.

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit Executive UI](https://img.shields.io/badge/Streamlit-Executive%20UI-FF4B4B?logo=streamlit&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google%20Gemini-gemini--3.5--flash--lite-4285F4?logo=google&logoColor=white)
![Plotly Analytics](https://img.shields.io/badge/Plotly-Interactive%20Analytics-3F4F75?logo=plotly&logoColor=white)


---

## The Problem

Enterprises lose **5–9% of vendor spend** to silent billing errors—rate-card overages, duplicate flat fees, ignored volume discounts, unapplied free tiers, missed SLA credits, and prohibited surcharges.

Manual line-by-line invoice auditing does not scale, while **single-prompt AI approaches hallucinate violations**, miscalculate totals, and fail when finance teams need defensible proof for a vendor dispute.

## The Solution: 4-Agent Adversarial Architecture

**AuditGuard AI** replaces single-prompt guesswork with a coordinated **4-agent adversarial pipeline** powered by `gemini-3.5-flash-lite` (using native Pydantic JSON schemas and thinking budgets) paired with **deterministic Python financial scoring**:

```text
Contract + Invoice (PDF / TXT)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  1. Policy & Contract Extractor                          │
│     Extracts rate caps, free tiers, discounts, flat fees,│
│     prohibited charges, SLA tiers, tax caps & net terms  │
└───────────────────────────┬──────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────┐
│  2. Forensic Invoice Auditor                             │
│     Audits every invoice line item against extracted     │
│     contractual rules and flags potential violations     │
└───────────────────────────┬──────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────┐
│  3. Adversarial Verifier (Devil's Advocate)              │
│     Challenges every finding, verifies verbatim quotes   │
│     in source text, recomputes math, rejects false +ves  │
└───────────────────────────┬──────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────┐
│  4. CFO Executive Reporter                               │
│     Computes deterministic totals, 0–100 risk score,     │
│     APPROVE / HOLD FOR REVIEW / REJECT & dispute email   │
└──────────────────────────────────────────────────────────┘
```

### Why It Doesn't Hallucinate
- **Adversarial Cross-Examination:** Agent 3 acts as the vendor's devil's advocate, attempting to disprove every allegation from Agent 2 against the raw contract and invoice text before any finding reaches the CFO dashboard.
- **Machine-Verified Quotes:** Every surviving finding's contract clause and invoice evidence quotes are programmatically checked against the source documents; ungrounded quotes incur a confidence penalty, and weak findings (`< 30%` confidence) are automatically rejected.
- **Deterministic Financial Math:** LLMs never compute final dollar totals. Python recomputes `overcharge_amount = billed_amount - allowed_amount`, guards against line-level double counting, and calculates the `0–100` risk score transparently.
- **Automatic Model Failover:** Seamlessly falls back across `gemini-3.5-flash-lite` and `gemini-3.5-flash` on 503 API traffic spikes.
- **Grounded Executive Prose:** Every dollar figure in Agent 4's executive summary and dispute email is verified against known invoice and audit amounts—falling back to a deterministic template if an unrecognized figure appears.

---

## Quick Start

### Live Demo
Open **[auditguard-ai.deployxa.online](https://auditguard-ai.deployxa.online/)** directly in your browser.

### Prerequisites
- Python 3.10+
- A Google Gemini API key (Get one in [Google AI Studio](https://google.com "Google AI Studio"))

### Installation & Launch

1. **Clone the repository**
   ```bash
   git clone <https://github.com/code-with-rafay/auditguard-ai.git>
   cd auditguard-ai
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   streamlit run app.py
   ```

4. **Open in your browser**
   Navigate to `http://localhost:8501`.

### Running Your First Audit (2 Easy Ways for Judges)
1. Paste your Gemini API key directly into the **Gemini API key** password input box in the left sidebar of the web app.
2. Click **Continue as guest · Judge / Demo access** (or sign in with a local account).
3. Choose either option to load documents:
   - **Option A (1-Click Built-In Demo):** Click **Load demo documents** in the left sidebar.
   - **Option B (Test Real PDF Uploads):** Upload `sample-docs/sample-contract.pdf` and `sample-docs/sample-invoice.pdf` into the Contract and Invoice uploaders.
4. Click **▶ Run complete audit** to watch all four agents execute in real time.

---

## Interactive Walkthrough

### 1. Authentication & Judge / Guest Access
Sign in with a local PBKDF2-secured account to persist your audit history, or launch immediately using **Continue as guest · Judge / Demo access**.

![Authentication & Judge Access](assets/login-screen.png)

### 2. Document Upload Workspace
Upload searchable `.pdf` or `.txt` files for both the Master Services Agreement (or pricing schedule) and the vendor invoice, with expandable live text previews.

![Document Upload Workspace](assets/document-upload.png)

### 3. Live 4-Agent Verification Pipeline
Track each agent stage in real time as rules are extracted, line items are audited, findings are adversarially challenged, and the CFO report is compiled.

![Live 4-Agent Verification Pipeline](assets/agent-pipeline.png)

### 4. Executive Overview & Decision Banner
Review the automated **APPROVE**, **HOLD FOR REVIEW**, or **REJECT** recommendation alongside the deterministic `0–100` risk score, key KPI cards, and board-ready executive summary.

![Executive Overview & Decision Banner](assets/executive-overview.png)

### 5. Evidence-Grounded Verified Findings & Exports
Inspect every surviving violation with its category, billed vs. allowed amounts, confidence score, verbatim invoice evidence, and math check—and export full **TXT** or **JSON** audit reports.

![Evidence-Grounded Verified Findings](assets/verified-findings.png)

### 6. Financial Exposure Analytics
Visualize **Total Billed** vs. **Valid Payable** vs. **Potential Leakage** in an interactive Plotly chart, paired with category-level exposure breakdowns and an editable vendor dispute email draft.

![Financial Exposure Analytics](assets/financial-exposure.png)

---

## Repository Structure

```text
auditguard-ai/
├── assets/
│   ├── login-screen.png
│   ├── document-upload.png
│   ├── agent-pipeline.png
│   ├── executive-overview.png
│   ├── verified-findings.png
│   └── financial-exposure.png
├── sample-docs/
│   ├── sample-contract.pdf
│   └── sample-invoice.pdf
├── .streamlit/
│   └── config.toml     # Default Midnight theme & proxy upload configuration
├── Dockerfile          # Container build config for Deployxa cloud deployment
├── agents.py           # 4-Agent Gemini pipeline & deterministic financial scoring engine
├── app.py              # Streamlit executive UI, Plotly charts, auth, and report exports
├── requirements.txt    # Python dependencies
├── users.json          # Local user authentication store
├── utils.py            # PDF/TXT extraction, text cleaning, and demo dataset
└── README.md           # Project documentation
```

---

## Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **LLM & Reasoning** | Google Gemini (`gemini-3.5-flash-lite`) | Structured JSON rule extraction, line-item auditing, adversarial critique, and CFO prose |
| **Schema Validation** | Pydantic | Strict typed output schemas across all 4 agents |
| **Web Interface** | Streamlit | Executive dashboard, Midnight/Light themes, file intake, and live pipeline progress |
| **Data & Visuals** | Pandas, Plotly | Findings tables, category exposure breakdowns, and interactive financial charts |
| **Document Parsing** | `pypdf` | Searchable PDF and plain-text extraction with page markers |
| **Cloud Hosting** | Docker & Deployxa | Containerized live deployment (`auditguard-ai.deployxa.online`) |
| **Authentication** | `hashlib` (PBKDF2-SHA256) | Local account management and session-isolated Judge/Guest access |

---

<p align="center">
  <strong>AuditGuard AI</strong> · Built for GenHacks 2026 by <strong>Abdur Rafay</strong>
</p>
