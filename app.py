from __future__ import annotations

import html
import json
import os
import hashlib
import hmac
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from agents import run_full_audit_pipeline
from utils import PDFExtractionError, extract_text_from_upload, load_demo_data

# ---------------------------------------------------------------------------
# Application configuration
# ---------------------------------------------------------------------------
load_dotenv()

st.set_page_config(
    page_title="AuditGuard AI | Contract & Invoice Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- FULL UNIFIED LIGHT & DARK THEME ENGINE ---
_is_light = any(str(v) == "Light" for v in st.session_state.values())

_bg      = "#F8FAFC" if _is_light else "#0B1320"
_side_bg = "#F1F5F9" if _is_light else "#111C2E"
_card_bg = "#FFFFFF" if _is_light else "#162236"
_fg      = "#0F172A" if _is_light else "#F1F5F9"
_muted   = "#475569" if _is_light else "#94A3B8"
_border  = "#CBD5E1" if _is_light else "#2B3B55"

st.markdown(f"""<style>
/* 1. Hide duplicate theme selector inside Streamlit top-right 3-dot menu */
[data-testid="stMainMenu"] ul[role="menu"] > div:first-child {{
    display: none !important;
}}

/* 2. Sync full app background & text with Midnight / Light selection */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    background-color: {_bg} !important;
    color: {_fg} !important;
}}
[data-testid="stHeader"] {{
    background-color: {_bg} !important;
}}
[data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {{
    background-color: {_side_bg} !important;
    color: {_fg} !important;
    border-right: 1px solid {_border} !important;
}}

/* 3. Fix all text, labels, headings, and markdown in both themes */
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label, .stApp span,
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span {{
    color: {_fg} !important;
}}
.stApp small, [data-testid="stCaptionContainer"] * {{
    color: {_muted} !important;
}}

/* 4. Fix sidebar status/info box (Guest access badge), alerts, inputs & upload buttons */
[data-testid="stSidebar"] [data-testid="stAlert"],
[data-testid="stSidebar"] [data-testid="stNotification"],
[data-testid="stSidebar"] div.stAlert,
[data-testid="stSidebar"] [data-baseweb="notification"] {{
    background-color: {_card_bg} !important;
    color: {_fg} !important;
    border: 1px solid {_border} !important;
}}
[data-testid="stSidebar"] [data-testid="stAlert"] *,
[data-testid="stSidebar"] [data-testid="stNotification"] *,
[data-testid="stSidebar"] div.stAlert * {{
    color: {_fg} !important;
}}
[data-testid="stFileUploaderDropzone"] {{
    background-color: {_card_bg} !important;
    border: 1px dashed {_border} !important;
}}
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stSidebar"] button {{
    background-color: {_card_bg} !important;
    color: {_fg} !important;
    border: 1px solid {_border} !important;
}}
[data-baseweb="select"] > div, input, textarea {{
    background-color: {_card_bg} !important;
    color: {_fg} !important;
    border-color: {_border} !important;
}}
</style>""", unsafe_allow_html=True)

# --- THEME CONTRAST FIX (Midnight + Light) ---
_is_light = st.session_state.get("theme", st.session_state.get("appearance", "Midnight")) == "Light"
if not _is_light:
    for _k, _v in st.session_state.items():
        if _v == "Light":
            _is_light = True
            break

_box_bg = "#EEF2F6" if _is_light else "#162236"
_box_fg = "#0F172A" if _is_light else "#F1F5F9"
_box_bd = "#CBD5E1" if _is_light else "#2B3B55"

st.markdown(f"""<style>
[data-testid="stSidebar"] [data-testid="stAlert"],
[data-testid="stSidebar"] [data-testid="stNotification"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] div[style*="background"],
[data-testid="stSidebar"] div.stAlert {{
    background-color: {_box_bg} !important;
    color: {_box_fg} !important;
    border: 1px solid {_box_bd} !important;
}}
[data-testid="stSidebar"] [data-testid="stAlert"] *,
[data-testid="stSidebar"] [data-testid="stNotification"] * {{
    color: {_box_fg} !important;
}}
[data-testid="stFileUploaderDropzone"] button {{
    background-color: {_box_bg} !important;
    color: {_box_fg} !important;
    border: 1px solid {_box_bd} !important;
}}
</style>""", unsafe_allow_html=True)

APP_NAME = "AuditGuard AI"
BASE_DIR = Path(__file__).resolve().parent
USERS_FILE = BASE_DIR / "users.json"
HISTORY_FILE = BASE_DIR / "audit_history.json"
PBKDF2_ITERATIONS = 200_000
MAX_HISTORY = 50
DEMO = load_demo_data()

STAGES = [
    ("agent_1_extractor", "Policy & Contract Extractor"),
    ("agent_2_auditor", "Forensic Invoice Auditor"),
    ("agent_3_verifier", "Adversarial Verifier"),
    ("agent_4_cfo_reporter", "CFO Executive Reporter"),
]

THEMES = {
    "Midnight": {
        "bg": "#0B1020",
        "sidebar": "#0E1629",
        "panel": "#121C31",
        "panel_alt": "#17233B",
        "border": "#263651",
        "text": "#EAF0FA",
        "muted": "#9AAAC2",
        "accent": "#62D6C5",
        "accent_hover": "#83E5D7",
        "success": "#35C991",
        "warning": "#F3B94F",
        "danger": "#F07178",
        "shadow": "0 14px 40px rgba(0,0,0,.22)",
    },
    "Light": {
        "bg": "#F4F7FB",
        "sidebar": "#FFFFFF",
        "panel": "#FFFFFF",
        "panel_alt": "#F7F9FC",
        "border": "#E2E8F0",
        "text": "#152238",
        "muted": "#66758B",
        "accent": "#087F8C",
        "accent_hover": "#096B75",
        "success": "#16865D",
        "warning": "#B7791F",
        "danger": "#C2414B",
        "shadow": "0 12px 32px rgba(22,34,56,.06)",
    },
}

# ---------------------------------------------------------------------------
# Local authentication + audit history
# ---------------------------------------------------------------------------
def read_json_file(path: Path, default: Any) -> Any:
    try:
        if path.exists():
            with path.open("r", encoding="utf-8") as handle:
                value = json.load(handle)
                return value if isinstance(value, type(default)) else default
    except (OSError, json.JSONDecodeError):
        pass
    return default


def write_json_file(path: Path, value: Any) -> None:
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, default=str)
    temp_path.replace(path)


def password_digest(password: str, salt_hex: str) -> str:
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), PBKDF2_ITERATIONS
    )
    return digest.hex()


def register_user(username: str, password: str) -> tuple[bool, str]:
    username = username.strip().lower()
    if len(username) < 3 or not all(ch.isalnum() or ch in "._-" for ch in username):
        return False, "Username must be 3+ characters and use letters, numbers, dots, _ or -."
    if len(password) < 8:
        return False, "Password must contain at least 8 characters."
    users = read_json_file(USERS_FILE, {})
    if username in users:
        return False, "This username already exists. Please sign in."
    salt = secrets.token_hex(16)
    users[username] = {"salt": salt, "password_hash": password_digest(password, salt)}
    try:
        write_json_file(USERS_FILE, users)
    except OSError as exc:
        return False, f"Could not save account locally: {exc}"
    return True, username


def authenticate_user(username: str, password: str) -> bool:
    username = username.strip().lower()
    users = read_json_file(USERS_FILE, {})
    record = users.get(username)
    if not isinstance(record, dict) or not record.get("salt") or not record.get("password_hash"):
        return False
    try:
        candidate = password_digest(password, record["salt"])
        return hmac.compare_digest(candidate, record["password_hash"])
    except (ValueError, TypeError):
        return False


def get_saved_history(username: str) -> list:
    history = read_json_file(HISTORY_FILE, {})
    entries = history.get(username, []) if isinstance(history, dict) else []
    return entries if isinstance(entries, list) else []


def save_audit_history(username: str, record: Dict[str, Any]) -> None:
    history = read_json_file(HISTORY_FILE, {})
    if not isinstance(history, dict):
        history = {}
    entries = history.get(username, [])
    if not isinstance(entries, list):
        entries = []
    entries.insert(0, record)
    history[username] = entries[:MAX_HISTORY]
    write_json_file(HISTORY_FILE, history)


def clear_workspace() -> None:
    defaults = {
        "audit_result": None, "contract_text": "", "invoice_text": "",
        "contract_filename": "", "invoice_filename": "", "run_timestamp": None,
    }
    for key, value in defaults.items():
        st.session_state[key] = value
    # Streamlit does not allow changing a file_uploader's widget state after
    # the widget has been instantiated. Incrementing this version gives both
    # uploaders fresh keys on the next rerun, which clears their selections safely.
    st.session_state["uploader_version"] = st.session_state.get("uploader_version", 0) + 1
    st.session_state.pop("dispute_email_editor", None)


def show_auth_screen() -> None:
    st.markdown("<div class='ag-brand'><div class='ag-mark'>🛡</div><div><b>AuditGuard AI</b><div class='ag-brand-sub'>Financial intelligence platform</div></div></div>", unsafe_allow_html=True)
    st.markdown("# Welcome to AuditGuard AI")
    st.caption("Sign in to keep your audit history, or use guest access for a quick review.")
    sign_tab, create_tab = st.tabs(["Sign in", "Create account"])
    with sign_tab:
        with st.form("login_form"):
            username = st.text_input("Username", key="login_username")
            password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
        if submitted:
            if authenticate_user(username, password):
                st.session_state.auth_user = username.strip().lower()
                st.session_state.auth_mode = "account"
                st.rerun()
            st.error("Username or password is incorrect.")
    with create_tab:
        with st.form("signup_form"):
            new_username = st.text_input("Choose a username", key="signup_username")
            new_password = st.text_input("Create password", type="password", key="signup_password")
            confirm_password = st.text_input("Confirm password", type="password", key="signup_confirm")
            submitted_signup = st.form_submit_button("Create account", type="primary", use_container_width=True)
        if submitted_signup:
            if new_password != confirm_password:
                st.error("Passwords do not match.")
            else:
                ok, message = register_user(new_username, new_password)
                if ok:
                    st.session_state.auth_user = message
                    st.session_state.auth_mode = "account"
                    st.success("Account created.")
                    st.rerun()
                else:
                    st.error(message)
    st.divider()
    if st.button("Continue as guest · Judge / Demo access", use_container_width=True):
        st.session_state.auth_user = "guest"
        st.session_state.auth_mode = "guest"
        st.session_state.guest_history = []
        st.rerun()
    st.caption("Guest history is kept only for this browser session. Create an account to keep history on this computer.")


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
def apply_theme(theme_name: str) -> None:
    theme = THEMES.get(theme_name, THEMES["Midnight"])
    css = """
    <style>
    :root {
        color-scheme: THEME_SCHEME;
        --ag-bg: BG;
        --ag-sidebar: SIDEBAR;
        --ag-panel: PANEL;
        --ag-panel-alt: PANEL_ALT;
        --ag-border: BORDER;
        --ag-text: TEXT;
        --ag-muted: MUTED;
        --ag-accent: ACCENT;
        --ag-accent-hover: ACCENT_HOVER;
        --ag-success: SUCCESS;
        --ag-warning: WARNING;
        --ag-danger: DANGER;
        --ag-shadow: SHADOW;
    }
    html, body, [data-testid="stAppViewContainer"], .stApp,
    [data-testid="stMain"], [data-testid="stMainBlockContainer"] {
        background: var(--ag-bg) !important;
        color: var(--ag-text) !important;
    }
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {
        background: var(--ag-sidebar) !important;
        border-right: 1px solid var(--ag-border);
    }
    [data-testid="stHeader"] { background: transparent !important; }
    .block-container { max-width: 1440px; padding-top: 1.7rem; padding-bottom: 4rem; }
    h1, h2, h3, h4 { color: var(--ag-text) !important; letter-spacing: -.025em; }
    p, li, label, [data-testid="stWidgetLabel"] p { color: var(--ag-text) !important; }
    [data-testid="stCaptionContainer"], .stCaption { color: var(--ag-muted) !important; }
    [data-testid="stMarkdownContainer"] a { color: var(--ag-accent) !important; }
    [data-testid="stVerticalBlockBorderWrapper"], [data-testid="stMetric"] {
        background: var(--ag-panel) !important;
        border: 1px solid var(--ag-border) !important;
        border-radius: 16px !important;
        box-shadow: var(--ag-shadow);
    }
    [data-testid="stMetric"] { padding: 14px 16px; }
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * { color: var(--ag-muted) !important; }
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
        color: var(--ag-text) !important; font-weight: 700;
    }
    input, textarea, [data-baseweb="select"] > div {
        background: var(--ag-panel-alt) !important;
        color: var(--ag-text) !important;
        border-color: var(--ag-border) !important;
        border-radius: 10px !important;
    }
    input::placeholder, textarea::placeholder { color: var(--ag-muted) !important; }
    [data-testid="stFileUploaderDropzone"] {
        background: var(--ag-panel-alt) !important;
        border: 1px dashed var(--ag-border) !important;
        border-radius: 14px !important;
    }
    [data-testid="stFileUploaderDropzone"] * { color: var(--ag-muted) !important; }
    .stButton > button, [data-testid="stDownloadButton"] > button {
        border-radius: 10px !important;
        border: 1px solid var(--ag-border) !important;
        min-height: 2.65rem;
        font-weight: 600;
        background: var(--ag-panel-alt) !important;
        color: var(--ag-text) !important;
        transition: all .15s ease;
    }
    .stButton > button:hover, [data-testid="stDownloadButton"] > button:hover {
        border-color: var(--ag-accent) !important;
        color: var(--ag-accent) !important;
    }
    .stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
        background: var(--ag-accent) !important;
        border-color: var(--ag-accent) !important;
        color: #07131B !important;
    }
    .stButton > button[kind="primary"] *, [data-testid="stBaseButton-primary"] * {
        color: #07131B !important;
    }
    button:disabled { opacity: .45 !important; }
    [data-testid="stTabs"] button { color: var(--ag-muted) !important; }
    [data-testid="stTabs"] button[aria-selected="true"] { color: var(--ag-accent) !important; }
    [data-baseweb="tab-highlight"] { background: var(--ag-accent) !important; }
    [data-testid="stExpander"] {
        border: 1px solid var(--ag-border) !important;
        border-radius: 12px !important;
        background: var(--ag-panel) !important;
    }
    [data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {
        color: var(--ag-text) !important;
    }
    hr { border-color: var(--ag-border) !important; }
    .ag-brand { display:flex; align-items:center; gap:11px; margin: .1rem 0 .2rem; }
    .ag-mark {
        width:42px; height:42px; display:grid; place-items:center; border-radius:13px;
        background:linear-gradient(135deg, var(--ag-accent), #4788D8);
        color:#07131B; font-size:21px; font-weight:900;
        box-shadow:0 8px 22px rgba(60,170,180,.18);
    }
    .ag-brand-name { font-size:1.18rem; font-weight:800; letter-spacing:-.03em; color:var(--ag-text); }
    .ag-brand-sub { font-size:.72rem; color:var(--ag-muted); margin-top:1px; letter-spacing:.08em; text-transform:uppercase; }
    .ag-eyebrow { color:var(--ag-accent); font-size:.72rem; font-weight:800; letter-spacing:.14em; text-transform:uppercase; }
    .ag-hero {
        background:linear-gradient(115deg, var(--ag-panel), var(--ag-panel-alt));
        border:1px solid var(--ag-border); border-radius:22px; padding:28px 30px;
        box-shadow:var(--ag-shadow); margin: .35rem 0 1.25rem;
    }
    .ag-hero h1 { font-size:2.15rem; margin:.35rem 0 .45rem; line-height:1.13; }
    .ag-hero p { color:var(--ag-muted) !important; margin:0; max-width:760px; }
    .ag-chip {
        display:inline-flex; align-items:center; gap:7px; padding:6px 10px;
        border:1px solid var(--ag-border); border-radius:999px;
        color:var(--ag-muted); font-size:.76rem; font-weight:650;
        background:var(--ag-panel-alt);
    }
    .ag-section-title { font-size:1.04rem; font-weight:750; color:var(--ag-text); margin:.2rem 0 .15rem; }
    .ag-muted { color:var(--ag-muted); font-size:.88rem; }
    .ag-status {
        border:1px solid var(--ag-border); border-radius:13px; padding:12px 14px;
        background:var(--ag-panel); margin-bottom:8px;
    }
    .ag-status-title { font-weight:700; color:var(--ag-text); }
    .ag-status-detail { color:var(--ag-muted); font-size:.8rem; margin-top:3px; }
    .ag-decision {
        border:1px solid var(--ag-border); border-left:5px solid var(--ag-accent);
        border-radius:15px; padding:17px 19px; background:var(--ag-panel);
        box-shadow:var(--ag-shadow); margin:.4rem 0 1rem;
    }
    .ag-decision.approve { border-left-color:var(--ag-success); }
    .ag-decision.hold { border-left-color:var(--ag-warning); }
    .ag-decision.reject { border-left-color:var(--ag-danger); }
    .ag-decision-label { color:var(--ag-muted); font-size:.72rem; font-weight:800; letter-spacing:.12em; }
    .ag-decision-value { font-size:1.4rem; font-weight:850; margin:.25rem 0; color:var(--ag-text); }
    .ag-footer { color:var(--ag-muted); font-size:.76rem; text-align:center; padding:1.5rem 0 .4rem; }
    </style>
    """
    replacements = {
        "THEME_SCHEME": "dark" if theme_name == "Midnight" else "light",
        "BG": theme["bg"], "SIDEBAR": theme["sidebar"], "PANEL": theme["panel"],
        "PANEL_ALT": theme["panel_alt"], "BORDER": theme["border"], "TEXT": theme["text"],
        "MUTED": theme["muted"], "ACCENT": theme["accent"],
        "ACCENT_HOVER": theme["accent_hover"], "SUCCESS": theme["success"],
        "WARNING": theme["warning"], "DANGER": theme["danger"], "SHADOW": theme["shadow"],
    }
    for key in sorted(replacements, key=len, reverse=True):
        css = css.replace(key, replacements[key])
    st.markdown(css, unsafe_allow_html=True)


def money(value: Any) -> str:
    try:
        if value is None:
            return "—"
        return f"${float(value):,.2f}"
    except (TypeError, ValueError):
        return "—"


def safe_text(value: Any, fallback: str = "Not provided") -> str:
    if value is None or str(value).strip() == "":
        return fallback
    return str(value)


def render_brand() -> None:
    if st.button("🛡️  AuditGuard AI  ·  New audit", key="brand_new_audit", use_container_width=True):
        clear_workspace()
        st.rerun()
    st.caption("Click the logo to start a fresh audit")


def render_stage_status(statuses: Dict[str, str], details: Dict[str, str]) -> None:
    labels = dict(STAGES)
    for key, label in STAGES:
        state = statuses.get(key, "waiting")
        icon = {"done": "✓", "running": "◌", "failed": "!", "degraded": "△"}.get(state, "○")
        detail = details.get(key, "Waiting to start")
        st.markdown(
            f"""
            <div class="ag-status">
              <div class="ag-status-title">{icon} &nbsp; {label}</div>
              <div class="ag-status-detail">{html.escape(str(detail))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def normalize_decision(value: Any) -> str:
    text = str(value or "HOLD FOR REVIEW").strip().upper()
    if text not in {"APPROVE", "HOLD FOR REVIEW", "REJECT"}:
        return "HOLD FOR REVIEW"
    return text


def build_findings_frame(violations: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for item in violations or []:
        rows.append({
            "ID": item.get("violation_id", "—"),
            "Invoice line": item.get("line_number") if item.get("line_number") is not None else "—",
            "Finding": item.get("item_name", "Unspecified item"),
            "Category": str(item.get("violation_type", "OTHER")).replace("_", " ").title(),
            "Billed": money(item.get("billed_amount")),
            "Allowed": money(item.get("allowed_amount")),
            "Potential impact": money(item.get("overcharge_amount")),
            "Confidence": f"{item.get('confidence_score', '—')}%",
            "Status": str(item.get("verification_status", "UNVERIFIED")).replace("_", " ").title(),
        })
    return pd.DataFrame(rows)


def make_report_text(result: Dict[str, Any]) -> str:
    report = result.get("report") or {}
    lines = [
        "AUDITGUARD AI — AUDIT REPORT",
        f"Generated: {datetime.now(timezone.utc).astimezone().strftime('%Y-%m-%d %H:%M %Z')}",
        "",
        f"Decision: {normalize_decision(result.get('decision'))}",
        f"Risk score: {result.get('risk_score', 'N/A')}",
        f"Total billed: {money(result.get('total_billed'))}",
        f"Valid payable: {money(result.get('valid_payable'))}",
        f"Potential leakage: {money(result.get('total_leakage'))}",
        "",
        "EXECUTIVE SUMMARY",
        safe_text(result.get("executive_summary")),
        "",
        "VERIFIED FINDINGS",
    ]
    for finding in result.get("verified_violations") or []:
        lines.extend([
            f"- {finding.get('violation_id', '')} | {finding.get('item_name', '')} | "
            f"{finding.get('violation_type', '')} | Impact: {money(finding.get('overcharge_amount'))}",
            f"  Explanation: {safe_text(finding.get('verifier_reasoning') or finding.get('explanation'))}",
            f"  Evidence: {safe_text(finding.get('invoice_evidence_quote') or finding.get('evidence_quote'))}",
        ])
    if not result.get("verified_violations"):
        lines.append("No verified billing violations were returned.")
    if result.get("warnings"):
        lines.extend(["", "WARNINGS", *[f"- {warning}" for warning in result["warnings"]]])
    lines.extend(["", "VENDOR DISPUTE DRAFT", safe_text(result.get("dispute_email"))])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Authentication gate
# ---------------------------------------------------------------------------
for auth_key, auth_default in {"auth_user": None, "auth_mode": None, "guest_history": []}.items():
    if auth_key not in st.session_state:
        st.session_state[auth_key] = auth_default

if not st.session_state.auth_user:
    theme_name = "Midnight"
    apply_theme(theme_name)
    show_auth_screen()
    st.stop()

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
DEFAULT_STATE = {
    "audit_result": None,
    "contract_text": "",
    "invoice_text": "",
    "contract_filename": "",
    "invoice_filename": "",
    "run_timestamp": None,
    "uploader_version": 0,
}
for state_key, default_value in DEFAULT_STATE.items():
    if state_key not in st.session_state:
        st.session_state[state_key] = default_value

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
theme_name = "Midnight"
with st.sidebar:
    render_brand()
    current_user = st.session_state.auth_user
    if st.session_state.auth_mode == "guest":
        st.info("Guest access · Judge / Demo")
    else:
        st.success(f"Signed in as **{current_user}**")
    if st.button("Log out", key="logout_button", use_container_width=True):
        clear_workspace()
        for key in ("auth_user", "auth_mode", "guest_history"):
            st.session_state.pop(key, None)
        st.rerun()
    st.markdown("---")
    st.markdown("#### Workspace")
    theme_name = st.selectbox("Appearance", ["Midnight", "Light"], index=0)
    st.markdown("---")
    st.markdown("#### Gemini connection")
    env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    api_key_input = st.text_input(
        "Gemini API key",
        value="",
        type="password",
        placeholder="Paste API key for this session",
        help="The key is used only for this app session. You can also set GEMINI_API_KEY in your .env file.",
    )
    api_key = api_key_input.strip() or env_key
    if api_key:
        st.success("Gemini API key detected", icon="🔐")
    else:
        st.info("Add a Gemini API key to run a live audit.")
    st.markdown("---")
    st.markdown("#### Quick actions")
    if st.button("Load demo documents", use_container_width=True):
        st.session_state.contract_text = DEMO["contract_text"]
        st.session_state.invoice_text = DEMO["invoice_text"]
        st.session_state.contract_filename = DEMO["contract_name"]
        st.session_state.invoice_filename = DEMO["invoice_name"]
        st.toast("Demo contract and invoice loaded.", icon="✓")
    if st.button("Clear workspace", use_container_width=True):
        clear_workspace()
        st.rerun()
    st.markdown("---")
    st.markdown("#### Audit history")
    history_items = (st.session_state.guest_history if st.session_state.auth_mode == "guest"
                     else get_saved_history(current_user))
    if history_items:
        history_labels = [
            f"{item.get('timestamp', 'Unknown date')} · {item.get('decision', 'Audit')} · {item.get('invoice_filename', 'Invoice')}"
            for item in history_items
        ]
        selected_history = st.selectbox("Previous audits", range(len(history_items)),
                                        format_func=lambda index: history_labels[index], key="history_picker")
        if st.button("Open selected audit", use_container_width=True):
            chosen = history_items[selected_history]
            st.session_state.audit_result = chosen.get("result")
            st.session_state.run_timestamp = chosen.get("timestamp")
            st.session_state.contract_text = chosen.get("contract_text", "")
            st.session_state.invoice_text = chosen.get("invoice_text", "")
            st.session_state.contract_filename = chosen.get("contract_filename", "")
            st.session_state.invoice_filename = chosen.get("invoice_filename", "")
            st.rerun()
    else:
        st.caption("Your completed audits will appear here.")
    st.markdown("---")
    st.caption("AuditGuard AI · Multi-agent contract and invoice review")
    st.caption("Keep API keys private. Never commit your .env file to source control.")

apply_theme(theme_name)

# ---------------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="ag-hero">
      <div class="ag-eyebrow">AI-powered finance operations</div>
      <h1>Turn complex contracts into<br>clear financial decisions.</h1>
      <p>Review vendor invoices against contractual terms with a coordinated four-agent workflow.
      Extract billing rules, detect exceptions, independently verify findings, and prepare an executive-ready report.</p>
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:18px">
        <span class="ag-chip">🛡️ Contract-aware review</span>
        <span class="ag-chip">⌁ Four-agent verification</span>
        <span class="ag-chip">↗ Executive reporting</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Document intake
# ---------------------------------------------------------------------------
with st.container(border=True):
    st.markdown("### Documents for this audit")
    st.caption("Add both source documents below. The two upload areas are grouped in one workspace panel.")
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown('<div class="ag-section-title">01 · Contract document</div>', unsafe_allow_html=True)
        st.markdown('<div class="ag-muted">Upload the signed agreement or pricing schedule.</div>', unsafe_allow_html=True)
        contract_upload = st.file_uploader(
            "Contract file",
            type=["pdf", "txt"],
            key=f"contract_upload_{st.session_state.uploader_version}",
            help="Supported formats: searchable PDF and plain text.",
            label_visibility="collapsed",
        )
        if contract_upload is not None:
            try:
                st.session_state.contract_text = extract_text_from_upload(contract_upload)
                st.session_state.contract_filename = contract_upload.name
                st.success(f"Loaded {contract_upload.name}")
            except PDFExtractionError as exc:
                st.error(str(exc))
        elif st.session_state.contract_filename:
            st.caption(f"Workspace document: {st.session_state.contract_filename}")
        with st.expander("Preview contract text", expanded=False):
            preview = st.session_state.contract_text
            st.text_area("Contract preview", preview[:12000], height=190, disabled=True, label_visibility="collapsed")
            if len(preview) > 12000:
                st.caption("Preview limited to the first 12,000 characters.")

    with right:
        st.markdown('<div class="ag-section-title">02 · Vendor invoice</div>', unsafe_allow_html=True)
        st.markdown('<div class="ag-muted">Upload the invoice you want to validate.</div>', unsafe_allow_html=True)
        invoice_upload = st.file_uploader(
            "Invoice file",
            type=["pdf", "txt"],
            key=f"invoice_upload_{st.session_state.uploader_version}",
            help="Supported formats: searchable PDF and plain text.",
            label_visibility="collapsed",
        )
        if invoice_upload is not None:
            try:
                st.session_state.invoice_text = extract_text_from_upload(invoice_upload)
                st.session_state.invoice_filename = invoice_upload.name
                st.success(f"Loaded {invoice_upload.name}")
            except PDFExtractionError as exc:
                st.error(str(exc))
        elif st.session_state.invoice_filename:
            st.caption(f"Workspace document: {st.session_state.invoice_filename}")
        with st.expander("Preview invoice text", expanded=False):
            preview = st.session_state.invoice_text
            st.text_area("Invoice preview", preview[:12000], height=190, disabled=True, label_visibility="collapsed")
            if len(preview) > 12000:
                st.caption("Preview limited to the first 12,000 characters.")
st.markdown("")
run_col, note_col = st.columns([1, 2])
with run_col:
    run_audit = st.button(
        "▶  Run complete audit",
        type="primary",
        use_container_width=True,
        disabled=not bool(st.session_state.contract_text.strip() and st.session_state.invoice_text.strip()),
    )
with note_col:
    st.caption("Your documents are processed by the configured Gemini model. Review all findings before making payment decisions.")

if run_audit:
    if not api_key:
        st.error("Gemini API key is missing. Add it in the sidebar or set GEMINI_API_KEY in your .env file.")
    else:
        progress_area = st.container()
        progress_area.markdown("### Audit in progress")
        progress_bar = progress_area.progress(0, text="Preparing secure audit workflow…")
        status_placeholder = progress_area.empty()
        stage_status: Dict[str, str] = {}
        stage_details: Dict[str, str] = {}

        def progress_callback(stage: str, status: str, detail: str = "") -> None:
            stage_status[stage] = status
            stage_details[stage] = detail
            completed = sum(1 for value in stage_status.values() if value in {"done", "degraded"})
            progress_bar.progress(min(completed / len(STAGES), 1.0), text=f"{completed} of {len(STAGES)} agents completed")
            with status_placeholder.container():
                render_stage_status(stage_status, stage_details)

        try:
            with st.spinner("The audit agents are reviewing the contract and invoice…"):
                result = run_full_audit_pipeline(
                    api_key=api_key,
                    contract_text=st.session_state.contract_text,
                    invoice_text=st.session_state.invoice_text,
                    progress_callback=progress_callback,
                )
            st.session_state.audit_result = result
            st.session_state.run_timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
            history_record = {
                "timestamp": st.session_state.run_timestamp,
                "decision": result.get("decision") or "INCOMPLETE",
                "invoice_filename": st.session_state.invoice_filename,
                "contract_filename": st.session_state.contract_filename,
                "result": result,
                "contract_text": st.session_state.contract_text,
                "invoice_text": st.session_state.invoice_text,
            }
            try:
                if st.session_state.auth_mode == "guest":
                    st.session_state.guest_history.insert(0, history_record)
                    st.session_state.guest_history = st.session_state.guest_history[:MAX_HISTORY]
                else:
                    save_audit_history(st.session_state.auth_user, history_record)
            except OSError as history_error:
                st.warning(f"Audit completed, but history could not be saved: {history_error}")
            if result.get("success"):
                progress_bar.progress(1.0, text="Audit workflow completed")
                st.success("Audit completed. Review the findings and supporting evidence below.")
            else:
                st.error(f"Audit stopped at {result.get('failed_stage', 'unknown stage')}: {result.get('error', 'Unknown error')}")
        except Exception as exc:
            st.error(f"Unexpected application error: {type(exc).__name__}: {exc}")

# ---------------------------------------------------------------------------
# Results dashboard
# ---------------------------------------------------------------------------
result = st.session_state.audit_result
if result:
    st.markdown("---")
    st.markdown('<div class="ag-eyebrow">03 · Audit intelligence</div>', unsafe_allow_html=True)
    st.header("Executive overview")

    if not result.get("success"):
        st.warning("The audit did not complete. Earlier stage outputs may be available, but do not treat them as a final decision.")
        if result.get("error"):
            st.code(str(result["error"]))
    else:
        decision = normalize_decision(result.get("decision"))
        decision_class = {"APPROVE": "approve", "HOLD FOR REVIEW": "hold", "REJECT": "reject"}[decision]
        risk = result.get("risk_score")
        risk_text = f"{risk}/100" if risk is not None else "Not scored"
        st.markdown(
            f"""
            <div class="ag-decision {decision_class}">
              <div class="ag-decision-label">RECOMMENDED REVIEW OUTCOME</div>
              <div class="ag-decision-value">{decision}</div>
              <div class="ag-muted">Risk score: {risk_text} &nbsp; · &nbsp; Risk level: {safe_text(result.get('risk_level'), 'Not scored')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        metric_cols = st.columns(4)
        metrics = [
            ("Total billed", money(result.get("total_billed"))),
            ("Valid payable", money(result.get("valid_payable"))),
            ("Potential leakage", money(result.get("total_leakage"))),
            ("Verified findings", str(len(result.get("verified_violations") or []))),
        ]
        for col, (label, value) in zip(metric_cols, metrics):
            col.metric(label, value)

        summary = result.get("executive_summary")
        if summary:
            with st.container(border=True):
                st.markdown("#### Executive summary")
                st.write(summary)

        tabs = st.tabs(["Findings", "Financial analysis", "Contract rules", "Dispute draft", "Audit details"])

        violations = result.get("verified_violations") or []
        with tabs[0]:
            st.markdown("#### Verified billing findings")
            st.caption("Findings retained by the adversarial verification stage. Confirm the source documents before acting.")
            if violations:
                frame = build_findings_frame(violations)
                st.dataframe(frame, use_container_width=True, hide_index=True)
                for finding in violations:
                    title = f"{finding.get('violation_id', 'Finding')} · {finding.get('item_name', 'Invoice item')} — {money(finding.get('overcharge_amount'))}"
                    with st.expander(title):
                        st.markdown(f"**Category:** {str(finding.get('violation_type', 'OTHER')).replace('_', ' ').title()}")
                        st.markdown(f"**Verification:** {safe_text(finding.get('verification_status'), 'UNVERIFIED')} · **Confidence:** {finding.get('confidence_score', '—')}%")
                        st.markdown(f"**Contract rule:** {safe_text(finding.get('rule_violated'))}")
                        if finding.get("clause_reference"):
                            st.markdown(f"**Clause:** {finding['clause_reference']}")
                        st.markdown("**Explanation**")
                        st.write(safe_text(finding.get("verifier_reasoning") or finding.get("explanation")))
                        st.markdown("**Invoice evidence**")
                        st.info(safe_text(finding.get("invoice_evidence_quote") or finding.get("evidence_quote")))
                        if finding.get("math_check"):
                            st.markdown(f"**Math check:** {finding['math_check']}")
            else:
                st.success("No verified billing violations were returned by the audit pipeline.")
            rejected = result.get("rejected_violations") or []
            if rejected:
                with st.expander(f"Rejected / dismissed allegations ({len(rejected)})"):
                    st.caption("These allegations were not retained as verified findings.")
                    st.json(rejected)

        with tabs[1]:
            st.markdown("#### Financial exposure")
            billed = result.get("total_billed")
            payable = result.get("valid_payable")
            leakage = result.get("total_leakage")
            if all(value is not None for value in [billed, payable, leakage]):
                chart = go.Figure(
                    data=[go.Bar(
                        x=["Total billed", "Valid payable", "Potential leakage"],
                        y=[float(billed), float(payable), float(leakage)],
                        text=[money(billed), money(payable), money(leakage)],
                        textposition="outside",
                        marker=dict(color=["#6685B8", "#35C991", "#F07178"]),
                    )]
                )
                chart.update_layout(
                    height=360,
                    margin=dict(l=15, r=15, t=25, b=20),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color=THEMES[theme_name]["text"]),
                    yaxis=dict(title="Amount (USD)", gridcolor=THEMES[theme_name]["border"], zeroline=False),
                    xaxis=dict(showgrid=False),
                )
                st.plotly_chart(chart, use_container_width=True)
            else:
                st.info("Financial totals are not available for this run.")
            if result.get("leakage_percent") is not None:
                st.metric("Leakage as a share of billed amount", f"{float(result['leakage_percent']):.2f}%")
            by_type: Dict[str, float] = {}
            for item in violations:
                kind = str(item.get("violation_type", "OTHER")).replace("_", " ").title()
                by_type[kind] = by_type.get(kind, 0.0) + float(item.get("overcharge_amount") or 0)
            if by_type:
                st.markdown("#### Exposure by finding category")
                category_df = pd.DataFrame(
                    [{"Category": key, "Potential impact": value} for key, value in by_type.items()]
                ).sort_values("Potential impact", ascending=False)
                st.dataframe(category_df, use_container_width=True, hide_index=True)

        with tabs[2]:
            st.markdown("#### Extracted contract billing rules")
            rules = result.get("rules") or {}
            if rules:
                for title, key in [
                    ("Rate caps", "rate_caps"),
                    ("Quantity rules", "quantity_rules"),
                    ("Discounts", "discounts"),
                    ("Flat fees", "flat_fees"),
                    ("Prohibited charges", "prohibited_charges"),
                    ("Other rules", "other_rules"),
                ]:
                    values = rules.get(key) or []
                    with st.expander(f"{title} ({len(values)})", expanded=(key == "rate_caps")):
                        if values:
                            st.json(values)
                        else:
                            st.caption("No rules extracted in this category.")
                with st.expander("SLA, tax and payment terms"):
                    st.json({
                        "sla_rules": rules.get("sla_rules", {}),
                        "tax_rules": rules.get("tax_rules", {}),
                        "payment_terms": rules.get("payment_terms", {}),
                    })
            else:
                st.info("No extracted contract rules are available.")

        with tabs[3]:
            st.markdown("#### Vendor dispute email")
            email_draft = result.get("dispute_email") or ""
            if email_draft:
                st.text_area("Editable dispute draft", value=email_draft, height=360, key="dispute_email_editor")
                st.download_button(
                    "Download dispute draft",
                    data=st.session_state.get("dispute_email_editor", email_draft),
                    file_name="auditguard_vendor_dispute.txt",
                    mime="text/plain",
                )
            else:
                st.info("The report did not return a dispute email.")

        with tabs[4]:
            st.markdown("#### Pipeline execution")
            st.caption(f"Completed: {st.session_state.run_timestamp or 'Not recorded'}")
            statuses = result.get("agent_status") or {}
            timings = result.get("timings_sec") or {}
            for stage_key, stage_label in STAGES:
                state = statuses.get(stage_key, "not run")
                duration = timings.get(stage_key)
                suffix = f" · {duration:.2f}s" if isinstance(duration, (int, float)) else ""
                st.markdown(f"**{stage_label}** — `{state}`{suffix}")
            warnings = result.get("warnings") or []
            if warnings:
                st.markdown("#### Warnings")
                for warning in warnings:
                    st.warning(warning)
            with st.expander("Raw structured report"):
                st.json(result.get("report") or result)

        report_text = make_report_text(result)
        download_cols = st.columns([1, 1, 2])
        with download_cols[0]:
            st.download_button(
                "Download audit report",
                data=report_text,
                file_name="auditguard_audit_report.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with download_cols[1]:
            st.download_button(
                "Download JSON",
                data=json.dumps(result, indent=2, ensure_ascii=False, default=str),
                file_name="auditguard_audit_report.json",
                mime="application/json",
                use_container_width=True,
            )

st.markdown(
    '<div class="ag-footer">AUDITGUARD AI · Contract intelligence for more confident finance decisions · Always validate AI findings against the original documents.</div>',
    unsafe_allow_html=True,
)
