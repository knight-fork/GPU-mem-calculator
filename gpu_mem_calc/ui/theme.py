"""Custom CSS theme. Dark-mode dashboard, monospace numbers, rounded cards."""
from __future__ import annotations

import streamlit as st


CSS = """
<style>
:root {
    --bg-0: #0a0d12;
    --bg-1: #10141b;
    --bg-2: #161b24;
    --bg-3: #1d242f;
    --border: #232a36;
    --border-strong: #2e3744;
    --text: #e6e9ef;
    --text-dim: #9aa3b1;
    --text-faint: #5c6675;
    --accent: #7c9cff;
    --accent-2: #a78bfa;
    --green: #3ddc97;
    --green-bg: rgba(61, 220, 151, 0.10);
    --red: #ff6b6b;
    --red-bg: rgba(255, 107, 107, 0.10);
    --yellow: #ffcc66;
    --yellow-bg: rgba(255, 204, 102, 0.10);
    --blue: #6ec1ff;
    --purple: #b88bff;
    --orange: #ff9f6b;
    --pink: #ff7eb6;
    --cyan: #5fdde5;
}

html, body, [data-testid="stAppViewContainer"], .stApp {
    background:
        radial-gradient(1100px 600px at 0% -10%, rgba(124,156,255,0.08), transparent 60%),
        radial-gradient(900px 500px at 100% 0%, rgba(167,139,250,0.07), transparent 55%),
        var(--bg-0) !important;
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "SF Pro Text", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}

[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { display: none; }
footer { display: none !important; }
#MainMenu { display: none; }

/* Tighten the page padding for dashboard density */
.block-container {
    max-width: 1400px !important;
    padding-top: 1.4rem !important;
    padding-bottom: 4rem !important;
}

/* ==================== Hero ==================== */
.hero {
    background: linear-gradient(135deg, rgba(124,156,255,0.08), rgba(167,139,250,0.05));
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 22px 26px 18px 26px;
    margin-bottom: 18px;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: "";
    position: absolute;
    inset: 0;
    background: radial-gradient(600px 200px at 80% 0%, rgba(124,156,255,0.12), transparent 70%);
    pointer-events: none;
}
.hero-title {
    font-size: 22px;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: var(--text);
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 0;
}
.hero-dot {
    width: 9px; height: 9px; border-radius: 50%;
    background: var(--green);
    box-shadow: 0 0 12px var(--green);
}
.hero-subtitle {
    color: var(--text-dim);
    font-size: 13px;
    margin-top: 4px;
}

/* ==================== Search-bar style for model ID input ==================== */
.search-row [data-testid="stTextInput"] input {
    background: var(--bg-1) !important;
    color: var(--text) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 10px !important;
    padding: 12px 14px !important;
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace !important;
    font-size: 13.5px !important;
    height: 44px !important;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.02);
    transition: border-color .15s, box-shadow .15s;
}
.search-row [data-testid="stTextInput"] input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(124,156,255,0.15) !important;
    outline: none !important;
}
.search-row [data-testid="stTextInput"] label { display: none !important; }

.search-row [data-testid="stButton"] button {
    background: linear-gradient(135deg, #7c9cff, #a78bfa) !important;
    color: #0a0d12 !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 10px !important;
    height: 44px !important;
    padding: 0 18px !important;
    letter-spacing: 0.02em;
    box-shadow: 0 6px 16px rgba(124,156,255,0.25);
    transition: transform .08s, box-shadow .15s;
}
.search-row [data-testid="stButton"] button:hover {
    transform: translateY(-1px);
    box-shadow: 0 10px 22px rgba(124,156,255,0.32);
}

/* ==================== Badges & pills ==================== */
.badge-row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 12px; }
.badge {
    display: inline-flex; align-items: center; gap: 6px;
    background: var(--bg-2);
    border: 1px solid var(--border);
    color: var(--text-dim);
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 11.5px;
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    line-height: 1.2;
}
.badge b { color: var(--text); font-weight: 600; }
.badge-accent { border-color: rgba(124,156,255,0.35); color: var(--accent); }
.badge-accent b { color: var(--accent); }
.badge-purple { border-color: rgba(167,139,250,0.35); color: var(--purple); }
.badge-purple b { color: var(--purple); }
.badge-green  { border-color: rgba(61,220,151,0.35); color: var(--green); }
.badge-green b  { color: var(--green); }
.badge-yellow { border-color: rgba(255,204,102,0.35); color: var(--yellow); }
.badge-yellow b { color: var(--yellow); }
.badge-orange { border-color: rgba(255,159,107,0.35); color: var(--orange); }
.badge-orange b { color: var(--orange); }

.pill {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.02em;
    border: 1px solid var(--border-strong);
    color: var(--text-dim);
    background: var(--bg-2);
}
.pill-green  { color: var(--green);  border-color: rgba(61,220,151,0.4);  background: var(--green-bg); }
.pill-red    { color: var(--red);    border-color: rgba(255,107,107,0.4); background: var(--red-bg); }
.pill-yellow { color: var(--yellow); border-color: rgba(255,204,102,0.4); background: var(--yellow-bg); }
.pill-blue   { color: var(--blue);   border-color: rgba(110,193,255,0.4); background: rgba(110,193,255,0.10); }

/* ==================== Cards ==================== */
.card {
    background: var(--bg-1);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 18px 14px 18px;
    margin-bottom: 14px;
}
.card-title {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: var(--text-faint);
    margin-bottom: 10px;
    font-weight: 600;
}
.card-title-row {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 10px;
}

.section-label {
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: var(--text-faint);
    font-weight: 600;
    margin: 14px 0 8px 0;
}

/* ==================== Verdict card ==================== */
.verdict {
    border-radius: 16px;
    padding: 22px 24px;
    border: 1px solid var(--border);
    background: var(--bg-1);
    position: relative;
    overflow: hidden;
}
.verdict-fits   { border-color: rgba(61,220,151,0.35);  background: linear-gradient(135deg, rgba(61,220,151,0.08), var(--bg-1) 60%); }
.verdict-tight  { border-color: rgba(255,204,102,0.35); background: linear-gradient(135deg, rgba(255,204,102,0.08), var(--bg-1) 60%); }
.verdict-fail   { border-color: rgba(255,107,107,0.35); background: linear-gradient(135deg, rgba(255,107,107,0.10), var(--bg-1) 60%); }

.verdict-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.16em;
    font-weight: 700;
    margin-bottom: 6px;
}
.verdict-fits   .verdict-label { color: var(--green); }
.verdict-tight  .verdict-label { color: var(--yellow); }
.verdict-fail   .verdict-label { color: var(--red); }

.verdict-headline {
    font-size: 28px; font-weight: 700; letter-spacing: -0.01em;
    color: var(--text);
}
.verdict-explain {
    color: var(--text-dim);
    font-size: 13.5px;
    margin-top: 8px;
    line-height: 1.5;
}

.metric-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-top: 16px; }
.metric {
    background: var(--bg-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
}
.metric-label {
    font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.12em;
    color: var(--text-faint); font-weight: 600; margin-bottom: 6px;
}
.metric-value {
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    font-size: 22px; font-weight: 600; color: var(--text);
    letter-spacing: -0.01em;
}
.metric-sub {
    color: var(--text-dim); font-size: 11.5px; margin-top: 2px;
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
}
.metric-value.green  { color: var(--green); }
.metric-value.red    { color: var(--red); }
.metric-value.yellow { color: var(--yellow); }

/* ==================== Stacked bar ==================== */
.stack-wrap {
    margin: 6px 0 10px 0;
}
.stack-bar {
    height: 36px;
    width: 100%;
    background: var(--bg-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    display: flex;
    overflow: hidden;
}
.stack-seg {
    height: 100%;
    display: flex; align-items: center; justify-content: center;
    color: rgba(10,13,18,0.85);
    font-size: 11px; font-weight: 700;
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    border-right: 1px solid rgba(0,0,0,0.25);
    transition: filter .15s;
}
.stack-seg:last-child { border-right: none; }
.stack-seg:hover { filter: brightness(1.08); }
.stack-overflow {
    height: 36px; width: 100%;
    background: repeating-linear-gradient(45deg, rgba(255,107,107,0.18), rgba(255,107,107,0.18) 8px,
                                                  rgba(255,107,107,0.06) 8px, rgba(255,107,107,0.06) 16px);
    border: 1px dashed rgba(255,107,107,0.55);
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    color: var(--red);
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    font-weight: 700; font-size: 12px;
    margin-top: 6px;
}
.stack-cap {
    margin-top: 6px;
    height: 4px; width: 100%; position: relative;
}
.stack-cap-line {
    position: absolute; top: 0; bottom: 0;
    width: 2px; background: var(--text);
    box-shadow: 0 0 8px rgba(230,233,239,0.4);
}
.stack-cap-label {
    position: absolute; top: 6px;
    transform: translateX(-50%);
    font-size: 10.5px; color: var(--text-dim);
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
}

.legend { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 22px; }
.legend-item {
    display: flex; align-items: center; gap: 7px;
    font-size: 12px; color: var(--text-dim);
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
}
.legend-swatch { width: 11px; height: 11px; border-radius: 3px; }
.legend-val { color: var(--text); font-weight: 600; }

/* ==================== Inputs (config panel) ==================== */
.config-card [data-testid="stSelectbox"] label,
.config-card [data-testid="stNumberInput"] label,
.config-card [data-testid="stSlider"] label,
.config-card [data-testid="stCheckbox"] label,
.config-card [data-testid="stRadio"] label {
    color: var(--text-dim) !important;
    font-size: 11px !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 600 !important;
}
.config-card [data-testid="stSelectbox"] > div > div,
.config-card [data-testid="stNumberInput"] input {
    background: var(--bg-2) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace !important;
    font-size: 12.5px !important;
}

/* Streamlit radio -> segmented control look.
   Streamlit 1.49 doesn't expose a [data-checked] attribute, but the underlying
   <input type="radio"> still receives :checked. We use :has() to target the
   parent <label> based on its descendant input's state. */
[data-testid="stRadio"] > div[role="radiogroup"] {
    background: var(--bg-2);
    padding: 4px;
    border-radius: 10px;
    border: 1px solid var(--border-strong);
    gap: 0 !important;
    display: inline-flex !important;
}
[data-testid="stRadio"] > div[role="radiogroup"] > label {
    background: transparent;
    border-radius: 7px;
    padding: 7px 14px !important;
    margin: 0 !important;
    cursor: pointer;
    transition: background .15s, box-shadow .15s;
    position: relative;
}
[data-testid="stRadio"] > div[role="radiogroup"] > label:hover {
    background: var(--bg-3);
}
/* Hide the actual radio circle; we use the label background as the indicator. */
[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {
    display: none !important;
}
/* Selected state — :has(input:checked) is the modern, attribute-free way. */
[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(135deg, rgba(124,156,255,0.22), rgba(167,139,250,0.22)) !important;
    box-shadow: inset 0 0 0 1px rgba(124,156,255,0.55) !important;
}
[data-testid="stRadio"] > div[role="radiogroup"] > label p {
    color: var(--text-dim) !important;
    font-size: 12.5px !important;
    text-transform: none !important;
    letter-spacing: 0 !important;
    font-weight: 500 !important;
    margin: 0 !important;
}
[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) p {
    color: var(--text) !important;
    font-weight: 600 !important;
}

/* Generic Streamlit buttons (preset chips, etc.) */
[data-testid="stButton"] button:not([kind="primary"]) {
    background: var(--bg-2);
    color: var(--text-dim);
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    font-size: 12px;
    padding: 6px 12px;
    transition: all .15s;
    font-weight: 500;
}
[data-testid="stButton"] button:not([kind="primary"]):hover {
    background: var(--bg-3);
    border-color: var(--accent);
    color: var(--accent);
}

/* Active preset — rendered with type="primary" inside .preset-row.
   The hero "Fetch model" button is also primary; we scope this rule with
   the .preset-row marker class to avoid affecting it. */
.preset-row [data-testid="stButton"] button[kind="primary"],
[data-testid="stButton"] button[kind="primary"][data-active-preset="true"] {
    background: linear-gradient(135deg, rgba(124,156,255,0.22), rgba(167,139,250,0.22)) !important;
    color: var(--text) !important;
    border: 1px solid rgba(124,156,255,0.55) !important;
    box-shadow: inset 0 0 0 1px rgba(124,156,255,0.25), 0 0 0 0 rgba(0,0,0,0) !important;
    font-weight: 600 !important;
}
.preset-row [data-testid="stButton"] button[kind="primary"]:hover {
    background: linear-gradient(135deg, rgba(124,156,255,0.32), rgba(167,139,250,0.32)) !important;
    border-color: rgba(124,156,255,0.7) !important;
}

/* Selectbox: highlight the closed control when it has a non-default value via
   the ".stSelectbox" wrapper. We can't easily know "is this default", but we
   can make the selected text bold and bright so it reads as set. */
[data-testid="stSelectbox"] > div > div {
    color: var(--text) !important;
}
[data-testid="stSelectbox"] > div > div:hover {
    border-color: var(--accent) !important;
}
/* BaseWeb dropdown menu (open state) */
[data-baseweb="menu"] li[aria-selected="true"] {
    background: linear-gradient(135deg, rgba(124,156,255,0.22), rgba(167,139,250,0.22)) !important;
    color: var(--text) !important;
}
[data-baseweb="menu"] li:hover {
    background: var(--bg-3) !important;
}

/* Checkbox: make the checked state visibly accent-colored */
[data-testid="stCheckbox"] label > div[data-baseweb="checkbox"] > div:first-child {
    background: var(--bg-2) !important;
    border-color: var(--border-strong) !important;
    border-radius: 4px !important;
}
[data-testid="stCheckbox"] label:has(input:checked) > div[data-baseweb="checkbox"] > div:first-child {
    background: linear-gradient(135deg, #7c9cff, #a78bfa) !important;
    border-color: rgba(124,156,255,0.7) !important;
}

/* Expander styling */
[data-testid="stExpander"] {
    background: var(--bg-1);
    border: 1px solid var(--border);
    border-radius: 12px;
    margin-bottom: 10px;
}
[data-testid="stExpander"] summary {
    padding: 10px 14px !important;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-dim);
    font-weight: 600;
}
[data-testid="stExpander"] summary:hover { color: var(--text); }

/* Tables */
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid var(--border);
}
.stTable thead tr th, .stDataFrame thead tr th {
    background: var(--bg-2) !important;
    color: var(--text-dim) !important;
    text-transform: uppercase;
    font-size: 10.5px !important;
    letter-spacing: 0.1em;
    font-weight: 600 !important;
    border-bottom: 1px solid var(--border) !important;
}
.stTable tbody tr td {
    background: var(--bg-1) !important;
    color: var(--text) !important;
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace !important;
    font-size: 12.5px !important;
    border-bottom: 1px solid var(--border) !important;
}

/* Recommendation list */
.rec-item {
    display: flex; gap: 12px; align-items: flex-start;
    padding: 10px 12px;
    background: var(--bg-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    margin-bottom: 8px;
}
.rec-icon {
    width: 28px; height: 28px; flex-shrink: 0;
    border-radius: 8px;
    background: linear-gradient(135deg, rgba(124,156,255,0.2), rgba(167,139,250,0.2));
    display: flex; align-items: center; justify-content: center;
    color: var(--accent);
    font-weight: 700; font-size: 13px;
    border: 1px solid rgba(124,156,255,0.3);
}
.rec-body { flex: 1; }
.rec-title { color: var(--text); font-size: 13px; font-weight: 600; }
.rec-desc { color: var(--text-dim); font-size: 12px; margin-top: 2px; line-height: 1.5; }
.rec-savings {
    color: var(--green);
    font-size: 11px;
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    margin-top: 4px;
}

/* Fit matrix */
.matrix {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    font-size: 12px;
}
.matrix th, .matrix td {
    padding: 9px 12px;
    border-bottom: 1px solid var(--border);
    text-align: center;
}
.matrix th {
    color: var(--text-faint);
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-weight: 600;
    background: var(--bg-2);
}
.matrix th:first-child, .matrix td:first-child {
    text-align: left;
    color: var(--text);
}
.matrix tbody tr:hover td { background: var(--bg-2); }
.cell-ok      { color: var(--green); }
.cell-tight   { color: var(--yellow); }
.cell-fail    { color: var(--red); }
.cell-best    { background: rgba(61,220,151,0.08); }

/* Scenario presets */
.preset-row { display: flex; flex-wrap: wrap; gap: 8px; }

/* Tone down st.success/info/error chrome */
[data-testid="stAlert"] {
    background: var(--bg-2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}

/* Subtle divider */
.divider {
    height: 1px; background: var(--border);
    margin: 20px 0 16px 0;
}

/* small helper */
.mono { font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace; }
.dim  { color: var(--text-dim); }
.faint { color: var(--text-faint); }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
