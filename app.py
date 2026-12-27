"""JobFit AI — Portfolio-quality Streamlit UI for India job matching with resume proof."""

from __future__ import annotations

import html
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from jobs import (
    JobFetchError,
    build_search_query,
    check_cache_status,
    fetch_jobs,
    has_adzuna_credentials,
    load_demo_jobs,
)
from matcher import score_jobs, sort_jobs
from rag import (
    build_demo_explanation,
    explain_match_with_gemini,
    has_gemini_key,
    retrieve_proof_lines,
)
from reader import ResumeReadError, extract_text_from_pdf
from skills import extract_skills

DUMMY_RESUME_PATH = Path(__file__).resolve().parent / "sample_data" / "dummy_resume.pdf"

SORT_OPTIONS = {
    "Hybrid (50% Keyword + 50% Embedding)": "hybrid",
    "Fresher-friendly first": "fresher_first",
    "Keyword score only": "keyword",
    "Embedding score only": "embedding",
}

st.set_page_config(
    page_title="JobFit AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Theme-aware styling: uses Streamlit CSS variables + translucent tints so text
# stays crisp and readable in BOTH light mode and dark mode.
st.markdown(
    """
    <style>
      :root {
        --jf-indigo: #4F46E5;
        --jf-indigo-dark: #312E81;
        --jf-teal: #0D9488;
        --jf-green: #16A34A;
        --jf-amber: #D97706;
        --jf-red: #DC2626;
        --jf-slate: #64748B;
      }

      /* Indigo + Teal gradient hero header (white text readable in both themes) */
      .jf-hero {
        background: linear-gradient(135deg, #312E81 0%, #4F46E5 55%, #0D9488 100%);
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 10px 26px rgba(49, 46, 129, 0.22);
        color: #FFFFFF;
      }
      .jf-hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0 0 0.3rem 0;
        letter-spacing: -0.02em;
        line-height: 1.15;
      }
      .jf-hero-sub {
        color: rgba(255, 255, 255, 0.90);
        font-size: 0.98rem;
        margin: 0 0 0.75rem 0;
        max-width: 780px;
      }
      .jf-hero-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        margin: 0.1rem 0.35rem 0.1rem 0;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.18);
        color: #FFFFFF;
        border: 1px solid rgba(255, 255, 255, 0.32);
      }

      /* Soft-coloured metric cards (readable in light & dark mode) */
      .jf-metric {
        border-radius: 14px;
        padding: 0.95rem 1.1rem;
        border: 1px solid rgba(148, 163, 184, 0.28);
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
        height: 100%;
      }
      .jf-metric-indigo {
        background: rgba(79, 70, 229, 0.10);
        border-top: 3px solid #4F46E5;
      }
      .jf-metric-teal {
        background: rgba(13, 148, 136, 0.10);
        border-top: 3px solid #0D9488;
      }
      .jf-metric-green {
        background: rgba(22, 163, 74, 0.10);
        border-top: 3px solid #16A34A;
      }
      .jf-metric-amber {
        background: rgba(217, 119, 6, 0.11);
        border-top: 3px solid #D97706;
      }
      .jf-metric-red {
        background: rgba(220, 38, 38, 0.10);
        border-top: 3px solid #DC2626;
      }
      .jf-metric-label {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--text-color);
        opacity: 0.78;
        margin-bottom: 0.25rem;
      }
      .jf-metric-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: var(--text-color);
        line-height: 1.1;
      }
      .jf-metric-delta {
        display: inline-block;
        margin-top: 0.3rem;
        padding: 0.1rem 0.45rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        background: rgba(13, 148, 136, 0.18);
        color: var(--text-color);
      }

      /* Job card border + elevation shadow */
      div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 14px !important;
        border: 1px solid rgba(79, 70, 229, 0.20) !important;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.09) !important;
        background: var(--secondary-background-color) !important;
        transition: box-shadow 0.2s ease, border-color 0.2s ease;
      }
      div[data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: rgba(79, 70, 229, 0.42) !important;
        box-shadow: 0 10px 24px rgba(79, 70, 229, 0.14) !important;
      }

      /* Chips */
      .jf-chip {
        display: inline-block;
        padding: 0.22rem 0.62rem;
        margin: 0.16rem 0.28rem 0.16rem 0;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        line-height: 1.25;
      }
      .jf-chip-indigo {
        background: rgba(79, 70, 229, 0.14);
        color: var(--text-color);
        border: 1px solid rgba(79, 70, 229, 0.45);
      }
      .jf-chip-match {
        background: rgba(22, 163, 74, 0.16);
        color: var(--text-color);
        border: 1px solid rgba(22, 163, 74, 0.55);
      }
      .jf-chip-miss {
        background: rgba(220, 38, 38, 0.14);
        color: var(--text-color);
        border: 1px solid rgba(220, 38, 38, 0.52);
      }

      /* Experience badges (solid high-contrast pill text for both themes) */
      .jf-exp {
        display: inline-block;
        padding: 0.2rem 0.62rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.01em;
        color: #FFFFFF;
      }
      .jf-exp-fresher { background: #0D9488; }
      .jf-exp-experienced { background: #B45309; }
      .jf-exp-unknown { background: #475569; }
      .jf-demo-pill {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        margin-left: 0.35rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        background: #4F46E5;
        color: #FFFFFF;
      }
      .jf-demo-banner {
        border-radius: 12px;
        padding: 0.85rem 1.1rem;
        margin: 0.2rem 0 1rem 0;
        border: 1px solid rgba(79, 70, 229, 0.45);
        border-left: 5px solid #4F46E5;
        background: rgba(79, 70, 229, 0.10);
        color: var(--text-color);
        font-size: 0.92rem;
      }

      /* Coloured score bars */
      .jf-bar-wrap {
        margin: 0.2rem 0 0.55rem 0;
      }
      .jf-bar-top {
        display: flex;
        justify-content: space-between;
        font-size: 0.8rem;
        font-weight: 600;
        color: var(--text-color);
        opacity: 0.88;
        margin-bottom: 0.25rem;
      }
      .jf-bar-track {
        width: 100%;
        height: 9px;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.26);
        overflow: hidden;
      }
      .jf-bar-fill {
        height: 100%;
        border-radius: 999px;
      }

      /* Inline SVG score ring */
      .jf-ring-box {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        margin-bottom: 0.4rem;
      }
      .jf-ring-label {
        font-size: 0.74rem;
        font-weight: 600;
        color: var(--text-color);
        opacity: 0.78;
        margin-top: 0.15rem;
        text-align: center;
      }

      /* Resume proof lines */
      .jf-proof {
        background: rgba(79, 70, 229, 0.08);
        border-left: 3px solid #4F46E5;
        border-radius: 0 8px 8px 0;
        padding: 0.52rem 0.85rem;
        margin: 0.35rem 0;
        font-size: 0.89rem;
        color: var(--text-color);
      }
      .jf-proof-tag {
        font-weight: 700;
        color: #4F46E5;
        margin-right: 0.25rem;
      }
      @media (prefers-color-scheme: dark) {
        .jf-proof-tag { color: #A5B4FC; }
      }

      /* Empty / error / info state cards */
      .jf-state-card {
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        margin: 0.75rem 0;
        border: 1px solid rgba(79, 70, 229, 0.28);
        background: rgba(79, 70, 229, 0.07);
        color: var(--text-color);
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
      }
      .jf-state-error {
        border-color: rgba(220, 38, 38, 0.48);
        background: rgba(220, 38, 38, 0.10);
        border-left: 4px solid #DC2626;
      }
      .jf-state-empty {
        border-color: rgba(13, 148, 136, 0.45);
        background: rgba(13, 148, 136, 0.09);
        border-left: 4px solid #0D9488;
      }
      .jf-step-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 0.75rem;
        margin-top: 0.9rem;
      }
      .jf-step {
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        border: 1px solid rgba(148, 163, 184, 0.30);
        background: var(--secondary-background-color);
        color: var(--text-color);
        font-size: 0.87rem;
      }
      .jf-step-num {
        display: inline-block;
        width: 1.45rem;
        height: 1.45rem;
        line-height: 1.45rem;
        text-align: center;
        border-radius: 999px;
        background: #4F46E5;
        color: #FFFFFF;
        font-size: 0.75rem;
        font-weight: 700;
        margin-right: 0.4rem;
      }
      .jf-muted {
        color: var(--text-color);
        opacity: 0.72;
        font-size: 0.85rem;
      }
      .jf-section-label {
        font-size: 0.82rem;
        font-weight: 700;
        color: var(--text-color);
        opacity: 0.85;
        margin: 0.45rem 0 0.2rem 0;
      }
      .jf-notice {
        border-radius: 10px;
        padding: 0.65rem 0.95rem;
        margin: 0.6rem 0 0.9rem 0;
        border: 1px solid rgba(13, 148, 136, 0.40);
        background: rgba(13, 148, 136, 0.09);
        color: var(--text-color);
        font-size: 0.88rem;
      }
      .jf-footer {
        margin-top: 2rem;
        padding: 1rem 0 0.5rem 0;
        border-top: 1px solid rgba(148, 163, 184, 0.32);
        color: var(--text-color);
        opacity: 0.78;
        font-size: 0.85rem;
      }
      .jf-footer a {
        color: #0D9488;
        font-weight: 700;
        text-decoration: none;
      }

      /* Sidebar primary button aligned to Indigo */
      div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #4F46E5 0%, #0D9488 100%) !important;
        border: none !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border-radius: 10px !important;
      }
      div.stButton > button[kind="primary"]:hover {
        opacity: 0.93 !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _score_color(score: float | None) -> str:
    """Return accessible hex color: green high, amber medium, red low, slate N/A."""
    if score is None:
        return "#64748B"
    if score >= 70.0:
        return "#16A34A"
    if score >= 45.0:
        return "#D97706"
    return "#DC2626"


def _score_tone_class(score: float) -> str:
    if score >= 70.0:
        return "jf-metric-green"
    if score >= 45.0:
        return "jf-metric-amber"
    return "jf-metric-red"


def _render_metric_card(
    label: str,
    value: str,
    tone_class: str,
    delta: str = "",
) -> str:
    delta_html = f'<div class="jf-metric-delta">{html.escape(delta)}</div>' if delta else ""
    return (
        f'<div class="jf-metric {tone_class}">'
        f'<div class="jf-metric-label">{html.escape(label)}</div>'
        f'<div class="jf-metric-value">{html.escape(value)}</div>'
        f"{delta_html}</div>"
    )


def _render_score_ring(score: float, basis: str) -> str:
    clamped = max(0.0, min(100.0, score))
    color = _score_color(clamped)
    radius = 34
    circumference = 2 * 3.14159265 * radius
    dash_offset = circumference * (1.0 - clamped / 100.0)
    sub_label = "Embedding only" if basis == "embedding_only" else "Hybrid score"
    return (
        f'<div class="jf-ring-box">'
        f'<svg width="88" height="88" viewBox="0 0 88 88" role="img" aria-label="{sub_label} {clamped:.1f} percent">'
        f'<circle cx="44" cy="44" r="{radius}" fill="none" stroke="rgba(148,163,184,0.28)" stroke-width="9" />'
        f'<circle cx="44" cy="44" r="{radius}" fill="none" stroke="{color}" stroke-width="9" '
        f'stroke-linecap="round" stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{dash_offset:.2f}" '
        f'transform="rotate(-90 44 44)" />'
        f'<text x="44" y="48" text-anchor="middle" font-size="16" font-weight="800" fill="currentColor">{clamped:.0f}%</text>'
        f"</svg>"
        f'<div class="jf-ring-label">{html.escape(sub_label)}</div>'
        f"</div>"
    )


def _render_score_bar(label: str, score: float | None, note: str = "") -> str:
    color = _score_color(score)
    width = 0.0 if score is None else max(0.0, min(100.0, score))
    value_text = "N/A" if score is None else f"{score:.1f}%"
    full_label = f"{label} ({note})" if note else label
    return (
        f'<div class="jf-bar-wrap">'
        f'<div class="jf-bar-top"><span>{html.escape(full_label)}</span>'
        f'<span style="color:{color};">{html.escape(value_text)}</span></div>'
        f'<div class="jf-bar-track">'
        f'<div class="jf-bar-fill" style="width:{width:.1f}%; background:{color};"></div>'
        f"</div></div>"
    )


def _render_chips(items: list[str], chip_class: str = "jf-chip-indigo", empty_text: str = "None detected") -> str:
    if not items:
        return f'<span class="jf-muted">{html.escape(empty_text)}</span>'
    return "".join(f'<span class="jf-chip {chip_class}">{html.escape(item)}</span>' for item in items)


def _render_exp_badge(label: str, display: str) -> str:
    if label == "Fresher-friendly":
        cls = "jf-exp-fresher"
        icon = "🌱"
    elif label == "Experienced":
        cls = "jf-exp-experienced"
        icon = "💼"
    else:
        cls = "jf-exp-unknown"
        icon = "❔"
    return f'<span class="jf-exp {cls}">{icon} {html.escape(label)} · {html.escape(display)}</span>'


def _format_timestamp(ts: float | None) -> str:
    if ts is None:
        return "unknown time"
    return datetime.fromtimestamp(ts).strftime("%d %b %Y, %I:%M %p")


def _sync_streamlit_secrets() -> None:
    """Copy top-level Streamlit Cloud secrets into os.environ when present."""
    try:
        for key in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GEMINI_API_KEY"):
            if not os.getenv(key) and key in st.secrets:
                val = str(st.secrets[key]).strip()
                if val:
                    os.environ[key] = val
    except Exception:
        # No secrets.toml configured locally (normal when using .env or Demo Mode).
        pass


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "scored_jobs": [],
        "raw_count": 0,
        "resume_text": "",
        "resume_skills": [],
        "search_query": "",
        "search_location": "",
        "cache_note": "",
        "user_name": "",
        "is_demo_run": False,
        "pending_live_confirm": None,
        "explanations": {},
        "last_error": "",
        "last_empty_message": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _run_matching_pipeline(
    resume_text: str,
    resume_skills: list[str],
    jobs_list: list[dict[str, Any]],
    sort_mode: str,
    user_name: str,
    query: str,
    location: str,
    cache_note: str,
    is_demo_run: bool = False,
) -> None:
    st.session_state["last_error"] = ""
    st.session_state["last_empty_message"] = ""
    st.session_state["pending_live_confirm"] = None
    st.session_state["explanations"] = {}
    st.session_state["resume_text"] = resume_text
    st.session_state["resume_skills"] = resume_skills
    st.session_state["search_query"] = query
    st.session_state["search_location"] = location
    st.session_state["cache_note"] = cache_note
    st.session_state["user_name"] = user_name
    st.session_state["is_demo_run"] = is_demo_run
    st.session_state["raw_count"] = len(jobs_list)

    if not jobs_list:
        st.session_state["scored_jobs"] = []
        st.session_state["last_empty_message"] = (
            f"No jobs found on Adzuna India for '{query}'"
            + (f" in '{location}'." if location else ".")
            + " Try a broader role or leave the city blank."
        )
        return

    with st.status("Matching your resume against jobs...", expanded=True) as status:
        st.write("Splitting resume into small chunks & computing hybrid scores...")
        scored = score_jobs(resume_text, resume_skills, jobs_list, sort_by=sort_mode)
        st.write(f"Retrieving non-PII resume proof lines for {len(scored)} unique jobs...")
        for job in scored:
            job["proof_lines"] = retrieve_proof_lines(
                resume_text,
                job,
                user_name=user_name,
                top_k=4,
            )
        status.update(label="Matching complete!", state="complete", expanded=False)

    st.session_state["scored_jobs"] = scored


_sync_streamlit_secrets()
_init_state()

adzuna_keys_present = has_adzuna_credentials()
gemini_key_present = has_gemini_key()
no_api_keys_set = (not adzuna_keys_present) and (not gemini_key_present)

# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.markdown("### 🎯 JobFit AI Controls")
    demo_mode = st.toggle(
        "Public Demo Mode",
        value=not adzuna_keys_present,
        help=(
            "Uses clearly labelled fictional sample jobs with 0 Adzuna or Gemini calls. "
            "Automatically ON when no API keys are configured."
        ),
    )
    if demo_mode:
        st.warning("Demo Mode ON: do NOT upload a real resume. Use dummy/sample text only.")
    else:
        st.caption(
            f"Live Mode: Adzuna {'ready' if adzuna_keys_present else 'missing'} · "
            f"Gemini {'ready' if gemini_key_present else 'missing (fallback)'}"
        )

    uploaded_pdf = st.file_uploader(
        "Upload Dummy / Sample Resume PDF" if demo_mode else "Upload Resume PDF",
        type=["pdf"],
        help=(
            "Do NOT upload a real resume in Public Demo Mode."
            if demo_mode
            else "Text-based PDF only. Scanned image PDFs are detected and rejected cleanly."
        ),
    )
    role_override = st.text_input(
        "Preferred role (optional)",
        placeholder="e.g., Python Developer, Data Analyst",
    )
    city_override = st.text_input(
        "City in India (optional)",
        placeholder="Leave blank for All India",
        disabled=demo_mode,
    )
    sort_label = st.selectbox("Sort / Scoring mode", list(SORT_OPTIONS.keys()), index=0)
    sort_mode = SORT_OPTIONS[sort_label]

    user_name_input = st.text_input(
        "My name for extra redaction (optional)",
        placeholder=(
            "Removed from proof lines (no API calls in demo mode)"
            if demo_mode
            else "Removed before sending lines to Gemini"
        ),
    )

    st.divider()
    if not demo_mode:
        use_cached_jobs = st.toggle(
            "Use cached jobs (save API calls)",
            value=True,
            help="Loads local cached results when available. Never silently calls Adzuna if cache expired.",
        )
    else:
        use_cached_jobs = True

    find_clicked = st.button(
        "Run Demo Match" if demo_mode else "Find & Match Jobs",
        type="primary",
        use_container_width=True,
    )
    try_dummy_clicked = False
    if demo_mode and DUMMY_RESUME_PATH.exists():
        try_dummy_clicked = st.button(
            "Try with built-in dummy resume",
            use_container_width=True,
        )

    if demo_mode:
        st.caption("0 Adzuna calls · 0 Gemini calls · Fictional sample listings only.")
    else:
        st.caption("Privacy: Name, email, phone & PIN codes are stripped before any Gemini call.")

# -------------------- GRADIENT HERO HEADER --------------------
mode_pill = "🧪 Public Demo Mode" if demo_mode else "🇮🇳 India Jobs (Adzuna)"
rag_pill = "🛡️ 0 API Calls (Fictional Data)" if demo_mode else "🔒 PII-Redacted Gemini RAG"
st.markdown(
    f"""
    <div class="jf-hero">
      <div class="jf-hero-title">🎯 JobFit AI</div>
      <p class="jf-hero-sub">
        Match a resume PDF to jobs in India with clear scores, missing skills,
        non-PII proof lines, and honest experience labels.
      </p>
      <span class="jf-hero-pill">{mode_pill}</span>
      <span class="jf-hero-pill">🧾 Resume Proof Lines</span>
      <span class="jf-hero-pill">{rag_pill}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if demo_mode:
    reason_note = (
        "No API keys are configured, so Public Demo Mode is turned on automatically. "
        if no_api_keys_set
        else "Public Demo Mode is turned on. "
    )
    st.markdown(
        f'<div class="jf-demo-banner">'
        f"<b>🧪 Public Demo Mode (Fictional Sample Jobs):</b> {reason_note}"
        "This mode uses <b>clearly labelled fictional jobs</b> and makes "
        "<b>0 Adzuna API calls and 0 Gemini API calls</b>. "
        "<b>Do not upload a real resume</b> — use the built-in dummy resume or a fictional test PDF."
        "</div>",
        unsafe_allow_html=True,
    )

# -------------------- MAIN ACTION --------------------
if try_dummy_clicked and demo_mode:
    try:
        demo_text = extract_text_from_pdf(DUMMY_RESUME_PATH)
        demo_skills = extract_skills(demo_text)
        demo_jobs = load_demo_jobs()
    except (ResumeReadError, JobFetchError) as exc:
        st.session_state["scored_jobs"] = []
        st.session_state["last_error"] = str(exc)
    else:
        _run_matching_pipeline(
            resume_text=demo_text,
            resume_skills=demo_skills,
            jobs_list=demo_jobs,
            sort_mode=sort_mode,
            user_name="Aarav Demo",
            query="Fictional demo listings",
            location="Sample India Cities",
            cache_note="Public Demo Mode — 8 fictional sample jobs, 0 Adzuna / Gemini API calls.",
            is_demo_run=True,
        )
elif find_clicked:
    st.session_state["last_error"] = ""
    st.session_state["last_empty_message"] = ""
    st.session_state["pending_live_confirm"] = None

    if uploaded_pdf is None:
        st.session_state["last_error"] = (
            "Upload a fictional/dummy resume PDF in the sidebar, or click "
            "'Try with built-in dummy resume'."
            if demo_mode
            else "Please upload a resume PDF in the sidebar first."
        )
    else:
        try:
            resume_text = extract_text_from_pdf(uploaded_pdf)
        except ResumeReadError as exc:
            st.session_state["scored_jobs"] = []
            st.session_state["last_error"] = str(exc)
        else:
            resume_skills = extract_skills(resume_text)
            if not resume_skills and not role_override.strip():
                st.session_state["scored_jobs"] = []
                st.session_state["last_error"] = (
                    "No known skills were found in this resume. Add a preferred role "
                    "in the sidebar or update skills_list.json."
                )
            elif demo_mode:
                try:
                    demo_jobs = load_demo_jobs()
                except JobFetchError as exc:
                    st.session_state["scored_jobs"] = []
                    st.session_state["last_error"] = str(exc)
                else:
                    _run_matching_pipeline(
                        resume_text=resume_text,
                        resume_skills=resume_skills,
                        jobs_list=demo_jobs,
                        sort_mode=sort_mode,
                        user_name=user_name_input.strip(),
                        query=role_override.strip() or "Fictional demo listings",
                        location="Sample India Cities",
                        cache_note=(
                            f"Public Demo Mode — {len(demo_jobs)} fictional sample jobs, "
                            "0 Adzuna / Gemini API calls."
                        ),
                        is_demo_run=True,
                    )
            else:
                query = build_search_query(resume_skills, role=role_override, max_skills=2)
                location = city_override.strip()
                cache_info = check_cache_status(query=query, location=location, results_per_page=15)

                if use_cached_jobs and cache_info["status"] == "fresh":
                    _run_matching_pipeline(
                        resume_text=resume_text,
                        resume_skills=resume_skills,
                        jobs_list=cache_info["jobs"] or [],
                        sort_mode=sort_mode,
                        user_name=user_name_input.strip(),
                        query=query,
                        location=location,
                        cache_note=(
                            f"Loaded from local cache ({_format_timestamp(cache_info['cached_at'])}) "
                            "— 0 new Adzuna API calls."
                        ),
                        is_demo_run=False,
                    )
                else:
                    # Cache is expired, missing, or user toggled cache off: ask FIRST!
                    st.session_state["pending_live_confirm"] = {
                        "status": cache_info["status"],
                        "cached_at": cache_info["cached_at"],
                        "expired_jobs": cache_info["jobs"] if cache_info["status"] == "expired" else None,
                        "query": query,
                        "location": location,
                        "resume_text": resume_text,
                        "resume_skills": resume_skills,
                        "sort_mode": sort_mode,
                        "user_name": user_name_input.strip(),
                    }

# -------------------- EXPIRED / MISSING CACHE CONFIRMATION --------------------
pending = st.session_state.get("pending_live_confirm")
if pending is not None:
    if pending["status"] == "expired":
        msg = (
            f"The cached Adzuna results for **'{pending['query']}'** "
            f"(saved {_format_timestamp(pending['cached_at'])}) have **expired**. "
            "No new API call has been made yet."
        )
    elif pending["status"] == "missing":
        msg = (
            f"No cached Adzuna results exist yet for **'{pending['query']}'**"
            + (f" in **'{pending['location']}'**" if pending["location"] else "")
            + ". No new API call has been made yet."
        )
    else:
        msg = (
            f"You turned off cached mode for **'{pending['query']}'**. "
            "Confirm below before making a live Adzuna API call."
        )

    st.warning(msg)
    col_a, col_b, col_c = st.columns([2, 2, 3])

    if pending.get("expired_jobs"):
        if col_a.button("Use expired cache (0 API calls)", use_container_width=True):
            _run_matching_pipeline(
                resume_text=pending["resume_text"],
                resume_skills=pending["resume_skills"],
                jobs_list=pending["expired_jobs"],
                sort_mode=pending["sort_mode"],
                user_name=pending["user_name"],
                query=pending["query"],
                location=pending["location"],
                cache_note=(
                    f"Loaded from expired local cache ({_format_timestamp(pending['cached_at'])}) "
                    "— 0 new Adzuna API calls."
                ),
            )
            st.rerun()

    if col_b.button("Make 1 live Adzuna API call", type="primary", use_container_width=True):
        try:
            live_jobs = fetch_jobs(
                query=pending["query"],
                location=pending["location"],
                results_per_page=15,
                use_cache=True,
                cache_ttl_seconds=0,
            )
        except JobFetchError as exc:
            st.session_state["pending_live_confirm"] = None
            st.session_state["last_error"] = str(exc)
        else:
            _run_matching_pipeline(
                resume_text=pending["resume_text"],
                resume_skills=pending["resume_skills"],
                jobs_list=live_jobs,
                sort_mode=pending["sort_mode"],
                user_name=pending["user_name"],
                query=pending["query"],
                location=pending["location"],
                cache_note="Fetched live from Adzuna India (1 API call) and cached locally.",
            )
        st.rerun()

    if col_c.button("Cancel"):
        st.session_state["pending_live_confirm"] = None
        st.rerun()

# -------------------- ERROR & EMPTY-JOB STATES --------------------
if st.session_state["last_error"]:
    err_text = html.escape(st.session_state["last_error"])
    st.markdown(
        f'<div class="jf-state-card jf-state-error">'
        f'<b>Something went wrong</b><br/>{err_text}</div>',
        unsafe_allow_html=True,
    )

if st.session_state["last_empty_message"]:
    empty_text = html.escape(st.session_state["last_empty_message"])
    st.markdown(
        f'<div class="jf-state-card jf-state-empty">'
        f'<b>No matching jobs found</b><br/>{empty_text}</div>',
        unsafe_allow_html=True,
    )

# -------------------- RESULTS --------------------
scored_jobs = st.session_state.get("scored_jobs") or []
if scored_jobs:
    display_jobs = sort_jobs(scored_jobs, sort_by=sort_mode)[:10]

    resume_skills = st.session_state["resume_skills"]
    fresher_count = sum(1 for j in scored_jobs if j["experience_label"] == "Fresher-friendly")
    top_score = max(j["hybrid_score"] for j in scored_jobs)
    removed_dups = max(0, st.session_state["raw_count"] - len(scored_jobs))

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(
        _render_metric_card("Skills Extracted", str(len(resume_skills)), "jf-metric-indigo"),
        unsafe_allow_html=True,
    )
    m2.markdown(
        _render_metric_card(
            "Unique Jobs",
            str(len(scored_jobs)),
            "jf-metric-teal",
            delta=f"{removed_dups} duplicate{'s' if removed_dups != 1 else ''} removed" if removed_dups else "",
        ),
        unsafe_allow_html=True,
    )
    m3.markdown(
        _render_metric_card(
            "Top Hybrid Score",
            f"{top_score:.1f}%",
            _score_tone_class(top_score),
        ),
        unsafe_allow_html=True,
    )
    m4.markdown(
        _render_metric_card(
            "Fresher-friendly",
            str(fresher_count),
            "jf-metric-green" if fresher_count > 0 else "jf-metric-amber",
            delta="0 found in batch" if fresher_count == 0 else "",
        ),
        unsafe_allow_html=True,
    )

    location_label = st.session_state["search_location"] or "All India"
    st.markdown(
        f'<p class="jf-muted" style="margin-top:0.7rem;">'
        f'Query: <b>{html.escape(st.session_state["search_query"])}</b> · '
        f'Location: <b>{html.escape(location_label)}</b> · '
        f'{html.escape(st.session_state["cache_note"])}</p>',
        unsafe_allow_html=True,
    )

    with st.expander(f"Extracted Resume Skills ({len(resume_skills)})", expanded=True):
        st.markdown(_render_chips(resume_skills, "jf-chip-indigo"), unsafe_allow_html=True)

    if st.session_state.get("is_demo_run"):
        st.markdown(
            '<div class="jf-notice">'
            "🧪 <b>Demo Data:</b> These 8 jobs are <b>fictional sample listings</b> created for "
            "Public Demo Mode (0 Adzuna calls, 0 Gemini calls). Scores and proof lines are computed "
            "locally on the uploaded text."
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="jf-notice">'
            "ℹ️ <b>Heads up:</b> Adzuna's standard API returns <b>truncated description snippets</b>, "
            "not full job postings. Missing skills and experience levels marked <b>Unknown</b> "
            "may appear on the full job page."
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown(f"### Top {len(display_jobs)} Matching Jobs")

    for rank, job in enumerate(display_jobs, start=1):
        job_key = job.get("id") or f"rank_{rank}"
        is_demo_job = bool(job.get("is_demo"))
        with st.container(border=True):
            top_left, top_right = st.columns([4.1, 1.35])
            with top_left:
                demo_badge = '<span class="jf-demo-pill">DEMO · FICTIONAL</span>' if is_demo_job else ""
                st.markdown(f"#### {rank}. {job['title']}")
                st.markdown(
                    f"<div><b>{html.escape(job['company'])}</b> · {html.escape(job['location'])}{demo_badge}</div>"
                    f'<div style="margin-top:0.35rem;">'
                    + _render_exp_badge(job["experience_label"], job["experience_display"])
                    + "</div>",
                    unsafe_allow_html=True,
                )
            with top_right:
                st.markdown(
                    _render_score_ring(job["hybrid_score"], job["score_basis"]),
                    unsafe_allow_html=True,
                )
                if is_demo_job:
                    st.caption("Demo listing — no apply link")
                elif job.get("apply_url"):
                    st.link_button("Apply ↗", job["apply_url"], use_container_width=True)

            # Coloured score bars (green high, amber medium, red low)
            bar1, bar2, bar3 = st.columns(3)
            with bar1:
                hybrid_note = "embedding only" if job["score_basis"] == "embedding_only" else ""
                st.markdown(
                    _render_score_bar("Hybrid", job["hybrid_score"], hybrid_note),
                    unsafe_allow_html=True,
                )
            with bar2:
                kw_note = "0 skills listed" if job["keyword_score"] is None else ""
                st.markdown(
                    _render_score_bar("Keyword", job["keyword_score"], kw_note),
                    unsafe_allow_html=True,
                )
            with bar3:
                st.markdown(
                    _render_score_bar("Embedding", job["embedding_score"], "chunked"),
                    unsafe_allow_html=True,
                )

            sk1, sk2 = st.columns(2)
            with sk1:
                st.markdown('<div class="jf-section-label">Matched skills</div>', unsafe_allow_html=True)
                st.markdown(
                    _render_chips(job["matched_skills"], "jf-chip-match", "None matched"),
                    unsafe_allow_html=True,
                )
            with sk2:
                st.markdown('<div class="jf-section-label">Missing skills (from snippet)</div>', unsafe_allow_html=True)
                st.markdown(
                    _render_chips(job["missing_skills"], "jf-chip-miss", "None detected in snippet"),
                    unsafe_allow_html=True,
                )

            if is_demo_job:
                st.markdown('<div class="jf-section-label">Fictional demo job description</div>', unsafe_allow_html=True)
            elif job.get("is_truncated", True):
                st.markdown('<div class="jf-section-label">Snippet preview (truncated by Adzuna API)</div>', unsafe_allow_html=True)
            st.write(job["description"] or "No description snippet provided.")

            proof_lines = job.get("proof_lines") or []
            st.markdown('<div class="jf-section-label">Proof from resume (non-PII lines)</div>', unsafe_allow_html=True)
            if proof_lines:
                proof_html = "".join(
                    f'<div class="jf-proof"><span class="jf-proof-tag">[L{p_idx}]</span>'
                    f'({item["similarity"]:.1f}% match) — {html.escape(item["text"])}</div>'
                    for p_idx, item in enumerate(proof_lines, start=1)
                )
                st.markdown(proof_html, unsafe_allow_html=True)
            else:
                st.caption("No proof found in resume (no non-PII line met the similarity threshold).")

            if st.button("✨ Explain match", key=f"explain_{job_key}"):
                if is_demo_job or demo_mode:
                    st.session_state["explanations"][job_key] = build_demo_explanation(
                        job,
                        proof_lines,
                    )
                else:
                    with st.spinner("Calling Gemini using ONLY the redacted proof lines above..."):
                        st.session_state["explanations"][job_key] = explain_match_with_gemini(
                            job,
                            proof_lines,
                        )

            exp_result = st.session_state["explanations"].get(job_key)
            if exp_result:
                if exp_result["source"] == "gemini":
                    st.success(f"Gemini explanation ({exp_result['model']})")
                elif exp_result["source"] == "demo_mode":
                    st.info("Public Demo Mode — non-LLM preview (0 Gemini calls made)")
                elif exp_result["source"] == "no_proof":
                    st.warning("No proof found in resume (Gemini call skipped)")
                else:
                    st.warning(f"Non-LLM fallback — {exp_result['error']}")

                st.markdown(exp_result["explanation"])

                with st.expander("What was sent to Gemini"):
                    if exp_result["sent_text"]:
                        st.code(exp_result["sent_text"], language="text")
                    elif exp_result["source"] == "demo_mode":
                        st.caption("Nothing was sent to Gemini (Public Demo Mode).")
                    else:
                        st.caption("Nothing was sent to Gemini.")

elif not st.session_state["last_error"] and not st.session_state["last_empty_message"] and pending is None:
    if demo_mode:
        st.markdown(
            '<div class="jf-state-card">'
            '<div style="font-size:1.08rem; font-weight:700; margin-bottom:0.25rem;">Try JobFit AI with fictional sample jobs</div>'
            '<div class="jf-muted">Public Demo Mode uses clearly labelled fictional jobs and makes no API calls. Do not upload a real resume.</div>'
            '<div class="jf-step-grid">'
            '<div class="jf-step"><span class="jf-step-num">1</span><b>Use dummy PDF</b><br/><span class="jf-muted">Click <b>Try with built-in dummy resume</b> or upload a fictional test PDF</span></div>'
            '<div class="jf-step"><span class="jf-step-num">2</span><b>Run Demo Match</b><br/><span class="jf-muted">Hybrid score, missing skills &amp; proof lines (no API calls)</span></div>'
            '<div class="jf-step"><span class="jf-step-num">3</span><b>Explain match</b><br/><span class="jf-muted">Non-LLM preview built locally with no API calls</span></div>'
            "</div></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="jf-state-card">'
            '<div style="font-size:1.08rem; font-weight:700; margin-bottom:0.25rem;">Ready to find your best-fit roles in India</div>'
            '<div class="jf-muted">Quick test: upload <code>sample_data/dummy_resume.pdf</code> to run instantly with cached Adzuna jobs (0 API calls).</div>'
            '<div class="jf-step-grid">'
            '<div class="jf-step"><span class="jf-step-num">1</span><b>Upload PDF</b><br/><span class="jf-muted">Text-based resume in the sidebar</span></div>'
            '<div class="jf-step"><span class="jf-step-num">2</span><b>Find &amp; Match</b><br/><span class="jf-muted">Hybrid score, missing skills &amp; proof lines</span></div>'
            '<div class="jf-step"><span class="jf-step-num">3</span><b>Explain match</b><br/><span class="jf-muted">On-demand Gemini check with PII stripped</span></div>'
            "</div></div>",
            unsafe_allow_html=True,
        )

# -------------------- FOOTER --------------------
if demo_mode:
    st.markdown(
        '<div class="jf-footer">'
        "<b>Public Demo Mode:</b> uses clearly labelled fictional sample jobs and makes no API calls. "
        "Please do not upload a real resume."
        "</div>",
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="jf-footer">'
        'Jobs powered by <a href="https://www.adzuna.in/" target="_blank" rel="noopener">Adzuna</a>. '
        "Job descriptions shown are truncated snippets per Adzuna API terms. "
        "Resume files are processed locally; only redacted proof lines are sent to Gemini when you click <b>Explain match</b>."
        "</div>",
        unsafe_allow_html=True,
    )
