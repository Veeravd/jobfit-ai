"""PII redaction, line-level proof retrieval, and Gemini RAG explanations for JobFit AI."""

from __future__ import annotations

import os
import re
from typing import Any, Callable

import numpy as np
from dotenv import load_dotenv

from matcher import cosine_similarity, get_embedder
from skills import build_skill_pattern, extract_skills, load_skills

DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"
DEFAULT_MIN_PROOF_SIMILARITY = 0.25

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?:\+?91[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?)?\b\d{5}[\s.-]?\d{5}\b"
    r"|(?:\+\d{1,3}[\s.-]?)?\b\d{3}[\s.-]\d{3}[\s.-]\d{4}\b"
    r"|\b[6-9]\d{9}\b"
)
_PIN_CODE_RE = re.compile(r"\b\d{6}\b")
_ADDRESS_WORD_RE = re.compile(
    r"\b(?:address|street|st\.|avenue|ave\.|road|rd\.|nagar|colony|sector|"
    r"flat|apt\.?|apartment|plot|lane|layout|cross|main\s+road|pincode|pin\s*code|"
    r"zip\s*code|near\s+[A-Z]|door\s+no\.?|house\s+no\.?)\b",
    re.IGNORECASE,
)
_CONTACT_LABEL_RE = re.compile(
    r"\b(?:email|e-mail|phone|mobile|mob\.?|tel\.?|contact|whatsapp|linkedin|address)\s*:",
    re.IGNORECASE,
)
_SECTION_HEADER_RE = re.compile(
    r"^(?:summary|professional\s+summary|objective|career\s+objective|profile|"
    r"skills|technical\s+skills|core\s+skills|experience|work\s+experience|"
    r"projects|academic\s+projects|education|certifications|internships?|"
    r"achievements|languages|frameworks\s*&\s*tools|concepts|notes?)\s*:?\s*$",
    re.IGNORECASE,
)
_BULLET_PREFIX_RE = re.compile(r"^[\-\*\u2022\u2023\u25e6\s]+")
_PLACEHOLDER_ONLY_RE = re.compile(r"^(?:\[REDACTED_[A-Z]+\][\s|,;:/\-]*)+$")


def redact_pii(text: str, user_name: str = "") -> str:
    """Mask email, phone numbers, PIN codes, and optional user name inside text."""
    if not text:
        return ""

    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)

    clean_name = user_name.strip()
    if clean_name:
        escaped_name = r"\s+".join(re.escape(part) for part in clean_name.split())
        cleaned = re.sub(
            rf"(?<![A-Za-z0-9_]){escaped_name}(?![A-Za-z0-9_])",
            "[REDACTED_NAME]",
            cleaned,
            flags=re.IGNORECASE,
        )

    cleaned = _PIN_CODE_RE.sub("[REDACTED_PIN]", cleaned)
    return cleaned


def _looks_like_contact_or_address(line: str) -> bool:
    """Return True if a line is primarily contact info or a postal address."""
    if _EMAIL_RE.search(line) or _PHONE_RE.search(line):
        return True
    if _CONTACT_LABEL_RE.search(line):
        return True
    if _PIN_CODE_RE.search(line) and _ADDRESS_WORD_RE.search(line):
        return True
    if re.search(r"^\d{1,5}\s+[A-Za-z]", line) and _ADDRESS_WORD_RE.search(line):
        return True
    return False


def extract_clean_resume_lines(resume_text: str, user_name: str = "") -> list[str]:
    """Extract non-PII, non-header content lines safe for proof display and LLM input."""
    if not resume_text or not resume_text.strip():
        return []

    raw_lines = [" ".join(line.split()) for line in resume_text.splitlines() if line.strip()]
    if not raw_lines:
        return []

    # If the resume has standard section headers, drop everything before the first
    # header because that top block almost always contains name/phone/email/address.
    first_header_idx = next(
        (idx for idx, line in enumerate(raw_lines) if _SECTION_HEADER_RE.match(line)),
        None,
    )
    body_lines = raw_lines[first_header_idx + 1 :] if first_header_idx is not None else raw_lines

    clean_lines: list[str] = []
    seen: set[str] = set()

    for line in body_lines:
        stripped = _BULLET_PREFIX_RE.sub("", line).strip()
        if not stripped:
            continue
        if _SECTION_HEADER_RE.match(stripped):
            continue
        if _looks_like_contact_or_address(stripped):
            continue

        redacted = redact_pii(stripped, user_name=user_name).strip()
        if not redacted or _PLACEHOLDER_ONLY_RE.match(redacted):
            continue
        # Keep short lines (e.g. "Python, SQL" or "SQL") whenever they contain a known skill.
        if (len(redacted) < 12 or len(redacted.split()) < 2) and not extract_skills(redacted):
            continue

        key = redacted.lower()
        if key not in seen:
            seen.add(key)
            clean_lines.append(redacted)

    return clean_lines


def _line_matches_skill(
    line: str,
    skill: str,
    skills_map: dict[str, list[str]],
) -> bool:
    """Return True if line literally contains the skill (or an alias) as a whole word."""
    terms = [skill, *skills_map.get(skill, [])]
    for term in terms:
        if term and term.strip() and build_skill_pattern(term).search(line):
            return True
    return False


def retrieve_proof_lines(
    resume_text: str,
    job: dict[str, Any],
    user_name: str = "",
    top_k: int = 4,
    min_similarity: float = DEFAULT_MIN_PROOF_SIMILARITY,
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Retrieve non-PII proof lines: exact matched-skill lines first, then by similarity."""
    clean_lines = extract_clean_resume_lines(resume_text, user_name=user_name)
    if not clean_lines or top_k <= 0:
        return []

    job_text = f"{job.get('title', '')}. {job.get('description', '')}".strip()
    if not job_text:
        return []

    embed = embed_fn if embed_fn is not None else get_embedder()
    line_vectors = embed(clean_lines)
    job_vector = embed([job_text])[0]

    sim_by_idx: dict[int, float] = {}
    for idx in range(len(clean_lines)):
        sim = max(0.0, min(1.0, cosine_similarity(line_vectors[idx], job_vector)))
        sim_by_idx[idx] = sim

    # Determine matched skills (use precomputed list from score_jobs when available).
    raw_matched = job.get("matched_skills")
    if isinstance(raw_matched, list):
        matched_skills = [str(s) for s in raw_matched if str(s).strip()]
    else:
        resume_skills = {s.lower() for s in extract_skills(resume_text)}
        job_skills = extract_skills(job_text)
        matched_skills = [s for s in job_skills if s.lower() in resume_skills]

    skills_map = load_skills()
    selected_indices: list[int] = []
    selected_set: set[int] = set()

    def _add_idx(idx: int) -> None:
        if idx not in selected_set and len(selected_indices) < top_k:
            selected_set.add(idx)
            selected_indices.append(idx)

    # Precompute which lines literally contain each matched skill (whole word).
    skill_to_line_idxs: dict[str, list[int]] = {}
    for skill in matched_skills:
        hits = [
            idx
            for idx, line in enumerate(clean_lines)
            if _line_matches_skill(line, skill, skills_map)
        ]
        hits.sort(key=lambda i: sim_by_idx[i], reverse=True)
        skill_to_line_idxs[skill] = hits

    # Stage 1a: ensure every matched skill gets at least one literal line first.
    for skill in matched_skills:
        for idx in skill_to_line_idxs[skill]:
            if idx not in selected_set:
                _add_idx(idx)
                break

    # Stage 1b: add any remaining lines that literally contain a matched skill.
    remaining_skill_hits = [
        idx
        for hits in skill_to_line_idxs.values()
        for idx in hits
        if idx not in selected_set
    ]
    remaining_skill_hits.sort(key=lambda i: sim_by_idx[i], reverse=True)
    for idx in remaining_skill_hits:
        _add_idx(idx)

    # Stage 2: fill remaining slots by embedding similarity (>= min_similarity).
    other_idxs = [
        idx
        for idx in range(len(clean_lines))
        if idx not in selected_set and sim_by_idx[idx] >= min_similarity
    ]
    other_idxs.sort(key=lambda i: sim_by_idx[i], reverse=True)
    for idx in other_idxs:
        _add_idx(idx)

    return [
        {"text": clean_lines[idx], "similarity": round(sim_by_idx[idx] * 100.0, 1)}
        for idx in selected_indices
    ]


def build_rag_prompt(
    job: dict[str, Any],
    proof_lines: list[dict[str, Any]],
) -> tuple[str, str]:
    """Build a strictly grounded RAG prompt and return (full_prompt, sent_resume_text)."""
    numbered_lines = [
        f"[L{idx}] {item['text']}"
        for idx, item in enumerate(proof_lines, start=1)
    ]
    sent_resume_text = "\n".join(numbered_lines)

    title = str(job.get("title") or "Untitled role")
    company = str(job.get("company") or "Unknown company")
    description = str(job.get("description") or "")
    matched = job.get("matched_skills") or []
    missing = job.get("missing_skills") or []
    truncated_note = (
        "Note: The job description below is a truncated snippet from Adzuna."
        if job.get("is_truncated", True)
        else ""
    )

    prompt = (
        "You are a careful, honest resume-to-job match assistant.\n"
        "RULES:\n"
        "1. Use ONLY the numbered resume lines provided below. Do NOT invent skills, "
        "projects, tools, or years of experience.\n"
        "2. For every match claim, cite the exact line tag(s) like [L1], [L2].\n"
        "3. If a job requirement has no proof in the provided lines, explicitly say: "
        "'No proof found in resume.'\n"
        "4. Keep the answer concise (4-6 short bullet points max).\n\n"
        f"JOB: {title} at {company}\n"
        f"Matched skills detected: {', '.join(matched) if matched else 'None'}\n"
        f"Missing skills detected: {', '.join(missing) if missing else 'None'}\n"
        f"{truncated_note}\n"
        f"JOB SNIPPET:\n{description}\n\n"
        f"REDACTED RESUME LINES (ONLY SOURCE OF PROOF):\n{sent_resume_text}\n\n"
        "Give a brief, strictly grounded explanation of why this resume fits or does "
        "not fit this job."
    )
    return prompt, sent_resume_text


def _build_extractive_fallback(
    job: dict[str, Any],
    proof_lines: list[dict[str, Any]],
    sent_text: str,
    reason: str,
) -> dict[str, Any]:
    """Return a clearly labeled non-LLM fallback when Gemini cannot be used."""
    matched = job.get("matched_skills") or []
    missing = job.get("missing_skills") or []

    lines = [
        f"Non-LLM fallback ({reason}). Showing retrieved resume proof lines directly:",
    ]
    if matched:
        lines.append(f"- Matched skills: {', '.join(matched)}")
    if missing:
        lines.append(f"- Missing skills (no proof found in snippet match): {', '.join(missing)}")
    for idx, item in enumerate(proof_lines, start=1):
        lines.append(f"- [L{idx}] ({item['similarity']:.1f}%): {item['text']}")

    return {
        "source": "extractive_fallback",
        "model": "",
        "explanation": "\n".join(lines),
        "proof_lines": proof_lines,
        "sent_text": sent_text,
        "error": reason,
    }


def has_gemini_key() -> bool:
    """Return True if a non-placeholder GEMINI_API_KEY is configured."""
    load_dotenv()
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    return bool(api_key) and api_key != "your_gemini_api_key_here"


def build_demo_explanation(
    job: dict[str, Any],
    proof_lines: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return a non-LLM preview explanation for Public Demo Mode (0 Gemini calls)."""
    if not proof_lines:
        return {
            "source": "demo_mode",
            "model": "",
            "explanation": (
                "Public Demo Mode (no Gemini call made): "
                "No proof found in resume for this fictional job listing."
            ),
            "proof_lines": [],
            "sent_text": "",
            "error": "",
        }

    matched = job.get("matched_skills") or []
    missing = job.get("missing_skills") or []
    lines = ["Public Demo Mode (non-LLM preview — 0 Gemini API calls made):"]

    if matched:
        lines.append(f"- Matched skills detected: {', '.join(matched)}")
    if missing:
        lines.append(f"- Missing skills (no proof in matched list): {', '.join(missing)}")
    else:
        lines.append("- Missing skills: None detected in this fictional listing.")

    for idx, item in enumerate(proof_lines, start=1):
        lines.append(f"- [L{idx}] ({item['similarity']:.1f}% match): {item['text']}")

    return {
        "source": "demo_mode",
        "model": "",
        "explanation": "\n".join(lines),
        "proof_lines": proof_lines,
        "sent_text": "",
        "error": "",
    }


def explain_match_with_gemini(
    job: dict[str, Any],
    proof_lines: list[dict[str, Any]],
    model: str = DEFAULT_GEMINI_MODEL,
    client_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Generate an on-demand grounded explanation using Gemini and ONLY redacted proof lines."""
    if not proof_lines:
        return {
            "source": "no_proof",
            "model": "",
            "explanation": "No proof found in resume for this job.",
            "proof_lines": [],
            "sent_text": "",
            "error": "",
        }

    prompt, sent_text = build_rag_prompt(job, proof_lines)

    load_dotenv()
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        return _build_extractive_fallback(
            job,
            proof_lines,
            sent_text,
            reason="GEMINI_API_KEY is missing",
        )

    try:
        if client_factory is not None:
            client = client_factory(api_key)
        else:
            from google import genai

            client = genai.Client(api_key=api_key)

        interaction = client.interactions.create(model=model, input=prompt)
        explanation = (getattr(interaction, "output_text", "") or "").strip()
        if not explanation:
            return _build_extractive_fallback(
                job,
                proof_lines,
                sent_text,
                reason="Gemini returned an empty response",
            )
    except Exception as exc:
        # Never expose raw exception text in case it echoes request details or keys.
        return _build_extractive_fallback(
            job,
            proof_lines,
            sent_text,
            reason=f"Gemini API request failed ({type(exc).__name__})",
        )

    return {
        "source": "gemini",
        "model": model,
        "explanation": explanation,
        "proof_lines": proof_lines,
        "sent_text": sent_text,
        "error": "",
    }
