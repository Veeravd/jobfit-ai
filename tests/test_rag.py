"""Unit tests for Phase 5 PII redaction, proof retrieval, and mocked Gemini RAG."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

import rag

DUMMY_RESUME = """Aarav Demo
42 Sample Avenue, Anna Nagar, Chennai 600040
Email: aarav.demo@example.com | Phone: +91 90000 00000
SUMMARY
Junior Python developer interested in backend APIs and data projects.
SKILLS
Languages: Python, SQL
Frameworks & Tools: FastAPI, Streamlit, Pandas, Git, Docker, PostgreSQL
PROJECTS
- Built REST API endpoints in Python and FastAPI for expenses.
- Wrote SQL queries for weekly spending reports.
- Containerized backend with Docker and tracked code in Git.
"""


def _fake_embed(texts: list[str]) -> np.ndarray:
    vecs = []
    for text in texts:
        low = text.lower()
        vecs.append(
            [
                1.0 if "python" in low or "fastapi" in low else 0.0,
                1.0 if "sql" in low or "postgres" in low else 0.0,
                1.0 if "java" in low or "kubernetes" in low else 0.0,
            ]
        )
    return np.asarray(vecs, dtype=np.float32)


def test_redact_pii_masks_email_phone_pin_and_name():
    raw = "Aarav Demo can be reached at aarav.demo@example.com or +91 90000 00000 in 600040."
    redacted = rag.redact_pii(raw, user_name="Aarav Demo")
    assert "Aarav Demo" not in redacted
    assert "aarav.demo@example.com" not in redacted
    assert "90000" not in redacted
    assert "600040" not in redacted
    assert "[REDACTED_NAME]" in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "[REDACTED_PIN]" in redacted


def test_extract_clean_resume_lines_removes_header_pii_and_section_titles():
    lines = rag.extract_clean_resume_lines(DUMMY_RESUME, user_name="Aarav Demo")
    joined = "\n".join(lines)

    assert "Aarav Demo" not in joined
    assert "Sample Avenue" not in joined
    assert "600040" not in joined
    assert "aarav.demo@example.com" not in joined
    assert "90000" not in joined
    assert "SUMMARY" not in lines
    assert "SKILLS" not in lines
    assert "PROJECTS" not in lines

    assert any("FastAPI" in line for line in lines)
    assert any("SQL queries" in line for line in lines)


def test_extract_clean_resume_lines_handles_text_without_headers():
    no_header = (
        "Email: secret@example.com\n"
        "Phone: 9876543210\n"
        "Built Python REST APIs with FastAPI and SQL."
    )
    lines = rag.extract_clean_resume_lines(no_header)
    assert lines == ["Built Python REST APIs with FastAPI and SQL."]


def test_retrieve_proof_lines_returns_best_lines_and_handles_no_proof():
    job_match = {"title": "Python SQL Developer", "description": "Need Python and SQL."}
    proof = rag.retrieve_proof_lines(
        DUMMY_RESUME, job_match, user_name="Aarav Demo", top_k=3, embed_fn=_fake_embed
    )
    assert len(proof) >= 1
    assert all("Aarav" not in p["text"] for p in proof)
    assert all("example.com" not in p["text"] for p in proof)

    unrelated_job = {"title": "Java Kubernetes Architect", "description": "Java and Kubernetes."}
    no_proof = rag.retrieve_proof_lines(
        DUMMY_RESUME, unrelated_job, user_name="Aarav Demo", top_k=3, embed_fn=_fake_embed
    )
    assert no_proof == []


def test_explain_match_with_no_proof_skips_llm_call():
    factory = MagicMock()
    result = rag.explain_match_with_gemini(
        {"title": "Java Role", "description": "Java only"},
        proof_lines=[],
        client_factory=factory,
    )
    assert result["source"] == "no_proof"
    assert "No proof found" in result["explanation"]
    assert factory.call_count == 0


def test_explain_match_missing_key_uses_extractive_fallback(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    proof = [{"text": "Built REST API endpoints in Python.", "similarity": 88.5}]
    job = {"title": "Python Dev", "matched_skills": ["Python"], "missing_skills": ["Docker"]}

    with patch("rag.load_dotenv"):
        result = rag.explain_match_with_gemini(job, proof)

    assert result["source"] == "extractive_fallback"
    assert "Non-LLM fallback" in result["explanation"]
    assert "GEMINI_API_KEY is missing" in result["error"]
    assert "[L1]" in result["sent_text"]


def test_explain_match_gemini_success_sends_only_redacted_lines(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake_gemini_key")
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text="- Matches Python via [L1].\n- No proof found in resume for Docker."
    )

    proof = rag.retrieve_proof_lines(
        DUMMY_RESUME,
        {"title": "Python Developer", "description": "Python and Docker"},
        user_name="Aarav Demo",
        top_k=2,
        embed_fn=_fake_embed,
    )
    job = {
        "title": "Python Developer",
        "company": "Demo Corp",
        "description": "Python and Docker",
        "matched_skills": ["Python"],
        "missing_skills": ["Docker"],
        "is_truncated": True,
    }

    result = rag.explain_match_with_gemini(
        job,
        proof,
        client_factory=lambda key: mock_client,
    )
    assert result["source"] == "gemini"
    assert "[L1]" in result["explanation"]
    assert "Aarav Demo" not in result["sent_text"]
    assert "aarav.demo@example.com" not in result["sent_text"]
    assert "90000" not in result["sent_text"]
    assert "600040" not in result["sent_text"]
    assert mock_client.interactions.create.call_count == 1


def test_explain_match_api_failure_falls_back_without_leaking_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "ultra_secret_gemini_key")
    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = RuntimeError(
        "network error with key=ultra_secret_gemini_key"
    )
    proof = [{"text": "Wrote SQL queries for reports.", "similarity": 80.0}]
    job = {"title": "SQL Analyst", "matched_skills": ["SQL"], "missing_skills": []}

    result = rag.explain_match_with_gemini(
        job,
        proof,
        client_factory=lambda key: mock_client,
    )
    assert result["source"] == "extractive_fallback"
    assert "RuntimeError" in result["error"]
    assert "ultra_secret_gemini_key" not in result["explanation"]
    assert "ultra_secret_gemini_key" not in result["error"]


EXACT_DUMMY_RESUME_TEST_TEXT = """Test Candidate
test.candidate@example.com | +91 00000 00000 | Sample City
Summary
Fresher looking for an entry-level developer role.
Skills
Python, SQL
Projects
Built a student marks report tool using Python.
Wrote SQL queries to filter and summarise sales records.
Education
B.Tech, Sample College, 2022 - 2026
Note
This is a fictional resume for software testing only.
"""


def test_dummy_resume_test_keeps_both_python_lines_and_sql_line():
    clean_lines = rag.extract_clean_resume_lines(
        EXACT_DUMMY_RESUME_TEST_TEXT,
        user_name="Test Candidate",
    )
    assert "Python, SQL" in clean_lines
    assert "Built a student marks report tool using Python." in clean_lines
    assert "Wrote SQL queries to filter and summarise sales records." in clean_lines
    assert "Note" not in clean_lines
    assert "Test Candidate" not in "\n".join(clean_lines)
    assert "test.candidate@example.com" not in "\n".join(clean_lines)

    # Even if embeddings gave the fictional note higher similarity and Python lines 0.0,
    # exact matched-skill lines must come FIRST.
    def biased_embed(texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            low = t.lower()
            if "fictional" in low or "python sql developer" in low:
                vecs.append([1.0, 0.0])
            else:
                vecs.append([0.0, 1.0])
        return np.asarray(vecs, dtype=np.float32)

    job = {
        "title": "Python SQL Developer",
        "description": "Need Python and SQL experience.",
        "matched_skills": ["Python", "SQL"],
    }
    proof = rag.retrieve_proof_lines(
        EXACT_DUMMY_RESUME_TEST_TEXT,
        job,
        user_name="Test Candidate",
        top_k=4,
        embed_fn=biased_embed,
    )
    texts = [item["text"] for item in proof]
    assert "Python, SQL" in texts
    assert "Built a student marks report tool using Python." in texts
    assert "Wrote SQL queries to filter and summarise sales records." in texts
    # All 3 exact matched-skill lines must appear before the embedding fill line.
    assert texts[:3].count("This is a fictional resume for software testing only.") == 0
    assert texts[-1] == "This is a fictional resume for software testing only."

