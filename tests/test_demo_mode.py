"""Unit tests for Public Demo Mode and API-key detection (0 live API calls)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np

import jobs
import matcher
import rag
from reader import extract_text_from_pdf
from skills import extract_skills

DUMMY_RESUME = Path(__file__).resolve().parent.parent / "sample_data" / "dummy_resume.pdf"


def _fake_embed(texts: list[str]) -> np.ndarray:
    vecs = []
    for t in texts:
        low = t.lower()
        vecs.append(
            [
                1.0 if ("python" in low or "fastapi" in low) else 0.0,
                1.0 if ("sql" in low or "postgres" in low) else 0.0,
                1.0 if ("react" in low or "java" in low) else 0.0,
            ]
        )
    return np.asarray(vecs, dtype=np.float32)


def test_load_demo_jobs_are_clearly_fictional_and_cover_all_levels():
    demo_jobs = jobs.load_demo_jobs()
    assert len(demo_jobs) == 8

    labels = set()
    for item in demo_jobs:
        assert item["is_demo"] is True
        assert item["source"] == "Demo (fictional)"
        assert item["apply_url"] == ""
        assert "DEMO" in item["title"]
        assert "Fictional" in item["company"]
        assert "fictional" in item["description"].lower()
        labels.add(matcher.detect_experience(item["title"], item["description"])["label"])

    assert labels == {"Fresher-friendly", "Experienced", "Unknown"}


def test_has_credentials_helpers_handle_missing_placeholders_and_real(monkeypatch):
    with patch("jobs.load_dotenv"), patch("rag.load_dotenv"):
        monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
        monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        assert jobs.has_adzuna_credentials() is False
        assert rag.has_gemini_key() is False

        monkeypatch.setenv("ADZUNA_APP_ID", "your_adzuna_app_id_here")
        monkeypatch.setenv("ADZUNA_APP_KEY", "your_adzuna_app_key_here")
        monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
        assert jobs.has_adzuna_credentials() is False
        assert rag.has_gemini_key() is False

        monkeypatch.setenv("ADZUNA_APP_ID", "demo_id_val")
        monkeypatch.setenv("ADZUNA_APP_KEY", "demo_key_val")
        monkeypatch.setenv("GEMINI_API_KEY", "demo_gemini_val")
        assert jobs.has_adzuna_credentials() is True
        assert rag.has_gemini_key() is True


def test_demo_mode_pipeline_makes_zero_network_or_gemini_calls():
    resume_text = extract_text_from_pdf(DUMMY_RESUME)
    resume_skills = extract_skills(resume_text)

    with patch("jobs.requests.get") as mock_get:
        demo_jobs = jobs.load_demo_jobs()
        scored = matcher.score_jobs(
            resume_text,
            resume_skills,
            demo_jobs,
            sort_by="hybrid",
            embed_fn=_fake_embed,
        )
        top_job = scored[0]
        proof = rag.retrieve_proof_lines(
            resume_text,
            top_job,
            user_name="Aarav Demo",
            top_k=4,
            embed_fn=_fake_embed,
        )
        explanation = rag.build_demo_explanation(top_job, proof)

    assert mock_get.call_count == 0
    assert explanation["source"] == "demo_mode"
    assert explanation["sent_text"] == ""
    assert "0 Gemini API calls" in explanation["explanation"]
    assert "[L1]" in explanation["explanation"]


def test_demo_explanation_handles_no_proof():
    result = rag.build_demo_explanation({"title": "Demo Job"}, proof_lines=[])
    assert result["source"] == "demo_mode"
    assert "No proof found in resume" in result["explanation"]
    assert result["sent_text"] == ""
