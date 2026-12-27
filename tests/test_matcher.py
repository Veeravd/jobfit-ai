"""Unit tests for Phase 4 scoring, chunking, and experience detection."""

from __future__ import annotations

import numpy as np
import pytest

import matcher


def _fake_embed(texts: list[str]) -> np.ndarray:
    """Fast deterministic 3D bag-of-topics embedder for unit tests."""
    vectors = []
    for text in texts:
        low = text.lower()
        vectors.append(
            [
                1.0 if ("python" in low or "fastapi" in low) else 0.0,
                1.0 if ("sql" in low or "postgres" in low) else 0.0,
                1.0 if ("java" in low or "spring" in low) else 0.0,
            ]
        )
    return np.asarray(vectors, dtype=np.float32)


def test_chunk_resume_text_splits_long_text_with_overlap():
    lines = [f"Line {i} python sql docker fastapi project work" for i in range(1, 20)]
    long_resume = "\n".join(lines)

    chunks = matcher.chunk_resume_text(long_resume, max_words=25, overlap_words=8)
    assert len(chunks) > 2
    assert all(len(c.split()) <= 25 for c in chunks)
    # Last line must not be lost/truncated.
    assert "Line 19" in chunks[-1]
    # Adjacent chunks should share at least one overlapping line.
    assert any(line in chunks[1] for line in chunks[0].splitlines())


def test_chunk_resume_text_splits_single_giant_line():
    giant_line = " ".join(f"word{i}" for i in range(150))
    chunks = matcher.chunk_resume_text(giant_line, max_words=50, overlap_words=10)
    assert len(chunks) >= 3
    assert "word0" in chunks[0]
    assert "word149" in chunks[-1]


def test_chunk_resume_text_empty_returns_empty_list():
    assert matcher.chunk_resume_text("") == []
    assert matcher.chunk_resume_text("   \n  ") == []


def test_cosine_similarity_handles_normal_and_zero_vectors():
    assert pytest.approx(matcher.cosine_similarity(np.array([1, 0]), np.array([1, 0]))) == 1.0
    assert pytest.approx(matcher.cosine_similarity(np.array([1, 0]), np.array([0, 1]))) == 0.0
    assert matcher.cosine_similarity(np.array([0, 0]), np.array([1, 0])) == 0.0


def test_compute_keyword_score_normal_and_zero_skills():
    score, matched, missing = matcher.compute_keyword_score(
        ["Python", "SQL"], ["Python", "SQL", "Docker", "AWS"]
    )
    assert score == 50.0
    assert matched == ["Python", "SQL"]
    assert missing == ["AWS", "Docker"]

    empty_score, empty_matched, empty_missing = matcher.compute_keyword_score(["Python"], [])
    assert empty_score is None
    assert empty_matched == []
    assert empty_missing == []


def test_detect_experience_parses_real_adzuna_formats():
    exp1 = matcher.detect_experience(
        "Python Developer", "Experience: 6 Years Location: Bangalore Notice Period: 15 Days"
    )
    assert exp1["label"] == "Experienced"
    assert exp1["min_years"] == 6
    assert exp1["max_years"] is None
    assert exp1["display"] == "6 years"

    exp2 = matcher.detect_experience(
        "Data Engineer - CHN", "Description Location: 6- 9 Years Experience: Chennai"
    )
    assert exp2["label"] == "Experienced"
    assert exp2["min_years"] == 6
    assert exp2["max_years"] == 9
    assert exp2["display"] == "6-9 years"

    exp3 = matcher.detect_experience(
        "Software Engineer - BLR", "Experience: 3 - 5 Years Must have Python"
    )
    assert exp3["label"] == "Experienced"
    assert exp3["min_years"] == 3
    assert exp3["max_years"] == 5


def test_detect_experience_fresher_and_unknown_never_guesses():
    f1 = matcher.detect_experience("Junior Developer", "0-2 years of experience in Python.")
    assert f1["label"] == "Fresher-friendly"
    assert f1["min_years"] == 0
    assert f1["max_years"] == 2

    f2 = matcher.detect_experience("Python Intern", "Looking for a motivated software intern.")
    assert f2["label"] == "Fresher-friendly"
    assert f2["min_years"] is None
    assert f2["max_years"] is None

    # Notice period days & company age must NOT be guessed as required experience years.
    u1 = matcher.detect_experience(
        "Python Developer", "Serving clients for 20 years. Notice Period: 15 Days. 2022-2026."
    )
    assert u1["label"] == "Unknown"
    assert u1["min_years"] is None
    assert u1["max_years"] is None

    # Senior title without explicit years should be Experienced with years=None (never guessed!).
    s1 = matcher.detect_experience("Senior Python Engineer", "Great company culture.")
    assert s1["label"] == "Experienced"
    assert s1["min_years"] is None
    assert s1["max_years"] is None
    assert "not stated" in s1["display"]


def test_score_jobs_hybrid_zero_skills_and_sort_modes():
    resume_text = "Built FastAPI backend in Python.\nWrote SQL queries on PostgreSQL."
    resume_skills = ["FastAPI", "PostgreSQL", "Python", "SQL"]
    jobs_list = [
        {
            "id": "1",
            "title": "Python Backend Developer",
            "description": "Experience: 4 Years. Must know Python, SQL, Docker.",
        },
        {
            "id": "2",
            "title": "Software Engineering Intern",
            "description": "Freshers welcome. We build cool tools.",
        },
        {
            "id": "3",
            "title": "Java Spring Boot Engineer",
            "description": "Experience: 2-4 years. Required: Java, Spring Boot.",
        },
    ]

    scored_hybrid = matcher.score_jobs(
        resume_text, resume_skills, jobs_list, sort_by="hybrid", embed_fn=_fake_embed
    )
    assert scored_hybrid[0]["id"] == "1"
    assert scored_hybrid[0]["keyword_score"] == 66.7
    assert scored_hybrid[0]["missing_skills"] == ["Docker"]
    assert scored_hybrid[0]["score_basis"] == "hybrid"
    assert len(scored_hybrid[0]["proof_chunks"]) >= 1

    # Job 2 has 0 listed skills in title+snippet -> embedding_only, no crash/fake keyword score.
    job2 = next(j for j in scored_hybrid if j["id"] == "2")
    assert job2["keyword_score"] is None
    assert job2["score_basis"] == "embedding_only"

    # fresher_first puts Fresher-friendly job (#2) ahead of Experienced jobs (#1, #3).
    fresher_sorted = matcher.sort_jobs(scored_hybrid, sort_by="fresher_first")
    assert fresher_sorted[0]["id"] == "2"
    assert fresher_sorted[0]["experience_label"] == "Fresher-friendly"

    # keyword sort places keyword_score=None job last.
    keyword_sorted = matcher.sort_jobs(scored_hybrid, sort_by="keyword")
    assert keyword_sorted[-1]["id"] == "2"


def test_sort_jobs_invalid_mode_raises():
    with pytest.raises(ValueError, match="Unknown sort_by"):
        matcher.sort_jobs([], sort_by="magic")


def test_deduplicate_jobs_removes_reposts_but_keeps_distinct_roles():
    raw_jobs = [
        {
            "id": "101",
            "title": "Python with SQL",
            "company": "VY SYSTEMS",
            "location": "Bangalore",
            "description": "WE ARE HIRING Python Developer Experience 6 Years Bangalore.",
            "apply_url": "https://www.adzuna.in/details/101?utm_source=abc",
        },
        {
            "id": "101",  # duplicate ID
            "title": "Python with SQL (copy)",
            "company": "VY SYSTEMS",
            "location": "Bangalore",
            "description": "Different snippet text.",
            "apply_url": "https://www.adzuna.in/details/999",
        },
        {
            "id": "102",  # duplicate URL ignoring tracking query params
            "title": "Another title",
            "company": "Other Co",
            "location": "Chennai",
            "description": "Different desc.",
            "apply_url": "https://www.adzuna.in/details/101?utm_source=xyz",
        },
        {
            "id": "103",  # duplicate (title, company, location)
            "title": "Python with SQL",
            "company": "VY SYSTEMS",
            "location": "Bangalore",
            "description": "Slightly reworded snippet for the same reposted job.",
            "apply_url": "https://www.adzuna.in/details/103",
        },
        {
            "id": "104",  # same company intro boilerplate, DIFFERENT title -> MUST KEEP
            "title": "Analytics Engineer III",
            "company": "Bristol Myers Squibb",
            "location": "Hyderabad",
            "description": "BMS Hyderabad is an integrated global hub working on data.",
            "apply_url": "https://www.adzuna.in/details/104",
        },
        {
            "id": "105",  # same company, DIFFERENT title -> MUST KEEP
            "title": "Data Scientist III",
            "company": "Bristol Myers Squibb",
            "location": "Hyderabad",
            "description": "BMS Hyderabad is an integrated global hub working on science.",
            "apply_url": "https://www.adzuna.in/details/105",
        },
    ]

    deduped = matcher.deduplicate_jobs(raw_jobs)
    assert [j["id"] for j in deduped] == ["101", "104", "105"]

