"""Unit tests for Adzuna job fetching (Phase 3) — 100% mocked, 0 live API calls."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import requests

import jobs


def _mock_response(status_code: int = 200, json_data=None, json_error: Exception | None = None):
    resp = MagicMock()
    resp.status_code = status_code
    if json_error is not None:
        resp.json.side_effect = json_error
    else:
        resp.json.return_value = json_data
    return resp


SAMPLE_PAYLOAD = {
    "results": [
        {
            "id": "101",
            "title": "Python  Backend   Developer",
            "company": {"display_name": "Acme Tech India"},
            "location": {"display_name": "Bengaluru, Karnataka"},
            "description": "Build APIs using Python, FastAPI, and SQL...",
            "redirect_url": "https://www.adzuna.in/details/101",
            "salary_min": 600000,
            "salary_max": 900000,
            "created": "2026-12-20T10:00:00Z",
        }
    ]
}


def test_build_search_query_prioritizes_core_skills():
    extracted = ["Data Cleaning", "Docker", "FastAPI", "Git", "Python", "SQL"]
    assert jobs.build_search_query(extracted, max_skills=2) == "Python SQL"


def test_build_search_query_prefers_manual_role():
    extracted = ["Python", "SQL"]
    assert jobs.build_search_query(extracted, role=" Data Analyst ") == "Data Analyst"


def test_build_search_query_falls_back_when_no_priority_skills():
    extracted = ["Streamlit", "Pandas", "Testing"]
    assert jobs.build_search_query(extracted, max_skills=2) == "Streamlit Pandas"


def test_fetch_jobs_success_and_caches_locally(tmp_path, monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "fake_id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "fake_key")
    cache_file = tmp_path / "adzuna_cache.json"

    with patch("jobs.requests.get", return_value=_mock_response(200, SAMPLE_PAYLOAD)) as mock_get:
        first = jobs.fetch_jobs("Python SQL", location="Bengaluru", cache_path=cache_file)
        second = jobs.fetch_jobs("Python SQL", location="Bengaluru", cache_path=cache_file)

    assert mock_get.call_count == 1
    assert first == second
    assert len(first) == 1
    assert first[0]["title"] == "Python Backend Developer"
    assert first[0]["company"] == "Acme Tech India"
    assert first[0]["location"] == "Bengaluru, Karnataka"
    assert first[0]["apply_url"] == "https://www.adzuna.in/details/101"
    assert first[0]["source"] == "Adzuna"
    assert first[0]["is_truncated"] is True


def test_fetch_jobs_uses_india_country_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "fake_id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "fake_key")
    cache_file = tmp_path / "adzuna_cache.json"

    with patch("jobs.requests.get", return_value=_mock_response(200, {"results": []})) as mock_get:
        result = jobs.fetch_jobs("Python", cache_path=cache_file)

    assert result == []
    called_url = mock_get.call_args.args[0]
    assert called_url == "https://api.adzuna.com/v1/api/jobs/in/search/1"


def test_fetch_jobs_empty_query_raises(tmp_path):
    with pytest.raises(jobs.JobFetchError, match="empty"):
        jobs.fetch_jobs("   ", cache_path=tmp_path / "cache.json")


def test_fetch_jobs_missing_credentials_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)

    with patch("jobs.load_dotenv"):
        with pytest.raises(jobs.JobFetchError, match="credentials are missing"):
            jobs.fetch_jobs("Python", cache_path=tmp_path / "cache.json", use_cache=False)


def test_fetch_jobs_auth_error_does_not_leak_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "super_secret_id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "super_secret_key")

    with patch("jobs.requests.get", return_value=_mock_response(401, {})):
        with pytest.raises(jobs.JobFetchError) as exc_info:
            jobs.fetch_jobs("Python", cache_path=tmp_path / "cache.json", use_cache=False)

    msg = str(exc_info.value)
    assert "401" in msg
    assert "super_secret_id" not in msg
    assert "super_secret_key" not in msg


def test_fetch_jobs_rate_limit_429(tmp_path, monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "fake_id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "fake_key")

    with patch("jobs.requests.get", return_value=_mock_response(429, {})):
        with pytest.raises(jobs.JobFetchError, match="429"):
            jobs.fetch_jobs("Python", cache_path=tmp_path / "cache.json", use_cache=False)


def test_fetch_jobs_server_error_500(tmp_path, monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "fake_id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "fake_key")

    with patch("jobs.requests.get", return_value=_mock_response(503, {})):
        with pytest.raises(jobs.JobFetchError, match="503"):
            jobs.fetch_jobs("Python", cache_path=tmp_path / "cache.json", use_cache=False)


def test_fetch_jobs_timeout_and_connection_error(tmp_path, monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "fake_id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "fake_key")

    with patch("jobs.requests.get", side_effect=requests.Timeout("timeout")):
        with pytest.raises(jobs.JobFetchError, match="timed out"):
            jobs.fetch_jobs("Python", cache_path=tmp_path / "cache.json", use_cache=False)

    secret_err = requests.ConnectionError("https://api.adzuna.com?app_key=my_real_secret")
    with patch("jobs.requests.get", side_effect=secret_err):
        with pytest.raises(jobs.JobFetchError) as exc_info:
            jobs.fetch_jobs("Python", cache_path=tmp_path / "cache.json", use_cache=False)
    assert "my_real_secret" not in str(exc_info.value)


def test_fetch_jobs_invalid_json_and_bad_format(tmp_path, monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "fake_id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "fake_key")

    with patch("jobs.requests.get", return_value=_mock_response(200, json_error=ValueError("bad"))):
        with pytest.raises(jobs.JobFetchError, match="invalid JSON"):
            jobs.fetch_jobs("Python", cache_path=tmp_path / "cache.json", use_cache=False)

    with patch("jobs.requests.get", return_value=_mock_response(200, json_data={"wrong": []})):
        with pytest.raises(jobs.JobFetchError, match="unexpected"):
            jobs.fetch_jobs("Python", cache_path=tmp_path / "cache.json", use_cache=False)


def test_normalize_job_handles_missing_optional_fields():
    job = jobs.normalize_job({"id": "99", "title": "Intern"})
    assert job["company"] == "Unknown company"
    assert job["location"] == "India"
    assert job["description"] == ""
    assert job["apply_url"] == ""
    assert job["is_truncated"] is True


def test_check_cache_status_missing_fresh_and_expired(tmp_path, monkeypatch):
    cache_file = tmp_path / "adzuna_cache.json"
    assert jobs.check_cache_status("Python SQL", cache_path=cache_file)["status"] == "missing"

    monkeypatch.setenv("ADZUNA_APP_ID", "fake_id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "fake_key")
    with patch("jobs.requests.get", return_value=_mock_response(200, SAMPLE_PAYLOAD)):
        jobs.fetch_jobs("Python SQL", cache_path=cache_file)

    fresh = jobs.check_cache_status("Python SQL", cache_path=cache_file, cache_ttl_seconds=3600)
    assert fresh["status"] == "fresh"
    assert len(fresh["jobs"]) == 1

    # Negative TTL simulates an expired entry without sleeping.
    expired = jobs.check_cache_status("Python SQL", cache_path=cache_file, cache_ttl_seconds=-1)
    assert expired["status"] == "expired"
    assert len(expired["jobs"]) == 1
