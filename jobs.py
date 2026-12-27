"""Adzuna job fetcher for JobFit AI (India, country code: 'in').

Uses the official Adzuna Job Search API v1 with local JSON caching so repeated
runs do not waste free-tier API calls. Never logs or exposes API credentials.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
DEFAULT_COUNTRY = "in"
DEFAULT_CACHE_PATH = Path(__file__).resolve().parent / "cache" / "adzuna_cache.json"
DEFAULT_DEMO_JOBS_PATH = Path(__file__).resolve().parent / "sample_data" / "demo_jobs.json"
DEFAULT_TIMEOUT_SECONDS = 15
DEFAULT_CACHE_TTL_SECONDS = 24 * 60 * 60  # 24 hours

# High-signal terms preferred when building an Adzuna query, because Adzuna
# narrows results sharply when too many or overly generic skills are combined.
PRIORITY_QUERY_SKILLS = (
    "Python",
    "Java",
    "JavaScript",
    "TypeScript",
    "SQL",
    "React",
    "Node.js",
    "Django",
    "Flask",
    "FastAPI",
    "Spring Boot",
    "Angular",
    "Machine Learning",
    "Data Analysis",
    "AWS",
    "Azure",
    "Google Cloud",
    "Docker",
    "Kubernetes",
    "C++",
    "C#",
    "Go",
    "PHP",
    "Flutter",
    "Android",
    "iOS",
)


class JobFetchError(Exception):
    """Raised when jobs cannot be fetched safely from Adzuna."""


def load_adzuna_credentials() -> tuple[str, str]:
    """Load ADZUNA_APP_ID and ADZUNA_APP_KEY from environment or local .env."""
    load_dotenv()
    app_id = (os.getenv("ADZUNA_APP_ID") or "").strip()
    app_key = (os.getenv("ADZUNA_APP_KEY") or "").strip()

    if (
        not app_id
        or not app_key
        or app_id == "your_adzuna_app_id_here"
        or app_key == "your_adzuna_app_key_here"
    ):
        raise JobFetchError(
            "Adzuna API credentials are missing. Add ADZUNA_APP_ID and "
            "ADZUNA_APP_KEY to your local .env file."
        )

    return app_id, app_key


def has_adzuna_credentials() -> bool:
    """Return True if non-placeholder Adzuna credentials are configured."""
    try:
        load_adzuna_credentials()
        return True
    except JobFetchError:
        return False


def load_demo_jobs(path: str | Path = DEFAULT_DEMO_JOBS_PATH) -> list[dict[str, Any]]:
    """Load clearly labeled fictional jobs for Public Demo Mode (0 API calls)."""
    demo_path = Path(path)
    if not demo_path.exists():
        raise JobFetchError(f"Demo jobs file not found: {demo_path}")

    try:
        payload = json.loads(demo_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise JobFetchError("Could not load fictional demo jobs file.") from exc

    raw_jobs = payload.get("jobs")
    if not isinstance(raw_jobs, list):
        raise JobFetchError("Invalid demo jobs file format: 'jobs' must be a list.")

    return [
        {**item, "is_demo": True, "source": "Demo (fictional)", "apply_url": ""}
        for item in raw_jobs
        if isinstance(item, dict)
    ]


def build_search_query(
    skills: list[str],
    role: str = "",
    max_skills: int = 2,
) -> str:
    """Build a concise Adzuna 'what' query from optional role and top skills."""
    clean_role = role.strip()
    if clean_role:
        return clean_role

    if not skills or max_skills <= 0:
        return ""

    skill_set = set(skills)
    chosen: list[str] = []

    for preferred in PRIORITY_QUERY_SKILLS:
        if preferred in skill_set and preferred not in chosen:
            chosen.append(preferred)
        if len(chosen) >= max_skills:
            return " ".join(chosen)

    for skill in skills:
        clean_skill = skill.strip()
        if clean_skill and clean_skill not in chosen:
            chosen.append(clean_skill)
        if len(chosen) >= max_skills:
            break

    return " ".join(chosen)


def _make_cache_key(
    country: str,
    query: str,
    location: str,
    page: int,
    results_per_page: int,
) -> str:
    return json.dumps(
        {
            "country": country.strip().lower(),
            "query": query.strip().lower(),
            "location": location.strip().lower(),
            "page": page,
            "results_per_page": results_per_page,
        },
        sort_keys=True,
    )


def _read_cache(
    cache_path: Path,
    cache_key: str,
    ttl_seconds: int | None,
) -> list[dict[str, Any]] | None:
    status = _inspect_cache_entry(cache_path, cache_key, ttl_seconds)
    if status["status"] == "fresh":
        return status["jobs"]
    return None


def _inspect_cache_entry(
    cache_path: Path,
    cache_key: str,
    ttl_seconds: int | None,
) -> dict[str, Any]:
    """Return {'status': 'fresh'|'expired'|'missing', 'jobs': list|None, 'cached_at': float|None}."""
    if not cache_path.exists():
        return {"status": "missing", "jobs": None, "cached_at": None}

    try:
        cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"status": "missing", "jobs": None, "cached_at": None}

    entry = cache_data.get(cache_key)
    if not isinstance(entry, dict):
        return {"status": "missing", "jobs": None, "cached_at": None}

    jobs = entry.get("jobs")
    cached_at = entry.get("cached_at")
    if not isinstance(jobs, list) or not isinstance(cached_at, (int, float)):
        return {"status": "missing", "jobs": None, "cached_at": None}

    if ttl_seconds is not None and (time.time() - cached_at) > ttl_seconds:
        return {"status": "expired", "jobs": jobs, "cached_at": float(cached_at)}

    return {"status": "fresh", "jobs": jobs, "cached_at": float(cached_at)}


def check_cache_status(
    query: str,
    location: str = "",
    country: str = DEFAULT_COUNTRY,
    page: int = 1,
    results_per_page: int = 15,
    cache_path: str | Path = DEFAULT_CACHE_PATH,
    cache_ttl_seconds: int | None = DEFAULT_CACHE_TTL_SECONDS,
) -> dict[str, Any]:
    """Inspect local cache state without making any network or Adzuna API call."""
    clean_query = query.strip()
    if not clean_query:
        return {"status": "missing", "jobs": None, "cached_at": None}

    cache_key = _make_cache_key(country, clean_query, location, page, results_per_page)
    return _inspect_cache_entry(Path(cache_path), cache_key, cache_ttl_seconds)


def _write_cache(cache_path: Path, cache_key: str, jobs: list[dict[str, Any]]) -> None:
    cache_data: dict[str, Any] = {}
    if cache_path.exists():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cache_data = loaded
        except (OSError, json.JSONDecodeError):
            cache_data = {}

    cache_data[cache_key] = {
        "cached_at": time.time(),
        "jobs": jobs,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache_data, indent=2, ensure_ascii=False), encoding="utf-8")


def normalize_job(raw_job: dict[str, Any]) -> dict[str, Any]:
    """Convert one Adzuna API result object into a clean JobFit AI dict."""
    title = " ".join(str(raw_job.get("title") or "Untitled role").split())
    description = " ".join(str(raw_job.get("description") or "").split())

    company_obj = raw_job.get("company")
    company = (
        str(company_obj.get("display_name") or "Unknown company").strip()
        if isinstance(company_obj, dict)
        else "Unknown company"
    )

    location_obj = raw_job.get("location")
    location = (
        str(location_obj.get("display_name") or "India").strip()
        if isinstance(location_obj, dict)
        else "India"
    )

    apply_url = str(raw_job.get("redirect_url") or "").strip()

    # Per Adzuna API docs, search responses only return a description snippet
    # (full descriptions require a paid commercial licence).
    is_truncated = True

    return {
        "id": str(raw_job.get("id") or ""),
        "title": title,
        "company": company,
        "location": location,
        "description": description,
        "apply_url": apply_url,
        "salary_min": raw_job.get("salary_min"),
        "salary_max": raw_job.get("salary_max"),
        "created": str(raw_job.get("created") or ""),
        "source": "Adzuna",
        "is_truncated": is_truncated,
    }


def fetch_jobs(
    query: str,
    location: str = "",
    country: str = DEFAULT_COUNTRY,
    page: int = 1,
    results_per_page: int = 15,
    use_cache: bool = True,
    cache_path: str | Path = DEFAULT_CACHE_PATH,
    cache_ttl_seconds: int | None = DEFAULT_CACHE_TTL_SECONDS,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """Fetch India jobs from Adzuna API v1, using a local JSON cache first.

    Returns an empty list when Adzuna finds zero matching jobs.
    Raises JobFetchError on missing credentials, network issues, or API errors.
    """
    clean_query = query.strip()
    if not clean_query:
        raise JobFetchError("Search query is empty. Add skills or enter a job role.")

    cache_file = Path(cache_path)
    cache_key = _make_cache_key(country, clean_query, location, page, results_per_page)

    if use_cache:
        cached = _read_cache(cache_file, cache_key, cache_ttl_seconds)
        if cached is not None:
            return cached

    app_id, app_key = load_adzuna_credentials()
    url = f"{ADZUNA_BASE_URL}/{country.strip().lower()}/search/{page}"

    params: dict[str, Any] = {
        "app_id": app_id,
        "app_key": app_key,
        "what": clean_query,
        "results_per_page": results_per_page,
        "content-type": "application/json",
    }
    clean_location = location.strip()
    if clean_location:
        params["where"] = clean_location

    try:
        response = requests.get(url, params=params, timeout=timeout)
    except requests.Timeout as exc:
        raise JobFetchError(
            "Adzuna API request timed out. Please try again in a moment."
        ) from exc
    except requests.RequestException as exc:
        # Do NOT include str(exc) because request URLs can contain API keys.
        raise JobFetchError(
            "Could not connect to the Adzuna API. Check your internet connection."
        ) from exc

    if response.status_code in (401, 403):
        raise JobFetchError(
            "Adzuna API rejected the credentials (HTTP "
            f"{response.status_code}). Check ADZUNA_APP_ID and ADZUNA_APP_KEY in .env."
        )
    if response.status_code == 429:
        raise JobFetchError(
            "Adzuna API rate limit or free-tier quota reached (HTTP 429). "
            "Please wait or reuse cached results."
        )
    if response.status_code >= 500:
        raise JobFetchError(
            f"Adzuna API is temporarily unavailable (HTTP {response.status_code})."
        )
    if response.status_code != 200:
        raise JobFetchError(
            f"Adzuna API request failed (HTTP {response.status_code})."
        )

    try:
        payload = response.json()
    except ValueError as exc:
        raise JobFetchError("Adzuna API returned invalid JSON.") from exc

    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        raise JobFetchError("Adzuna API response format was unexpected.")

    jobs = [normalize_job(item) for item in raw_results if isinstance(item, dict)]

    if use_cache:
        _write_cache(cache_file, cache_key, jobs)

    return jobs


def main() -> None:
    """Simple CLI check: python jobs.py "Python SQL" [city]"""
    if len(sys.argv) < 2:
        print('Usage: python jobs.py "<query>" [location]')
        sys.exit(1)

    query = sys.argv[1]
    location = sys.argv[2] if len(sys.argv) >= 3 else ""

    try:
        jobs = fetch_jobs(query=query, location=location, results_per_page=15)
    except JobFetchError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

    if not jobs:
        print(f"No jobs found for '{query}'.")
        return

    print(f"=== FOUND {len(jobs)} JOBS (Adzuna IN) ===")
    for idx, job in enumerate(jobs[:5], start=1):
        print(f"\n{idx}. {job['title']}")
        print(f"   Company : {job['company']}")
        print(f"   Location: {job['location']}")
        print(f"   Snippet : {job['description'][:180]}...")
        print(f"   Apply   : {job['apply_url']}")


if __name__ == "__main__":
    main()
