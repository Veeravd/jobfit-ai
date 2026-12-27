"""Job-resume matching, chunked embeddings, and experience detection for JobFit AI."""

from __future__ import annotations

import re
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

import numpy as np

from skills import extract_skills

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MAX_WORDS = 60
DEFAULT_OVERLAP_WORDS = 15

_MODEL_CACHE: Any = None

# Experience detection regexes (require explicit year words so dates/notice days are ignored).
_YEARS_RANGE_RE = re.compile(
    r"\b(\d{1,2})\s*(?:-|–|—|to)\s*(\d{1,2})\s*(?:\+\s*)?(?:years?|yrs?)\b",
    re.IGNORECASE,
)
_YEARS_SINGLE_RE = re.compile(
    r"\b(\d{1,2})\s*(\+)?\s*(?:years?|yrs?)\b",
    re.IGNORECASE,
)
_EXPERIENCE_CONTEXT_RE = re.compile(
    r"\b(?:exp|experience|experienced|minimum|min|required|require|hands[\s-]on)\b",
    re.IGNORECASE,
)
_FRESHER_KEYWORD_RE = re.compile(
    r"\b(?:freshers?|entry[\s-]level|new\s+grad(?:uate)?|graduate\s+trainee|"
    r"trainee|intern(?:ship)?|no\s+experience|zero\s+experience|"
    r"less\s+than\s+1\s+year)\b",
    re.IGNORECASE,
)
_SENIOR_TITLE_RE = re.compile(
    r"\b(?:senior|sr\.?|staff|principal|lead|architect|manager|head\s+of|iii|iv)\b",
    re.IGNORECASE,
)

EXPERIENCE_SORT_ORDER = {
    "Fresher-friendly": 0,
    "Unknown": 1,
    "Experienced": 2,
}


def get_embedder(model_name: str = EMBEDDING_MODEL_NAME) -> Callable[[list[str]], np.ndarray]:
    """Lazy-load and cache the SentenceTransformer embedding model."""
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        from sentence_transformers import SentenceTransformer

        _MODEL_CACHE = SentenceTransformer(model_name)

    def _embed(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vectors = _MODEL_CACHE.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)

    return _embed


def _split_long_line(line: str, max_words: int, overlap_words: int) -> list[str]:
    """Split a single very long line into overlapping word windows."""
    words = line.split()
    if len(words) <= max_words:
        return [line]

    step = max(1, max_words - overlap_words)
    windows: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + max_words]
        windows.append(" ".join(window))
        if start + max_words >= len(words):
            break
    return windows


def chunk_resume_text(
    text: str,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[str]:
    """Split resume text into small overlapping chunks so embeddings don't truncate it."""
    if not text or not text.strip():
        return []
    if max_words <= 0:
        raise ValueError("max_words must be greater than 0.")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must be >= 0 and < max_words.")

    raw_lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    units: list[str] = []
    for line in raw_lines:
        units.extend(_split_long_line(line, max_words, overlap_words))

    chunks: list[str] = []
    current_lines: list[str] = []
    current_words = 0

    for unit in units:
        unit_words = len(unit.split())
        if current_lines and current_words + unit_words > max_words:
            chunks.append("\n".join(current_lines))

            # Carry over trailing line(s) up to overlap_words for continuity.
            overlap_lines: list[str] = []
            carried = 0
            for prev in reversed(current_lines):
                prev_len = len(prev.split())
                if carried + prev_len <= overlap_words:
                    overlap_lines.insert(0, prev)
                    carried += prev_len
                else:
                    break

            current_lines = overlap_lines
            current_words = carried

        current_lines.append(unit)
        current_words += unit_words

    if current_lines:
        chunks.append("\n".join(current_lines))

    return chunks


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Return cosine similarity between two 1D vectors (0.0 if either is zero)."""
    a = np.asarray(vec_a, dtype=np.float32).ravel()
    b = np.asarray(vec_b, dtype=np.float32).ravel()
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.0

    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return float(np.dot(a, b) / (norm_a * norm_b))


def compute_keyword_score(
    resume_skills: list[str],
    job_skills: list[str],
) -> tuple[float | None, list[str], list[str]]:
    """Return (score_0_to_100_or_None, matched_skills, missing_skills)."""
    unique_job_skills = sorted(set(job_skills))
    if not unique_job_skills:
        return None, [], []

    resume_set = {skill.lower() for skill in resume_skills}
    matched: list[str] = []
    missing: list[str] = []

    for skill in unique_job_skills:
        if skill.lower() in resume_set:
            matched.append(skill)
        else:
            missing.append(skill)

    score = round((len(matched) / len(unique_job_skills)) * 100.0, 1)
    return score, matched, missing


def detect_experience(title: str, description: str = "") -> dict[str, Any]:
    """Detect explicit required years or level from job title and snippet.

    Never guesses numeric years when they are not explicitly written.
    """
    combined = f"{title}\n{description}".strip()
    if not combined:
        return {
            "label": "Unknown",
            "min_years": None,
            "max_years": None,
            "evidence": "",
            "display": "Unknown (snippet may be cut off)",
        }

    # 1. Explicit year range, e.g. "6- 9 Years", "3 - 5 Years", "0-2 yrs".
    for match in _YEARS_RANGE_RE.finditer(combined):
        min_y = int(match.group(1))
        max_y = int(match.group(2))
        if min_y <= max_y <= 30:
            label = "Fresher-friendly" if min_y == 0 else "Experienced"
            return {
                "label": label,
                "min_years": min_y,
                "max_years": max_y,
                "evidence": match.group(0).strip(),
                "display": f"{min_y}-{max_y} years",
            }

    # 2. Explicit single year count, e.g. "Experience: 6 Years" or "2+ years".
    for match in _YEARS_SINGLE_RE.finditer(combined):
        years = int(match.group(1))
        has_plus = bool(match.group(2))
        if years > 25:
            continue

        start = max(0, match.start() - 35)
        end = min(len(combined), match.end() + 35)
        window = combined[start:end]

        if has_plus or _EXPERIENCE_CONTEXT_RE.search(window):
            label = "Fresher-friendly" if years == 0 else "Experienced"
            suffix = "+" if has_plus else ""
            unit = "year" if years == 1 and not has_plus else "years"
            return {
                "label": label,
                "min_years": years,
                "max_years": None,
                "evidence": match.group(0).strip(),
                "display": f"{years}{suffix} {unit}",
            }

    # 3. Explicit fresher / entry-level / intern wording (no numeric years guessed).
    fresher_match = _FRESHER_KEYWORD_RE.search(combined)
    if fresher_match:
        return {
            "label": "Fresher-friendly",
            "min_years": None,
            "max_years": None,
            "evidence": fresher_match.group(0).strip(),
            "display": "Fresher / entry-level (years not stated)",
        }

    # 4. Seniority marker in title only (never invent a year count).
    senior_match = _SENIOR_TITLE_RE.search(title)
    if senior_match:
        return {
            "label": "Experienced",
            "min_years": None,
            "max_years": None,
            "evidence": senior_match.group(0).strip(),
            "display": "Experienced (years not stated)",
        }

    return {
        "label": "Unknown",
        "min_years": None,
        "max_years": None,
        "evidence": "",
        "display": "Unknown (snippet may be cut off)",
    }


def _normalize_url(url: str) -> str:
    """Strip tracking query params/fragments so identical job links match."""
    clean = (url or "").strip()
    if not clean:
        return ""
    parts = urlsplit(clean)
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), "", ""))


def _norm_text(value: Any) -> str:
    return " ".join(str(value or "").lower().split())


def deduplicate_jobs(jobs_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate job postings while preserving distinct roles from the same company."""
    unique_jobs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    seen_title_keys: set[tuple[str, str, str]] = set()
    seen_desc_keys: set[tuple[str, str, str]] = set()

    for job in jobs_list:
        job_id = str(job.get("id") or "").strip()
        norm_url = _normalize_url(str(job.get("apply_url") or ""))
        title_key = (
            _norm_text(job.get("title")),
            _norm_text(job.get("company")),
            _norm_text(job.get("location")),
        )
        desc_text = _norm_text(job.get("description"))
        desc_key = (
            _norm_text(job.get("company")),
            _norm_text(job.get("location")),
            desc_text,
        )

        if job_id and job_id in seen_ids:
            continue
        if norm_url and norm_url in seen_urls:
            continue
        if all(title_key) and title_key in seen_title_keys:
            continue
        if len(desc_text) >= 40 and desc_key[0] and desc_key in seen_desc_keys:
            continue

        if job_id:
            seen_ids.add(job_id)
        if norm_url:
            seen_urls.add(norm_url)
        if all(title_key):
            seen_title_keys.add(title_key)
        if len(desc_text) >= 40 and desc_key[0]:
            seen_desc_keys.add(desc_key)

        unique_jobs.append(job)

    return unique_jobs


def score_jobs(
    resume_text: str,
    resume_skills: list[str],
    jobs_list: list[dict[str, Any]],
    sort_by: str = "hybrid",
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
    top_proof_count: int = 3,
) -> list[dict[str, Any]]:
    """Deduplicate, score, and sort jobs using keywords, chunked embeddings, and experience."""
    if not jobs_list:
        return []

    deduped_jobs = deduplicate_jobs(jobs_list)
    if not deduped_jobs:
        return []

    resume_chunks = chunk_resume_text(resume_text)
    if not resume_chunks:
        raise ValueError("Resume text is empty; cannot compute similarity scores.")

    embed = embed_fn if embed_fn is not None else get_embedder()
    chunk_vectors = embed(resume_chunks)

    job_texts = [
        f"{job.get('title', '')}. {job.get('description', '')}".strip()
        for job in deduped_jobs
    ]
    job_vectors = embed(job_texts)

    scored_results: list[dict[str, Any]] = []

    for idx, job in enumerate(deduped_jobs):
        title = str(job.get("title") or "")
        description = str(job.get("description") or "")
        combined_text = f"{title}\n{description}"

        job_skills = extract_skills(combined_text)
        keyword_score, matched_skills, missing_skills = compute_keyword_score(
            resume_skills, job_skills
        )

        # Compare the job against every resume chunk and keep the closest matches.
        chunk_scores: list[tuple[float, str]] = []
        for chunk_idx, chunk_text in enumerate(resume_chunks):
            sim = cosine_similarity(chunk_vectors[chunk_idx], job_vectors[idx])
            clamped = max(0.0, min(1.0, sim))
            chunk_scores.append((clamped, chunk_text))

        chunk_scores.sort(key=lambda item: item[0], reverse=True)
        best_sim = chunk_scores[0][0] if chunk_scores else 0.0
        embedding_score = round(best_sim * 100.0, 1)

        if keyword_score is not None:
            hybrid_score = round(0.5 * keyword_score + 0.5 * embedding_score, 1)
            score_basis = "hybrid"
        else:
            hybrid_score = embedding_score
            score_basis = "embedding_only"

        proof_chunks = [
            {"text": chunk_text, "similarity": round(sim * 100.0, 1)}
            for sim, chunk_text in chunk_scores[:top_proof_count]
        ]

        experience = detect_experience(title, description)

        scored_results.append(
            {
                **job,
                "job_skills": job_skills,
                "matched_skills": matched_skills,
                "missing_skills": missing_skills,
                "keyword_score": keyword_score,
                "embedding_score": embedding_score,
                "hybrid_score": hybrid_score,
                "score_basis": score_basis,
                "proof_chunks": proof_chunks,
                "experience_label": experience["label"],
                "experience_min_years": experience["min_years"],
                "experience_max_years": experience["max_years"],
                "experience_evidence": experience["evidence"],
                "experience_display": experience["display"],
            }
        )

    return sort_jobs(scored_results, sort_by=sort_by)


def sort_jobs(scored_jobs: list[dict[str, Any]], sort_by: str = "hybrid") -> list[dict[str, Any]]:
    """Sort already-scored jobs by hybrid, keyword, embedding, or fresher_first."""
    mode = sort_by.strip().lower()

    if mode == "hybrid":
        return sorted(
            scored_jobs,
            key=lambda j: (j["hybrid_score"], j["embedding_score"]),
            reverse=True,
        )
    if mode == "embedding":
        return sorted(
            scored_jobs,
            key=lambda j: (j["embedding_score"], j["hybrid_score"]),
            reverse=True,
        )
    if mode == "keyword":
        return sorted(
            scored_jobs,
            key=lambda j: (
                j["keyword_score"] is not None,
                j["keyword_score"] if j["keyword_score"] is not None else -1.0,
                j["embedding_score"],
            ),
            reverse=True,
        )
    if mode == "fresher_first":
        return sorted(
            scored_jobs,
            key=lambda j: (
                EXPERIENCE_SORT_ORDER.get(j["experience_label"], 1),
                -j["hybrid_score"],
                -j["embedding_score"],
            ),
        )

    raise ValueError(
        f"Unknown sort_by mode '{sort_by}'. Use: hybrid, keyword, embedding, or fresher_first."
    )
