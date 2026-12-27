"""Phase 7 evaluation script: compares Keyword vs Embedding vs Hybrid on labeled pairs.

Never invents or pre-fills labels. Only computes metrics when binary labels (0 or 1)
are provided by the user. Uses synthetic CSV data only (0 Adzuna or Gemini calls).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

# Ensure project root is importable when run directly as `python eval/evaluate.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from matcher import chunk_resume_text, compute_keyword_score, cosine_similarity, get_embedder
from skills import extract_skills

DEFAULT_CSV_PATH = Path(__file__).resolve().parent / "synthetic_30_pairs.csv"
DEFAULT_REPORT_PATH = Path(__file__).resolve().parent / "eval_report.md"
DEFAULT_THRESHOLD = 50.0


def load_pairs(csv_path: str | Path = DEFAULT_CSV_PATH) -> list[dict[str, str]]:
    """Load resume-job pairs from a CSV file."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation CSV not found: {path}")

    with path.open(mode="r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [dict(row) for row in reader]


def parse_binary_label(raw: Any) -> int | None:
    """Return 0 or 1 for valid labels, or None if blank."""
    clean = str(raw if raw is not None else "").strip()
    if clean == "":
        return None
    if clean in ("0", "1"):
        return int(clean)
    raise ValueError(f"Invalid label {raw!r}. Use binary labels only: 0 or 1.")


def score_pairs(
    pairs: list[dict[str, str]],
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Score every resume-job pair with Keyword, Chunked Embedding, and Hybrid scores."""
    if not pairs:
        return []

    embed = embed_fn if embed_fn is not None else get_embedder()

    scored: list[dict[str, Any]] = []
    for row in pairs:
        resume_text = str(row.get("resume_summary") or "")
        job_title = str(row.get("job_title") or "")
        job_desc = str(row.get("job_description") or "")
        combined_job = f"{job_title}\n{job_desc}".strip()

        resume_skills = extract_skills(resume_text)
        job_skills = extract_skills(combined_job)
        keyword_score, matched, missing = compute_keyword_score(resume_skills, job_skills)

        chunks = chunk_resume_text(resume_text)
        if chunks and combined_job:
            chunk_vecs = embed(chunks)
            job_vec = embed([f"{job_title}. {job_desc}".strip()])[0]
            sims = [max(0.0, min(1.0, cosine_similarity(vec, job_vec))) for vec in chunk_vecs]
            embedding_score = round(max(sims) * 100.0, 1)
        else:
            embedding_score = 0.0

        if keyword_score is not None:
            hybrid_score = round(0.5 * keyword_score + 0.5 * embedding_score, 1)
            score_basis = "hybrid"
        else:
            hybrid_score = embedding_score
            score_basis = "embedding_only"

        scored.append(
            {
                "pair_id": str(row.get("pair_id") or ""),
                "job_title": job_title,
                "label": parse_binary_label(row.get("label")),
                "keyword_score": keyword_score,
                "embedding_score": embedding_score,
                "hybrid_score": hybrid_score,
                "score_basis": score_basis,
                "matched_skills": matched,
                "missing_skills": missing,
                "notes": str(row.get("notes") or "").strip(),
            }
        )

    return scored


def compute_binary_metrics(
    scored_pairs: list[dict[str, Any]],
    score_field: str,
    threshold: float = DEFAULT_THRESHOLD,
    k: int = 10,
) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1, Precision@K and confusion counts."""
    labeled = [p for p in scored_pairs if p["label"] in (0, 1)]
    if not labeled:
        raise ValueError("No labeled pairs found.")

    tp = fp = tn = fn = 0
    for item in labeled:
        raw_score = item[score_field]
        # Treat missing keyword score (0 listed skills) as 0.0 for strict keyword-only prediction.
        score_val = 0.0 if raw_score is None else float(raw_score)
        pred = 1 if score_val >= threshold else 0
        actual = int(item["label"])
        if pred == 1 and actual == 1:
            tp += 1
        elif pred == 1 and actual == 0:
            fp += 1
        elif pred == 0 and actual == 0:
            tn += 1
        else:
            fn += 1

    total = len(labeled)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    # Precision@K ranks by score (None placed last).
    ranked = sorted(
        labeled,
        key=lambda x: (x[score_field] is not None, float(x[score_field] or -1.0)),
        reverse=True,
    )
    top_k = ranked[: min(k, len(ranked))]
    precision_at_k = sum(1 for x in top_k if x["label"] == 1) / len(top_k) if top_k else 0.0

    return {
        "method": score_field,
        "threshold": threshold,
        "n": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(accuracy * 100.0, 1),
        "precision": round(precision * 100.0, 1),
        "recall": round(recall * 100.0, 1),
        "f1": round(f1 * 100.0, 1),
        "precision_at_k": round(precision_at_k * 100.0, 1),
        "k": len(top_k),
    }


def find_best_threshold(
    scored_pairs: list[dict[str, Any]],
    score_field: str,
) -> dict[str, Any]:
    """Sweep thresholds 10..90 (step 5) and return the highest-F1 metrics."""
    best: dict[str, Any] | None = None
    for thresh in range(10, 95, 5):
        metrics = compute_binary_metrics(scored_pairs, score_field, threshold=float(thresh))
        if best is None or (metrics["f1"], metrics["accuracy"]) > (best["f1"], best["accuracy"]):
            best = metrics
    return best  # type: ignore[return-value]


def collect_failure_cases(
    scored_pairs: list[dict[str, Any]],
    score_field: str,
    threshold: float,
) -> list[dict[str, Any]]:
    """Return all labeled pairs where the predicted binary label disagrees with user label."""
    failures: list[dict[str, Any]] = []
    for item in scored_pairs:
        if item["label"] not in (0, 1):
            continue
        raw_score = item[score_field]
        score_val = 0.0 if raw_score is None else float(raw_score)
        pred = 1 if score_val >= threshold else 0
        if pred != item["label"]:
            failures.append({**item, "predicted": pred, "score_used": raw_score})
    return failures


def format_report(
    scored_pairs: list[dict[str, Any]],
    fixed_threshold: float = DEFAULT_THRESHOLD,
) -> str:
    """Format a measured Markdown comparison report."""
    lines = [
        "# JobFit AI — Phase 7 Evaluation Report (Synthetic 30 Pairs)",
        "",
        f"Measured on **{sum(1 for p in scored_pairs if p['label'] in (0, 1))}** user-labeled synthetic pairs (0 Adzuna / Gemini API calls).",
        "",
        f"## Metrics at Threshold = {fixed_threshold:.0f}%",
        "",
        "| Method | Accuracy | Precision | Recall | F1 | Precision@10 | TP | FP | TN | FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for field, title in (
        ("keyword_score", "Keyword"),
        ("embedding_score", "Embedding"),
        ("hybrid_score", "Hybrid (50/50)"),
    ):
        m = compute_binary_metrics(scored_pairs, field, threshold=fixed_threshold, k=10)
        lines.append(
            f"| {title} | {m['accuracy']:.1f}% | {m['precision']:.1f}% | "
            f"{m['recall']:.1f}% | {m['f1']:.1f}% | {m['precision_at_k']:.1f}% | "
            f"{m['tp']} | {m['fp']} | {m['tn']} | {m['fn']} |"
        )

    lines.extend(
        [
            "",
            "## Best Threshold per Method (by F1)",
            "",
            "| Method | Best Threshold | Accuracy | Precision | Recall | F1 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    best_by_field: dict[str, dict[str, Any]] = {}
    for field, title in (
        ("keyword_score", "Keyword"),
        ("embedding_score", "Embedding"),
        ("hybrid_score", "Hybrid (50/50)"),
    ):
        bm = find_best_threshold(scored_pairs, field)
        best_by_field[field] = bm
        lines.append(
            f"| {title} | {bm['threshold']:.0f}% | {bm['accuracy']:.1f}% | "
            f"{bm['precision']:.1f}% | {bm['recall']:.1f}% | {bm['f1']:.1f}% |"
        )

    hybrid_thresh = best_by_field["hybrid_score"]["threshold"]
    failures = collect_failure_cases(scored_pairs, "hybrid_score", threshold=hybrid_thresh)
    lines.extend(["", f"## Hybrid Failure Cases (threshold={hybrid_thresh:.0f}%)", ""])
    if not failures:
        lines.append("None — 0 disagreements at this threshold.")
    else:
        for f in failures:
            kw_str = "N/A" if f["keyword_score"] is None else f"{f['keyword_score']:.1f}%"
            lines.append(
                f"- **Pair #{f['pair_id']} — {f['job_title']}**: "
                f"Label=`{f['label']}`, Pred=`{f['predicted']}` | "
                f"Keyword={kw_str}, Embedding={f['embedding_score']:.1f}%, Hybrid={f['hybrid_score']:.1f}% | "
                f"Matched={f['matched_skills']}, Missing={f['missing_skills']}"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    csv_path = Path(sys.argv[1]) if len(sys.argv) >= 2 else DEFAULT_CSV_PATH
    pairs = load_pairs(csv_path)

    labeled_count = sum(1 for row in pairs if parse_binary_label(row.get("label")) in (0, 1))
    total_count = len(pairs)

    if labeled_count == 0:
        print(
            f"0/{total_count} pairs are labeled in {csv_path}.\n"
            "No metrics calculated (never inventing accuracy numbers).\n"
            "Please fill the 'label' column with 1 (Relevant) or 0 (Not relevant) and re-run."
        )
        return

    if labeled_count < total_count:
        print(
            f"WARNING: Only {labeled_count}/{total_count} pairs are labeled. "
            "Computing metrics on labeled rows only."
        )

    scored = score_pairs(pairs)
    report = format_report(scored)
    DEFAULT_REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved report to {DEFAULT_REPORT_PATH}")


if __name__ == "__main__":
    main()
