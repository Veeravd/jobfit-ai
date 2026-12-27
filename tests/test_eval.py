"""Unit tests for Phase 7 evaluation tooling (0 API calls, no guessed labels)."""

from __future__ import annotations

import numpy as np
import pytest

from eval import evaluate


def _fake_embed(texts: list[str]) -> np.ndarray:
    vecs = []
    for t in texts:
        low = t.lower()
        vecs.append(
            [
                1.0 if "python" in low else 0.0,
                1.0 if "sql" in low else 0.0,
                1.0 if "sales" in low else 0.0,
            ]
        )
    return np.asarray(vecs, dtype=np.float32)


def test_synthetic_csv_has_30_unlabeled_pairs():
    pairs = evaluate.load_pairs()
    assert len(pairs) == 30
    assert all(evaluate.parse_binary_label(row["label"]) is None for row in pairs)
    # Ensure no obvious fake/real personal email or phone leaked into synthetic CSV.
    joined = "\n".join(str(v) for row in pairs for v in row.values())
    assert "@" not in joined
    assert "+91" not in joined


def test_parse_binary_label_accepts_only_blank_0_or_1():
    assert evaluate.parse_binary_label("") is None
    assert evaluate.parse_binary_label("  ") is None
    assert evaluate.parse_binary_label("0") == 0
    assert evaluate.parse_binary_label("1") == 1
    with pytest.raises(ValueError, match="Invalid label"):
        evaluate.parse_binary_label("2")


def test_compute_binary_metrics_and_failure_cases():
    sample_pairs = [
        {
            "pair_id": "1",
            "resume_summary": "Python SQL developer",
            "job_title": "Python SQL Engineer",
            "job_description": "Need Python and SQL.",
            "label": "1",
        },
        {
            "pair_id": "2",
            "resume_summary": "Python SQL developer",
            "job_title": "Sales Executive",
            "job_description": "Cold calls and sales targets.",
            "label": "0",
        },
        {
            "pair_id": "3",
            "resume_summary": "Python developer",
            "job_title": "Senior Architect",
            "job_description": "Leadership and architecture vision.",
            "label": "0",
        },
    ]

    scored = evaluate.score_pairs(sample_pairs, embed_fn=_fake_embed)
    assert scored[2]["keyword_score"] is None
    assert scored[2]["score_basis"] == "embedding_only"

    kw_metrics = evaluate.compute_binary_metrics(scored, "keyword_score", threshold=50.0, k=2)
    assert kw_metrics["tp"] == 1
    assert kw_metrics["tn"] == 2
    assert kw_metrics["fp"] == 0
    assert kw_metrics["fn"] == 0
    assert kw_metrics["accuracy"] == 100.0
    assert kw_metrics["precision_at_k"] == 50.0

    report = evaluate.format_report(scored, fixed_threshold=50.0)
    assert "Keyword" in report
    assert "Embedding" in report
    assert "Hybrid (50/50)" in report


def test_evaluate_main_refuses_to_invent_metrics_when_unlabeled(capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["evaluate.py"])
    evaluate.main()
    captured = capsys.readouterr().out
    assert "0/30 pairs are labeled" in captured
    assert "No metrics calculated" in captured
