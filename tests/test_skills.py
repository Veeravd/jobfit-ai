"""Unit tests for skill extraction (Phase 2)."""

from pathlib import Path

from reader import extract_text_from_pdf
from skills import extract_skills, load_skills

SAMPLE_RESUME = Path(__file__).resolve().parent.parent / "sample_data" / "dummy_resume.pdf"


def test_python_and_sql_no_false_c_match():
    text = "Built backend services in Python and wrote SQL queries in Chennai for cloud analytics."
    skills = extract_skills(text)
    assert "Python" in skills
    assert "SQL" in skills
    assert "C" not in skills


def test_cpp_and_csharp_do_not_match_plain_c():
    text = "Experience with C++ and C# applications plus Objective-C maintenance."
    skills = extract_skills(text)
    assert "C++" in skills
    assert "C#" in skills
    assert "Objective-C" in skills
    assert "C" not in skills


def test_plain_c_matches_when_present():
    text = "Strong foundation in C, Python, and data structures."
    skills = extract_skills(text)
    assert "C" in skills
    assert "Python" in skills
    assert "Data Structures" in skills


def test_case_insensitive_matching():
    text = "worked with python, sql, fastapi, and dOcKeR."
    skills = extract_skills(text)
    assert set(skills) == {"Python", "SQL", "FastAPI", "Docker"}


def test_aliases_map_to_canonical_names():
    text = "Used Postgres, ML models, JS frontend, REST APIs, and k8s deployment."
    skills = extract_skills(text)
    assert "PostgreSQL" in skills
    assert "Machine Learning" in skills
    assert "JavaScript" in skills
    assert "REST API" in skills
    assert "Kubernetes" in skills


def test_special_symbol_skills_and_boundaries():
    text = "Built Node.js and .NET services, deployed via CI/CD. Contact me at hello@example.net"
    skills = extract_skills(text)
    assert "Node.js" in skills
    assert ".NET" in skills
    assert "CI/CD" in skills
    # "example.net" must not falsely match ".NET"
    assert skills.count(".NET") == 1

    only_email = "Email me at user@example.net"
    assert ".NET" not in extract_skills(only_email)


def test_multiline_skill_match():
    text = "Worked on Machine\nLearning pipelines and Data\n  Cleaning scripts."
    skills = extract_skills(text)
    assert "Machine Learning" in skills
    assert "Data Cleaning" in skills


def test_git_does_not_falsely_match_github_only():
    text = "Hosted repositories on GitHub."
    skills = extract_skills(text)
    assert "GitHub" in skills
    assert "Git" not in skills


def test_empty_and_whitespace_text():
    assert extract_skills("") == []
    assert extract_skills("   \n\t  ") == []


def test_custom_skills_map_editable():
    custom_map = {"PySpark": ["spark sql"], "FastAPI": []}
    text = "Built ETL jobs with Spark SQL."
    assert extract_skills(text, skills_map=custom_map) == ["PySpark"]


def test_dummy_resume_end_to_end():
    text = extract_text_from_pdf(SAMPLE_RESUME)
    skills = extract_skills(text)
    expected = {
        "Python",
        "SQL",
        "FastAPI",
        "Streamlit",
        "Pandas",
        "Git",
        "Docker",
        "PostgreSQL",
        "REST API",
        "Machine Learning",
        "Data Cleaning",
        "Testing",
    }
    assert expected.issubset(set(skills))
    assert "C" not in skills
    assert "R" not in skills
    assert "Go" not in skills


def test_r_bug_no_false_match_for_initials_or_rd():
    assert extract_skills("Contact R. Sharma from R&D team.") == []
    assert extract_skills("Worked in R & D and posted on r/python.") == ["Python"]
    assert extract_skills("Contact B.R. Nair or R. K. Nair.") == []

    # Real R skill mentions should still match
    assert "R" in extract_skills("Skills: Python, R, and SQL.")
    assert "R" in extract_skills("Strong statistics background using R.")
    assert "R" in extract_skills("Built dashboards with r programming.")


def test_csharp_hyphen_and_space_do_not_match_plain_c():
    skills = extract_skills("Looking for a C-sharp or C++ developer.")
    assert skills == ["C#", "C++"]

    skills_space = extract_skills("Experience building C sharp backends.")
    assert skills_space == ["C#"]


def test_go_matches_language_not_english_verb():
    assert extract_skills("I want to go to Bengaluru for a job.") == []
    assert extract_skills("Let's GO to the next step.") == []

    assert extract_skills("Strong skills in Go, Python, and SQL.") == [
        "Go",
        "Python",
        "SQL",
    ]
    assert extract_skills("Built microservices in golang.") == ["Go", "Microservices"]
    assert extract_skills("Learned go programming last year.") == ["Go"]


def test_default_skills_list_has_curated_count():
    skills_map = load_skills()
    assert 100 <= len(skills_map) <= 180
