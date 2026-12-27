# JobFit AI

JobFit AI is a privacy-first Python & Streamlit app that reads a resume PDF, finds real jobs in India via the official **Adzuna Job Search API**, ranks matches transparently using keyword + chunked embedding similarity, flags experience levels without guessing years, and shows **non-PII resume proof lines** (with optional on-demand Gemini RAG explanations).

> **Data & Privacy Note:** Only 100% fictional dummy resumes are included in `sample_data/`. Real resumes, `.env` API keys, and local API caches are excluded by `.gitignore`.

---

## Features

- **PDF Parsing with Honest Error Handling (`reader.py`)** — Extracts text with `pypdf`. Detects and cleanly rejects empty PDFs, scanned/image-only PDFs, missing files, password-protected PDFs, and corrupt/0-byte files.
- **Editable Whole-Word Skill Extraction (`skills.py`, `skills_list.json`)** — 151 curated Software + Data/AI/ML skills with aliases (`Postgres` → `PostgreSQL`, `ML` → `Machine Learning`, `k8s` → `Kubernetes`, `c-sharp` → `C#`). Case-insensitive matching with careful boundary handling (`C` won't match `Chennai`/`C++`/`C-sharp`; `R` and `Go` are case-sensitive to avoid common initials/verbs).
- **Public Demo Mode (Zero API Keys Needed)** — Automatically turns **ON** when no API keys are configured (such as a public Streamlit Community Cloud preview). Uses 8 clearly labelled fictional sample jobs (`sample_data/demo_jobs.json`), makes **0 Adzuna or Gemini API calls**, includes a one-click built-in dummy resume, and explicitly warns visitors **not to upload a real resume**. Local `.env` Live Mode continues to work automatically whenever API keys are present.
- **Official Adzuna API + Local Caching (`jobs.py`)** — In Live Mode, searches India (`country: in`) with optional role and city overrides. Caches responses locally in `cache/adzuna_cache.json` (gitignored) to conserve free-tier API calls, and asks before making a new live call if the cache is missing or expired. Never scrapes LinkedIn or Naukri.
- **Chunked Embeddings, Hybrid Scoring & Deduplication (`matcher.py`)** —
  - Splits long resumes into small overlapping chunks before embedding with `all-MiniLM-L6-v2` so text is not truncated.
  - Combines **Keyword score** (`matched / required skills` across title + snippet; shows `N/A` if 0 skills are listed) and **Embedding score** (cosine similarity) into a **Hybrid 50/50 score** (or embedding-only when a job lists 0 skills).
  - Removes duplicate reposts while preserving distinct roles from the same company.
  - Detects explicit experience requirements (`Fresher-friendly`, `Experienced`, `Unknown`) and offers a **`Fresher-friendly first`** sort option **without ever guessing years**.
- **PII Redaction, Skill-First Proof & On-Demand Gemini RAG (`rag.py`)** —
  - Drops contact headers/addresses and redacts email, phone, PIN code, and optional user name before sending anything to Gemini.
  - Retrieves proof lines **skill-first** (lines literally containing each matched skill come first, then remaining slots are filled by embedding similarity).
  - Calls **Gemini (`gemini-3.6-flash`)** *only* when the user clicks **Explain match**, with an expandable **"What was sent to Gemini"** preview and a clearly labeled non-LLM fallback if the key is missing or the API fails.
- **Light & Dark Mode Readable UI (`app.py`)** — Indigo + Teal gradient header, soft-coloured metric cards, job cards with SVG score rings and green/amber/red bars, green/red skill chips, coloured experience badges, and clear empty/loading/error states.

---

## Architecture

```mermaid
flowchart TD
    A["Resume PDF Upload (app.py)"] --> B["reader.py (pypdf)"]
    B -->|Empty / Scanned / Corrupt| E1["Clear Error Card"]
    B -->|Extracted Text| C["skills.py + skills_list.json"]
    C -->|No Skills & No Role| E2["Prompt for Role / Skills"]
    C -->|Extracted Skills| D["jobs.py (Adzuna API: in)"]
    D -->|Cache Fresh| F["Cached India Jobs (0 API calls)"]
    D -->|Cache Missing / Expired| G["Ask User Before Live API Call"]
    G -->|Approved| D
    F --> H["matcher.py"]
    H --> H1["deduplicate_jobs()"]
    H1 --> H2["chunk_resume_text() + all-MiniLM-L6-v2"]
    H2 --> H3["Keyword + Embedding + Hybrid Score"]
    H2 --> H4["detect_experience() (Never Guesses Years)"]
    H3 --> I["rag.py"]
    H4 --> I
    I --> I1["PII Redaction & Header Removal"]
    I1 --> I2["Skill-First Proof Line Retrieval"]
    I2 -->|User clicks 'Explain match'| I3["Gemini (gemini-3.6-flash) / Non-LLM Fallback"]
    I2 --> J["app.py: Top 10 Job Cards + Apply Links"]
    I3 --> J
```

---

## Screenshots

*Captured using the fictional `sample_data/dummy_resume.pdf` and cached Adzuna India listings (no real resumes or API keys shown).*

### Results Overview (Sidebar, Metrics & Extracted Skills)
![JobFit AI Results Overview](assets/results.png)

### Job Card (Score Ring, Coloured Bars, Chips & Proof Lines)
![JobFit AI Job Card](assets/job_card.png)

---

## Project Structure

```text
jobfit_ai/
├── app.py                     # Streamlit UI (Indigo + Teal theme)
├── reader.py                  # PDF text extraction & error detection
├── skills.py                  # Whole-word skill extractor
├── skills_list.json           # Editable 151-skill taxonomy + aliases
├── jobs.py                    # Adzuna API (country: in) + local JSON cache
├── matcher.py                 # Dedup, chunked embeddings, scoring, experience detection
├── rag.py                     # PII redaction, skill-first proof retrieval, Gemini RAG
├── requirements.txt           # Pinned Python dependencies
├── .env.example               # Template for required API keys (never commit .env)
├── .streamlit/config.toml     # Default Streamlit theme config
├── sample_data/               # 3 fictional test PDFs + fictional demo_jobs.json
├── scripts/
│   └── create_sample_pdfs.py  # Dev helper that generated the 3 dummy test PDFs
├── eval/
│   ├── evaluate.py            # Keyword vs Embedding vs Hybrid evaluation script
│   └── synthetic_30_pairs.csv # 30 unlabeled synthetic resume-job pairs
├── tests/                     # 52 mocked unit tests (0 live API calls)
│   ├── test_skills.py
│   ├── test_jobs.py
│   ├── test_matcher.py
│   ├── test_rag.py
│   └── test_eval.py
└── assets/                    # Dummy-resume UI screenshots
```

---

## Run Locally (Mac / Linux)

```bash
cd jobfit_ai
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Copy .env template and add your own keys locally
cp .env.example .env
# Edit .env with ADZUNA_APP_ID, ADZUNA_APP_KEY, and GEMINI_API_KEY

# Run the Streamlit app
python -m streamlit run app.py
```

### Run Unit Tests (0 Live API Calls)

```bash
python -m pytest -v
```

### Run the Optional Evaluation Script Later

`eval/synthetic_30_pairs.csv` ships with **30 unlabeled synthetic pairs**. Fill the `label` column with binary labels (`1` = Relevant, `0` = Not relevant) and run:

```bash
python eval/evaluate.py
```

If labels are blank, the script intentionally refuses to calculate or invent metrics.

---

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (confirm `.env`, `cache/`, `venv/`, and any personal PDFs are excluded).
2. On [Streamlit Community Cloud](https://share.streamlit.io/), create a new app pointing to `app.py`.
3. *(Optional for Live Mode)* Under **App Settings → Secrets**, add:
   ```toml
   ADZUNA_APP_ID = "your_adzuna_app_id"
   ADZUNA_APP_KEY = "your_adzuna_app_key"
   GEMINI_API_KEY = "your_gemini_api_key"
   ```
   If you leave Secrets blank, the deployed app safely starts in **Public Demo Mode** by default (fictional jobs, 0 API calls, warning visitors not to upload real resumes).
4. Note: `sentence-transformers` installs PyTorch, so the first cloud build/boot may take a few minutes.

---

## Honest Limitations

- **Not evaluated on labelled data yet:** The matcher has **not been evaluated on labelled data yet**, and **no accuracy numbers are reported** anywhere in this repository.
- **Truncated job descriptions:** Adzuna's standard API returns short description snippets only (full descriptions require a paid commercial licence). Missing skills and `Unknown` experience labels may be caused by cut-off snippets.
- **Skill list coverage:** `skills_list.json` contains 151 curated skills. Niche tools seen in real snippets (e.g., `Oracle PL/SQL`, `Informatica`, `BI Tools`) are not yet listed, which can inflate keyword scores.
- **Keyword matching edge cases:**
  - Sentence-start capital `"Go"` (e.g., `"Go to the next page."`) can still falsely match `Go`.
  - `"React"` also matches inside `"React Native"`.
  - Broad words like `"Testing"` can match non-QA phrases (e.g., `"software testing"` in a disclaimer).
  - No negation/context awareness (e.g., `"no experience in Docker"` still matches `Docker`).
- **No OCR for scanned PDFs:** Image-only/scanned PDFs are detected and rejected with a clear message, not OCR'd.
- **Indirect identifiers in proof lines:** Top header lines, emails, phone numbers, PIN codes, and optional typed name are stripped before Gemini calls, but indirect identifiers in body lines (such as a college name or city in an education line) can still appear. Always check the **"What was sent to Gemini"** expander.
- **Proof-line cap:** Proof retrieval shows up to `top_k=4` lines per job; roles with more than 4 matched skills will only display the first 4 proof lines.
- **Experience detection:** Uses explicit numeric ranges/counts and keywords only and **never guesses years**. Titles like `"Senior"` or `"III"` without stated years display `Experienced (years not stated)`.
- **Duplicate detection:** Identical IDs, normalized URLs, and identical `(title, company, location)` or full-snippet reposts are removed, but near-duplicate jobs with slightly different titles/wording can still appear.

---

## Attribution & API Terms

- Jobs powered by [Adzuna](https://www.adzuna.in/). Job listings link directly to Adzuna redirect URLs, and only description snippets returned by the official API are displayed.
- No scraping of LinkedIn, Naukri, or any third-party job board.
- Never commit `.env`, API keys, cached API responses, or real resumes (including inside `eval/`).
