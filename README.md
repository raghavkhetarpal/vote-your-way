# Vote Your Way

**Vote Your Way** is a computational political-manifesto analysis platform for Indian Lok Sabha elections. It helps readers, researchers, and journalists explore what political parties propose in their election manifestos—identifying actionable commitments, measuring how specific they are, and comparing policy priorities across parties and election cycles.

**Live Website:** [https://vote-your-way.vercel.app](https://vote-your-way.vercel.app)

---

## Main Features

The web application provides seven interactive views backed by precomputed research data:

- **Overview (`/`)** — Corpus summary, headline model findings, and pipeline overview.
- **Dataset (`/dataset`)** — Annotated statement composition, review status breakdown, task eligibility counts, and inter-annotator reliability metrics.
- **Manifesto Coverage (`/coverage`)** — Statement and commitment counts across eight Indian general election manifestos (BJP and INC for 2009, 2014, 2019, and 2024).
- **Pledge Analysis (`/pledges`)** — Distributions across specificity levels (`L2–L7`) and 12 policy areas, plus a filterable showcase of annotated manifesto statements.
- **Model Performance (`/models`)** — Eight-fold leave-one-document-out comparison of TF-IDF + Logistic Regression and fine-tuned `bert-base-uncased`, including error complementarity and document-cluster 95% confidence intervals.
- **Retrieval Evaluation (`/retrieval`)** — Human graded relevance evaluation (`0–3`) across 80 query–candidate pairs and 34 queries, including hard-negative analysis.
- **Methodology (`/methodology`)** — Three-stage analysis framework, academic foundations, and documented limitations.

---

## Dataset Overview

- **Corpus:** 8 Lok Sabha election manifestos — **BJP** (`2009`, `2014`, `2019`, `2024`) and **INC** (`2009`, `2014`, `2019`, `2024`).
- **Extracted Corpus:** 3,153 extracted commitments indexed for lexical retrieval.
- **Annotated Benchmark:** 800 stratified statements (100 per manifesto):
  - **Stage 1 (Pledge Identification):** 463 `PLEDGE`, 312 `NON_PLEDGE`, 25 `UNCERTAIN` (775 eligible for binary classification).
  - **Stage 2 (Specificity `L2–L7`):** 462 eligible resolved pledges (`L2`=2, `L3`=112, `L4`=5, `L5`=39, `L6`=276, `L7`=28; 1 `UNCERTAIN` excluded).
  - **Stage 3 (Policy Area, 12 categories):** 453 eligible resolved pledges across 12 policy domains (10 `UNCERTAIN` excluded).
- **Inter-Annotator Reliability (120-record stratified random sample):** Stage 1 `κ = 0.8901` (`94.17%` agreement), Stage 2 `κ = 0.4129` (quadratic weighted `κ = 0.5092`), Stage 3 `κ = 0.8047` (`82.76%` agreement).

---

## Three-Stage Analysis Approach

1. **Pledge Identification:** Distinguishes actionable political commitments (`PLEDGE`) from past achievements, criticisms, or general descriptions (`NON_PLEDGE`), with explicit `UNCERTAIN` abstention on ambiguous or OCR-damaged fragments.
2. **Pledge Specificity (`L2–L7`):** Rates identified pledges on an ordinal concreteness scale adapted from Subramanian et al. (2019), from broad moral/value commitments (`L2`) to detailed implementation plans (`L7`).
3. **Policy-Area Classification:** Assigns each identified pledge to one of 12 policy domains (e.g., Economy & Taxation, Governance & Administration, Agriculture & Rural Development, Social Welfare & Inclusion, Education, Healthcare).
4. **Lexical Retrieval (Separate Component):** Evaluates `TfidfIndex` and `OkapiBM25Index` for finding lexically similar pledges; cosine similarity measures textual overlap only, not policy agreement or semantic equivalence.

---

## Model Evaluation Highlights

All classification models were evaluated using **eight-fold leave-one-manifesto-document-out cross-validation** so no statements from a held-out manifesto appear in training or feature fitting.

| Task (Eligible `n`) | TF-IDF + Logistic Regression | Fine-Tuned `bert-base-uncased` | Best Evaluated Method |
|---|---:|---:|---|
| **Stage 1: Pledge ID** (`775`) | Acc `0.8890` · Macro-F1 `0.8850` | **Acc `0.9316` · Macro-F1 `0.9286`** | `bert-base-uncased` |
| **Stage 2: Specificity `L2–L7`** (`462`) | QWK `0.2785` · MAE `0.9654` | **QWK `0.4319` · MAE `0.8074`** | `bert-base-uncased` |
| **Stage 3: Policy Area** (`453`) | **Acc `0.4857` · Macro-F1 `0.4470`** (word + char) | Acc `0.3598` · Macro-F1 `0.3436` | Word + Char TF-IDF |

- **Retrieval Evaluation (`80` human-judged pairs across `34` queries):** 6/80 (`7.50%`) pairs were judged substantively relevant (`>= 2`); `OkapiBM25Index` achieved Spearman `r = 0.4477` (`p = 3.1e-05`) vs. `TfidfIndex` Spearman `r = 0.1944` (`p = 0.0839`), highlighting lexical false positives on negation and mechanism hard negatives.

---

## Technology Stack

- **Frontend:** React 18, Vite, React Router, Tailwind CSS, Recharts, Lucide React
- **Backend & NLP Pipeline (Local):** Python, FastAPI, Uvicorn, scikit-learn, PyMuPDF, pdfplumber, PyTorch, Hugging Face Transformers
- **Testing:** pytest

---

## High-Level Architecture

```text
Private Local Pipeline (PDF Ingestion, Annotation, TF-IDF / BERT Training & Evaluation)
        │
        ▼  (Precomputed static data bundle)
Public Web Application (Vercel — React + Vite SPA, 7 Routes)
```

- **Public Website (`https://vote-your-way.vercel.app`):** Served statically on Vercel from precomputed JSON data.
- **Local Backend (`backend/`):** Available for local PDF extraction, retrieval indexing, and model inference experiments.

---

## Running Locally

### Frontend Dashboard
```bash
npm --prefix frontend ci
npm --prefix frontend run dev
```

Build for production:
```bash
npm --prefix frontend run build
```

### Local Backend & Test Suite
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt pytest
PYTHONPATH=. .venv/bin/pytest -q
```

Start the local FastAPI server (optional, for local API exploration):
```bash
PYTHONPATH=. uvicorn backend.main:app --reload --port 8000
```

---

## Known Limitations & Coverage

- **Party & Temporal Scope:** Covers 8 Lok Sabha manifestos from BJP and INC (2009–2024); regional parties and earlier election cycles are not yet included in the modelling benchmark.
- **Single-Annotated Majority:** 633 of 800 statements carry single-annotator labels (with 110 also covered in the 120-record independent reliability sample), and 35 statements remain explicitly `UNCERTAIN` / unresolved.
- **Rare Specificity Classes:** `L2` (`n = 2`) and `L4` (`n = 5`) have too few examples for reliable supervised classification (`0.0000` F1 across both methods).
- **12-Class Policy Sparsity:** Limited per-class training counts (`15–81` examples) constrain Stage 3 generalization across unseen manifesto vocabulary.
- **Retrieval Pool Scope:** The 80-pair relevance evaluation is a stratified diagnostic sample (`14` queries have a single judged pair) rather than a full-corpus ranking benchmark.

---

## Repository Structure

```text
├── frontend/          # React + Vite web dashboard and static data
├── backend/           # FastAPI service, PDF ingestion, retrieval, and inference modules
├── scripts/           # Reproducible dataset, baseline, BERT, and evaluation scripts
├── data/              # Manifesto PDFs and processed datasets
├── models/            # Saved local model artifacts
└── tests/             # Automated test suite
```

---

## References

1. Subramanian, S., Cohn, T., & Baldwin, T. (2019). *Deep Ordinal Regression for Pledge Specificity Prediction*. EMNLP-IJCNLP 2019. DOI: `10.18653/v1/D19-1182`.
2. Fornaciari, T., et al. (2021). *“We will Reduce Taxes” – Identifying Election Pledges with Language Models*. Findings of ACL-IJCNLP 2021. DOI: `10.18653/v1/2021.findings-acl.301`.
3. Chen, et al. (2025). *PledgeTracker*. EMNLP 2025 System Demonstrations. DOI: `10.18653/v1/2025.emnlp-demos.64`.
