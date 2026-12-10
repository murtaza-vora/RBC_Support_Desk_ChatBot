# 🏦 **RBC Support Desk — Hybrid RAG Chatbot**

*A grounded Retrieval-Augmented Generation (RAG) assistant for Canadian banking FAQs — built with Hybrid BM25 + FAISS Search, Reciprocal Rank Fusion (RRF), MiniLM embeddings, FastAPI, and an editorial Streamlit UI.*

![Python](https://img.shields.io/badge/Python-3.11-143D2B?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Editorial%20UI-B3853B?logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-384d%20VectorStore-143D2B)
![SentenceTransformers](https://img.shields.io/badge/MiniLM--L6--v2-Embeddings-orange)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-blue?logo=onnx)
![Google Cloud Run](https://img.shields.io/badge/Google%20Cloud-Run-4285F4?logo=googlecloud&logoColor=white)

---

## 📑 Table of Contents

1. [Project Overview](#1-project-overview)
2. [Key Features](#2-key-features)
3. [Architecture](#3-architecture)
4. [Knowledge Base & Pipeline](#4-knowledge-base--pipeline)
5. [Project Structure](#5-project-structure)
6. [Quick Start (Local Setup)](#6-quick-start-local-setup)
7. [Configuration & Optional Modes](#7-configuration--optional-modes)
8. [API Usage Examples](#8-api-usage-examples)
9. [Evaluation & Benchmarks](#9-evaluation--benchmarks)
10. [Monitoring & Cloud Run Deployment](#10-monitoring--cloud-run-deployment)
11. [License & Disclaimer](#11-license--disclaimer)

---

## 1. Project Overview

The **RBC Support Desk Chatbot** answers everyday Canadian banking questions (credit cards, fraud protection, payments, mortgages, chequing & savings, TFSA/RRSP/FHSA, GICs, personal loans, lines of credit, business accounts, and digital banking) using **only verified official RBC FAQ excerpts**.

Instead of hallucinating when a question falls outside the verified knowledge base, the assistant cleanly abstains and directs the user to an **RBC Customer Service agent** (`1-800-769-2511` or RBC Online Banking / Mobile App).

---

## 2. Key Features

* **Hybrid Retrieval (BM25 + Dense FAISS + RRF):** Combines semantic vector search (`all-MiniLM-L6-v2`, 384-dim) with zero-dependency Okapi BM25 lexical search fused via **Reciprocal Rank Fusion (RRF)** — generalizing across all banking topics without hardcoded keyword rules.
* **Question + Answer Embeddings:** Embeds `Question: {q}\nAnswer: {chunk}` so short answer chunks retain full subject context during retrieval.
* **Optional Cross-Encoder Reranking:** Enable `USE_CROSS_ENCODER=true` to rerank top fused candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
* **Focused, Deduplicated Answers with Aligned Citations:** Filters results by calibrated cosine similarity and sibling-FAQ relevance (`max_items=3`), ensuring `[CIT:1..N]` inline citations match the sidebar evidence cards 1-to-1 with no duplicate summary bullets.
* **Zero-Hallucination Literal Mode + Optional Grounded LLM Synthesis:**
  * Default `GEN_MODE=local`: deterministic strict literal synthesis with `1.0` grounding.
  * Optional `GEN_MODE=groq` or `GEN_MODE=openai`: conversational synthesis with post-generation citation & grounding verification and automatic fallback to literal mode if ungrounded.
* **Smart Abstention Fallback:** Out-of-domain queries return a helpful prompt directing users to contact an RBC Customer Service agent.
* **Editorial Private-Banking Streamlit UI:** Warm alabaster, botanical forest green, and burnished brass theme (`Fraunces` + `Plus Jakarta Sans`) featuring one-click quick prompts, structured summary callouts, brass citation pills, and traceable source links.
* **Fast HTTP + JSON-LD Scraper:** Scrapes 21 official RBC FAQ pages in ~2 seconds with UTF-8 decoding and `FAQPage` JSON-LD extraction (Playwright optional).
* **Full Retrieval & Generation Evaluation:** Measures **Recall@K, MRR, NDCG@K, Answer Token F1, Grounding Score, and Abstention Rate**.

---

## 3. Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Streamlit Editorial UI :8501]
    B --> C[FastAPI Backend :8000 /ask]

    C --> D1[Dense Search: MiniLM 384d + FAISS]
    C --> D2[Sparse Search: Okapi BM25]

    D1 --> E[Reciprocal Rank Fusion - RRF]
    D2 --> E
    E --> F[Optional Cross-Encoder Reranker]
    F --> G[Calibrated Filtering & Citation Alignment]

    G -->|Below Threshold| H1[Fallback: Contact RBC Customer Service]
    G -->|Verified Chunks| H2{GEN_MODE}

    H2 -->|local / literal| I1[Strict Literal Builder]
    H2 -->|groq / openai| I2[Grounded LLM + Citation Check]
    I2 -->|Ungrounded / Error| I1

    I1 --> J[Grounded Answer + CIT:1..N + Evidence]
    I2 --> J
    H1 --> J

    J --> K[RAG Logger JSONL + Stdout]
    K --> L[Monitoring Dashboard & Drift Alerts]
```

---

## 4. Knowledge Base & Pipeline

Currently indexed from **21 official RBC Royal Bank pages** listed in `src/ingestion/rbc_urls.txt`:

* **180** raw scraped FAQ entries
* **148** unique FAQ questions *(158 normalized Q/A rows, 234 atomic entries after compound splitting)*
* **318** indexed 384-dim MiniLM chunks in `data/index/rbc_faiss.index`

To add more pages, append URLs to `src/ingestion/rbc_urls.txt` and re-run the pipeline:

```bash
python src/ingestion/scrape_rbc_faqs.py
python src/preprocess/clean_rbc_faqs.py
python src/preprocess/normalize_faqs.py
python src/preprocess/split_compound_faqs.py
python src/preprocess/chunk_text.py
python src/embeddings/generate_embeddings.py
python src/embeddings/build_faiss_index.py
```

---

## 5. Project Structure

```text
RBC_Support_Desk_ChatBot/
├── .streamlit/
│   └── config.toml                 # Warm alabaster + forest green Streamlit theme
├── data/
│   ├── index/
│   │   ├── rbc_faiss.index         # 318-vector 384-dim FAISS cosine index
│   │   └── rbc_metadata.parquet    # Chunk text, questions, URLs, provenance
│   └── eval/
│       ├── rbc_eval_set.jsonl      # 20 known + 10 unknown benchmark queries
│       └── rbc_eval_results.jsonl  # Latest evaluation output
├── src/
│   ├── api/                        # FastAPI backend (/ask, /health, landing page)
│   ├── retrieval/                  # Hybrid BM25 + FAISS + RRF + Cross-Encoder engine
│   ├── generation/                 # Literal & grounded LLM generator + abstention logic
│   ├── frontend/                   # Editorial Streamlit chat UI & custom CSS
│   ├── ingestion/                  # HTTP/Playwright + JSON-LD RBC FAQ scraper
│   ├── preprocess/                 # Cleaning, normalization, splitting, chunking
│   ├── embeddings/                 # Question+Answer MiniLM embeddings & FAISS builder
│   └── evaluation/                 # Recall@K, MRR, NDCG@K, F1, grounding evaluator
├── monitoring/                     # Request logger, drift checks, alerts, dashboard
├── requirements.txt
├── Dockerfile
├── cloudbuild.yaml
└── service.yaml
```

---

## 6. Quick Start (Local Setup)

### 1. Clone and create a Python 3.11 environment
```bash
git clone https://github.com/murtaza-vora/RBC_Support_Desk_ChatBot.git
cd RBC_Support_Desk_ChatBot

conda create -n rag-env python=3.11 -y
conda activate rag-env

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Start the FastAPI Backend (Terminal 1)
```bash
conda activate rag-env
python -m uvicorn src.api.main:app --reload --port 8000
```
* Landing page: `http://localhost:8000`
* Swagger API docs: `http://localhost:8000/docs`
* Health check: `http://localhost:8000/health`

### 3. Start the Streamlit Chat UI (Terminal 2)
Create `.streamlit/secrets.toml` (git-ignored):
```toml
RAG_BACKEND_URL = "http://localhost:8000"
```
Then launch:
```bash
conda activate rag-env
streamlit run src/frontend/chat_ui.py
```
Open **http://localhost:8501** in your browser.

---

## 7. Configuration & Optional Modes

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `DEPLOY_ENV` | `local` | `local` (SentenceTransformer / local ONNX) or `cloud` (Cloud Run ONNX) |
| `GEN_MODE` | `local` | `local` (zero-hallucination literal), `groq`, or `openai` |
| `ENFORCE_GROUNDING` | `true` | Verifies LLM citations & token grounding; falls back to literal mode if ungrounded |
| `GROQ_API_KEY` / `OPENAI_API_KEY` | — | Required only when `GEN_MODE=groq` or `openai` |
| `USE_CROSS_ENCODER` | `false` | Set `true` to enable `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking |

---

## 8. API Usage Examples

```bash
# Health check
curl http://localhost:8000/health

# Grounded RBC question
curl "http://localhost:8000/ask?query=How+do+I+set+up+automatic+payments+for+my+card?"

# Out-of-domain question (returns RBC Customer Service fallback)
curl "http://localhost:8000/ask?query=What+is+the+weather+in+Toronto+today?"
```

---

## 9. Evaluation & Benchmarks

Run the evaluation suite:

```bash
PYTHONPATH=. python src/evaluation/evaluate_rag.py \
  --eval-file data/eval/rbc_eval_set.jsonl \
  --output-file data/eval/rbc_eval_results.jsonl \
  --top-k 5
```

Latest benchmark results on the **318-chunk Hybrid BM25 + FAISS + RRF** index:

| Metric | Score |
| :--- | :---: |
| **Known Recall@5** | `1.000` |
| **Known MRR** | `0.848` |
| **Known NDCG@5** | `0.925` |
| **Known Grounding Score** | `1.000` |
| **Known Hallucinations** | `0 / 20` |

---

## 10. Monitoring & Cloud Run Deployment

### Local Monitoring Dashboard
```bash
streamlit run monitoring/dashboard.py
```

### Google Cloud Run
```bash
gcloud builds submit --config cloudbuild.yaml
gcloud run deploy rag-backend --source .
```

---

## 11. License & Disclaimer

Released under the **MIT License**.

**Disclaimer:** This project is **not affiliated with or endorsed by RBC (Royal Bank of Canada)** or any financial institution. It is an educational and research RAG system using publicly available FAQ documentation with no personally identifiable information (PII).
