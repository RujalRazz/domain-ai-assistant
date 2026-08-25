# Nemotron Clinical AI Assistant -- Documentation

Production-grade clinical AI system built on NVIDIA Nemotron (Meta Llama 3.1 8B Instruct) with FAISS-based RAG, agentic tool-calling, automated evaluation, and a Next.js dashboard.

---

## Documentation Index

| Document                             | Description                                               |
|--------------------------------------|-----------------------------------------------------------|
| [ARCHITECTURE.md](./ARCHITECTURE.md) | System architecture, data flow diagrams, component specs  |
| [API_DOCUMENTATION.md](./API_DOCUMENTATION.md) | Complete endpoint reference with schemas and examples |
| [EVALUATION_REPORT.md](./EVALUATION_REPORT.md) | Benchmark metrics, prompt engineering analysis      |
| [DEPLOYMENT_GUIDE.md](./DEPLOYMENT_GUIDE.md)   | Setup, Docker, local execution instructions       |

---

## Quick Start

```bash
# 1. Clone and configure
echo "NVIDIA_API_KEY=nvapi-xxxxxxxx" > .env

# 2. Launch with Docker Compose
docker compose up --build

# 3. Open the dashboard
# Frontend: http://localhost:3000
# Backend:  http://localhost:8000
```

### Local Development (without Docker)

```bash
# Backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install openai python-dotenv
uvicorn main:app --reload --port 8000

# Frontend
cd frontend && npm install && npm run dev
```

---

## Project Layout

```
domain_ai_assistant/
|
|-- main.py                          # FastAPI app (RAG + Evaluation endpoints)
|-- extraction_api.py                # Clinical entity extraction API (standalone)
|-- rag_pipeline.py                  # FAISS vector index + RAG query engine
|-- agent_workflow.py                # Agentic function-calling loop
|-- evaluate_rag.py                  # LLM-as-judge evaluation harness
|-- nemotron_baseline.py             # Interactive streaming chat baseline
|-- test_execution.py                # Extraction API test suite
|-- requirements.txt                 # Python dependencies
|-- Dockerfile                       # Backend container (python:3.12-slim)
|-- docker-compose.yml               # Multi-service orchestration
|-- .env                             # NVIDIA_API_KEY (not committed)
|
|-- frontend/                        # Next.js 16 dashboard
|   |-- app/
|   |   |-- page.tsx                 # Single-page dashboard UI
|   |   |-- layout.tsx               # Root layout (Tailwind, Geist fonts)
|   |   |-- globals.css              # Global styles
|   |-- Dockerfile                   # Frontend container (node:20-alpine)
|   |-- package.json                 # Frontend dependencies
|   |-- tsconfig.json                # TypeScript config
|   |-- postcss.config.mjs           # PostCSS / Tailwind config
|
|-- docs/
|   |-- README.md                    # This file
|   |-- ARCHITECTURE.md              # System architecture
|   |-- API_DOCUMENTATION.md         # Endpoint reference
|   |-- EVALUATION_REPORT.md         # Evaluation metrics & analysis
|   |-- DEPLOYMENT_GUIDE.md          # Deployment instructions
|   |-- EVALUATION_DATASET.json      # 3-item benchmark dataset
```

---

## Deliverable Compliance Checklist

| Requirement                                  | Status | Implementation                                    |
|----------------------------------------------|--------|---------------------------------------------------|
| Task 1: Interactive streaming chat           | Done   | `nemotron_baseline.py` -- multi-turn, streaming, token/latency tracking |
| Task 2: Clinical entity extraction           | Done   | `extraction_api.py` -- Pydantic validation, code-block sanitization, `test_execution.py` |
| Task 3: FAISS-based RAG pipeline             | Done   | `rag_pipeline.py` -- 20 docs, `all-MiniLM-L6-v2`, `[Doc X]` citations, refusal logic |
| Task 4: Agentic tool-calling workflow        | Done   | `agent_workflow.py` -- `search_knowledge_base` + `calculate` tools, max-turn safety cap |
| Task 5: LLM-as-judge evaluation              | Done   | `evaluate_rag.py` + `docs/EVALUATION_DATASET.json` -- groundedness, relevance, refusal scores |
| FastAPI backend                              | Done   | `main.py` -- `POST /api/rag`, `POST /api/evaluate` |
| Next.js frontend dashboard                   | Done   | `frontend/app/page.tsx` -- RAG query + evaluation display |
| Docker Compose orchestration                 | Done   | `docker-compose.yml` -- backend (8000) + frontend (3000) |
| Prompt engineering optimization              | Done   | Zero-temperature, citation constraints, strict grounding prompts |
| JSON sanitization & validation               | Done   | Code-block stripping + Pydantic validation in extraction pipeline |
| Documentation                                | Done   | This docs/ directory (5 files) |

---

## System Parameters

| Parameter             | Value                              |
|-----------------------|------------------------------------|
| LLM Model             | `meta/llama-3.1-8b-instruct`      |
| Embedding Model       | `all-MiniLM-L6-v2` (384-dim)      |
| Vector Index          | FAISS `IndexFlatL2`                |
| Temperature (all)     | `0.0`                              |
| Default `top_k`       | `3` (RAG), `2` (agent/evaluation) |
| Knowledge Base Size   | 20 documents (10 clinical topics)  |
| Agent Max Turns       | `4`                                |
| Backend Port          | `8000`                             |
| Frontend Port         | `3000`                             |
