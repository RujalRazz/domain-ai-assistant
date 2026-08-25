# Deployment Guide

## Environment Setup

### Prerequisites

- Python 3.12+
- Node.js 20+
- Docker & Docker Compose (for containerized deployment)
- NVIDIA NIM API key

### Secret Management

Create a `.env` file in the project root:

```bash
NVIDIA_API_KEY=nvapi-xxxxxxxxxxxxxxxxxxxxxxxx
```

The API key is loaded via `python-dotenv` in all Python modules. The Docker Compose configuration passes it to the backend container:

```yaml
environment:
  - NVIDIA_API_KEY=${NVIDIA_API_KEY}
```

> **Security**: The `.env` file is listed in `.gitignore` and must never be committed to version control.

---

## Docker Compose (Production)

### `Dockerfile` (Backend)

```dockerfile
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### `frontend/Dockerfile`

```dockerfile
FROM node:20-alpine
WORKDIR /app
COPY package*.json ./
RUN npm install
COPY . .
RUN npm run build
EXPOSE 3000
CMD ["npm", "start"]
```

### `docker-compose.yml`

```yaml
version: '3.8'

services:
  backend:
    build: .
    ports:
      - "8000:8000"
    environment:
      - NVIDIA_API_KEY=${NVIDIA_API_KEY}
    volumes:
      - .:/app

  frontend:
    build: ./frontend
    ports:
      - "3000:3000"
    environment:
      - NEXT_PUBLIC_API_URL=http://localhost:8000
    depends_on:
      - backend
```

### Launch

```bash
# Ensure .env file exists with NVIDIA_API_KEY
docker compose up --build
```

| Service  | URL                       | Description              |
|----------|---------------------------|--------------------------|
| Backend  | http://localhost:8000     | FastAPI (RAG + Evaluate) |
| Frontend | http://localhost:3000     | Next.js Dashboard        |

---

## Local Development

### Backend

```bash
# 1. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows

# 2. Install dependencies
pip install -r requirements.txt
pip install openai python-dotenv   # Required but not in requirements.txt

# 3. Configure environment
echo "NVIDIA_API_KEY=nvapi-xxxxxxxx" > .env

# 4. Start the server
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The RAG pipeline builds the FAISS index on first import (~2-5 seconds). Subsequent requests are fast.

### Frontend

```bash
cd frontend

# 1. Install dependencies
npm install

# 2. Start development server
npm run dev
```

The Next.js dev server runs at http://localhost:3000 with hot reloading.

### Standalone Components

Each Python module can also run independently:

```bash
# Interactive streaming chat (Task 1)
python nemotron_baseline.py

# Extraction API standalone (port 8000)
python extraction_api.py

# RAG pipeline test queries
python rag_pipeline.py

# Agent workflow test scenarios
python agent_workflow.py

# Run extraction API tests
python test_execution.py

# Run evaluation suite (CLI output)
python evaluate_rag.py
```

---

## Project Dependencies

### Python (`requirements.txt`)

```
fastapi
uvicorn
pydantic
faiss-cpu
sentence-transformers
requests
```

**Additional required packages** (installed but not listed in `requirements.txt`):

| Package          | Purpose                                  |
|------------------|------------------------------------------|
| `openai`         | NVIDIA NIM API client (OpenAI-compatible)|
| `python-dotenv`  | `.env` file loading                      |
| `torch`          | PyTorch backend for sentence-transformers|
| `numpy`          | Array operations for FAISS               |

### Frontend (`package.json`)

| Package         | Version  | Purpose                    |
|-----------------|----------|----------------------------|
| `next`          | 16.3.1   | React framework            |
| `react`         | 19.2.8   | UI library                 |
| `react-dom`     | 19.2.8   | DOM rendering              |
| `lucide-react`  | ^1.31.0  | Icon library               |
| `tailwindcss`   | ^4       | CSS framework (dev)        |
| `typescript`    | ^5       | Type checking (dev)        |

---

## Service Ports

| Service              | Port | Protocol |
|----------------------|------|----------|
| FastAPI Backend      | 8000 | HTTP     |
| Next.js Frontend     | 3000 | HTTP     |
| NVIDIA NIM API       | 443  | HTTPS    |

---

## Troubleshooting

| Issue                              | Solution                                              |
|------------------------------------|-------------------------------------------------------|
| `NVIDIA_API_KEY` not found         | Verify `.env` file exists and contains the key        |
| FAISS import error on Apple Silicon| Use `faiss-cpu` (not `faiss-gpu`) or build from source|
| Frontend cannot reach backend      | Ensure backend is running on port 8000 first          |
| `model not found` error            | Check model ID: `meta/llama-3.1-8b-instruct`         |
| Slow first request                 | Normal -- FAISS index builds and model loads on start |
