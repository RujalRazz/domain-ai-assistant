# Nemotron Clinical AI Assistant

A production-grade, domain-specific clinical assistant built with Next.js 16, FastAPI, FAISS vector indexing, and NVIDIA NIM (`meta/llama-3.1-8b-instruct`).

## Documentation Directory (`/docs`)
All technical deliverables and evaluation assets are decoupled from source code and housed inside `/docs`:

* [Architecture Overview](docs/ARCHITECTURE.md)
* [API Documentation](docs/API_DOCUMENTATION.md)
* [Evaluation Benchmark Dataset](docs/EVALUATION_DATASET.json)
* [Evaluation Report](docs/EVALUATION_REPORT.md)
* [Demo Script](docs/DEMO_SCRIPT.md)

## Quickstart

### Docker Compose
```bash
docker-compose up --build