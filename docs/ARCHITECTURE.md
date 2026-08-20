# Nemotron Clinical AI Assistant - System Architecture

## 1. System Overview
The Nemotron Clinical AI Assistant is a decoupled, full-stack application designed for domain-specific medical inquiry handling, strict hallucination prevention, agentic workflow execution, and automated LLM-as-a-Judge evaluation.

---

## 2. Technical Architecture Diagram

```mermaid
graph TD
    User([Clinician / User]) <-->|HTTP / JSON| NextJS[Next.js 16 Frontend Dashboard]
    NextJS <-->|REST APIs / CORS| FastAPI[FastAPI Backend Framework]

    subgraph Core Execution Engine
        FastAPI -->|1. Similarity Search| FAISS[(FAISS Vector Index)]
        FastAPI -->|2. RAG & Agent Queries| Nemotron[NVIDIA NIM: Llama-3.1-8B-Instruct]
        FastAPI -->|3. Tool Invocation| Tools[Python Calculation Tools]
        FastAPI -->|4. Metric Evaluation| JudgeEngine[LLM-as-a-Judge Pipeline]
    end

    FAISS <--> MedicalKB[(Clinical Guidelines Knowledge Base)]