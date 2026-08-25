# Architecture

## High-Level Data Flow

```
                          +---------------------+
                          |       User          |
                          |   (Browser / CLI)   |
                          +----------+----------+
                                     |
                          +----------v----------+
                          |   Next.js Frontend   |
                          |   (port 3000)        |
                          |   React 19 / Tailwind|
                          +----------+----------+
                                     |
                          POST /api/rag
                          POST /api/evaluate
                                     |
                          +----------v----------+
                          |   FastAPI Backend     |
                          |   main.py (port 8000)|
                          +----------+----------+
                                     |
                   +-----------------+-----------------+
                   |                                   |
          +--------v--------+              +-----------v-----------+
          |  RAG Pipeline   |              |  Evaluation Suite     |
          | rag_pipeline.py |              | evaluate_rag.py       |
          +--------+--------+              +-----------+-----------+
                   |                                   |
          +--------v--------+              +-----------v-----------+
          |   FAISS Index   |              |  LLM-as-Judge        |
          |  (20 clinical   |              |  (meta/llama-3.1-8b   |
          |   documents)    |              |   -instruct)          |
          +--------+--------+              +-----------+-----------+
                   |                                   |
                   +-----------------+-----------------+
                                     |
                          +----------v----------+
                          |   NVIDIA NIM API     |
                          | meta/llama-3.1-8b    |
                          |   -instruct          |
                          +----------------------+

  Additional Standalone Services:
  +--------------------------+    +---------------------------+
  | Clinical Entity Extractor|    |  Agentic Orchestrator     |
  | extraction_api.py        |    |  agent_workflow.py        |
  | POST /v1/extract         |    |  (tool-calling loop)      |
  +--------------------------+    +---------------------------+
              |                              |
              v                              v
       +------+------+              +-------+-------+
       | NVIDIA NIM  |              | RAG + Calc    |
       | API (LLM)   |              | Tools         |
       +-------------+              +---------------+
```

## Tech Stack

| Layer              | Technology                                      | Purpose                                  |
|--------------------|--------------------------------------------------|------------------------------------------|
| LLM Engine         | `meta/llama-3.1-8b-instruct` (NVIDIA NIM)       | Text generation, function calling, judge |
| Vector DB          | FAISS (`faiss-cpu`, `IndexFlatL2`)               | Local L2 similarity search               |
| Embeddings         | `all-MiniLM-L6-v2` (sentence-transformers)      | 384-dim document/query embeddings        |
| Backend Framework  | FastAPI + Uvicorn                                | REST API server, async request handling  |
| Validation         | Pydantic v2                                      | Request/response schemas, type safety    |
| Frontend           | Next.js 16, React 19, Tailwind CSS v4            | Dashboard UI, client-side rendering      |
| Containerization   | Docker, Docker Compose                           | Multi-service orchestration              |
| Model Client       | OpenAI Python SDK (NVIDIA NIM compatible)        | API calls to `integrate.api.nvidia.com`  |

## Component Breakdown

### 1. Baseline Streaming Interface (`nemotron_baseline.py`)

Interactive multi-turn CLI chat that establishes the baseline Nemotron performance.

- **Model**: `meta/llama-3.1-8b-instruct` via NVIDIA NIM endpoint
- **Streaming**: Uses `stream=True` with `stream_options={"include_usage": True}` for token counting
- **Metrics**: Tracks per-turn latency (seconds) and cumulative token usage
- **System prompt**: `"You are a helpful, concise AI assistant."`
- **Entry point**: `interactive_chat()` -- runs as a `while True` loop, exits on `exit`/`quit`

### 2. Clinical Entity Extraction Pipeline (`extraction_api.py`)

Standalone FastAPI application that converts unstructured clinical notes into structured JSON.

- **Endpoint**: `POST /v1/extract` (also `POST /v1/extract/`)
- **Input**: `ExtractionRequest` -- raw clinical text string
- **Output**: `PatientData` -- structured JSON with `name`, `age`, `symptoms[]`, `medications[]`
- **LLM parameters**: `temperature=0.0`, `max_tokens=400`
- **Sanitization**: Strips `\`\`\`json` markdown code-block wrappers before JSON parsing
- **Validation**: Pydantic `PatientData(**parsed_dict)` validates output structure
- **Error handling**: Catches `json.JSONDecodeError` and generic exceptions, returns HTTP 500
- **Tests**: `test_execution.py` runs 3 test cases via FastAPI `TestClient`

### 3. Knowledge Base RAG Search Engine (`rag_pipeline.py`)

FAISS-backed retrieval-augmented generation pipeline over 20 hardcoded clinical protocol documents.

- **Documents**: 20 medical protocol entries (10 topics, 2 documents each) covering hypertension, diabetes, sepsis, stroke, asthma, hospital policy, pediatric fever, anticoagulation, anaphylaxis, and pain management
- **Embedding**: `all-MiniLM-L6-v2` encodes all documents into 384-dimensional vectors at module load time
- **Index**: FAISS `IndexFlatL2` -- brute-force L2 distance search
- **Core function**: `query_rag_system(user_question, top_k=3)` returns `(answer, retrieved_docs)`
  - Step A: Embed user query
  - Step B: Retrieve top-k documents via FAISS
  - Step C: Format context with `[Doc X]` citation markers
  - Step D: Construct strict grounding prompt forcing citations and refusal for out-of-domain queries
  - Step E: Query Nemotron with `temperature=0.0`

### 4. Agentic Function-Calling Loop (`agent_workflow.py`)

Autonomous agent that reasons over tools to answer complex multi-step clinical questions.

- **Tools defined** (OpenAI function-calling format):
  - `search_knowledge_base(query: string)` -- wraps `query_rag_system(query, top_k=2)`
  - `calculate(expression: string)` -- sandboxed `eval()` with restricted builtins
- **Loop**: Up to `max_turns=4` iterations
  - Each turn: sends messages + tools to LLM with `tool_choice="auto"`
  - If tool call returned: executes tool, appends result to message history, continues
  - If no tool call: model is generating final answer, loop breaks
  - Fallback: if max turns exhausted, forces a standard text completion (no tools)
- **System prompt**: Enforces one-tool-at-a-time usage and early termination once answer is obtained
- **Safety**: Calculator uses `eval(expression, {"__builtins__": None}, {})` to sandbox execution

### 5. Automated LLM-as-a-Judge Evaluation Harness (`evaluate_rag.py`)

Benchmarks the RAG system against a predefined evaluation dataset using automated scoring.

- **Benchmark**: Loaded from `docs/EVALUATION_DATASET.json` (3 test cases)
  - `eval_001`: Stroke tPA protocol (should answer)
  - `eval_002`: Pediatric aspirin / Reye's Syndrome (should answer)
  - `eval_003`: Pancreatic cancer treatment (should refuse -- out of domain)
- **Judge function**: `judge_response(question, context, answer, should_refuse)` returns:
  - `groundedness` (float): Is the answer supported by retrieved context?
  - `relevance` (float): Does the answer address the question?
  - `refusal_accuracy` (float): Did the system refuse when it should have?
  - `reasoning` (str): Brief explanation of scores
- **Judge uses**: `response_format={"type": "json_object"}` for structured output, `temperature=0.0`
- **Suite runner**: `run_evaluation_suite()` iterates all test cases, runs RAG with `top_k=2`, then judges each response
