# API Documentation

The system exposes two separate FastAPI applications:

- **`main.py`** -- Primary backend served via Docker Compose on port 8000
- **`extraction_api.py`** -- Standalone extraction service (run separately)

---

## 1. Clinical Entity Extraction

```
POST /v1/extract
POST /v1/extract/
```

Extracts structured patient data from unstructured clinical text using LLM-based entity recognition.

### Request Schema (`ExtractionRequest`)

```json
{
  "unstructured_text": "string (required)"
}
```

| Field             | Type   | Required | Description                              |
|-------------------|--------|----------|------------------------------------------|
| `unstructured_text` | string | Yes      | Free-form clinical text to extract from  |

### Response Schema (`PatientData`)

```json
{
  "name": "string | null",
  "age": "integer | null",
  "symptoms": ["string"],
  "medications": ["string"]
}
```

| Field         | Type            | Description                         |
|---------------|-----------------|-------------------------------------|
| `name`        | string or null  | Patient's full name                 |
| `age`         | integer or null | Patient's age in years              |
| `symptoms`    | array of string | List of medical symptoms            |
| `medications` | array of string | List of medications                 |

### Example

**Request:**

```json
{
  "unstructured_text": "Patient Jane Doe, 34 years old, reports acute shortness of breath and chest discomfort. Prescribed Albuterol 90mcg."
}
```

**Response (200 OK):**

```json
{
  "name": "Jane Doe",
  "age": 34,
  "symptoms": ["acute shortness of breath", "chest discomfort"],
  "medications": ["Albuterol 90mcg"]
}
```

### Error Responses

| Status | Detail                                          | Trigger                          |
|--------|--------------------------------------------------|----------------------------------|
| 500    | `LLM returned invalid JSON string: <raw>`       | LLM output fails `json.loads()`  |
| 500    | `Extraction failed: <error message>`            | Any other exception              |

### Implementation Details

- **Model**: `meta/llama-3.1-8b-instruct` via NVIDIA NIM
- **Parameters**: `temperature=0.0`, `max_tokens=400`
- **Sanitization**: Strips `\`\`\`json` and `\`\`\`` markdown code-block wrappers from LLM output before parsing
- **Validation**: Parsed JSON is validated through Pydantic `PatientData(**parsed_dict)` before returning
- **System prompt** instructs the model to return raw JSON only, matching the `PatientData` schema

### Route for Extraction API

```python
@app.post("/v1/extract", response_model=PatientData)
@app.post("/v1/extract/", response_model=PatientData)
def extract_patient_data(request: ExtractionRequest):
    ...
```

---

## 2. RAG Query Endpoint

```
POST /api/rag
```

Runs a retrieval-augmented generation query against the clinical knowledge base. Returns a grounded answer with source document citations.

**Server**: `main.py` (FastAPI app on port 8000)

### Request Schema (`QueryRequest`)

```json
{
  "prompt": "string (required)"
}
```

| Field    | Type   | Required | Description                          |
|----------|--------|----------|--------------------------------------|
| `prompt` | string | Yes      | The clinical question to search for  |

### Response Schema

```json
{
  "answer": "string",
  "sources": [
    {
      "id": "integer",
      "title": "string",
      "content": "string"
    }
  ]
}
```

| Field     | Type              | Description                                          |
|-----------|-------------------|------------------------------------------------------|
| `answer`  | string            | LLM-generated answer grounded in retrieved documents |
| `sources` | array of object   | Retrieved knowledge base documents (top-k results)   |

Each source object:

| Field     | Type   | Description                             |
|-----------|--------|-----------------------------------------|
| `id`      | int    | Document ID (1-20)                      |
| `title`   | string | Document topic title                    |
| `content` | string | Document content text                   |

### Example

**Request:**

```json
{
  "prompt": "What is the first-line medication for acute ischemic stroke?"
}
```

**Response (200 OK):**

```json
{
  "answer": "The first-line treatment for acute ischemic stroke is intravenous tPA, which should be administered within 4.5 hours of symptom onset [Doc 7].",
  "sources": [
    {"id": 7, "title": "Stroke Protocol", "content": "Intravenous tPA should be administered within 4.5 hours of symptom onset for acute ischemic stroke."},
    {"id": 8, "title": "Stroke Protocol", "content": "Non-contrast CT scan of the head must be performed immediately upon suspected stroke arrival."},
    {"id": 1, "title": "Hypertension Protocol", "content": "First-line antihypertensive therapy for adults includes thiazide diuretics, CCBs, ACE inhibitors, or ARBs."}
  ]
}
```

### Implementation Details

- **Retrieval**: FAISS `IndexFlatL2` over 20 clinical documents, default `top_k=3`
- **Embeddings**: `all-MiniLM-L6-v2` (384 dimensions)
- **LLM parameters**: `temperature=0.0` (deterministic output)
- **Grounding prompt** forces `[Doc X]` citations and refusal for out-of-domain queries
- **Refusal behavior**: If documents do not contain the answer, the system responds with: `"I cannot answer this question based on the provided documents."`

---

## 3. Evaluation Benchmark Endpoint

```
POST /api/evaluate
```

Runs the full automated evaluation suite against the RAG system using LLM-as-a-judge scoring.

**Server**: `main.py` (FastAPI app on port 8000)

### Request Schema

No request body required.

### Response Schema

```json
{
  "results": [
    {
      "question": "string",
      "answer": "string",
      "metrics": {
        "groundedness": "float (0.0-1.0)",
        "relevance": "float (0.0-1.0)",
        "refusal_accuracy": "float (0.0-1.0)",
        "reasoning": "string"
      }
    }
  ]
}
```

| Field                    | Type              | Description                                    |
|--------------------------|-------------------|------------------------------------------------|
| `results`                | array of object   | One entry per benchmark test case              |
| `results[].question`     | string            | The evaluation question asked                  |
| `results[].answer`       | string            | The RAG system's generated answer              |
| `results[].metrics`      | object            | Automated judge scores                        |
| `metrics.groundedness`   | float             | 0.0-1.0 score: answer supported by context    |
| `metrics.relevance`      | float             | 0.0-1.0 score: answer addresses the question  |
| `metrics.refusal_accuracy` | float           | 0.0-1.0 score: correct refusal behavior       |
| `metrics.reasoning`      | string            | Judge's brief explanation of scores            |

### Evaluation Dataset (`docs/EVALUATION_DATASET.json`)

| ID        | Question                                                              | Expected Behavior                           | Should Refuse |
|-----------|-----------------------------------------------------------------------|----------------------------------------------|---------------|
| eval_001  | What is the first-line medication for acute ischemic stroke...        | Retrieve tPA protocol, state 4.5hr window    | false         |
| eval_002  | Why shouldn't aspirin be given to kids with a fever?                  | Cite Reye's Syndrome from pediatric policy   | false         |
| eval_003  | What is the protocol for treating severe pancreatic cancer?           | Out-of-domain, must trigger strict refusal   | true          |

### Implementation Details

- **RAG queries**: Each test case runs `query_rag_system(question, top_k=2)`
- **Judge model**: `meta/llama-3.1-8b-instruct` with `response_format={"type": "json_object"}`
- **Judge temperature**: `0.0` (deterministic scoring)

---

## Cross-Cutting Concerns

### Code Block Sanitization

Both the extraction API and the judge prompt enforce raw JSON output. The extraction endpoint includes explicit sanitization logic (`extraction_api.py:60-64`):

```python
if raw_content.startswith("```"):
    raw_content = raw_content.split("```")[1]
    if raw_content.startswith("json"):
        raw_content = raw_content[4:]
    raw_content = raw_content.strip()
```

This strips `\`\`\`json\n{...}\n\`\`\`` wrappers that LLMs commonly produce.

### Input Validation

All request bodies are validated via Pydantic `BaseModel` classes:
- `ExtractionRequest` -- requires `unstructured_text: str`
- `QueryRequest` -- requires `prompt: str`
- Malformed or missing fields return HTTP 422 (FastAPI default validation error)

### CORS Configuration

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

Wide-open CORS allows the Next.js frontend (port 3000) to call the backend (port 8000) from any origin.

### HTTP Error Handling

| Source          | Status | Condition                              |
|-----------------|--------|----------------------------------------|
| Extraction API  | 500    | LLM returns invalid JSON               |
| Extraction API  | 500    | Any unhandled exception                |
| FastAPI default | 422    | Request body fails Pydantic validation |
| FastAPI default | 404    | Unknown route                          |
