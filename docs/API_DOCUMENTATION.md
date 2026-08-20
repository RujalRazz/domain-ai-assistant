# API Documentation

## Base URL
`http://127.0.0.1:8000`

---

### 1. Clinical RAG Query Endpoint
Processes clinical prompts using FAISS vector search and NVIDIA NIM inference with citation support and out-of-domain refusal guardrails.

* **URL**: `/api/rag`
* **Method**: `POST`
* **Headers**: `Content-Type: application/json`

#### Request Body
```json
{
  "prompt": "What is the first-line medication for acute ischemic stroke?"
}