from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag_pipeline import query_rag_system
from agent_workflow import run_agent
from evaluate_rag import run_evaluation_suite

app = FastAPI(title="Nemotron Clinical AI Suite")

# Enable CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
class QueryRequest(BaseModel):
    prompt: str

@app.post("/api/rag")
def handle_rag(req: QueryRequest):
    answer, sources = query_rag_system(req.prompt)
    return {"answer": answer, "sources": sources}

@app.post("/api/evaluate")
def handle_evaluation():
    return {"results": run_evaluation_suite()}