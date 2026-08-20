import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from rag_pipeline import query_rag_system

load_dotenv()

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ.get("NVIDIA_API_KEY"),
    timeout=30.0
)

with open("docs/EVALUATION_DATASET.json", "r") as f:
    EVAL_BENCHMARK = json.load(f)

def judge_response(question: str, context: str, answer: str, should_refuse: bool):
    prompt = f"""
    You are an automated evaluator for a clinical RAG system.
    Question: {question}
    Retrieved Context: {context}
    Generated Answer: {answer}
    Should Refuse: {should_refuse}

    Return ONLY a JSON object:
    {{
        "groundedness": 1.0,
        "relevance": 1.0,
        "refusal_accuracy": 1.0,
        "reasoning": "Brief explanation"
    }}
    """
    
    response = client.chat.completions.create(
        model="meta/llama-3.1-8b-instruct",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        response_format={"type": "json_object"}
    )
    return json.loads(response.choices[0].message.content)

def run_evaluation_suite():
    results = []
    for test in EVAL_BENCHMARK:
        answer, sources = query_rag_system(test["question"], top_k=2)
        context = " ".join([s["content"] for s in sources])
        metrics = judge_response(test["question"], context, answer, test["should_refuse"])
        
        results.append({
            "question": test["question"],
            "answer": answer,
            "metrics": metrics
        })
    return results

if __name__ == "__main__":
    print(json.dumps(run_evaluation_suite(), indent=2))