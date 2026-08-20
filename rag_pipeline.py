import os
import numpy as np
import faiss
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from torch import embedding

load_dotenv()


# 1. Initialize NVIDIA Nemotron Client

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ.get("NVIDIA_API_KEY"),
    timeout=30.0
)


print("Loading embedding model (all-MiniLm-L6-v2)")
embedder = SentenceTransformer("all-MiniLm-L6-v2")

DOCUMENTS = [
    {"id": 1, "title": "Hypertension Protocol", "content": "First-line antihypertensive therapy for adults includes thiazide diuretics, CCBs, ACE inhibitors, or ARBs."},
    {"id": 2, "title": "Hypertension Protocol", "content": "Blood pressure target for adults under 65 is strictly less than 130/80 mmHg."},
    {"id": 3, "title": "Diabetes Management", "content": "Metformin is the first-line oral medication for Type 2 Diabetes unless contraindicated by severe renal impairment."},
    {"id": 4, "title": "Diabetes Management", "content": "HbA1c target for non-pregnant adults is generally under 7.0%."},
    {"id": 5, "title": "Sepsis Emergency", "content": "Administer broad-spectrum IV antibiotics within 1 hour of sepsis recognition."},
    {"id": 6, "title": "Sepsis Emergency", "content": "Obtain blood cultures prior to initiating antimicrobial therapy in suspected sepsis patients."},
    {"id": 7, "title": "Stroke Protocol", "content": "Intravenous tPA should be administered within 4.5 hours of symptom onset for acute ischemic stroke."},
    {"id": 8, "title": "Stroke Protocol", "content": "Non-contrast CT scan of the head must be performed immediately upon suspected stroke arrival."},
    {"id": 9, "title": "Asthma Exacerbation", "content": "Short-acting beta-agonists (SABA) like Albuterol are first-line treatment for acute bronchospasm."},
    {"id": 10, "title": "Asthma Exacerbation", "content": "Systemic corticosteroids should be administered early in acute moderate-to-severe asthma attacks."},
    {"id": 11, "title": "Hospital Admission Policy", "content": "All emergency department admissions require an attending physician co-signature within 12 hours."},
    {"id": 12, "title": "Hospital Admission Policy", "content": "Informed consent for elective surgical procedures must be documented at least 24 hours prior."},
    {"id": 13, "title": "Pediatric Fever Protocol", "content": "Acetaminophen dosage for pediatric fever is 10 to 15 mg/kg per dose every 4 to 6 hours."},
    {"id": 14, "title": "Pediatric Fever Protocol", "content": "Aspirin is strictly contraindicated in children and teenagers due to the risk of Reye's Syndrome."},
    {"id": 15, "title": "Anticoagulation Policy", "content": "Warfarin therapy requires routine INR monitoring with a standard target range of 2.0 to 3.0."},
    {"id": 16, "title": "Anticoagulation Policy", "content": "Vitamin K is the primary reversal agent for Warfarin-induced major bleeding."},
    {"id": 17, "title": "Anaphylaxis Emergency", "content": "Epinephrine (1:1000) administered intramuscularly into the mid-outer thigh is first-line for anaphylaxis."},
    {"id": 18, "title": "Anaphylaxis Emergency", "content": "Repeat epinephrine dosage every 5 to 15 minutes if symptoms persist or deteriorate."},
    {"id": 19, "title": "Pain Management Policy", "content": "Opioid prescriptions for acute non-cancer pain are limited to a 7-day maximum initial supply."},
    {"id": 20, "title": "Pain Management Policy", "content": "Naloxone nasal spray must be co-prescribed to patients receiving high-dose opioid therapy."}
]

print("Building FAISS Vector Index")
corpus_texts = [f"Title: {doc['title']} | Content: {doc['content']}" for doc in DOCUMENTS]

embeddings = embedder.encode(corpus_texts, convert_to_numpy=True)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)

index.add(embeddings.astype("float32"))


# ==========================================
# 4. RAG PIPELINE CORE FUNCTION
# ==========================================
def query_rag_system(user_question: str, top_k: int = 3):
    """
    Executes the RAG pipeline: embeds the query, searches FAISS, 
    and generates a grounded Nemotron response.
    """
    # Step A: Embed user query
    query_vector = embedder.encode([user_question], convert_to_numpy=True).astype("float32")
    
    # Step B: Retrieve Top-K documents from FAISS vector database
    distances, indices = index.search(query_vector, top_k)
    retrieved_docs = [DOCUMENTS[idx] for idx in indices[0]]
    
    # Step C: Format retrieved context for the LLM
    context_str = "\n".join([
        f"[Doc {doc['id']}] ({doc['title']}): {doc['content']}"
        for doc in retrieved_docs
    ])
    
    # Step D: Construct Strict Grounding Prompt (Forces citations and refusal)
    system_prompt = (
        "You are a strict, clinical AI assistant. "
        "You must answer the user's question using ONLY the provided Document chunks. "
        "For EVERY claim you make, you MUST cite the source document ID in brackets (e.g., [Doc 1]). "
        "If the provided documents do NOT contain the answer, you MUST refuse by stating: "
        "'I cannot answer this question based on the provided documents.'"
    )
    
    user_prompt = f"Retrieved Knowledge Context:\n{context_str}\n\nUser Question: {user_question}"
    
    # Step E: Query Nemotron API
    response = client.chat.completions.create(
        model="meta/llama-3.1-8b-instruct",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.0 # Temperature 0 forces factual, uncreative retrieval
    )
    
    answer = response.choices[0].message.content.strip()
    return answer, retrieved_docs

# ==========================================
# 5. EXECUTION LOGIC & TESTS
# ==========================================
if __name__ == "__main__":
    print("=== Task 3: Nemotron RAG Knowledge Assistant ===")
    
    # Test cases mapped to the rubric requirements
    test_queries = [
        "What is the first-line medication for acute ischemic stroke and what is the timeframe?", # Should cite Doc 7
        "Why shouldn't aspirin be given to kids with a fever?", # Should cite Doc 14
        "What is the recommended treatment protocol for severe COVID-19 pneumonitis?" # Should trigger a refusal
    ]
    
    for q in test_queries:
        print(f"\nUser Query: {q}")
        print("-" * 60)
        
        answer, sources = query_rag_system(q)
        
        print(f"Nemotron Answer:\n{answer}")
        print("\nRetrieved Source Contexts:")
        for doc in sources:
            print(f" - [Doc {doc['id']}] {doc['title']}: {doc['content']}")
        print("=" * 60)

