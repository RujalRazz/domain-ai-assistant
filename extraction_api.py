import os
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

app = FastAPI(
    title="Medical Data Extraction API",
    description="Task 2: Extraction API for converting unstructured patient notes into structured JSON."
)

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ.get("NVIDIA_API_KEY"),
    timeout=30.0
)

# --- PYDANTIC SCHEMAS ---

class PatientData(BaseModel):
    name: Optional[str] = Field(default=None, description="Patient's full name")
    age: Optional[int] = Field(default=None, description="Patient's age in years")
    symptoms: List[str] = Field(default_factory=list, description="List of medical symptoms")
    medications: List[str] = Field(default_factory=list, description="List of medications")

class ExtractionRequest(BaseModel):
    unstructured_text: str

# --- ROUTE HANDLER ---

# Handles both /v1/extract and /v1/extract/ to prevent 404s
@app.post("/v1/extract", response_model=PatientData)
@app.post("/v1/extract/", response_model=PatientData)
def extract_patient_data(request: ExtractionRequest):
    system_prompt = (
        "You are an expert clinical data extractor. Extract the patient's name, age, symptoms, and medications "
        "from the provided text. You MUST respond with ONLY a valid, raw JSON object matching this schema:\n"
        '{"name": string or null, "age": integer or null, "symptoms": [string], "medications": [string]}\n'
        "Do not include markdown codeblocks, explanations, or additional text."
    )

    try:
        response = client.chat.completions.create(
            model="meta/llama-3.1-8b-instruct",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": request.unstructured_text}
            ],
            temperature=0.0,
            max_tokens=400
        )

        raw_content = response.choices[0].message.content.strip()

        # Sanitize common LLM codeblock wrappers
        if raw_content.startswith("```"):
            raw_content = raw_content.split("```")[1]
            if raw_content.startswith("json"):
                raw_content = raw_content[4:]
            raw_content = raw_content.strip()

        # Parse and validate with Pydantic
        parsed_dict = json.loads(raw_content)
        validated_data = PatientData(**parsed_dict)
        return validated_data

    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail=f"LLM returned invalid JSON string: {raw_content}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Extraction failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)