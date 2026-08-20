import json
from fastapi.testclient import TestClient
# Imports your FastAPI app directly
from extraction_api import app 

client = TestClient(app)

TEST_CASES = [
    {
        "name": "Standard Complete Case",
        "input": "Patient Jane Doe, 34 years old, reports acute shortness of breath and chest discomfort. Prescribed Albuterol 90mcg.",
    },
    {
        "name": "Missing Age and Medications",
        "input": "Unidentified male arrived with severe lower back pain following a fall. No medications reported.",
    },
    {
        "name": "Multiple Symptoms & Complex Text",
        "input": "78yo female Arthur Pendelton presenting with chronic fatigue, joint inflammation, and fever. Currently taking Metformin, Lisinopril 10mg, and Atorvastatin.",
    }
]

def run_tests():
    print("=== Running Task 2 Extraction API Tests ===\n")
    
    for i, test in enumerate(TEST_CASES, start=1):
        print(f"Test {i}: {test['name']}")
        payload = {"unstructured_text": test["input"]}
        
        # TestClient executes requests directly against the app
        response = client.post("/v1/extract", json=payload)
        
        if response.status_code == 200:
            print("Status: 200 OK")
            print(f"Extracted JSON:\n{json.dumps(response.json(), indent=2)}\n")
        else:
            print(f"Status: {response.status_code}")
            print(f"Error Detail: {response.text}\n")

if __name__ == "__main__":
    run_tests()