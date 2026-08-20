import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ.get("NVIDIA_API_KEY")
)

# Fetch all available active models from the endpoint
models = client.models.list()
print("--- AVAILABLE MODELS ---")
for model in models.data:
    if "nemotron" in model.id or "llama" in model.id:
        print(model.id)