import os
import time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Initialize the OpenAI client
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ.get("NVIDIA_API_KEY"),
    timeout=30.0
)

def interactive_chat():
    print("=== Nemotron Multi-Turn Chat (Task 1) ===")
    print("Type 'exit' or 'quit' to end the conversation.\n")
    
    # Initialize conversation history for multi-turn conversations
    messages = [
        {"role": "system", "content": "You are a helpful, concise AI assistant."}
    ]
    
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ['exit', 'quit']:
            print("Ending conversation. Goodbye!")
            break
            
        # Append user prompt to history
        messages.append({"role": "user", "content": user_input})
        start_time = time.time()
        
        try:
            response = client.chat.completions.create(
                model="meta/llama-3.1-8b-instruct", 
                messages=messages,
                stream=True,
                max_tokens=500,
                # This option ensures token counts are appended to the final chunk
                stream_options={"include_usage": True} 
            )
            
            print("Nemotron: ", end="")
            full_response = ""
            total_tokens = 0
            
            for chunk in response:
                # Capture token usage from the final metadata chunk
                if chunk.usage is not None:
                    total_tokens = chunk.usage.total_tokens
                    
                # Print streamed content
                if chunk.choices and chunk.choices[0].delta.content is not None:
                    content = chunk.choices[0].delta.content
                    print(content, end="", flush=True)
                    full_response += content
                    
            end_time = time.time()
            latency = round(end_time - start_time, 2)
            
            # Print metrics as required by the assignment
            print(f"\n\n[Metrics -> Latency: {latency}s | Total Tokens: {total_tokens}]")
            
            # Append assistant response to history to maintain context
            messages.append({"role": "assistant", "content": full_response})

        except Exception as e:
            print(f"\nRequest failed: {e}")

if __name__ == "__main__":
    interactive_chat()