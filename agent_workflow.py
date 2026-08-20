import os
import json
from dotenv import load_dotenv
from openai import OpenAI

# Import the RAG search function we built in Task 3!
from rag_pipeline import query_rag_system

load_dotenv()

# 1. Initialize NVIDIA Nemotron Client
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ.get("NVIDIA_API_KEY"),
    timeout=30.0
)

# 2. Define the Agent's Tools
tools = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Search the medical knowledge base for clinical policies, protocols, and document contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string", 
                        "description": "The medical question or keywords to search for."
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Perform mathematical calculations for dosages or risk scoring.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string", 
                        "description": "A valid python mathematical expression (e.g., '15 * 20')."
                    }
                },
                "required": ["expression"]
            }
        }
    }
]

# 3. Tool Execution Logic
def execute_tool_call(tool_call):
    """Executes the specific tool requested by the LLM."""
    function_name = tool_call.function.name
    arguments = json.loads(tool_call.function.arguments)
    
    print(f"[AGENT LOG] 🛠️ Executing Tool: {function_name}")
    print(f"[AGENT LOG] 📥 Arguments: {arguments}")
    
    if function_name == "search_knowledge_base":
        answer, _ = query_rag_system(arguments["query"], top_k=2)
        print(f"[AGENT LOG] 📤 Tool Result: Retrieved grounded RAG context.")
        return answer
        
    elif function_name == "calculate":
        try:
            result = str(eval(arguments["expression"], {"__builtins__": None}, {}))
        except Exception as e:
            result = f"Error calculating: {e}"
        print(f"[AGENT LOG] 📤 Tool Result: {result}")
        return result
    
    return "Error: Tool not found."

# 4. The Agentic Loop
def run_agent(user_prompt: str, max_turns: int = 4):
    print(f"\n=== NEW AGENT TASK ===")
    print(f"User Request: {user_prompt}")
    print("-" * 60)
    
    messages = [
        {
            "role": "system", 
            "content": (
                "You are a clinical AI assistant. Use the provided tools to solve the user's request. "
                "CRITICAL RULES: "
                "1. Call ONE tool at a time. "
                "2. Once a tool returns the information you need, DO NOT call it again. Immediately provide the Final Answer. "
                "3. If a calculation is required based on a protocol, search ONCE, read the numbers, calculate ONCE, then provide the Final Answer. "
                "Stop using tools as soon as you have the answer."
            )
        },
        {"role": "user", "content": user_prompt}
    ]
    
    for turn in range(max_turns):
        response = client.chat.completions.create(
            model="meta/llama-3.1-8b-instruct",
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0.0
        )
        
        response_message = response.choices[0].message
        
        if response_message.tool_calls:
            print(f"\n[AGENT LOG - Turn {turn + 1}] 🧠 Agent decided to use a tool.")
            tool_call = response_message.tool_calls[0]
            
            messages.append({
                "role": "assistant",
                "content": response_message.content or "",
                "tool_calls": [{
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments
                    }
                }]
            })
            
            tool_result = execute_tool_call(tool_call)
            
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": tool_call.function.name,
                "content": str(tool_result)
            })
            
        else:
            print(f"\n[AGENT LOG - Turn {turn + 1}] 🧠 Agent generating final answer...")
            print("-" * 60)
            print(f"Final Answer:\n{response_message.content}")
            break
    else:
        # Fallback: If the loop finishes without breaking, force it to answer based on what it knows
        print(f"\n[AGENT LOG] ⚠️ Agent hit max turns ({max_turns}) without completing. Forcing output.")
        print("-" * 60)
        
        # Remove tools from the request to force a standard text completion
        force_response = client.chat.completions.create(
            model="meta/llama-3.1-8b-instruct",
            messages=messages,
            temperature=0.0
        )
        print(f"Final Answer:\n{force_response.choices[0].message.content}")

# 5. Interactive Execution
if __name__ == "__main__":
    run_agent("What is the protocol for administering tPA?")
    run_agent("If a patient needs 3 doses of 250mg, what is the total mg required?")
    run_agent("Based on the pediatric fever protocol, what is the maximum mg dosage for a child who weighs 20 kg?")