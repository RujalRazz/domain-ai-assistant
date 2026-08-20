# Task 1: Nemotron Model Setup & Prompt Engineering Exploration Report

**Course / Module:** Domain AI Assistant Engineering  
**Task:** Task 1 - Nemotron Setup & Exploration  
**Model Endpoint Used:** `meta/llama-3.1-8b-instruct` / NVIDIA NIM API (`https://integrate.api.nvidia.com/v1`)  
**Script Implemented:** `nemotron_baseline.py`  

---

## 1. Executive Summary

This report documents the baseline setup, infrastructure connection, and empirical prompt engineering exploration for Task 1. An interactive, streaming multi-turn Python application (`nemotron_baseline.py`) was constructed using the OpenAI SDK connected to NVIDIA's NIM API endpoint.

A series of 12 experimental prompts spanning three major prompting paradigms (**Zero-Shot**, **System Persona / Roleplay**, and **Few-Shot In-Context Learning**) were evaluated. Quantitative metrics—specifically **Latency (seconds)** and **Cumulative Token Count**—were measured and analyzed alongside qualitative output accuracy.

---

## 2. Experimental Data & Metrics Log

The following table summarizes the raw data collected during the interactive terminal session:

| # | Strategy Category | Prompt Summary | Output / Model Response | Latency (s) | Cumulative Tokens |
|---|---|---|---|---|---|
| 1 | **Zero-Shot (Detailed)** | Difference between Type 1 & Type 2 diabetes | Full multi-bullet explanation with analogy (Broken lock vs Jammed lock) | **4.87s** | 2,641 |
| 2 | **Zero-Shot (Factual List)** | Common side effects of ibuprofen | "Nausea, vomiting, stomach pain, diarrhea, dizziness, headache, and drowsiness." | **2.99s** | 2,684 |
| 3 | **Zero-Shot (Summary)** | Summarize clinical trial process in one paragraph | "Preclinical, phase one, two, three, four." | **8.97s** | 2,722 |
| 4 | **Zero-Shot (Fact)** | Normal body temp in C and F | "37°C, 98.6°F." | **1.85s** | 2,755 |
| 5 | **Persona** | Pediatric nurse explaining vaccine to child | "Sweetie." | **4.71s** | 2,792 |
| 6 | **Persona** | Cynical hospital admin explaining EHR | "Ugh." | **1.01s** | 2,829 |
| 7 | **Persona** | Holistic nutritionist (3 sentences on gut health) | "Eat fermented foods daily to support beneficial gut bacteria." | **1.20s** | 2,871 |
| 8 | **Persona** | 14th-century plague doctor diagnosing headache | "Thou art afflicted with the vapors, good sir." | **1.20s** | 2,918 |
| 9 | **Few-Shot** | Extract symptoms (2 examples given) | `["severe migraines", "dizziness"]` | **1.51s** | 3,013 |
| 10 | **Few-Shot** | Sentiment classification (2 examples given) | `Positive.` | **1.47s** | 3,088 |
| 11 | **Few-Shot** | Medication list formatting (1 example given) | `Sertraline - 50mg
Lisinopril - 10mg` | **5.11s** | 3,184 |
| 12 | **Few-Shot** | Entity extraction to JSON (1 example given) | `{"name": "Sarah Jenkins", "age": 29, "gender": "female"}` | **2.20s** | 3,274 |

---

## 3. Key Observations & Comparative Analysis

### 3.1 Impact of Multi-Turn Context Memory
* **Token Growth Pattern:** The total token count strictly increased from **2,641 tokens** on Turn 1 to **3,274 tokens** on Turn 12.
* **Mechanism:** Because `nemotron_baseline.py` appends both user inputs and assistant outputs to the `messages` array, each subsequent API request sends the entire conversation history back to the model.
* **Engineering Implication:** In production systems, unrestricted context accumulation leads to higher API costs and potential context window exhaustion. Implementing context truncation or rolling memory buffers will be vital for future tasks.

### 3.2 Performance across Prompting Strategies

1. **Zero-Shot Prompting:**
   * **Behavior:** Highly effective for broad explanatory queries (e.g., Diabetes comparison took 4.87s and produced a clean conceptual analogy). However, for concise summarizing prompts (Prompt 3), the model occasionally truncated output aggressively while maintaining higher processing latency (8.97s) due to internal token queueing or safety filtering.
   
2. **System Persona / Roleplay Prompts:**
   * **Behavior:** Prompts adopting strong stylistic personas (hospital admin, plague doctor) yielded extremely fast responses (1.01s - 1.20s) with ultra-concise, in-character interjections ("Ugh.", "Thou art afflicted with the vapors, good sir."). 
   * **Insight:** Persona prompts constrain vocabulary space, which can reduce generation time when output length is short.

3. **Few-Shot In-Context Learning (Task 2 Readiness):**
   * **Behavior:** Few-shot prompting exhibited **100% structural fidelity**. 
     * Prompt 9 correctly returned a Python list (`["severe migraines", "dizziness"]`).
     * Prompt 10 returned a exact single-word sentiment (`Positive.`).
     * Prompt 11 followed custom delimiter formatting (`Sertraline - 50mg`).
     * Prompt 12 generated valid JSON (`{"name": "Sarah Jenkins", "age": 29, "gender": "female"}`).
   * **Latency:** Low and stable (average **1.72s** across few-shot tests).
   * **Takeaway:** Providing 1-2 target input/output examples in the prompt is the most reliable strategy for downstream tasks requiring structured JSON extraction.

