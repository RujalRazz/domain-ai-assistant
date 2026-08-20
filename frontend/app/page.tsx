'use client';

import { useState } from 'react';

interface Source {
  content: string;
  [key: string]: unknown;
}

interface RagResponse {
  answer: string;
  sources: Source[];
}

interface EvaluationMetrics {
  groundedness: number;
  relevance: number;
  refusal_accuracy: number;
  reasoning: string;
}

interface EvaluationItem {
  question: string;
  answer: string;
  metrics: EvaluationMetrics;
}

export default function Dashboard() {
  const [query, setQuery] = useState('');
  const [response, setResponse] = useState<RagResponse | null>(null);
  const [evalData, setEvalData] = useState<EvaluationItem[] | null>(null);
  const [loading, setLoading] = useState(false);

  const handleSearch = async () => {
    setLoading(true);
    try {
      const res = await fetch('http://127.0.0.1:8000/api/rag', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: query }),
      });
      const data: RagResponse = await res.json();
      setResponse(data);
    } catch (error) {
      console.error('Failed to fetch RAG response:', error);
    } finally {
      setLoading(false);
    }
  };

  const handleRunEvaluation = async () => {
    setLoading(true);
    try {
      const res = await fetch('http://127.0.0.1:8000/api/evaluate', {
        method: 'POST'
      });
      const data = await res.json();
      setEvalData(data.results);
    } catch (error) {
      console.error('Failed to run evaluation suite:', error);
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="p-8 max-w-4xl mx-auto space-y-8 font-sans">
      <h1 className="text-3xl font-bold">Nemotron Clinical Assistant Dashboard</h1>

      {/* Task 3 & 4 Interface */}
      <section className="p-6 border rounded-xl shadow-sm bg-gray-400 space-y-4">
        <h2 className="text-xl font-semibold">Clinical Assistant Query</h2>
        <div className="flex gap-2">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Ask a medical query..."
            className="flex-1 p-2 border rounded-lg"
          />
          <button onClick={handleSearch} disabled={loading} className="px-4 py-2 bg-blue-600 text-white rounded-lg">
            {loading ? 'Processing...' : 'Run RAG'}
          </button>
        </div>
        {response && (
          <div className="p-4 bg-gray-50 rounded-lg space-y-2">
            <p className="font-medium">Response:</p>
            <p className="text-gray-800">{response.answer}</p>
          </div>
        )}
      </section>

      {/* Task 5 Metrics Dashboard */}
      <section className="p-6 border rounded-xl shadow-sm bg-gray-600 space-y-4">
        <div className="flex justify-between items-center">
          <h2 className="text-xl font-semibold">Task 5: Evaluation Benchmark</h2>
          <button onClick={handleRunEvaluation} className="px-4 py-2 bg-green-600 text-white rounded-lg">
            Run Evaluation Suite
          </button>
        </div>
        {evalData && (
          <div className="space-y-4">
            {evalData.map((item: EvaluationItem, idx: number) => (
              <div key={idx} className="p-4 border rounded-lg text-sm space-y-1">
                <p className="font-bold">Q: {item.question}</p>
                <div className="flex gap-4 text-xs font-mono text-gray-600">
                  <span>Groundedness: {item.metrics.groundedness}</span>
                  <span>Relevance: {item.metrics.relevance}</span>
                </div>
                <p className="text-gray-500 italic">{item.metrics.reasoning}</p>
              </div>
            ))}
          </div>
        )}
      </section>
    </main>
  );
}