"use client";

import { useEffect, useState } from "react";
import { FEATURES, type HistoryItem } from "@/lib/types";

const EXAMPLE = [0.2, 0.8, 0.1, 0.2, 0.6, 0.85, 0.7, 0.7, 0.3, 0.3, 0.3];

export default function Home() {
  const [question, setQuestion] = useState("");
  const [usePrediction, setUsePrediction] = useState(false);
  const [location, setLocation] = useState(0);
  const [features, setFeatures] = useState<number[]>(EXAMPLE);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/history").then((r) => r.json()).then(setHistory).catch(() => {});
  }, []);

  async function ask(q = question) {
    if (!q.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(usePrediction ? { question: q, location, features } : { question: q }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error);
      setHistory((h) => [data, ...h]);
      setQuestion("");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main>
      <header>
        <h1>Water Quality Assistant</h1>
        <p className="muted">Predict water pH from water-quality measurements and ask questions, with answers grounded in cited sources.</p>
      </header>

      <section className="card">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            ask();
          }}
        >
          <input
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="e.g. At what dissolved oxygen level do fish get stressed?"
          />
          <button disabled={loading || !question.trim()}>{loading ? "Thinking…" : "Ask"}</button>
        </form>

        <div className="chips">
          {["What pH is safe for drinking water?", "Why does pH rise during the day?", "What does high conductivity mean?"].map(
            (q) => (
              <button key={q} className="chip" onClick={() => ask(q)} disabled={loading}>
                {q}
              </button>
            ),
          )}
        </div>

        <label className="toggle">
          <input type="checkbox" checked={usePrediction} onChange={(e) => setUsePrediction(e.target.checked)} />
          Include a pH prediction from sensor readings
        </label>

        {usePrediction && (
          <div className="sensors">
            <label>
              Location
              <input type="number" min={0} max={36} value={location} onChange={(e) => setLocation(Number(e.target.value))} />
            </label>
            {FEATURES.map((name, i) => (
              <label key={name}>
                {name}
                <input
                  type="number"
                  step="0.01"
                  value={features[i]}
                  onChange={(e) => setFeatures((f) => f.map((v, j) => (j === i ? Number(e.target.value) : v)))}
                />
              </label>
            ))}
            <p className="muted small">Values are normalized (0 to 1), as in the training data.</p>
          </div>
        )}

        {error && <p className="error">{error}</p>}
      </section>

      <section>
        {history.map((item) => (
          <article key={item.id} className="card answer">
            <p className="q">{item.question}</p>
            {item.prediction && <p className="prediction">{item.prediction}</p>}
            <p>{item.answer}</p>
            {item.sources.length > 0 && (
              <p className="muted small">Sources: {item.sources.join(", ")}</p>
            )}
          </article>
        ))}
        {history.length === 0 && <p className="muted center">No questions yet.</p>}
      </section>
    </main>
  );
}
