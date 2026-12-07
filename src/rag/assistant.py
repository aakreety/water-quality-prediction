"""Question answering over the knowledge base + model predictions.

Uses Claude when ANTHROPIC_API_KEY is set; otherwise returns the retrieved passages
(offline mode), which is also what the tests use.
"""

import os

from .index import KnowledgeIndex

SYSTEM = (
    "You are a water quality assistant. Answer using only the provided context and model output. "
    "Cite sources as [file.md]. If the context does not contain the answer, say so. Keep answers under 150 words."
)


class WaterQualityAssistant:
    def __init__(self, index=None, client=None, model=None, min_score=0.05):
        self.index = index or KnowledgeIndex.from_folder()
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
        self.min_score = min_score
        if client is None and os.getenv("ANTHROPIC_API_KEY"):
            import anthropic

            client = anthropic.Anthropic()
        self.client = client

    def build_context(self, hits, prediction=None):
        parts = [f"[{c.source}] {c.section}: {c.text}" for c, _ in hits]
        if prediction is not None:
            parts.append(f"[model] {prediction}")
        return "\n\n".join(parts)

    def ask(self, question, prediction=None, k=3):
        hits = [(c, s) for c, s in self.index.search(question, k) if s >= self.min_score]
        if hits:  # drop weak matches that only share a generic word with the question
            hits = [(c, s) for c, s in hits if s >= 0.5 * hits[0][1]]
        if not hits and prediction is None:
            return {"answer": "I couldn't find anything about that in the knowledge base.", "sources": []}

        sources = sorted({c.source for c, _ in hits})
        context = self.build_context(hits, prediction)

        if self.client is None:  # offline mode: return the best passages
            answer = " ".join(f"{c.text} [{c.source}]" for c, _ in hits[:2])
            if prediction is not None:
                answer = f"Model output: {prediction}. {answer}"
            return {"answer": answer, "sources": sources, "mode": "offline"}

        msg = self.client.messages.create(
            model=self.model,
            max_tokens=400,
            system=SYSTEM,
            messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
        )
        return {"answer": msg.content[0].text, "sources": sources, "mode": "claude"}
