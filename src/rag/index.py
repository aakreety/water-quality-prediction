"""Chunk the knowledge base by section and index it with FAISS.

TF-IDF vectors keep the project lightweight and fully offline; the Embedder class
can be swapped for a sentence-embedding model without changing the rest.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class Chunk:
    source: str   # file name
    section: str  # "Title > Section"
    text: str


def load_chunks(folder="knowledge"):
    chunks = []
    for path in sorted(Path(folder).glob("*.md")):
        title, section, lines = path.stem, None, []
        for line in path.read_text().splitlines() + ["## "]:
            if line.startswith("# "):
                title = line[2:].strip()
            elif line.startswith("## "):
                if section and lines:
                    chunks.append(Chunk(path.name, f"{title} > {section}", " ".join(lines).strip()))
                section, lines = line[3:].strip(), []
            elif line.strip():
                lines.append(line.strip())
    return chunks


class Embedder:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)

    def fit(self, texts):
        self.vectorizer.fit(texts)
        return self

    def encode(self, texts):
        vecs = self.vectorizer.transform(texts).toarray().astype("float32")
        faiss.normalize_L2(vecs)  # inner product on unit vectors = cosine similarity
        return vecs


class KnowledgeIndex:
    def __init__(self, chunks):
        self.chunks = chunks
        # section title is included so short questions can match headings
        docs = [f"{c.section} {c.text}" for c in chunks]
        self.embedder = Embedder().fit(docs)
        vecs = self.embedder.encode(docs)
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)

    @classmethod
    def from_folder(cls, folder="knowledge"):
        return cls(load_chunks(folder))

    def search(self, query, k=3):
        query = re.sub(r"\bDO\b", "dissolved oxygen", query)  # common abbreviation in this domain
        scores, ids = self.index.search(self.embedder.encode([query]), k)
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]
