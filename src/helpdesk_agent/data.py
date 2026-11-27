"""Demo data: a SQLite CRM and a markdown knowledge base.

Both are small on purpose. The project is about the harness around the model,
not about the size of the dataset.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_DIR = ROOT / "knowledge"

CUSTOMERS = [
    ("ana@acme.com", "Ana Souza", "Acme Ltda", "growth", "active", 399),
    ("bruno@lojaboa.com.br", "Bruno Lima", "Loja Boa", "starter", "past_due", 99),
    ("carla@bigcorp.com", "Carla Mendes", "BigCorp", "enterprise", "active", 4800),
    ("diego@startup.io", "Diego Rocha", "Startup IO", "starter", "cancelled", 0),
]


def connect(path: str = ":memory:") -> sqlite3.Connection:
    """Opens the CRM database and seeds it if empty."""
    db = sqlite3.connect(path, check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS customers (
          email TEXT PRIMARY KEY, name TEXT, company TEXT,
          plan TEXT, status TEXT, mrr INTEGER
        );
        CREATE TABLE IF NOT EXISTS tickets (
          id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT NOT NULL,
          subject TEXT NOT NULL, priority TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    if db.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 0:
        db.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?)", CUSTOMERS)
        db.commit()
    return db


@dataclass(frozen=True)
class Chunk:
    source: str
    heading: str
    text: str


_WORD = re.compile(r"[a-z0-9]+")


_STOP = {"the", "a", "an", "is", "are", "do", "you", "your", "my", "i", "for", "to", "of", "and", "what", "which", "o", "a", "de", "da", "do", "e", "qual", "como"}


def _stem(word: str) -> str:
    """Crude suffix stripping so "refunds", "refunded" and "refund" match. Enough for a small KB."""
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def _tokens(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(text.lower()) if w not in _STOP]


class KnowledgeBase:
    """BM25 over markdown sections.

    A lexical index is deliberate: for a few dozen support articles it is exact,
    explainable and needs no embedding provider. Swapping in pgvector only means
    re-implementing `search`.
    """

    def __init__(self, directory: Path = KNOWLEDGE_DIR, k1: float = 1.5, b: float = 0.75):
        self.chunks: list[Chunk] = []
        for path in sorted(directory.glob("*.md")):
            heading, lines = path.stem, []
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("## "):
                    if lines:
                        self.chunks.append(Chunk(path.name, heading, " ".join(lines).strip()))
                    heading, lines = line[3:].strip(), []
                elif not line.startswith("# "):
                    lines.append(line)
            if lines:
                self.chunks.append(Chunk(path.name, heading, " ".join(lines).strip()))

        self.k1, self.b = k1, b
        self.docs = [Counter(_tokens(f"{c.heading} {c.text}")) for c in self.chunks]
        self.avg_len = sum(sum(d.values()) for d in self.docs) / max(len(self.docs), 1)
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, limit: int = 3) -> list[tuple[Chunk, float]]:
        terms = _tokens(query)
        scored = []
        for chunk, doc in zip(self.chunks, self.docs):
            length = sum(doc.values())
            score = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    score += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            if score > 0:
                scored.append((chunk, round(score, 3)))
        return sorted(scored, key=lambda x: x[1], reverse=True)[:limit]
