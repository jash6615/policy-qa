"""Page-aware BM25 retrieval (pure Python, no extra dependencies).

Pages are split into smaller chunks (so a small LLM gets focused passages), but every
chunk keeps its original doc + page, which is what citations use.
The index is built in memory on every run (about a second for this corpus),
so there is no cache file that could be stale or missing on another machine.
"""
import math
import re
from collections import Counter

STOPWORDS = frozenset(
    "a an the and or of to in on for is are was be been by with as at it its this that "
    "these those from my i me do does can could will would if when what which who how "
    "any am have has had not no".split()
)
TOKEN = re.compile(r"\w+", re.UNICODE)


def _stem(w: str) -> str:
    """Very light stemming so 'rooms'/'room' and 'covered'/'covers' match."""
    for suffix in ("ing", "ed", "es", "s"):
        if len(w) > len(suffix) + 3 and w.endswith(suffix):
            return w[: -len(suffix)]
    return w


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


# A line that starts a new clause: "15)", "4.17.2.", "(a)", "b." ...
CLAUSE_START = re.compile(r"^\s*(\d+(\.\d+){0,3}[.)]|\([a-z0-9]{1,3}\)|[a-z][.)])\s+\S")


def chunk_page(text: str, max_chars: int = 1000, min_chars: int = 500) -> list[str]:
    """Split a page into chunks of up to `max_chars`. We prefer to cut where a new numbered clause
    starts (once the chunk has at least `min_chars`), so two different rules, such as 'approve in
    one hour' and 'discharge in three hours', do not share a chunk. Lines are never split.
    Sizes were chosen by measurement: with chunks of ~600 chars, a decisive one-line note could rank
    too low to be retrieved, because BM25 favours short chunks that repeat the query words."""
    chunks, current = [], ""
    for line in text.split("\n"):
        starts_clause = len(current) >= min_chars and CLAUSE_START.match(line)
        if current and (starts_clause or len(current) + len(line) + 1 > max_chars):
            chunks.append(current.strip())
            current = ""
        current += line + "\n"
    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if c]


class Retriever:
    def __init__(self, records: list[dict], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.chunks = []  # {"doc", "page", "text"}
        for r in records:
            for piece in chunk_page(r["text"]):
                self.chunks.append({"doc": r["doc"], "page": r["page"], "text": piece})

        self.tf = [Counter(tokenize(c["text"])) for c in self.chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg_len = sum(self.len) / max(len(self.len), 1)
        df = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(self.chunks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def search(self, query: str, k: int = 5, docs: set[str] | None = None) -> list[dict]:
        """Top-k chunks, best first. `docs` optionally restricts search to those PDF filenames."""
        q_tokens = [t for t in tokenize(query) if t in self.idf]
        results = []
        for i, chunk in enumerate(self.chunks):
            if docs is not None and chunk["doc"] not in docs:
                continue
            tf, norm = self.tf[i], self.k1 * (1 - self.b + self.b * self.len[i] / self.avg_len)
            score = sum(
                self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in q_tokens if t in tf
            )
            if score > 0:
                results.append((score, i))
        results.sort(key=lambda x: -x[0])
        return [{**self.chunks[i], "score": round(s, 3)} for s, i in results[:k]]