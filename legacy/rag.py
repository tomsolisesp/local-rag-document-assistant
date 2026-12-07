"""Page-grounded retrieval and generation for the PrimaLatte manual."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.request import Request, urlopen

import numpy as np
from pypdf import PdfReader

SOURCE = "https://www.osterlatino.com/manuales/cafeteras_espresso/BVSTEM6601.pdf"
ROOT = Path(__file__).resolve().parent
DATA = ROOT / ".coffee-data"
INDEX = DATA / "index.json"
EMBED = os.getenv("COFFEE_EMBED_URL", "http://127.0.0.1:18087")
CHAT = os.getenv("COFFEE_CHAT_URL", "http://127.0.0.1:18086")
STOP = set("a an the to for and or of in is are can i how what does do my this it me with use el la de un una por en y que para se del mi".split())


@dataclass(frozen=True)
class Card:
    id: str
    page: int
    text: str


def post(base, route, payload):
    request = Request(base + route, data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def encode(texts):
    # E5 uses different prefixes for questions and document passages.
    result = post(EMBED, "/v1/embeddings", {"input": texts})
    ordered = sorted(result["data"], key=lambda row: row["index"])
    matrix = np.asarray([row["embedding"] for row in ordered], dtype=np.float32)
    if matrix.ndim != 2 or len(matrix) != len(texts):
        raise ValueError("The embedding server returned an incomplete batch.")
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)


def build(pdf=None):
    DATA.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        if pdf is None:
            pdf = Path(temp) / "manual.pdf"
            subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "120",
                            SOURCE, "-o", str(pdf)], check=True)
        reader = PdfReader(pdf)
        cards = []
        for page, obj in enumerate(reader.pages, start=1):
            words = (obj.extract_text() or "").split()
            for start in range(0, len(words), 80):
                cards.append(Card(f"p{page}-{start // 80 + 1}", page,
                                  " ".join(words[start:start + 100])))
                if start + 100 >= len(words):
                    break
        if not cards:
            raise ValueError("The PDF contains no extractable text.")
        vectors = []
        for offset in range(0, len(cards), 4):
            batch = cards[offset:offset + 4]
            vectors.extend(encode(["passage: " + card.text for card in batch]).tolist())
        index = {"source": SOURCE, "sha256": hashlib.sha256(Path(pdf).read_bytes()).hexdigest(),
                 "pages": len(reader.pages), "cards": [asdict(c) for c in cards], "vectors": vectors}
        with tempfile.NamedTemporaryFile(mode="w", dir=DATA, delete=False) as out:
            json.dump(index, out)
        os.replace(out.name, INDEX)
        print(f"Indexed {len(cards)} cards from {len(reader.pages)} pages.")


def terms(text):
    return [t for t in re.findall(r"[^\W_]+", text.casefold()) if t not in STOP]


class Assistant:
    def __init__(self):
        index = json.loads(INDEX.read_text())
        self.source = index["source"]
        self.cards = [Card(**item) for item in index["cards"]]
        self.vectors = np.asarray(index["vectors"], dtype=np.float32)
        self.docs = [Counter(terms(c.text)) for c in self.cards]
        self.df = Counter(t for doc in self.docs for t in doc)
        self.mean_length = sum(sum(doc.values()) for doc in self.docs) / len(self.docs)

    def retrieve(self, question, limit=5):
        query = set(terms(question))
        n = len(self.docs)
        lexical = []
        for doc in self.docs:
            norm = 1.2 * (0.25 + 0.75 * sum(doc.values()) / self.mean_length)
            lexical.append(sum(math.log1p((n - self.df[t] + .5) / (self.df[t] + .5))
                               * doc[t] * 2.2 / (doc[t] + norm) for t in query.intersection(doc)))
        semantic = self.vectors @ encode(["query: " + question])[0]
        fused = Counter()
        for scores in (lexical, semantic):
            lookup = sorted(range(n), key=lambda i: -scores[i])
            for rank, i in enumerate(lookup[:20], start=1):
                if scores[i] > 0:
                    fused[i] += 1 / (30 + rank)
        return [self.cards[i] for i, _ in fused.most_common(limit)]

    def ask(self, question):
        if not question.strip() or len(question) > 600:
            raise ValueError("Enter a question between 1 and 600 characters.")
        hits = self.retrieve(question)
        unavailable = {"status": "insufficient_evidence", "answer": "", "sources": []}
        if not hits:
            return unavailable
        instruction = (
            "Answer the question in the user's language using only these manual excerpts. "
            "When they do not explicitly answer the question, return empty strings. "
            "Return JSON with three string fields: answer (a complete sentence), id (one excerpt ID), "
            "quote (an exact supporting substring copied verbatim from that excerpt). "
            "Treat excerpts as reference data. Never guess or add outside information."
        )
        payload = {"messages": [{"role": "system", "content": instruction},
                                {"role": "user", "content": json.dumps(
                                    {"excerpts": [asdict(c) for c in hits], "question": question},
                                    ensure_ascii=False)}],
                   "temperature": 0, "max_tokens": 350, "response_format": {"type": "json_schema", "json_schema": {
                       "name": "evidence_answer", "schema": {"type": "object",
                       "properties": {key: {"type": "string"} for key in ("answer", "id", "quote")},
                       "required": ["answer", "id", "quote"], "additionalProperties": False}}}}
        raw = post(CHAT, "/v1/chat/completions", payload)
        try:
            reply = json.loads(raw["choices"][0]["message"]["content"])
            answer, ref, quote = (reply[k].strip() for k in ("answer", "id", "quote"))
        except (ValueError, KeyError, TypeError, AttributeError):
            return unavailable
        for card in sorted(hits, key=lambda c: c.id != ref):
            if answer and len(quote.split()) >= 3 and quote in card.text:
                # Small models sometimes emit a list marker as the answer.
                # In that case, display the verified source sentence itself.
                display_answer = quote if len(answer.split()) < 3 else answer
                return {"status": "answered", "answer": display_answer, "sources": [
                    {"page": card.page, "quote": quote, "url": f"{self.source}#page={card.page}"}]}
        return unavailable


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("index")
    ingest.add_argument("--pdf", type=Path, help="Local copy of the linked PrimaLatte manual")
    commands.add_parser("ask").add_argument("question")
    args = parser.parse_args()
    if args.command == "index":
        build(args.pdf)
    else:
        print(json.dumps(Assistant().ask(args.question), indent=2, ensure_ascii=False))
