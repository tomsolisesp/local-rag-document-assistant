"""Local-only API; never deploy publicly without authentication and quotas."""

import logging, os, time, uuid
from pathlib import Path
from threading import RLock
from urllib.error import URLError
from fastapi import FastAPI, UploadFile, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Literal
from .core import retrieve, embed, answer
from .store import Store

log = logging.getLogger("document_assistant")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=600)
    mode: Literal["bm25", "embeddings", "hybrid"] = "bm25"


def create_app(store=None, encoder=embed, generator=answer):
    app = FastAPI(title="Local document assistant", version="0.1.0")
    store = store or Store(os.getenv("DOCUMENT_DATA", ".document-data"))
    vector_cache = {}
    cache_lock = RLock()

    @app.middleware("http")
    async def timing(request: Request, call_next):
        start = time.perf_counter()
        rid = uuid.uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        log.info(
            "request_id=%s method=%s status=%s elapsed_ms=%.2f",
            rid,
            request.method,
            response.status_code,
            (time.perf_counter() - start) * 1000,
        )
        return response

    @app.get("/")
    def home():
        return FileResponse(Path(__file__).parents[1] / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "documents": len(store.documents())}

    @app.get("/documents")
    def documents():
        return [
            {k: v for k, v in d.items() if k != "passages"} for d in store.documents()
        ]

    @app.get("/documents/{document_id}")
    def document(document_id: str):
        if len(document_id) != 64 or any(
            c not in "0123456789abcdef" for c in document_id
        ):
            raise HTTPException(404, "Document not found")
        path = store.root / (document_id + ".pdf")
        if not path.exists():
            raise HTTPException(404, "Document not found")
        return FileResponse(path, media_type="application/pdf")

    @app.post("/documents", status_code=201)
    def upload(file: UploadFile):
        try:
            result = store.add(
                file.file.read(10 * 1024 * 1024 + 1), file.filename or "document.pdf"
            )
            with cache_lock:
                vector_cache.clear()
            return {k: v for k, v in result.items() if k != "passages"}
        except Exception as exc:
            log.info("pdf_rejected type=%s", type(exc).__name__)
            raise HTTPException(
                400, "Could not read PDF. Use a text PDF up to 10 MB and 300 pages."
            ) from exc

    @app.post("/ask")
    def ask(q: Question):
        if not q.question.strip():
            raise HTTPException(422, "Question cannot be blank")
        start = time.perf_counter()
        passages = store.passages()
        vectors = query = None
        try:
            if q.mode != "bm25" and passages:
                url = os.getenv("COFFEE_EMBED_URL", "http://127.0.0.1:18087")
                key = tuple(p.id for p in passages)
                with cache_lock:
                    if key not in vector_cache:
                        vector_cache.clear()
                        vector_cache[key] = [
                            v
                            for i in range(0, len(passages), 4)
                            for v in encoder(
                                ["passage: " + p.text for p in passages[i : i + 4]], url
                            )
                        ]
                    vectors = vector_cache[key]
                query = encoder(["query: " + q.question], url)[0]
            hits = retrieve(
                passages, q.question, q.mode, vectors=vectors, query_vector=query
            )
            result = generator(
                q.question, hits, os.getenv("COFFEE_CHAT_URL", "http://127.0.0.1:18086")
            )
            return {
                **result,
                "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
                "retrieval_mode": q.mode,
            }
        except (URLError, TimeoutError, ConnectionError):
            raise HTTPException(503, "Start the local model service and try again")
        except (KeyError, ValueError, IndexError, TypeError):
            raise HTTPException(502, "The model service returned an invalid response")

    return app


app = create_app()
