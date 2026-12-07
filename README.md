# Local RAG document assistant

[![Tests](https://github.com/tomsolisesp/local-rag-document-assistant/actions/workflows/tests.yml/badge.svg?branch=codex%2Fportfolio-improvements-2026-12-07)](https://github.com/tomsolisesp/local-rag-document-assistant/actions/workflows/tests.yml)

Ask questions across multiple text PDFs using local Qwen generation, keyword retrieval, multilingual embeddings or hybrid search. Every displayed answer is a source excerpt tied to its document and page, checked for exact text, lexical relevance and model support. Generated paraphrases are not displayed. A verified quote establishes provenance, not semantic correctness.

## Run on macOS

Install Python 3.11+ and llama.cpp (`brew install llama.cpp`), then run `./run.sh`. The launcher downloads checksum-verified Qwen and E5 models, starts with an empty library, and opens an API at http://127.0.0.1:8787. Add further PDFs from the library panel. The first run requires internet access and roughly 5.2 GB for Qwen 2.5 7B Q4_K_M and E5 weights. The measured machine had 24 GB RAM; requirements and speed vary with context size and backend.

For an existing local model server:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
pip install -r requirements-dev.txt
export COFFEE_CHAT_URL=http://127.0.0.1:18086
export COFFEE_EMBED_URL=http://127.0.0.1:18087
python app.py
python -m pytest -q
python benchmark.py --live
```

## Architecture

```mermaid
flowchart LR
 A[PDF uploads] --> B[Page extraction and overlapping passages]
 B --> C[Content-addressed local collection]
 Q[Question] --> D[BM25 / E5 / reciprocal-rank fusion]
 C --> D
 D --> E[Local Qwen structured response]
 E --> F[Quote and support checks]
 F --> G[Answer with PDF page / abstention]
```

`document_assistant/core.py` handles retrieval and answer validation; `store.py` stores each document with its SHA-256 and page passages; `api.py` serves FastAPI and the reading interface. Passages normalize Unicode compatibility characters such as PDF ligatures; the uploaded PDF bytes and content hash remain unchanged. Existing libraries must re-upload their PDFs to rebuild their extracted passages. The relevance filter is conservative and English-oriented; multilingual retrieval does not imply multilingual answer quality. The original CLI remains in `rag.py`; the previous web app and evaluator are preserved in `legacy/`.

## API

- `GET /health`, `GET /documents`: service and library state.
- `POST /documents`: multipart PDF upload (10 MB, 300 pages; no OCR).
- `GET /documents/{sha256}`: the original uploaded PDF.
- `POST /ask`: question and `bm25`, `embeddings` or `hybrid` mode.
- `/docs`: interactive API schema.

Structured request logs contain request IDs, status and elapsed time, not document text or user questions. Embeddings are cached per collection in memory; uploading a document invalidates the cache. Run one worker because the local file collection uses process-local locks.

## Evaluation and limitations

The [100-question controlled benchmark](evaluation/README.md) uses explicitly fictional documents and labels. It compares recall@5 and reciprocal rank, measures latency, and checks citations/abstention with actual local model calls when `--live` is supplied. The original four Oster smoke cases are retained separately. Reports distinguish controlled tests from real-document performance; no production accuracy guarantee is implied.

Question and document injection checks cover common direct patterns only. They are defense in depth, not a complete prompt-injection defense. The model has no tool execution, filesystem or secret access. Scanned PDFs, very large documents and hostile PDF parsing are outside the supported local-demo threat model. Do not expose the service publicly without authentication, quotas and isolated PDF processing.

## Container

`docker build -t document-assistant .` then `docker run --rm -p 127.0.0.1:8787:8787 -v document-data:/data -e COFFEE_CHAT_URL=http://host.docker.internal:18086 -e COFFEE_EMBED_URL=http://host.docker.internal:18087 document-assistant`. Model servers run separately and must be reachable from the container. Container execution must be verified on a Docker-equipped host.

Model and document rights remain separate: [Qwen](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF), [E5 conversion](https://huggingface.co/rodion-m/multilingual-e5-small-gguf). Uploaded documents and weights are not committed.

## Interface preview

![Actual local reading interface](docs/interface.png)

Captured from the running local app in Chrome with an empty library.

## Demonstration

![Live answer from two synthetic PDFs](docs/demo.png)

Upload the two original fictional PDFs in `examples/demo-library/` and ask when to replace the water filter. The Chrome demonstration returned the supported interval and a working PDF page citation. This is a functional smoke demonstration, not a real-manual benchmark. The prototype is evaluated separately on controlled questions and a real PDF; see the measured results and remaining limits in `evaluation/README.md`.
