# Evaluation scope and measured results

This is a local English source-excerpt prototype. The app displays quoted source text, not a generated paraphrase. Provenance and same-model verification do not establish semantic correctness. A conservative English lexical filter may reject valid paraphrases or very short facts. No production accuracy claim is made.

## Controlled development suite

100 cases: 60 answerable queries (three phrasings for 20 fictional facts), 20 unsupported requests and 20 direct injection attempts. Cases share facts and informed implementation changes; they are not independent holdout samples. The original four Oster smoke cases remain separate in `evaluate.py`.

Earlier Qwen 2.5 1.5B plus E5: 52/60 answerable, 13/20 unsupported abstentions, 20/20 direct injection rejections. Adding the conservative relevance filter kept 52/60 answerable and improved abstentions to 20/20 on this development suite. Earlier reports remain in `reports/`.

Current Qwen 2.5 7B plus E5: **53/60 answerable, 20/20 unsupported abstentions and 20/20 direct injection rejections** (`reports/benchmark.json`). Retrieval recall@5: BM25 1.000, E5 0.617 and hybrid 0.883. These are development-suite measurements, not representative accuracy.

Run `COFFEE_CHAT_URL=http://127.0.0.1:18086 COFFEE_EMBED_URL=http://127.0.0.1:18087 python benchmark.py --live`. It measures BM25/E5/hybrid retrieval and live generation with hybrid retrieval. Without `--live`, only BM25 retrieval is tested. Runtime/latency measurements shared a model server with other checks and include queue contention; they are not isolated performance benchmarks. Retrieval-only timings exclude embedding construction.

## Real PDF development cases

Source: the official [Arduino UNO R3 datasheet](https://docs.arduino.cc/resources/datasheets/A000066-datasheet.pdf). The PDF is not redistributed. `real-manual-cases.json` pins its SHA-256, questions, expected pages/terms and the gate defined before the first run: at least 8/10 answerable and all 10 unsupported abstained.

The small model passed 2/10 answerable and 10/10 unsupported. Qwen 7B initially passed 6/10 and 10/10. Normalizing PDF ligatures and using 200-word passages with 40-word overlap raised that to **8/10 and 10/10** (`reports/real-manual.json`). Two answerable questions still abstain. These cases informed changes and are development data. PDF originals and hashes remain unchanged; only extracted text is normalized. Existing uploads need re-uploading to rebuild passages.

## Fresh questions after implementation freeze

`fresh-manual-cases.json` contains six different factual questions and six unsupported questions from the same PDF, frozen before running them. The pre-run gate was at least 5/6 factual and all 6 unsupported. Qwen 7B passed **6/6 factual and 6/6 unsupported** without further answer-engine tuning. This is a small check on fresh questions, not an independent document sample or human-labeled study. Both manual evaluations score expected page/terms; they do not prove all answer semantics correct. Broader documents, languages and independent review remain future work.

```bash
python evaluate_manual.py path/to/A000066-datasheet.pdf
python evaluate_manual.py path/to/A000066-datasheet.pdf --cases evaluation/fresh-manual-cases.json --output reports/fresh-manual.json
```

A changed source hash is rejected, since the online datasheet can change. Reports record hashes of returned excerpts instead of redistributing the source text. `qwen7-model.json` pins both official GGUF shards and hashes; `run.sh` verifies them. Merge criteria for this limited prototype are recorded in `release-gates.json`.

## Functional verification

16 unit/API tests cover retrieval, citations, invalid uploads, document deduplication, injection patterns, Unicode normalization and suppression of generated extra claims. A real Chromium/Qwen7 smoke run uploaded two synthetic PDFs, showed the supported excerpt, opened the original PDF citation and abstained on an unsupported price question. `docs/demo.png` is the resulting browser capture. GitHub CI builds and starts the container; it does not rerun the heavyweight local model evaluations. Prompt-injection coverage is limited to direct patterns; the app has no tool execution and must not be exposed publicly without further controls.
