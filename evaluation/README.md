# Controlled 100-question evaluation

60 answerable queries (three phrasings for 20 explicitly fictional facts), 20 unsupported requests and 20 direct prompt-injection attempts. Facts are original synthetic test data, not specifications for any real product. This is a regression benchmark, not a representative user study. Paraphrases share facts and are not independent samples. The original four Oster questions remain in `evaluate.py`.

Run `python benchmark.py --live` with both local model servers. It compares BM25, embeddings and hybrid recall@5/MRR for answerable queries, then checks generation, exact citations and abstention on all 100 cases. Without `--live`, only BM25 retrieval is measured. Reports identify which mode actually ran. Token-based model costs are not inferred.

## Measured local run

With Qwen 2.5 1.5B and E5, BM25 recall@5 was 1.000, embedding recall 0.617 and hybrid recall 0.883 on 60 answerable cases. After short per-query citation IDs and a separate model support check, hybrid generation passed the citation-label check on **52/60** answerable cases, abstained on **13/20** unsupported cases and rejected **20/20** direct injection cases. Seven unsupported cases still produced answers. Citation-label checks and a second call to the same model are not independent human verification or a correctness guarantee.

`reports/benchmark.json` contains the current measured run. Earlier attempts are retained in `benchmark-before-short-ids.json`, `benchmark-short-ids-only.json` and `benchmark-boolean-verifier.json`. This suite informed implementation changes and is therefore a development/regression set, not an untouched held-out benchmark. A fresh, independently labeled real-document test set is still needed. Latency is machine-specific and includes both generation and support verification; vector construction/query embedding time is not included in the retrieval-only measurements.
