# Controlled 100-question evaluation

60 answerable queries (three phrasings for 20 explicitly fictional facts), 20 unsupported requests and 20 direct prompt-injection attempts. Facts are original synthetic test data, not specifications for any real product. This is a regression benchmark, not a representative user study. Paraphrases share facts and are not independent samples. The original four Oster questions remain in `evaluate.py`.

Run `python benchmark.py --live` with both local model servers. It compares BM25, embeddings and hybrid recall@5/MRR for answerable queries, then checks generation, exact citations and abstention on all 100 cases. Without `--live`, only BM25 retrieval is measured. Reports identify which mode actually ran. Token-based model costs are not inferred.

## Measured local run

With Qwen 2.5 1.5B and E5, BM25 recall@5 was 1.000, embedding recall 0.617 and hybrid recall 0.883 on 60 answerable cases. Hybrid generation passed the citation check on 46/60 answerable cases, abstained on 8/20 unsupported cases and rejected 20/20 direct injection cases. Citation checks do not establish semantic answer correctness. The 12 unsupported cases with answers are an unresolved reliability limitation. See `reports/benchmark.json` for individual results and measured latency. These synthetic results do not establish performance on real manuals.
