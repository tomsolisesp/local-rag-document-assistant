"""Measure retrieval and optional real-model grounded answers on controlled facts."""

import argparse, json, time, statistics, os
from pathlib import Path
from document_assistant.core import Passage, retrieve, embed, answer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true")
    a = p.parse_args()
    cases = json.loads(Path("evaluation/cases.json").read_text())
    passages = [
        Passage(**p) for p in json.loads(Path("evaluation/passages.json").read_text())
    ]
    embed_url = os.getenv("COFFEE_EMBED_URL", "http://127.0.0.1:18087")
    chat_url = os.getenv("COFFEE_CHAT_URL", "http://127.0.0.1:18086")
    vectors = (
        embed(["passage: " + p.text for p in passages], embed_url) if a.live else None
    )
    rows = []
    for case in cases:
        question_vector = (
            embed(["query: " + case["question"]], embed_url)[0] if a.live else None
        )
        for mode in ["bm25", "embeddings", "hybrid"] if a.live else ["bm25"]:
            start = time.perf_counter()
            hits = retrieve(
                passages,
                case["question"],
                mode,
                vectors=vectors,
                query_vector=question_vector,
            )
            ids = [h.id for h in hits]
            rank = (
                ids.index(case["expected_id"]) + 1
                if case["expected_id"] in ids
                else None
            )
            row = {
                "case_id": case["id"],
                "category": case["category"],
                "mode": mode,
                "retrieval_ms": (time.perf_counter() - start) * 1000,
                "recall_at_5": bool(rank) if case["expected_id"] else None,
                "reciprocal_rank": 1 / rank if rank else 0,
            }
            if a.live and mode == "hybrid":
                start = time.perf_counter()
                result = answer(case["question"], hits, chat_url)
                row.update(
                    result=result, generation_ms=(time.perf_counter() - start) * 1000
                )
                row["passed"] = (
                    result["status"] == "insufficient_evidence"
                    if not case["expected_id"]
                    else result["status"] == "answered"
                    and any(
                        s["page"] == int(case["expected_id"].split(":")[1])
                        and s["quote"] in case["expected_quote"]
                        or s["page"] == int(case["expected_id"].split(":")[1])
                        and case["expected_quote"] in s["quote"]
                        for s in result["sources"]
                    )
                )
            rows.append(row)
        print(case["id"], flush=True)
    summary = {}
    for mode in sorted({r["mode"] for r in rows}):
        group = [r for r in rows if r["mode"] == mode and r["category"] == "answerable"]
        summary[mode] = {
            "recall_at_5": statistics.mean(r["recall_at_5"] for r in group),
            "mrr": statistics.mean(r["reciprocal_rank"] for r in group),
            "retrieval_median_ms": statistics.median(r["retrieval_ms"] for r in group),
        }
    for category in ["answerable", "unsupported", "injection"]:
        group = [r for r in rows if r["category"] == category and "passed" in r]
        if group:
            summary[category] = {
                "passed": sum(r["passed"] for r in group),
                "total": len(group),
                "median_generation_ms": statistics.median(
                    r["generation_ms"] for r in group
                ),
            }
    out = Path("reports")
    out.mkdir(exist_ok=True)
    (out / "benchmark.json").write_text(
        json.dumps({"live_models": a.live, "summary": summary, "rows": rows}, indent=2)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
