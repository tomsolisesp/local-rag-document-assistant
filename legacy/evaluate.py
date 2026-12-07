"""Run a small end-to-end diagnostic against the real local models."""
import json
import re
import sys
from rag import Assistant

# Equivalent pages in the Spanish, English and Portuguese sections are accepted.
CASES = [
    ("How do I make a large cappuccino?", {11, 25, 39}, r"twice|two|2"),
    ("¿Cuántas veces debo presionar el botón de capuchino para una taza grande?",
     {11, 25, 39}, r"dos|2"),
    ("How much caffeine is in a double espresso?", set(), ""),
    ("What is the machine's Wi-Fi password?", set(), ""),
]

def main():
    assistant = Assistant()
    rows = []
    for question, pages, pattern in CASES:
        result = assistant.ask(question)
        if pages:
            passed = (result["status"] == "answered"
                      and result["sources"][0]["page"] in pages
                      and bool(re.search(pattern, result["answer"], re.I)))
        else:
            passed = result["status"] == "insufficient_evidence"
        rows.append({"question": question, "pass": passed, **result})
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return int(not all(row["pass"] for row in rows))

if __name__ == "__main__":
    sys.exit(main())
