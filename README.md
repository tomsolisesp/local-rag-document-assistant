# Coffee Manual Assistant

Can a shopper find the right coffee-machine instruction by asking a question in their own words? This first experiment searches five English evidence notes from the Oster PrimaLatte BVSTEM6601 manual and links each result to its source page.

[Run the notebook in Google Colab](https://colab.research.google.com/github/tomsolisesp/coffee-manual-assistant/blob/main/manual-search.ipynb) · [Read the original manual](https://www.osterlatino.com/manuales/cafeteras_espresso/BVSTEM6601.pdf)

## Try it

Run all cells, change the example question to “How do I make a double espresso?” and run that cell again. Then try “How much caffeine is in a double espresso?” The two questions share keywords, but only one has an answer in the indexed notes.

## First experiment

A BM25 keyword search ranks notes about pods, brewing readiness, espresso shots, milk foam and cappuccino sizes. A matching result displays the note and a source link. This version runs without an API key.

| Check | Result |
| --- | --- |
| Expected instruction ranked first for a covered question | 9 of 10 |
| Search returned no candidate for an unsupported question | 2 of 5 |

These 15 hand-written questions are a small diagnostic set. Three unsupported questions still retrieved a superficially relevant note. The next experiment will compare keyword and semantic retrieval across three manuals and test when to withhold an answer. Source-grounded answer generation comes after that comparison.
