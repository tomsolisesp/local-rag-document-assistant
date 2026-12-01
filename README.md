# Coffee Manual Assistant

Ask a question about the Oster PrimaLatte BVSTEM6601 in English or Spanish. The local web app searches the official manual, generates an answer with Qwen and shows the supporting excerpt with a clickable PDF page. Model inference runs on your computer.

> **How do I make a large cappuccino?** Press the cappuccino button twice. [Check PDF page 25](https://www.osterlatino.com/manuales/cafeteras_espresso/BVSTEM6601.pdf#page=25).

## Run on macOS

Prerequisites include Python 3.11 or newer, curl and llama.cpp. Tested on Apple Silicon with llama.cpp build 9550. The launcher uses CPU inference. Allow approximately 2 GB of disk space and internet access on first run.

```bash
brew install llama.cpp
git clone https://github.com/tomsolisesp/coffee-manual-assistant.git
cd coffee-manual-assistant
./run.sh
```

Open **http://127.0.0.1:8787** when the launcher prints the address. The first run downloads two models, checks their SHA-256 hashes and indexes the PDF. Subsequent runs reuse the index and model files. Leave the terminal open while using the app. Press Ctrl+C to stop. The application uses local ports 8787, 18086 and 18087.

## How a question becomes an answer

| Step | Implementation |
| --- | --- |
| Read | Extract text with pypdf from each PDF page separately. The original 43-page manual produced 193 passages. Diagram pixels are outside the index. |
| Index | Store up to 100 words per passage, with a 20-word overlap, a page number and a multilingual E5 embedding. |
| Search | Rank passages by BM25 keyword overlap and E5 cosine similarity. Combine the top 20 from each list using reciprocal rank fusion. Pass the best five to the generator. |
| Answer | Qwen2.5-1.5B-Instruct receives the question and retrieved passages. It returns a brief answer, a passage ID and a supporting quote. |
| Cite | The application looks for the exact quote in the retrieved text and links to its actual PDF page. It withholds the answer if it cannot verify a quote. If the generated answer is too short to stand alone, it displays the verified excerpt. |

The link uses the page position in the PDF viewer. The manual repeats instructions in several languages, so equivalent answers can point to different pages.

## Check the results

With the app running, open a second terminal in the repository:

```bash
.venv/bin/python rag.py ask "¿Cómo preparo un cappuccino grande?"
.venv/bin/python evaluate.py
```

The evaluation runs the actual embedding and generation models. It checks two answerable prompts for the expected page and instruction, and two unsupported prompts for abstention. [Recorded run](examples/evaluation.json). Four hand-written cases establish a smoke test. Exact quote matching verifies where a passage came from, but the answer may still misinterpret it. Inspect the quote when precision matters.

## Explore the code

- [rag.py](rag.py) implements ingestion, embedding, retrieval and generation.
- [app.py](app.py) serves the [web interface](index.html) on localhost.
- [PDF walkthrough](https://colab.research.google.com/github/tomsolisesp/coffee-manual-assistant/blob/main/pdf-to-cards.ipynb) shows how one page becomes overlapping passages.
- [Original retrieval baseline](https://colab.research.google.com/github/tomsolisesp/coffee-manual-assistant/blob/main/manual-search.ipynb) evaluates BM25 on five manually curated notes.

The launcher fetches model weights from [Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) and the [multilingual E5 GGUF conversion](https://huggingface.co/rodion-m/multilingual-e5-small-gguf). The [source manual](https://www.osterlatino.com/manuales/cafeteras_espresso/BVSTEM6601.pdf) is downloaded from Oster. Weights, manual text and the generated index stay outside version control, apart from short evidence excerpts in the evaluation.
