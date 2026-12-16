# Agentic RAG Chatbot — FastAPI

A retrieval-augmented generation (RAG) chatbot that lets you upload PDFs and ask questions about them. Built with FastAPI, ChromaDB, Sentence Transformers, and Groq.

---

## Features

- **PDF upload** — parse, chunk, embed, and store in a persistent ChromaDB vector store
- **Agentic routing** — queries are routed to either document retrieval or direct LLM answers
- **Chat UI** — built-in web interface served at `/`
- **API docs** — Swagger UI at `/docs`

---

## Quick start (local)

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Set environment variables**

```bash
cp .env.example .env
# Edit .env and fill in GROQ_API_KEY and MODEL_NAME
```

**3. Run the server**

```bash
uvicorn main:app --reload
```

Open `http://localhost:8000` to use the chat UI.

---

## Quick start (Docker)

```bash
# Build
docker build -t rag-chatbot .

# Run (mounts a local chroma store so data persists between runs)
docker run -p 8000:8000 \
    --env-file .env \
    -v $(pwd)/chroma_store:/app/chroma_store \
    rag-chatbot
```

Open `http://localhost:8000`.

---

## Smoke test

```bash
chmod +x script.sh
./script.sh path/to/doc.pdf "your question here"
```

The script prompts for the PDF path and query if not passed as arguments, starts a local server, uploads the PDF, and runs a test query.

---

## API endpoints

| Method | Path          | Description                          |
|--------|---------------|--------------------------------------|
| GET    | `/`           | Chat UI                              |
| GET    | `/health`     | Health check                         |
| GET    | `/documents`  | List uploaded document IDs           |
| POST   | `/upload`     | Upload a PDF (multipart/form-data)   |
| POST   | `/ask`        | Ask a question (JSON body)           |
| GET    | `/docs`       | Swagger / OpenAPI UI                 |

**POST /ask** body:
```json
{
  "user": "alice",
  "query": "What is the main topic?",
  "doc_id": "my-doc"   // optional — scopes retrieval to one document
}
```

---

## Chunking experiments

Four chunkers compared on one PDF (28 k characters, 500-char target).

![Chunking comparison](docs/chunking_comparison.png)

### Strategies

| Strategy | How it works |
|---|---|
| **v0 line-packed** | Splits on `\n`, packs lines until the chunk hits 500 chars. Overlap is ignored. This is the original baseline. |
| **sentence-aware 500/50** | Collapses PDF line-wraps, then splits on sentence boundaries (`. ! ?`). Packs sentences up to 500 chars; seeds the next chunk with the trailing sentences that fit in 50 chars. |
| **sentence-aware 500/120** | Same as above with a wider 120-char overlap — more context repetition between chunks, useful for longer answers that span sentence groups. |
| **recursive 500/50** | Tries the coarsest boundary first (paragraph breaks `\n\n`), falls back to sentences, then words, then characters if a piece is still over 500 chars. Overlap is by whole pieces at whatever level was used. |

| Strategy | Chunks | Mean size | End on `. ! ?` | Start mid-sentence | Hit@3 (TF-IDF) |
|---|---|---|---|---|---|
| v0 line-packed (original) | 61 | 463 | 31% | 18% | 60% |
| sentence-aware 500/50 | 63 | 452 | 98% | 5% | 60% |
| sentence-aware 500/120 | 75 | 449 | 99% | 5% | 60% |
| recursive 500/50 | 70 | 406 | 73% | 4% | 60% |

**Takeaway:** sentence-aware chunking fixes the original's main flaw (only 31% of chunks ended on a sentence boundary; now 98%). Retrieval quality is bounded by the word-matching retriever, not the chunker — all four strategies plateau at the same Hit@3.

Re-run with the real MiniLM embedder:

```bash
python eval_chunking.py path/to/doc.pdf --json docs/chunking_results_minilm.json
python plot_chunking.py docs/chunking_results_minilm.json docs/chunking_comparison.png
```
