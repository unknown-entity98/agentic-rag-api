

# Agentic RAG chatbot that is made with FastAPI


## This  is V1!

feat: complete RAG pipeline v1 with bash smoke test

- line-aware chunking replacing character-based
- doc_id metadata filtering in ChromaDB
- conditional routing bypass when doc_id provided
- automated smoke test: health check + upload + ask


### Automated Testing
Make sure to give the script sufficient permission -> `chmod +x script.sh`

Then run it!


### Next Step:
1. Then create neat UI (for now, make it similar to the [Agent Chat UI](https://agentchat.vercel.app/?apiUrl=http://localhost:2024&assistantId=agent))
2. Update automate to ask user for custom file location and query. Currently, its set to the author's tested file and location.


## Chunking experiments

Four chunkers compared on one PDF (ProofFlow AI MVP document, 28k characters, 500-char chunks).

![Chunking comparison](docs/chunking_comparison.png)

| Strategy | Chunks | Mean size | End on `. ! ?` | Start mid-sentence | Answer kept whole | Hit@3 (TF-IDF) |
|---|---|---|---|---|---|---|
| v0 line-packed (original) | 61 | 463 | 31% | 18% | 100% | 60% |
| sentence-aware 500/50 | 63 | 452 | 98% | 5% | 100% | 60% |
| sentence-aware 500/120 | 75 | 449 | 99% | 5% | 100% | 60% |
| recursive 500/50 | 70 | 406 | 73% | 4% | 100% | 60% |

**What this shows**
- Sentence-aware chunking fixes the original's real flaw: only 31% of its chunks ended on a sentence boundary, 98% do now.
- Recursive splitting did not beat it on this PDF. pypdf output has almost no blank-line paragraph breaks (18 in 28k characters), so there is little structure for it to use. It should be re-tested on DOCX/Markdown.
- Retrieval did not separate the strategies. The same 4 of 10 questions fail for all of them. They are paraphrases ("what is an Auditor not allowed to do?" vs the text "Read-only role") that a word-matching retriever misses, so that is a retriever limit, not a chunking effect.

**Caveats**
- One document and 10 hand-written questions. Treat the differences as directional.
- The retrieval column uses a TF-IDF stand-in because the MiniLM model was not downloadable where this was run. Re-run with the real embedder:

```bash
python eval_chunking.py path/to/doc.pdf --json docs/chunking_results_minilm.json
python plot_chunking.py docs/chunking_results_minilm.json docs/chunking_comparison.png
```

`eval_chunking.py` reads the chunkers straight from `main.py`; edit `QUESTIONS` at the top when you change the PDF.
