"""
Compare chunking strategies on a PDF.

Usage:
    python eval_chunking.py path/to/doc.pdf                  # MiniLM embeddings (what the API uses)
    python eval_chunking.py path/to/doc.pdf --embedder tfidf # no model download needed
    python eval_chunking.py path/to/doc.pdf --no-qa          # structural metrics only (any PDF)
    python eval_chunking.py path/to/doc.pdf --auto-qa        # LLM generates questions from the PDF

Metrics
  answer_intact  % of questions whose answer text appears whole inside ONE chunk
                 (embedder-independent: measures whether the chunker cut the answer in half)
  hit@1 / hit@3  % of questions where the top-k retrieved chunks contain the answer
  clean_end      % of chunks ending on . ! ?   (sentence boundary respected)
  clean_start    % of chunks NOT starting lowercase (didn't begin mid-sentence)

The chunkers are read from main.py via ast so this script does not import FastAPI,
ChromaDB, Groq etc.
"""
import argparse
import ast
import json
import re
import statistics as st
from pathlib import Path

from pypdf import PdfReader

# (question, text that must appear, lowercased, in a retrieved chunk). Written against
# the ProofFlow AI MVP Product Document - swap these when you change the PDF.
QUESTIONS = [
    ("What principle does the document give for how blockchain should be used?",
     "proof, not storage"),
    ("What does Fablo do in the MVP?",
     "generate and run a local fabric network from a configuration file"),
    ("What sensitivity level must a generated report inherit?",
     "highest sensitivity level of its source documents"),
    ("What is an Auditor not allowed to do?",
     "read-only role"),
    ("What is the permission-aware retrieval rule for the AI system?",
     "never retrieve first and filter later"),
    ("Which ledger event is logged when a final hash is locked?",
     "versionadded / finalhashlocked"),
    ("Which file types can be uploaded?",
     "pdf, docx and txt"),
    ("What must stay human-approved in the MVP?",
     "high-risk actions must stay human-approved"),
    ("Which role cannot modify ledger records?",
     "cannot modify ledger records or change policy rules unless also an admin"),
    ("What happens to a report built from one confidential contract and two internal policies?",
     "becomes confidential by default"),
]


def chunk_text_v0(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
    """The ORIGINAL chunker: packs PDF line breaks up to chunk_size (overlap ignored)."""
    chunks, current = [], ""
    for line in text.split("\n"):
        if len(current) + len(line) > chunk_size:
            chunks.append(current)
            current = ""
        current += line + "\n"
    if current.strip():
        chunks.append(current)
    return chunks


def load_chunkers(main_py: str):
    src = Path(main_py).read_text()
    ns = {"re": re}
    for node in ast.parse(src).body:
        is_seps = isinstance(node, ast.Assign) and any(
            getattr(t, "id", "") == "_RECURSIVE_SEPS" for t in node.targets)
        is_fn = isinstance(node, ast.FunctionDef) and node.name in ("chunk_text", "chunk_text_recursive")
        if is_seps or is_fn:
            exec(ast.get_source_segment(src, node), ns)
    return ns["chunk_text"], ns["chunk_text_recursive"]


def norm(s: str) -> str:
    return " ".join(s.lower().split())


def make_retriever(kind: str):
    if kind == "minilm":
        from sentence_transformers import SentenceTransformer
        import numpy as np
        model = SentenceTransformer("all-MiniLM-L6-v2")

        def rank(query, chunks):
            e = model.encode([query] + chunks, normalize_embeddings=True)
            return list(np.argsort(-(e[1:] @ e[0])))
        return rank

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np

    def rank(query, chunks):
        v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(chunks + [query])
        sims = cosine_similarity(v.transform([query]), v.transform(chunks))[0]
        return list(np.argsort(-sims))
    return rank


def evaluate(name, chunks, rank, questions=None):
    if questions is None:
        questions = QUESTIONS
    flat = [norm(c) for c in chunks]
    intact = sum(any(a in c for c in flat) for _, a in questions)
    h1 = h3 = 0
    for q, a in questions:
        order = rank(q, chunks)
        h1 += a in flat[order[0]]
        h3 += any(a in flat[i] for i in order[:3])
    n = len(questions)
    L = [len(c) for c in chunks]
    return {
        "strategy": name, "chunks": len(chunks), "mean_chars": int(st.mean(L)),
        "min_chars": min(L), "max_chars": max(L),
        "clean_end": round(100 * sum(c.rstrip()[-1] in ".!?" for c in chunks) / len(chunks)),
        "clean_start": round(100 * sum(not c.lstrip()[0].islower() for c in chunks) / len(chunks)),
        "answer_intact": round(100 * intact / n),
        "hit@1": round(100 * h1 / n), "hit@3": round(100 * h3 / n),
    }


def auto_generate_questions(text: str, n: int = 10) -> list[tuple[str, str]]:
    """Ask the LLM to produce (question, answer_substring) pairs from the PDF text."""
    import os
    from groq import Groq
    from dotenv import load_dotenv
    load_dotenv()
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    model  = os.getenv("MODEL_NAME")
    sample = text[:6000]  # first ~6k chars as context
    prompt = (
        f"Here is the start of a document:\n\n{sample}\n\n"
        f"Generate {n} factual question-answer pairs about this document. "
        "Each answer must be a SHORT phrase (3-10 words) that appears VERBATIM (lowercased) in the document. "
        "Reply ONLY with lines in the format: Q: <question> | A: <exact_phrase>"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    pairs = []
    for line in resp.choices[0].message.content.splitlines():
        if "Q:" in line and "| A:" in line:
            q_part, a_part = line.split("| A:", 1)
            q = q_part.replace("Q:", "").strip()
            a = a_part.strip().lower()
            if a and a in norm(text):
                pairs.append((q, a))
    if not pairs:
        raise SystemExit("auto-qa: LLM returned no valid pairs — try --no-qa instead")
    return pairs


def evaluate_no_qa(name, chunks):
    """Structural metrics only — no retrieval needed."""
    L = [len(c) for c in chunks]
    return {
        "strategy": name, "chunks": len(chunks), "mean_chars": int(st.mean(L)),
        "min_chars": min(L), "max_chars": max(L),
        "clean_end":   round(100 * sum(c.rstrip()[-1] in ".!?" for c in chunks) / len(chunks)),
        "clean_start": round(100 * sum(not c.lstrip()[0].islower() for c in chunks) / len(chunks)),
        "answer_intact": "n/a", "hit@1": "n/a", "hit@3": "n/a",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--main", default=str(Path(__file__).with_name("main.py")))
    ap.add_argument("--embedder", choices=["minilm", "tfidf"], default="minilm")
    ap.add_argument("--json", help="write results to this file")
    ap.add_argument("--no-qa",   action="store_true", help="structural metrics only, skip retrieval eval")
    ap.add_argument("--auto-qa", action="store_true", help="use LLM to generate questions from the PDF")
    args = ap.parse_args()

    pages = [p.extract_text() for p in PdfReader(args.pdf).pages]
    text  = "\n\n".join(p for p in pages if p)
    full  = norm(text)

    sentence, recursive = load_chunkers(args.main)
    strategies = [
        ("v0 line-packed (original)", chunk_text_v0(text, 500, 50)),
        ("sentence-aware 500/50",     sentence(text, 500, 50)),
        ("sentence-aware 500/120",    sentence(text, 500, 120)),
        ("recursive 500/50",          recursive(text, 500, 50)),
    ]

    if args.no_qa:
        results = [evaluate_no_qa(n, c) for n, c in strategies]
        cols = ["strategy", "chunks", "mean_chars", "clean_end", "clean_start"]
        print(f"structural metrics only (--no-qa)")
    else:
        questions = QUESTIONS
        if args.auto_qa:
            print("Generating questions from PDF via LLM…")
            questions = auto_generate_questions(text)
            print(f"Generated {len(questions)} valid Q&A pairs")
        else:
            missing = [a for _, a in questions if a not in full]
            if missing:
                raise SystemExit(
                    f"answers not found in the PDF text (fix QUESTIONS or use --no-qa / --auto-qa):\n"
                    + "\n".join(f"  {a}" for a in missing)
                )
        rank    = make_retriever(args.embedder)
        results = [evaluate(n, c, rank, questions) for n, c in strategies]
        for r in results:
            r["embedder"] = args.embedder
        cols = ["strategy", "chunks", "mean_chars", "clean_end", "clean_start",
                "answer_intact", "hit@1", "hit@3"]
        print(f"embedder: {args.embedder}   questions: {len(questions)}")

    print(" | ".join(cols))
    for r in results:
        print(" | ".join(str(r[c]) for c in cols))
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
