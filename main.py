from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse
from pathlib import Path
from pypdf import PdfReader
from pydantic import BaseModel, Field
from typing import Annotated
from groq import Groq, APIError
from dotenv import load_dotenv
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
import chromadb
import os, psutil, time, re

load_dotenv()

_ef = DefaultEmbeddingFunction()
_jobs: dict = {}  # doc_id -> {"status": "processing"|"done"|"error", ...}

@asynccontextmanager
async def lifespan(app: FastAPI):
    _ef(["warmup"])  # pre-load ONNX model so first upload doesn't pay the download cost
    yield

app = FastAPI(lifespan=lifespan)
llm_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL_NAME = os.getenv("MODEL_NAME")
dbclient = chromadb.PersistentClient(path = './chroma_store')


# create dir for files if needed
os.makedirs('uploads', exist_ok = True)

# defining the basemodels for requests and responses
class QueryRequest(BaseModel):
    user: str
    query: Annotated[str, Field(min_length=1)]
    doc_id: str | None = None

class QueryResponse(BaseModel):
    ans: str

@app.get('/', response_class=HTMLResponse)
def serve_ui():
    return open('static/index.html').read()

@app.get('/documents')
def list_documents():
    try:
        collection = dbclient.get_or_create_collection('documents')
        result = collection.get(include=['metadatas'])
        doc_ids = sorted({m['doc_id'] for m in result['metadatas']})
    except Exception:
        doc_ids = []
    return {'documents': doc_ids}

@app.get('/health')
def check_status():
    return {"status": "ok"}

# helper functions
def route_query(query: str) -> str:
    model_resp = llm_client.chat.completions.create(
         model = MODEL_NAME,
        messages = [{'role': 'system', 'content':'you are a decision router. given a user query, decide if answering it requires retrieving information from uploaded documents. say YES if the query asks about specific documents, files, summaries, or domain-specific content. say NO if it is general knowledge. respond with only YES or NO.'},
        {'role':'user','content':query}]
)
    return model_resp.choices[0].message.content.strip().upper()


# retrieve_and_answer() function
def retrieve_and_answer(query: str, llm_client, doc_id: str | None = None, n_results: int = 3) -> str:
    """
    Creating the retrieval function to get the context about the files referenced.
    """
    collection = dbclient.get_or_create_collection("documents")
    q_embed = embed_chunks([query])[0]
    n_results = 5 # say top 5 results
    if doc_id:
        res= collection.query(query_embeddings = [q_embed], n_results = n_results, where = {'doc_id':doc_id}) 
    else:
        res= collection.query(query_embeddings = [q_embed], n_results = n_results) 
    print(res['metadatas'])
    print(res['documents'][0])
    context = " ".join(res['documents'][0])
    print("CONTEXT:", context[:500])
    response = llm_client.chat.completions.create(
        model = MODEL_NAME, messages = [
            {'role':'system', 'content':f'you are a helpful assistant who will use this context to answer the queries : {context}'},
            {'role':'user','content':query}
        ]
    )
    return response.choices[0].message.content.strip()


def answer_directly(query: str) -> str:
    response = llm_client.chat.completions.create(
        model = MODEL_NAME,
        messages = [
            {'role':'system', 'content': 'you are a helpful assistant who answers in the simplest way'},
            {'role':'user', 'content': query}
        ]
    )
    return response.choices[0].message.content


# query function
@app.post('/ask')
def ask_question(request: QueryRequest) -> QueryResponse:
    try:
        if request.doc_id is not None:
            answer = retrieve_and_answer(request.query, llm_client, request.doc_id)
        else:
            decision = route_query(request.query)
            print(f'Query:{request.query} --> decision: {decision}')
            if 'YES' in decision:
                answer = retrieve_and_answer(request.query, llm_client, request.doc_id)
            elif 'NO' in decision:
                answer = answer_directly(request.query)
            else:
                answer = answer_directly(request.query)
    except APIError as e:
        raise HTTPException(status_code=502, detail=f"LLM API error: {e.message}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return QueryResponse(ans=answer)


def _embed_and_store(chunks: list[str], doc_id: str) -> None:
    try:
        embeddings = embed_chunks(chunks)
        store_in_chromadb(chunks, embeddings, doc_id=doc_id)
        _jobs[doc_id] = {"status": "done", "chunks": len(chunks)}
    except Exception as e:
        _jobs[doc_id] = {"status": "error", "error": str(e)}


# uploading endpoints
@app.post('/upload')
async def upload_document(file: UploadFile, background_tasks: BackgroundTasks):
    if not file.filename or not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    safe_name = Path(file.filename).name
    file_path = Path('uploads') / safe_name
    contents = await file.read()
    with open(file_path, 'wb') as f:
        f.write(contents)
    text = parse_pdf(str(file_path))
    if not text.strip():
        raise HTTPException(status_code=400, detail="PDF is empty or could not be read")
    doc_id = Path(safe_name).stem
    chunks = chunk_text(text)
    _jobs[doc_id] = {"status": "processing", "chunks": len(chunks)}
    background_tasks.add_task(_embed_and_store, chunks, doc_id)
    return {'filename': safe_name, 'doc_id': doc_id, 'status': 'processing', 'chunks': len(chunks)}


@app.get('/documents/{doc_id}/status')
def get_document_status(doc_id: str):
    return _jobs.get(doc_id, {"status": "unknown"})


"""
now we work on creating the file parsing and chunking
"""

def parse_pdf(file_path: str) -> str:
    """
    This function utilises the PdfReader library to parse the pages of the given pdf
    """
    if not file_path:
        return "Error parsing pdf"
    reader = PdfReader(file_path)
    pages = [page.extract_text() for page in reader.pages if page.extract_text() != None]
    return "\n\n".join(pages)


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
    """
    Sentence-aware chunking with sentence-level overlap.
    Sentences are packed into chunks of up to chunk_size characters. Each new chunk is
    seeded with the trailing sentences of the previous one (up to chunk_overlap chars).
    A single sentence longer than chunk_size is kept whole rather than dropped.
    """
    # collapse PDF line wraps / double spaces, then split after . ! ? without eating them
    sentences = re.split(r'(?<=[.!?])\s+', " ".join(text.split()))
    sentences = [s for s in sentences if s]

    chunks, current = [], []

    for s in sentences:
        if current and len(" ".join(current + [s])) > chunk_size:
            chunks.append(" ".join(current))
            # seed next chunk with trailing sentences totalling <= chunk_overlap chars
            overlap, size = [], 0
            for prev in reversed(current):
                if size + len(prev) > chunk_overlap:
                    break
                overlap.insert(0, prev)
                size += len(prev) + 1
            current = overlap
        current.append(s)

    if current:
        chunks.append(" ".join(current))
    return chunks


# (regex to split on, string to rejoin with) - coarsest boundary first, "" = hard char split
_RECURSIVE_SEPS = [
    (r"\n\s*\n", "\n\n"),         # paragraphs
    (r"(?<=[.!?])\s+", " "),      # sentences (keeps the punctuation)
    (r"\s+", " "),                # words
    (None, ""),                   # characters (last resort)
]


def chunk_text_recursive(text: str, chunk_size: int = 500, chunk_overlap: int = 50,
                         _level: int = 0) -> list[str]:
    """
    Recursive splitting: try the coarsest boundary first (paragraph), pack the pieces up to
    chunk_size, and only descend to a finer boundary (sentence -> word -> char) for
    pieces that are still too big. Overlap is by whole pieces at the level being merged.
    """
    if _level == 0:
        # pypdf emits a hard \n at every visual line wrap, which is NOT a paragraph break:
        # turn lone newlines into spaces, keep blank-line paragraph breaks
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    # first level (at or below _level) that actually occurs in the text
    level = _level
    while level < len(_RECURSIVE_SEPS) - 1 and not re.search(_RECURSIVE_SEPS[level][0], text):
        level += 1
    pattern, joiner = _RECURSIVE_SEPS[level]

    if pattern is None:
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    parts = [p for p in re.split(pattern, text) if p.strip()]

    chunks, buf = [], []
    for p in parts:
        if len(p) > chunk_size:                      # piece too big: flush, then go finer
            if buf:
                chunks.append(joiner.join(buf))
                buf = []
            chunks.extend(chunk_text_recursive(p, chunk_size, chunk_overlap, level + 1))
            continue
        if buf and len(joiner.join(buf + [p])) > chunk_size:
            chunks.append(joiner.join(buf))
            seed, size = [], 0                       # trailing pieces up to chunk_overlap chars
            for prev in reversed(buf):
                if size + len(prev) > chunk_overlap:
                    break
                seed.insert(0, prev)
                size += len(prev) + len(joiner)
            while seed and len(joiner.join(seed + [p])) > chunk_size:
                seed.pop(0)
            buf = seed
        buf.append(p)
    if buf:
        chunks.append(joiner.join(buf))
    return chunks

def embed_chunks(chunks: list[str], batch_size: int = 8) -> list[list[float]]:
    out = []
    for i in range(0, len(chunks), batch_size):
        out.extend([e.tolist() for e in _ef(chunks[i:i + batch_size])])
    return out

# storing inside the vector store
def store_in_chromadb(chunks: list[str], embeddings: list[list[str]], doc_id: str):
    """
    Stores the chunks and embeddings inside the collection we create
    """
    collection =  dbclient.get_or_create_collection('documents')
    ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
    metadata = [
    {"doc_id": doc_id} for i in range(len(chunks))
    ]
    collection.upsert(documents = chunks, embeddings = embeddings, metadatas = metadata, ids = ids)
    return collection


'''

if __name__ == "__main__":
    process = psutil.Process(os.getpid())
    start = time.time()
    mem_before = process.memory_info().rss / (1024**2)

    text = parse_pdf("/mnt/c/Users/DELL/Downloads/Abstract_v2.pdf")
    chunks = chunk_text(text)
    embeddings = embed_chunks(chunks)
    collection = store_in_chromadb(chunks, embeddings, "test_doc")
    print("stored successfully")
    print(collection.count())
    answer = retrieve_and_answer("summarize the document", client)
    print(answer)
    mem_after = process.memory_info().rss / (1024 **2)
    print(f"Time: {time.time() - start:.2f}s")
    print(f"Memory delta: {mem_after - mem_before:.2f} MB")
'''
