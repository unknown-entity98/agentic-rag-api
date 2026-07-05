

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
