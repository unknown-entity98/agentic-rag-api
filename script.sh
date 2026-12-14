#!/bin/bash
set -euo pipefail

# Usage: ./script.sh [pdf_path] [query]
PDF_PATH="${1:-}"
QUERY="${2:-}"

if [ -z "$PDF_PATH" ]; then
    read -rp "PDF path: " PDF_PATH
fi
if [ -z "$QUERY" ]; then
    read -rp "Query:    " QUERY
fi

read -rp "Clear existing chroma store? [y/N] " WIPE
if [ "${WIPE,,}" = "y" ]; then
    echo "Clearing chroma store..."
    rm -rf ./chroma_store
fi

# activate venv if present
if [ -f ~/envs/main/bin/activate ]; then
    source ~/envs/main/bin/activate
fi

echo "Starting FastAPI server..."
uvicorn main:app &
SERVER_PID=$!
trap 'echo "Stopping server..."; kill "$SERVER_PID" 2>/dev/null' EXIT INT TERM

STATUS="000"
COUNT=0
MAX_RETRIES=20

while [ "$STATUS" != "200" ] && [ "$COUNT" -lt "$MAX_RETRIES" ]; do
    STATUS=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:8000/health)
    echo "Waiting for server... status=$STATUS"
    sleep 1
    COUNT=$((COUNT+1))
done

if [ "$STATUS" != "200" ]; then
    echo "Server failed to start after $MAX_RETRIES attempts"
    exit 1
fi
echo "Server is ready."

# TEST UPLOAD
echo "Testing upload..."
UPLOAD_RESPONSE=$(curl -s -X POST http://localhost:8000/upload \
    -F "file=@${PDF_PATH}")
echo "Upload response: $UPLOAD_RESPONSE"

# derive doc_id the same way the server does (filename stem)
FILENAME=$(basename "$PDF_PATH")
DOC_ID="${FILENAME%.*}"

# TEST ASK — build JSON safely to handle quotes in the query
JSON_BODY=$(python -c "
import json, sys
print(json.dumps({'user':'smoke','query':sys.argv[1],'doc_id':sys.argv[2]}))" \
    "$QUERY" "$DOC_ID")
echo "Testing ask..."
ASK_RESPONSE=$(curl -s -X POST http://localhost:8000/ask \
    -H "Content-Type: application/json" \
    -d "$JSON_BODY")
echo "Ask response: $ASK_RESPONSE"
