#!/bin/bash

if [ -d "./chroma_store" ]; then
    echo "Clearing the chroma store... "
    rm -rf ./chroma_store
fi

echo "Starting FastAPI server..."
source ~/envs/main/bin/activate
uvicorn main:app &
SERVER_PID=$!
sleep 3

STATUS="000"
COUNT=0
MAX_RETRIES=20

while [ "$STATUS" != 200 ] && [ $COUNT -lt $MAX_RETRIES ]; do
    STATUS=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:8000/health)
    echo "Waiting for server ...  status=$STATUS"
    sleep 1
    COUNT=$((COUNT+1))
done

if [ "$STATUS"=="200" ]; then
    echo "Server is ready."
else
    echo "Server failed to start after $MAX_RETRIES attempts"
    kill $SERVER_PID
    exit 1
fi


# TEST UPLOAD
echo "Testing upload..."
UPLOAD_RESPONSE=$(curl -s -X POST http://localhost:8000/upload \
  -F "file=@/mnt/c/Users/DELL/Desktop/1. Sameer COE.pdf")
echo "Upload response: $UPLOAD_RESPONSE"

# TEST ASK
echo "Testing ask..."
ASK_RESPONSE=$(curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"user":"sam","query": "which university is the student enrolled in and what is the OSHC expiry date?","doc_id":"1. Sameer COE"}')
echo "Ask response: $ASK_RESPONSE"

# TODO: kill the server
kill $SERVER_PID
