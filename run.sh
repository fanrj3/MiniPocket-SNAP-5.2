#!/bin/bash

# Start Intent Server if not running
# Check if Intent server is already running
if ./intent status | grep -q "running"; then
    echo "Intent server is already running."
else
    echo "Starting Intent server..."
    ./intent start
fi

# Start SD API (Assuming user handles this or it's already running, but I'll add a comment)
# python /data2/frj/nlp-if/SD/api_server.py & 

# Start MiniPocket SNAP 5.2
cd "/data2/frj/nlp-if/MiniPocket SNAP 5.2"
uvicorn app:app --host 0.0.0.0 --port 8000