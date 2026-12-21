#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/engine"
PORT="${PORT:-8848}"
echo "启动 CETV 文稿 Agent → http://localhost:$PORT"
python3 server.py
