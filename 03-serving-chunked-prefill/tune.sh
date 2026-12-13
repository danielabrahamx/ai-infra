#!/usr/bin/env bash
# NOT YET RUN. Restarts vLLM per setting and runs loadtest.py. Writes tune_results.jsonl.
set -euo pipefail
OUT=tune_results.jsonl; : > "$OUT"
URL="http://localhost:${PORT:-8000}"
for cfg in "0 32768" "1 512" "1 1024" "1 2048" "1 4096" "1 8192"; do
  set -- $cfg
  CHUNKED=$1 MAX_BATCHED=$2 bash launch_vllm.sh & PID=$!
  trap 'kill "$PID" 2>/dev/null || true' EXIT
  until python -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)' "$URL/health" 2>/dev/null; do
    kill -0 "$PID" || exit 1
    sleep 10
  done
  python loadtest.py --url "$URL" --model "${MODEL:-meta-llama/Llama-3.1-70B-Instruct}" --label "chunked=$1,B=$2" >> "$OUT"
  kill $PID; wait $PID 2>/dev/null || true
  trap - EXIT
done
