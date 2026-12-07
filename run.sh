#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
command -v llama-server >/dev/null || { echo "Install llama.cpp first (macOS: brew install llama.cpp)."; exit 1; }
mkdir -p .coffee-data
if [[ ! -x .venv/bin/python ]]; then python3 -m venv .venv; fi
if ! cmp -s requirements.txt .venv/coffee-requirements.txt; then
  .venv/bin/python -m pip install -q -r requirements.txt
  cp requirements.txt .venv/coffee-requirements.txt
fi
fetch_model() {
  local file=".coffee-data/$1"
  if [[ ! -f "$file" ]]; then
    curl -fL --retry 2 "$2" -o "$file.part"
    mv "$file.part" "$file"
  fi
  .venv/bin/python - "$file" "$3" <<'PY'
import hashlib, sys
with open(sys.argv[1], 'rb') as f:
    digest = hashlib.file_digest(f, 'sha256').hexdigest()
if digest != sys.argv[2]:
    sys.exit(f"Checksum mismatch. Remove {sys.argv[1]} and run again.")
PY
}
fetch_model qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/bb5d59e06d9551d752d08b292a50eb208b07ab1f/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db
fetch_model qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/bb5d59e06d9551d752d08b292a50eb208b07ab1f/qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf 539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a
fetch_model e5.gguf https://huggingface.co/rodion-m/multilingual-e5-small-gguf/resolve/main/multilingual-e5-small-fp32.gguf b3bf20a4ba914b630be1941dc3f5136cc99871d8fa2b402564a3b8752cf010c2
pids=()
cleanup() { for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done; }
trap cleanup EXIT
trap 'exit 130' INT TERM
start_model() {
  local name=$1 port=$2
  shift 2
  if curl -s --max-time 2 "http://127.0.0.1:$port/health" >/dev/null; then
    echo "Port $port is already in use. Stop the other model server first."; return 1
  fi
  llama-server -m ".coffee-data/$name" --parallel 1 --host 127.0.0.1 --port "$port" "$@" >".coffee-data/$name.log" 2>&1 &
  local pid=$!
  pids+=("$pid")
  for ((i=0; i<120; i++)); do
    kill -0 "$pid" 2>/dev/null || { cat ".coffee-data/$name.log"; return 1; }
    if curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then return; fi
    sleep 1
  done
  echo "Model startup timed out. See .coffee-data/$name.log"; return 1
}
chat_port=${COFFEE_CHAT_PORT:-18086}
embed_port=${COFFEE_EMBED_PORT:-18087}
export COFFEE_CHAT_URL="http://127.0.0.1:$chat_port"
export COFFEE_EMBED_URL="http://127.0.0.1:$embed_port"
start_model qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf "$chat_port" -c 8192
start_model e5.gguf "$embed_port" --device none --fit off --embedding --pooling mean -c 512 -ub 512
.venv/bin/python app.py
