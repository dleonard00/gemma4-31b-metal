#!/usr/bin/env bash
# Control script for Gemma-4-31B-IT-8bit Bare-Metal Metal 4.1 Engine (Native C++20 gemma4-http + MLX8 + Q4_0 DFlash2 + 6-Gram + GPU Top-K).
set -euo pipefail

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

HOST="${GEMMA4_HOST:-${HOST:-0.0.0.0}}"
PORT="${GEMMA4_PORT:-${PORT:-8113}}"
MAX_CTX="${GEMMA4_MAX_CTX:-${MAX_CTX:-32768}}"
if [[ -n "${GEMMA4_MODEL_DIR:-}" ]]; then MODEL_DIR="$GEMMA4_MODEL_DIR"
elif [[ -n "${MODEL_DIR:-}" ]]; then MODEL_DIR="$MODEL_DIR"
elif [[ -d "/Users/Shared/ai/models/mlx-serve/mlx-community/gemma-4-31b-it-8bit" ]]; then MODEL_DIR="/Users/Shared/ai/models/mlx-serve/mlx-community/gemma-4-31b-it-8bit"
elif [[ -d "$HOME/apps/ai/models/mlx-serve/mlx-community/gemma-4-31b-it-8bit" ]]; then MODEL_DIR="$HOME/apps/ai/models/mlx-serve/mlx-community/gemma-4-31b-it-8bit"
elif [[ -d "$HOME/apps/ai/models/mlx-community/gemma-4-31b-it-8bit" ]]; then MODEL_DIR="$HOME/apps/ai/models/mlx-community/gemma-4-31b-it-8bit"
else MODEL_DIR="$HOME/models/mlx-community/gemma-4-31b-it-8bit"; fi

if [[ -n "${GEMMA4_DFLASH_DIR:-}" ]]; then DFLASH_DIR="$GEMMA4_DFLASH_DIR"
elif [[ -n "${DRAFT_DIR:-}" ]]; then DFLASH_DIR="$DRAFT_DIR"
elif [[ -d "/Users/Shared/ai/models/RedHatAI/gemma-4-31B-it-speculator.dflash2" ]]; then DFLASH_DIR="/Users/Shared/ai/models/RedHatAI/gemma-4-31B-it-speculator.dflash2"
elif [[ -d "$HOME/apps/ai/models/RedHatAI/gemma-4-31B-it-speculator.dflash2" ]]; then DFLASH_DIR="$HOME/apps/ai/models/RedHatAI/gemma-4-31B-it-speculator.dflash2"
else DFLASH_DIR="$HOME/models/RedHatAI/gemma-4-31B-it-speculator.dflash2"; fi

PYTHON_BIN="${GEMMA4_PYTHON:-${DIR}/.venv/bin/python}"
HTTP_BIN="${DIR}/build/gemma4-http"
USE_PY="${GEMMA4_USE_PYTHON_SERVER:-0}"
LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/server-${PORT}.log"
PID_FILE="$LOG_DIR/server-${PORT}.pid"
URL="http://127.0.0.1:${PORT}"

# Auto-detect GPU core count: M5 Ultra (80 cores) is fastest at BR<=2, while M5 Max (40 cores) prefers BR<=4
GPU_CORES="$(ioreg -rc AGXAccelerator -d 2 2>/dev/null | awk -F= '/"gpu-core-count"/{gsub(/[^0-9]/,"",$2); v=$2} END{print v+0}' || true)"
if [[ "${GPU_CORES:-0}" -ge 60 ]]; then
  DEF_TREE_BR=2
else
  DEF_TREE_BR=4
fi

export GEMMA4_DF_TAU="${GEMMA4_DF_TAU:-0.0}"
export GEMMA4_MAX_TREE_BR="${GEMMA4_MAX_TREE_BR:-$DEF_TREE_BR}"
export GEMMA4_DRAFT_MODE="${GEMMA4_DRAFT_MODE:-auto}"
export GEMMA4_SOLOSPEC_DIR="${GEMMA4_SOLOSPEC_DIR:-}"
export GEMMA4_PYTHON="$PYTHON_BIN"

usage() {
  cat <<EOF
Usage: $0 {start|stop|restart|status|run|--help} [extra server flags...]

Environment variables:
  MODEL_DIR / GEMMA4_MODEL_DIR   Target model directory (default: auto-detected)
  DRAFT_DIR / GEMMA4_DFLASH_DIR  DFlash2 drafter directory (default: auto-detected)
  HOST / GEMMA4_HOST             Bind host (default: 0.0.0.0)
  PORT / GEMMA4_PORT             Bind port (default: 8113)
  MAX_CTX / GEMMA4_MAX_CTX       Max context per slot (default: 32768)
  GEMMA4_USE_PYTHON_SERVER       Set to 1 to use legacy FastAPI server.py instead of native C++20 gemma4-http
  GEMMA4_SLOTS                   Concurrent KV slots 1..16 (auto: 16 on Ultra, 8 on Max)
  GEMMA4_C8_MAX_B                Max total verify tokens for c5..c16 bursts (auto: 64 on Ultra, 32 on Max)
  GEMMA4_C4_TREE                 Enable c2..c4 -> B=64 Bayes straggler tree expansion on Ultra (default: 1)
  GEMMA4_MAX_TREE_BR             Max speculative tree branches 1..4 (auto: 2 on >=60 GPU cores, 4 otherwise)
  GEMMA4_QKV_SK / GU_SK / OD_SK  Split-K factors 1..8 (auto: 6 on Ultra, 4 on Max)
  GEMMA4_BAYES_PRUNER            Enable Bayes speculative pruner for c1 (default: 1)
  GEMMA4_BATCH_PRUNER            Enable Bayes speculative pruner for c2..c4 (default: 1)
  GEMMA4_DISABLE_DFLASH          Set to 1 to disable DFlash2 speculation
  GEMMA4_Q4_DRAFT_HEAD           Use Q4_0 draft LM head (default: 1)
EOF
}

ensure_env() {
  if [[ ! -d "$DIR/.venv" && -z "${GEMMA4_PYTHON:-}" ]]; then
    uv sync
  fi
  if [[ "$USE_PY" == "1" ]]; then
    if [[ ! -f "$DIR/build/libgemma4_metal.dylib" ]]; then
      echo "Building libgemma4_metal.dylib..."
      if xcrun --find metal >/dev/null 2>&1; then make -j4 metallib; fi
      make -j4 dylib
    fi
  else
    if [[ ! -x "$HTTP_BIN" ]]; then
      echo "Building gemma4-http..."
      if xcrun --find metal >/dev/null 2>&1; then make -j4 metallib; fi
      make -j4 http
    fi
  fi
}

url_ready() { curl -sf -m 3 "${URL}/health" >/dev/null 2>&1; }

cmd_run() {
  ensure_env
  if [[ "$USE_PY" == "1" ]]; then
    exec "$PYTHON_BIN" "$DIR/server.py" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --dflash-dir "$DFLASH_DIR" \
      --solospec-dir "$GEMMA4_SOLOSPEC_DIR" \
      --draft-mode "$GEMMA4_DRAFT_MODE" \
      --max-ctx "$MAX_CTX" "$@"
  else
    exec "$HTTP_BIN" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --dflash-dir "$DFLASH_DIR" \
      --solospec-dir "$GEMMA4_SOLOSPEC_DIR" \
      --draft-mode "$GEMMA4_DRAFT_MODE" \
      --max-ctx "$MAX_CTX" \
      --repo-dir "$DIR" "$@"
  fi
}

cmd_start() {
  if url_ready; then echo "gemma4-31b-metal already running at ${URL}"; return 0; fi
  ensure_env
  if [[ "$USE_PY" == "1" ]]; then
    nohup /usr/bin/caffeinate -dims /usr/sbin/taskpolicy -a -t 0 -l 0 "$PYTHON_BIN" "$DIR/server.py" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --dflash-dir "$DFLASH_DIR" \
      --solospec-dir "$GEMMA4_SOLOSPEC_DIR" \
      --draft-mode "$GEMMA4_DRAFT_MODE" \
      --max-ctx "$MAX_CTX" "$@" \
      </dev/null >>"$LOG_FILE" 2>&1 &
  else
    nohup /usr/bin/caffeinate -dims /usr/sbin/taskpolicy -a -t 0 -l 0 "$HTTP_BIN" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --dflash-dir "$DFLASH_DIR" \
      --solospec-dir "$GEMMA4_SOLOSPEC_DIR" \
      --draft-mode "$GEMMA4_DRAFT_MODE" \
      --max-ctx "$MAX_CTX" \
      --repo-dir "$DIR" "$@" \
      </dev/null >>"$LOG_FILE" 2>&1 &
  fi
  echo $! >"$PID_FILE"
  for _ in $(seq 1 120); do
    if url_ready; then echo "gemma4-31b-metal ready at ${URL}"; return 0; fi
    sleep 0.25
  done
  echo "ERROR: gemma4-31b-metal did not become ready on ${URL}" >&2
  tail -n 30 "$LOG_FILE" >&2 || true
  return 1
}

cmd_stop() {
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
  fi
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill "$lp" 2>/dev/null || true
  done
  for _ in $(seq 1 20); do
    lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1 || return 0
    sleep 0.25
  done
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill -9 "$lp" 2>/dev/null || true
  done
}

case "${1:-}" in
  -h|--help|help) usage ;;
  start) shift; cmd_start "$@" ;;
  stop) cmd_stop ;;
  restart) shift; cmd_stop; cmd_start "$@" ;;
  status) url_ready && echo "running at ${URL}" || { echo "stopped"; exit 1; } ;;
  run) shift; cmd_run "$@" ;;
  *) usage >&2; exit 2 ;;
esac
