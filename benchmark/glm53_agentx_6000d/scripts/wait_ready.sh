#!/usr/bin/env bash
# Poll local /health until HTTP 200 or fatal error in engine log.
# Usage: wait_ready.sh LOG_FILE [TIMEOUT_SECS=600] [PORT=30000]
set -euo pipefail
LOG_FILE="${1:?log file required}"
TIMEOUT_SECS="${2:-600}"
PORT="${3:-30000}"
t0="$(date +%s)"

while true; do
  code="$(curl -s -m 3 -o /dev/null -w "%{http_code}" "http://127.0.0.1:${PORT}/health" || true)"
  if [[ "${code}" == "200" ]]; then
    echo "READY after $(( $(date +%s) - t0 )) s"
    exit 0
  fi
  if grep -qE "Traceback|RuntimeError|AssertionError|CUDA out of memory|Killed" "${LOG_FILE}" 2>/dev/null; then
    echo "FAILED"
    grep -nE "Traceback|Error|out of memory|Killed" "${LOG_FILE}" | grep -v "ServerArgs\|server_args=" | head -n 8 | cut -c1-300
    exit 1
  fi
  if (( $(date +%s) - t0 > TIMEOUT_SECS )); then
    echo "TIMEOUT after ${TIMEOUT_SECS} s"
    tail -n 5 "${LOG_FILE}" 2>/dev/null | cut -c1-300 || true
    exit 1
  fi
  sleep 5
done
