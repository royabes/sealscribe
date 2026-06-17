#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
exec uvicorn app.main:app \
  --host "${SPEECH_HOST:-0.0.0.0}" \
  --port "${SPEECH_PORT:-8080}" "$@"
