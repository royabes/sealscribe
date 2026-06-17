#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
exec uvicorn app.main:app \
  --host "${MEETING_HOST:-0.0.0.0}" \
  --port "${MEETING_PORT:-8090}" "$@"
