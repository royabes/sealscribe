#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
exec uvicorn app.main:app \
  --host "${PRIVACY_HOST:-0.0.0.0}" \
  --port "${PRIVACY_PORT:-8092}" "$@"
