#!/bin/sh
# Container entry point: make the data folders writable, drop root, start one server process.
set -eu
mkdir -p "$UPLOAD_DIR" "$VECTORSTORE_DIR"
if [ "$(id -u)" = "0" ]; then
  # Mounted disks are owned by root.
  chown -R app:app "$UPLOAD_DIR" "$VECTORSTORE_DIR"
  exec setpriv --reuid=app --regid=app --init-groups sh "$0"
fi
# Exactly one worker: chat memory, rate limits and index caches live in this process.
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1 \
  --no-server-header --timeout-graceful-shutdown 30
