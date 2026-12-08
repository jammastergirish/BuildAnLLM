#!/usr/bin/env bash

clear

set -euo pipefail

./test.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "Building frontend (demo mode)..."
(cd frontend && NEXT_PUBLIC_DEMO_MODE=true npm run build)

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: uv is required to generate requirements.txt. Install with 'pip install uv'."
  exit 1
fi

echo "Generating requirements.txt..."
uv export --format requirements-txt --output-file requirements.txt

# The local server serves frontend/out too. Rebuild it without demo mode once
# the deploy has finished (or failed), so the local app isn't left in demo mode
# with training and inference switched off.
restore_local_build() {
  echo "Rebuilding the local frontend (normal mode)..."
  (cd frontend && npm run build)
}
trap restore_local_build EXIT

echo "Deploying to App Engine..."
gcloud config set project build-an-llm
gcloud app deploy app.yaml

rm -r requirements.txt
