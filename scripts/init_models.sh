#!/bin/bash
# Pull models into Ollama. Run after: docker compose up ollama.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${SCRIPT_DIR}/../.env"

# Read model names from .env, falling back to defaults
if [ -f "${ENV_FILE}" ]; then
    LLM_MODEL=$(grep -E '^LLM_MODEL=' "${ENV_FILE}" | cut -d= -f2- || echo "qwen3:8b")
    EMBED_MODEL=$(grep -E '^EMBED_MODEL=' "${ENV_FILE}" | cut -d= -f2- || echo "bge-m3")
else
    LLM_MODEL="qwen3:8b"
    EMBED_MODEL="bge-m3"
fi

OLLAMA_URL="${OLLAMA_BASE_URL:-http://localhost:11434}"
CONTAINER="rag-ollama"

echo "Waiting for Ollama (${OLLAMA_URL})..."
until curl -sf "${OLLAMA_URL}/api/tags" > /dev/null 2>&1; do
    echo "  not ready, retrying in 3s..."
    sleep 3
done
echo "Ollama is ready."

echo ""
echo "Pulling ${LLM_MODEL}..."
docker exec "${CONTAINER}" ollama pull "${LLM_MODEL}"

echo ""
echo "Pulling ${EMBED_MODEL}..."
docker exec "${CONTAINER}" ollama pull "${EMBED_MODEL}"

echo ""
echo "Done:"
docker exec "${CONTAINER}" ollama list
