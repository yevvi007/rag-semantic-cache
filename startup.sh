#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

echo "Initiating RAG Semantic Cache Startup Sequence..."

# ------------------------------------------------------------------------------
# 1. Environment Configuration Loading
# ------------------------------------------------------------------------------
# Gracefully load local configurations if present; otherwise, trust host environment.
if [ -f .env ]; then
    echo "Local .env file detected. Exporting configurations..."
    export $(grep -v '^#' .env | xargs)
else
    echo "No .env file found. Relying strictly on process environment variables."
fi

# ------------------------------------------------------------------------------
# 2. Reusable Utility Functions
# ------------------------------------------------------------------------------
# Reusable helper to safely pull an Ollama model inside the container if missing
ensure_ollama_model() {
    local model_name="$1"
    
    # Clean up accidental whitespace characters
    model_name=$(echo "$model_name" | xargs)

    echo "Checking container registry for model: '$model_name'..."
    
    # Query inside the local engine container; returns 0 if found
    if docker exec "$OLLAMA_CONTAINER_ID" ollama show "$model_name" > /dev/null 2>&1;
    then
        echo "Model '$model_name' is already available locally inside the container."
    else
        echo "Model '$model_name' not found. Pulling down via container daemon..."
        docker exec "$OLLAMA_CONTAINER_ID" ollama pull "$model_name"
        echo "Successfully pulled '$model_name'."
    fi
}

# ------------------------------------------------------------------------------
# 3. Dynamic Local Container Stabilization Check
# ------------------------------------------------------------------------------
# Use native Bash 4+ parameter expansion for highly efficient uppercase conversion
JUDGE_PROVIDER="${JUDGE_MODEL_PROVIDER^^}"
EMBED_PROVIDER="${EMBEDDING_MODEL_PROVIDER^^}"

if [ "$JUDGE_PROVIDER" = "OLLAMA" ] || [ "$EMBED_PROVIDER" = "OLLAMA" ];
then
    USE_OLLAMA=1
    export COMPOSE_FILE=docker/compose.yaml:docker/compose.ollama.yaml
else
    export COMPOSE_FILE=docker/compose.yaml
fi

# 4. Boot up container stack
docker compose up -d

if [ -n "$USE_OLLAMA" ];
then
    OLLAMA_CONTAINER_ID=$(docker compose -f docker/compose.yaml ps -q ollama-local)
    echo "Waiting for local Ollama engine container endpoint to stabilize..."
    until docker exec "$OLLAMA_CONTAINER_ID" ollama list >/dev/null 2>&1; do
        sleep 1
    done
    echo "Ollama local container daemon is online."

    echo "Verifying required local AI models..."
    
    # Conditional assertion checks: Fail fast if explicit model variables are missing
    if [ "$JUDGE_PROVIDER" = "OLLAMA" ]; then
        if [ -z "$JUDGE_MODEL_NAME" ]; then
            echo "Fatal Error: JUDGE_MODEL_PROVIDER is set to OLLAMA, \
but JUDGE_MODEL_NAME environment variable is not defined." >&2
            exit 1
        fi
        ensure_ollama_model "$OLLAMA_JUDGE_MODEL"
    fi

    if [ "$EMBED_PROVIDER" = "OLLAMA" ]; then
        if [ -z "$EMBEDDING_MODEL_NAME" ]; then
            echo "Fatal Error: EMBEDDING_MODEL_PROVIDER is set to OLLAMA, \
but EMBEDDING_MODEL_NAME environment variable is not defined." >&2
            exit 1
        fi
        ensure_ollama_model "$EMBEDDING_MODEL_NAME"
    fi
else
    echo "External/Cloud AI providers detected. Skipping local container daemon checks."
fi
