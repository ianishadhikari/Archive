
#!/bin/bash

# ============================================================
# GovAgent - Automated Startup Script
# Nepal Transport Law RAG Chatbot
# ============================================================

set -Eeuo pipefail

# ------------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ------------------------------------------------------------

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

VENV_DIR="$SCRIPT_DIR/.venv"
REQUIREMENTS_FILE="$SCRIPT_DIR/requirements.txt"

WEB_APP_DIR="$SCRIPT_DIR/web_app"
VECTOR_DB_DIR="$SCRIPT_DIR/vectordb_project"

PORT="${GOVAGENT_PORT:-8000}"
OLLAMA_MODEL="qwen3:4b"

# ------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ------------------------------------------------------------

info() {
    echo ""
    echo "[GovAgent] $1"
}

fail() {
    echo ""
    echo "[ERROR] $1"
    exit 1
}

# ------------------------------------------------------------
# 3. CHECK PROJECT FILES
# ------------------------------------------------------------

info "Checking project structure..."

[[ -f "$REQUIREMENTS_FILE" ]] || fail "requirements.txt not found in project root."

[[ -f "$WEB_APP_DIR/main.py" ]] || fail "web_app/main.py not found."

[[ -f "$VECTOR_DB_DIR/query_vector_with_LLM.py" ]] || fail "query_vector_with_LLM.py not found."

[[ -d "$VECTOR_DB_DIR/merged_db" ]] || fail "ChromaDB directory vectordb_project/merged_db not found."

# ------------------------------------------------------------
# 4. CHECK PYTHON
# ------------------------------------------------------------

info "Checking Python installation..."

command -v python3 >/dev/null 2>&1 || fail "Python 3 is not installed."

# ------------------------------------------------------------
# 5. CREATE OR ACTIVATE VIRTUAL ENVIRONMENT
# ------------------------------------------------------------

info "Checking virtual environment..."

if [[ ! -d "$VENV_DIR" ]]; then
    info "Creating virtual environment..."
    python3 -m venv "$VENV_DIR" || fail "Could not create virtual environment."
fi

source "$VENV_DIR/bin/activate"

info "Virtual environment activated."

# ------------------------------------------------------------
# 6. INSTALL PYTHON REQUIREMENTS
# ------------------------------------------------------------

info "Checking Python packages..."

python -m pip install --upgrade pip || fail "Could not upgrade pip."

python -m pip install -r "$REQUIREMENTS_FILE" || fail "Could not install Python requirements."

info "Python dependencies are ready."

# ------------------------------------------------------------
# 7. CHECK OLLAMA INSTALLATION
# ------------------------------------------------------------

info "Checking Ollama installation..."

command -v ollama >/dev/null 2>&1 || fail "Ollama is not installed. Install it from https://ollama.com/download"

# ------------------------------------------------------------
# 8. CHECK OLLAMA SERVER
# ------------------------------------------------------------

if ! ollama list >/dev/null 2>&1; then

    info "Ollama server is not running. Starting Ollama..."

    ollama serve >/tmp/govagent_ollama.log 2>&1 &

    OLLAMA_STARTED=0

    for i in {1..30}; do
        if ollama list >/dev/null 2>&1; then
            OLLAMA_STARTED=1
            break
        fi

        sleep 2
    done

    [[ "$OLLAMA_STARTED" -eq 1 ]] || fail "Could not start Ollama. Check /tmp/govagent_ollama.log."

fi

info "Ollama server is running."

# ------------------------------------------------------------
# 9. CHECK REQUIRED LLM MODEL
# ------------------------------------------------------------

if ! ollama list | awk 'NR > 1 {print $1}' | grep -Fxq "$OLLAMA_MODEL"; then

    info "Downloading Ollama model $OLLAMA_MODEL..."

    ollama pull "$OLLAMA_MODEL" || fail "Could not download $OLLAMA_MODEL."

else

    info "Ollama model $OLLAMA_MODEL is already available."

fi

# ------------------------------------------------------------
# 10. CHECK PORT AVAILABILITY
# ------------------------------------------------------------

if command -v lsof >/dev/null 2>&1 &&
   lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then

    fail "Port $PORT is already in use. Stop the existing server with Ctrl+C, or run with GOVAGENT_PORT=8001 ./run_govagent.sh"

fi

# ------------------------------------------------------------
# 11. START GOVAGENT
# ------------------------------------------------------------

info "GovAgent is starting..."

echo ""
echo "============================================================"
echo "                 GOVAGENT IS STARTING"
echo "============================================================"
echo ""
echo " Website: http://127.0.0.1:$PORT/"
echo " API:     http://127.0.0.1:$PORT/api"
echo " Health:  http://127.0.0.1:$PORT/api/health"
echo ""
echo " Press CTRL + C to stop GovAgent."
echo ""
echo "============================================================"

# Open website in the default macOS browser
(sleep 3 && open "http://127.0.0.1:$PORT/") &

# Move into web_app because main.py is located there
cd "$WEB_APP_DIR" || fail "Could not enter web_app directory."

# Add the project directories to Python's import path
export PYTHONPATH="$SCRIPT_DIR:$VECTOR_DB_DIR${PYTHONPATH:+:$PYTHONPATH}"

# Start FastAPI
uvicorn main:app --host 127.0.0.1 --port "$PORT"
