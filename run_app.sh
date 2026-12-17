#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

# Find a working Python 3 interpreter
if command -v python3 >/dev/null 2>&1; then
    SYS_PY="python3"
elif command -v python >/dev/null 2>&1; then
    SYS_PY="python"
else
    echo "Error: Python 3 is not installed. Please install Python 3.10+ from https://www.python.org/downloads/"
    exit 1
fi

# Create .venv if missing or broken (for example, copied from another computer)
if [ ! -x ".venv/bin/python" ] || ! ".venv/bin/python" -c "import streamlit, pandas, numpy, matplotlib, sklearn" >/dev/null 2>&1; then
    echo "Setting up virtual environment (.venv) for your machine..."
    rm -rf .venv
    "$SYS_PY" -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/pip install -r requirements.txt
fi

# Train model artifacts if missing
if [ ! -f "outputs/model_artifacts.pkl" ]; then
    echo "Training model and building outputs/model_artifacts.pkl..."
    .venv/bin/python train_and_evaluate.py
fi

echo "Launching Streamlit app at http://localhost:8501 ..."
exec .venv/bin/streamlit run app.py
