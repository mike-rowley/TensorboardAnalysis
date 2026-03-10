#!/bin/bash
# startenv.sh - Activate TensorBoard Analyzer Virtual Environment (Linux/macOS)
# Usage: source startenv.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -d "$SCRIPT_DIR/venv" ]; then
    echo "❌ Virtual environment not found!"
    echo "   Run ./install.sh first to create it."
    return 1 2>/dev/null || exit 1
fi

# Activate the virtual environment
source "$SCRIPT_DIR/venv/bin/activate"

echo "✅ TensorBoard Analyzer environment activated"
echo "   Run: python tb_analyze.py /path/to/logs"
