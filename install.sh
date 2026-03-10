#!/bin/bash
# install.sh - TensorBoard Analyzer Setup Script (Linux/macOS)
# Creates virtual environment and installs dependencies

# Don't use 'set -e' - it can cause terminal to close on errors
# We handle errors explicitly instead

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "🔧 TensorBoard Analyzer - Installation Script"
echo "=============================================="
echo ""

# Check Python version
if ! command -v python3 &> /dev/null; then
    echo "❌ Error: python3 is not installed"
    echo "   Install Python 3.10+ first: sudo apt install python3 python3-venv"
    exit 1
fi

PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo "✅ Python found: $PYTHON_VERSION"

# Remove existing venv if present (fresh install)
if [ -d "venv" ]; then
    echo "🗑️  Removing existing virtual environment..."
    rm -rf venv
fi

# Create virtual environment
echo "📦 Creating virtual environment..."
python3 -m venv venv

if [ $? -ne 0 ]; then
    echo "❌ Failed to create virtual environment"
    echo "   Try: sudo apt install python3-venv"
    exit 1
fi

echo "✅ Virtual environment created at: $SCRIPT_DIR/venv"

# Activate and upgrade pip
echo "⬆️  Upgrading pip..."
source venv/bin/activate
pip install --quiet --upgrade pip

# Install dependencies
echo "📥 Installing dependencies..."
pip install --quiet -r requirements.txt

# Verify installation
echo ""
echo "🧪 Verifying installation..."
python -c "import tbparse, pandas, tabulate" 2>/dev/null && echo "✅ All dependencies installed" || echo "❌ Dependency verification failed"

# Summary
echo ""
echo "=============================================="
echo "✅ Installation complete!"
echo ""
echo "To activate the environment, run:"
echo "   source startenv.sh"
echo ""
echo "To run the analyzer:"
echo "   python tb_analyze.py /path/to/tensorboard/logs"
echo ""
echo "=============================================="
echo ""
echo "Terminal will remain open. You can now run commands."
echo "Press Ctrl+C to exit when done, or close the tab/window."
pause