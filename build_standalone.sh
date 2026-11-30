#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -x "/opt/anaconda3/bin/pyinstaller" ]; then
    PYINSTALLER="/opt/anaconda3/bin/pyinstaller"
elif command -v pyinstaller >/dev/null 2>&1; then
    PYINSTALLER="$(command -v pyinstaller)"
else
    echo "Error: pyinstaller not found. Install with: pip install pyinstaller"
    exit 1
fi

echo "Building standalone macOS AutoAI ML Analyzer.app..."
"$PYINSTALLER" --noconfirm --clean AutoAI_ML_Analyzer.spec

mkdir -p release_output
rm -f release_output/AutoAI-ML-Analyzer-macOS.zip
ditto -c -k --sequesterRsrc --keepParent "dist/AutoAI ML Analyzer.app" "release_output/AutoAI-ML-Analyzer-macOS.zip"

echo ""
echo "Standalone app built successfully:"
echo "  App bundle : $SCRIPT_DIR/dist/AutoAI ML Analyzer.app"
echo "  GitHub zip : $SCRIPT_DIR/release_output/AutoAI-ML-Analyzer-macOS.zip"
