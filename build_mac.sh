#!/usr/bin/env bash
# Build MLBPropPredictor.app for macOS
# Run from the project root: ./build_mac.sh
set -e

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
APP_DIR="$PROJECT_ROOT/app"

echo "=== Installing / verifying Python dependencies ==="
pip3 install --quiet fastapi uvicorn aiofiles pyyaml pywebview duckdb pyinstaller

echo ""
echo "=== Building MLBPropPredictor.app ==="
cd "$APP_DIR"
pyinstaller MLBPropPredictor.spec --clean --noconfirm

# Move the .app to project root so it's easy to find
echo ""
echo "=== Moving app to project root ==="
rm -rf "$PROJECT_ROOT/MLBPropPredictor.app"
cp -R "$APP_DIR/dist/MLBPropPredictor.app" "$PROJECT_ROOT/MLBPropPredictor.app"

echo ""
echo "✓ Done!  Your app is at:"
echo "   $PROJECT_ROOT/MLBPropPredictor.app"
echo ""
echo "Double-click it in Finder, or run:"
echo "   open \"$PROJECT_ROOT/MLBPropPredictor.app\""
echo ""
echo "Note: on first launch macOS may show a security warning."
echo "Go to System Settings → Privacy & Security → Open Anyway."
