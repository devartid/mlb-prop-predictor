#!/usr/bin/env bash
# install_autorun_mac.sh
# ─────────────────────────────────────────────────────────────────────────────
# Installs a macOS launchd job that runs the MLB pipeline every day at 9:30 AM.
# The Mac must be on and awake at that time; if it's sleeping or off, the job
# runs the next time the Mac is awake (launchd catches up missed runs).
#
# Usage:
#   chmod +x scripts/install_autorun_mac.sh
#   ./scripts/install_autorun_mac.sh
#
# To uninstall:
#   launchctl unload ~/Library/LaunchAgents/com.mlbproppredictor.daily.plist
#   rm ~/Library/LaunchAgents/com.mlbproppredictor.daily.plist
# ─────────────────────────────────────────────────────────────────────────────
set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP_DIR="$PROJECT_ROOT/app"
VENV_PYTHON="$APP_DIR/.venv/bin/python3"
PLIST_ID="com.mlbproppredictor.daily"
PLIST_PATH="$HOME/Library/LaunchAgents/${PLIST_ID}.plist"
LOG_DIR="$APP_DIR/logs"

mkdir -p "$LOG_DIR"

# Check venv exists
if [ ! -f "$VENV_PYTHON" ]; then
  echo "ERROR: Virtual environment not found at $VENV_PYTHON"
  echo "Run update.command first to create the venv."
  exit 1
fi

echo "Installing daily pipeline job..."
echo "  Project:  $PROJECT_ROOT"
echo "  Schedule: 9:30 AM daily"
echo "  Log:      $LOG_DIR/pipeline.log"
echo ""

cat > "$PLIST_PATH" << EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>${PLIST_ID}</string>

  <key>ProgramArguments</key>
  <array>
    <string>${VENV_PYTHON}</string>
    <string>${APP_DIR}/tools/run_pipeline.py</string>
    <string>update</string>
  </array>

  <key>WorkingDirectory</key>
  <string>${APP_DIR}</string>

  <key>StartCalendarInterval</key>
  <dict>
    <key>Hour</key>
    <integer>9</integer>
    <key>Minute</key>
    <integer>30</integer>
  </dict>

  <!-- Run missed jobs when Mac wakes up after sleep / off -->
  <key>RunAtLoad</key>
  <false/>

  <key>StandardOutPath</key>
  <string>${LOG_DIR}/pipeline.log</string>
  <key>StandardErrorPath</key>
  <string>${LOG_DIR}/pipeline_error.log</string>

  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key>
    <string>/usr/local/bin:/usr/bin:/bin:/opt/homebrew/bin</string>
  </dict>
</dict>
</plist>
EOF

# Load the job
launchctl unload "$PLIST_PATH" 2>/dev/null || true
launchctl load "$PLIST_PATH"

echo "✓ Installed! The pipeline will run automatically at 9:30 AM daily."
echo ""
echo "To run it right now:  launchctl start $PLIST_ID"
echo "To stop auto-run:     launchctl unload $PLIST_PATH"
echo "To view logs:         tail -f $LOG_DIR/pipeline.log"
