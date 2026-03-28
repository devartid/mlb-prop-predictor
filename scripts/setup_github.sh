#!/usr/bin/env bash
# =============================================================================
# setup_github.sh
# Sets up the GitHub repo and self-hosted runner for automatic daily predictions.
#
# Run this ONCE from the project root:
#   chmod +x scripts/setup_github.sh
#   ./scripts/setup_github.sh
#
# You'll need:
#   - A GitHub account
#   - The GitHub CLI (gh) installed: https://cli.github.com
# =============================================================================

set -e
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

echo ""
echo "══════════════════════════════════════════════════════"
echo "  MLB Prop Predictor — GitHub Setup"
echo "══════════════════════════════════════════════════════"
echo ""

# ── Step 1: Check GitHub CLI ─────────────────────────────────────────────────
if ! command -v gh &>/dev/null; then
  echo "❌  GitHub CLI not found."
  echo ""
  echo "Install it first:"
  echo "   brew install gh"
  echo "   gh auth login"
  echo ""
  exit 1
fi

if ! gh auth status &>/dev/null; then
  echo "You're not logged in to GitHub. Running: gh auth login"
  gh auth login
fi

GH_USER=$(gh api user --jq '.login')
echo "✓ Logged in as: $GH_USER"
echo ""

# ── Step 2: Initialize git repo ──────────────────────────────────────────────
if [ ! -d ".git" ]; then
  echo "Initializing git repository..."
  git init
  git add .
  git commit -m "Initial commit: MLB Prop Predictor"
  echo ""
fi

# ── Step 3: Create GitHub repo ───────────────────────────────────────────────
REPO_NAME="mlb-prop-predictor"

if gh repo view "$GH_USER/$REPO_NAME" &>/dev/null 2>&1; then
  echo "✓ Repo already exists: github.com/$GH_USER/$REPO_NAME"
else
  echo "Creating private GitHub repo: $REPO_NAME ..."
  gh repo create "$REPO_NAME" --private --source=. --remote=origin --push
  echo "✓ Created: github.com/$GH_USER/$REPO_NAME"
fi

# Push latest changes
git remote set-url origin "https://github.com/$GH_USER/$REPO_NAME.git" 2>/dev/null || true
echo ""
echo "Pushing to GitHub..."
git add -A
git diff --staged --quiet || git commit -m "Setup: add GitHub Actions workflow"
git push -u origin main 2>/dev/null || git push -u origin master 2>/dev/null || true
echo ""

# ── Step 4: Set up self-hosted runner ────────────────────────────────────────
echo "══════════════════════════════════════════════════════"
echo "  Setting up self-hosted runner on this Mac"
echo "══════════════════════════════════════════════════════"
echo ""
echo "The runner allows GitHub to trigger jobs that run on YOUR Mac."
echo "Your Mac must be awake at 9:30 AM for the daily run."
echo ""

RUNNER_DIR="$PROJECT_ROOT/runner"
mkdir -p "$RUNNER_DIR"
cd "$RUNNER_DIR"

# Get runner registration token
echo "Getting registration token from GitHub..."
TOKEN=$(gh api repos/$GH_USER/$REPO_NAME/actions/runners/registration-token \
  --method POST --jq '.token')

# Detect architecture and download runner
ARCH=$(uname -m)
if [ "$ARCH" = "arm64" ]; then
  RUNNER_PKG="actions-runner-osx-arm64-2.321.0.tar.gz"
  RUNNER_URL="https://github.com/actions/runner/releases/download/v2.321.0/$RUNNER_PKG"
else
  RUNNER_PKG="actions-runner-osx-x64-2.321.0.tar.gz"
  RUNNER_URL="https://github.com/actions/runner/releases/download/v2.321.0/$RUNNER_PKG"
fi

if [ ! -f "$RUNNER_DIR/config.sh" ]; then
  echo "Downloading GitHub Actions runner..."
  curl -sL "$RUNNER_URL" -o "$RUNNER_PKG"
  tar xzf "$RUNNER_PKG"
  rm "$RUNNER_PKG"
fi

# Configure the runner
echo ""
echo "Configuring runner (this links it to your GitHub repo)..."
./config.sh \
  --url "https://github.com/$GH_USER/$REPO_NAME" \
  --token "$TOKEN" \
  --name "$(hostname)-mlb-runner" \
  --labels "self-hosted,macOS" \
  --unattended \
  --replace

# Install as a background service (starts on login)
echo ""
echo "Installing as a background service (auto-starts on login)..."
./svc.sh install
./svc.sh start

echo ""
echo "══════════════════════════════════════════════════════"
echo "✓ ALL DONE!"
echo ""
echo "Your Mac is now a self-hosted GitHub Actions runner."
echo ""
echo "What happens now:"
echo "  • Every day at 9:30 AM (if your Mac is awake):"
echo "    1. Resolve yesterday's bet outcomes"
echo "    2. Scrape today's odds"
echo "    3. Generate today's predictions"
echo "    4. Commit the prediction file to GitHub"
echo ""
echo "  • You can also trigger manually:"
echo "    https://github.com/$GH_USER/$REPO_NAME/actions"
echo "    → Click 'Daily MLB Predictions' → 'Run workflow'"
echo ""
echo "  • To pull the latest predictions into your app:"
echo "    Open the app → Pipeline tab → 'Pull Latest from GitHub'"
echo "    (or: cd $PROJECT_ROOT && git pull)"
echo ""
echo "Runner status:"
cd "$RUNNER_DIR"
./svc.sh status
echo "══════════════════════════════════════════════════════"
