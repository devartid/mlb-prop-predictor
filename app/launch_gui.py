"""
Entry point — run from the app/ directory:
    python launch_gui.py
"""
import sys
from pathlib import Path

# Ensure app/ is on the path
sys.path.insert(0, str(Path(__file__).parent))

from gui.launcher import main

if __name__ == "__main__":
    main()
