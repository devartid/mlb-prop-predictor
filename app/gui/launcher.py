"""
Launcher: starts the FastAPI server in a background thread, then opens
a pywebview window pointing at it. Falls back to system browser if
pywebview is not available (e.g. headless CI).
"""

import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _wait_for_server(port: int, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.25)
    return False


def main() -> None:
    # Ensure app/ is on sys.path so `from gui.server import app` works
    app_dir = Path(__file__).parent.parent
    if str(app_dir) not in sys.path:
        sys.path.insert(0, str(app_dir))

    port = _find_free_port()
    url  = f"http://127.0.0.1:{port}"

    def _serve():
        import uvicorn
        from gui.server import app as fastapi_app
        uvicorn.run(fastapi_app, host="127.0.0.1", port=port, log_level="warning")

    server_thread = threading.Thread(target=_serve, daemon=True)
    server_thread.start()

    if not _wait_for_server(port):
        print("ERROR: server failed to start within 20 s", file=sys.stderr)
        sys.exit(1)

    try:
        import webview
        window = webview.create_window(
            "MLB Prop Predictor",
            url,
            width=1440,
            height=900,
            resizable=True,
            min_size=(1000, 650),
        )
        webview.start(debug=False)
    except ImportError:
        print(f"pywebview not installed — opening in browser: {url}")
        webbrowser.open(url)
        server_thread.join()  # keep alive until Ctrl-C


if __name__ == "__main__":
    main()
