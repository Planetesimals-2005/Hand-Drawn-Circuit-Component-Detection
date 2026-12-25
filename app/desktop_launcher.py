#!/usr/bin/env python3
"""Minimal desktop/browser launcher for the Hand-Drawn Circuit Detection System.

Uses `pywebview` native desktop window if installed; otherwise opens the local
FastAPI interface in the system default browser cleanly.
"""

from __future__ import annotations

import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def find_free_port(host: str = "127.0.0.1", start_port: int = 8000, max_tries: int = 30) -> int:
    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"No available port found in range [{start_port}, {start_port + max_tries}).")


def wait_for_health(url: str, timeout_sec: float = 20.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def main() -> int:
    host = "127.0.0.1"
    port = find_free_port(host=host, start_port=8000)
    url = f"http://{host}:{port}"

    config = uvicorn.Config("app.server:app", host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    print(f"[LAUNCH] Starting FastAPI service at {url} ...")
    if not wait_for_health(url):
        print("[ERROR] Server failed to start within timeout.", file=sys.stderr)
        return 1

    try:
        import webview  # type: ignore

        print("[LAUNCH] pywebview detected — opening native desktop window.")
        webview.create_window(
            title="手绘电路图元器件检测系统 — YOLO11",
            url=url,
            width=1440,
            height=900,
            min_size=(1100, 720),
        )
        webview.start()
        server.should_exit = True
    except ImportError:
        print(f"[LAUNCH] pywebview not installed — opening in default browser: {url}")
        webbrowser.open(url)
        print("[LAUNCH] Press Ctrl+C to stop the server.")
        try:
            while thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            server.should_exit = True
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
