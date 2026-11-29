"""
Cross-Platform Native Desktop Launcher (`desktop_app.py`).

  - On macOS: Compiles (if needed) and launches the native Cocoa/WebKit
    `HeteroSched.app` desktop application bundle.
  - On Ubuntu Linux (Ryzen 7600X + RX 9070 XT): Starts the local C++17 runtime
    daemon on an ephemeral loopback port and opens a frameless native desktop
    window (`--app=...` via Chromium/Chrome/Brave, or `pywebview` if installed),
    terminating the daemon automatically when the window closes.

Run:
    python3 desktop_app.py
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time
import webbrowser

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def launch_macos():
    app_bundle = os.path.join(BASE_DIR, "HeteroSched.app")
    bin_path = os.path.join(app_bundle, "Contents", "MacOS", "HeteroSched")
    if not os.path.exists(bin_path):
        from build_macos_app import build_bundle
        build_bundle()

    env = os.environ.copy()
    env["SCHEDULER_PYTHON"] = sys.executable
    subprocess.run(["open", "-a", app_bundle], env=env, check=True)
    print(f"[desktop_app] Launched native macOS app: {app_bundle}")


def launch_linux_or_other():
    with tempfile.NamedTemporaryFile(prefix="heterosched_port_", delete=False) as tf:
        port_file = tf.name
    os.unlink(port_file)

    server_proc = subprocess.Popen(
        [sys.executable, os.path.join(BASE_DIR, "app.py"), "--host", "127.0.0.1", "--port", "0", "--port_file", port_file],
        cwd=BASE_DIR,
    )

    try:
        port = None
        for _ in range(80):
            if os.path.exists(port_file):
                txt = open(port_file).read().strip()
                if txt.isdigit():
                    port = int(txt)
                    break
            time.sleep(0.05)

        if not port:
            raise RuntimeError("Timed out waiting for HeteroSched runtime server.")

        url = f"http://127.0.0.1:{port}"
        try:
            import webview  # optional pywebview on Linux
            webview.create_window("HeteroSched", url, width=1380, height=850, min_size=(1040, 660))
            webview.start()
            return
        except ImportError:
            pass

        # Frameless native desktop window mode on Ubuntu (Chromium / Chrome / Brave)
        for browser_bin in ["google-chrome", "chromium-browser", "chromium", "brave-browser", "microsoft-edge"]:
            exe = shutil.which(browser_bin)
            if exe:
                ui_proc = subprocess.Popen([exe, f"--app={url}", "--window-size=1380,850"])
                ui_proc.wait()
                return

        print(f"[desktop_app] HeteroSched running at {url} (Press Ctrl+C to quit)")
        webbrowser.open(url)
        server_proc.wait()
    except KeyboardInterrupt:
        pass
    finally:
        server_proc.terminate()
        if os.path.exists(port_file):
            os.unlink(port_file)


if __name__ == "__main__":
    if sys.platform == "darwin":
        launch_macos()
    else:
        launch_linux_or_other()
