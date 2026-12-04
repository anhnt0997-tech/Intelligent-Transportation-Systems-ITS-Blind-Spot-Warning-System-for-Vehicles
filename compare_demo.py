"""Serve the comparison page over loopback using only the Python standard library."""

import re
import shutil
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent / "comparison"
FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/player.js": ("player.js", "text/javascript; charset=utf-8"),
}


class DemoHandler(BaseHTTPRequestHandler):
    root = ROOT
    files = FILES

    def do_HEAD(self):
        self.serve_file(False)

    def do_GET(self):
        self.serve_file(True)

    def serve_file(self, send_body):
        route = self.files.get(urlsplit(self.path).path)
        if route is None:
            self.send_error(404)
            return
        name, content_type = route
        with (self.root / name).open("rb") as stream:
            size = (self.root / name).stat().st_size
            first, last = 0, size - 1
            byte_range = self.headers.get("Range")
            if byte_range:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", byte_range)
                if match and match[1]:
                    first = int(match[1])
                    last = min(int(match[2]), last) if match[2] else last
                elif match and match[2]:
                    first = max(0, size - int(match[2]))
                if not match or not (match[1] or match[2]) or first > last:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
            self.send_response(206 if byte_range else 200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(last - first + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("X-Content-Type-Options", "nosniff")
            if byte_range:
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            self.end_headers()
            if send_body:
                try:
                    if not byte_range:
                        shutil.copyfileobj(stream, self.wfile)
                    else:
                        stream.seek(first)
                        remaining = last - first + 1
                        while remaining and (chunk := stream.read(min(remaining, 64 * 1024))):
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass  # Seeking can cancel a video request before it is fully read.

    def log_message(self, *_):
        pass


def serve_demo(handler, missing_hint):
    missing = [name for name, _ in handler.files.values() if not (handler.root / name).is_file()]
    if missing:
        raise SystemExit(f"Missing demo files: {', '.join(missing)}. {missing_hint}")
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Local demo: {url}\nKeep this window open while viewing the demo. Ctrl+C stops it.", flush=True)
        try:
            opened = webbrowser.open(url)
        except (webbrowser.Error, OSError):
            opened = False
        if not opened:
            print("Open the local URL above in your browser.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    serve_demo(IntegratedHandler, "Extract the full demo ZIP.")


class IntegratedHandler(DemoHandler):
    files = {
        "/": ("tabs.html", "text/html; charset=utf-8"),
        "/style.css": FILES["/style.css"],
        "/player.js": FILES["/player.js"],
        "/tabs.js": ("tabs.js", "text/javascript; charset=utf-8"),
        "/counting/": FILES["/"],
        "/counting/counting.mp4": ("yolo-media/counting.mp4", "video/mp4"),
        "/counting/counting-events.csv": ("yolo-media/counting-events.csv", "text/csv; charset=utf-8"),
        "/density/": ("density.html", "text/html; charset=utf-8"),
        **{f"/density/{name}": (f"yolo-media/{name}", kind) for name, kind in (
            ("density.mp4", "video/mp4"), ("density-frames.csv", "text/csv; charset=utf-8"),
            ("density-timing.csv", "text/csv; charset=utf-8"), ("density-summary.json", "application/json; charset=utf-8"))},
    }


if __name__ == "__main__":
    main()
