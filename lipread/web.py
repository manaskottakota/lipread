"""Serve the browser studio and an opt-in video-only inference API on loopback."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading

MAX_BYTES = 12 * 1024 * 1024
ASSETS = {"/": "index.html", "/index.html": "index.html", "/style.css": "style.css", "/app.js": "app.js", "/browser.js": "browser.js",
          "/fonts/playfair.woff": "fonts/playfair.woff",
          "/fonts/playfair-italic.woff": "fonts/playfair-italic.woff",
          "/fonts/inter.woff": "fonts/inter.woff",
          "/fonts/Playfair-OFL.txt": "fonts/Playfair-OFL.txt",
          "/fonts/Inter-OFL.txt": "fonts/Inter-OFL.txt"}
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".js": "text/javascript; charset=utf-8", ".woff": "font/woff", ".txt": "text/plain; charset=utf-8"}

def make_server(static, predictor=None, port=8765):
    """Create a loopback-only HTTP server. No CORS, clip storage or logging."""
    static = Path(static).resolve()
    default_static = Path(__file__).resolve().parents[1] / "web"
    local_studio = Path(__file__).resolve().with_name("studio.html")
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_payload(self, status, content_type, body):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Permissions-Policy", "camera=(self), microphone=()")
            self.send_header("Content-Security-Policy", "default-src 'self'; media-src 'self' blob:; frame-ancestors 'none'; connect-src 'self'")
            self.end_headers()
            self.wfile.write(body)

        def reply(self, status, body):
            self.send_payload(status, "application/json", json.dumps(body).encode())

        def trusted_host(self):
            port = self.server.server_port
            return self.headers.get("Host") in {f"localhost:{port}", f"127.0.0.1:{port}"}

        def do_GET(self):
            if not self.trusted_host():
                return self.reply(403, {"error": "Local requests only."})
            if self.path == "/api/status":
                return self.reply(200, {"ready": predictor is not None})
            if self.path not in ASSETS:
                return self.reply(404, {"error": "Not found."})
            file = static / ASSETS[self.path]
            if self.path in {"/", "/index.html"} and static == default_static and local_studio.is_file():
                file = local_studio
            if not file.is_file():
                return self.reply(404, {"error": "Studio asset missing."})
            self.send_payload(200, TYPES[file.suffix], file.read_bytes())

        def do_POST(self):
            if not self.trusted_host() or self.headers.get("Origin") != f'http://{self.headers.get("Host")}':
                return self.reply(403, {"error": "Open the local studio in your browser."})
            if self.path != "/api/predict":
                return self.reply(404, {"error": "Not found."})
            if predictor is None:
                return self.reply(503, {"error": "No checkpoint loaded."})
            mime = self.headers.get("Content-Type", "").split(";")[0].strip()
            if mime not in {"video/webm", "video/mp4"}:
                return self.reply(415, {"error": "Unsupported recording format."})
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = 0
            if not 0 < size <= MAX_BYTES:
                return self.reply(413, {"error": "Recording must be under 12 MB."})
            if not lock.acquire(blocking=False):
                return self.reply(429, {"error": "Another prediction is running."})
            try:
                self.connection.settimeout(20)
                raw = self.rfile.read(size)
                if len(raw) != size:
                    return self.reply(400, {"error": "Incomplete recording."})
                # OpenCV needs a file path. Use a private temporary directory and remove it
                # immediately, including on failure. Never retain or upload recordings.
                with tempfile.TemporaryDirectory(prefix="lipread-") as directory:
                    file = Path(directory) / ("clip.webm" if mime == "video/webm" else "clip.mp4")
                    file.write_bytes(raw)
                    text = predictor(file)
                self.reply(200, {"text": str(text)[:200]})
            except (ValueError, RuntimeError, OSError):
                self.reply(422, {"error": "Could not transcribe. Check lighting, face visibility, and clip format."})
            finally:
                lock.release()

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Trusted local real-data checkpoint")
    parser.add_argument("--lm", type=Path, help="Optional local character language model")
    parser.add_argument("--lm-weight", type=float, default=.15)
    parser.add_argument("--length-bonus", type=float, default=0.)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--static", type=Path, default=Path(__file__).resolve().parents[1] / "web")
    args = parser.parse_args()
    predictor = None
    if args.checkpoint:
        from .inference import load_real, predict
        from .vision import preprocess
        from .language import CharLanguageModel
        model = load_real(args.checkpoint)
        lm = CharLanguageModel.load(args.lm) if args.lm else None
        def predictor(path):
            return predict(model, preprocess(path), lm, args.lm_weight, args.length_bonus)
    server = make_server(args.static, predictor, args.port)
    print(f"Open http://localhost:{server.server_port} (camera and model stay local).")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == "__main__":
    main()
