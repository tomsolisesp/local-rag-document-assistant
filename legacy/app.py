"""Local web interface for the coffee manual assistant."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from urllib.error import URLError
from rag import Assistant

PAGE = Path(__file__).with_name("index.html").read_bytes()


class Handler(BaseHTTPRequestHandler):
    def send(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        self.send(200, "text/html; charset=utf-8", PAGE)

    def do_POST(self):
        if self.path != "/ask":
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/json":
            self.send_error(415)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8192:
                raise ValueError("Invalid request size.")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict) or not isinstance(data.get("question"), str):
                raise ValueError("Expected a text question.")
            result = self.server.assistant.ask(data["question"])
            status = 200
        except (ValueError, UnicodeError) as error:
            status, result = 400, {"error": str(error)}
        except (URLError, TimeoutError):
            status, result = 503, {"error": "The local model service is unavailable."}
        self.send(status, "application/json", json.dumps(result).encode())


if __name__ == "__main__":
    assistant = Assistant()
    port = int(os.getenv("COFFEE_WEB_PORT", "8787"))
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.assistant = assistant
        print(f"Coffee Manual Assistant: http://127.0.0.1:{port}", flush=True)
        server.serve_forever()
