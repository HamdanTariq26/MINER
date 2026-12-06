"""Start the local MINER chat application."""

import argparse
import json
import re
import shutil
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import uuid4
from time import perf_counter

from src.dashboard.codegen import render_code_preview
from src.dashboard.rendering import render_preview
from src.data_mining.chat_connection import ollama_model_limits, ollama_models
from src.data_mining.chat_settings import ChatSettings
from src.data_mining.chat_workflow import chat


ROOT = Path(__file__).resolve().parent
ASSETS = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/chat.js": ("chat.js", "text/javascript"),
}
ID = re.compile(r"[a-f0-9]{32}")
ARTIFACT = re.compile(r"/runs/([a-f0-9]{32})/(result\.json|dashboard\.html)")
MAX_UPLOAD = 200 * 1024 * 1024
MAX_JSON = 2 * 1024 * 1024


class Handler(BaseHTTPRequestHandler):
    def respond(self, content, mime="application/json", status=200, headers=None, *, frame="DENY"):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", frame)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(content)

    def reply(self, obj, status=200):
        self.respond(json.dumps(obj).encode(), status=status)

    def permitted(self, api=False):
        host = f"127.0.0.1:{self.server.server_port}"
        origin = self.headers.get("Origin")
        valid = self.headers.get("Host") == host and origin in {None, f"http://{host}"}
        if api:
            valid = valid and self.headers.get("X-MINER-Request") == "1"
        if not valid:
            self.reply({"error": "Open MINER at its local address."}, 403)
        return valid

    def do_GET(self):
        path = urlsplit(self.path).path
        if not self.permitted(api=path.startswith("/api/")):
            return
        try:
            if path in ASSETS:
                content, mime = self.server.assets[path]
                csp = ("default-src 'self'; object-src 'none'; base-uri 'none'; "
                       "frame-ancestors 'none'; frame-src 'self'; form-action 'none'")
                self.respond(content, mime,
                             headers={"Content-Security-Policy": csp})
            elif path == "/api/settings":
                self.reply(self.server.settings.public())
            elif path == "/api/models":
                self.reply({"models": ollama_models()})
            elif path == "/api/model-limits":
                model = parse_qs(urlsplit(self.path).query).get("model", [""])[0]
                self.reply(ollama_model_limits(model) if model else {"context": None, "output": None})
            elif match := ARTIFACT.fullmatch(path):
                run_id, name = match.groups()
                file = self.server.runs / run_id / name
                spec = file.with_suffix(".json")
                generated = file.with_name("dashboard-code.json")
                if name == "dashboard.html" and generated.is_file():
                    dashboard = json.loads(generated.read_text(encoding="utf-8"))
                    assets = getattr(self.server, "assets", {})
                    css = assets.get("/style.css", (b"",))[0].decode()
                    match = re.match(r":root\s*\{[^}]*\}", css)
                    theme = (match[0] if match else "") + "body{background:var(--canvas);color:var(--ink)}"
                    self.respond(render_code_preview(dashboard, theme=theme, hosted=True).encode(), "text/html",
                                 headers={"Content-Security-Policy": "frame-ancestors 'self'; sandbox allow-scripts"},
                                 frame="SAMEORIGIN")
                elif name == "dashboard.html" and spec.is_file():
                    dashboard = json.loads(spec.read_text(encoding="utf-8"))
                    csp = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                           "frame-ancestors 'self'; base-uri 'none'; form-action 'none'")
                    self.respond(render_preview(dashboard).encode(), "text/html",
                                 headers={"Content-Security-Policy": csp}, frame="SAMEORIGIN")
                else:
                    mime = "text/html" if name.endswith(".html") else "application/json"
                    self.respond(file.read_bytes(), mime)
            else:
                self.reply({"error": "Page not found."}, 404)
        except FileNotFoundError:
            self.reply({"error": "File not found."}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def length(self, maximum):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= maximum:
            raise ValueError(f"Invalid request size. Maximum is {maximum // (1024 * 1024)} MiB.")
        return length

    def do_POST(self):
        self.close_connection = True
        if not self.permitted(api=True):
            return
        try:
            path = urlsplit(self.path).path
            if path == "/api/upload":
                self.upload()
                return
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Send an application/json request.")
            payload = json.loads(self.rfile.read(self.length(MAX_JSON)))
            if not isinstance(payload, dict):
                raise ValueError("Send a JSON object.")
            if path == "/api/settings":
                self.server.settings.save(payload)
                self.reply(self.server.settings.public())
            elif path == "/api/chat":
                self.stream_chat(payload)
            else:
                self.reply({"error": "Endpoint not found."}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except ValueError as exc:
            self.reply({"error": str(exc)}, 400)
        except (KeyError, TypeError, AttributeError):
            self.reply({"error": "The request is missing valid fields."}, 400)
        except OSError:
            self.reply({"error": "MINER could not access its local files or provider."}, 500)

    def upload(self):
        size = self.length(MAX_UPLOAD)
        name = unquote(self.headers.get("X-MINER-Filename", ""))
        if (not name or len(name) > 150 or Path(name).name != name
                or re.search(r'[\x00-\x1f<>:"/\\|?*]', name)
                or name.endswith((" ", ".")) or Path(name).suffix.lower() not in {".csv", ".xlsx"}
                or Path(name).is_reserved()):
            raise ValueError("Choose a CSV or XLSX file with a valid filename.")
        upload = self.server.uploads / uuid4().hex
        upload.mkdir()
        try:
            with (upload / name).open("xb") as target:
                while size:
                    data = self.rfile.read(min(size, 1024 * 1024))
                    if not data:
                        raise ValueError("The file upload was interrupted.")
                    target.write(data)
                    size -= len(data)
        except (OSError, ValueError):
            shutil.rmtree(upload)
            raise
        self.reply({"id": upload.name, "name": name}, 201)

    def stream_chat(self, payload):
        started = perf_counter()
        upload = payload.get("dataset")
        previous_id = payload.get("result")
        for key in (upload, previous_id):
            if key is not None and (not isinstance(key, str) or not ID.fullmatch(key)):
                raise ValueError("Invalid dataset or result identifier.")
        if upload and not (self.server.uploads / upload).is_dir():
            raise ValueError("This dataset is unavailable. Attach the file again.")
        dataset = next((self.server.uploads / upload).iterdir(), None) if upload else None
        previous = None
        if previous_id:
            previous_path = self.server.runs / previous_id / "result.json"
            if not previous_path.is_file():
                raise ValueError("This analysis result is unavailable. Run the analysis again.")
            previous = json.loads(previous_path.read_text(encoding="utf-8"))
        config = self.server.settings.snapshot()
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()

        phase = "setup"
        phase_started = started
        phases = {}

        def switch_phase(next_phase, now):
            nonlocal phase, phase_started
            phases[phase] = phases.get(phase, 0) + now - phase_started
            phase = next_phase
            phase_started = now

        def emit(kind, **fields):
            if kind == "status" and fields.get("phase") and fields["phase"] != phase:
                switch_phase(fields["phase"], perf_counter())
            self.wfile.write((json.dumps({"type": kind, **fields}, ensure_ascii=False) + "\n").encode())
            self.wfile.flush()

        run = self.server.runs / uuid4().hex
        try:
            run.mkdir()
            chat(config, payload.get("messages"), dataset, run, previous, emit)
            ended = perf_counter()
            switch_phase(None, ended)
            timing = {"total_seconds": round(ended - started, 3),
                      "phases": {key: round(seconds, 3) for key, seconds in phases.items()}}
            if (run / "result.json").is_file() or (run / "dashboard-code.json").is_file():
                (run / "timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
            emit("timing", **timing)
            emit("done")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except ValueError as exc:
            emit("error", text=str(exc))
        except OSError:
            emit("error", text="MINER could not reach the selected model provider or access a local file.")
        except Exception:
            emit("error", text="MINER could not complete this request.")
        finally:
            if run.is_dir() and not any(run.iterdir()):
                run.rmdir()


class LocalChatServer(ThreadingHTTPServer):
    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.allow_reuse_address = False
            self.allow_reuse_port = False
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    directory = ROOT / ".miner-chat"
    directory.mkdir(exist_ok=True)
    try:
        server = LocalChatServer(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        parser.exit(1, f"Could not start MINER on port {args.port}: {exc}\n")
    with server:
        server.assets = {
            url: ((ROOT / "frontend" / name).read_bytes(), mime)
            for url, (name, mime) in ASSETS.items()
        }
        server.settings = ChatSettings(directory / "settings.json")
        server.uploads = directory / "uploads"
        server.runs = directory / "runs"
        for path in (server.uploads, server.runs):
            path.mkdir(exist_ok=True)
        print(f"MINER chat is available at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
