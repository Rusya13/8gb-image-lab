"""The local web page: http://127.0.0.1:8188

    python -m app.server [--port 8188] [--model qwen-turbo]

Serves one page (app/static/index.html) and a small JSON API. Listens on 127.0.0.1 only;
nothing leaves your PC except the first-run model download from Hugging Face.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import io
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import monitor
from .engine import MODELS, Engine, versions

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "outputs"
MAX_BODY = 40 * 2**20
SIZES = [(512, 512), (768, 768), (1024, 1024), (1344, 768), (768, 1344), (1344, 1344)]

engine = Engine(log=lambda m: print(m, flush=True))
job = {"running": False, "started": 0.0, "what": "", "last": None, "error": "", "svg_last": None}


class SvgProcess:
    """Unlimited-SVG (app/svg_service.py) in its own environment, .venv-svg (setup-svg.bat):
    its code needs transformers 4.46, the image models need 5.x. Started when an SVG is
    asked for, stopped before the next picture, so the two never share the card."""

    def __init__(self):
        venv = ROOT.parent / ".venv-svg"
        self.python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        self.installed_flag = venv / "installed.txt"
        self.proc: subprocess.Popen | None = None
        # An Unlimited-SVG service you already run on this PC ("127.0.0.1:8796"): use it instead
        # of starting a second copy of the model, which would not fit beside it.
        self.external = os.environ.get("EIGHTGB_SVG_SERVICE", "").strip()
        self.host, self.port = (self.external.rsplit(":", 1) if self.external else ("127.0.0.1", "8189"))

    @property
    def installed(self) -> bool:
        return bool(self.external) or (self.python.exists() and self.installed_flag.exists())

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _call(self, method: str, path: str, body: bytes | None = None, ctype: str = "", timeout: float = 5):
        conn = http.client.HTTPConnection(self.host, int(self.port), timeout=timeout)
        try:
            conn.request(method, path, body, {"Host": f"{self.host}:{self.port}", **({"Content-Type": ctype} if ctype else {})})
            resp = conn.getresponse()
            return resp.status, json.loads(resp.read() or b"{}")
        finally:
            conn.close()

    def start(self) -> None:
        if self.running:
            return
        if self.external:
            try:
                if self._call("GET", "/health")[0] == 200:
                    return
            except OSError:
                pass
            raise RuntimeError(f"the SVG service at {self.external} (EIGHTGB_SVG_SERVICE) is not answering")
        if not self.installed:
            raise RuntimeError("SVG is not installed. Close this window and run setup-svg.bat once "
                               "(about 2.5 GB of packages), then run.bat again.")
        OUT.mkdir(exist_ok=True)
        log = open(OUT / "svg-service.log", "ab")
        self.proc = subprocess.Popen([str(self.python), "-u", str(ROOT / "svg_service.py"), "--port", str(self.port),
                                      "--idle-unload", "600"], stdout=log, stderr=subprocess.STDOUT,
                                     cwd=str(ROOT.parent), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for _ in range(120):
            if not self.running:
                raise RuntimeError("the SVG service stopped while starting; see outputs\\svg-service.log")
            try:
                if self._call("GET", "/health")[0] == 200:
                    return
            except OSError:
                pass
            time.sleep(0.5)
        raise RuntimeError("the SVG service did not start within a minute; see outputs\\svg-service.log")

    def stop(self) -> None:
        if self.running:
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def convert(self, png: bytes, temperature: float, max_tokens: int) -> dict:
        boundary = os.urandom(12).hex()
        body = b"".join([
            f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="picture.png"\r\n'
            f"Content-Type: image/png\r\n\r\n".encode() + png + b"\r\n",
            f'--{boundary}\r\nContent-Disposition: form-data; name="temperature"\r\n\r\n{temperature}\r\n'.encode(),
            f'--{boundary}\r\nContent-Disposition: form-data; name="max_tokens"\r\n\r\n{max_tokens}\r\n'.encode(),
            f"--{boundary}--\r\n".encode()])
        status, answer = self._call("POST", "/v1/svg", body, f"multipart/form-data; boundary={boundary}", timeout=3600)
        if status != 200:
            raise RuntimeError(answer.get("error") or f"SVG service answered {status}")
        return answer


svg = SvgProcess()
history: list[dict] = []
job_lock = threading.Lock()


def _models() -> list[dict]:
    return [{"key": m.key, "title": m.title, "steps": m.steps, "can_edit": m.can_edit, "licence": m.licence,
             "download_gb": m.download_gb} for m in MODELS.values()]


def _status() -> dict:
    return {**monitor.snapshot(), "progress": engine.progress, "loaded": engine.key,
            "running": job["running"], "what": job["what"],
            "elapsed": round(time.time() - job["started"], 1) if job["running"] else 0,
            "last": job["last"], "error": job["error"], "history": history[-12:],
            "svg": {"installed": svg.installed, "running": svg.running, "last": job["svg_last"]}}


def _run_svg(req: dict) -> None:
    """Picture -> SVG: unload the image model, start the SVG process, convert, save beside it."""
    try:
        from PIL import Image

        if req.get("file"):
            name = Path(str(req["file"])).name
            src = OUT / name
            if src.suffix != ".png" or not src.is_file():
                raise ValueError("no such picture")
            png, stem = src.read_bytes(), src.stem
        elif req.get("image"):
            with Image.open(io.BytesIO(base64.b64decode(req["image"].split(",", 1)[-1]))) as im:
                buf = io.BytesIO()
                im.convert("RGBA" if "A" in im.getbands() else "RGB").save(buf, "PNG")
            png, stem = buf.getvalue(), f"{time.strftime('%Y%m%d-%H%M%S')}-upload"
            OUT.mkdir(exist_ok=True)
            (OUT / f"{stem}.png").write_bytes(png)
        else:
            raise ValueError("send a picture: file (from outputs) or image")
        temperature = float(req.get("temperature", 0))
        max_tokens = int(req.get("max_tokens", 16000))
        if engine.key is not None:
            job["what"] = "unloading the image model (the SVG model needs the card)"
            engine.unload()
        job["what"] = "starting the SVG model"
        svg.start()
        job["what"] = "making the SVG (the first time this downloads 6.7 GB; then about 20 s to load)"
        answer = svg.convert(png, temperature, max_tokens)
        (OUT / f"{stem}.svg").write_text(answer["svg"], encoding="utf-8")
        job["svg_last"] = {"file": f"{stem}.svg", "picture": f"{stem}.png", "seconds": answer.get("seconds"),
                           "tokens": answer.get("tokens"), "vram_peak_gb": answer.get("vram_peak_gb"),
                           "kb": round(len(answer["svg"]) / 1024, 1), "repaired": answer.get("repaired"),
                           "temperature": temperature}
        job["error"] = ""
    except Exception as e:  # shown on the page; the server keeps running
        traceback.print_exc()
        job["error"] = f"SVG: {e}"
    finally:
        job["running"] = False
        job["what"] = ""


def _run(req: dict) -> None:
    """One job at a time: load the model if needed, then draw."""
    try:
        from PIL import Image

        key = req.get("model", "qwen-turbo")
        if key not in MODELS:
            raise ValueError(f"unknown model {key}")
        load = None
        if svg.running:   # the two models do not share an 8 GB card
            job["what"] = "stopping the SVG model"
            svg.stop()
        if engine.key != key:
            job["what"] = f"loading {MODELS[key].title} (the first time this converts the model: minutes)"
            load = engine.load(key)
        image = None
        if req.get("image"):
            raw = base64.b64decode(req["image"].split(",", 1)[-1])
            image = Image.open(io.BytesIO(raw))
            image.load()
        width, height = int(req.get("width", 1024)), int(req.get("height", 1024))
        if not (256 <= width <= 2048 and 256 <= height <= 2048) or width % 32 or height % 32:
            raise ValueError("width and height must be multiples of 32 between 256 and 2048")
        job["what"] = "editing" if image is not None else "drawing"
        picture, stats = engine.draw(str(req.get("prompt", ""))[:4000], width, height,
                                     int(req.get("seed", 0)), image=image)
        if picture is None:
            raise RuntimeError(stats["error"])
        OUT.mkdir(exist_ok=True)
        name = f"{time.strftime('%Y%m%d-%H%M%S')}-{key}-{width}x{height}.png"
        picture.save(OUT / name)
        stats.update(file=name, load_s=load["load_s"] if load else 0.0, title=MODELS[key].title)
        job["last"] = stats
        history.append({k: stats[k] for k in ("title", "width", "height", "steps", "seconds", "vram_peak_mb",
                                               "ram_peak_mb", "shared_growth_mb", "edit", "file", "load_s")})
        job["error"] = ""
    except Exception as e:  # shown on the page; the server keeps running
        traceback.print_exc()
        job["error"] = f"{type(e).__name__}: {e}"
    finally:
        job["running"] = False
        job["what"] = ""


class Handler(BaseHTTPRequestHandler):
    server_version = "8gb-image-lab"

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _local(self) -> bool:
        """Only this PC's browser: refuses requests that name another host (DNS rebinding)."""
        host = (self.headers.get("Host") or "").split(":")[0]
        if host not in ("127.0.0.1", "localhost"):
            self._json(403, {"error": "local use only"})
            return False
        return True

    def do_GET(self):
        if not self._local():
            return
        path = self.path.split("?")[0]
        if path == "/":
            self._send(200, (ROOT / "static" / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/status":
            self._json(200, _status())
        elif path == "/api/info":
            self._json(200, {"models": _models(), "sizes": SIZES, "versions": versions()})
        elif path.startswith("/outputs/"):
            name = path.rsplit("/", 1)[-1]
            file = OUT / name
            if "/" in name or "\\" in name or ".." in name or not file.is_file() or file.suffix not in (".png", ".svg"):
                self._json(404, {"error": "not found"})
            elif file.suffix == ".svg":
                # model output: shown through <img> (no scripts run there); opened on its own it is sandboxed
                self.send_response(200)
                body = file.read_bytes()
                self.send_header("Content-Type", "image/svg+xml")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; sandbox")
                self.end_headers()
                self.wfile.write(body)
            else:
                self._send(200, file.read_bytes(), "image/png")
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._local():
            return
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            return self._json(415, {"error": "send application/json"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self._json(400, {"error": "bad Content-Length"})
        if not 0 <= length <= MAX_BODY:
            return self._json(413, {"error": "too large"})
        try:
            req = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": "bad JSON"})
        if self.path == "/api/generate":
            with job_lock:
                if job["running"]:
                    return self._json(409, {"error": "busy: one picture at a time"})
                job.update(running=True, started=time.time(), what="starting", error="")
            threading.Thread(target=_run, args=(req,), daemon=True).start()
            self._json(202, {"ok": True})
        elif self.path == "/api/svg":
            with job_lock:
                if job["running"]:
                    return self._json(409, {"error": "busy: one job at a time"})
                if not svg.installed:
                    return self._json(400, {"error": "SVG is not installed: run setup-svg.bat once, then run.bat again"})
                job.update(running=True, started=time.time(), what="starting", error="")
            threading.Thread(target=_run_svg, args=(req,), daemon=True).start()
            self._json(202, {"ok": True})
        elif self.path == "/api/unload":
            with job_lock:
                if job["running"]:
                    return self._json(409, {"error": "busy"})
                engine.unload()
                svg.stop()
            self._json(200, {"ok": True})
        else:
            self._json(404, {"error": "not found"})

    def log_message(self, fmt, *args):
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8188)
    ap.add_argument("--open", action="store_true", help="open the page in your browser")
    a = ap.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"\n  Open  http://127.0.0.1:{a.port}  in your browser.  Ctrl+C here to stop.\n", flush=True)
    if a.open:
        import webbrowser

        threading.Timer(1.0, webbrowser.open, args=(f"http://127.0.0.1:{a.port}",)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        svg.stop()


if __name__ == "__main__":
    main()
