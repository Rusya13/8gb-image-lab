#!/usr/bin/env python3
"""Unlimited-SVG for the 8 GB Image Lab: one picture in, one editable SVG out.

Model: baidu/Unlimited-SVG (MIT; 3B MoE on DeepSeek-OCR). It converts a picture into
SVG; it does not draw from a text prompt. Its code needs transformers 4.46, so it runs
in its own environment (.venv-svg, made by setup-svg.bat) as a separate process. The
lab's server starts it when you press Make SVG, after unloading the image model, and
stops it before the next picture.

    python app/svg_service.py --port 8189 [--idle-unload 600]

To fit 8 GB: the language model in 4-bit NF4 (vision in BF16; about 2.7 GB on the card,
peak about 4 GB), the image encoder's global attention in slices (whole, at 2048 px its
6.4 GB position bias spills into system RAM), and the weights copied once with the
safetensors metadata the 4-bit loader needs.

API: GET /health; POST /v1/svg multipart image, temperature (0), max_tokens (16000)
-> {svg, seconds, tokens, vram_peak_gb} or {error}. Only 127.0.0.1 unless --tailnet
or --lan is given.
"""

from __future__ import annotations

import argparse
import email.parser
import email.policy
import gc
import io
import ipaddress
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from xml.etree import ElementTree

MODEL_ID = "baidu/Unlimited-SVG"
MAX_BODY = 32 * 2**20          # one uploaded picture
MAX_TOKENS = 30000             # the model's limit
#: Free VRAM needed before loading: 4bit peaked at 3.9-4.2 GB on an RTX 3070, and the
#: CUDA context and cache need room beside it.
NEED_FREE_GB = float(os.environ.get("USVG_NEED_FREE_GB", "5.5"))
#: Weights on the card: "4bit" (default; the language model in NF4, vision in BF16),
#: "8bit" (INT8: on the RTX 3070 2.6x slower than 4bit and no better) or "bf16"
#: (needs a card with more than 8 GB).
QUANT = os.environ.get("USVG_QUANT", "4bit")

LOG_LOCK = threading.Lock()


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


class Model:
    """The model, loaded on demand and dropped after an idle spell. Every use goes
    through `run`, which holds `busy` so jobs run one at a time."""

    def __init__(self, idle_unload: int, job_log: Path | None):
        self.idle_unload = idle_unload
        self.job_log = job_log
        self.busy = threading.Lock()
        self.state = "unloaded"
        self.model = None
        self.tokenizer = None
        self.waiting = 0
        self.last_used = time.time()
        self.gen = {}
        self.last = None
        import torch  # noqa: F401  (fail at start, not on the first request)
        threading.Thread(target=self._idle_watch, daemon=True).start()

    # --- GPU facts -------------------------------------------------------------
    @staticmethod
    def gpu() -> dict:
        import torch
        if not torch.cuda.is_available():
            return {"gpu": None, "vram_free_gb": 0.0, "vram_total_gb": 0.0}
        free, total = torch.cuda.mem_get_info()
        return {"gpu": torch.cuda.get_device_name(0), "vram_free_gb": round(free / 2**30, 2),
                "vram_total_gb": round(total / 2**30, 2)}

    def health(self) -> dict:
        g = self.gpu()
        return {"ok": g["gpu"] is not None, "model": MODEL_ID, "quant": QUANT, "model_loaded": self.model is not None,
                "image_service_loaded": image_service_models() if self.model is None else [],
                "state": self.state, **g, "queue": self.waiting, "need_free_gb": NEED_FREE_GB,
                "idle_unload_s": self.idle_unload, "max_tokens": MAX_TOKENS,
                "defaults": {"temperature": 0, "max_tokens": 16000}, "last_job": self.last}

    # --- load / unload ---------------------------------------------------------
    def _load(self) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from safetensors import safe_open
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer

        loaded = image_service_models()
        if loaded:
            raise Busy(f"the image service ({IMAGE_SERVICE}) has {', '.join(loaded)} loaded. It keeps a model for an "
                       "hour after its last picture, and together the two do not fit this PC's 8 GB card and "
                       "16 GB of RAM. Try again later, or restart the image service to unload it.")
        free = self.gpu()["vram_free_gb"]
        if free < NEED_FREE_GB:
            raise Busy(f"the GPU has {free} GB free and Unlimited-SVG needs about {NEED_FREE_GB} GB. "
                       "Another program is using the graphics card: close it or unload its model, then try again.")
        self.state = "loading"
        t = time.time()
        path = snapshot_download(MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        options = {"low_cpu_mem_usage": True}
        weights = list(Path(path).glob("model*.safetensors"))
        if len(weights) == 1:
            with safe_open(weights[0], framework="pt", device="cpu") as shard:
                if shard.metadata() is None:   # no metadata: transformers refuses the lazy path
                    options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}
        if QUANT == "bf16":
            model = AutoModel.from_pretrained(path, trust_remote_code=True, use_safetensors=True,
                                              torch_dtype=torch.bfloat16, attn_implementation="eager",
                                              **options).eval().cuda()
        else:
            # The 8 GB card cannot hold the 6.2 GB of BF16 weights beside the desktop and
            # the 2048 px image pass: quantise the language model's linear layers and keep
            # the vision encoders (SAM, CLIP), the projector and lm_head in BF16.
            from transformers import BitsAndBytesConfig
            skip = ["sam_model", "vision_model", "projector", "lm_head"]
            bnb = (BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip) if QUANT == "8bit" else
                   BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=skip))
            options.pop("state_dict", None)
            model = AutoModel.from_pretrained(with_metadata(Path(path)), trust_remote_code=True, use_safetensors=True,
                                              torch_dtype=torch.bfloat16, attn_implementation="eager",
                                              quantization_config=bnb, device_map={"": 0},
                                              low_cpu_mem_usage=True).eval()
        original = model.generate

        def generate(*args, **kwargs):
            kwargs.pop("temperature", None)
            kwargs.update(max_new_tokens=self.gen["max_tokens"], no_repeat_ngram_size=0, repetition_penalty=1)
            if self.gen["temperature"] > 0:
                kwargs.update(do_sample=True, temperature=self.gen["temperature"])
            else:
                kwargs.update(do_sample=False)
            out = original(*args, **kwargs)
            prompt = kwargs.get("input_ids", args[0] if args else None)
            if hasattr(prompt, "shape") and hasattr(out, "shape"):
                self.gen["tokens"] = int(out.shape[-1] - prompt.shape[-1])
            return out

        model.generate = generate
        log(f"SAM attention in {SAM_CHUNK}-row slices ({chunk_sam_attention(model)} blocks)")
        self.model = model
        self.state = "idle"
        log(f"{MODEL_ID} ({QUANT}) loaded in {time.time() - t:.0f} s, "
            f"{torch.cuda.memory_allocated() / 2**30:.2f} GB on the card")

    def _unload(self, why: str) -> None:
        import torch
        self.model = None
        self.tokenizer = None
        gc.collect()
        torch.cuda.empty_cache()
        self.state = "unloaded"
        log(f"{MODEL_ID} unloaded ({why})")

    def _idle_watch(self) -> None:
        while True:
            time.sleep(15)
            if self.model is not None and time.time() - self.last_used > self.idle_unload:
                if self.busy.acquire(blocking=False):
                    try:
                        if self.model is not None and time.time() - self.last_used > self.idle_unload:
                            self._unload(f"idle {self.idle_unload} s")
                    finally:
                        self.busy.release()

    # --- one job ---------------------------------------------------------------
    def run(self, data: bytes, temperature: float, max_tokens: int) -> dict:
        from PIL import Image, ImageOps
        import torch

        with Image.open(io.BytesIO(data)) as im:
            im.load()
            size = f"{im.width}x{im.height}"
            prepared = ImageOps.pad(flatten_alpha(ImageOps.exif_transpose(im)), (2048, 2048),
                                    method=Image.Resampling.BICUBIC, color=(127, 127, 127))
        self.waiting += 1
        try:
            self.busy.acquire()
        finally:
            self.waiting -= 1
        t = time.time()
        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "image": size, "temperature": temperature,
               "max_tokens": max_tokens}
        try:
            if self.model is None:
                self._load()
            self.state = "busy"
            torch.cuda.reset_peak_memory_stats()
            self.gen = {"temperature": temperature, "max_tokens": max_tokens, "tokens": None}
            try:
                with tempfile.TemporaryDirectory() as d, torch.inference_mode():
                    src = Path(d) / "input.png"
                    prepared.save(src)
                    raw = self.model.infer(self.tokenizer, prompt="<image> SVG:", image_file=str(src),
                                           output_path=d, base_size=2048, image_size=2048,
                                           crop_mode=False, eval_mode=True)
            except torch.cuda.OutOfMemoryError:
                self._unload("out of memory")
                raise Busy("the GPU ran out of memory during this picture. Try a smaller max_tokens, "
                           "or try again when the card is free.")
            tokens = self.gen.get("tokens") or len(self.tokenizer.encode(raw))
            result = {"seconds": round(time.time() - t, 1), "tokens": tokens,
                      "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
            if not match:
                why = "hit max_tokens" if tokens >= max_tokens else "no closing </svg>"
                raise Incomplete(f"the SVG is incomplete ({why} after {tokens} tokens). "
                                 "Raise max_tokens (up to 30000), or for photos try temperature 0.5-0.8.",
                                 result)
            svg = match.group()
            try:
                ElementTree.fromstring(svg)
            except ElementTree.ParseError as exc:
                fixed = repair_svg(svg)
                if fixed is None:
                    raise Incomplete(f"the SVG is not valid XML ({exc}) and could not be repaired. "
                                     "Try again with temperature 0.2-0.5.", result)
                result["repaired"] = str(exc)
                svg = fixed
            result["svg"] = crop_to_picture(svg, *map(int, size.split("x")))
            row.update({k: v for k, v in result.items() if k != "svg"}, ok=True, svg_kb=round(len(result["svg"]) / 1024, 1))
            return result
        except Exception as exc:
            row.update(seconds=round(time.time() - t, 1), ok=False, error=str(exc)[:300])
            if isinstance(exc, Incomplete):
                row.update(exc.result)
            raise
        finally:
            self.last_used = time.time()
            if self.model is not None:
                self.state = "idle"
            try:
                row.setdefault("vram_peak_gb", round(torch.cuda.max_memory_allocated() / 2**30, 2))
            except Exception:
                pass
            self.last = row
            self.busy.release()
            self._write_log(row)

    def _write_log(self, row: dict) -> None:
        log("job " + json.dumps(row))
        if self.job_log:
            with LOG_LOCK:
                self.job_log.parent.mkdir(parents=True, exist_ok=True)
                with open(self.job_log, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")


#: Query rows per slice in the SAM encoder's global attention (see chunk_sam_attention).
SAM_CHUNK = int(os.environ.get("USVG_SAM_CHUNK", "1024"))


def chunk_sam_attention(model) -> int:
    """The SAM encoder's global-attention blocks add a relative-position bias as a
    dense (heads, HW, HW) mask: at 2048 px that is 16384^2 x 12 heads, 6.4 GB in BF16,
    which on an 8 GB card spills into system RAM. Compute the same attention in slices
    of SAM_CHUNK query rows (about 0.4 GB of bias each). Returns the blocks patched."""
    import torch
    import torch.nn.functional as F

    patched = set()
    for m in model.modules():
        cls = type(m)
        if cls.__name__ != "Attention" or not hasattr(m, "rel_pos_h") or cls in patched:
            continue
        add_rel = sys.modules[cls.__module__].add_decomposed_rel_pos

        def forward(self, x, _add_rel=add_rel):
            B, H, W, _ = x.shape
            qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)
            if not self.use_rel_pos:
                q, k, v = (t.view(B, self.num_heads, H * W, -1) for t in (q, k, v))
                out = F.scaled_dot_product_attention(q, k, v)
            else:
                rel_h, rel_w = _add_rel(q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))
                q, k, v = (t.view(B, self.num_heads, H * W, -1) for t in (q, k, v))
                rel_h = rel_h.view(B, self.num_heads, rel_h.size(1), rel_h.size(2), rel_h.size(3))
                rel_w = rel_w.view(B, self.num_heads, rel_w.size(1), rel_w.size(2), rel_w.size(3))
                out = torch.empty_like(q)
                for s in range(0, H * W, SAM_CHUNK):
                    e = min(s + SAM_CHUNK, H * W)
                    bias = (rel_h[:, :, s:e] + rel_w[:, :, s:e]).view(B, self.num_heads, e - s, -1)
                    out[:, :, s:e] = F.scaled_dot_product_attention(q[:, :, s:e], k, v, attn_mask=bias)
            out = out.view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
            return self.proj(out)

        cls.forward = forward
        patched.add(cls)
    return sum(1 for m in model.modules() if type(m) in patched and m.use_rel_pos)


def with_metadata(src: Path) -> Path:
    """The released weights file has no safetensors metadata, which transformers'
    quantised (lazy) loader needs. Make, once, a copy of the model folder next to
    this script whose weights carry {"format": "pt"}; return its path."""
    import shutil
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    dst = Path(os.environ.get("USVG_MODEL_DIR", Path.home() / ".cache" / "8gb-image-lab" / "unlimited-svg"))
    stamp = dst / ".source"
    if stamp.exists() and stamp.read_text() == str(src.resolve()):
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.suffix != ".safetensors":
            shutil.copyfile(f, dst / f.name)
        elif f.is_dir():
            shutil.copytree(f, dst / f.name, dirs_exist_ok=True)
    for f in src.glob("*.safetensors"):
        with safe_open(f, framework="pt", device="cpu") as shard:
            meta = shard.metadata()
        if meta is None:
            log(f"adding safetensors metadata to {f.name} (once)")
            save_file(load_file(f), dst / f.name, metadata={"format": "pt"})
        else:
            shutil.copyfile(f, dst / f.name)
    stamp.write_text(str(src.resolve()))
    return dst


class Busy(Exception):
    """Not enough GPU memory: 503."""


class Incomplete(Exception):
    """The model answered, but not with a whole SVG: 422."""

    def __init__(self, msg: str, result: dict):
        super().__init__(msg)
        self.result = result


def repair_svg(svg: str) -> str | None:
    """The model sometimes slips once in a long SVG (an attribute written twice, a stray
    character). lxml's recovering parser keeps everything else; None if it cannot, or if
    it would drop more than a few elements."""
    attr = re.compile(r"""\s+([\w:.-]+)\s*=\s*("[^"]*"|'[^']*')""")

    def dedupe(m):   # an attribute written twice in one tag: keep the first
        seen, parts = set(), []
        for a in attr.finditer(m.group(2)):
            if a.group(1) not in seen:
                seen.add(a.group(1))
                parts.append(a.group(0))
        return f"<{m.group(1)}{''.join(parts)}{m.group(3)}>"

    svg = re.sub(r"""<([A-Za-z][\w:.-]*)((?:\s+[\w:.-]+\s*=\s*(?:"[^"]*"|'[^']*'))*)(\s*/?)>""", dedupe, svg)
    try:
        ElementTree.fromstring(svg)
        return svg
    except ElementTree.ParseError:
        pass
    try:
        from lxml import etree
    except ImportError:
        return None
    root = etree.fromstring(svg.encode("utf-8"), etree.XMLParser(recover=True, huge_tree=True))
    if root is None or etree.QName(root).localname != "svg":
        return None
    kept = sum(1 for _ in root.iter())
    if kept < 0.95 * len(re.findall(r"<(?![/!?])", svg)) - 5:   # the slip cost more than a few elements
        return None
    out = etree.tostring(root, encoding="unicode")
    try:
        ElementTree.fromstring(out)
    except ElementTree.ParseError:
        return None
    return out


#: Another image service on this PC whose loaded model would not fit beside this one
#: ("host:port" with a /health that lists loaded models); empty: no check.
IMAGE_SERVICE = os.environ.get("USVG_IMAGE_SERVICE", "")


def image_service_models() -> list[str]:
    """Models the image service on this PC has loaded (Qwen-Image keeps parts on the card
    and about 10 GB in RAM while loaded). [] if none or it is not running."""
    import http.client
    if not IMAGE_SERVICE:
        return []
    try:
        conn = http.client.HTTPConnection(IMAGE_SERVICE, timeout=3)
        conn.request("GET", "/health", headers={"Host": IMAGE_SERVICE})
        h = json.loads(conn.getresponse().read())
        conn.close()
    except (OSError, ValueError):
        return []
    models = (h.get("options") or {}).get("models") or {}
    names = [n for n, m in models.items() if isinstance(m, dict) and m.get("loaded")]
    if not models and h.get("state") not in (None, "unloaded"):
        names = [h.get("model", "a model")]
    return names


def crop_to_picture(svg: str, w: int, h: int) -> str:
    """The model saw the picture centred on a grey 2048x2048 square and draws that
    square. Set the root's viewBox (and width/height) to the picture's own area so the
    SVG has the picture's shape; nothing inside is changed."""
    head = re.match(r"<svg\b[^>]*>", svg)
    if not head:
        return svg
    tag = head.group()
    vb = re.search(r'viewBox="\s*([-\d.eE]+)[\s,]+([-\d.eE]+)[\s,]+([-\d.eE]+)[\s,]+([-\d.eE]+)\s*"', tag)
    if vb:
        x0, y0, vw, vh = map(float, vb.groups())
    else:
        dims = [re.search(rf'\b{a}="([\d.]+)(px)?"', tag) for a in ("width", "height")]
        if not all(dims):
            return svg
        x0, y0, vw, vh = 0.0, 0.0, float(dims[0].group(1)), float(dims[1].group(1))
    s = min(2048 / w, 2048 / h)
    cw, ch = w * s, h * s
    kx, ky = vw / 2048, vh / 2048
    box = [x0 + (2048 - cw) / 2 * kx, y0 + (2048 - ch) / 2 * ky, cw * kx, ch * ky]
    box = " ".join(f"{v:.6g}" for v in box)
    new = re.sub(r'\s(viewBox|width|height)="[^"]*"', "", tag)
    new = new[:-1].rstrip("/").rstrip() + f' width="{w}" height="{h}" viewBox="{box}"' + (" />" if tag.endswith("/>") else ">")
    return new + svg[head.end():]


def flatten_alpha(image):
    from PIL import Image
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def parse_multipart(ctype: str, body: bytes) -> dict:
    """Fields of a multipart/form-data body: name -> bytes."""
    msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        b"Content-Type: " + ctype.encode("latin-1") + b"\r\n\r\n" + body)
    if not msg.is_multipart():
        raise ValueError("expected multipart/form-data")
    fields = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name:
            fields[name] = part.get_payload(decode=True) or b""
    return fields


# --- HTTP ----------------------------------------------------------------------

#: Tailscale's address ranges: the only peers the tailnet listener answers.
TAILNET4 = ipaddress.ip_network("100.64.0.0/10")
TAILNET6 = ipaddress.ip_network("fd7a:115c:a1e0::/48")


def _ip(addr: str):
    ip = ipaddress.ip_address(addr.split("%")[0])
    return ip.ipv4_mapped if getattr(ip, "ipv4_mapped", None) else ip


def in_tailnet(addr: str) -> bool:
    ip = _ip(addr)
    return ip.is_loopback or ip in (TAILNET4 if ip.version == 4 else TAILNET6)


def make_handler(model: Model, token: str | None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "usvg/1"

        def log_message(self, fmt, *args):  # quiet: jobs are logged by Model
            pass

        def _json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _allowed(self) -> str | None:
            """None if the request may go on, else why not."""
            srv = self.server
            port = srv.server_address[1]
            host = self.headers.get("Host", "").lower()
            if host not in {f"{n}:{port}" for n in srv.names}:
                return "bad Host"
            if not srv.peer_ok(self.client_address[0]):
                return "not allowed from this address"
            if srv.need_token and not secrets.compare_digest(
                    self.headers.get("X-SVG-Token", ""), token or "\0"):
                return "missing or wrong X-SVG-Token"
            return None

        def do_GET(self) -> None:  # noqa: N802
            why = self._allowed()
            if why:
                return self._json(403, {"error": why})
            if self.path.split("?")[0] != "/health":
                return self._json(404, {"error": "not found; GET /health or POST /v1/svg"})
            self._json(200, model.health())

        def do_POST(self) -> None:  # noqa: N802
            why = self._allowed()
            if why:
                return self._json(403, {"error": why})
            if self.path.split("?")[0] != "/v1/svg":
                return self._json(404, {"error": "not found; POST /v1/svg"})
            ctype = self.headers.get("Content-Type", "")
            if not ctype.lower().startswith("multipart/form-data"):
                return self._json(415, {"error": "send multipart/form-data with an 'image' file"})
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                return self._json(413, {"error": f"body must be 1 byte to {MAX_BODY // 2**20} MB"})
            try:
                fields = parse_multipart(ctype, self.rfile.read(length))
                data = fields.get("image")
                if not data:
                    raise ValueError("no 'image' field")
                temperature = float(fields.get("temperature", b"0") or 0)
                max_tokens = int(fields.get("max_tokens", b"16000") or 16000)
                if not 0 <= temperature <= 1.5:
                    raise ValueError("temperature must be 0..1.5 (0-0.3 diagrams, 0.5-0.8 photos)")
                if not 256 <= max_tokens <= MAX_TOKENS:
                    raise ValueError(f"max_tokens must be 256..{MAX_TOKENS}")
                from PIL import Image
                Image.open(io.BytesIO(data)).verify()
            except Exception as exc:  # noqa: BLE001
                return self._json(400, {"error": f"bad request: {exc}"})
            try:
                self._json(200, model.run(data, temperature, max_tokens))
            except Busy as exc:
                self._json(503, {"error": str(exc)})
            except Incomplete as exc:
                self._json(422, {"error": str(exc), **exc.result})
            except Exception as exc:  # noqa: BLE001
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"[:800]})

    return Handler


class Server4(ThreadingHTTPServer):
    daemon_threads = True


class Server6(Server4):
    address_family = socket.AF_INET6


def listen(ip: str, port: int, handler, names, peer_ok, need_token: bool):
    cls = Server6 if ":" in ip else Server4
    httpd = cls((ip, port), handler)
    httpd.names = tuple(names)
    httpd.peer_ok = peer_ok
    httpd.need_token = need_token
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def tailscale_self():
    """This machine's Tailscale addresses and its names there, or None while it is down."""
    try:
        out = subprocess.run(["tailscale", "status", "--json"], capture_output=True, timeout=20,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        me = json.loads(out.stdout)["Self"]
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return None
    ips = [a for a in me.get("TailscaleIPs") or [] if in_tailnet(a)]
    if not any("." in a for a in ips) or not me.get("Online", True):
        return None
    names = {"127.0.0.1", "localhost"} | {a if "." in a else f"[{a}]" for a in ips}
    for n in (me.get("HostName", ""), me.get("DNSName", "").rstrip(".")):
        if n:
            names.add(n.lower())
            names.add(n.lower().split(".")[0])
    return ips, sorted(names)


def serve_tailnet(handler, port: int) -> None:
    while True:
        found = tailscale_self()
        if found:
            ips, names = found
            ok = []
            for ip in ips:
                try:
                    listen(ip, port, handler, names, in_tailnet, need_token=False)
                    ok.append(ip)
                except OSError as exc:
                    log(f"tailnet: cannot listen on {ip} port {port} ({exc})")
            if any("." in ip for ip in ok):
                log(f"tailnet: also on port {port} of {', '.join(ok)}")
                return
        log("tailnet: retrying in 30 s")
        time.sleep(30)


def serve_lan(handler, addr: str, port: int) -> None:
    net = ipaddress.ip_network(f"{addr}/24", strict=False)
    names = [addr, socket.gethostname().lower()]
    while True:
        try:
            listen(addr, port, handler, names, lambda a: _ip(a) in net, need_token=True)
            log(f"lan: also on {addr}:{port}, peers in {net} with X-SVG-Token")
            return
        except OSError as exc:   # the cable may be unplugged at logon
            log(f"lan: cannot listen on {addr}:{port} ({exc}); retrying in 30 s")
            time.sleep(30)


def read_token(path: Path) -> str:
    if not path.exists():
        path.write_text(secrets.token_urlsafe(24), encoding="utf-8")
        log(f"made a new token in {path}")
    return path.read_text(encoding="utf-8").strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=8189)
    ap.add_argument("--tailnet", action="store_true", help="also listen on the Tailscale addresses")
    ap.add_argument("--lan", default="", help="also listen on this LAN address (token required)")
    ap.add_argument("--idle-unload", type=int, default=600, help="seconds idle before the model leaves the GPU")
    ap.add_argument("--log", default="", help="one JSON line per job")
    ap.add_argument("--token-file", default=str(Path.home() / ".cache" / "8gb-image-lab" / "svg.token"))
    args = ap.parse_args()

    model = Model(args.idle_unload, Path(args.log) if args.log else None)
    token = read_token(Path(args.token_file)) if args.lan else None
    handler = make_handler(model, token)
    local = Server4(("127.0.0.1", args.port), handler)
    local.names = ("127.0.0.1", "localhost")
    local.peer_ok = lambda a: _ip(a).is_loopback
    local.need_token = False
    g = Model.gpu()
    log(f"{MODEL_ID} service on http://127.0.0.1:{args.port} ({g['gpu']}, {g['vram_free_gb']} GB free; "
        f"loads on first request, unloads after {args.idle_unload} s idle)")
    if args.tailnet:
        threading.Thread(target=serve_tailnet, args=(handler, args.port), daemon=True).start()
    if args.lan:
        threading.Thread(target=serve_lan, args=(handler, args.lan, args.port), daemon=True).start()
    try:
        local.serve_forever()
    except KeyboardInterrupt:
        sys.exit(2)


if __name__ == "__main__":
    main()
