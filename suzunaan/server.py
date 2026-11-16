"""The playground server: Python's own http.server, on 127.0.0.1 only.

    from suzunaan import serve
    serve(catalog, device="mps", port=8000)
"""
from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from . import views
from .backend import CAPABILITIES, Backend, Catalog
from .sample import sample, text_of

PAGE = Path(__file__).parent / "page.html"
MAX_TOKENS = 2000


def free_cache(device):
    """Give the MPS allocator's unused blocks back.

    The context grows by one token a step, so every step's tensors have a new size.
    MPS keeps each freed block for a later tensor of the same size, which never comes:
    1,000 tokens from a 124M model held ~15 GB with ~0.4 GB in use. Emptying the cache
    every token keeps it near 1 GB, at no measurable cost.
    """
    if device.type == "mps":
        torch.mps.empty_cache()


class Models:
    """Load each model on first use, and keep the most recent `keep` of them (2: enough
    for Compare). One lock for all model work: two requests at once take turns, a
    token at a time."""

    def __init__(self, catalog: Catalog, device, keep=2):
        self.catalog, self.device, self.keep = catalog, torch.device(device), keep
        self.entries = {e.id: e for e in catalog.entries}
        self.cache, self.lock = OrderedDict(), threading.RLock()

    def get(self, name) -> Backend:
        if name not in self.entries:
            raise ValueError(f"No model {name!r}")
        with self.lock:
            if name not in self.cache:
                while len(self.cache) >= self.keep:
                    self.cache.popitem(last=False)
                free_cache(self.device)
                backend = self.entries[name].load(self.device)
                unknown = set(backend.capabilities) - CAPABILITIES
                if unknown:
                    raise ValueError(f"Unknown capabilities {unknown}")
                self.cache[name] = backend
                free_cache(self.device)
            self.cache.move_to_end(name)
            return self.cache[name]

    @contextmanager
    def work(self, backend, ablate=()):
        """The lock, the heads switched off, and the MPS cache emptied after."""
        with self.lock, (backend.ablated(ablate) if ablate else nullcontext()):
            try:
                yield
            finally:
                free_cache(self.device)


class Handler(BaseHTTPRequestHandler):
    models: Models = None      # set by make_server

    def log_message(self, format, *args):
        pass

    def send_json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        return json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")

    def do_GET(self):
        if self.path == "/":
            body = PAGE.read_bytes()       # read each time, so edits show on reload
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/models":
            c = self.models.catalog
            self.send_json({
                "title": c.title, "device": str(self.models.device),
                "models": [{"id": e.id, "group": e.group, "modes": list(e.modes)} for e in c.entries],
                "modes": [mode_json(m) for m in c.modes],
            })
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        try:
            req = self.read_json()
            if self.path == "/api/generate":
                return self.generate(req)
            if self.path not in ("/api/attention", "/api/lens", "/api/matrix", "/api/headmap", "/api/neurons",
                                 "/api/chunks"):
                return self.send_json({"error": "not found"}, 404)
            b = self.models.get(req["model"])
            ids, off = [int(i) for i in req["ids"]], views.parse_heads(req.get("ablate"), b)
            with self.models.work(b, off):
                if self.path == "/api/attention":
                    offset, weights = views.attention_from(b, ids, int(req["t"]))
                    return self.send_json({"offset": offset, "weights": weights})
                if self.path == "/api/lens":
                    start, rows = views.logit_lens(b, ids, int(req["start"]), int(req["end"]))
                    return self.send_json({"start": start, "rows": rows})
                if self.path == "/api/matrix":
                    start, matrix, outside = views.attention_matrix(b, ids, int(req["layer"]), int(req["head"]),
                                                                    int(req["start"]), int(req["end"]))
                    return self.send_json({"start": start, "matrix": matrix, "outside": outside})
                if self.path == "/api/chunks":
                    offset, p, starts = views.chunk_map(b, ids)
                    return self.send_json({"offset": offset, "p": p, "starts": starts})
                if self.path == "/api/neurons":
                    start, active, index, acts = views.neuron_map(b, ids, int(req["layer"]),
                                                                  int(req["start"]), int(req["end"]))
                    return self.send_json({"start": start, "active": active, "index": index, "acts": acts})
                offset, grids, repeats = views.head_map(b, ids)
                return self.send_json({"offset": offset, **grids, "repeats": repeats})
        except (ValueError, KeyError, TypeError) as e:
            self.send_json({"error": str(e)}, 400)

    def generate(self, req):
        """Stream one JSON object per line: start, then one per token, then end."""
        mode = self.models.catalog.mode(req.get("mode", "text"))
        entry = self.models.entries.get(req.get("model"))
        if entry and mode.id not in entry.modes:
            raise ValueError(f"{entry.id} has no {mode.label} mode")
        b = self.models.get(req["model"])
        n = max(1, min(int(req.get("max_tokens", 300)), MAX_TOKENS))
        request = {**{f.name: f.default for f in mode.fields + mode.turn_fields}, **req.get("fields", {}),
                   "messages": req.get("messages", []), "max_tokens": n}
        with self.models.lock:
            prompt = b.prompt(mode.id, request)
        if not prompt.ids:
            raise ValueError("Give some text to start from")
        off = views.parse_heads(req.get("ablate"), b)
        options = dict(temperature=float(req.get("temperature", 0.8)), seed=int(req.get("seed", 0)),
                       top_k=int(req.get("top_k", 0)), top_p=float(req.get("top_p", 1.0)),
                       repetition_penalty=float(req.get("repetition_penalty", 1.0)))
        if options["temperature"] < 0 or options["top_k"] < 0 or not 0 < options["top_p"] <= 1 \
                or options["repetition_penalty"] <= 0:
            raise ValueError("Use temperature >= 0, top-k >= 0, 0 < top-p <= 1 and repetition penalty > 0")

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        write = lambda obj: (self.wfile.write((json.dumps(obj) + "\n").encode()), self.wfile.flush())
        try:
            write({"type": "start", "prompt_tokens": [
                       {"id": i, "piece": p, "text": t, "special": b.is_special(i)}
                       for i, (p, t) in zip(prompt.ids, text_of(b, prompt.ids))],
                   "params": b.params, "shape": b.shape, "layers": b.layers, "heads": b.heads,
                   "vocab": b.vocab, "context": b.context, "capabilities": sorted(b.capabilities),
                   "ablate": off})
            t, count, reason = time.time(), 0, "length"
            for token in sample(b, prompt, n, top=5, lock=self.models.lock, ablate=off,
                                after_step=lambda: free_cache(self.models.device), **options):
                count += 1
                if token["id"] in prompt.stop:
                    reason = "stop"
                write({"type": "token", **token})
            write({"type": "end", "reason": reason, "tokens": count, "seconds": round(time.time() - t, 2)})
        except (BrokenPipeError, ConnectionResetError):
            pass        # the page pressed Stop, or closed
        except Exception as e:
            # The 200 is already sent, so say what went wrong as one more line.
            write({"type": "error", "error": f"{type(e).__name__}: {e}"})


def mode_json(m):
    field = lambda f: {"name": f.name, "label": f.label, "type": f.type, "default": f.default,
                       "options": list(f.options), "hint": f.hint}
    return {"id": m.id, "label": m.label, "kind": m.kind, "show_request": m.show_request,
            "fields": [field(f) for f in m.fields], "turn_fields": [field(f) for f in m.turn_fields]}


def make_server(catalog: Catalog, device="cpu", port=8000, keep=2):
    handler = type("SuzunaanHandler", (Handler,), {"models": Models(catalog, device, keep)})
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def serve(catalog: Catalog, device="cpu", port=8000, keep=2):
    """Serve the playground until Ctrl-C."""
    server = make_server(catalog, device, port, keep)
    print(f"{catalog.title}: {len(catalog.entries)} models on {device}. "
          f"Open http://localhost:{server.server_port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
