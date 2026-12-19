#!/usr/bin/env python3
"""OpenAI-compatible /v1/embeddings server wrapping voyage-4-nano (local, CPU).

Socket-activated: when systemd hands over the listening socket (LISTEN_FDS) the
process serves it and exits after NANO_EMBED_IDLE_EXIT seconds without a request,
so an idle server costs nothing. Without LISTEN_FDS it binds 127.0.0.1:8901
itself (dev, --selftest). Honours input_type (query vs document prompt).
The model revision served is whatever hf/hub/.../refs/main points at;
update.sh keeps that current before each start.
"""
import json, os, socket, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL_ID = "voyageai/voyage-4-nano"
HOST, PORT = "127.0.0.1", 8901
DIM = 2048
DTYPE = os.environ.get("NANO_EMBED_DTYPE", "float32")          # float32 | bfloat16
IDLE_EXIT = int(os.environ.get("NANO_EMBED_IDLE_EXIT", "300"))  # seconds, 0 = never
THREADS = int(os.environ.get("NANO_EMBED_THREADS") or os.cpu_count() or 1)


def log(*a):
    print("[nano]", *a, flush=True)


def revision():
    if "--selftest" in sys.argv and "--revision" in sys.argv:
        return sys.argv[sys.argv.index("--revision") + 1]
    from huggingface_hub.constants import HF_HUB_CACHE
    p = os.path.join(HF_HUB_CACHE, "models--" + MODEL_ID.replace("/", "--"), "refs", "main")
    try:
        with open(p) as f:
            return f.read().strip()
    except OSError:
        return None


_model = None
_loaded_revision = None
_load_lock = threading.Lock()
_encode_lock = threading.Lock()  # one encode at a time; every thread goes to one batch anyway


def active_revision():
    return _loaded_revision if _model is not None else revision()


def load():
    global _model, _loaded_revision
    cold_loaded = False
    with _load_lock:
        if _model is None:
            import torch
            from sentence_transformers import SentenceTransformer
            torch.set_num_threads(THREADS)
            t = time.monotonic()
            rev = revision()
            m = SentenceTransformer(
                MODEL_ID, revision=rev, trust_remote_code=True,
                model_kwargs={"attn_implementation": "sdpa", "dtype": getattr(torch, DTYPE)})
            d = m.get_embedding_dimension()
            assert d == DIM, f"dim {d} != {DIM}"
            loaded_rev = rev or revision()
            log(f"loaded {MODEL_ID}@{(loaded_rev or '?')[:7]} dtype={DTYPE} threads={THREADS} "
                f"in {time.monotonic() - t:.1f}s")
            _loaded_revision = loaded_rev
            _model = m
            cold_loaded = True
    return _model, cold_loaded


def embed(texts, prompt):
    import numpy as np
    m, cold_loaded = load()
    with _encode_lock:
        v = m.encode(texts, prompt_name=prompt, convert_to_numpy=True, batch_size=16)
    v = v.astype(np.float32)                        # bf16 outputs are not exactly unit norm:
    v /= np.linalg.norm(v, axis=1, keepdims=True)   # renormalise in fp32
    return v, cold_loaded


# idle accounting for the reaper
_state = {"inflight": 0, "last": time.monotonic()}
_state_lock = threading.Lock()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def handle(self):
        with _state_lock:
            _state["inflight"] += 1
        try:
            super().handle()
        finally:
            with _state_lock:
                _state["inflight"] -= 1
                _state["last"] = time.monotonic()

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/health", "/livez", "/"):
            self._send(200, {"status": "ok", "dim": DIM, "loaded": _model is not None, "dtype": DTYPE,
                             "revision": active_revision(), "threads": THREADS, "idle_exit_s": IDLE_EXIT})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.startswith("/v1/embeddings"):
            self._send(404, {"error": "not found"}); return
        try:
            n = int(self.headers.get("content-length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
        except Exception as e:
            self._send(400, {"error": f"bad json: {e}"}); return
        inp = req.get("input", req.get("texts", []))
        if isinstance(inp, str): inp = [inp]
        inp = list(inp)
        it = (req.get("input_type") or "").lower()
        prompt = "query" if "query" in it else "document"
        try:
            vecs, cold_loaded = embed(inp, prompt)
        except Exception as e:
            self._send(500, {"error": f"embed failed: {e}"}); return
        data = [{"object": "embedding", "index": i, "embedding": vecs[i].tolist()} for i in range(len(inp))]
        self._send(200, {"object": "list", "data": data,
                         "model": req.get("model", MODEL_ID), "revision": _loaded_revision,
                         "cold_loaded": cold_loaded,
                         "usage": {"prompt_tokens": 0, "total_tokens": 0}})


def reaper(server):
    while True:
        time.sleep(5)
        with _state_lock:
            idle = _state["inflight"] == 0 and time.monotonic() - _state["last"] > IDLE_EXIT
        if idle:
            log(f"idle exit after {IDLE_EXIT}s")
            server.shutdown()  # serve_forever returns; main joins handlers and exits
            return


def selftest():
    import numpy as np
    t = time.monotonic()
    q, q_cold = embed(["what runs on port 8901"], "query")
    d, d_cold = embed(["what runs on port 8901", "nano-embed serves voyage-4-nano for agentmemory"], "document")
    assert q_cold is True and d_cold is False, (q_cold, d_cold)
    assert q.shape == (1, DIM) and d.shape == (2, DIM), (q.shape, d.shape)
    assert all(abs(float(np.linalg.norm(v)) - 1) < 1e-4 for v in (*q, *d)), "not unit norm"
    assert float(q[0] @ d[0]) < 0.9999, "query and document prompts gave the same vector"
    assert float(q[0] @ d[0]) > float(q[0] @ d[1]), "same text should score above a different text"
    log(f"selftest ok dtype={DTYPE} threads={THREADS} revision={(active_revision() or '?')[:7]} "
        f"in {time.monotonic() - t:.1f}s")


def main():
    if "--selftest" in sys.argv:
        selftest(); return
    if os.environ.get("LISTEN_FDS"):
        sock = socket.socket(fileno=3)
        sock.setblocking(True)
        srv = ThreadingHTTPServer((HOST, PORT), H, bind_and_activate=False)
        srv.socket = sock
        srv.server_address = sock.getsockname()
        srv.server_name, srv.server_port = HOST, PORT
        how = "socket-activated"
    else:
        srv = ThreadingHTTPServer((HOST, PORT), H)
        how = "bound"
    srv.daemon_threads = False
    log(f"ready ({how}) on {srv.server_address[0]}:{srv.server_address[1]} dtype={DTYPE} threads={THREADS} idle_exit={IDLE_EXIT}s "
        f"revision={(revision() or '?')[:7]} loaded=False")
    if IDLE_EXIT:
        threading.Thread(target=reaper, args=(srv,), daemon=True).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    srv.server_close()  # joins in-flight handler threads


if __name__ == "__main__":
    main()
