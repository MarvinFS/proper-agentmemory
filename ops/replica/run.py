"""Run the retrieval probes against a disposable loopback daemon."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def settings(args):
    # The replica must never inherit a store, telemetry endpoint or model key.
    env = {k: v for k, v in os.environ.items()
           if k.upper() in {"PATH", "SYSTEMROOT", "WINDIR", "PATHEXT", "TMP", "TEMP", "TMPDIR", "LANG"}}
    if args.nano is not None:
        env.update(OPENAI_EMBEDDING_BASE_URL=f"http://127.0.0.1:{args.nano}/v1",
                   OPENAI_EMBEDDING_API_KEY="local", OPENAI_EMBEDDING_MODEL="voyage-4-nano",
                   OPENAI_EMBEDDING_DIMENSIONS="2048", OPENAI_EMBEDDING_QUERY_INPUT_TYPE="query",
                   AGENTMEMORY_LESSON_VECTORS="on", AGENTMEMORY_LESSON_MIN_SIMILARITY="0.46")
    if args.arm:
        for line in args.arm.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, sep, value = line.partition("=")
            if not sep or not (key.startswith("AGENTMEMORY_LESSON_") or key in {
                "BM25_WEIGHT", "VECTOR_WEIGHT", "AGENTMEMORY_FUSION_MODE", "OPENAI_EMBEDDING_QUERY_INPUT_TYPE"
            }):
                raise ValueError(f"Unknown ranking setting: {key}")
            env[key] = value
    return env


def run(args, work):
    db = work / "replica.sqlite"
    capture = work / "head.jsonl"
    fx = args.fixtures
    queries = fx / "queries.json"
    if args.snapshot:
        with contextlib.closing(sqlite3.connect(args.snapshot.resolve().as_uri() + "?mode=ro", uri=True)) as src:
            with contextlib.closing(sqlite3.connect(db)) as dest:
                src.backup(dest)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    env = settings(args)
    token = secrets.token_urlsafe(24)
    env.update(HOME=str(work), USERPROFILE=str(work), AGENTMEMORY_HOST="127.0.0.1",
               AGENTMEMORY_PORT=port, AGENTMEMORY_SECRET=token, AGENTMEMORY_SQLITE_PATH=str(db),
               AGENTMEMORY_PROBE_CAPTURE=str(capture), AGENTMEMORY_LOG_LEVEL="warn")
    local = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"http://127.0.0.1:{port}/agentmemory/{path}", data=data,
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
        with local.open(req, timeout=60) as response:
            return json.load(response)

    def script(name, *params):
        subprocess.run([sys.executable, "-B", HERE / name, *params], env=env, check=True)

    def ready():
        try:
            return call("readyz")["status"] == "ready"
        except urllib.error.URLError:
            return False

    def indexed():
        # A first search schedules the lesson fill. The memory fill runs separately.
        index = call("health")["index"]
        fill = index["lastFill"]
        if not fill or fill["expected"] < index["bm25"]["docs"]:
            return False
        if fill["failed"] or fill["aborted"]:
            raise RuntimeError("Embedding failed. Check the local nano-embed service.")
        with contextlib.closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as con:
            return not con.execute("""
                SELECT 1 FROM kv l LEFT JOIN kv v ON v.scope='mem:lesson-vectors' AND l.key=v.key
                WHERE l.scope='mem:lessons' AND NOT coalesce(json_extract(l.value,'$.deleted'),0)
                  AND (v.key IS NULL OR NOT coalesce(length(json_extract(v.value,'$.hash')),0)) LIMIT 1
            """).fetchone()

    with subprocess.Popen(["node", ROOT / "dist/index.mjs"], env=env, cwd=work) as daemon:
        def wait_for(check):
            deadline = time.monotonic() + 180
            while daemon.poll() is None and time.monotonic() < deadline:
                if check():
                    return
                time.sleep(0.1)
            raise RuntimeError(f"Replica did not become {check.__name__}. Check the build and service logs.")

        try:
            wait_for(ready)
            if not args.snapshot:
                data = load(fx / "export.json")
                result = call("import", {"exportData": data})
                if not result.get("success") or any(result[k] != len(data[k]) for k in ("memories", "lessons")):
                    raise RuntimeError("Incomplete fixture import")
            if args.nano is not None:
                call("smart-search", {"query": load(queries)["queries"][0]["query"]})
                wait_for(indexed)
            limit = str(args.k)
            script("probe.py", queries, "--port", port, "--limit", limit)
            for name, fixture in (("lessons", queries), ("paraphrases", fx / "paraphrases.json")):
                script("lesson-probe.py", fixture, work / f"{name}.jsonl", "--port", port, "--limit", limit)
            if args.output:
                call("backup", {})
        finally:
            if daemon.poll() is None:
                daemon.terminate()
    script("../probe1-score.py", capture, limit, queries, "--db", db, "--strict")
    script("lesson-score.py", "--probe", work / "lessons.jsonl", "--grades", fx / "lesson-grades.json",
           "--para", work / "paraphrases.jsonl", "--k", limit)
    if args.output:
        args.output.mkdir()
        for path in [*work.glob("*.jsonl"), work / "agentmemory-snapshot.sqlite"]:
            shutil.copyfile(path, args.output / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=ROOT / "fixtures")
    parser.add_argument("--k", type=int, default=10, choices=range(1, 21))
    parser.add_argument("--output", type=Path, help="new directory for captures and a checked snapshot")
    parser.add_argument("--snapshot", type=Path, help="copy an existing database instead of importing export.json")
    parser.add_argument("--nano", nargs="?", const=8901, type=int, metavar="PORT",
                        help="use local nano-embed (default port 8901)")
    parser.add_argument("--arm", type=Path, help="ranking overrides, one NAME=value per line")
    args = parser.parse_args()
    if args.nano is not None and not 1 <= args.nano <= 65535:
        parser.error("--nano needs a port between 1 and 65535")
    if args.output and args.output.exists():
        parser.error("--output must be a new directory")
    with tempfile.TemporaryDirectory(prefix="agentmemory-") as directory:
        run(args, Path(directory).resolve())
