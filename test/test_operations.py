"""Offline checks for the replica scorer and embedding updater."""
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def module(path):
    spec = importlib.util.spec_from_file_location("subject", ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class OfflineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_snapshot_eligibility_and_strict_scoring(self):
        score = module("ops/probe1-score.py")
        db = self.root / "fixture.sqlite"
        with contextlib.closing(sqlite3.connect(db)) as con:
            con.execute("create table kv(scope, key, value)")
            for key, fields in [("legacy", {}), ("mem_a", {"isLatest": True}), ("mem_old", {"isLatest": False}),
                                ("mem_bad", {"files": "bad"}), ("mem_blank", {"title": ""}), ("lsn_a", {})]:
                row = dict(id=key, title="title", content="body") | fields
                scope = "mem:lessons" if key.startswith("lsn_") else "mem:memories"
                con.execute("insert into kv values(?,?,?)", (scope, key, json.dumps(row)))
            con.commit()
        grades = {"q": dict.fromkeys(["legacy", "mem_a", "mem_old", "mem_bad", "mem_blank", "lsn_a"], 2),
                  "retired": {"obs_1": 2}}
        queries, filtered, report = score.filter_labels(list(grades), grades, False, db)
        self.assertEqual((queries, filtered["q"]), (["q"], {"legacy": 2, "mem_a": 2}))
        self.assertIn("5/7 grade-2", report)
        fx = self.root / "fixture.json"
        fx.write_text(json.dumps({"queries": [{"query": q, "labels": g} for q, g in grades.items()]}))
        cap = self.root / "cap.jsonl"
        for query, ids, expected in [("q", ["legacy#1", "mem_a"], 0), ("q", ["ungraded"], 1), ("other", [], 1)]:
            cap.write_text(json.dumps({"point": "head", "query": query, "ids": ids}))
            out = subprocess.run([sys.executable, "-B", ROOT / "ops/probe1-score.py", cap, "2", fx,
                                  "--db", db, "--strict"], capture_output=True)
            self.assertEqual(out.returncode, expected, out.stderr)

    def test_lesson_scoring_keeps_daemon_conjunction_hits(self):
        score = module("ops/replica/lesson-score.py")
        row = {"lessonId": "lsn_a", "lessons": [{"id": "lsn_a", "similarity": .43, "lexical": False}]}
        self.assertEqual(score.retrieval([row], 1), (1, 1, []))

    def test_model_and_package_update(self):
        git_bash = Path(os.environ.get("ProgramFiles", "")) / "Git/bin/bash.exe"
        bash = str(git_bash) if git_bash.exists() else shutil.which("bash")
        if not bash:
            self.skipTest("requires bash")
        shutil.copyfile(ROOT / "nano-embed/update.sh", self.root / "update.sh")
        (self.root / "nano-embed.env").write_bytes(b"HF_HOME=hf\nHF_HUB_OFFLINE=1\n")
        ref = self.root / "hf/hub/models--voyageai--voyage-4-nano/refs/main"
        ref.parent.mkdir(parents=True)
        old, new = "a" * 40, "b" * 40
        ref.write_text(old)
        stub = self.root / "venv/bin/python"
        stub.parent.mkdir(parents=True)
        stub.write_bytes(b"""#!/usr/bin/env bash
case "$*" in
  *model_info*) echo "$REMOTE_ID" ;;
  *snapshot_download*) exit 0 ;;
  *--selftest*)
    test "$HF_HUB_OFFLINE" = 1 || exit 1
    echo "$4 $(cat hf/hub/models--voyageai--voyage-4-nano/refs/main)" >> tests
    [[ $4 != "$BAD_ID" && ! -e "$(dirname "$0")/broken" ]] ;;
  *--dry-run*) if [[ $UPGRADE == yes ]]; then echo 'Would install torch'; fi ;;
  *install*) touch venv/bin/broken ;;
  *) exit 2 ;;
esac
""")
        stub.chmod(0o755)
        log = self.root / "state/revision-changes.log"

        def run(bad="", upgrade="no"):
            result = subprocess.run([bash, "update.sh", "--force"], cwd=self.root, timeout=30,
                                    env=os.environ | dict(REMOTE_ID=new, BAD_ID=bad, UPGRADE=upgrade),
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        run(bad=new)
        self.assertEqual(ref.read_text(), old)
        self.assertFalse(log.exists())
        self.assertEqual((self.root / "tests").read_text().splitlines(), [f"{new} {old}", f"{old} {old}"])
        run()
        self.assertEqual(ref.read_text(), new)
        self.assertIn(f"{old} -> {new}", log.read_text())
        run(upgrade="yes")
        self.assertFalse((stub.parent / "broken").exists())
        self.assertTrue(stub.exists())
        self.assertFalse((self.root / "state/installing").exists())
        self.assertEqual(len(log.read_text().splitlines()), 1)
        self.assertGreaterEqual((self.root / "tests").read_text().count(f"{new} {new}"), 3)

        # Crash after restoring the old venv but before clearing the marker.
        marker = self.root / "state/installing"
        failed = self.root / "state/failed-venv"
        marker.touch()
        failed.mkdir()
        run()
        self.assertFalse(marker.exists())
        self.assertFalse(failed.exists())

        # Crash after clearing the marker but before the old scratch copy is gone.
        failed.mkdir()
        (failed / "incomplete").touch()
        run(upgrade="yes")
        self.assertFalse(marker.exists())
        self.assertFalse(failed.exists())
        self.assertTrue(stub.exists())
        self.assertFalse((stub.parent / "broken").exists())

        # A previous invocation already started installing with stale scratch.
        shutil.copytree(stub.parent.parent, self.root / "state/previous-venv")
        marker.touch()
        failed.mkdir()
        (stub.parent / "broken").touch()
        run()
        self.assertFalse(marker.exists())
        self.assertFalse(failed.exists())
        self.assertTrue(stub.exists())
        self.assertFalse((stub.parent / "broken").exists())


if __name__ == "__main__":
    unittest.main()
