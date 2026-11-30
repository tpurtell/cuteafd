#!/usr/bin/env python3
"""Unit and Linux pidfd/process-isolation tests for peerswarm-safe-serve-restart.py
and peerswarm-safe-backup.sh.

Uses standard `unittest` (also discovered by `scripts/dev/cpu-gate --scripts`).
Creates strictly private temporary directories outside the repo and never touches
any live PeerSwarm DB, binary, or server.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import signal
import socket
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESTART_SCRIPT = REPO_ROOT / "scripts" / "dev" / "peerswarm-safe-serve-restart.py"
BACKUP_SCRIPT = REPO_ROOT / "scripts" / "dev" / "peerswarm-safe-backup.sh"


def _load_restart_module():
    spec = importlib.util.spec_from_file_location("peerswarm_safe_serve_restart", RESTART_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_v23_sqlite_db(path: Path, version: str = "23", running_ocr: int = 0) -> None:
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
    conn.execute("INSERT INTO schema_meta (key, value) VALUES ('version', ?);", (version,))
    conn.execute("INSERT INTO schema_meta (key, value) VALUES ('ocr_enabled', 'true');")
    conn.execute(
        """CREATE TABLE reviews (
            id INTEGER PRIMARY KEY,
            round INTEGER NOT NULL,
            author_peer TEXT NOT NULL,
            reviewer_peer TEXT NOT NULL,
            review_engine TEXT NOT NULL,
            status TEXT NOT NULL,
            ocr_status TEXT,
            ocr_error TEXT
        );"""
    )
    for i in range(running_ocr):
        conn.execute(
            "INSERT INTO reviews (id, round, author_peer, reviewer_peer, review_engine, status, ocr_status) "
            "VALUES (?, 1, 'agy', 'claude', 'ocr', 'in_progress', 'running');",
            (100 + i,),
        )
    conn.commit()
    conn.close()


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


class TestSafeBackupScript(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="ps-bak-test-")
        self.root = Path(self._tmp.name)
        os.chmod(self.root, 0o700)
        self.parent = self.root / "backups"
        self.parent.mkdir(mode=0o700)
        self.src_bin = self.root / "fake-peerswarm"
        self.src_bin.write_bytes(b"#!/bin/sh\necho fake-peerswarm-bin\n")
        os.chmod(self.src_bin, 0o755)
        self.src_db = self.root / "peerswarm.db"
        _make_v23_sqlite_db(self.src_db, version="23")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, *extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(BACKUP_SCRIPT), *extra],
            capture_output=True,
            text=True,
            timeout=15,
        )

    def test_no_chained_test_and_test_under_errexit(self) -> None:
        text = BACKUP_SCRIPT.read_text(encoding="utf-8")
        # Ensure we do not have standalone `test ... && test ...` or `[ ... ] && [ ... ]` outside `if` lines
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#") or stripped.startswith("if ") or stripped.startswith("elif "):
                continue
            self.assertIsNone(
                re.search(r"\btest\b[^\n]*&&[^\n]*\btest\b", stripped),
                f"chained test && test at line {lineno}: {line}",
            )
            self.assertIsNone(
                re.search(r"\]\s*&&\s*\[", stripped),
                f"standalone chained test at line {lineno}: {line}",
            )

    def test_positive_bin_and_wal_v23_db_backup(self) -> None:
        res = self._run(
            "--parent-dir",
            str(self.parent),
            "--run-dir",
            "run-ok-01",
            "--bin",
            str(self.src_bin),
            "--db",
            str(self.src_db),
            "--min-free-bytes",
            "1024",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("SAFE_BACKUP_OK", res.stdout)
        out_dir = self.parent / "run-ok-01"
        self.assertEqual(stat.S_IMODE(out_dir.stat().st_mode), 0o700)
        bak_bin = out_dir / "peerswarm.bin.bak"
        bak_db = out_dir / "peerswarm.db.bak"
        self.assertEqual(stat.S_IMODE(bak_bin.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(bak_db.stat().st_mode), 0o600)
        self.assertEqual(bak_bin.read_bytes(), self.src_bin.read_bytes())
        self.assertIn(f"BACKUP_BIN_SHA256={_sha256(self.src_bin)}", res.stdout)
        self.assertIn("BACKUP_DB_INTEGRITY=ok", res.stdout)
        self.assertIn("BACKUP_DB_SCHEMA_VERSION=23", res.stdout)

    def test_refuses_existing_target_dir_without_chmodding_it(self) -> None:
        existing = self.parent / "already-exists"
        existing.mkdir(mode=0o755)
        os.chmod(existing, 0o755)
        res = self._run(
            "--parent-dir",
            str(self.parent),
            "--run-dir",
            "already-exists",
            "--bin",
            str(self.src_bin),
            "--min-free-bytes",
            "1024",
        )
        self.assertEqual(res.returncode, 21)
        # Mode of pre-existing path MUST remain untouched!
        self.assertEqual(stat.S_IMODE(existing.stat().st_mode), 0o755)

    def test_refuses_symlink_target_and_symlink_parent(self) -> None:
        real_other = self.root / "other"
        real_other.mkdir(mode=0o700)
        sym_target = self.parent / "sym-target"
        sym_target.symlink_to(real_other)
        res1 = self._run(
            "--parent-dir",
            str(self.parent),
            "--run-dir",
            "sym-target",
            "--bin",
            str(self.src_bin),
            "--min-free-bytes",
            "1024",
        )
        self.assertEqual(res1.returncode, 20)

        sym_parent = self.root / "sym-parent"
        sym_parent.symlink_to(self.parent)
        res2 = self._run(
            "--parent-dir",
            str(sym_parent),
            "--run-dir",
            "fresh-leaf",
            "--bin",
            str(self.src_bin),
            "--min-free-bytes",
            "1024",
        )
        self.assertEqual(res2.returncode, 11)
        self.assertFalse((self.parent / "fresh-leaf").exists())

        # Symlink ancestor above parent
        nested_under_sym = sym_parent / "sub"
        (self.parent / "sub").mkdir(mode=0o700)
        res3 = self._run(
            "--parent-dir",
            str(nested_under_sym),
            "--run-dir",
            "fresh-leaf-2",
            "--bin",
            str(self.src_bin),
            "--min-free-bytes",
            "1024",
        )
        self.assertEqual(res3.returncode, 15)

    def test_refuses_group_or_world_writable_parent(self) -> None:
        for bad_mode in (0o770, 0o777, 0o720, 0o702):
            bad_parent = self.root / f"bad-{oct(bad_mode)}"
            bad_parent.mkdir()
            os.chmod(bad_parent, bad_mode)
            res = self._run(
                "--parent-dir",
                str(bad_parent),
                "--run-dir",
                "leaf",
                "--bin",
                str(self.src_bin),
                "--min-free-bytes",
                "1024",
            )
            self.assertEqual(res.returncode, 14, f"mode {oct(bad_mode)} should fail: {res.stderr}")
            self.assertFalse((bad_parent / "leaf").exists())

    def test_refuses_full_disk_before_mkdir(self) -> None:
        res = self._run(
            "--parent-dir",
            str(self.parent),
            "--run-dir",
            "no-space-leaf",
            "--bin",
            str(self.src_bin),
            "--min-free-bytes",
            "999999999999999999",
        )
        self.assertEqual(res.returncode, 23)
        self.assertFalse((self.parent / "no-space-leaf").exists())

    def test_refuses_wrong_schema_version_and_corrupt_db(self) -> None:
        v22_db = self.root / "v22.db"
        _make_v23_sqlite_db(v22_db, version="22")
        res1 = self._run(
            "--parent-dir",
            str(self.parent),
            "--run-dir",
            "v22-run",
            "--db",
            str(v22_db),
            "--min-free-bytes",
            "1024",
        )
        self.assertEqual(res1.returncode, 48)

        corrupt_db = self.root / "corrupt.db"
        corrupt_db.write_bytes(b"NOT A VALID SQLITE FILE" * 100)
        res2 = self._run(
            "--parent-dir",
            str(self.parent),
            "--run-dir",
            "corrupt-run",
            "--db",
            str(corrupt_db),
            "--min-free-bytes",
            "1024",
        )
        self.assertIn(res2.returncode, (43, 47))

    def test_refuses_missing_source_and_unsafe_leaf_names(self) -> None:
        res_bin = self._run(
            "--parent-dir",
            str(self.parent),
            "--run-dir",
            "missing-bin",
            "--bin",
            str(self.root / "does-not-exist"),
            "--min-free-bytes",
            "1024",
        )
        self.assertEqual(res_bin.returncode, 30)

        res_leaf = self._run(
            "--parent-dir",
            str(self.parent),
            "--run-dir",
            "../escape",
            "--bin",
            str(self.src_bin),
            "--min-free-bytes",
            "1024",
        )
        self.assertEqual(res_leaf.returncode, 2)


class TestSafeServeRestartUnitAndPidfd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_restart_module()

    def test_pidfd_reuse_immunity_esrch_after_exit(self) -> None:
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.05)"])
        pidfd = os.pidfd_open(p.pid, 0)
        try:
            p.wait(timeout=5)
            with self.assertRaises(ProcessLookupError):
                signal.pidfd_send_signal(pidfd, signal.SIGCONT)
        finally:
            os.close(pidfd)

    def test_all_threads_stopped_on_multithreaded_process(self) -> None:
        code = (
            "import threading, time, sys\n"
            "ev = threading.Event()\n"
            "def w():\n"
            "  while not ev.is_set(): time.sleep(0.05)\n"
            "ts = [threading.Thread(target=w, daemon=True) for _ in range(3)]\n"
            "[t.start() for t in ts]\n"
            "print('THREADS_UP', flush=True)\n"
            "time.sleep(30)\n"
        )
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        try:
            assert p.stdout is not None
            self.assertEqual(p.stdout.readline().strip(), "THREADS_UP")
            pidfd = os.pidfd_open(p.pid, 0)
            try:
                signal.pidfd_send_signal(pidfd, signal.SIGSTOP)
                ok = False
                cnt = 0
                dl = time.monotonic() + 1.0
                while time.monotonic() < dl:
                    ok, cnt, states = self.mod.all_threads_stopped(p.pid)
                    if ok:
                        break
                    time.sleep(0.01)
                self.assertTrue(ok, f"expected all threads stopped, got states={states}")
                self.assertGreaterEqual(cnt, 4)
                signal.pidfd_send_signal(pidfd, signal.SIGCONT)
                # Confirm threads resume (no longer all 'T')
                resumed = False
                dl2 = time.monotonic() + 1.0
                while time.monotonic() < dl2:
                    ok2, _, _ = self.mod.all_threads_stopped(p.pid)
                    if not ok2:
                        resumed = True
                        break
                    time.sleep(0.01)
                self.assertTrue(resumed)
            finally:
                os.close(pidfd)
        finally:
            if p.stdout is not None:
                p.stdout.close()
            p.kill()
            p.wait(timeout=5)

    def test_compare_env_parity_never_leaks_values(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-env-test-") as td:
            fake_ocr = Path(td) / "ocr"
            fake_ocr.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(fake_ocr, 0o755)
            old_env = {
                "HOME": "/tmp/priv-home",
                "PATH": td,
                "SECRET_TOKEN": "SUPER_SECRET_VALUE_99999",
                "TMUX": "/tmp/tmux-1000/default,1,0",
                "TMUX_PANE": "%1",
            }
            new_env = {
                "HOME": "/tmp/priv-home",
                "PATH": td,
                "SECRET_TOKEN": "DIFFERENT_SECRET_VALUE_88888",
            }
            res = self.mod.compare_env_parity(old_env, new_env, "ocr")
            blob = json.dumps(res)
            self.assertNotIn("SUPER_SECRET_VALUE_99999", blob)
            self.assertNotIn("DIFFERENT_SECRET_VALUE_88888", blob)
            self.assertEqual(res["home_comparison"], "same")
            self.assertEqual(res["path_comparison"], "same")
            self.assertEqual(res["unexpected_missing_in_new_names"], [])
            self.assertTrue(res["ocr_bin_identical"])

    def test_guard_failures_and_crash_recovery_with_db_write_lock(self) -> None:
        """End-to-end test of guard refusal (zero SIGSTOP) + crash/PGID-kill recovery
        while target holds a SQLite IMMEDIATE write lock!
        """
        with tempfile.TemporaryDirectory(prefix="ps-guard-test-") as td:
            root = Path(td)
            os.chmod(root, 0o700)
            db_path = root / "peerswarm.db"
            _make_v23_sqlite_db(db_path, version="23")
            fake_ocr = root / "ocr"
            fake_ocr.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(fake_ocr, 0o755)
            hb_file = root / "hb.txt"
            env_json = root / "env.json"

            # Spawn a multithreaded fake target holding brief periodic SQLite write locks + heartbeat
            target_code = (
                "import pathlib, sqlite3, threading, time\n"
                f"hb = pathlib.Path({str(hb_file)!r})\n"
                f"db = {str(db_path)!r}\n"
                "def bg():\n"
                "  while True: time.sleep(0.05)\n"
                "threading.Thread(target=bg, daemon=True).start()\n"
                "i = 0\n"
                "print('TARGET_READY', flush=True)\n"
                "while True:\n"
                "  i += 1\n"
                "  conn = sqlite3.connect(db, timeout=5.0)\n"
                "  conn.execute('BEGIN IMMEDIATE')\n"
                "  hb.write_text(str(i))\n"
                "  time.sleep(0.015)\n"
                "  conn.commit()\n"
                "  conn.close()\n"
                "  time.sleep(0.01)\n"
            )
            t_env = {
                "HOME": str(root),
                "PATH": f"{root}:/usr/bin:/bin",
                "TMPDIR": str(root),
            }
            env_json.write_text(json.dumps(t_env), encoding="utf-8")
            target = subprocess.Popen(
                [sys.executable, "-c", target_code],
                cwd=str(root),
                env=t_env,
                stdout=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                assert target.stdout is not None
                self.assertEqual(target.stdout.readline().strip(), "TARGET_READY")
                ident = self.mod.read_proc_identity(target.pid, include_hash=True)
                base_args = [
                    sys.executable,
                    str(RESTART_SCRIPT),
                    "--mode",
                    "restart",
                    "--pid",
                    str(target.pid),
                    "--expected-starttime",
                    str(ident["starttime_ticks"]),
                    "--expected-cwd",
                    str(root),
                    "--expected-exe-sha256",
                    ident["exe_sha256"],
                    "--db-path",
                    str(db_path),
                    "--new-bin",
                    sys.executable,
                    "--new-bin-sha256",
                    ident["exe_sha256"],
                    "--ocr-bin",
                    str(fake_ocr),
                    "--spawn-mode",
                    "direct",
                    "--direct-spawn-env-json",
                    str(env_json),
                    "--freeze-limit-ms",
                    "250",
                    "--db-query-timeout-ms",
                    "100",
                    "--allow-test-hooks",
                ]
                for a in ident["argv"]:
                    base_args.append(f"--expected-argv={a}")

                # 1. Guard fails before freeze -> ZERO SIGSTOP
                rep1 = root / "rep1.json"
                gs1 = root / "gs1.json"
                r1 = subprocess.run(
                    base_args
                    + [
                        "--report-json",
                        str(rep1),
                        "--guard-status-file",
                        str(gs1),
                        "--test-guard-fail-before-freeze",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(r1.returncode, 21)
                d1 = json.loads(rep1.read_text(encoding="utf-8"))
                self.assertEqual(d1["action"], "abort_guard_failed_before_freeze")
                self.assertFalse(d1["sigstop_sent"])

                # 2. Guard gets wrong target starttime -> ZERO SIGSTOP
                rep2 = root / "rep2.json"
                gs2 = root / "gs2.json"
                r2 = subprocess.run(
                    base_args
                    + [
                        "--report-json",
                        str(rep2),
                        "--guard-status-file",
                        str(gs2),
                        "--test-guard-wrong-target",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(r2.returncode, 21)
                d2 = json.loads(rep2.read_text(encoding="utf-8"))
                self.assertFalse(d2["sigstop_sent"])
                self.assertEqual(d2["guard_status"]["guard_action"], "refused_target_starttime_mismatch")

                # 3. Guard starts late -> ZERO SIGSTOP
                rep3 = root / "rep3.json"
                gs3 = root / "gs3.json"
                r3 = subprocess.run(
                    base_args
                    + [
                        "--report-json",
                        str(rep3),
                        "--guard-status-file",
                        str(gs3),
                        "--guard-ready-timeout-secs",
                        "0.12",
                        "--test-guard-slow-start-ms",
                        "400",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(r3.returncode, 21)
                self.assertFalse(json.loads(rep3.read_text(encoding="utf-8"))["sigstop_sent"])

                # 4. Script crashes/PGID-killed at EVERY point after SIGSTOP -> detached guard resumes target < 250ms!
                for idx, hook in enumerate(
                    [
                        "--test-crash-after-sigstop",
                        "--test-crash-after-threads-stopped",
                        "--test-crash-after-db-check",
                        "--test-pgid-kill-after-sigstop",
                    ],
                    start=4,
                ):
                    gs = root / f"gs{idx}.json"
                    rep = root / f"rep{idx}.json"
                    before_hb = int(hb_file.read_text(encoding="utf-8"))
                    t0 = time.monotonic()
                    res = subprocess.run(
                        base_args + ["--report-json", str(rep), "--guard-status-file", str(gs), hook],
                        capture_output=True,
                        text=True,
                        timeout=10,
                        start_new_session=True,
                    )
                    self.assertNotEqual(res.returncode, 0)
                    # Wait for detached guard to finish writing completed status
                    dl = time.monotonic() + 2.0
                    gdata = {}
                    while time.monotonic() < dl:
                        if gs.is_file():
                            gdata = json.loads(gs.read_text(encoding="utf-8"))
                            if gdata.get("guard_action") == "completed":
                                break
                        time.sleep(0.01)
                    self.assertEqual(gdata.get("guard_action"), "completed", f"{hook}: {gdata}")
                    self.assertTrue(gdata.get("sigcont_sent"), f"{hook}: guard must send SIGCONT")
                    self.assertEqual(gdata.get("reason"), "parent_eof_crash_or_kill")
                    self.assertLess(gdata.get("elapsed_ms", 9999), 250.0)
                    # Verify target actually resumed and released DB write lock (heartbeat advances!)
                    resumed = False
                    while time.monotonic() < t0 + 2.0:
                        if int(hb_file.read_text(encoding="utf-8")) > before_hb + 1:
                            resumed = True
                            break
                        time.sleep(0.02)
                    self.assertTrue(resumed, f"{hook}: target stayed stuck after guard SIGCONT!")

                # 5. Slow freeze check exceeds deadline -> resumed & aborted, zero SIGKILL
                rep_dl = root / "rep_dl.json"
                gs_dl = root / "gs_dl.json"
                r_dl = subprocess.run(
                    base_args
                    + [
                        "--report-json",
                        str(rep_dl),
                        "--guard-status-file",
                        str(gs_dl),
                        "--freeze-limit-ms",
                        "120",
                        "--test-freeze-delay-ms",
                        "180",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(r_dl.returncode, 25)
                d_dl = json.loads(rep_dl.read_text(encoding="utf-8"))
                self.assertEqual(d_dl["action"], "abort_freeze_deadline_exceeded")
                self.assertFalse(d_dl["sigkill_sent"])
                self.assertLess(d_dl["guard_status"]["elapsed_ms"], 200.0)
            finally:
                if target.stdout is not None:
                    target.stdout.close()
                target.kill()
                target.wait(timeout=5)

    def test_recover_stopped_refuses_occupied_port_and_running_ocr(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-rec-test-") as td:
            root = Path(td)
            os.chmod(root, 0o700)
            db_path = root / "peerswarm.db"
            _make_v23_sqlite_db(db_path, version="23", running_ocr=1)
            fake_bin = root / "bin"
            fake_bin.write_bytes(b"#!/bin/sh\nexit 0\n")
            os.chmod(fake_bin, 0o755)
            h = _sha256(fake_bin)

            # Occupied port refusal
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            port = sock.getsockname()[1]
            try:
                rep1 = root / "rec1.json"
                r1 = subprocess.run(
                    [
                        sys.executable,
                        str(RESTART_SCRIPT),
                        "--mode",
                        "recover-stopped",
                        "--db-path",
                        str(db_path),
                        "--new-bin",
                        str(fake_bin),
                        "--new-bin-sha256",
                        h,
                        "--bind-host",
                        "127.0.0.1",
                        "--port",
                        str(port),
                        "--spawn-mode",
                        "direct",
                        "--report-json",
                        str(rep1),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(r1.returncode, 40)
                self.assertIn("occupied", json.loads(rep1.read_text())["error"])
            finally:
                sock.close()

            # Unoccupied port, but DB still shows running OCR -> refuses blind start!
            rep2 = root / "rec2.json"
            r2 = subprocess.run(
                [
                    sys.executable,
                    str(RESTART_SCRIPT),
                    "--mode",
                    "recover-stopped",
                    "--db-path",
                    str(db_path),
                    "--new-bin",
                    str(fake_bin),
                    "--new-bin-sha256",
                    h,
                    "--bind-host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--spawn-mode",
                    "direct",
                    "--report-json",
                    str(rep2),
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(r2.returncode, 40)
            self.assertIn("running OCR", json.loads(rep2.read_text())["error"])


if __name__ == "__main__":
    unittest.main()
