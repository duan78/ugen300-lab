"""Audit-8 infra fixes (8-D06 / 8-C07): serve_supervised Job Object + /health polling +
API-key redaction, watchdog health/restart-lock/backoff, preflight check_lock fh leak,
CLI HTTP client (auth, clean errors, _id/event strip). Hardware-free only: private mock
servers on ports 8760-8769, MOCKUGEN=1, no UGEN_API_KEY, every launcher subprocess killed
by process tree in a finally. Ports are picked by scanning the private window so two
concurrent test runs never fight over a fixed port."""
from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import unittest
import urllib.request
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

os.environ.setdefault("MOCKUGEN", "1")

from serve_supervised import (  # noqa: E402
    backoff_for, endpoint_healthy, extract_api_key, health_monitor, parse_supervisor_args,
    port_in_use, redact,
)
from watchdog import RestartLock, backoff_delay, build_parser, check_health, probe, restart  # noqa: E402

P_DEAD = 8769           # nothing listens (refused-connection tests)


def _free_port() -> int:
    """Claim a free port in the private 8760-8769 window (bind-probe, then release)."""
    for p in range(8760, 8770):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("no free port in the private 8760-8769 window")


def _health_once(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def _has_key(obj, name: str) -> bool:
    if isinstance(obj, dict):
        return name in obj or any(_has_key(v, name) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_key(v, name) for v in obj)
    return False


def _wait_health(port: int, timeout_s: float, want: bool = True) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _health_once(port) == want:
            return True
        time.sleep(0.5)
    return False


class _StubHandler(BaseHTTPRequestHandler):
    """Configurable /health + /v1/chat/completions stub for the probe unit tests."""
    health_status = 200
    chat_delay = 0.0
    chat_sequence: list | None = None   # per-request chat delays; last value repeats
    _seq_i = 0

    def log_message(self, *a) -> None:  # noqa: A002
        pass

    def _reply(self, code: int) -> None:
        body = b'{"ok": true}'
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        self._reply(self.health_status)

    def do_POST(self) -> None:  # noqa: N802
        cls = type(self)
        if cls.chat_sequence:
            i = min(cls._seq_i, len(cls.chat_sequence) - 1)
            cls._seq_i += 1
            delay = cls.chat_sequence[i]
        else:
            delay = self.chat_delay
        if delay:
            time.sleep(delay)
        self._reply(200)


class _ExclusiveHTTPServer(ThreadingHTTPServer):
    # Windows: SO_REUSEADDR (HTTPServer default) allows a DOUBLE bind — two concurrent
    # unittest runs would silently share the port and reset each other's connections.
    allow_reuse_address = False


class _StubServer:
    """In-process stub HTTP server bound somewhere in the private port window."""
    def __init__(self, preferred: int | None = None, **handler_attrs) -> None:
        cls = type("Handler", (_StubHandler,), handler_attrs)
        self.handler = cls
        candidates = [preferred] if preferred else list(range(8760, 8770))
        last: Exception | None = None
        for p in candidates:
            try:
                self.httpd = _ExclusiveHTTPServer(("127.0.0.1", p), cls)
                self.port = p
                break
            except OSError as e:
                last = e
        else:
            raise RuntimeError(f"no free port in 8760-8769 for the stub server: {last}")
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_StubServer":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> bool:
        self.httpd.shutdown()
        self.httpd.server_close()
        return False


def _launcher_env(strip_path: bool = False) -> dict:
    env = dict(os.environ)
    env["MOCKUGEN"] = "1"
    env.pop("UGEN_API_KEY", None)
    if strip_path:
        # Hardware safety net: hailortcli / powershell / taskkill unreachable from the
        # launcher, so even a reverted usb_restart can never touch the module.
        env["PATH"] = ""
    return env


class TestSupervisorHelpers(unittest.TestCase):
    def test_extract_api_key_removes_both_forms(self) -> None:
        key, rest = extract_api_key(["--api-key", "K1", "--port", "123"])
        self.assertEqual((key, rest), ("K1", ["--port", "123"]))
        key, rest = extract_api_key(["--api-key=K2"])
        self.assertEqual((key, rest), ("K2", []))
        key, rest = extract_api_key(["--model", "x.hef"])
        self.assertIsNone(key)
        self.assertEqual(rest, ["--model", "x.hef"])

    def test_redact_masks_key_everywhere(self) -> None:
        out = redact("start --api-key SECRET done SECRET", "SECRET")
        self.assertNotIn("SECRET", out)
        self.assertIn("***", out)
        self.assertIn("--api-key ***", out)
        self.assertEqual(redact("--api-key=hunter2", None), "--api-key=***")

    def test_backoff_sequence_1_2_4_capped(self) -> None:
        self.assertEqual([backoff_for(i, 30) for i in range(1, 7)], [1.0, 2.0, 4.0, 8.0, 16.0, 30.0])
        self.assertEqual([backoff_for(i, 5) for i in range(1, 5)], [1.0, 2.0, 4.0, 5.0])

    def test_port_in_use(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            s.listen(1)
            self.assertTrue(port_in_use(s.getsockname()[1]))
        self.assertFalse(port_in_use(P_DEAD, timeout_s=0.3))

    def test_parse_supervisor_args_forwards_unknown(self) -> None:
        opts, fwd = parse_supervisor_args(
            ["--model", "m.hef", "--health-interval", "0.2", "--health-failures", "2",
             "--no-probe-chat", "--probe-timeout", "0.5", "--max-backoff", "2",
             "--max-restarts", "1", "--port", "123"])
        self.assertEqual(opts.health_interval, 0.2)
        self.assertEqual(opts.health_failures, 2)
        self.assertFalse(opts.probe_chat)
        self.assertEqual(opts.max_backoff, 2.0)
        self.assertEqual(opts.max_restarts, 1)
        self.assertEqual(fwd, ["--model", "m.hef", "--port", "123"])


class TestSupervisorHealthMonitor(unittest.TestCase):
    """The /health + chat probe logic, against in-process stub servers."""

    def test_endpoint_healthy_ok_and_chat(self) -> None:
        with _StubServer() as srv:
            ok, det = endpoint_healthy(f"http://127.0.0.1:{srv.port}", None,
                                       probe_chat=True, probe_timeout_s=2.0)
            self.assertTrue(ok, det)
            self.assertEqual(det, "ok")

    def test_endpoint_healthy_detects_wedged_lock_via_chat(self) -> None:
        # /health 200 but the chat POST never answers: the classic wedged supervisor lock
        with _StubServer(chat_delay=30.0) as srv:
            ok, det = endpoint_healthy(f"http://127.0.0.1:{srv.port}", None,
                                       probe_chat=True, probe_timeout_s=0.5)
            self.assertFalse(ok)
            self.assertIn("chat", det)

    def test_endpoint_healthy_detects_sick_health(self) -> None:
        with _StubServer(health_status=503) as srv:
            ok, det = endpoint_healthy(f"http://127.0.0.1:{srv.port}", None,
                                       probe_chat=False, probe_timeout_s=2.0)
            self.assertFalse(ok)

    def test_endpoint_healthy_down(self) -> None:
        ok, det = endpoint_healthy(f"http://127.0.0.1:{P_DEAD}", None,
                                   probe_chat=False, probe_timeout_s=1.0)
        self.assertFalse(ok)
        self.assertTrue(det)

    def test_health_monitor_declares_wedged_after_n_failures(self) -> None:
        wedged, stop = threading.Event(), threading.Event()

        class _Proc:
            @staticmethod
            def poll() -> None:
                return None

        # healthy first (the monitor counts failures only after a first success), then
        # the chat probe starts hanging: the classic wedged supervisor lock
        with _StubServer(chat_sequence=[0.0]) as srv:
            t = threading.Thread(target=health_monitor, args=(
                _Proc(), f"http://127.0.0.1:{srv.port}", None, 0.3, 2, True, 0.5, wedged, stop))
            t.start()
            time.sleep(1.0)  # baseline: a few healthy polls
            srv.handler.chat_sequence = [30.0]
            t.join(timeout=20)
            stop.set()
            t.join(timeout=5)
        self.assertTrue(wedged.is_set(), "monitor did not flag the wedged server")

    def test_health_monitor_quiet_when_healthy(self) -> None:
        wedged, stop = threading.Event(), threading.Event()

        class _Proc:
            @staticmethod
            def poll() -> None:
                return None

        with _StubServer() as srv:
            t = threading.Thread(target=health_monitor, args=(
                _Proc(), f"http://127.0.0.1:{srv.port}", None, 0.3, 2, True, 2.0, wedged, stop))
            t.start()
            time.sleep(1.5)
            stop.set()
            t.join(timeout=10)
        self.assertFalse(t.is_alive())
        self.assertFalse(wedged.is_set())


class TestSupervisorProcesses(unittest.TestCase):
    """Full launcher runs (subprocess) against a mock server; every launcher is killed by
    tree in a finally. Ports are re-scanned per launch: another concurrent unittest run
    may hold part of the private window, and the launcher exits 2 on a bound port."""

    def _run_launcher(self, extra: list[str], port: int, env: dict) -> subprocess.Popen:
        return subprocess.Popen(
            [sys.executable, str(ROOT / "scripts" / "serve_supervised.py"),
             "--model", "mock-llm.hef", "--port", str(port), "--stt-backend", "mock",
             "--no-probe-chat"] + extra,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT))

    def _kill_tree(self, launcher: subprocess.Popen) -> None:
        subprocess.run(["taskkill", "/PID", str(launcher.pid), "/T", "/F"],
                       capture_output=True, text=True, errors="replace")

    def _start_launcher(self, extra: list[str], env: dict,
                        wait_up: float | None = 90.0) -> tuple[subprocess.Popen, int, str | None]:
        """Start the launcher on a free private port. Retries when another concurrent
        test run's server holds the port (the launcher exits 2 with 'already bound').
        Returns (launcher, port, early_output): early_output is not None when the
        launcher already exited (early_output = its full output)."""
        for _attempt in range(3):
            port = _free_port()
            launcher = self._run_launcher(extra, port, env)
            deadline = time.monotonic() + (wait_up if wait_up is not None else 5.0)
            raced = False
            while time.monotonic() < deadline:
                rc = launcher.poll()
                if rc is not None:
                    out = launcher.communicate(timeout=30)[0].decode("utf-8", "replace")
                    if rc == 2 and "already bound" in out:
                        raced = True  # port raced with a concurrent run: try another
                        break
                    return launcher, port, out
                if wait_up is not None and _health_once(port):
                    return launcher, port, None
                time.sleep(0.5)
            if raced:
                continue
            if launcher.poll() is not None:
                return launcher, port, launcher.communicate(timeout=30)[0].decode("utf-8", "replace")
            return launcher, port, None
        raise AssertionError("could not claim a free private port after 3 tries")

    def test_job_object_kills_child_tree_with_launcher(self) -> None:
        # 8-D06: killing the launcher ALONE (no /T) must take the server (and its workers)
        # down within a few seconds — that is the KILL_ON_JOB_CLOSE job object.
        launcher, port, early = self._start_launcher(["--health-interval", "2"], _launcher_env())
        if early is not None:
            self.fail(f"mock server never came up: {early[-400:]}")
        try:
            launcher.kill()  # kill ONLY the launcher, not the tree
            launcher.wait(timeout=20)
            gone = _wait_health(port, 8, want=False)  # health must stop answering
            self.assertTrue(gone, "server child survived the launcher: "
                                  "KILL_ON_JOB_CLOSE job object is missing")
        finally:
            self._kill_tree(launcher)
            launcher.wait(timeout=30)
            launcher.communicate(timeout=30)  # drain the pipe (no ResourceWarning)

    def test_api_key_is_never_logged(self) -> None:
        secret = "SUPERSECRET123"
        launcher, port, early = self._start_launcher(["--api-key", secret, "--health-interval", "2"],
                                                     _launcher_env())
        if early is not None:
            self.fail(f"mock server never came up: {early[-400:]}")
        try:
            self.assertTrue(_wait_health(port, 30), "mock server disappeared")
        finally:
            self._kill_tree(launcher)
            out = launcher.communicate(timeout=60)[0].decode("utf-8", "replace")
        self.assertNotIn(secret, out, "--api-key value leaked into the supervisor output")

    def test_port_already_bound_exits_2_without_spawning(self) -> None:
        port = _free_port()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", port))
            s.listen(1)
            launcher = self._run_launcher([], port, _launcher_env(strip_path=True))
            try:
                rc = launcher.wait(timeout=60)
            finally:
                self._kill_tree(launcher)
                launcher.wait(timeout=30)
        self.assertEqual(rc, 2, "launcher must exit 2 when the port is already bound")

    def test_rc2_config_failures_stop_without_usb_reset(self) -> None:
        launcher, _port, _early = self._start_launcher(["--definitely-not-a-server-flag"],
                                                       _launcher_env(strip_path=True), wait_up=None)
        try:
            rc = launcher.wait(timeout=120)
            out = launcher.communicate(timeout=30)[0].decode("utf-8", "replace")
        finally:
            self._kill_tree(launcher)
            launcher.wait(timeout=30)
        self.assertEqual(rc, 2, "3 rapid rc==2 (config/arg) failures must stop with exit 2")
        self.assertIn("no USB reset", out)

    def test_max_restarts_gives_up(self) -> None:
        # A child that always crashes (invalid --config JSON) with --max-restarts 2:
        # the launcher must give up with exit 1 instead of looping forever.
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad_cfg.json"
            bad.write_text("{invalid json", encoding="utf-8")
            launcher, _port, _early = self._start_launcher(
                ["--config", str(bad), "--max-restarts", "2", "--max-backoff", "2"],
                _launcher_env(strip_path=True), wait_up=None)
            try:
                rc = launcher.wait(timeout=150)
            finally:
                self._kill_tree(launcher)
                launcher.wait(timeout=30)
        self.assertEqual(rc, 1, "--max-restarts must make the launcher give up")


class TestWatchdog(unittest.TestCase):
    def test_interval_must_be_positive(self) -> None:
        with self.assertRaises(SystemExit):
            build_parser().parse_args(["--interval", "0"])
        a = build_parser().parse_args(["--interval", "0.5"])
        self.assertEqual(a.interval, 0.5)

    def test_backoff_sequence(self) -> None:
        self.assertEqual([backoff_delay(i, 30) for i in range(1, 5)], [1.0, 2.0, 4.0, 8.0])
        self.assertEqual(backoff_delay(9, 3), 3.0)

    def test_restart_lock_mutual_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bench" / ".RESTART_LOCK"
            l1, l2 = RestartLock(path), RestartLock(path)
            self.assertTrue(l1.acquire())
            self.assertFalse(l2.acquire(), "second holder must be refused")
            l1.release()
            self.assertTrue(l2.acquire(), "lock must be free after release")
            l2.release()

    def test_check_health_ok_and_down(self) -> None:
        with _StubServer() as srv:
            ok, det = check_health(f"http://127.0.0.1:{srv.port}", api_key="k")
            self.assertTrue(ok, det)
        ok, _ = check_health(f"http://127.0.0.1:{P_DEAD}")
        self.assertFalse(ok)

    def test_check_health_sick(self) -> None:
        with _StubServer(health_status=503) as srv:
            ok, _ = check_health(f"http://127.0.0.1:{srv.port}")
        self.assertFalse(ok)

    def test_main_once_skips_probe_when_server_healthy(self) -> None:
        # 8-D06: --health-url + a healthy server -> no probe, no USB restart
        import watchdog
        with _StubServer() as srv:
            argv = ["watchdog.py", "--once", "--health-url", f"http://127.0.0.1:{srv.port}",
                    "--api-key", "k"]
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(watchdog, "probe",
                                      side_effect=AssertionError("probe must be skipped")), \
                    mock.patch.object(watchdog, "restart",
                                      side_effect=AssertionError("restart must be skipped")):
                watchdog.main()  # must return without touching probe()/restart()

    def test_main_once_falls_back_to_probe_when_server_sick(self) -> None:
        import watchdog
        with _StubServer(health_status=503) as srv, tempfile.TemporaryDirectory() as td:
            argv = ["watchdog.py", "--once", "--health-url", f"http://127.0.0.1:{srv.port}"]
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(watchdog, "RESTART_LOCK", Path(td) / ".RESTART_LOCK"), \
                    mock.patch.object(watchdog, "check_lock", return_value=(True, "libre")), \
                    mock.patch.object(watchdog, "probe", return_value=(True, "mock-probe")) as probe_m, \
                    mock.patch.object(watchdog, "restart", return_value="mock-reset") as restart_m:
                watchdog.main()
        self.assertTrue(probe_m.called, "sick server must fall back to the module probe")
        self.assertFalse(restart_m.called, "healthy probe must not trigger a restart")


class TestWatchdogGuards(unittest.TestCase):
    def test_probe_oserror_guard(self) -> None:
        import watchdog
        with mock.patch.object(watchdog.subprocess, "run", side_effect=OSError("boom")):
            ok, det = probe()
        self.assertFalse(ok)
        self.assertIn("oserror", det)
        self.assertIn("boom", det)

    def test_restart_reports_returncode_and_stderr(self) -> None:
        import watchdog
        calls = []

        def _fake_run(cmd, **_kw):
            calls.append(list(cmd))
            return mock.Mock(returncode=1, stdout="boom-out", stderr="boom-err")

        with mock.patch.object(watchdog.subprocess, "run", side_effect=_fake_run), \
                mock.patch.object(watchdog.time, "sleep"):
            det = restart()
        self.assertIn("rc=1", det, "restart() must surface a non-zero returncode")
        self.assertIn("boom", det, "restart() must surface captured stderr")
        self.assertTrue(calls, "restart() must attempt a reset")
        ps1_calls = [c for c in calls if c and c[0] == "powershell"]
        self.assertTrue(ps1_calls)
        self.assertIn("windows", ps1_calls[0][-1], "restart() must prefer the both-PID ps1")


class TestWindowsRestartPs1(unittest.TestCase):
    def test_matches_both_usb_product_ids(self) -> None:
        ps1 = ROOT / "scripts" / "windows" / "restart_device.ps1"
        self.assertTrue(ps1.exists(), "scripts/windows/restart_device.ps1 is missing")
        text = ps1.read_text(encoding="utf-8")
        self.assertIn("PID_1D6F", text)
        self.assertIn("PID_17AB", text)


class TestPreflightCheckLock(unittest.TestCase):
    """8-D06: check_lock must close its handle on the 'held' path (it used to leak)."""

    def test_held_lock_reports_busy_and_closes_handle(self) -> None:
        import preflight
        with tempfile.TemporaryDirectory() as td:
            lock_dir = Path(td) / "bench"
            lock_dir.mkdir()
            lock = lock_dir / ".LOCK"
            lock.write_bytes(b"")
            fh = open(lock, "a+")
            try:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                with mock.patch.object(preflight, "ROOT", Path(td)):
                    free, det = preflight.check_lock()
                self.assertFalse(free)
                self.assertIn("TENU", det)
            finally:
                fh.close()
            # Windows: deleting the file fails while ANY handle (e.g. a leaked one) is open
            lock.unlink()  # PermissionError here == check_lock left its fh open

    def test_free_lock_reports_free(self) -> None:
        import preflight
        with tempfile.TemporaryDirectory() as td:
            lock_dir = Path(td) / "bench"
            lock_dir.mkdir()
            (lock_dir / ".LOCK").write_bytes(b"")
            with mock.patch.object(preflight, "ROOT", Path(td)):
                free, det = preflight.check_lock()
            self.assertTrue(free)
            self.assertEqual(det, "libre")


class TestCliHttp(unittest.TestCase):
    """ugen300 status/swap/abort against an in-process mock server (--api-key testkey)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._old_key = os.environ.pop("UGEN_API_KEY", None)
        from ugen300.server import create_server
        last: Exception | None = None
        for p in range(8760, 8770):
            try:
                cls.server, cls.sup = create_server(host="127.0.0.1", port=p, model="mock-llm.hef",
                                                    stt_backend="mock", api_key="testkey")
                cls.port = p
                break
            except OSError as e:
                last = e
        else:
            raise AssertionError(f"no free port in 8760-8769 for the CLI mock server: {last}")
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.sup.shutdown()
        cls.server.server_close()
        if cls._old_key is not None:
            os.environ["UGEN_API_KEY"] = cls._old_key

    def _main(self, argv: list[str], env: dict | None = None):
        out, err = io.StringIO(), io.StringIO()
        environ = dict(os.environ)
        environ.pop("UGEN_API_KEY", None)
        if env:
            environ.update(env)
        with mock.patch.dict(os.environ, environ, clear=True):
            with redirect_stdout(out), redirect_stderr(err):
                rc = None
                try:
                    from ugen300 import cli
                    rc = cli.main(argv)
                except Exception:  # noqa: BLE001 — a traceback escaping main() is a failure
                    err.write(traceback.format_exc())
                    rc = -1
        return rc, out.getvalue(), err.getvalue()

    def test_status_with_env_key(self) -> None:
        rc, out, err = self._main(["status", "--server", f"http://127.0.0.1:{self.port}"],
                                  env={"UGEN_API_KEY": "testkey"})
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertFalse(_has_key(data, "_id"), "internal _id leaked in status output")
        self.assertFalse(_has_key(data, "event"), "internal event leaked in status output")
        for field in ("worker_alive", "queue_depth", "recover_count", "active_model"):
            self.assertIn(field, data, f"status must display the live telemetry field {field}")

    def test_status_with_flag_key(self) -> None:
        rc, out, err = self._main(["status", "--server", f"http://127.0.0.1:{self.port}",
                                   "--api-key", "testkey", "--timeout", "10"])
        self.assertEqual(rc, 0, err)
        self.assertIn("worker_alive", out)

    def test_status_without_key_clean_error(self) -> None:
        rc, out, err = self._main(["status", "--server", f"http://127.0.0.1:{self.port}"])
        self.assertEqual(rc, 1)
        lines = [l for l in err.splitlines() if l.strip()]
        self.assertEqual(len(lines), 1, f"expected ONE clean error line, got: {err!r}")
        self.assertIn("401", lines[0])
        self.assertNotIn("Traceback", err)
        self.assertNotIn("Traceback", out)

    def test_status_connection_refused_clean_error(self) -> None:
        rc, _out, err = self._main(["status", "--server", f"http://127.0.0.1:{P_DEAD}",
                                    "--timeout", "3"])
        self.assertEqual(rc, 1)
        lines = [l for l in err.splitlines() if l.strip()]
        self.assertEqual(len(lines), 1, err)
        self.assertNotIn("Traceback", err)

    def test_abort_with_flag_key(self) -> None:
        rc, out, err = self._main(["abort", "--server", f"http://127.0.0.1:{self.port}",
                                   "--api-key", "testkey"])
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertNotIn("_id", data)
        self.assertNotIn("event", data)

    def test_public_strips_nested_id_and_event(self) -> None:
        from ugen300.cli import _public
        self.assertEqual(_public({"_id": 1, "event": "t", "a": {"_id": 2, "b": [{"event": "x"}]},
                                  "keep": 1}),
                         {"a": {"b": [{}]}, "keep": 1})


class TestCliServeAndMisc(unittest.TestCase):
    def test_serve_accepts_tls_and_config_flags(self) -> None:
        from ugen300 import cli
        a = cli.build_parser().parse_args(["serve", "--certfile", "c.pem", "--keyfile", "k.pem",
                                           "--config", "cfg.json", "--port", "8470"])
        self.assertEqual(a.certfile, "c.pem")
        self.assertEqual(a.keyfile, "k.pem")
        self.assertEqual(a.config, "cfg.json")

    def test_serve_forwards_certfile_keyfile_config_to_server_module(self) -> None:
        from ugen300 import cli
        with mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)) as run, \
                mock.patch("ugen300.server.create_server",
                           side_effect=AssertionError("reverted: serve must forward, not re-implement")):
            rc = cli.main(["serve", "--certfile", "c.pem", "--keyfile", "k.pem",
                           "--config", "cfg.json", "--model", "mock-llm.hef", "--port", "8470"])
        self.assertEqual(rc, 0)
        argv = run.call_args[0][0]
        self.assertEqual(argv[1:3], ["-m", "ugen300.server"])
        for flag, val in (("--certfile", "c.pem"), ("--keyfile", "k.pem"), ("--config", "cfg.json"),
                          ("--model", "mock-llm.hef")):
            self.assertIn(flag, argv)
            self.assertEqual(argv[argv.index(flag) + 1], val)

    def test_transcribe_accepts_ct2_backends_and_task(self) -> None:
        from ugen300 import cli
        a = cli.build_parser().parse_args(["transcribe", "a.wav", "--backend", "npu-ct2",
                                           "--task", "translate"])
        self.assertEqual(a.backend, "npu-ct2")
        self.assertEqual(a.task, "translate")
        a = cli.build_parser().parse_args(["transcribe", "a.wav", "--backend", "npu-turbo-ct2"])
        self.assertEqual(a.backend, "npu-turbo-ct2")
        with self.assertRaises(SystemExit):
            cli.build_parser().parse_args(["transcribe", "a.wav", "--backend", "bogus"])

    def test_recover_catches_timeout_and_oserror(self) -> None:
        from ugen300 import cli
        for exc in (subprocess.TimeoutExpired(cmd="hailortcli", timeout=60), OSError("spawn boom")):
            out, err = io.StringIO(), io.StringIO()
            with mock.patch("subprocess.run", side_effect=exc):
                with redirect_stdout(out), redirect_stderr(err):
                    rc = cli.main(["recover"])
            self.assertEqual(rc, 1)
            self.assertNotIn("Traceback", err)
            self.assertTrue(err.getvalue().strip(), "recover must print a clean error")


if __name__ == "__main__":
    unittest.main()
