"""Single-instance supervisor for CIVICAL's local FastAPI backend and Serveo SSH tunnel."""

from __future__ import annotations

import argparse
import ctypes
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
VENV_PYTHON = ROOT_DIR / "backend" / ".venv" / "Scripts" / "python.exe"
UVICORN_EXE = ROOT_DIR / "backend" / ".venv" / "Scripts" / "uvicorn.exe"
DEFAULT_SSH_KEY = Path.home() / ".ssh" / "id_ed25519"
MUTEX_NAME = "Local\\CIVICAL_Live_Runner_Mutex"

DEFAULT_SUBDOMAINS = (
    "civical-arpan",
    "civical-arpan-b",
    "civical-arpan-c",
    "civical-arpan-d",
)
PROACTIVE_RECYCLE_SECONDS = 480  # Recycle before Serveo's 10-minute anonymous idle/TTL cut.
HEALTH_CHECK_INTERVAL_SECONDS = 45
BACKOFF_SCHEDULE_SECONDS = (20, 45, 90, 120)


def log(msg: str) -> None:
    """Print a timestamped status line and flush immediately."""
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def acquire_single_instance_mutex() -> Optional[int]:
    """Acquire a Windows named mutex so two tunnel loops never collide on Serveo."""
    if os.name != "nt":
        return 1
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.CreateMutexW(None, False, MUTEX_NAME)
    if not handle:
        return None
    if kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
        kernel32.CloseHandle(handle)
        return None
    return handle


def is_local_backend_healthy(port: int, timeout: float = 3.0) -> bool:
    """Return True when the local CIVICAL FastAPI backend reports healthy."""
    try:
        resp = requests.get(f"http://127.0.0.1:{port}/api/health", timeout=timeout)
        return resp.status_code == 200 and bool(resp.json().get("ready"))
    except Exception:
        return False


def is_tunnel_healthy(subdomain: str, timeout: float = 8.0) -> bool:
    """Verify the public Serveo HTTPS endpoint reaches CIVICAL cleanly."""
    try:
        resp = requests.get(
            f"https://{subdomain}.serveousercontent.com/api/health",
            headers={"serveo-skip-browser-warning": "true"},
            timeout=timeout,
        )
        return resp.status_code == 200 and bool(resp.json().get("ready"))
    except Exception:
        return False


def ensure_backend(port: int, owned_proc: Optional[subprocess.Popen]) -> Optional[subprocess.Popen]:
    """Ensure FastAPI is listening locally on `port`, starting uvicorn only if needed."""
    if is_local_backend_healthy(port):
        return owned_proc

    if owned_proc is not None and owned_proc.poll() is None:
        return owned_proc

    cmd = (
        [str(UVICORN_EXE), "backend.app.main:app", "--host", "127.0.0.1", "--port", str(port)]
        if UVICORN_EXE.exists()
        else [
            str(VENV_PYTHON if VENV_PYTHON.exists() else sys.executable),
            "-m",
            "uvicorn",
            "backend.app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
    )
    log(f"Starting local CIVICAL backend on 127.0.0.1:{port}...")
    proc = subprocess.Popen(cmd, cwd=str(ROOT_DIR))

    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log(f"Backend exited unexpectedly with code {proc.returncode}.")
            return None
        if is_local_backend_healthy(port, timeout=2.0):
            log("Local CIVICAL backend is healthy.")
            return proc
        time.sleep(2)

    log("Backend did not become healthy within 90s; continuing watch loop.")
    return proc


def terminate_process(proc: Optional[subprocess.Popen]) -> None:
    """Gracefully terminate a child process without hanging."""
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3)


def build_ssh_command(subdomain: str, port: int) -> list[str]:
    """Build the OpenSSH port-443 command for Serveo."""
    cmd = [
        "ssh.exe" if os.name == "nt" else "ssh",
        "-T",
        "-p",
        "443",
    ]
    if DEFAULT_SSH_KEY.exists():
        cmd.extend(["-i", str(DEFAULT_SSH_KEY), "-o", "IdentitiesOnly=yes"])
    cmd.extend(
        [
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "TCPKeepAlive=yes",
            "-o",
            "ConnectTimeout=15",
            "-o",
            "ExitOnForwardFailure=yes",
            "-R",
            f"{subdomain}:80:127.0.0.1:{port}",
            "serveo.net",
        ]
    )
    return cmd


def _drain_lines(stream, out_queue: queue.Queue[str]) -> None:
    """Push merged stdout/stderr lines from SSH into a non-blocking queue."""
    try:
        for line in iter(stream.readline, ""):
            cleaned = line.strip()
            if cleaned:
                out_queue.put(cleaned)
    finally:
        stream.close()


def run_tunnel_cycle(subdomain: str, port: int, stop_event: threading.Event) -> tuple[bool, str]:
    """Run one Serveo SSH session until failure, health timeout, or proactive 8m recycle."""
    cmd = build_ssh_command(subdomain, port)
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    lines: queue.Queue[str] = queue.Queue()
    reader = threading.Thread(target=_drain_lines, args=(proc.stdout, lines), daemon=True)
    reader.start()

    started_at = time.monotonic()
    last_health_at = started_at
    last_startup_probe_at = started_at
    forwarded = False
    consecutive_health_failures = 0

    try:
        while not stop_event.is_set():
            while not lines.empty():
                msg = lines.get_nowait()
                log(f"[ssh] {msg}")
                if "Forwarding HTTP traffic from" in msg and not forwarded:
                    forwarded = True
                    last_health_at = time.monotonic()

            if proc.poll() is not None:
                while not lines.empty():
                    log(f"[ssh] {lines.get_nowait()}")
                return forwarded, f"ssh exited ({proc.returncode})"

            now = time.monotonic()
            elapsed = now - started_at

            if not forwarded and elapsed >= 4 and (now - last_startup_probe_at) >= 3:
                last_startup_probe_at = now
                if is_tunnel_healthy(subdomain, timeout=5.0):
                    forwarded = True
                    last_health_at = time.monotonic()
                    log(f"Public HTTPS tunnel verified live -> https://{subdomain}.serveousercontent.com")

            if forwarded and elapsed >= PROACTIVE_RECYCLE_SECONDS:
                log("Proactively recycling Serveo tunnel before 10-minute TTL...")
                terminate_process(proc)
                return True, "proactive_recycle"

            if forwarded and (now - last_health_at) >= HEALTH_CHECK_INTERVAL_SECONDS:
                last_health_at = now
                if is_tunnel_healthy(subdomain):
                    consecutive_health_failures = 0
                else:
                    consecutive_health_failures += 1
                    log(f"Tunnel health probe failed ({consecutive_health_failures}/2).")
                    if consecutive_health_failures >= 2:
                        terminate_process(proc)
                        return True, "tunnel_unhealthy"

            time.sleep(1)
    finally:
        terminate_process(proc)

    return forwarded, "stopped"


def main() -> int:
    """Supervise local FastAPI and the Serveo tunnel with graceful recycling and failover."""
    parser = argparse.ArgumentParser(description="CIVICAL self-healing backend + Serveo runner")
    parser.add_argument(
        "--subdomains",
        default=",".join(DEFAULT_SUBDOMAINS),
        help="Comma-separated ordered Serveo HTTP subdomains for automatic failover",
    )
    parser.add_argument("--subdomain", default=None, help="Override with a single Serveo HTTP subdomain")
    parser.add_argument("--port", type=int, default=8001, help="Local FastAPI port")
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Run only local FastAPI backend without starting an external Serveo tunnel",
    )
    args = parser.parse_args()

    if args.subdomain:
        subdomains = [args.subdomain.strip()]
    else:
        subdomains = [s.strip() for s in args.subdomains.split(",") if s.strip()]
    if not subdomains:
        subdomains = list(DEFAULT_SUBDOMAINS)

    mutex = acquire_single_instance_mutex()
    if not mutex:
        log("Another CIVICAL live_runner instance is already running. Exiting cleanly.")
        return 0

    stop_event = threading.Event()
    owned_backend: Optional[subprocess.Popen] = None

    def handle_stop(_signum, _frame) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, handle_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, handle_stop)

    slot_idx = 0
    sweep_failures = 0
    backoff_round = 0
    try:
        if args.local_only:
            log(f"CIVICAL local backend runner active -> http://127.0.0.1:{args.port}")
            while not stop_event.is_set():
                owned_backend = ensure_backend(args.port, owned_backend)
                stop_event.wait(5)
        else:
            log(
                "CIVICAL live runner active -> slots: "
                + ", ".join(f"https://{s}.serveousercontent.com" for s in subdomains)
                + f" -> 127.0.0.1:{args.port}"
            )
            while not stop_event.is_set():
                owned_backend = ensure_backend(args.port, owned_backend)
                if not is_local_backend_healthy(args.port):
                    log("Waiting for local backend before connecting tunnel...")
                    stop_event.wait(5)
                    continue

                active_subdomain = subdomains[slot_idx]
                log(f"Connecting Serveo slot [{slot_idx + 1}/{len(subdomains)}]: https://{active_subdomain}.serveousercontent.com")
                forwarded, reason = run_tunnel_cycle(active_subdomain, args.port, stop_event)
                if stop_event.is_set():
                    break

                if reason == "proactive_recycle":
                    sweep_failures = 0
                    backoff_round = 0
                    wait_seconds = 3
                elif forwarded:
                    sweep_failures = 0
                    backoff_round = 0
                    wait_seconds = 8
                else:
                    sweep_failures += 1
                    if len(subdomains) > 1:
                        slot_idx = (slot_idx + 1) % len(subdomains)
                    if sweep_failures < len(subdomains):
                        wait_seconds = 3
                        log(
                            f"Slot https://{active_subdomain}.serveousercontent.com unavailable ({reason}); "
                            f"failing over to https://{subdomains[slot_idx]}.serveousercontent.com in {wait_seconds}s..."
                        )
                    else:
                        idx = min(backoff_round, len(BACKOFF_SCHEDULE_SECONDS) - 1)
                        wait_seconds = BACKOFF_SCHEDULE_SECONDS[idx]
                        backoff_round += 1
                        sweep_failures = 0
                        log(f"All Serveo slots unavailable ({reason}); backing off for {wait_seconds}s...")

                    stop_event.wait(wait_seconds)
                    continue

                log(f"Tunnel cycle ended ({reason}); reconnecting in {wait_seconds}s...")
                stop_event.wait(wait_seconds)
    finally:
        terminate_process(owned_backend)
        if os.name == "nt" and mutex:
            ctypes.windll.kernel32.CloseHandle(mutex)

    log("CIVICAL live runner stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
