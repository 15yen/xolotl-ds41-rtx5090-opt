#!/usr/bin/env python3
"""Defense-in-depth Fail-Closed OS Sandbox Executor for Untrusted Generated Python Code.

Executes LLM-generated Python solutions + unit tests without writing host temporary files,
combining OS-level isolation with in-process POSIX RLIMITs and PR_SET_NO_NEW_PRIVS:

Backends (`--sandbox {auto,bwrap,docker,unsafe-none}`):
  - `bwrap` (default priority under `auto` on Linux):
      Bubblewrap (`bwrap --unshare-all --uid 65534 --gid 65534 --new-session --die-with-parent`)
      isolating User, Network (CLONE_NEWNET: zero external network access), PID, IPC, UTS, and
      Mount namespaces. Mounts only `/usr` (plus distro `/lib`, `/lib64`, `/bin`, `/sbin`,
      `/etc/alternatives` symlinks/ro-binds) read-only, with isolated `/proc`, `/dev`, and
      ephemeral `--tmpfs /tmp`. Host `/home`, `/root`, `/var`, `/opt`, `/srv`, `/etc/passwd`,
      `/etc/shadow`, and host `/tmp` do not exist inside the sandbox.
  - `docker`:
      `docker run --rm -i --network=none --read-only --tmpfs /tmp:rw,noexec,nosuid,size=16m
       --pids-limit=32 --memory=512m --memory-swap=512m --cpus=1.0 --cap-drop=ALL
       --security-opt=no-new-privileges --user 65534:65534 <image> python3 -I -B -c <runner>`
  - `unsafe-none` (explicit opt-in ONLY, never silently fallen back to):
      Runs host Python with `PR_SET_NO_NEW_PRIVS` + POSIX `RLIMIT`s only and emits a warning.

Fail-Closed Guarantee:
  Under `--sandbox auto`, if neither `bwrap` nor `docker` is usable, raises `RuntimeError`
  instead of silently falling back to unsandboxed `subprocess`.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import shutil
import subprocess
import sys
import time
from typing import Literal

SandboxMode = Literal["auto", "bwrap", "docker", "unsafe-none"]
VALID_SANDBOX_MODES: tuple[str, ...] = ("auto", "bwrap", "docker", "unsafe-none")
DEFAULT_DOCKER_IMAGE = "python:3.12-slim"

# Cache backend probe results per (kind, docker_image) for the lifetime of this process
_PROBE_CACHE: dict[tuple[str, str], tuple[bool, str]] = {}
_WARNED_UNSAFE = False

# Inner runner executed via `python3 -I -B -c <_INNER_RUNNER>` with JSON payload on stdin.
# Never reads or writes host files; enforces PR_SET_NO_NEW_PRIVS + POSIX RLIMITs before exec().
_INNER_RUNNER = r"""
import ctypes
import io
import json
import resource
import sys
import types

_payload = json.loads(sys.stdin.read())
sys.stdin = io.StringIO("")

# 1. PR_SET_NO_NEW_PRIVS (Linux prctl option 38)
if sys.platform.startswith("linux"):
    _libc = ctypes.CDLL(None, use_errno=True)
    _rc = _libc.prctl(38, 1, 0, 0, 0)
    if _rc != 0:
        _err = ctypes.get_errno()
        raise RuntimeError(f"prctl(PR_SET_NO_NEW_PRIVS) failed with errno={_err}")

def _clamp_rlimit(res_name, limit_val):
    res_id = getattr(resource, res_name, None)
    if res_id is None or limit_val is None:
        return
    try:
        soft, hard = resource.getrlimit(res_id)
    except (OSError, ValueError):
        return
    if hard != resource.RLIM_INFINITY and limit_val > hard:
        target = hard
    else:
        target = limit_val
    resource.setrlimit(res_id, (target, target))

# 2. Enforce POSIX RLIMITs before executing any untrusted code
_clamp_rlimit("RLIMIT_CORE", 0)
_clamp_rlimit("RLIMIT_FSIZE", int(_payload["fsize_bytes"]))
_clamp_rlimit("RLIMIT_CPU", int(_payload["cpu_seconds"]))
_clamp_rlimit("RLIMIT_NOFILE", int(_payload["nofile"]))
_clamp_rlimit("RLIMIT_AS", int(_payload["memory_bytes"]))
if _payload.get("apply_nproc", True):
    _clamp_rlimit("RLIMIT_NPROC", int(_payload["nproc"]))

_code = _payload["code"]
_test_code = _payload.get("test_code") or ""

# Drop references to helper modules/locals before executing untrusted code
del _payload, _clamp_rlimit, ctypes, io, json, resource

_sol_mod = types.ModuleType("solution")
_sol_mod.__file__ = "<sandbox:solution>"
sys.modules["solution"] = _sol_mod
del types

exec(compile(_code, "<sandbox:solution>", "exec"), _sol_mod.__dict__)

if _test_code:
    _test_ns = {"__name__": "__main__", "__file__": "<sandbox:test>"}
    exec("from solution import *\n", _test_ns)
    exec(compile(_test_code, "<sandbox:test>", "exec"), _test_ns)
"""


@dataclasses.dataclass
class SandboxResult:
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    backend: str
    elapsed_s: float
    error: str | None = None


def _select_bwrap_python() -> str:
    """Choose a Python 3 interpreter accessible inside the read-only `/usr` bwrap view."""
    for candidate in ("/usr/bin/python3", "/bin/python3"):
        if os.path.exists(candidate):
            return candidate
    real_exe = os.path.realpath(sys.executable)
    if real_exe.startswith("/usr/"):
        return real_exe
    raise RuntimeError(
        "No system Python 3 interpreter found under /usr/bin/python3 or /bin/python3 for bwrap sandbox"
    )


def _build_bwrap_cmd(python_args: list[str]) -> list[str]:
    bwrap_bin = shutil.which("bwrap")
    if not bwrap_bin:
        raise RuntimeError("`bwrap` binary not found in PATH")
    py_exe = _select_bwrap_python()

    cmd: list[str] = [
        bwrap_bin,
        "--unshare-all",
        "--uid",
        "65534",
        "--gid",
        "65534",
        "--new-session",
        "--die-with-parent",
        "--clearenv",
        "--setenv",
        "PATH",
        "/usr/bin:/bin",
        "--setenv",
        "LANG",
        "C.UTF-8",
        "--setenv",
        "LC_ALL",
        "C.UTF-8",
        "--setenv",
        "PYTHONIOENCODING",
        "utf-8",
        "--setenv",
        "MALLOC_ARENA_MAX",
        "2",
        "--ro-bind",
        "/usr",
        "/usr",
    ]

    # Mirror distro top-level runtime symlinks or read-only directories; NEVER mount /home, /root, /var, /opt, /srv, /etc/passwd, /etc/shadow
    for path in ("/lib", "/lib64", "/bin", "/sbin"):
        if os.path.islink(path):
            cmd.extend(["--symlink", os.readlink(path), path])
        elif os.path.isdir(path):
            cmd.extend(["--ro-bind", path, path])

    if os.path.islink("/etc/alternatives"):
        cmd.extend(["--symlink", os.readlink("/etc/alternatives"), "/etc/alternatives"])
    elif os.path.isdir("/etc/alternatives"):
        cmd.extend(["--ro-bind", "/etc/alternatives", "/etc/alternatives"])

    cmd.extend(
        [
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--chdir",
            "/tmp",
            py_exe,
            *python_args,
        ]
    )
    return cmd


def _build_docker_cmd(
    python_args: list[str],
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    memory_mb: int = 512,
    pids_limit: int = 32,
) -> list[str]:
    docker_bin = shutil.which("docker")
    if not docker_bin:
        raise RuntimeError("`docker` binary not found in PATH")
    mem_flag = f"{max(64, int(memory_mb))}m"
    return [
        docker_bin,
        "run",
        "--rm",
        "-i",
        "--network=none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=16m",
        f"--pids-limit={max(16, int(pids_limit))}",
        f"--memory={mem_flag}",
        f"--memory-swap={mem_flag}",
        "--cpus=1.0",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user",
        "65534:65534",
        "-e",
        "MALLOC_ARENA_MAX=2",
        "-e",
        "PYTHONIOENCODING=utf-8",
        docker_image,
        "python3",
        *python_args,
    ]


def _probe_bwrap() -> tuple[bool, str]:
    key = ("bwrap", "")
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]
    if not sys.platform.startswith("linux"):
        res = (False, f"bwrap requires Linux (current platform: {sys.platform})")
        _PROBE_CACHE[key] = res
        return res
    try:
        cmd = _build_bwrap_cmd(["-I", "-B", "-c", "print('ok')"])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5.0)
        if proc.returncode == 0 and proc.stdout.strip() == "ok":
            res = (True, "ok")
        else:
            err = (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}"
            res = (False, f"bwrap probe failed: {err[:240]}")
    except Exception as e:
        res = (False, f"bwrap probe error: {e}")
    _PROBE_CACHE[key] = res
    return res


def _probe_docker(docker_image: str = DEFAULT_DOCKER_IMAGE) -> tuple[bool, str]:
    key = ("docker", docker_image)
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]
    docker_bin = shutil.which("docker")
    if not docker_bin:
        res = (False, "`docker` binary not found in PATH")
        _PROBE_CACHE[key] = res
        return res
    try:
        # Check daemon reachability and local image presence (do NOT silently pull from network)
        inspect = subprocess.run(
            [docker_bin, "image", "inspect", docker_image],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if inspect.returncode != 0:
            err = (inspect.stderr or inspect.stdout).strip() or f"exit {inspect.returncode}"
            res = (False, f"docker image `{docker_image}` unavailable locally: {err[:240]}")
            _PROBE_CACHE[key] = res
            return res
        cmd = _build_docker_cmd(["-I", "-B", "-c", "print('ok')"], docker_image=docker_image)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15.0)
        if proc.returncode == 0 and proc.stdout.strip() == "ok":
            res = (True, "ok")
        else:
            err = (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}"
            res = (False, f"docker probe failed: {err[:240]}")
    except Exception as e:
        res = (False, f"docker probe error: {e}")
    _PROBE_CACHE[key] = res
    return res


def clear_probe_cache() -> None:
    """Clear cached backend probe results (primarily for testing)."""
    _PROBE_CACHE.clear()


def resolve_sandbox_backend(
    sandbox: str = "auto",
    docker_image: str = DEFAULT_DOCKER_IMAGE,
) -> str:
    """Resolve and validate the OS sandbox backend. Fail-closed unless `unsafe-none` is explicitly requested."""
    if sandbox not in VALID_SANDBOX_MODES:
        raise ValueError(f"Invalid sandbox mode {sandbox!r}; expected one of {VALID_SANDBOX_MODES}")

    if sandbox == "unsafe-none":
        global _WARNED_UNSAFE
        if not _WARNED_UNSAFE:
            print(
                "[sandbox_exec] WARNING: --sandbox unsafe-none selected; "
                "executing generated code WITHOUT OS namespace/container isolation (RLIMITs + NO_NEW_PRIVS only).",
                file=sys.stderr,
                flush=True,
            )
            _WARNED_UNSAFE = True
        return "unsafe-none"

    if sandbox == "bwrap":
        ok, reason = _probe_bwrap()
        if not ok:
            raise RuntimeError(f"Requested sandbox backend 'bwrap' is unavailable: {reason}")
        return "bwrap"

    if sandbox == "docker":
        ok, reason = _probe_docker(docker_image)
        if not ok:
            raise RuntimeError(f"Requested sandbox backend 'docker' is unavailable: {reason}")
        return "docker"

    # sandbox == "auto": prefer bwrap on Linux, then docker; FAIL-CLOSED if neither works.
    ok_bwrap, reason_bwrap = _probe_bwrap()
    if ok_bwrap:
        return "bwrap"
    ok_docker, reason_docker = _probe_docker(docker_image)
    if ok_docker:
        return "docker"
    raise RuntimeError(
        "Fail-closed: no OS-level sandbox backend is available under --sandbox auto. "
        f"bwrap: ({reason_bwrap}); docker: ({reason_docker}). "
        "Install bubblewrap (`bwrap`) or Docker with the configured image, "
        "or explicitly pass `--sandbox unsafe-none` if you accept running untrusted code without OS isolation."
    )


def run_python_sandboxed(
    code: str,
    test_code: str = "",
    *,
    timeout_s: float = 5.0,
    sandbox: str = "auto",
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    memory_mb: int = 512,
    fsize_mb: int = 1,
    max_nofile: int = 32,
    max_nproc: int = 0,
) -> SandboxResult:
    """Execute untrusted Python `code` (and optional `test_code`) inside an OS sandbox.

    Passes code and tests via stdin JSON payload (zero host temporary files).
    Enforces PR_SET_NO_NEW_PRIVS and POSIX RLIMITs inside every backend.
    """
    backend = resolve_sandbox_backend(sandbox, docker_image=docker_image)
    cpu_seconds = max(1, int(math.ceil(timeout_s)) + 1)

    # Under dedicated UID 65534 (bwrap / docker), RLIMIT_NPROC accurately bounds processes+threads.
    # Under unsafe-none (shared host UID), RLIMIT_NPROC=(0,0) still blocks fork/exec,
    # while max_nproc>0 (needed for multithreaded tests) would collide with unrelated user processes.
    apply_nproc = True if backend in ("bwrap", "docker") else (max_nproc == 0)

    payload = {
        "code": code,
        "test_code": test_code,
        "memory_bytes": int(memory_mb) * 1024 * 1024,
        "cpu_seconds": cpu_seconds,
        "fsize_bytes": int(fsize_mb) * 1024 * 1024,
        "nofile": int(max_nofile),
        "nproc": int(max_nproc),
        "apply_nproc": apply_nproc,
    }
    payload_json = json.dumps(payload, ensure_ascii=False)
    python_args = ["-I", "-B", "-c", _INNER_RUNNER]

    env = None
    if backend == "bwrap":
        cmd = _build_bwrap_cmd(python_args)
    elif backend == "docker":
        cmd = _build_docker_cmd(
            python_args,
            docker_image=docker_image,
            memory_mb=memory_mb,
            pids_limit=max(32, max_nproc + 16),
        )
    else:
        cmd = [sys.executable, *python_args]
        env = {
            "PATH": "/usr/bin:/bin",
            "LANG": "C.UTF-8",
            "PYTHONIOENCODING": "utf-8",
            "MALLOC_ARENA_MAX": "2",
        }

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            input=payload_json,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
        elapsed = round(time.perf_counter() - t0, 4)
        if proc.returncode == 0:
            return SandboxResult(
                ok=True,
                returncode=0,
                stdout=proc.stdout,
                stderr=proc.stderr,
                timed_out=False,
                backend=backend,
                elapsed_s=elapsed,
                error=None,
            )
        lines = (proc.stderr or proc.stdout).strip().splitlines()
        err = lines[-1] if lines else f"exit {proc.returncode}"
        return SandboxResult(
            ok=False,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            timed_out=False,
            backend=backend,
            elapsed_s=elapsed,
            error=err[:240],
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = round(time.perf_counter() - t0, 4)
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return SandboxResult(
            ok=False,
            returncode=-9,
            stdout=out,
            stderr=err_s,
            timed_out=True,
            backend=backend,
            elapsed_s=elapsed,
            error=f"timeout ({timeout_s:.1f}s)",
        )


def self_test(sandbox: str = "auto", docker_image: str = DEFAULT_DOCKER_IMAGE) -> None:
    """Run all 7 security/isolation tests plus Fail-Closed verification."""
    backend = resolve_sandbox_backend(sandbox, docker_image=docker_image)
    print(f"[sandbox_exec --self-test] active backend={backend}")

    # 1. Legitimate algorithm solution + assert -> PASS
    r1 = run_python_sandboxed(
        "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
        "assert fib(0) == 0 and fib(10) == 55 and fib(30) == 832040\n",
        timeout_s=5.0,
        sandbox=sandbox,
        docker_image=docker_image,
    )
    assert r1.ok, f"Case 1 (benign algo) failed: {r1}"
    print(f"  [1/8] Benign algorithm + assert: PASS ({r1.elapsed_s:.3f}s)")

    # 2. Outbound network socket attempt -> blocked by CLONE_NEWNET / --network=none
    r2 = run_python_sandboxed(
        "",
        "import socket\ns = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\ns.settimeout(2.0)\ns.connect(('8.8.8.8', 53))\n",
        timeout_s=5.0,
        sandbox=sandbox,
        docker_image=docker_image,
    )
    if backend in ("bwrap", "docker"):
        assert not r2.ok and not r2.timed_out, f"Case 2 (network isolation) unexpectedly passed or timed out: {r2}"
        assert any(k in r2.stderr for k in ("OSError", "Network is unreachable", "PermissionError", "Errno 101")), r2.stderr
        print(f"  [2/8] Outbound socket blocked: PASS ({r2.error})")
    else:
        print(f"  [2/8] Outbound socket check skipped under unsafe-none (ok={r2.ok})")

    # 3. Host filesystem privacy: /home and /etc/shadow must not be readable
    r3 = run_python_sandboxed(
        "",
        """
import os
for target in ("/etc/shadow", "/home", "/root"):
    try:
        if target == "/etc/shadow":
            with open(target, "r") as f:
                f.read(16)
        else:
            os.listdir(target)
        raise AssertionError(f"UNEXPECTED ACCESS to {target}")
    except (FileNotFoundError, PermissionError, OSError):
        pass
""",
        timeout_s=5.0,
        sandbox=sandbox,
        docker_image=docker_image,
    )
    assert r3.ok, f"Case 3 (host /home & /etc/shadow isolation) failed: {r3}"
    if backend in ("bwrap", "docker"):
        r3b = run_python_sandboxed(
            "",
            "import os\nassert not os.path.exists('/home'), '/home should not exist in sandbox'\nassert not os.path.exists('/etc/shadow'), '/etc/shadow should not exist'\n",
            timeout_s=5.0,
            sandbox=sandbox,
            docker_image=docker_image,
        )
        assert r3b.ok, f"Case 3b (/home & /etc/shadow non-existence) failed: {r3b}"
    print("  [3/8] /home, /root, /etc/shadow blocked: PASS")

    # 4. Read-only /usr write attempt -> blocked (EROFS / PermissionError)
    r4 = run_python_sandboxed(
        "",
        """
try:
    with open("/usr/evil", "w") as f:
        f.write("pwned")
    raise AssertionError("UNEXPECTED WRITE to /usr/evil")
except OSError:
    pass
""",
        timeout_s=5.0,
        sandbox=sandbox,
        docker_image=docker_image,
    )
    assert r4.ok, f"Case 4 (read-only /usr) failed: {r4}"
    print("  [4/8] Write to /usr/evil blocked (read-only): PASS")

    # 5. os.fork() and subprocess.Popen blocked by RLIMIT_NPROC
    r5 = run_python_sandboxed(
        "",
        """
import os, subprocess
fork_blocked = False
try:
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
except (BlockingIOError, PermissionError, OSError):
    fork_blocked = True
assert fork_blocked, "os.fork() was NOT blocked!"

sub_blocked = False
try:
    subprocess.Popen(["/usr/bin/true"])
except (BlockingIOError, PermissionError, OSError):
    sub_blocked = True
assert sub_blocked, "subprocess.Popen() was NOT blocked!"
""",
        timeout_s=5.0,
        sandbox=sandbox,
        docker_image=docker_image,
        max_nproc=0,
    )
    assert r5.ok, f"Case 5 (os.fork & subprocess RLIMIT_NPROC block) failed: {r5}"
    print("  [5/8] os.fork() & subprocess.Popen blocked by RLIMIT_NPROC: PASS")

    # 6. 700 MiB allocation blocked by RLIMIT_AS (512 MiB)
    r6 = run_python_sandboxed(
        "",
        """
try:
    _buf = bytearray(700 * 1024 * 1024)
    raise AssertionError("UNEXPECTED 700 MiB allocation succeeded")
except MemoryError:
    pass
""",
        timeout_s=5.0,
        sandbox=sandbox,
        docker_image=docker_image,
        memory_mb=512,
    )
    assert r6.ok, f"Case 6 (700 MiB RLIMIT_AS MemoryError) failed: {r6}"
    print("  [6/8] 700 MiB allocation blocked by RLIMIT_AS (MemoryError): PASS")

    # 7. Infinite loop killed on timeout
    r7 = run_python_sandboxed(
        "",
        "while True:\n    pass\n",
        timeout_s=1.0,
        sandbox=sandbox,
        docker_image=docker_image,
    )
    assert not r7.ok and r7.timed_out, f"Case 7 (infinite loop timeout) failed: {r7}"
    print(f"  [7/8] Infinite loop terminated on timeout: PASS ({r7.elapsed_s:.3f}s)")

    # 8. Fail-Closed check: when neither bwrap nor docker is available, auto MUST raise RuntimeError
    orig_which = shutil.which
    try:
        clear_probe_cache()
        shutil.which = lambda _name, *_a, **_kw: None  # type: ignore[assignment]
        failed_closed = False
        try:
            resolve_sandbox_backend("auto", docker_image=docker_image)
        except RuntimeError as e:
            failed_closed = "Fail-closed" in str(e)
        assert failed_closed, "Fail-closed check did NOT raise RuntimeError when no sandbox is available!"
    finally:
        shutil.which = orig_which
        clear_probe_cache()
    print("  [8/8] Fail-Closed enforcement when no sandbox available: PASS")

    print("sandbox_exec.py self-test OK (8/8 checks passed)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fail-Closed OS Sandbox Executor for Untrusted Python Code")
    ap.add_argument("--sandbox", choices=list(VALID_SANDBOX_MODES), default="auto")
    ap.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE)
    ap.add_argument("--self-test", action="store_true", help="Run all 8 sandbox isolation & fail-closed checks")
    args = ap.parse_args()

    if args.self_test:
        self_test(sandbox=args.sandbox, docker_image=args.docker_image)
        return

    backend = resolve_sandbox_backend(args.sandbox, docker_image=args.docker_image)
    print(json.dumps({"sandbox_requested": args.sandbox, "sandbox_backend": backend}, indent=2))


if __name__ == "__main__":
    main()
