"""The supervisor: runs one session as a child process and ends it when it must end.

A session is given three limits before it starts:

  wall_s      how long it may run in all
  silence_s   how long it may go without a sign of life (the heartbeat)
  max_calls   how many tool calls it may make

and the supervisor, not the session, decides when one is reached. It then ends the
whole process group: the harness, the commands it started and whatever those started.
On POSIX the group is first asked to stop (SIGTERM, which lets a harness close its
session) and killed after a short grace; on Windows the process tree is killed at once.

A process can leave the group by starting a session of its own (`setsid`), and then the
group no longer reaches it. On Linux the session is therefore started by a small keeper
that the kernel makes the subreaper of everything below it: what the session leaves
behind comes back to the keeper, which kills it when the session ends, however it ended.
Elsewhere on POSIX such a process may outlive the session. If it holds the session's
output, the supervisor no longer waits for it: it returns at the limit and says in the
outcome's detail that the output is still held open.

A sign of life is anything the caller counts: by default the bytes the session has
written; a caller adds the tool calls recorded for the session. A model that thinks
for a long time without calling a tool or writing anything looks exactly like a hung
process, so `silence_s` has to be generous, and `wall_s` is the limit that always holds.

The supervisor reads standard output and standard error while the session runs (a
session that fills a pipe nobody reads would hang), keeps at most `max_output_bytes` of
each and says when it cut. It never raises for what the session does: the outcome says
what happened.

On Windows the session is put in a job object, the operating system's own notion of
"this process and everything it starts". Ending the job ends all of it at once, and
the supervisor waits until the job is empty before it returns. This replaced
`taskkill /T`, which was seen on 2026-12-05 to leave a race: a process started while
the tree was being walked survived for a moment and still held the working directory,
so that the folder could not be removed right after. `taskkill` remains as the
fallback when a job cannot be created.

STATUS: tested with scripted child processes on Linux and on the owner's Windows
machine, where the job object code passed its tests and ended one real Claude Code
session at an eight-second limit (2026-12-05). The keeper was tested on Linux with a
scripted detached grandchild that holds the output (2026-12-15); it has not yet run a
real Claude Code session, and macOS was not tried.
"""

from __future__ import annotations

import contextlib
import os
import select
import signal
import subprocess  # nosec B404 - fixed argv, no shell
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

GRACE_S = 5.0
POLL_S = 0.1
WINDOWS = sys.platform == "win32"
# On Linux a session is started by a keeper that ends what left the process group.
UNDER_KEEPER = sys.platform.startswith("linux")
START_S = 30.0                          # how long the keeper may take to start the session

# The keeper: started in isolated mode (the session's folder is not on its import path)
# with the grace, a pipe to report the start and the session's command. It asks the
# kernel to make it the subreaper of everything below it (PR_SET_CHILD_SUBREAPER), so a
# process the session leaves behind in a session of its own comes back to it and not to
# init. It gives the session's standard streams away and waits for the session. Asked to
# stop (the session, in the same group, is asked too), it gives the session part of the
# grace and kills it before the supervisor's own grace runs out. Then it asks whatever is
# left below it to stop, kills it, and leaves as the session left: by the same exit code
# or the same signal.
_KEEPER = r"""
import os, signal, subprocess, sys, time

def below():
    me, found = str(os.getpid()).encode(), []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as handle:
                parent = handle.read().rsplit(b")", 1)[1].split()[1]
        except (OSError, IndexError):
            continue
        if parent == me:
            found.append(int(name))
    return found

def reap():
    while True:
        try:
            if os.waitpid(-1, os.WNOHANG)[0] == 0:
                return
        except ChildProcessError:
            return

def sweep(pause, deadline):
    sign = signal.SIGTERM
    while time.monotonic() < deadline:
        left = below()
        if not left:
            return
        for pid in left:
            try:
                os.kill(pid, sign)
            except OSError:
                pass
        until = time.monotonic() + (pause if sign == signal.SIGTERM else 0.05)
        while time.monotonic() < until and below():
            reap()
            time.sleep(0.02)
        reap()
        sign = signal.SIGKILL

grace, report, argv = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
asked = []
signal.signal(signal.SIGTERM, lambda *_: asked.append(time.monotonic()))
try:
    import ctypes
    ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0)
except (ImportError, OSError, AttributeError):
    pass
try:
    child = subprocess.Popen(argv)
except Exception as error:
    os.write(report, b"-" + str(error).encode("utf-8", "replace"))
    os._exit(127)
os.write(report, b"+")
os.close(report)
empty = os.open(os.devnull, os.O_RDWR)
for stream in (0, 1, 2):
    os.dup2(empty, stream)
while child.poll() is None:
    if asked and time.monotonic() - asked[0] > grace * 0.6:
        child.kill()
    time.sleep(0.05)
try:
    left_s = grace * 0.9 - (time.monotonic() - asked[0]) if asked else grace
    sweep(min(grace / 4, 1.0), time.monotonic() + max(left_s, 0.2))
except Exception:
    pass
code = child.returncode
if code < 0:
    # SIGKILL and SIGSTOP cannot be caught, so their handler cannot be set back either.
    if -code not in (signal.SIGKILL, signal.SIGSTOP):
        try:
            signal.signal(-code, signal.SIG_DFL)
        except (OSError, ValueError):
            pass
    os.kill(os.getpid(), -code)
    time.sleep(1)
    code = 128 - code
os._exit(code)
"""


@dataclass(frozen=True)
class Budget:
    wall_s: float
    silence_s: float
    max_calls: int | None = None
    max_output_bytes: int = 10_000_000

    def __post_init__(self):
        if self.wall_s <= 0 or self.silence_s <= 0:
            raise ValueError("a session needs a time limit and a silence limit above zero")
        if self.max_calls is not None and self.max_calls < 0:
            raise ValueError("the call limit cannot be negative")


@dataclass(frozen=True)
class Outcome:
    """How a supervised program ended. `status` is one of six words:

      completed     it exited with code 0
      failed        it exited with another code
      timeout       it ran longer than `wall_s` and was stopped
      stalled       it gave no sign of life for `silence_s` and was stopped
      over_calls    it recorded more tool calls than `max_calls` and was stopped
      not_started   the program could not be started

    The words are plain strings, compared as written by the code that reads them;
    runner._read is the one table that turns them into a task's status.
    """

    status: str
    returncode: int | None
    stdout: str
    stderr: str
    duration_s: float
    killed: bool
    calls: int
    truncated: bool = False
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "completed"


class _Drain(threading.Thread):
    """Reads a pipe to its end, keeping the first `limit` bytes and counting all of them.

    It closes the pipe itself when it is done: closing it from outside while it reads
    would wait for the read, that is for whatever still holds the other end.
    """

    def __init__(self, pipe, limit: int, name: str = "output"):
        super().__init__(daemon=True, name=name)
        self.pipe, self.limit = pipe, limit
        self.kept, self.seen = bytearray(), 0

    def run(self) -> None:
        try:
            with contextlib.suppress(OSError, ValueError):   # the pipe went away
                while True:
                    chunk = self.pipe.read1(65536)
                    if not chunk:
                        break
                    self.seen += len(chunk)
                    room = self.limit - len(self.kept)
                    if room > 0:
                        self.kept += chunk[:room]
        finally:
            with contextlib.suppress(OSError, ValueError):
                self.pipe.close()

    def text(self) -> str:
        return bytes(self.kept).decode("utf-8", errors="replace")


def _feed(pipe, data: bytes) -> None:
    with contextlib.suppress(OSError, ValueError):       # the session ended without reading it all
        pipe.write(data)
        pipe.close()


class _Job:
    """A Windows job object holding one session: the process and all it starts."""

    _ACCOUNTING = 1                       # JobObjectBasicAccountingInformation

    def __init__(self, process: subprocess.Popen):
        import ctypes
        from ctypes import wintypes

        class Accounting(ctypes.Structure):
            _fields_ = [("TotalUserTime", ctypes.c_longlong),
                        ("TotalKernelTime", ctypes.c_longlong),
                        ("ThisPeriodTotalUserTime", ctypes.c_longlong),
                        ("ThisPeriodTotalKernelTime", ctypes.c_longlong),
                        ("TotalPageFaultCount", wintypes.DWORD),
                        ("TotalProcesses", wintypes.DWORD),
                        ("ActiveProcesses", wintypes.DWORD),
                        ("TotalTerminatedProcesses", wintypes.DWORD)]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel.TerminateJobObject.restype = wintypes.BOOL
        kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel.QueryInformationJobObject.restype = wintypes.BOOL
        kernel.QueryInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, wintypes.LPDWORD]
        kernel.CloseHandle.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self._ctypes, self._kernel, self._accounting = ctypes, kernel, Accounting
        self.handle = kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise OSError("CreateJobObjectW failed")
        if not kernel.AssignProcessToJobObject(self.handle, int(process._handle)):
            kernel.CloseHandle(self.handle)
            self.handle = None
            raise OSError("AssignProcessToJobObject failed")

    def active(self) -> int:
        """How many processes of the job are still alive; -1 when that cannot be read."""
        info = self._accounting()
        read = self._kernel.QueryInformationJobObject(
            self.handle, self._ACCOUNTING, self._ctypes.byref(info),
            self._ctypes.sizeof(info), None)
        return int(info.ActiveProcesses) if read else -1

    def end(self, grace_s: float) -> None:
        """End every process of the job and wait until none is left."""
        self._kernel.TerminateJobObject(self.handle, 1)
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline and self.active() > 0:
            time.sleep(POLL_S)

    def close(self) -> None:
        if self.handle:
            self._kernel.CloseHandle(self.handle)
            self.handle = None


def _job_for(process: subprocess.Popen):
    """A job object for the process on Windows; None elsewhere or when it cannot be made."""
    if not WINDOWS:
        return None
    try:
        return _Job(process)
    except (OSError, AttributeError, ValueError):
        return None


def end_group(process: subprocess.Popen, grace_s: float = GRACE_S, job=None) -> None:
    """End the process and everything it started.

    On Windows without a job object, what a session that already ended left running
    can no longer be found through it and is not ended here.
    """
    if job is not None:
        job.end(grace_s)
    elif WINDOWS and process.poll() is not None:
        return
    elif WINDOWS:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)],  # nosec B603 B607
                       capture_output=True, check=False)
    else:
        for sign, wait_s in ((signal.SIGTERM, grace_s), (signal.SIGKILL, grace_s)):
            try:
                os.killpg(process.pid, sign)
            except (ProcessLookupError, PermissionError):
                break                              # the group is already gone
            deadline = time.monotonic() + wait_s
            while time.monotonic() < deadline:
                process.poll()                     # collect the leader, or the group never empties
                if not _group_alive(process.pid):
                    break
                time.sleep(POLL_S)
            if not _group_alive(process.pid):
                break
    try:
        process.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        process.kill()


def _group_alive(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _reported(fd: int) -> bytes:
    """What the keeper says about the start: b"+", or b"-" and the error."""
    said, deadline = b"", time.monotonic() + START_S
    try:
        while (left := deadline - time.monotonic()) > 0:
            if not select.select([fd], [], [], left)[0]:
                break
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            said += chunk
    finally:
        os.close(fd)
    return said


def _start(argv: list[str], **options) -> tuple[subprocess.Popen | None, str]:
    """Start the session, on Linux under the keeper.

    A start the keeper reports as failed is returned as words; an OSError of Popen is
    raised to `run`, which says it.
    """
    if not UNDER_KEEPER or not sys.executable:
        return subprocess.Popen(argv, **options), ""  # nosec B603 - fixed argv, no shell
    read, write = os.pipe()
    try:
        process = subprocess.Popen(  # nosec B603 - fixed argv, no shell
            [sys.executable, "-I", "-c", _KEEPER, repr(float(GRACE_S)), str(write), *argv],
            pass_fds=(write,), **options)
    except OSError:
        os.close(read)
        raise
    finally:
        os.close(write)
    said = _reported(read)
    if said.startswith(b"+"):
        return process, ""
    if not said:                       # the keeper said nothing in time: end all it started
        with contextlib.suppress(OSError):
            os.killpg(process.pid, signal.SIGKILL)
    error = b""
    try:
        error = process.communicate(timeout=GRACE_S)[1] or b""
    except (OSError, ValueError, subprocess.SubprocessError):
        with contextlib.suppress(OSError):
            process.kill()
    why = said[1:] or b"its keeper did not start it. " + error[-300:]
    return None, why.decode("utf-8", "replace").strip()


def run(argv: list[str], *, budget: Budget, cwd: str | None = None, stdin_text: str = "",
        env: dict | None = None, calls: Callable[[], int] | None = None) -> Outcome:
    """Run a session to its end or to its limit. `calls` counts its recorded tool calls."""
    started = time.monotonic()
    options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS \
        else {"start_new_session": True}
    pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
    try:
        process, failed = _start(argv, cwd=cwd, env=env, **pipes, **options)
    except OSError as error:
        failed = str(error) or type(error).__name__
    if failed:
        return Outcome("not_started", None, "", "", 0.0, False, 0,
                       detail=f"could not start {argv[0]}: {failed}")
    job = _job_for(process)
    out = _Drain(process.stdout, budget.max_output_bytes, "standard output")
    err = _Drain(process.stderr, budget.max_output_bytes, "standard error")
    feeder = threading.Thread(target=_feed, args=(process.stdin, stdin_text.encode("utf-8")),
                              daemon=True)
    for thread in (out, err, feeder):
        thread.start()

    def count() -> int:
        try:
            return int(calls()) if calls else 0
        except Exception:  # noqa: BLE001 - a counter that fails must not end the supervision
            return -1

    status, detail, killed = "", "", False
    pulse, last_alive, made = None, started, 0
    try:
        while True:
            if process.poll() is not None:
                break
            now = time.monotonic()
            made = max(made, count())
            # The highest count, not the last one: a counter that fails now and then
            # (-1) would otherwise change the beat each time and reset the silence clock.
            beat = (out.seen, err.seen, made)
            if beat != pulse:
                pulse, last_alive = beat, now
            if budget.max_calls is not None and made > budget.max_calls:
                status, detail = "over_calls", f"{made} tool calls, limit {budget.max_calls}"
            elif now - started > budget.wall_s:
                status, detail = "timeout", f"ran longer than {budget.wall_s:g} s"
            elif now - last_alive > budget.silence_s:
                status, detail = "stalled", f"no sign of life for {budget.silence_s:g} s"
            if status:
                killed = True
                break
            time.sleep(POLL_S)
    finally:
        # Always: a session that ended by itself may have left children behind. Also when the
        # supervision itself is interrupted (Ctrl+C does not reach the session, which has a
        # process group of its own): a session is never left running with no limit over it.
        end_group(process, job=job)
        if job is not None:
            job.close()
    waited = time.monotonic() + GRACE_S
    for thread in (out, err):
        thread.join(timeout=max(0.0, waited - time.monotonic()))
    # A reader still waiting means that a process the session started holds the output
    # beyond its end. The reader keeps the pipe and closes it when that process lets go;
    # the supervisor does not wait for it, and says so.
    held = [thread.name for thread in (out, err) if thread.is_alive()]
    made = max(made, count())
    if not status:
        status = "completed" if process.returncode == 0 else "failed"
        detail = "" if process.returncode == 0 else f"exit code {process.returncode}"
    if held:
        note = f"{' and '.join(held)} still held open by a process the session started"
        detail = f"{detail}; {note}" if detail else note
    return Outcome(status, process.returncode, out.text(), err.text(),
                   time.monotonic() - started, killed, max(made, 0),
                   truncated=out.seen > len(out.kept) or err.seen > len(err.kept), detail=detail)
