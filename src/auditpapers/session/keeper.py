"""The keeper: the small program that starts a session on Linux and ends what it leaves behind.

The supervisor runs this file as a script, in isolated mode (neither this folder nor the
session's folder is on its import path), with three things on the command line: the
grace in seconds, the number of a pipe on which to report the start, and the session's
command. It imports nothing of the project.

The keeper asks the kernel to make it the subreaper of everything below it
(PR_SET_CHILD_SUBREAPER), so a process the session leaves behind in a session of its own
comes back to the keeper and not to init. It gives the session's standard streams away
and waits for the session. Asked to stop (the session, in the same process group, is
asked too), it gives the session part of the grace and kills it before the supervisor's
own grace runs out. Then it asks whatever is left below it to stop, kills it, and leaves
as the session left: by the same exit code or the same signal.
"""

import contextlib
import os
import signal
import subprocess  # nosec B404 - the argv the supervisor gave, no shell
import sys
import time

PR_SET_CHILD_SUBREAPER = 36     # the number of this option of prctl(2) in <linux/prctl.h>

# How the grace the supervisor gives is spent, as fractions of it. The keeper must be gone
# before the whole grace has passed, or the supervisor kills it with its work half done.
KILL_SESSION_AFTER = 0.6        # a session asked to stop is killed once this much has passed
SWEEP_DONE_BY = 0.9             # what the session left behind is ended before this much has passed
SWEEP_PAUSE = 0.25              # the wait between asking the leftovers to stop and killing them,
SWEEP_PAUSE_MAX_S = 1.0         # ... never longer than this
SWEEP_MIN_S = 0.2               # the sweep is given at least this long, however late it starts

POLL_S = 0.05                   # how often the keeper looks at the session, and the wait after a kill
REAP_S = 0.02                   # how often it collects the processes that ended during a sweep


def below():
    """The process ids of the keeper's children, read from /proc."""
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
    """Collect every child that has ended, without waiting for one that has not."""
    while True:
        try:
            if os.waitpid(-1, os.WNOHANG)[0] == 0:
                return
        except ChildProcessError:
            return


def sweep(pause, deadline):
    """Ask what is below the keeper to stop, then kill it, until nothing is left or the deadline."""
    sign = signal.SIGTERM
    while time.monotonic() < deadline:
        left = below()
        if not left:
            return
        for pid in left:
            with contextlib.suppress(OSError):
                os.kill(pid, sign)
        until = time.monotonic() + (pause if sign == signal.SIGTERM else POLL_S)
        while time.monotonic() < until and below():
            reap()
            time.sleep(REAP_S)
        reap()
        sign = signal.SIGKILL


def main():
    grace, report, argv = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
    asked = []                  # when the keeper was asked to stop, if it was
    signal.signal(signal.SIGTERM, lambda *_: asked.append(time.monotonic()))
    try:
        import ctypes
        ctypes.CDLL(None, use_errno=True).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
    except (ImportError, OSError, AttributeError):
        pass
    try:
        child = subprocess.Popen(argv)  # nosec B603 - the argv the supervisor gave, no shell
    except Exception as error:  # noqa: BLE001 - whatever stops the start is reported to the supervisor
        os.write(report, b"-" + str(error).encode("utf-8", "replace"))
        os._exit(127)
    os.write(report, b"+")
    os.close(report)
    empty = os.open(os.devnull, os.O_RDWR)
    for stream in (0, 1, 2):
        os.dup2(empty, stream)
    while child.poll() is None:
        if asked and time.monotonic() - asked[0] > grace * KILL_SESSION_AFTER:
            child.kill()
        time.sleep(POLL_S)
    with contextlib.suppress(Exception):
        left_s = grace * SWEEP_DONE_BY - (time.monotonic() - asked[0]) if asked else grace
        sweep(min(grace * SWEEP_PAUSE, SWEEP_PAUSE_MAX_S), time.monotonic() + max(left_s, SWEEP_MIN_S))
    code = child.returncode
    if code < 0:
        # SIGKILL and SIGSTOP cannot be caught, so their handler cannot be set back either.
        if -code not in (signal.SIGKILL, signal.SIGSTOP):
            with contextlib.suppress(OSError, ValueError):
                signal.signal(-code, signal.SIG_DFL)
        os.kill(os.getpid(), -code)
        time.sleep(1)
        code = 128 - code
    os._exit(code)


if __name__ == "__main__":
    main()
