"""Desktop notification for the approval inbox. Best effort: it never raises.

STATUS: the Windows path (a PowerShell balloon tip) was not executed in the
session that created it. If it does not show, the inbox still works: run
`auditpapers inbox list`.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess  # nosec B404 - fixed argv, no shell

_POWERSHELL = (
    "[void][System.Reflection.Assembly]::LoadWithPartialName('System.Windows.Forms');"
    "$n = New-Object System.Windows.Forms.NotifyIcon;"
    "$n.Icon = [System.Drawing.SystemIcons]::Information;"
    "$n.Visible = $true;"
    "$n.ShowBalloonTip(8000, 'audit.papers', $env:AUDITPAPERS_NOTIFICATION, [System.Windows.Forms.ToolTipIcon]::Info);"
    "Start-Sleep -Seconds 9; $n.Dispose()"
)


def notify(message: str) -> bool:
    """Show a desktop notification. Returns True when a notifier was launched."""
    message = message.replace("\n", " ")[:200]
    try:
        system = platform.system()
        if system == "Windows" and shutil.which("powershell"):
            subprocess.Popen(["powershell", "-NoProfile", "-Command", _POWERSHELL],  # nosec B603 B607
                             env={**os.environ, "AUDITPAPERS_NOTIFICATION": message},
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        if system == "Linux" and shutil.which("notify-send"):
            subprocess.Popen(["notify-send", "audit.papers", message],  # nosec B603 B607
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        if system == "Darwin" and shutil.which("osascript"):
            script = 'display notification (item 1 of argv) with title "audit.papers"'
            subprocess.Popen(["osascript", "-e", f"on run argv\n{script}\nend run", message],  # nosec B603 B607
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
    except (OSError, ValueError):
        # OSError: the notifier could not be started. ValueError: the message cannot be an
        # argument or an environment value (a NUL byte).
        return False
    return False
