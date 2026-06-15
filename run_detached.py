"""Launch a command fully detached from any console/session.

Survives terminal close, SSH/agent-session end, and parent death because the
child gets NO console (DETACHED_PROCESS) and its own process group. This fixes
the `forrtl: error (200): program aborting due to window-CLOSE event` crashes
that killed earlier background ML runs when the launching console closed.

Usage:
    python run_detached.py <logfile> <command...>
Prints the detached child PID and exits immediately.
"""
import subprocess
import sys
from pathlib import Path

DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200

log_path = Path(sys.argv[1])
cmd = sys.argv[2:]
log_path.parent.mkdir(parents=True, exist_ok=True)

out = open(log_path, "w", buffering=1, encoding="utf-8", errors="replace")
p = subprocess.Popen(
    cmd,
    stdout=out,
    stderr=subprocess.STDOUT,
    stdin=subprocess.DEVNULL,
    creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
    close_fds=True,
    cwd=str(Path(__file__).resolve().parent),
)
print(f"DETACHED PID={p.pid} -> {log_path}")
