"""whisper_service.ps1: PowerShell 5.1 pitfalls that broke "status" once.

Get-ServerProcesses returns one process unwrapped (a CimInstance), and a CimInstance has no .Count in
PowerShell 5.1, so "status" printed "Process: not running" while the server ran. Every result that is
counted must be wrapped in @(...). Offline: reads the script text only."""
import re
from pathlib import Path


SCRIPT = Path(__file__).resolve().parent.parent / "whisper_service.ps1"


def counted_unwrapped(text):
    """Variables assigned straight from Get-ServerProcesses (no @(...)) whose .Count is read later."""
    bare = set(re.findall(r"(?m)^\s*(\$\w+)\s*=\s*Get-ServerProcesses\b", text))
    return sorted(v for v in bare if re.search(re.escape(v) + r"\.Count\b", text))


def test_status_wraps_server_processes_before_count():
    text = SCRIPT.read_text(encoding="ascii")
    assert re.search(r"(?m)^\s*\$procs\s*=\s*@\(Get-ServerProcesses\)", text)
    assert counted_unwrapped(text) == []


def test_checker_catches_the_old_bug():
    old = "$procs = Get-ServerProcesses\nif ($procs.Count) { 'running' }\n"
    assert counted_unwrapped(old) == ["$procs"]
    assert counted_unwrapped("$procs = @(Get-ServerProcesses)\nif ($procs.Count) {}\n") == []
