"""The machine's conditions, recorded in every result header (docs/research/17-evaluation-plan.md, section 4.1).

macOS only: reads `sysctl`, `sw_vers` and `pmset`. Fields that cannot be read are `None`. Python has no access to
`ProcessInfo.thermalState`, so `thermal_state` is the CPU speed limit `pmset -g therm` reports ("nominal" when it
is 100, else "limited <n>%"). `quiet` means only that the 1-minute load average is below 1.5; whether another heavy
job ran is the operator's to check.
"""

from __future__ import annotations

import os
import re
import subprocess

#: Load average below which a run counts as quiet (plan section 4.1).
QUIET_LOAD = 1.5


def _run(*command: str) -> str | None:
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _os_version() -> str | None:
    name, version, build = (_run("sw_vers", flag) for flag in ("-productName", "-productVersion", "-buildVersion"))
    return f"{name} {version} ({build})" if name and version else None


def _power() -> tuple[str | None, bool | None]:
    battery = _run("pmset", "-g", "batt") or ""
    source = "AC" if "AC Power" in battery else "battery" if "Battery Power" in battery else None
    settings = _run("pmset", "-g") or ""
    # Older macOS prints `lowpowermode 0|1`; newer prints `powermode 0|1|2` (automatic, low power, high power).
    match = re.search(r"\b(?:lowpowermode|powermode)\s+(\d)", settings)
    return source, (match.group(1) == "1") if match else None


def _thermal() -> str | None:
    text = _run("pmset", "-g", "therm") or ""
    match = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", text)
    if match is None:
        return "nominal" if "No thermal warning level" in text else None
    limit = int(match.group(1))
    return "nominal" if limit == 100 else f"limited {limit}%"


def snapshot() -> dict:
    """The `host` object of a result header."""
    load = os.getloadavg()[0]
    power, low_power = _power()
    return {
        "model": _run("sysctl", "-n", "hw.model"),
        "chip": _run("sysctl", "-n", "machdep.cpu.brand_string"),
        "os": _os_version(),
        "power": power,
        "low_power_mode": low_power,
        "thermal_state": _thermal(),
        "load_avg_1m": round(load, 2),
        "quiet": load < QUIET_LOAD,
    }
