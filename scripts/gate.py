"""Single verification gate. An agent task is DONE only when this exits 0.

    python scripts/gate.py            # full gate (lint + compile + all tests incl. golden)
    python scripts/gate.py --fast     # lint + compile + tests excluding slow ones (-m "not slow")
    python scripts/gate.py -k pattern # forward a pytest -k expression

Order: ruff hard rules -> mypy core -> compileall -> pytest. Stops at first failure.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(label: str, cmd: list[str]) -> None:
    print(f"\n=== {label}: {' '.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, cwd=ROOT).returncode
    if rc != 0:
        print(f"\nGATE FAILED at step: {label} (exit {rc})", flush=True)
        sys.exit(rc)


def main() -> int:
    args = sys.argv[1:]
    run("ruff (defect rules)", [PY, "-m", "ruff", "check", "core", "app", "tests", "scripts", "start.py"])
    run("mypy core", [PY, "-m", "mypy", "core"])
    run("compileall", [PY, "-m", "compileall", "-q", "core", "app", "tests", "scripts", "start.py"])
    pytest_cmd = [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    if "--fast" in args:
        pytest_cmd += ["-m", "not slow"]
        args = [a for a in args if a != "--fast"]
    pytest_cmd += args
    run("pytest", pytest_cmd)
    print("\nGATE PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
