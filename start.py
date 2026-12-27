"""Cross-platform launcher for Multiphase Pipeline Studio.

Features:
1. Checks Python 3.10+ and Java (JDK 17+); prints clear install commands if missing.
2. Creates .venv if absent and installs requirements.txt (skips if already installed; supports --reinstall).
3. Supports `--test` (runs pytest only).
4. Runs quick engine self-test (spikes/01_smoke.py) and prints PASS / FAIL.
5. Launches `streamlit run app/main.py` and opens the browser.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import platform
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
VENV_DIR = ROOT_DIR / ".venv"
REQS_FILE = ROOT_DIR / "requirements.txt"
STAMP_FILE = VENV_DIR / ".reqs_installed.sha256"
SMOKE_SCRIPT = ROOT_DIR / "spikes" / "01_smoke.py"
APP_ENTRY = ROOT_DIR / "app" / "main.py"


def _venv_python() -> Path:
    if platform.system() == "Windows":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def _check_python() -> None:
    if sys.version_info < (3, 10):
        print(
            f"[FAIL] Python 3.10+ is required, but found {sys.version.split()[0]}.\n"
            "Install Python 3.12 on Windows with:\n"
            "  winget install Python.Python.3.12"
        )
        sys.exit(1)
    print(f"[OK] Python {sys.version.split()[0]} detected.")


def _find_java_home_fallback() -> str | None:
    """Locate JDK on standard Windows/Linux/macOS paths if JAVA_HOME is unset."""
    existing = os.environ.get("JAVA_HOME")
    if existing and Path(existing).exists():
        return existing
    if platform.system() == "Windows":
        for base in (
            Path("C:/Program Files/Eclipse Adoptium"),
            Path("C:/Program Files/Java"),
            Path("C:/Program Files/Microsoft"),
        ):
            if base.exists():
                candidates = sorted(base.glob("jdk*"), reverse=True)
                for cand in candidates:
                    if (cand / "bin" / "java.exe").exists():
                        return str(cand)
    return None


def _build_child_env() -> dict[str, str]:
    env = os.environ.copy()
    java_home = _find_java_home_fallback()
    if java_home:
        env["JAVA_HOME"] = java_home
        java_bin = str(Path(java_home) / "bin")
        if java_bin not in env.get("PATH", ""):
            env["PATH"] = java_bin + os.pathsep + env.get("PATH", "")
    return env


def _check_java(env: dict[str, str]) -> None:
    java_exe = shutil.which("java", path=env.get("PATH"))
    if not java_exe:
        print(
            "[FAIL] Java (JDK) was not found on PATH or in standard JDK folders.\n"
            "NeqSim requires a 64-bit JDK (17+).\n"
            "Install Temurin JDK 17 on Windows with:\n"
            "  winget install EclipseAdoptium.Temurin.17.JDK\n"
            "Then reopen your terminal and re-run."
        )
        sys.exit(1)
    proc = subprocess.run(
        [java_exe, "-version"],
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        print("[FAIL] `java -version` returned an error:")
        print(proc.stderr or proc.stdout)
        sys.exit(1)
    first_line = (proc.stderr or proc.stdout).strip().splitlines()[0]
    print(f"[OK] Java detected: {first_line}")


def _requirements_hash() -> str:
    return hashlib.sha256(REQS_FILE.read_bytes()).hexdigest()


def _venv_packages_ok(vpy: Path, env: dict[str, str]) -> bool:
    check_code = (
        "import neqsim, streamlit, plotly, pandas, openpyxl, pydantic, pytest"
    )
    proc = subprocess.run(
        [str(vpy), "-c", check_code],
        capture_output=True,
        text=True,
        env=env,
    )
    return proc.returncode == 0


def _ensure_venv(reinstall: bool, env: dict[str, str]) -> Path:
    vpy = _venv_python()
    if not vpy.exists():
        print("[SETUP] Creating virtual environment in .venv ...")
        subprocess.run([sys.executable, "-m", "venv", str(VENV_DIR)], check=True)

    req_hash = _requirements_hash()
    stamp_matches = STAMP_FILE.exists() and STAMP_FILE.read_text(encoding="utf-8").strip() == req_hash

    if not reinstall and stamp_matches and _venv_packages_ok(vpy, env):
        print("[OK] Dependencies already installed in .venv (use --reinstall to force).")
        return vpy

    print("[SETUP] Installing dependencies from requirements.txt ...")
    subprocess.run(
        [str(vpy), "-m", "pip", "install", "--upgrade", "pip"],
        check=True,
        env=env,
    )
    subprocess.run(
        [str(vpy), "-m", "pip", "install", "-r", str(REQS_FILE)],
        check=True,
        env=env,
    )
    STAMP_FILE.write_text(req_hash, encoding="utf-8")
    print("[OK] Dependencies installed.")
    return vpy


def _run_pytest(vpy: Path, env: dict[str, str]) -> int:
    print("[TEST] Running pytest suite ...")
    proc = subprocess.run(
        [str(vpy), "-m", "pytest", "-v"],
        cwd=str(ROOT_DIR),
        env=env,
    )
    return proc.returncode


def _run_smoke_self_test(vpy: Path, env: dict[str, str]) -> bool:
    print("[SELF-TEST] Running NeqSim engine smoke check (spikes/01_smoke.py) ...")
    proc = subprocess.run(
        [str(vpy), str(SMOKE_SCRIPT)],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode == 0:
        print("[PASS] Engine self-test succeeded.")
        for line in proc.stdout.strip().splitlines()[:4]:
            print(f"       {line}")
        return True
    print("[FAIL] Engine self-test failed:")
    print(proc.stdout)
    print(proc.stderr)
    return False


def _run_benchmark(vpy: Path, env: dict[str, str]) -> int:
    print("[BENCHMARK] Running NeqSim Pipeline Studio timing suite ...")
    bench_code = (
        "import time\n"
        "from pathlib import Path\n"
        "from core.results import load_project_json\n"
        "from core.fluids import compute_phase_envelope\n"
        "from core.pipeline import run_pipeline_simulation\n"
        "from core.sensitivity import run_flow_sweep\n"
        "from core.uncertainty import UncertaintySpec, run_monte_carlo_uncertainty\n"
        "proj = load_project_json(Path('projects/sample_wet_gas_flowline.json').read_text(encoding='utf-8'))\n"
        "t0 = time.perf_counter(); r = run_pipeline_simulation(proj); t1 = time.perf_counter()\n"
        "print(f'1. Single run (success={r.success}): {t1 - t0:.3f} s')\n"
        "t2 = time.perf_counter(); e = compute_phase_envelope(proj.fluid, proj.conditions.inlet_temperature_k, proj.conditions.inlet_pressure_pa); t3 = time.perf_counter()\n"
        "print(f'2. Phase envelope (avail={e.available}): {t3 - t2:.3f} s')\n"
        "factors = tuple(0.4 + 1.2 * i / 29.0 for i in range(30))\n"
        "t4 = time.perf_counter(); sw = run_flow_sweep(proj, factors=factors); t5 = time.perf_counter()\n"
        "print(f'3. 30-point flow sweep ({len(sw.points)} pts): {t5 - t4:.3f} s')\n"
        "t6 = time.perf_counter(); mc = run_monte_carlo_uncertainty(proj, UncertaintySpec(n_samples=100)); t7 = time.perf_counter()\n"
        "print(f'4. Monte Carlo 100 samples ({mc.n_succeeded}/{mc.n_requested}): {t7 - t6:.3f} s')\n"
    )
    proc = subprocess.run([str(vpy), "-c", bench_code], cwd=str(ROOT_DIR), env=env)
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Multiphase Pipeline Studio Launcher")
    parser.add_argument(
        "--reinstall",
        action="store_true",
        help="Force reinstall of requirements.txt inside .venv.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run pytest suite only and exit.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run performance benchmark (single run, envelope, 30-pt sweep, 100-sample MC).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Start Streamlit without opening a browser tab automatically.",
    )
    args = parser.parse_args()

    print("=== Multiphase Pipeline Studio Launcher ===")
    _check_python()
    env = _build_child_env()
    _check_java(env)
    vpy = _ensure_venv(reinstall=args.reinstall, env=env)

    if args.test:
        return _run_pytest(vpy, env)

    if args.benchmark:
        return _run_benchmark(vpy, env)

    if not _run_smoke_self_test(vpy, env):
        return 1

    url = "http://localhost:8501"
    print(f"[LAUNCH] Starting Streamlit UI at {url} ...")
    cmd = [
        str(vpy),
        "-m",
        "streamlit",
        "run",
        str(APP_ENTRY),
        "--server.headless",
        "true",
        "--server.port",
        "8501",
        "--server.address",
        "127.0.0.1",
    ]
    proc = subprocess.Popen(cmd, cwd=str(ROOT_DIR), env=env)
    if not args.no_browser:
        import socket
        import time

        ready = False
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                with socket.create_connection(("127.0.0.1", 8501), timeout=0.5):
                    ready = True
                    break
            except OSError:
                time.sleep(0.25)
        if ready:
            try:
                webbrowser.open(url)
            except (OSError, webbrowser.Error) as exc:
                logging.getLogger("launcher").warning("Could not open browser automatically (%s): %s", exc, url)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        try:
            return proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            return proc.wait()


if __name__ == "__main__":
    sys.exit(main())
