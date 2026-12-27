"""Tests for the headless batch CLI (core.cli)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from core.cli import main as cli_main
from core.results import SimulationResult

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PROJECT = ROOT / "projects" / "sample_wet_gas_flowline.json"


def test_cli_run_sample_project_writes_valid_json(tmp_path: Path) -> None:
    """`core.cli run` writes a valid SimulationResult JSON matching the sample flowline solver."""
    out_file = tmp_path / "nested" / "result.json"
    code = cli_main(["run", str(SAMPLE_PROJECT), "--out", str(out_file)])
    assert code == 0
    assert out_file.is_file()

    parsed = SimulationResult.model_validate_json(out_file.read_text(encoding="utf-8"))
    assert parsed.success is True
    assert parsed.total_dp_pa == pytest.approx(315_327.67, rel=1e-3)
    assert len(parsed.sections) >= 1
    assert len(parsed.nodes) >= 2


def test_cli_run_writes_stdout_when_out_omitted(capsys: pytest.CaptureFixture[str]) -> None:
    """Omitting --out prints valid SimulationResult JSON directly to stdout."""
    code = cli_main(["run", str(SAMPLE_PROJECT)])
    assert code == 0
    captured = capsys.readouterr()
    parsed = SimulationResult.model_validate_json(captured.out)
    assert parsed.success is True


def test_cli_missing_file_returns_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Missing input file returns exit code 2 without creating any output."""
    missing = tmp_path / "does_not_exist.json"
    out_file = tmp_path / "result.json"
    code = cli_main(["run", str(missing), "--out", str(out_file)])
    assert code == 2
    assert not out_file.exists()
    assert "not found" in capsys.readouterr().err.lower()


def test_cli_invalid_project_blocks_with_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Blocking pre-run validation errors exit with code 2 and do not write --out."""
    bad_proj = tmp_path / "empty_fluid.json"
    bad_proj.write_text(
        '{"schema_version": 2, "fluid": {"eos": "PR", "basis": "mol%", "components": []}, "conditions": {}, "sections": []}',
        encoding="utf-8",
    )
    out_file = tmp_path / "result.json"
    code = cli_main(["run", str(bad_proj), "--out", str(out_file)])
    assert code == 2
    assert not out_file.exists()
    assert "error:" in capsys.readouterr().err.lower()


def test_cli_subprocess_module_entrypoint(tmp_path: Path) -> None:
    """`python -m core.cli run ... --out ...` succeeds end-to-end from a clean subprocess."""
    out_file = tmp_path / "sub_res.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    proc = subprocess.run(
        [sys.executable, "-m", "core.cli", "run", str(SAMPLE_PROJECT), "--out", str(out_file)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = SimulationResult.model_validate_json(out_file.read_text(encoding="utf-8"))
    assert parsed.success is True
