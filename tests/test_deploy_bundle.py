"""Tests for the clean Hugging Face Spaces Docker deployment bundle exporter."""

from __future__ import annotations

from pathlib import Path

from scripts.export_deploy_bundle import export_deploy_bundle

ROOT = Path(__file__).resolve().parents[1]


def test_export_deploy_bundle_creates_minimal_hf_package(tmp_path: Path) -> None:
    """Bundle contains only runtime files, HF YAML README, Dockerfile, and stays well below 5 MB."""
    target = tmp_path / "hf_bundle"
    git_keep = target / ".git"
    git_keep.mkdir(parents=True)
    marker = git_keep / "HEAD"
    marker.write_text("ref: refs/heads/main\n", encoding="utf-8")

    count, total_bytes = export_deploy_bundle(target)
    assert count >= 40
    assert total_bytes < 5 * 1024 * 1024

    # Preserves .git inside cloned Space repo while replacing app files cleanly
    assert marker.is_file()

    # Required runtime and Docker/HF files
    for req in (
        "Dockerfile",
        ".dockerignore",
        "packages.txt",
        "requirements.txt",
        "README.md",
        ".streamlit/config.toml",
        "app/main.py",
        "core/pipeline.py",
        "projects/sample_wet_gas_flowline.json",
    ):
        assert (target / req).is_file(), f"Missing {req}"

    # Verify HF frontmatter & non-root port 7860 alignment
    readme_txt = (target / "README.md").read_text(encoding="utf-8")
    assert "sdk: docker" in readme_txt
    assert "app_port: 7860" in readme_txt

    dockerfile_txt = (target / "Dockerfile").read_text(encoding="utf-8")
    assert "python:3.12-slim-bookworm" in dockerfile_txt
    assert "openjdk-17-jre-headless" in dockerfile_txt
    assert "USER user" in dockerfile_txt
    assert "7860" in dockerfile_txt

    # Ensure no heavy docs/javadoc/caches leaked into bundle
    assert not (target / "doc").exists()
    assert not (target / "javadoc").exists()
    assert not any(target.rglob("__pycache__"))
    for p in target.rglob("*"):
        if p.is_file() and ".git" not in p.parts:
            assert p.stat().st_size < 2 * 1024 * 1024, f"Unexpected large file: {p}"
