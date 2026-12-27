"""Export a clean, minimal (< 2 MB) Hugging Face Spaces Docker bundle.

This repo contains upstream documentation/javadoc files (> 10 MB) that Hugging Face Spaces
rejects on `git push` without Git LFS. Running this script writes only the runtime app
files (`app/`, `core/`, `projects/`, `.streamlit/`, `Dockerfile`, `requirements.txt`, etc.)
plus the Hugging Face Spaces YAML `README.md` into `dist/hf-space/`.

Usage:
    python scripts/export_deploy_bundle.py
    python scripts/export_deploy_bundle.py --out C:/path/to/hf-space-clone
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "dist" / "hf-space"

RUNTIME_DIRS = ("app", "core", "projects", ".streamlit")
RUNTIME_FILES = ("requirements.txt", "Dockerfile", ".dockerignore", "packages.txt")

HF_README_HEADER = """---
title: Multiphase Pipeline Studio
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Multiphase Pipeline Studio

Flow-assurance, hydraulic, thermal, and mechanical pipeline engineering workbench built on Python, NeqSim (Java 17 via JPype), Streamlit, and Plotly.

- Deployed via Docker (`python:3.12-slim-bookworm` + `openjdk-17-jre-headless`).
- Sample project included in `projects/sample_wet_gas_flowline.json`.
"""


def _ignore_patterns(_dir: str, names: list[str]) -> set[str]:
    ignored = {"__pycache__", ".DS_Store", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
    return {n for n in names if n in ignored or n.endswith((".pyc", ".pyo"))}


def export_deploy_bundle(out_dir: Path = DEFAULT_OUT, clean: bool = True) -> tuple[int, int]:
    """Copy minimal runtime app files and HF Spaces README.md to `out_dir`.

    Returns `(file_count, total_bytes)`.
    """
    out_dir = Path(out_dir).resolve()
    if clean and out_dir.exists():
        # Preserve .git when exporting directly into a cloned HF Space repository.
        for item in out_dir.iterdir():
            if item.name == ".git":
                continue
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    for rel_dir in RUNTIME_DIRS:
        src_dir = ROOT / rel_dir
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Missing runtime directory: {src_dir}")
        shutil.copytree(src_dir, out_dir / rel_dir, ignore=_ignore_patterns, dirs_exist_ok=True)

    for rel_file in RUNTIME_FILES:
        src_file = ROOT / rel_file
        if not src_file.is_file():
            raise FileNotFoundError(f"Missing runtime file: {src_file}")
        shutil.copy2(src_file, out_dir / rel_file)

    (out_dir / "README.md").write_text(HF_README_HEADER, encoding="utf-8")

    files = [p for p in out_dir.rglob("*") if p.is_file() and ".git" not in p.parts]
    total_bytes = sum(p.stat().st_size for p in files)
    return len(files), total_bytes


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a clean Hugging Face Spaces Docker bundle.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Target output directory.")
    parser.add_argument("--no-clean", action="store_true", help="Do not clean existing non-.git files first.")
    args = parser.parse_args()

    count, total_bytes = export_deploy_bundle(args.out, clean=not args.no_clean)
    print(f"Exported {count} files ({total_bytes / 1024:.1f} KB) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
