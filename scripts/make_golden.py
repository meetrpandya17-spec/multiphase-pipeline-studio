"""Record (or print) the golden numerical baseline used by tests/test_golden_baseline.py.

Usage:
    python scripts/make_golden.py            # print current values, do NOT write
    python scripts/make_golden.py --write    # overwrite tests/golden/baseline.json

Only run with --write when a change is INTENTIONALLY meant to alter numerical results
(for example a documented physics fix). Always say why in CHANGELOG.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.pipeline import run_pipeline_simulation  # noqa: E402
from core.results import load_project_json  # noqa: E402
from tests.fixtures import make_test_projects  # noqa: E402

GOLDEN = ROOT / "tests" / "golden" / "baseline.json"


def collect() -> dict[str, dict[str, float]]:
    projects = dict(make_test_projects())
    sample = ROOT / "projects" / "sample_wet_gas_flowline.json"
    projects["sample_wet_gas_flowline"] = load_project_json(sample.read_text(encoding="utf-8"))
    out: dict[str, dict[str, float]] = {}
    for name, project in sorted(projects.items()):
        res = run_pipeline_simulation(project)
        if not res.success:
            out[name] = {"success": 0.0}
            continue
        out[name] = {
            "success": 1.0,
            "total_dp_pa": float(res.total_dp_pa),
            "outlet_pressure_pa": float(res.outlet_pressure_pa),
            "outlet_temperature_k": float(res.outlet_temperature_k),
            "max_holdup": float(res.max_holdup),
        }
    return out


if __name__ == "__main__":
    data = collect()
    text = json.dumps(data, indent=2, sort_keys=True)
    if "--write" in sys.argv:
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {GOLDEN}")
    else:
        print(text)
