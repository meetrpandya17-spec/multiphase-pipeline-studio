"""Acceptance checks for the critical fixes. Run from the repo root: python scripts/acceptance_check.py"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["RENDER"] = "1"  # exercise the hosted limits

from core.pipeline import run_pipeline_simulation  # noqa: E402
from core.results import ComponentSpec, PipeSectionConfig, load_project_json  # noqa: E402

BASE = load_project_json((ROOT / "projects/sample_wet_gas_flowline.json").read_text(encoding="utf-8"))
failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        failures.append(name)


def case(model: str, gas_kg_s: float | None = None, p_in_bar: float = 55.0, n: int = 50):
    p = BASE.model_copy(deep=True)
    p.conditions.pipe_model = model
    if model == "PipeGray":
        p.conditions.thermal_mode = "ISOTHERMAL"
    if gas_kg_s is not None:
        p.fluid.components = [ComponentSpec(name="methane", amount=100.0)]
        p.conditions.flow_value = gas_kg_s
        p.conditions.inlet_pressure_pa = p_in_bar * 1e5
        p.sections = [PipeSectionConfig(name="Line", section_type="Horizontal", length_m=10000.0,
                                        diameter_m=0.2, wall_thickness_m=0.01, roughness_m=4.5e-5,
                                        n_increments=n)]
    return run_pipeline_simulation(p)


# 1. A line that cannot deliver the rate must fail, with a readable message
for model in ("PipeBeggsAndBrills", "TwoFluidPipe", "PipeGray"):
    for p_in in (55.0, 30.0):
        r = case(model, gas_kg_s=20.0, p_in_bar=p_in)
        msg = r.error_message or ""
        check(f"{model} rejects undeliverable rate at {p_in:.0f} bar",
              not r.success and "cannot deliver" in msg.lower(), msg[:90])

# 2. Normal results must not move
for model, expected in (("PipeBeggsAndBrills", 3.153), ("TwoFluidPipe", 2.001), ("PipeGray", 2.467)):
    r = case(model)
    dp = r.total_dp_pa / 1e5 if r.success else float("nan")
    check(f"{model} sample dP unchanged", r.success and abs(dp - expected) / expected < 0.01,
          f"got {dp:.3f} bar, expected {expected}")

# 3. Single-phase gas against a hand calculation (10 kg/s methane, isothermal)
p = BASE.model_copy(deep=True)
p.fluid.components = [ComponentSpec(name="methane", amount=100.0)]
p.conditions.flow_value = 10.0
p.conditions.thermal_mode = "ISOTHERMAL"
p.sections = [PipeSectionConfig(name="Line", section_type="Horizontal", length_m=10000.0, diameter_m=0.2,
                                wall_thickness_m=0.01, roughness_m=4.5e-5, n_increments=50)]
r = run_pipeline_simulation(p)
dp = r.total_dp_pa / 1e5 if r.success else float("nan")
check("Beggs & Brill gas dP within 2% of 11.65 bar", r.success and abs(dp - 11.65) / 11.65 < 0.02, f"got {dp:.3f}")

# 4. Hosted cap on Two-Fluid cells
r = case("TwoFluidPipe", gas_kg_s=5.0, n=200)
check("Two-Fluid capped at 50 cells when hosted", r.success and len(r.nodes) <= 52, f"nodes={len(r.nodes)}")

# 5. Deployment settings
docker = (ROOT / "Dockerfile").read_text(encoding="utf-8")
yaml = (ROOT / "render.yaml").read_text(encoding="utf-8")
check("ExitOnOutOfMemoryError removed", "ExitOnOutOfMemoryError" not in docker + yaml)
d_heap = re.search(r"NEQSIM_JVM_MAX_HEAP=(\w+)", docker)
y_heap = re.search(r'NEQSIM_JVM_MAX_HEAP\s+value:\s*"(\w+)"', yaml)
check("Java heap matches in Dockerfile and render.yaml",
      bool(d_heap and y_heap and d_heap.group(1) == y_heap.group(1)))

# 6. Heavy calls go through the one-at-a-time lock
for rel, names in {
    "app/ui_flow_assurance.py": ["compute_hydrate_analysis", "compute_hydrate_envelope",
                                 "compute_corrosion_profile", "compute_corrosion_envelope",
                                 "compute_all_sections_cooldown"],
    "app/ui_fluid.py": ["compute_phase_envelope_cached", "check_eos_agreement", "advise_models"],
    "app/ui_extensions.py": ["compute_scale_profile", "compute_erosion_screening"],
    "app/main.py": ["run_mesh_convergence", "advise_models"],
}.items():
    src = (ROOT / rel).read_text(encoding="utf-8")
    for name in names:
        check(f"{rel}: {name} locked", f"{name} = one_at_a_time({name})" in src)

print(f"\n{len(failures)} check(s) failed")
sys.exit(1 if failures else 0)
