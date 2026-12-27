"""Regression tests proving fallback calculations log and record visible warnings."""

from __future__ import annotations

import pytest

from core.pipeline import run_pipeline_simulation
from core.results import (
    ComponentSpec,
    FluidConfig,
    InsulationConfig,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
    ThermalLayerSpec,
)


def test_gnielinski_failure_records_warning(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """When Gnielinski internal h calculation raises, fallback must log and append a ValidationIssue."""

    def _boom(*_args: object, **_kwargs: object) -> float:
        raise ValueError("synthetic Re domain failure")

    monkeypatch.setattr("core.pipeline.compute_gnielinski_internal_h", _boom)
    monkeypatch.setattr("core.pipeline.logger.propagate", True)

    proj = ProjectConfig(
        project_name="Gnielinski Fallback Check",
        fluid=FluidConfig(eos="PR", basis="mol%", components=[ComponentSpec(name="methane", amount=100.0)]),
        conditions=OperatingConditions(
            inlet_pressure_pa=5_000_000.0,
            inlet_temperature_k=333.15,
            flow_value=2.0,
            flow_unit="kg/s",
            thermal_mode="SPECIFIED_U",
            ambient_temperature_k=283.15,
        ),
        insulation=InsulationConfig(
            use_multilayer_u=True,
            use_gnielinski_internal_h=True,
            layers=[ThermalLayerSpec(name="PP", thickness_m=0.05, conductivity_w_mk=0.22)],
        ),
        sections=[
            PipeSectionConfig(
                name="Riser-Alpha",
                length_m=200.0,
                od_m=0.21908,
                wall_thickness_m=0.00818,
                n_increments=5,
            )
        ],
    )

    with caplog.at_level("WARNING", logger="core.pipeline"):
        res = run_pipeline_simulation(proj)

    assert res.success
    matching = [
        w for w in res.warnings
        if w.level == "warning" and "Riser-Alpha" in w.message and "synthetic Re domain failure" in w.message
    ]
    assert matching, f"Expected Thermal fallback warning naming section and reason, got: {res.warnings}"
    assert any("Riser-Alpha" in rec.message for rec in caplog.records)


def test_crosscheck_gas_flash_failure_records_default_source_and_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When inlet flash fails inside run_hydraulic_crosschecks, result marks properties_source='default' and warns."""
    from core.crosscheck import run_hydraulic_crosschecks

    gas_proj = ProjectConfig(
        project_name="Dry Gas CrossCheck Fallback",
        fluid=FluidConfig(eos="PR", basis="mol%", components=[ComponentSpec(name="methane", amount=100.0)]),
        conditions=OperatingConditions(
            inlet_pressure_pa=6_000_000.0,
            inlet_temperature_k=300.0,
            flow_value=12.0,
            flow_unit="kg/s",
            thermal_mode="ISOTHERMAL",
        ),
        sections=[
            PipeSectionConfig(
                name="Main",
                length_m=1000.0,
                od_m=0.27305,
                wall_thickness_m=0.00927,
                n_increments=10,
            )
        ],
    )
    res = run_pipeline_simulation(gas_proj)
    assert res.success

    cc_ok = run_hydraulic_crosschecks(gas_proj, res)
    assert cc_ok.properties_source == "flash"
    assert cc_ok.warnings == []

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("synthetic gas flash error")

    monkeypatch.setattr("core.crosscheck.build_neqsim_fluid", _boom)
    monkeypatch.setattr("core.crosscheck.logger.propagate", True)

    with caplog.at_level("WARNING", logger="core.crosscheck"):
        cc_fail = run_hydraulic_crosschecks(gas_proj, res)

    assert cc_fail.properties_source == "default"
    assert cc_fail.warnings, "Expected warning when gas cross-check falls back to default sg/Z"
    assert any("default" in w.lower() for w in cc_fail.warnings)
    assert any("synthetic gas flash error" in rec.message for rec in caplog.records)


def test_cooldown_cpa_fallback_records_source_and_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When CPA hydrate temperature fails in cooldown, result records fallback source and warning."""
    from core.cooldown import compute_all_sections_cooldown, compute_shutdown_cooldown
    from core.hydrates import HydrateAnalysisResult

    proj = ProjectConfig(
        project_name="Cooldown CPA Fallback",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[
                ComponentSpec(name="methane", amount=90.0),
                ComponentSpec(name="water", amount=10.0),
            ],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=5_000_000.0,
            inlet_temperature_k=320.0,
            flow_value=5.0,
            flow_unit="kg/s",
        ),
        sections=[PipeSectionConfig(name="Flowline", length_m=500.0, od_m=0.21908, wall_thickness_m=0.00818, n_increments=5)],
    )
    hyd = HydrateAnalysisResult(
        available=True,
        hydrates_possible=True,
        worst_t_hyd_k=286.5,
        hydrate_margin_k=3.0,
    )

    def _boom_cpa(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("synthetic CPA hydrate failure")

    monkeypatch.setattr("core.cooldown._build_hydrate_cpa_fluid", _boom_cpa)
    monkeypatch.setattr("core.cooldown.logger.propagate", True)

    with caplog.at_level("WARNING", logger="core.cooldown"):
        summary = compute_all_sections_cooldown(proj, hydrate_analysis=hyd)
        cd = compute_shutdown_cooldown(proj, hydrate_analysis=hyd)

    assert summary.t_hyd_at_settle_k == pytest.approx(286.5, rel=1e-9)
    assert summary.t_hydrate_source == "hydrate analysis"
    assert summary.warnings and any("hydrate analysis" in w.lower() for w in summary.warnings)
    assert cd.t_hydrate_k == pytest.approx(286.5, rel=1e-9)
    assert cd.t_hydrate_source == "hydrate analysis"
    assert cd.warnings and any("hydrate analysis" in w.lower() for w in cd.warnings)
    assert any("synthetic CPA hydrate failure" in rec.message for rec in caplog.records)


def test_cooldown_cp_flash_failure_records_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When run_tp_flash raises for cooldown fluid Cp/density, result records default Cp warning."""
    from core.cooldown import compute_shutdown_cooldown

    proj = ProjectConfig(
        project_name="Cooldown Cp Fallback",
        fluid=FluidConfig(eos="PR", basis="mol%", components=[ComponentSpec(name="methane", amount=100.0)]),
        conditions=OperatingConditions(
            inlet_pressure_pa=5_000_000.0,
            inlet_temperature_k=320.0,
            flow_value=5.0,
            flow_unit="kg/s",
        ),
        sections=[PipeSectionConfig(name="Line-1", length_m=500.0, od_m=0.21908, wall_thickness_m=0.00818, n_increments=5)],
    )

    def _boom_flash(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("synthetic Cp flash error")

    monkeypatch.setattr("core.cooldown.run_tp_flash", _boom_flash)
    monkeypatch.setattr("core.cooldown.logger.propagate", True)

    with caplog.at_level("WARNING", logger="core.cooldown"):
        cd = compute_shutdown_cooldown(proj)

    assert cd.available
    assert cd.warnings and any("2100" in w or "cp" in w.lower() for w in cd.warnings)
    assert any("synthetic Cp flash error" in rec.message for rec in caplog.records)


def test_hydrate_cpa_exact_refinement_failure_records_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When governing-node exact hydrateFormationTemperature raises, fallback logs & warns clearly."""
    from core.fluids import get_jneqsim
    from core.hydrates import compute_hydrate_analysis

    proj = ProjectConfig(
        project_name="Hydrate Refinement Fallback",
        fluid=FluidConfig(
            eos="PR",
            basis="mol%",
            components=[
                ComponentSpec(name="methane", amount=90.0),
                ComponentSpec(name="water", amount=10.0),
            ],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=5_000_000.0,
            inlet_temperature_k=280.0,
            flow_value=5.0,
            flow_unit="kg/s",
        ),
        sections=[PipeSectionConfig(name="Line-1", length_m=500.0, od_m=0.21908, wall_thickness_m=0.00818, n_increments=5)],
    )

    real_jneqsim = get_jneqsim()
    real_ops_cls = real_jneqsim.thermodynamicoperations.ThermodynamicOperations

    class _OpsWrapper:
        def __init__(self, fluid: object) -> None:
            self._inner = real_ops_cls(fluid)

        def hydrateFormationTemperature(self) -> None:
            raise RuntimeError("synthetic CPA exact refinement failure")

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

    class _ThermoOpsNS:
        def __init__(self, inner: object) -> None:
            self._inner = inner

        def ThermodynamicOperations(self, fluid: object) -> _OpsWrapper:
            return _OpsWrapper(fluid)

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

    class _JNeqSimProxy:
        def __init__(self, inner: object) -> None:
            self._inner = inner
            self.thermodynamicoperations = _ThermoOpsNS(inner.thermodynamicoperations)

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

    import core.hydrates as hyd_mod

    monkeypatch.setattr("core.hydrates.get_jneqsim", lambda: _JNeqSimProxy(real_jneqsim))
    if hasattr(hyd_mod, "logger"):
        monkeypatch.setattr(hyd_mod.logger, "propagate", True)

    from core.pipeline import run_pipeline_simulation

    sim = run_pipeline_simulation(proj)
    assert sim.success
    with caplog.at_level("WARNING", logger="core.hydrates"):
        hyd = compute_hydrate_analysis(proj, sim_result=sim)

    assert hyd.available and hyd.hydrates_possible
    assert any("screening" in w.lower() or "exact" in w.lower() for w in hyd.warnings), (
        f"Expected warning about skipped CPA-exact refinement, got: {hyd.warnings}"
    )
    assert any("screening" in n.lower() for n in hyd.notes), (
        f"Expected note explaining screening value was used, got: {hyd.notes}"
    )
    assert any("synthetic CPA exact refinement failure" in rec.message for rec in caplog.records)


def test_cases_water_rate_flash_failure_records_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When worst-node aqueous mass flash fails in run_operating_cases, fallback logs & warns."""
    import core.cases as cases_mod
    from core.cases import run_operating_cases
    from core.results import OperatingCaseSpec

    proj = ProjectConfig(
        project_name="Cases Water Flash Fallback",
        fluid=FluidConfig(
            eos="PR",
            basis="mol%",
            components=[
                ComponentSpec(name="methane", amount=85.0),
                ComponentSpec(name="water", amount=15.0),
            ],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=5_000_000.0,
            inlet_temperature_k=290.0,
            flow_value=5.0,
            flow_unit="kg/s",
        ),
        sections=[PipeSectionConfig(name="Line-1", length_m=500.0, od_m=0.21908, wall_thickness_m=0.00818, n_increments=5)],
    )

    def _boom_tp(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("synthetic aq flash failure")

    monkeypatch.setattr("core.fluids.run_tp_flash", _boom_tp)
    if hasattr(cases_mod, "logger"):
        monkeypatch.setattr(cases_mod.logger, "propagate", True)

    with caplog.at_level("WARNING", logger="core.cases"):
        env = run_operating_cases(
            proj,
            cases=[
                OperatingCaseSpec(
                    name="Wet Case",
                    flow_value=5.0,
                    flow_unit="kg/s",
                    inlet_pressure_pa=5_000_000.0,
                    inlet_temperature_k=290.0,
                )
            ],
            max_workers=1,
        )

    assert env.rows and env.rows[0].success
    assert env.warnings and any("fallback" in w.lower() or "flash" in w.lower() for w in env.warnings)
    assert env.rows[0].warnings
    assert any("synthetic aq flash failure" in rec.message for rec in caplog.records)


def test_run_tp_flash_cached_does_not_cache_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Transient flash failures must not be stored in run_tp_flash_cached's lru_cache."""
    import core.fluids as fluids_mod

    cfg = FluidConfig(eos="PR", basis="mol%", components=[ComponentSpec(name="methane", amount=100.0)])
    fluid_json = cfg.model_dump_json()
    real_builder = fluids_mod.build_neqsim_fluid
    calls = {"n": 0}

    def _flaky_builder(fc: FluidConfig, t_k: float, p_pa: float) -> object:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient JVM blip")
        return real_builder(fc, t_k, p_pa)

    monkeypatch.setattr(fluids_mod, "build_neqsim_fluid", _flaky_builder)
    fluids_mod._run_tp_flash_cached_impl.cache_clear()

    first = fluids_mod.run_tp_flash_cached(fluid_json, 311.15, 4_200_000.0)
    assert first.success is False
    assert "transient JVM blip" in (first.error_message or "")

    second = fluids_mod.run_tp_flash_cached(fluid_json, 311.15, 4_200_000.0)
    assert second.success is True, "Expected second call to retry instead of returning cached failure"
    assert calls["n"] == 2

    third = fluids_mod.run_tp_flash_cached(fluid_json, 311.15, 4_200_000.0)
    assert third.success is True
    assert calls["n"] == 2, "Expected third call to hit cache after successful flash"


def test_compute_phase_envelope_cached_does_not_cache_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Transient phase-envelope failures must not be stored in compute_phase_envelope_cached's lru_cache."""
    import core.fluids as fluids_mod
    from core.results import PhaseEnvelopeResult

    cfg = FluidConfig(
        eos="PR",
        basis="mol%",
        components=[ComponentSpec(name="methane", amount=90.0), ComponentSpec(name="ethane", amount=10.0)],
    )
    fluid_json = cfg.model_dump_json()
    calls = {"n": 0}

    def _flaky_env(_fc: FluidConfig, _t_k: float, _p_pa: float) -> PhaseEnvelopeResult:
        calls["n"] += 1
        if calls["n"] == 1:
            return PhaseEnvelopeResult(available=False, error_message="transient envelope failure")
        return PhaseEnvelopeResult(
            available=True,
            segments=[{"label": "Dew", "temperatures_k": [200.0, 220.0], "pressures_pa": [1_000_000.0, 2_000_000.0]}],
        )

    monkeypatch.setattr(fluids_mod, "compute_phase_envelope", _flaky_env)
    fluids_mod._compute_phase_envelope_cached_impl.cache_clear()

    first = fluids_mod.compute_phase_envelope_cached(fluid_json, 305.0, 5_000_000.0)
    assert first.available is False

    second = fluids_mod.compute_phase_envelope_cached(fluid_json, 305.0, 5_000_000.0)
    assert second.available is True, "Expected second call to retry instead of returning cached failure"
    assert calls["n"] == 2

    third = fluids_mod.compute_phase_envelope_cached(fluid_json, 305.0, 5_000_000.0)
    assert third.available is True
    assert calls["n"] == 2, "Expected third call to hit cache after successful envelope"
