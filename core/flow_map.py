"""Beggs-Brill (1973) multiphase flow-pattern map coordinates, transition curves, and proximity check."""

from __future__ import annotations

import math

from pydantic import BaseModel, Field

from core.results import SimulationResult
from core.units import G_ACCEL

GRAVITY_M_S2 = G_ACCEL


def beggs_brill_l1(lam: float) -> float:
    return 316.0 * (lam**0.302)


def beggs_brill_l2(lam: float) -> float:
    return 0.0009252 * (lam**-2.4684)


def beggs_brill_l3(lam: float) -> float:
    return 0.10 * (lam**-1.4516)


def beggs_brill_l4(lam: float) -> float:
    return 0.50 * (lam**-6.738)


def classify_beggs_brill_point(lambda_l: float, froude: float) -> str:
    """Classify (lambda_L, N_FR) using standard Beggs & Brill (1973) boundaries."""
    if lambda_l <= 1e-9:
        return "single-phase gas"
    if lambda_l >= 1.0 - 1e-9:
        return "single-phase liquid"

    l1 = beggs_brill_l1(lambda_l)
    l2 = beggs_brill_l2(lambda_l)
    l3 = beggs_brill_l3(lambda_l)
    l4 = beggs_brill_l4(lambda_l)

    if (lambda_l < 0.01 and froude < l1) or (lambda_l >= 0.01 and froude < l2):
        return "SEGREGATED"
    if lambda_l >= 0.01 and l2 <= froude <= l3:
        return "TRANSITION"
    if (0.01 <= lambda_l < 0.4 and l3 < froude <= l1) or (lambda_l >= 0.4 and l3 < froude <= l4):
        return "INTERMITTENT"
    if (lambda_l < 0.4 and froude >= l1) or (lambda_l >= 0.4 and froude > l4):
        return "DISTRIBUTED"
    return "unknown"


def compute_flow_map_boundaries(n_pts: int = 80) -> dict[str, tuple[list[float], list[float]]]:
    """Return log-spaced (lambda_L, Froude) polylines for Beggs-Brill boundaries L1..L4."""

    def _logspace(a: float, b: float, count: int) -> list[float]:
        la, lb = math.log10(a), math.log10(b)
        return [10.0 ** (la + (lb - la) * i / max(count - 1, 1)) for i in range(count)]

    l1_x = _logspace(1e-4, 0.4, n_pts)
    l2_x = _logspace(0.01, 0.99, n_pts)
    l3_x = _logspace(0.01, 0.99, n_pts)
    l4_x = _logspace(0.4, 0.99, max(n_pts // 2, 20))

    return {
        "L1": (l1_x, [beggs_brill_l1(x) for x in l1_x]),
        "L2": (l2_x, [beggs_brill_l2(x) for x in l2_x]),
        "L3": (l3_x, [beggs_brill_l3(x) for x in l3_x]),
        "L4": (l4_x, [beggs_brill_l4(x) for x in l4_x]),
    }


class FlowMapSectionPoint(BaseModel):
    """Representative Beggs-Brill coordinates and nearest transition distance for one pipe section."""

    section_index: int
    section_name: str
    lambda_l: float
    plot_lambda_l: float
    froude: float
    plot_froude: float
    neqsim_regime: str
    map_regime: str
    nearest_boundary: str | None = None
    froude_ratio_to_boundary: float | None = None
    is_single_phase: bool = False


class FlowMapAnalysis(BaseModel):
    """Flow-pattern map coordinates for all pipe sections."""

    points: list[FlowMapSectionPoint] = Field(default_factory=list)
    pipe_model: str = ""
    warnings: list[str] = Field(default_factory=list)
    computed_outside_neqsim: bool = True


def extract_section_flow_map_points(result: SimulationResult) -> FlowMapAnalysis:
    """Compute section-mean (lambda_L, N_FR) coordinates and distance to Beggs-Brill boundaries."""
    points: list[FlowMapSectionPoint] = []
    warnings: list[str] = []

    if result.pipe_model != "PipeBeggsAndBrills":
        warnings.append(
            f"Map boundaries follow Beggs & Brill (1973); main run used {result.pipe_model}."
        )

    for sec in result.sections:
        if sec.length_m <= 0.0:
            continue  # Skip zero-length fitting nodes
        sec_nodes = [n for n in result.nodes if n.section_index == sec.index]
        if not sec_nodes:
            continue
        v_mix_mean = sum(n.v_mix_m_s for n in sec_nodes) / len(sec_nodes)
        v_sl_mean = sum(n.v_sl_m_s for n in sec_nodes) / len(sec_nodes)

        lam = max(0.0, min(1.0, v_sl_mean / v_mix_mean)) if v_mix_mean > 1e-9 else 0.0
        fr = (v_mix_mean**2) / (GRAVITY_M_S2 * max(sec.diameter_m, 1e-6))

        is_sp = lam <= 1e-6 or lam >= 1.0 - 1e-6
        plot_lam = min(0.98, max(1.5e-4, lam))
        plot_fr = max(1e-3, fr)

        map_reg = classify_beggs_brill_point(lam, fr)
        nearest_name: str | None = None
        nearest_ratio: float | None = None

        if not is_sp and fr > 0:
            candidates: list[tuple[str, float]] = []
            if lam < 0.4:
                candidates.append(("L1", beggs_brill_l1(lam)))
            if lam >= 0.01:
                candidates.append(("L2", beggs_brill_l2(lam)))
                candidates.append(("L3", beggs_brill_l3(lam)))
            if lam >= 0.4:
                candidates.append(("L4", beggs_brill_l4(lam)))

            best_log_dist = float("inf")
            for bname, bval in candidates:
                if bval > 0:
                    ld = abs(math.log10(fr / bval))
                    if ld < best_log_dist:
                        best_log_dist = ld
                        nearest_name = bname
                        nearest_ratio = fr / bval

            if nearest_ratio is not None and (0.75 <= nearest_ratio <= 1.33):
                warnings.append(
                    f"Section '{sec.name}' operates close to Beggs-Brill transition {nearest_name} "
                    f"(N_FR / {nearest_name} = {nearest_ratio:.2f})."
                )

        points.append(
            FlowMapSectionPoint(
                section_index=sec.index,
                section_name=sec.name,
                lambda_l=lam,
                plot_lambda_l=plot_lam,
                froude=fr,
                plot_froude=plot_fr,
                neqsim_regime=sec.dominant_regime,
                map_regime=map_reg,
                nearest_boundary=nearest_name,
                froude_ratio_to_boundary=nearest_ratio,
                is_single_phase=is_sp,
            )
        )

    return FlowMapAnalysis(
        points=points,
        pipe_model=result.pipe_model,
        warnings=warnings,
        computed_outside_neqsim=True,
    )
