"""Properties workspace: Components, Thermodynamic Model + Advisor, Feed Composition + Flash."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app._logic import import_composition_text, pick_default_component
from app.chart_theme import get_chart_config
from app.charts import build_phase_envelope_figure
from app.widgets import append_run_log, prop_row, render_input_legend, section_header
from core.advisor import advise_models, check_eos_agreement
from core.fluids import (
    EOS_CATALOG,
    compute_phase_envelope_cached,
    compute_water_saturation_spec,
    get_characterized_pseudocomponents,
    normalize_components,
    run_tp_flash_cached,
)
from core.results import ComponentSpec, PlusFractionSpec, ProjectConfig, TbpCutSpec
from core.units import UnitPreferences, pressure_from_si, temperature_from_si
from core.hosted import one_at_a_time

compute_phase_envelope_cached = one_at_a_time(compute_phase_envelope_cached)
check_eos_agreement = one_at_a_time(check_eos_agreement)
advise_models = one_at_a_time(advise_models)


def render_fluid_tab(
    project: ProjectConfig,
    units: UnitPreferences,
    db_components: list[str],
    pal: dict[str, str],
    subview: str | None = None,
) -> None:
    """Render Properties view: Components, Thermodynamic Model, or Feed Composition."""
    rev = int(st.session_state.get("project_rev", 0))
    view = subview or "all"

    if view in ("components", "all"):
        _render_components_section(project, db_components, pal, rev)
    if view in ("characterization", "all"):
        _render_characterization_section(project, pal, rev)
    if view in ("thermo", "all"):
        _render_thermo_section(project, pal, rev)
    if view in ("feed", "all"):
        _render_feed_and_flash_section(project, units, pal, rev)

    render_input_legend(pal)


def _render_components_section(
    project: ProjectConfig,
    db_components: list[str],
    pal: dict[str, str],
    rev: int,
) -> None:
    fluid = project.fluid
    section_header("Component List & Fractions", right_text=f"{len(fluid.components)} defined | Basis: {fluid.basis}")

    basis_opts = ["mol%", "mass%", "flow"]
    new_basis = prop_row(
        "Composition Basis",
        lambda: st.selectbox(
            "Composition Basis",
            options=basis_opts,
            index=basis_opts.index(fluid.basis),
            key=f"comp_basis_sel_{rev}",
            label_visibility="collapsed",
        ),
        unit="basis",
        required=True,
        pal=pal,
    )
    if new_basis != fluid.basis:
        fluid.basis = new_basis  # type: ignore[assignment]
        st.session_state["project_rev"] = rev + 1
        st.session_state["result_dirty"] = True
        st.rerun()

    existing_names = {c.name for c in fluid.components}
    c_sel, c_add = st.columns([3.0, 1.0], vertical_alignment="center")
    default_comp = pick_default_component(db_components, existing_names)
    with c_sel:
        comp_to_add = prop_row(
            "Pure Component",
            lambda: st.selectbox(
                "Add Component",
                options=db_components,
                index=db_components.index(default_comp),
                key=f"fluid_add_sel_{rev}",
                label_visibility="collapsed",
            ),
            unit="NeqSim DB",
            pal=pal,
        )
    with c_add:
        if st.button("Add Component", type="primary", use_container_width=True, key=f"btn_add_comp_{rev}"):
            if comp_to_add not in existing_names:
                fluid.components.append(ComponentSpec(name=comp_to_add, amount=0.0))
                st.session_state["project_rev"] = rev + 1
                st.session_state["result_dirty"] = True
                append_run_log("Info", "I-030", f"Added component '{comp_to_add}'.")
                st.rerun()
            else:
                st.warning(f"Component '{comp_to_add}' is already in the list.")

    if not fluid.components:
        st.error("E-001 Fluid component list is empty. Add at least one component.")
    else:
        to_delete: int | None = None
        h1, h2, h3, h4 = st.columns([0.5, 2.5, 1.5, 0.9])
        h1.markdown("**#**")
        h2.markdown("**Component Name**")
        h3.markdown(f"**Amount ({fluid.basis})**")
        h4.markdown("**Action**")
        for idx, comp in enumerate(fluid.components):
            r1, r2, r3, r4 = st.columns([0.5, 2.5, 1.5, 0.9], vertical_alignment="center")
            r1.markdown(f"`{idx + 1}`")
            r2.markdown(f"**{comp.name}**")
            new_amt = r3.number_input(
                f"Amount {comp.name}",
                min_value=0.0,
                value=float(comp.amount),
                step=1.0,
                format="%.4f",
                label_visibility="collapsed",
                key=f"comp_tbl_amt_{rev}_{idx}_{comp.name}",
            )
            if abs(new_amt - comp.amount) > 1e-12:
                comp.amount = float(new_amt)
                st.session_state["result_dirty"] = True
            if r4.button("Remove", key=f"del_comp_{rev}_{idx}_{comp.name}", use_container_width=True):
                to_delete = idx
        if to_delete is not None:
            removed = fluid.components.pop(to_delete)
            st.session_state["project_rev"] = rev + 1
            st.session_state["result_dirty"] = True
            append_run_log("Info", "I-031", f"Removed component '{removed.name}'.")
            st.rerun()

    total_comp = sum(c.amount for c in fluid.components)
    active_cnt = sum(1 for c in fluid.components if c.amount > 0.0)
    st.markdown(
        f'<div class="wb-key-strip">'
        f'<div class="wb-key-item"><strong>Basis:</strong><span>{fluid.basis}</span></div>'
        f'<div class="wb-key-item"><strong>Total:</strong><span>{total_comp:.4f}</span></div>'
        f'<div class="wb-key-item"><strong>Active Components:</strong><span>{active_cnt}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    b1, b2, _ = st.columns([1.2, 1.0, 2.0])
    with b1:
        if fluid.basis in ("mol%", "mass%"):
            if st.button("Normalize to 100%", disabled=total_comp <= 0.0, use_container_width=True, key=f"comp_norm_{rev}"):
                fluid.components = normalize_components(fluid.components, 100.0)
                st.session_state["project_rev"] = rev + 1
                st.session_state["result_dirty"] = True
                append_run_log("Info", "I-038", "Normalized fluid composition to 100.00%.")
                st.rerun()
    with b2:
        if st.button("Clear All", disabled=len(fluid.components) == 0, use_container_width=True, key=f"comp_clear_{rev}"):
            fluid.components = []
            st.session_state["project_rev"] = rev + 1
            st.session_state["result_dirty"] = True
            append_run_log("Info", "I-032", "Cleared all fluid components for custom feed setup.")
            st.rerun()

    with st.expander("Paste from Excel / Clipboard or Import Gas Analysis CSV", expanded=False):
        st.caption(
            "Paste two columns (`name` and `amount`, tab/comma/space separated). "
            "Aliases like `C1`, `iC4`, `nC5`, `CO2`, `H2S`, `N2`, `H2O` are mapped automatically."
        )
        pasted = st.text_area(
            "Paste Composition",
            placeholder="methane\t75.0\nC2\t8.0\nC3\t5.0\nnC4\t3.0\nCO2\t4.0\nH2O\t5.0",
            height=120,
            key=f"comp_paste_txt_{rev}",
        )
        up_csv = st.file_uploader("Or upload CSV analysis", type=["csv", "txt"], key=f"comp_csv_up_{rev}")
        raw_import = pasted
        if up_csv is not None:
            raw_import = up_csv.getvalue().decode("utf-8-sig")

        pi1, pi2 = st.columns([1.2, 1.0])
        replace_mode = pi1.checkbox("Replace existing components", value=True, key=f"comp_imp_rep_{rev}")
        if pi2.button("Parse & Apply Analysis", type="primary", use_container_width=True, key=f"comp_imp_go_{rev}"):
            updated_specs, alias_hits, unmatched, parsed_specs = import_composition_text(
                raw_import, db_components, fluid.components, replace_mode=replace_mode
            )
            if alias_hits:
                st.info("Mapped aliases: " + ", ".join(f"{k} -> {v}" for k, v in alias_hits.items()))
            if unmatched:
                st.warning("Unmatched entries (skipped): " + ", ".join(unmatched))
            if not parsed_specs:
                st.error("No valid NeqSim components matched in the pasted/uploaded data.")
            else:
                fluid.components = updated_specs
                st.session_state["project_rev"] = rev + 1
                st.session_state["result_dirty"] = True
                append_run_log("Info", "I-039", f"Imported {len(parsed_specs)} components from pasted/CSV analysis.")
                st.rerun()


def _render_characterization_section(project: ProjectConfig, pal: dict[str, str], rev: int) -> None:
    """Heavy-end TBP cuts and C7+/C10+ plus-fraction characterization via NeqSim."""
    fluid = project.fluid
    char = fluid.characterization
    cond = project.conditions

    section_header("TBP Cuts (Oil / Condensate Fractions)", right_text=f"{len(char.tbp_cuts)} cuts | Basis: {fluid.basis}")
    ca1, ca2 = st.columns([1.2, 2.2])
    if ca1.button("Add TBP Cut", type="primary", use_container_width=True, key=f"tbp_add_{rev}"):
        idx_cut = len(char.tbp_cuts) + 1
        char.tbp_cuts.append(
            TbpCutSpec(
                name=f"C{6 + idx_cut}",
                amount=2.0,
                molar_mass_kg_mol=0.100 + 0.014 * (idx_cut - 1),
                specific_gravity=round(0.73 + 0.012 * (idx_cut - 1), 3),
            )
        )
        st.session_state["project_rev"] = rev + 1
        st.session_state["result_dirty"] = True
        st.rerun()
    with ca2:
        st.caption("Uses NeqSim `addTBPfraction` / `addTBPfraction_Mw_Sg_Tb` to estimate critical properties (Tc, Pc, omega).")

    if char.tbp_cuts:
        to_del: int | None = None
        for idx, cut in enumerate(char.tbp_cuts):
            with st.expander(
                f"Cut #{idx + 1}: {cut.name} (Amount={cut.amount:.3f} {fluid.basis}, MW={cut.molar_mass_kg_mol * 1000:.1f} kg/kmol, SG={cut.specific_gravity:.3f})",
                expanded=True,
            ):
                c1, c2, c3, c4 = st.columns([1.0, 1.0, 1.0, 0.7])
                n_nm = c1.text_input("Cut Name", value=cut.name, key=f"tbp_n_{rev}_{idx}")
                if n_nm != cut.name:
                    cut.name = n_nm.strip() or cut.name
                    st.session_state["result_dirty"] = True
                n_amt = c2.number_input(f"Amount ({fluid.basis})", min_value=0.0, value=float(cut.amount), step=0.5, format="%.4f", key=f"tbp_a_{rev}_{idx}")
                if abs(n_amt - cut.amount) > 1e-10:
                    cut.amount = float(n_amt)
                    st.session_state["result_dirty"] = True
                n_mw = c3.number_input("MW (kg/kmol)", min_value=20.0, max_value=1500.0, value=float(round(cut.molar_mass_kg_mol * 1000.0, 2)), step=5.0, key=f"tbp_mw_{rev}_{idx}")
                if abs(n_mw / 1000.0 - cut.molar_mass_kg_mol) > 1e-7:
                    cut.molar_mass_kg_mol = float(n_mw) / 1000.0
                    st.session_state["result_dirty"] = True
                if c4.button("Delete", key=f"tbp_del_{rev}_{idx}", use_container_width=True):
                    to_del = idx
                c5, c6, _ = st.columns([1.0, 1.0, 1.7])
                n_sg = c5.number_input("Specific Gravity (water=1)", min_value=0.45, max_value=1.25, value=float(cut.specific_gravity), step=0.01, format="%.4f", key=f"tbp_sg_{rev}_{idx}")
                if abs(n_sg - cut.specific_gravity) > 1e-7:
                    cut.specific_gravity = float(n_sg)
                    st.session_state["result_dirty"] = True
                tb_init = float(cut.boiling_point_k - 273.15) if cut.boiling_point_k is not None else 0.0
                tb_c = c6.number_input("Normal Tb (C, 0=auto)", min_value=0.0, max_value=800.0, value=tb_init, step=5.0, key=f"tbp_tb_{rev}_{idx}")
                new_tb_k = (float(tb_c) + 273.15) if tb_c > 0.0 else None
                if new_tb_k != cut.boiling_point_k:
                    cut.boiling_point_k = new_tb_k
                    st.session_state["result_dirty"] = True
        if to_del is not None:
            char.tbp_cuts.pop(to_del)
            st.session_state["project_rev"] = rev + 1
            st.session_state["result_dirty"] = True
            st.rerun()

    section_header("Plus Fraction (C7+ / C10+ Splitting)", right_text="NeqSim characterisePlusFraction()")
    has_plus = char.plus_fraction is not None
    use_plus = st.checkbox("Include residual Plus fraction", value=has_plus, key=f"plus_enable_{rev}")
    if use_plus and char.plus_fraction is None:
        char.plus_fraction = PlusFractionSpec(name="C10+", amount=2.0, molar_mass_kg_mol=0.220, specific_gravity=0.840)
        st.session_state["project_rev"] = rev + 1
        st.session_state["result_dirty"] = True
        st.rerun()
    elif not use_plus and char.plus_fraction is not None:
        char.plus_fraction = None
        st.session_state["project_rev"] = rev + 1
        st.session_state["result_dirty"] = True
        st.rerun()

    if char.plus_fraction is not None:
        pf = char.plus_fraction
        p_nm = prop_row("Plus Fraction Name", lambda: st.text_input("Plus Name", value=pf.name, key=f"pf_n_{rev}", label_visibility="collapsed"), unit="label", pal=pal)
        if p_nm != pf.name:
            pf.name = p_nm.strip() or pf.name
            st.session_state["result_dirty"] = True
        p_am = prop_row("Amount", lambda: st.number_input("Plus Amt", min_value=0.0, value=float(pf.amount), step=0.5, format="%.4f", key=f"pf_a_{rev}", label_visibility="collapsed"), unit=fluid.basis, pal=pal)
        if abs(p_am - pf.amount) > 1e-9:
            pf.amount = float(p_am)
            st.session_state["result_dirty"] = True
        p_mw = prop_row("Molar Mass", lambda: st.number_input("Plus MW", min_value=50.0, max_value=2000.0, value=float(round(pf.molar_mass_kg_mol * 1000.0, 2)), step=10.0, key=f"pf_mw_{rev}", label_visibility="collapsed"), unit="kg/kmol", pal=pal)
        if abs(p_mw / 1000.0 - pf.molar_mass_kg_mol) > 1e-7:
            pf.molar_mass_kg_mol = float(p_mw) / 1000.0
            st.session_state["result_dirty"] = True
        p_sg = prop_row("Specific Gravity", lambda: st.number_input("Plus SG", min_value=0.50, max_value=1.30, value=float(pf.specific_gravity), step=0.01, format="%.4f", key=f"pf_sg_{rev}", label_visibility="collapsed"), unit="water=1", pal=pal)
        if abs(p_sg - pf.specific_gravity) > 1e-7:
            pf.specific_gravity = float(p_sg)
            st.session_state["result_dirty"] = True

    section_header("Generated Pseudo-Components", right_text="NeqSim Critical Properties")
    try:
        pc_rows = get_characterized_pseudocomponents(fluid, cond.inlet_temperature_k, cond.inlet_pressure_pa)
        if pc_rows:
            df_pc = pd.DataFrame(
                [
                    {
                        "Pseudo-Component": r["name"],
                        "Mol %": r["mol_pct"],
                        "MW (kg/kmol)": r["mw_kg_kmol"],
                        "Tc (C)": round(float(r["tc_k"]) - 273.15, 1),
                        "Pc (bar)": r["pc_bar"],
                        "Acentric Factor (w)": r["omega"],
                    }
                    for r in pc_rows
                ]
            )
            st.dataframe(df_pc, use_container_width=True, hide_index=True)
        else:
            st.info("Add TBP cuts or enable a Plus fraction alongside base components to inspect generated pseudo-components.")
    except Exception as exc:
        st.warning(f"Could not generate pseudo-component preview: {exc}")


def _render_thermo_section(project: ProjectConfig, pal: dict[str, str], rev: int) -> None:
    fluid = project.fluid
    cond = project.conditions

    section_header("Thermodynamic Property Package", right_text=f"Active: {fluid.eos}")
    eos_keys = list(EOS_CATALOG.keys())
    current_idx = eos_keys.index(fluid.eos) if fluid.eos in eos_keys else 0

    selected_eos = prop_row(
        "Equation of State",
        lambda: st.selectbox(
            "Equation of State",
            options=eos_keys,
            index=current_idx,
            format_func=lambda k: EOS_CATALOG[k].label,
            key=f"fluid_eos_sel_{rev}",
            label_visibility="collapsed",
        ),
        unit="NeqSim EoS",
        required=True,
        pal=pal,
    )
    if selected_eos != fluid.eos:
        fluid.eos = selected_eos
        st.session_state["project_rev"] = rev + 1
        st.session_state["result_dirty"] = True
        append_run_log("Info", "I-035", f"Changed Equation of State to {selected_eos}.")
        st.rerun()

    prop_row(
        "Mixing Rule",
        lambda: st.markdown(f"`{EOS_CATALOG[fluid.eos].mixing_rule}`"),
        unit="auto",
        value_kind="calc",
        pal=pal,
    )
    st.caption(f"Scope note: {EOS_CATALOG[fluid.eos].hint}")

    section_header("Model Advisor & Cross-EoS Agreement", right_text="Rule-based screening (core/advisor.py)")
    adv = advise_models(
        components=fluid.components,
        temperature_k=cond.inlet_temperature_k,
        pressure_pa=cond.inlet_pressure_pa,
        sections=project.sections,
        fluid_basis=fluid.basis,
        current_eos=fluid.eos,
    )
    if adv.classifications:
        cls_df = pd.DataFrame(
            [{"Component": k, "Chemical Class": v.replace("_", " ")} for k, v in adv.classifications.items()]
        )
        st.dataframe(cls_df, use_container_width=True, hide_index=True, height=min(220, 38 + 28 * len(cls_df)))

    for rec in adv.recommendations:
        rc1, rc2 = st.columns([3.4, 0.9], vertical_alignment="center")
        rc1.markdown(f"**#{rec.rank} {rec.eos}** (`{rec.confidence}` confidence) — {rec.reason}")
        if rc2.button(
            f"Apply {rec.eos}",
            key=f"adv_apply_{rev}_{rec.rank}_{rec.eos}",
            use_container_width=True,
            disabled=(fluid.eos == rec.eos),
        ):
            fluid.eos = rec.eos
            st.session_state["project_rev"] = rev + 1
            st.session_state["result_dirty"] = True
            append_run_log("Info", "I-036", f"Applied Advisor recommendation: {rec.eos}.")
            st.rerun()

    for drop_msg in adv.dropped_eos_reasons:
        st.info(drop_msg)
    for w_msg in adv.warnings:
        st.warning(w_msg)
    if adv.pipe_model_advice:
        st.caption(f"Hydraulic correlation note: {adv.pipe_model_advice}")
    for pw in adv.pipe_warnings:
        st.warning(pw)

    if st.button("Run EoS Agreement Check (Top Candidates)", key=f"btn_eos_agree_{rev}"):
        cand_list = [r.eos for r in adv.recommendations]
        if fluid.eos not in cand_list:
            cand_list.append(fluid.eos)
        with st.spinner("Comparing inlet flash across candidate EoS..."):
            agr = check_eos_agreement(
                fluid.components,
                cand_list,
                cond.inlet_temperature_k,
                cond.inlet_pressure_pa,
                basis=fluid.basis,
            )
        st.session_state["last_eos_agreement"] = agr

    agr = st.session_state.get("last_eos_agreement")
    if agr is not None and agr.rows:
        for aw in agr.warnings:
            st.warning(aw)
        df_agr = pd.DataFrame(
            [
                {
                    "EoS": r.eos,
                    "Phases": str(r.n_phases) if r.success else "ERR",
                    "Gas Mol": round(r.gas_mol_frac, 4),
                    "Liq Mol": round(r.liq_mol_frac, 4),
                    "Density (kg/m3)": round(r.density_kg_m3, 2),
                    "Viscosity (mPa.s)": round(r.viscosity_pa_s * 1000.0, 4),
                }
                for r in agr.rows
            ]
        )
        st.dataframe(
            df_agr,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Gas Mol": st.column_config.NumberColumn("Gas Mol", format="%.4f"),
                "Liq Mol": st.column_config.NumberColumn("Liq Mol", format="%.4f"),
                "Density (kg/m3)": st.column_config.NumberColumn("Density (kg/m3)", format="%.2f"),
                "Viscosity (mPa.s)": st.column_config.NumberColumn("Viscosity (mPa.s)", format="%.4f"),
            },
        )
        st.caption(f"Density spread: {agr.density_spread_pct:.2f}% | Viscosity spread: {agr.viscosity_spread_pct:.2f}%")


def _render_feed_and_flash_section(
    project: ProjectConfig,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    fluid = project.fluid
    cond = project.conditions
    p_u = units.pressure
    t_u = units.temperature

    col_left, col_right = st.columns([1.05, 1.15], gap="medium")

    with col_left:
        section_header("Feed Composition Specification", right_text=f"Basis: {fluid.basis}")
        basis_opts = ["mol%", "mass%", "flow"]
        new_basis = prop_row(
            "Composition Basis",
            lambda: st.selectbox(
                "Basis",
                options=basis_opts,
                index=basis_opts.index(fluid.basis),
                key=f"fluid_basis_sel_{rev}",
                label_visibility="collapsed",
            ),
            unit="basis",
            required=True,
            pal=pal,
        )
        if new_basis != fluid.basis:
            fluid.basis = new_basis  # type: ignore[assignment]
            st.session_state["project_rev"] = rev + 1
            st.session_state["result_dirty"] = True
            st.rerun()

        if not fluid.components:
            st.error("E-001 No components defined. Add components in Properties -> Components.")
        else:
            for idx, comp in enumerate(fluid.components):
                err_comp = ""
                val = prop_row(
                    comp.name,
                    lambda idx=idx, comp=comp: st.number_input(
                        comp.name,
                        min_value=0.0,
                        value=float(comp.amount),
                        step=1.0,
                        format="%.4f",
                        label_visibility="collapsed",
                        key=f"comp_amt_{rev}_{idx}_{comp.name}",
                    ),
                    unit=fluid.basis,
                    required=True,
                    error=err_comp,
                    pal=pal,
                )
                if abs(val - comp.amount) > 1e-12:
                    comp.amount = float(val)
                    st.session_state["result_dirty"] = True

        total = (
            sum(c.amount for c in fluid.components)
            + sum(c.amount for c in fluid.characterization.tbp_cuts)
            + (float(fluid.characterization.plus_fraction.amount) if fluid.characterization.plus_fraction else 0.0)
        )
        sum_err = ""
        if total <= 0.0:
            sum_err = "Total composition must be greater than 0."
        elif fluid.basis in ("mol%", "mass%") and abs(total - 100.0) > 1.0:
            sum_err = f"Sum is {total:.2f}% (expected 100.00%). Click Normalize or solver will auto-normalize."

        prop_row(
            "Composition Total",
            lambda: st.markdown(f"`{total:.4f}`"),
            unit=fluid.basis,
            value_kind="calc",
            error=sum_err,
            pal=pal,
        )
        if fluid.basis in ("mol%", "mass%"):
            if st.button("Normalize to 100%", disabled=total <= 0, key=f"btn_norm_{rev}"):
                fluid.components = normalize_components(fluid.components, 100.0)
                st.session_state["project_rev"] = rev + 1
                st.session_state["result_dirty"] = True
                append_run_log("Info", "I-038", "Normalized feed composition to 100.00%.")
                st.rerun()

        section_header("Water Content & Aqueous Salinity", right_text="NeqSim saturateWithWater() + NaCl")
        w_modes = ["components", "saturate", "bbl_per_mmscf", "water_cut_pct", "mg_per_sm3", "lb_per_mmscf"]
        w_labels = {
            "components": "Manual 'water' component",
            "saturate": "Saturate at inlet (T, P)",
            "bbl_per_mmscf": "Water ratio (bbl / MMscf gas)",
            "water_cut_pct": "Liquid water cut (%)",
            "mg_per_sm3": "Dehydrated gas water content (mg / Sm3)",
            "lb_per_mmscf": "Dehydrated gas water content (lb / MMscf)",
        }
        sel_wmode = prop_row(
            "Water Spec Mode",
            lambda: st.selectbox(
                "Water Spec Mode",
                options=w_modes,
                index=w_modes.index(fluid.water_spec_mode) if fluid.water_spec_mode in w_modes else 0,
                format_func=lambda k: w_labels[k],
                key=f"fluid_wmode_{rev}",
                label_visibility="collapsed",
            ),
            unit="mode",
            pal=pal,
        )
        if sel_wmode != fluid.water_spec_mode:
            fluid.water_spec_mode = sel_wmode  # type: ignore[assignment]
            st.session_state["project_rev"] = rev + 1
            st.session_state["result_dirty"] = True
            st.rerun()

        if fluid.water_spec_mode in ("bbl_per_mmscf", "water_cut_pct", "mg_per_sm3", "lb_per_mmscf"):
            u_map = {
                "bbl_per_mmscf": ("bbl/MMscf", 1000.0),
                "water_cut_pct": ("%", 99.9),
                "mg_per_sm3": ("mg/Sm3", 10000.0),
                "lb_per_mmscf": ("lb/MMscf", 1000.0),
            }
            w_unit, w_max = u_map[fluid.water_spec_mode]
            new_wval = prop_row(
                "Water Value",
                lambda: st.number_input(
                    "Water Val",
                    min_value=0.0,
                    max_value=w_max,
                    value=float(min(w_max, fluid.water_spec_value)),
                    step=1.0,
                    format="%.3f",
                    key=f"fluid_wval_{rev}",
                    label_visibility="collapsed",
                ),
                unit=w_unit,
                pal=pal,
            )
            if abs(new_wval - fluid.water_spec_value) > 1e-9:
                fluid.water_spec_value = float(new_wval)
                st.session_state["result_dirty"] = True

        if st.button("Saturate Feed with Water at Inlet (T, P)", disabled=total <= 0, key=f"btn_sat_w_{rev}"):
            try:
                updated_f = compute_water_saturation_spec(fluid, cond.inlet_temperature_k, cond.inlet_pressure_pa)
                project.fluid = updated_f
                st.session_state["project_rev"] = rev + 1
                st.session_state["result_dirty"] = True
                append_run_log("Info", "I-039", "Saturated fluid with water at inlet T, P via NeqSim saturateWithWater().")
                st.rerun()
            except Exception as exc:
                st.error(f"Water saturation failed: {exc}")

        new_sal = prop_row(
            "Aqueous Salinity (NaCl)",
            lambda: st.number_input(
                "Salinity",
                min_value=0.0,
                max_value=26.0,
                value=float(fluid.salinity_wt_pct),
                step=0.5,
                format="%.2f",
                key=f"fluid_sal_{rev}",
                label_visibility="collapsed",
            ),
            unit="wt% NaCl",
            help_text="Used by CPA hydrate depression and CO2 corrosion screening.",
            pal=pal,
        )
        if abs(new_sal - fluid.salinity_wt_pct) > 1e-9:
            fluid.salinity_wt_pct = float(new_sal)
            st.session_state["result_dirty"] = True

    with col_right:
        t_disp_u = f"deg{t_u}" if t_u in ("C", "F") else t_u
        section_header(
            "Inlet TP Flash & Phase Envelope",
            right_text=f"{pressure_from_si(cond.inlet_pressure_pa, p_u):.2f} {p_u}, "
            f"{temperature_from_si(cond.inlet_temperature_k, t_u):.2f} {t_disp_u}",
        )
        if st.button(
            f"Edit Pressure & Temp (currently {pressure_from_si(cond.inlet_pressure_pa, p_u):.1f} {p_u}, "
            f"{temperature_from_si(cond.inlet_temperature_k, t_u):.1f} {t_disp_u})",
            key=f"btn_edit_pt_{rev}",
        ):
            st.session_state["active_nav"] = "pipe_conditions"
            st.rerun()
        fb1, fb2 = st.columns([1.4, 1.0])
        with fb1:
            flash_btn = st.button("Run Flash & Envelope", type="primary", use_container_width=True, key=f"btn_flash_{rev}")
        with fb2:
            log_p_env = st.checkbox("Log pressure axis", value=False, key=f"env_log_p_{rev}")

        fluid_json = fluid.model_dump_json()
        flash_sig = (
            fluid_json,
            round(cond.inlet_temperature_k, 4),
            round(cond.inlet_pressure_pa, 2),
        )
        if flash_btn or st.session_state.get("last_flash_sig") != flash_sig:
            with st.spinner("Running TP flash..."):
                flash_res = run_tp_flash_cached(fluid_json, round(cond.inlet_temperature_k, 4), round(cond.inlet_pressure_pa, 2))
                st.session_state["last_flash_res"] = flash_res
                st.session_state["last_flash_sig"] = flash_sig
        if flash_btn or st.session_state.get("last_env_sig") != flash_sig:
            with st.spinner("Tracing PT phase envelope..."):
                st.session_state["last_env_res"] = compute_phase_envelope_cached(
                    fluid_json, round(cond.inlet_temperature_k, 4), round(cond.inlet_pressure_pa, 2)
                )
                st.session_state["last_env_sig"] = flash_sig

        flash_res = st.session_state.get("last_flash_res")
        if flash_res is None:
            st.info("Define components and run TP flash.")
        elif not flash_res.success:
            st.error(f"Flash failed: {flash_res.error_message}")
        else:
            st.markdown(
                f'<div class="wb-key-strip">'
                f'<div class="wb-key-item"><strong>Phases:</strong><span>{flash_res.n_phases}</span></div>'
                f'<div class="wb-key-item"><strong>Mix Density:</strong><span>{flash_res.mixture_density_kg_m3:.2f} kg/m3</span></div>'
                f'<div class="wb-key-item"><strong>Molar Mass:</strong><span>{flash_res.molar_mass_kg_mol * 1000.0:.2f} kg/kmol</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            phase_rows = [
                {
                    "Phase": ph.phase_name.title(),
                    "Mol Frac": round(ph.mole_fraction, 4),
                    "Mass Frac": round(ph.mass_fraction, 4) if ph.mass_fraction is not None else None,
                    "Density (kg/m3)": round(ph.density_kg_m3, 2),
                    "Viscosity (mPa.s)": round(ph.viscosity_pa_s * 1000.0, 4),
                    "MW (kg/kmol)": round(ph.molar_mass_kg_mol * 1000.0, 2),
                }
                for ph in flash_res.phases
            ]
            st.dataframe(
                pd.DataFrame(phase_rows),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Mol Frac": st.column_config.NumberColumn("Mol Frac", format="%.4f"),
                    "Mass Frac": st.column_config.NumberColumn("Mass Frac", format="%.4f"),
                    "Density (kg/m3)": st.column_config.NumberColumn("Density (kg/m3)", format="%.2f"),
                    "Viscosity (mPa.s)": st.column_config.NumberColumn("Viscosity (mPa.s)", format="%.4f"),
                    "MW (kg/kmol)": st.column_config.NumberColumn("MW (kg/kmol)", format="%.2f"),
                },
            )
            if flash_res.interfacial_tension_n_m:
                ift_str = " | ".join(f"{k}: {v * 1000.0:.2f} mN/m" for k, v in flash_res.interfacial_tension_n_m.items())
                st.caption(f"Interfacial tension: {ift_str}")

            env_res = st.session_state.get("last_env_res")
            if env_res and env_res.available:
                fig_env = build_phase_envelope_figure(
                    env_res,
                    cond.inlet_temperature_k,
                    cond.inlet_pressure_pa,
                    units,
                    pal,
                    log_pressure=log_p_env,
                )
                st.plotly_chart(fig_env, use_container_width=True, key="chart_fluid_envelope", config=get_chart_config("phase_envelope"))
                if env_res.note:
                    st.caption(env_res.note)
            elif env_res and env_res.error_message:
                st.info(f"Phase envelope unavailable: {env_res.error_message}")
