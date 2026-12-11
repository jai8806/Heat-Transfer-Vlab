"""
Virtual Lab Experiment tab (Experiments 8 & 9, RVCE Heat Transfer Lab Manual,
plus a virtual cross flow bench).

The interactive bench component (components/hx_bench/index.html) draws one of
two rigs, chosen by its ``rig`` argument:

* ``concentric``: replica of the parallel/counter flow tube-in-tube rig.
* ``cross``: an air-water finned-tube radiator in a duct (single pass, both
  fluids unmixed), so the third arrangement can be run hands-on.

On either bench It plays the role of the hardware:
students operate it, wait for steady state, and copy readings off the
temperature indicator, rotameter and anemometer into a lab notebook. Recorded
trials are sent back here and worked through a calculation sheet (sections A
to I): heat_exchanger.calc_lab_rig_analysis for the concentric rig, and
analyse_cross_trial (epsilon-NTU with P/R and the LMTD correction factor F) for
the cross flow rig.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import heat_exchanger as hx

_BENCH = components.declare_component(
    "hx_bench", path=str(Path(__file__).parent / "components" / "hx_bench")
)

D_I, D_O, LENGTH = 0.0127, 0.0250, 1.000          # rig geometry [m] (wall chart / manual)
A_S = np.pi * D_I * LENGTH                         # inside surface area [m^2]
ARR_LABEL = {"parallel": "Parallel flow (Exp 8)", "counter": "Counter flow (Exp 9)"}


# ------------------------------------------------------------------------------
# Calculation sheet
# ------------------------------------------------------------------------------

def analyse_trial(tr: Dict[str, Any]) -> Dict[str, Any]:
    """Work one recorded trial through the lab manual procedure."""
    Tmh = (tr["Thi"] + tr["Tho"]) / 2.0
    Tmc = (tr["Tci"] + tr["Tco"]) / 2.0
    ph, pc = hx.water_properties(Tmh), hx.water_properties(Tmc)
    mh = ph["rho"] * tr["Vh"] / 60000.0             # LPM -> m^3/s -> kg/s
    mc = pc["rho"] * tr["Vc"] / 60000.0
    out: Dict[str, Any] = {"trial": tr, "ph": ph, "pc": pc, "mh": mh, "mc": mc, "error": None, "res": None}
    try:
        out["res"] = hx.calc_lab_rig_analysis(
            Th_in=tr["Thi"], Th_out=tr["Tho"], Tc_in=tr["Tci"], Tc_out=tr["Tco"],
            mh=mh, mc=mc, arrangement=tr["arrangement"],
            d_inner=D_I, d_outer=D_O, length=LENGTH,
            rho_h=ph["rho"], mu_h=ph["mu"], pr_h=ph["Pr"], cp_h=ph["cp"], k_h=ph["k"],
            rho_c=pc["rho"], mu_c=pc["mu"], pr_c=pc["Pr"], cp_c=pc["cp"], k_c=pc["k"],
        )
    except (ValueError, ZeroDivisionError) as exc:
        out["error"] = str(exc)
    return out


def _sheet_markdown(a: Dict[str, Any], n: int) -> str:
    tr, r, ph, pc = a["trial"], a["res"], a["ph"], a["pc"]
    par = tr["arrangement"] == "parallel"
    th_i = tr["Thi"] - tr["Tci"] if par else tr["Thi"] - tr["Tco"]
    th_o = tr["Tho"] - tr["Tco"] if par else tr["Tho"] - tr["Tci"]
    Ai = np.pi * D_I ** 2 / 4
    Ao = np.pi * (D_O ** 2 - D_I ** 2) / 4
    vi = a["mh"] / (ph["rho"] * Ai)
    vo = a["mc"] / (pc["rho"] * Ao)
    corr_i = ("Nuᵢ = 0.023 Re⁰·⁸ Pr⁰·³ (turbulent, hot fluid cooled)" if r.flow_regime_i == "Turbulent"
              else "Nuᵢ = 3.66 + 0.0668 (dᵢ/L)Re·Pr / [1 + 0.04 ((dᵢ/L)Re·Pr)^0.67] (laminar)")
    corr_o = ("Nuₒ = 0.023 Re⁰·⁸ Pr⁰·⁴ (turbulent, cold fluid heated)" if r.flow_regime_o == "Turbulent"
              else "Nuₒ = 3.66 + 0.0668 ((dₒ−dᵢ)/L)Re·Pr / [1 + 0.04 (((dₒ−dᵢ)/L)Re·Pr)^0.67] (laminar)")
    q_cmp = r.Q_avg / r.Q_theo * 100 if r.Q_theo else float("nan")
    return _hard_breaks(f"""
**Trial {n}: {ARR_LABEL[tr['arrangement']]}.** Readings: T<sub>hi</sub> = {tr['Thi']:.1f} °C, T<sub>ho</sub> = {tr['Tho']:.1f} °C, T<sub>ci</sub> = {tr['Tci']:.1f} °C, T<sub>co</sub> = {tr['Tco']:.1f} °C, V̇<sub>h</sub> = {tr['Vh']:.2f} LPM, V̇<sub>c</sub> = {tr['Vc']:.2f} LPM

**A) Log mean temperature difference** ({'parallel: θᵢ = Thi − Tci, θₒ = Tho − Tco' if par else 'counter: θᵢ = Thi − Tco, θₒ = Tho − Tci'})
θᵢ = {th_i:.2f} °C, θₒ = {th_o:.2f} °C → ΔTₘ = (θᵢ − θₒ) / ln(θᵢ/θₒ) = **{r.LMTD:.3f} °C**

**B) Cold water properties** at T<sub>mc</sub> = (T<sub>ci</sub> + T<sub>co</sub>)/2 = {r.T_bm_c:.2f} °C (Çengel Table A-9)
ρ = {pc['rho']:.1f} kg/m³, ν = {pc['nu']:.3e} m²/s, Pr = {pc['Pr']:.2f}, c<sub>p</sub> = {pc['cp']:.0f} J/kg·K, k = {pc['k']:.3f} W/m·K
ṁ<sub>c</sub> = ρ·V̇<sub>c</sub> = **{a['mc']:.5f} kg/s** → Q<sub>c</sub> = ṁ<sub>c</sub>c<sub>pc</sub>(T<sub>co</sub> − T<sub>ci</sub>) = **{r.Q_c:.1f} W**

**C) Hot water properties** at T<sub>mh</sub> = (T<sub>hi</sub> + T<sub>ho</sub>)/2 = {r.T_bm_h:.2f} °C
ρ = {ph['rho']:.1f} kg/m³, ν = {ph['nu']:.3e} m²/s, Pr = {ph['Pr']:.2f}, c<sub>p</sub> = {ph['cp']:.0f} J/kg·K, k = {ph['k']:.3f} W/m·K
ṁ<sub>h</sub> = ρ·V̇<sub>h</sub> = **{a['mh']:.5f} kg/s** → Q<sub>h</sub> = ṁ<sub>h</sub>c<sub>ph</sub>(T<sub>hi</sub> − T<sub>ho</sub>) = **{r.Q_h:.1f} W**

**D) C<sub>min</sub>:** C<sub>c</sub> = {r.C_c:.2f} W/K, C<sub>h</sub> = {r.C_h:.2f} W/K → C<sub>min</sub> = **{r.C_min:.2f} W/K** (C<sub>r</sub> = {r.C_r:.3f})

**E) Effectiveness:** ε = Q / [C<sub>min</sub>(T<sub>hi</sub> − T<sub>ci</sub>)] with Q = (Q<sub>h</sub> + Q<sub>c</sub>)/2 = {r.Q_avg:.1f} W → **ε = {r.effectiveness:.4f}**

**F) Inside (hot) fluid:** Aᵢ = πdᵢ²/4 = {Ai:.4e} m², vᵢ = {vi:.4f} m/s, Reᵢ = vᵢdᵢ/ν = **{r.Re_i:.0f}** ({r.flow_regime_i})
{corr_i} = {r.Nu_i:.3f} → hᵢ = Nuᵢk/dᵢ = **{r.h_i:.1f} W/m²·K**

**G) Annulus (cold) fluid:** Aₒ = π(dₒ² − dᵢ²)/4 = {Ao:.4e} m², vₒ = {vo:.4f} m/s, Reₒ = vₒ(dₒ − dᵢ)/ν = **{r.Re_o:.0f}** ({r.flow_regime_o})
{corr_o} = {r.Nu_o:.3f} → hₒ = Nuₒk/(dₒ − dᵢ) = **{r.h_o:.1f} W/m²·K**

**H) Overall heat transfer coefficient:** U = hᵢhₒ/(hᵢ + hₒ) = **{r.U_theo:.1f} W/m²·K**
Experimental: U<sub>exp</sub> = Q / (A<sub>s</sub>ΔTₘ), A<sub>s</sub> = πdᵢL = {A_S:.4f} m² → **{r.U_exp:.1f} W/m²·K** (deviation {r.dev_U_pct:+.1f} %)

**I) Heat transfer rate:** Q = U·A<sub>s</sub>·ΔTₘ = {r.U_theo:.1f} × {A_S:.4f} × {r.LMTD:.3f} = **{r.Q_theo:.1f} W** (measured Q is {q_cmp:.0f} % of this)
""")


def _hard_breaks(md: str) -> str:
    """Keep the sheet's line structure: markdown hard break at each line end."""
    out, lines = [], md.splitlines()
    for i, ln in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        out.append(ln + "<br>" if ln.strip() and nxt.strip() else ln)
    return "\n".join(out)


# ------------------------------------------------------------------------------
# Cross flow bench: calculation sheet
# ------------------------------------------------------------------------------

def analyse_cross_trial(tr: Dict[str, Any]) -> Dict[str, Any]:
    """Work one cross flow (air-water) trial: energy balance, epsilon, NTU, UA, F, and theory."""
    G = hx.CROSS_GEOM
    Thi, Tho, Tci, Tco = tr["Thi"], tr["Tho"], tr["Tci"], tr["Tco"]
    Tmh, Tmc = (Thi + Tho) / 2.0, (Tci + Tco) / 2.0
    pw, pa, pa_in = hx.water_properties(Tmh), hx.air_properties(Tmc), hx.air_properties(Tci)
    mw = pw["rho"] * tr["Vh"] / 60000.0
    ma = pa_in["rho"] * tr["Va"] * G["A_duct"]
    Cw, Ca = mw * pw["cp"], ma * pa["cp"]
    out: Dict[str, Any] = {"trial": tr, "pw": pw, "pa": pa, "rho_in": pa_in["rho"], "mw": mw, "ma": ma,
                           "Cw": Cw, "Ca": Ca, "Tmh": Tmh, "Tmc": Tmc, "error": None, "res": None}
    try:
        if not (Thi > Tho and Tco > Tci and Thi > Tci):
            raise ValueError("The readings do not describe water cooling and air heating (check Thi > Tho and Tco > Tci).")
        if tr["Vh"] <= 0 or tr["Va"] <= 0:
            raise ValueError("Both the water flow and the air velocity must be positive.")
        Qw, Qa = Cw * (Thi - Tho), Ca * (Tco - Tci)
        Q = 0.5 * (Qw + Qa)
        Cmin, Cmax = min(Cw, Ca), max(Cw, Ca)
        Cr = Cmin / Cmax
        eps = Q / (Cmin * (Thi - Tci))
        dT1, dT2 = Thi - Tco, Tho - Tci
        if dT1 <= 0 or dT2 <= 0:
            raise ValueError("Temperature cross: Tco ≥ Thi or Tho ≤ Tci, so the counterflow LMTD is undefined.")
        lmtd = (dT1 - dT2) / np.log(dT1 / dT2) if abs(dT1 - dT2) > 1e-9 else dT1
        P, R = (Tco - Tci) / (Thi - Tci), (Thi - Tho) / (Tco - Tci)
        NTU = hx.invert_ntu_cross_unmixed(eps, Cr)
        UA = NTU * Cmin
        F = Q / (UA * lmtd)
        th = hx.calc_crossflow_rig_theory(mw, ma, Tmh, Tmc)
        Tho_t, Tco_t, _, _ = hx.solve_crossflow_grid(Thi, Tci, Cw, Ca, th["UA"], n=40)
        Q_t = Cw * (Thi - Tho_t)
        eps_t = Q_t / (Cmin * (Thi - Tci))
        lm_t = ((Thi - Tco_t) - (Tho_t - Tci)) / np.log((Thi - Tco_t) / (Tho_t - Tci))
        out["res"] = {
            "Qw": Qw, "Qa": Qa, "Q": Q, "Cmin": Cmin, "Cmax": Cmax, "Cr": Cr, "eps": eps,
            "dT1": dT1, "dT2": dT2, "LMTD": lmtd, "P": P, "R": R, "NTU": NTU, "UA": UA,
            "U": UA / G["A_air"], "F": F, "imbalance": (Qw - Qa) / Q * 100.0,
            "th": th, "UA_t": th["UA"], "NTU_t": th["UA"] / Cmin, "eps_t": eps_t, "Q_t": Q_t,
            "Tho_t": Tho_t, "Tco_t": Tco_t, "F_t": Q_t / (th["UA"] * lm_t),
            "dev_UA": (UA - th["UA"]) / th["UA"] * 100.0,
        }
    except (ValueError, ZeroDivisionError, FloatingPointError) as exc:
        out["error"] = str(exc)
    return out


def _cross_sheet_markdown(a: Dict[str, Any], n: int) -> str:
    tr, r, pw, pa, G, g = a["trial"], a["res"], a["pw"], a["pa"], hx.CROSS_GEOM, hx.CROSS_RIG
    th = r["th"]
    cmin_name = "air" if a["Ca"] < a["Cw"] else "water"
    return _hard_breaks(f"""
**Trial {n}: cross flow, air–water, both fluids unmixed.** Readings: T<sub>hi</sub> = {tr['Thi']:.1f} °C, T<sub>ho</sub> = {tr['Tho']:.1f} °C, T<sub>ci</sub> = {tr['Tci']:.1f} °C, T<sub>co</sub> = {tr['Tco']:.1f} °C, V̇<sub>w</sub> = {tr['Vh']:.2f} LPM, V<sub>a</sub> = {tr['Va']:.2f} m/s

**A) Water side** at T<sub>mh</sub> = {a['Tmh']:.2f} °C (Çengel Table A-9): ρ = {pw['rho']:.1f} kg/m³, c<sub>p</sub> = {pw['cp']:.0f} J/kg·K
ṁ<sub>w</sub> = ρ·V̇<sub>w</sub> = **{a['mw']:.5f} kg/s**, C<sub>w</sub> = ṁ<sub>w</sub>c<sub>pw</sub> = {a['Cw']:.2f} W/K → Q<sub>w</sub> = C<sub>w</sub>(T<sub>hi</sub> − T<sub>ho</sub>) = **{r['Qw']:.1f} W**

**B) Air side** at T<sub>mc</sub> = {a['Tmc']:.2f} °C (Çengel Table A-15): c<sub>p</sub> = {pa['cp']:.0f} J/kg·K; density at the inlet ρ(T<sub>ci</sub>) = {a['rho_in']:.4f} kg/m³
ṁ<sub>a</sub> = ρ·V<sub>a</sub>·A<sub>duct</sub> = {a['rho_in']:.4f} × {tr['Va']:.2f} × {G['A_duct']:.4f} = **{a['ma']:.5f} kg/s**, C<sub>a</sub> = {a['Ca']:.2f} W/K → Q<sub>a</sub> = C<sub>a</sub>(T<sub>co</sub> − T<sub>ci</sub>) = **{r['Qa']:.1f} W**
Q = (Q<sub>w</sub> + Q<sub>a</sub>)/2 = **{r['Q']:.1f} W** (heat balance error {r['imbalance']:+.1f} %)

**C) Capacity rates:** C<sub>min</sub> = **{r['Cmin']:.2f} W/K** ({cmin_name}), C<sub>max</sub> = {r['Cmax']:.2f} W/K → C<sub>r</sub> = **{r['Cr']:.3f}**

**D) Effectiveness:** ε = Q / [C<sub>min</sub>(T<sub>hi</sub> − T<sub>ci</sub>)] = {r['Q']:.1f} / ({r['Cmin']:.2f} × {tr['Thi'] - tr['Tci']:.2f}) = **{r['eps']:.4f}**

**E) NTU from the cross flow (both unmixed) relation:** ε = 1 − exp[(NTU⁰·²²/C<sub>r</sub>)(exp(−C<sub>r</sub>NTU⁰·⁷⁸) − 1)], solved for NTU → **NTU = {r['NTU']:.3f}**
UA = NTU·C<sub>min</sub> = **{r['UA']:.1f} W/K**; on the air-side area A<sub>air</sub> = {G['A_air']:.3f} m², U<sub>air</sub> = UA/A<sub>air</sub> = **{r['U']:.1f} W/m²·K**

**F) LMTD and correction factor:** counterflow basis ΔT₁ = T<sub>hi</sub> − T<sub>co</sub> = {r['dT1']:.2f} °C, ΔT₂ = T<sub>ho</sub> − T<sub>ci</sub> = {r['dT2']:.2f} °C → ΔT<sub>lm,cf</sub> = **{r['LMTD']:.3f} °C**
P = (T<sub>co</sub> − T<sub>ci</sub>)/(T<sub>hi</sub> − T<sub>ci</sub>) = {r['P']:.3f}, R = (T<sub>hi</sub> − T<sub>ho</sub>)/(T<sub>co</sub> − T<sub>ci</sub>) = {r['R']:.3f} → F = Q/(UA·ΔT<sub>lm,cf</sub>) = **{r['F']:.3f}**

**G) Air side, theory:** core face velocity V<sub>core</sub> = {th['V_core']:.2f} m/s, Re = {th['Re_a']:.0f} (laminar, D<sub>h</sub> = {G['Dh_air'] * 1000:.2f} mm)
Nu = 7.54 + 0.03 Gz / (1 + 0.016 Gz<sup>2/3</sup>) = {th['Nu_a']:.2f} → h<sub>a</sub> = **{th['h_a']:.1f} W/m²·K**; fin mL = {th['mL']:.3f}, η<sub>f</sub> = tanh(mL)/mL = {th['eta_f']:.3f}, η<sub>o</sub> = {th['eta_o']:.3f}

**H) Water side, theory:** v<sub>w</sub> = {th['v_w']:.3f} m/s in {g['n_tubes']:.0f} flat tubes, Re = {th['Re_w']:.0f}, Nu = {th['Nu_w']:.2f} → h<sub>w</sub> = **{th['h_w']:.0f} W/m²·K**
1/UA = 1/(η<sub>o</sub>h<sub>a</sub>A<sub>air</sub>) + 1/(h<sub>w</sub>A<sub>w</sub>) → UA<sub>theory</sub> = **{r['UA_t']:.1f} W/K** (experiment {r['dev_UA']:+.1f} %)

**I) Predicted performance:** NTU = {r['NTU_t']:.3f} → ε<sub>theory</sub> = **{r['eps_t']:.4f}**, Q<sub>theory</sub> = {r['Q_t']:.1f} W, T<sub>ho</sub> = {r['Tho_t']:.2f} °C, T<sub>co</sub> = {r['Tco_t']:.2f} °C, F = {r['F_t']:.3f} (grid solution of the unmixed core)
""")


# ------------------------------------------------------------------------------
# Tab renderer
# ------------------------------------------------------------------------------

def _intro() -> None:
    st.markdown(
        """
        <div class="lab-hero">
          <div class="lab-hero-k">Experiments 8 &amp; 9 + cross flow extension · Virtual benches</div>
          <div class="lab-hero-t">Effectiveness of Parallel, Counter and Cross Flow Heat Exchangers</div>
          <div class="lab-hero-s"><b>Aim:</b> determine the overall heat transfer coefficient, heat transfer rate and effectiveness
          of a heat exchanger in parallel, counter and cross flow. Operate each bench as in the laboratory:
          power up, open the water, set the valves, rotameter and blower, switch on the heater, wait for steady state, then take readings.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("Apparatus, specifications and safety", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                """
**Apparatus:** tube-in-tube heat exchanger, instant water heater (geyser, 3 kW), cold water supply,
two rotameters (0–2 LPM), four ball valves to select parallel or counter flow, six thermocouples (T1–T6) with an
8-channel selector and digital temperature indicator, stopwatch.

| Specification | Value |
|---|---|
| Inner tube (hot fluid), copper | dᵢ = 12.7 mm |
| Outer tube (cold fluid, annulus) | dₒ = 25 mm |
| Length of annular pipe | L = 1000 mm |
| Heat transfer area Aₛ = πdᵢL | 0.0399 m² |
| Volumetric flow rate | 0.5 to 1 LPM |
"""
            )
        with c2:
            st.markdown(
                """
**Thermocouple map**
- T1 = hot water inlet · T2 = hot water outlet
- Parallel flow: T3 = cold inlet, T4 = cold outlet
- Counter flow: T6 = cold inlet, T5 = cold outlet
- T7 = ambient air

**Safety (as in the real laboratory)**
- Never switch the heater on without water flowing. On the virtual bench the safety cut-out trips.
- Let water run for about 2 minutes after switching the heater off, before you close the tap.

**Cross flow bench (virtual extension):** a single-pass radiator core, 250 × 250 × 40 mm, 12 flat tubes with
aluminium plate fins. Hot water flows down the tubes (T1 → T2), and a blower draws room air across them (T3 → T4).
Both fluids are unmixed. Air velocity is read from a hot-wire anemometer.

**Tip:** hover over any part of the bench to identify it. Use the time buttons (5×, 20×, 60×) to fast-forward warm-up.
"""
            )


def _bench(rig: str) -> List[Dict[str, Any]]:
    """Mount one bench and keep its trials in session state (merged by id, so they survive a remount)."""
    nk, sk = f"vl_clear_nonce_{rig}", f"vl_trials_{rig}"
    st.session_state.setdefault(nk, 0)
    st.session_state.setdefault(sk, {})
    value = _BENCH(rig=rig, clear_nonce=st.session_state[nk], key=f"hx_bench_{rig}", default=None)
    if isinstance(value, dict) and value.get("rig", rig) == rig:
        for t in value.get("trials", []):
            if isinstance(t, dict) and t.get("id"):
                st.session_state[sk].setdefault(t["id"], t)
    return list(st.session_state[sk].values())


def _clear_button(rig: str) -> None:
    if st.button("Clear all trials", use_container_width=True, key=f"vl_clear_{rig}"):
        st.session_state[f"vl_clear_nonce_{rig}"] += 1
        st.session_state[f"vl_trials_{rig}"] = {}
        st.rerun()


def _empty_note() -> None:
    st.markdown(
        '<div class="info-callout">No readings yet. Run the bench to steady state, fill in the lab notebook '
        '(below the bench) and press <b>Add to observation table</b>. Each trial appears here and is worked '
        'through the calculation sheet automatically.</div>',
        unsafe_allow_html=True,
    )


def _unsteady_warning(analyses: List[Dict[str, Any]]) -> None:
    unsteady = [i + 1 for i, a in enumerate(analyses) if not a["trial"].get("steady")]
    if unsteady:
        st.markdown(
            f'<div class="warning-callout">Trial(s) {", ".join(map(str, unsteady))} were recorded before the rig reached '
            'steady state. Energy balance and U values from transient readings are not reliable. Repeat them after the '
            'readings stop drifting.</div>', unsafe_allow_html=True)


def render_virtual_lab_tab() -> None:
    _intro()
    sub = st.tabs(["Concentric tube bench: parallel & counter flow (Exp 8 & 9)",
                   "Cross flow bench: air–water radiator (virtual extension)"])
    with sub[0]:
        conc = _concentric_section()
    with sub[1]:
        cross = _cross_section()
    _comparison(conc, cross)


def _concentric_section() -> List[Dict[str, Any]]:
    trials = _bench("concentric")

    st.markdown("#### Observation table")
    if not trials:
        _empty_note()
        return []

    analyses = [analyse_trial(t) for t in trials]
    obs = pd.DataFrame([{
        "Sl. No.": i + 1,
        "Arrangement": ARR_LABEL[a["trial"]["arrangement"]],
        "Tci (°C)": a["trial"]["Tci"], "Tco (°C)": a["trial"]["Tco"],
        "Thi (°C)": a["trial"]["Thi"], "Tho (°C)": a["trial"]["Tho"],
        "Cold water (LPM)": a["trial"]["Vc"], "Hot water (LPM)": a["trial"]["Vh"],
        "Effectiveness ε": None if a["res"] is None else round(a["res"].effectiveness, 4),
        "U (W/m²·K)": None if a["res"] is None else round(a["res"].U_exp, 1),
        "Q (W)": None if a["res"] is None else round(a["res"].Q_avg, 1),
        "Steady?": "Yes" if a["trial"].get("steady") else "No",
    } for i, a in enumerate(analyses)])
    st.dataframe(obs, hide_index=True, use_container_width=True)

    cdl, cclr, _ = st.columns([1.3, 1.1, 4])
    with cdl:
        st.download_button("Download observations (CSV)", obs.to_csv(index=False).encode("utf-8"),
                           file_name="hx_virtual_lab_observations.csv", mime="text/csv", use_container_width=True,
                           key="vl_dl_concentric")
    with cclr:
        _clear_button("concentric")
    _unsteady_warning(analyses)

    st.markdown("#### Calculations (lab manual procedure, sections A–I)")
    for i, a in enumerate(analyses):
        title = f"Trial {i + 1}: {ARR_LABEL[a['trial']['arrangement']]}, hot {a['trial']['Vh']:.2f} LPM / cold {a['trial']['Vc']:.2f} LPM"
        with st.expander(title, expanded=(i == len(analyses) - 1)):
            if a["error"]:
                st.markdown(f'<div class="warning-callout"><b>Cannot evaluate this trial:</b> {a["error"]}<br>'
                            'Check that each temperature was read from the right channel for this arrangement.</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(_sheet_markdown(a, i + 1), unsafe_allow_html=True)

    good = [a for a in analyses if a["res"] is not None]
    if not good:
        return []

    st.markdown("#### Results")
    res_df = pd.DataFrame([{
        "Trial": i + 1,
        "Arrangement": a["trial"]["arrangement"].capitalize(),
        "LMTD (°C)": round(a["res"].LMTD, 3),
        "Qh (W)": round(a["res"].Q_h, 1), "Qc (W)": round(a["res"].Q_c, 1),
        "Reᵢ": round(a["res"].Re_i), "Reₒ": round(a["res"].Re_o),
        "hᵢ (W/m²K)": round(a["res"].h_i, 1), "hₒ (W/m²K)": round(a["res"].h_o, 1),
        "U theory (W/m²K)": round(a["res"].U_theo, 1), "U exp (W/m²K)": round(a["res"].U_exp, 1),
        "ε": round(a["res"].effectiveness, 4),
    } for i, a in enumerate(analyses) if a["res"] is not None])
    st.dataframe(res_df, hide_index=True, use_container_width=True)

    _plots(good)
    _inference(good)
    return good


def _cross_section() -> List[Dict[str, Any]]:
    trials = _bench("cross")

    st.markdown("#### Observation table")
    if not trials:
        _empty_note()
        return []

    analyses = [analyse_cross_trial(t) for t in trials]
    obs = pd.DataFrame([{
        "Sl. No.": i + 1,
        "Thi water in (°C)": a["trial"]["Thi"], "Tho water out (°C)": a["trial"]["Tho"],
        "Tci air in (°C)": a["trial"]["Tci"], "Tco air out (°C)": a["trial"]["Tco"],
        "Water (LPM)": a["trial"]["Vh"], "Air velocity (m/s)": a["trial"]["Va"],
        "Effectiveness ε": None if a["res"] is None else round(a["res"]["eps"], 4),
        "UA (W/K)": None if a["res"] is None else round(a["res"]["UA"], 1),
        "Q (W)": None if a["res"] is None else round(a["res"]["Q"], 1),
        "Steady?": "Yes" if a["trial"].get("steady") else "No",
    } for i, a in enumerate(analyses)])
    st.dataframe(obs, hide_index=True, use_container_width=True)

    cdl, cclr, _ = st.columns([1.3, 1.1, 4])
    with cdl:
        st.download_button("Download observations (CSV)", obs.to_csv(index=False).encode("utf-8"),
                           file_name="hx_virtual_lab_crossflow_observations.csv", mime="text/csv",
                           use_container_width=True, key="vl_dl_cross")
    with cclr:
        _clear_button("cross")
    _unsteady_warning(analyses)

    st.markdown("#### Calculations (ε–NTU method with LMTD correction factor, sections A–I)")
    for i, a in enumerate(analyses):
        title = f"Trial {i + 1}: cross flow, water {a['trial']['Vh']:.2f} LPM / air {a['trial']['Va']:.2f} m/s"
        with st.expander(title, expanded=(i == len(analyses) - 1)):
            if a["error"]:
                st.markdown(f'<div class="warning-callout"><b>Cannot evaluate this trial:</b> {a["error"]}<br>'
                            'Check the channel map: T1 water in, T2 water out, T3 air in, T4 air out.</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(_cross_sheet_markdown(a, i + 1), unsafe_allow_html=True)

    good = [a for a in analyses if a["res"] is not None]
    if not good:
        return []

    st.markdown("#### Results")
    st.dataframe(pd.DataFrame([{
        "Trial": i + 1,
        "Qw (W)": round(a["res"]["Qw"], 1), "Qa (W)": round(a["res"]["Qa"], 1),
        "Cr": round(a["res"]["Cr"], 3), "NTU": round(a["res"]["NTU"], 3),
        "UA exp (W/K)": round(a["res"]["UA"], 1), "UA theory (W/K)": round(a["res"]["UA_t"], 1),
        "ε exp": round(a["res"]["eps"], 4), "ε theory": round(a["res"]["eps_t"], 4),
        "P": round(a["res"]["P"], 3), "R": round(a["res"]["R"], 3),
        "F exp": round(a["res"]["F"], 3), "F theory": round(a["res"]["F_t"], 3),
    } for i, a in enumerate(good)]), hide_index=True, use_container_width=True)

    _cross_plots(good)
    eps = np.mean([a["res"]["eps"] for a in good]); F = np.mean([a["res"]["F"] for a in good])
    dua = np.mean([a["res"]["dev_UA"] for a in good])
    vmin, vmax = min(a["trial"]["Va"] for a in good), max(a["trial"]["Va"] for a in good)
    st.markdown(
        '<div class="conclusion-box"><b>Result and inference</b><br>'
        f"Cross flow ({len(good)} trial{'s' if len(good) > 1 else ''}, air {vmin:.2f}–{vmax:.2f} m/s): mean ε = {eps:.3f}, "
        f"mean F = {F:.3f}, measured UA {dua:+.1f} % from theory on average. The air side (laminar flow between plate fins, "
        "h ≈ 60 W/m²K) controls UA even with about 2.5 m² of finned area, since the water-side h is over 1500 W/m²K. "
        "Raising the air velocity raises h<sub>a</sub> and C<sub>a</sub> together, so UA rises while ε falls once air becomes "
        "the C<sub>max</sub> stream. F is below 1 because a cross flow core is less effective than an ideal counterflow "
        "exchanger of the same UA; it falls further as P and R grow.</div>",
        unsafe_allow_html=True)
    return good


def _cross_plots(good: List[Dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    va = [a["trial"]["Va"] for a in good]
    axes[0].scatter(va, [a["res"]["eps"] for a in good], s=60, color="#117A65", edgecolor="white",
                    linewidth=1.2, label="ε experiment", zorder=3)
    axes[0].scatter(va, [a["res"]["eps_t"] for a in good], s=70, color="#117A65", marker="x", label="ε theory", zorder=3)
    ax2 = axes[0].twinx()
    ax2.scatter(va, [a["res"]["UA"] for a in good], s=50, color="#B9770E", marker="s", edgecolor="white",
                label="UA experiment", zorder=3)
    ax2.set_ylabel("UA (W/K)", color="#B9770E")
    axes[0].set_ylim(0, 1.0)
    ax2.set_ylim(0, 1.6 * max(a["res"]["UA"] for a in good))
    axes[0].set_title("Effectiveness and UA vs air velocity", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Air velocity in duct (m/s)"); axes[0].set_ylabel("Effectiveness ε (–)")
    h1, l1 = axes[0].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    axes[0].legend(h1 + h2, l1 + l2, fontsize=8.5, frameon=False, loc="lower left")
    # F vs P with theoretical F curves for the trials' R values
    Rs = sorted({round(a["res"]["R"], 1) for a in good})[:4]
    for R in Rs:
        Ps, Fs = [], []
        for P in np.linspace(0.01, 0.99, 300):
            # R = C_air / C_water. Effectiveness on the C_min basis, then F = eps / (NTU * LMTD / dT_max)
            eps_c, Cr = (P, R) if R <= 1 else (P * R, 1.0 / R)
            d1, d2 = 1.0 - P, 1.0 - P * R
            if d1 <= 0 or d2 <= 0:
                break
            try:
                ntu = hx.invert_ntu_cross_unmixed(eps_c, Cr)
            except ValueError:
                break
            lm = (d1 - d2) / np.log(d1 / d2) if abs(d1 - d2) > 1e-9 else d1
            Ps.append(P); Fs.append(eps_c / (ntu * lm))
        axes[1].plot(Ps, Fs, lw=1.4, alpha=0.75, label=f"theory, R = {R:.1f}")
    axes[1].scatter([a["res"]["P"] for a in good], [a["res"]["F"] for a in good], s=60, color="#C0392B",
                    edgecolor="white", linewidth=1.2, zorder=3, label="trials")
    axes[1].set_ylim(0.5, 1.02); axes[1].set_xlim(0, 1)
    axes[1].set_title("LMTD correction factor F vs P", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("P = (Tco − Tci)/(Thi − Tci)"); axes[1].set_ylabel("F (–)")
    axes[1].legend(fontsize=8.5, frameon=False)
    for ax in axes:
        ax.grid(alpha=0.3)
        for sp in ("top",):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _comparison(conc: List[Dict[str, Any]], cross: List[Dict[str, Any]]) -> None:
    """Place every trial from both benches on the epsilon-NTU chart and compare the three arrangements."""
    pts = []
    for a in conc:
        r = a["res"]
        pts.append((a["trial"]["arrangement"], r.U_exp * A_S / r.C_min, r.effectiveness, r.C_r))
    for a in cross:
        pts.append(("cross", a["res"]["NTU"], a["res"]["eps"], a["res"]["Cr"]))
    if not pts:
        return
    st.markdown("---")
    st.markdown("#### Three-arrangement comparison (all benches)")
    f_of = {"parallel": hx.calc_effectiveness_parallel, "counter": hx.calc_effectiveness_counter,
            "cross": hx.calc_effectiveness_cross_unmixed}
    colors = {"parallel": "#1A5276", "counter": "#C0392B", "cross": "#117A65"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.1, 1]})

    # (1) epsilon-NTU chart: each trial on the curve of its own arrangement and Cr
    ax = axes[0]
    ntu_max = max(1.5, 1.25 * max(p[1] for p in pts))
    n = np.linspace(1e-3, ntu_max, 250)
    cr_ref = 1.0
    for arr in ("parallel", "cross", "counter"):
        ax.plot(n, [f_of[arr](x, cr_ref) for x in n], color=colors[arr], lw=1.0, ls=":", alpha=0.6)
    seen = set()
    for arr, ntu, eps, cr in pts:
        ax.plot(n, [f_of[arr](x, cr) for x in n], color=colors[arr], lw=1.3, alpha=0.35)
        ax.scatter([ntu], [eps], s=70, color=colors[arr], edgecolor="white", linewidth=1.3, zorder=3,
                   label=None if arr in seen else f"{arr.capitalize()} trials")
        seen.add(arr)
    ax.set_xlabel("NTU = UA / Cmin"); ax.set_ylabel("Effectiveness ε"); ax.set_ylim(0, 1.0)
    ax.set_title("Trials on the ε–NTU chart (solid: theory at each trial's Cr; dotted: Cr = 1)",
                 fontsize=10, fontweight="bold")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")

    # (2) same NTU and Cr, three arrangements
    ax = axes[1]
    labels, w = [], 0.2
    for i, (arr, ntu, eps, cr) in enumerate(pts):
        for j, k in enumerate(("parallel", "cross", "counter")):
            ax.bar(i + (j - 1) * w, f_of[k](ntu, cr), w * 0.95, color=colors[k], alpha=0.85,
                   label=f"{k.capitalize()} (theory)" if i == 0 else None)
        ax.scatter([i + {"parallel": -w, "cross": 0, "counter": w}[arr]], [eps], marker="D", s=46,
                   color="#F4D03F", edgecolor="black", linewidth=0.8, zorder=4, label="Measured" if i == 0 else None)
        labels.append(f"T{i + 1} {arr[:3]}.\nNTU {ntu:.2f}\nCr {cr:.2f}")
    ax.set_xticks(range(len(pts))); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Effectiveness ε"); ax.set_ylim(0, 1.0)
    ax.set_title("Each trial's NTU and Cr in all three arrangements", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper left")
    for a_ in axes:
        a_.grid(alpha=0.3, axis="y")
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    gains = []
    for arr, ntu, eps, cr in pts:
        ep, ec, ex = (f_of[k](ntu, cr) for k in ("parallel", "counter", "cross"))
        gains.append((ntu, (ec - ep) / ep * 100.0, ex))
    lo = min(gains, key=lambda g: g[0]); hi = max(gains, key=lambda g: g[0])
    st.markdown(
        '<div class="info-callout">The bars hold NTU and C<sub>r</sub> fixed at each trial\'s measured values and change only '
        'the flow arrangement. The ranking is always counter ≥ cross ≥ parallel, but the gap depends on NTU: '
        f'at NTU = {lo[0]:.2f} counter flow beats parallel flow by {lo[1]:.1f} %, and at NTU = {hi[0]:.2f} by {hi[1]:.1f} %. '
        'The 1 m concentric rig works at low NTU, which is why its parallel and counter flow readings are so close; '
        'the cross flow bench reaches a higher NTU, where the arrangement matters.</div>', unsafe_allow_html=True)


def _plots(good: List[Dict[str, Any]]) -> None:
    colors = {"parallel": "#1A5276", "counter": "#C0392B"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for arr in ("parallel", "counter"):
        sub = [a for a in good if a["trial"]["arrangement"] == arr]
        if not sub:
            continue
        x = [a["trial"]["Vh"] for a in sub]
        axes[0].scatter(x, [a["res"].effectiveness for a in sub], s=60, color=colors[arr],
                        label=ARR_LABEL[arr], edgecolor="white", linewidth=1.2, zorder=3)
        axes[1].scatter(x, [a["res"].U_exp for a in sub], s=60, color=colors[arr], marker="o",
                        label=f"{ARR_LABEL[arr]}: U exp", edgecolor="white", linewidth=1.2, zorder=3)
        axes[1].scatter(x, [a["res"].U_theo for a in sub], s=70, color=colors[arr], marker="x",
                        label=f"{ARR_LABEL[arr]}: U theory", zorder=3)
    axes[0].set_title("Effectiveness vs hot water flow rate", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Hot water flow rate (LPM)"); axes[0].set_ylabel("Effectiveness ε (–)")
    axes[1].set_title("Overall heat transfer coefficient", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Hot water flow rate (LPM)"); axes[1].set_ylabel("U (W/m²·K)")
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend(fontsize=8.5, frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _inference(good: List[Dict[str, Any]]) -> None:
    lines = []
    for arr in ("parallel", "counter"):
        sub = [a for a in good if a["trial"]["arrangement"] == arr]
        if not sub:
            continue
        eps = np.mean([a["res"].effectiveness for a in sub])
        u = np.mean([a["res"].U_exp for a in sub])
        ut = np.mean([a["res"].U_theo for a in sub])
        lm = np.mean([a["res"].LMTD for a in sub])
        regimes = sorted({a["res"].flow_regime_i for a in sub})
        lines.append(
            f"<b>{ARR_LABEL[arr]}</b> ({len(sub)} trial{'s' if len(sub) > 1 else ''}): mean ε = {eps:.3f}, "
            f"mean LMTD = {lm:.2f} °C, mean U<sub>exp</sub> = {u:.0f} W/m²K against U<sub>theory</sub> = {ut:.0f} W/m²K. "
            f"Inner-tube flow: {', '.join(regimes).lower()}; the annulus is laminar at these flow rates, so the annulus "
            f"film (hₒ) controls U."
        )
    have_both = all(any(a["trial"]["arrangement"] == k for a in good) for k in ("parallel", "counter"))
    if have_both:
        ep = np.mean([a["res"].effectiveness for a in good if a["trial"]["arrangement"] == "parallel"])
        ec = np.mean([a["res"].effectiveness for a in good if a["trial"]["arrangement"] == "counter"])
        lines.append(
            f"Counter flow gave {'a higher' if ec > ep else 'a similar or lower'} effectiveness ({ec:.3f} vs {ep:.3f}). "
            "On this 1 m rig NTU is small (about 0.1–0.2), and in that limit the parallel and counter flow ε–NTU curves "
            "nearly coincide. Use the <i>Effectiveness vs NTU</i> tab to see how the gap widens at higher NTU."
        )
    st.markdown('<div class="conclusion-box"><b>Result and inference</b><br>' + "<br><br>".join(lines) + "</div>",
                unsafe_allow_html=True)
